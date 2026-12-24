"""Sampling and stopping models at extreme inputs."""

import io
import json
import math
import ssl
import urllib.error
import warnings
from unittest.mock import patch
import pytest
from pydantic import ValidationError
from typer.testing import CliRunner
import mlsysim
from mlsysim import Hardware, Infrastructure, Models, Sensors, Systems
from mlsysim.cli.main import app
from mlsysim.cli.schemas import MlsysPlanSchema, _resolve_hardware
from mlsysim.core.optimization.exhaustive_backend import ExhaustiveBackend
from mlsysim.core.optimization.scipy_backend import ScipyBackend
from mlsysim.core.types import require_unit_family
from mlsysim.core.units import Q_, ureg
from mlsysim.engine import results as engine_results
from mlsysim.engine import solvers as engine_solvers
from mlsysim.fmt import (
    fmt_eur,
    fmt_inertia,
    fmt_memory,
    fmt_params,
    fmt_power_rate,
    fmt_pp,
    fmt_specific_heat,
    fmt_stiffness,
    fmt_tokens,
    fmt_torque,
    fmt_usd_range,
    fmt_volume,
)
from mlsysim.models.importer import import_hf_model
from mlsysim.models.types import SparseTransformerWorkload, TransformerWorkload
from mlsysim.physics import (
    calc_activation_memory,
    calc_binomial_tail,
    calc_bottleneck,
    calc_coolant_mass_flow,
    calc_fleet_tco,
    calc_float_spacing,
    calc_littles_law_occupancy,
    calc_poisson_tail,
    calc_queue_latency_mmc,
    calc_ring_attention_min_chunk,
    calc_sigmoid,
    calc_thermal_expansion,
)
from mlsysim.solvers import SamplingModel, StoppingBudgetModel


def test_stopping_budget_preserves_negative_delay_spare_when_infeasible():
    res = StoppingBudgetModel().solve(
        speed=Q_(20.0, "m/s"),
        delay=Q_(0.1, "s"),
        deceleration=Q_(5.0, "m/s**2"),
        clear_distance=Q_(30.0, "m"),  # braking distance alone is v^2/(2a) = 40 m
        physical_margin=Q_(2.0, "m"),
    )
    assert res.fits is False
    assert res.delay_spare.m_as("s") < 0.0


def test_sampling_model_extreme_logit_gap_no_overflow():
    res = SamplingModel().solve(
        logits=[1000.0, 0.0, -5.0],
        base_temperature=1.0,
        sharp_temperature=0.5,
        top_p=0.9,
    )
    assert math.isclose(res.base_probabilities[0], 1.0, rel_tol=1e-12)
    assert math.isclose(res.sharp_probabilities[0], 1.0, rel_tol=1e-12)


def test_sampling_preserves_small_tails_and_the_full_nucleus():
    result = SamplingModel().solve([0.0, 40.0], 1.0, 0.5, 1.0)
    base_tail = math.exp(-40.0) / (1 + math.exp(-40.0))
    sharp_tail = math.exp(-80.0) / (1 + math.exp(-80.0))
    assert math.isclose(result.base_tail, base_tail)
    assert math.isclose(result.sharp_tail, sharp_tail)
    assert math.isclose(result.tail_ratio, base_tail / sharp_tail)
    assert result.nucleus_size == 2 and result.nucleus_probabilities[-1] > 0
    # Both component probabilities underflow, but the ratio remains representable.
    underflow = SamplingModel().solve([0.0, 800.0], 1.0, 0.99, 1.0)
    assert math.isclose(underflow.tail_ratio, math.exp(800.0 / 0.99 - 800.0))
    subnormal = SamplingModel().solve([0.0, 740.0], 1.0, 0.999, 1.0)
    assert math.isclose(subnormal.tail_ratio, math.exp(740.0 / 0.999 - 740.0))
    shifted = SamplingModel().solve([709.1, 700.0], 1.0, 1.0, 0.9)
    assert math.isclose(shifted.partition_sum, math.exp(709.1) + math.exp(700.0))


def test_nucleus_counts_small_tokens_at_nearly_full_threshold():
    from fractions import Fraction
    from mlsysim.physics.agents import calc_nucleus
    # Small, but far above the rounding error of the inputs.
    probs = [0.5 - 2**-41] * 2 + [2**-43] * 8
    threshold = 1 - 2**-42
    kept, _, _ = calc_nucleus(probs, threshold)
    assert sum(map(Fraction, probs[:kept-1])) < threshold <= sum(map(Fraction, probs[:kept]))
