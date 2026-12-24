"""Search backends find the known optimum."""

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


def test_exhaustive_and_scipy_optimization_backends():
    ex = ExhaustiveBackend().compile(
        lambda x: float("nan") if x[0] < 1.5 else (x[0] - 3.0) ** 2,
        ranges=[(0.0, 4.0)],
        grid_size=5,
    )
    res_nan = ex.solve()
    assert res_nan.feasible is True
    assert math.isclose(res_nan.best_configuration["optimal_variable"], 3.0, rel_tol=1e-9)

    ex_all_nan = ExhaustiveBackend().compile(
        lambda x: float("nan"),
        ranges=[(0.0, 4.0)],
        grid_size=4,
    )
    assert ex_all_nan.solve().feasible is False

    sc = ScipyBackend().compile(
        lambda x: (x - 1.0) ** 2,
        bounds=(0.0, 5.0),
        constraints=[{"type": "ineq", "fun": lambda x: x - 2.5}],
        is_scalar=True,
    )
    res_sc = sc.solve()
    assert res_sc.feasible is True
    assert res_sc.best_configuration["optimal_variable"] >= 2.499
