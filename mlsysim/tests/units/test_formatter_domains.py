"""Formatters accept their own unit family and refuse others."""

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


def test_ttoken_and_formatter_unit_guards():
    q_ttok = Q_(15, "Ttoken")
    validated = require_unit_family(q_ttok, ureg.count, "dataset_tokens", "count")
    assert math.isclose(validated.m_as("token"), 15e12, rel_tol=1e-9)

    with pytest.raises(ValueError, match="EUR"):
        fmt_eur(Q_(100, "USD"))

    assert fmt_pp(Q_(5.2, "percent"), precision=1) == "5.2 percentage points"

    with pytest.raises(ValueError):
        fmt_params(Q_(80, "watt"))
    with pytest.raises(ValueError):
        fmt_tokens(Q_(80, "byte"))
    with pytest.raises(ValueError):
        fmt_memory(Q_(10, "second"))
    with pytest.raises(ValueError):
        fmt_memory(Q_(7, "Bparam"))
    assert fmt_memory(Q_(7, "Bparam") * Q_(2, "byte")) == "14 GB"

    rng = fmt_usd_range(Q_(2, "kUSD/year"), Q_(4, "kUSD/year"), per="year")
    assert "2,000" in rng and "4,000" in rng


def test_fmt_domains_respect_explicit_unit_overrides():
    assert "mL" in fmt_volume(Q_(250, "mL"), unit="mL", precision=0)
    assert "mN" in fmt_torque(Q_(50, "mN * m"), unit="mN*m", precision=0)
    assert "kJ" in fmt_specific_heat(Q_(4.184, "kJ / (kg * K)"), unit="kJ/(kg*K)", precision=2)
    assert "cm" in fmt_inertia(Q_(12, "kg * cm**2"), unit="kg*cm**2", precision=0)
    assert "nm" in fmt_stiffness(Q_(2.5, "N / nm"), unit="N/nm", precision=1)
    assert "MW/min" in fmt_power_rate(Q_(5, "MW / min"), unit="MW/min", precision=0)
