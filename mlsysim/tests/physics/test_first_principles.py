"""Physics functions keep their units and match hand-worked cases."""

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


def test_ring_attention_min_chunk_byte_vs_bit_bandwidth():
    bw_bits = Q_(800, "Gbps")
    bw_bytes = Q_(100, "GB/s")
    c_bits = calc_ring_attention_min_chunk(
        element_bytes=2,
        sustained_flops=Q_(400, "TFLOPs/s"),
        link_bandwidth=bw_bits,
    )
    c_bytes = calc_ring_attention_min_chunk(
        element_bytes=2,
        sustained_flops=Q_(400, "TFLOPs/s"),
        link_bandwidth=bw_bytes,
    )
    assert math.isclose(c_bits, c_bytes, rel_tol=1e-12)
    # Exact check: s * R / (2 * B) = 2 * 400e12 / (2 * 100e9) = 4000.0 tokens
    assert math.isclose(c_bytes, 4000.0, rel_tol=1e-9)


def test_thermal_rejects_offset_temperature_units():
    with pytest.raises(ValueError, match="kelvin|delta"):
        calc_coolant_mass_flow(Q_(1000, "W"), Q_(4184, "J/(kg*K)"), Q_(15, "degC"))
    with pytest.raises(ValueError, match="kelvin|delta"):
        calc_thermal_expansion(Q_(12e-6, "1/K"), Q_(0.5, "m"), Q_(25, "degC"))

    flow = calc_coolant_mass_flow(Q_(4184, "W"), Q_(4184, "J/(kg*K)"), Q_(10, "kelvin"))
    assert math.isclose(flow.m_as("kg/s"), 0.1, rel_tol=1e-9)


def test_activation_memory_preserves_single_byte_dimension():
    mem_int = calc_activation_memory(n_layers=32, seq_len=1024, batch_size=4, hidden_dim=4096, precision_bytes=2)
    mem_qty = calc_activation_memory(
        n_layers=32, seq_len=1024, batch_size=4, hidden_dim=4096, precision_bytes=Q_(2, "byte")
    )
    assert mem_int.units == ureg.byte
    assert mem_qty.units == ureg.byte
    assert math.isclose(mem_int.m_as("byte"), mem_qty.m_as("byte"), rel_tol=1e-12)


def test_fleet_tco_handles_non_year_duration_quantity():
    tco_half_yr = calc_fleet_tco(
        unit_cost=Q_(25_000, "USD"),
        power_w=Q_(1_000, "W"),
        quantity=4,
        years=0.5,
        kwh_price=0.10,
    )
    tco_days = calc_fleet_tco(
        unit_cost=Q_(25_000, "USD"),
        power_w=Q_(1_000, "W"),
        quantity=4,
        years=Q_(182.5, "day"),
        kwh_price=0.10,
    )
    val_half = tco_half_yr.m_as("USD") if hasattr(tco_half_yr, "m_as") else float(tco_half_yr)
    val_days = tco_days.m_as("USD") if hasattr(tco_days, "m_as") else float(tco_days)
    # 182.5 days == 0.5 * 365 days (~0.49966 Julian years), within 0.01% rather than 365x off
    assert math.isclose(val_half, val_days, rel_tol=2e-4)


def test_numerical_stability_sigmoid_spacing_binomial_and_poisson():
    assert calc_sigmoid(-1000.0) == 0.0
    assert calc_sigmoid(1000.0) == 1.0
    assert math.isclose(calc_sigmoid(0.0), 0.5, rel_tol=1e-12)

    assert math.isclose(calc_float_spacing(0.0, 8, 23), math.ldexp(1.0, -149), rel_tol=1e-12)
    assert math.isclose(calc_float_spacing(0.0, 5, 10), math.ldexp(1.0, -24), rel_tol=1e-12)
    assert math.isclose(calc_float_spacing(0.0, 8, 7), math.ldexp(1.0, -133), rel_tol=1e-12)
    with pytest.raises(ValueError):
        calc_float_spacing(float("nan"), 8, 23)
    with pytest.raises(ValueError):
        calc_float_spacing(float("inf"), 8, 23)

    # Exact small-n and overflow-free large-n binomial tail
    assert calc_binomial_tail(2, 0.5, 1) == 0.75
    large_tail = calc_binomial_tail(2000, 0.5, 1000)
    assert 0.5 < large_tail < 0.52

    # Regularized gamma handles events >= 745 without exp(-mean) underflow/overflow
    p_tail = calc_poisson_tail(800.0, 810)
    assert 0.30 < p_tail < 0.40


def test_bottleneck_and_littles_law_and_mmc_zero_arrival():
    res_bn = calc_bottleneck(
        ops=Q_(1e12, "flop"),
        model_bytes=Q_(1e9, "byte"),
        device_flops=Q_(float("inf"), "flop/s"),
        device_bw=Q_(1e12, "byte/s"),
    )
    assert math.isclose(res_bn["memory_ms"], 1.0, rel_tol=1e-9)
    assert res_bn["compute_ms"] == 0.0
    assert res_bn["bottleneck"] == "Memory"

    occ = calc_littles_law_occupancy(Q_(200, "1/s"), Q_(25, "ms"))
    occ_val = float(occ.to_base_units().magnitude if hasattr(occ, "magnitude") else occ)
    assert math.isclose(occ_val, 5.0, rel_tol=1e-9)

    rho0, p50_0, p99_0 = calc_queue_latency_mmc(0.0, 10.0, num_servers=4)
    assert rho0 == 0.0
    assert p50_0.m_as("s") == 0.0
    assert p99_0.m_as("s") == 0.0


def _mock_urlopen_json(payload: dict):
    body = json.dumps(payload).encode("utf-8")

    class _Resp(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *args):
            self.close()

    return _Resp(body)
