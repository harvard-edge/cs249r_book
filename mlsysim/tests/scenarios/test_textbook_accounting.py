"""Reconcile the teaching examples against independent resource budgets."""

import math

import pytest

from mlsysim import Hardware, Models, Q_, Scenarios
from mlsysim.solvers import DynamicWindowModel, JerkLimitedStopModel, SensitivitySolver


def test_active_hours_reconcile_with_allocations():
    case = Scenarios.MixedFleetPolicyFix1K
    assert sum(case.pools.values()) == case.fleet_gpus
    for when, share in (("before", case.utilization_before), ("after", case.utilization_after)):
        allocated = sum(n * case.pool_metrics[k][f"allocated_{when}"] for k, n in case.pools.items())
        active = case.fleet_gpus * share
        assert 0 <= active <= allocated
        assert active == pytest.approx(allocated * case.pool_metrics["A100-80GB"][f"active_{when}"])
    assert case.raw_gpu_equivalent * case.utilization_before == pytest.approx(case.productive_gain)


def test_owned_inventory_cannot_discard_a_partial_server():
    case = Scenarios.OwnVsRentDgxH100Node
    with pytest.raises(ValueError, match="positive multiple"):
        _ = case.variant(gpus=case.gpus_per_node - 1).hardware_capex


def test_two_sided_tail_survives_cdf_rounding():
    case = Scenarios.FeatureMeanShiftTest.variant(n_samples=3600)
    z = abs(case.z_score)
    density = math.exp(-z * z / 2) / math.sqrt(2 * math.pi)
    # Mills' bounds for the two-sided normal tail.
    assert 2 * density * z / (1 + z * z) < case.p_value < 2 * density / z


def test_sensitivity_varies_the_memory_tier_used_for_inference():
    device = Hardware.Tiny.ESP32_S3
    rate = device.memory.flash_bandwidth
    result = SensitivitySolver().solve(Models.Tiny.AnomalyDetector, device)
    assert result.binding_constraint == "memory_bandwidth"
    assert result.sensitivities["memory_bandwidth"] < 0
    assert device.memory.flash_bandwidth == rate


def test_window_includes_exact_boundary():
    result = DynamicWindowModel().solve(
        Q_("1 m/s^2"), Q_("0.1 s"), Q_("0.5 m"), Q_("1 m/s^2"), Q_("1 m/s")
    )
    assert result.admits_drive_limit


def test_triangular_ramps_fill_the_stop():
    result = JerkLimitedStopModel().solve(Q_("0.1 m/s"), Q_("2 m/s^2"), Q_("1 m/s^3"))
    assert not result.reaches_deceleration_bound
    assert 2 * result.ramp_time == result.stop_time
    extra = result.scurve_travel - result.braking_travel
    assert (result.ramp_delay * result.speed).m_as("mm") == pytest.approx(extra.m_as("mm"))


def test_embedding_residency_uses_bytes_even_above_the_nameplate():
    case = Scenarios.HundredMillionItemTableOnA100
    rows = int(case.hardware.memory.capacity.to("byte").magnitude // case.row_bytes.m_as("byte"))
    full = case.variant(rows=rows, tables=1)
    assert full.labeled_share > 1
    assert full.capacity_share == pytest.approx(1)
    assert full.fits
    assert not full.variant(rows=rows + 1).fits
