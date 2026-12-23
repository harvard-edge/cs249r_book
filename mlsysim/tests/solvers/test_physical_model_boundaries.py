"""Boundary cases for the textbook's discrete counts and continuous budgets."""

from decimal import Decimal, localcontext
from math import nextafter, pi

import pytest

from mlsysim import Q_, Scenarios
from mlsysim.physics.robotics.control import calc_delay_phase_margin_ceiling, calc_phase_lag_total
from mlsysim.physics.robotics.perception import calc_tsdf_voxel_grid_budget
from mlsysim.physics.statistics import calc_consecutive_detection_frames
from mlsysim.solvers import DetectionShortfallModel, StoppingBudgetModel, TakeoverBudgetModel


@pytest.mark.parametrize(
    "p, q",
    [
        (1e-18, 0.001),
        (0.9, 1 - 1e-13),
        (0.9, 0.001),
        (0.99999999, 1e-8),
        (0.5, 0.25),
        (0.5, nextafter(0.25, 0.0)),
    ],
)
def test_detection_count_is_minimal(p, q):
    n = calc_consecutive_detection_frames(p, q)
    with localcontext() as context:
        context.prec = 80
        miss = 1 - Decimal(str(p))
        assert miss**n <= Decimal(str(q)) < miss ** (n - 1)


def test_shortfall_preserves_distance_but_cannot_add_kinetic_energy():
    speed, mass = Q_("1 m/s"), Q_("2 kg")
    result = DetectionShortfallModel().solve(speed, Q_("0.1 s"), Q_("1 m/s**2"), mass, 0.01, 0.9, [0.9, 0.5, 0.01])
    reference, boundary, beyond = result.rows
    assert reference.impact_speed == Q_("0 m/s")
    assert boundary.distance_lost == result.braking_travel < beyond.distance_lost
    assert not result.within_braking
    for row in (boundary, beyond):
        assert row.impact_speed == speed
        assert row.impact_energy == mass * speed**2 / 2


@pytest.mark.parametrize(
    "key, value",
    [
        ("groups", [0.91]),
        ("speed", Q_("-1 m/s")),
        ("mass", Q_("0 kg")),
        ("frame_period", Q_("0 s")),
        ("deceleration", Q_("0 m/s**2")),
        ("delay", Q_("-1 ms")),
    ],
)
def test_shortfall_rejects_invalid_inputs(key, value):
    inputs = dict(
        speed=Q_("1 m/s"),
        frame_period=Q_("0.01 s"),
        deceleration=Q_("1 m/s**2"),
        mass=Q_("2 kg"),
        all_miss_probability=0.01,
        reference=0.9,
        groups=[0.5],
    )
    inputs[key] = value
    with pytest.raises(ValueError, match="reference" if key == "groups" else key):
        DetectionShortfallModel().solve(**inputs)


@pytest.mark.parametrize("dispatch", [Q_("0 s"), Q_("0.25 s")])
def test_zero_spare_preserves_deadline_but_has_no_ratio(dispatch):
    speed, delay, acceleration = Q_("1 m/s"), Q_("0.25 s"), Q_("1 m/s**2")
    clear = speed * (delay + dispatch) + speed**2 / (2 * acceleration)
    result = TakeoverBudgetModel().solve(speed, delay, acceleration, clear, Q_("0.1 s"), dispatch_to_admission=dispatch)
    assert result.deadline_after_admission == Q_("0 s")
    assert result.time_left_after_admission == -result.takeover
    assert result.takeover_over_spare_after_admission is None
    if dispatch.magnitude:
        assert result.takeover_over_spare == pytest.approx((result.takeover / dispatch).m_as(""))
    else:
        assert result.takeover_over_spare is None


def test_takeover_ratios_match_nonzero_budget():
    result = Scenarios.WarehouseInLoopTakeoverAtAisleSpeed.result
    assert result.takeover_over_spare == pytest.approx((result.takeover / result.deadline).m_as(""))
    assert result.takeover_over_spare_after_admission == pytest.approx(
        (result.takeover / result.deadline_after_admission).m_as("")
    )


def test_negative_takeover_time_cannot_credit_budget():
    with pytest.raises(ValueError, match="takeover"):
        TakeoverBudgetModel().solve(Q_("1 m/s"), Q_("0.25 s"), Q_("1 m/s**2"), Q_("1 m"), Q_("-0.1 s"))


def test_coverage_has_a_zero_lower_bound():
    case = Scenarios.ShieldCoverageBill
    bound = case.result.proposal_rate_upper
    relaxed = case.variant(target_rate=case.common_cause_rate + 2 * bound).result
    assert relaxed.meets_target
    assert relaxed.required_coverage == 0
    with pytest.raises(ValueError, match="common_cause_rate"):
        case.variant(target_rate=case.common_cause_rate).result


@pytest.mark.parametrize(
    "key, value",
    [
        ("sparsity_ratio", -0.1),
        ("sparsity_ratio", 1.1),
        ("bytes_per_voxel", 0),
        ("block_size_voxels", 0),
        ("block_size_voxels", 1.5),
        ("block_header_bytes", -1),
        ("ray_rate", -1),
        ("ray_rate", Q_("-1 Hz")),
        ("dense_voxels_per_ray", -1),
        ("free_voxels_per_ray", -1),
        ("sparse_voxels_per_ray", -1),
        ("bytes_per_ray_voxel", -1),
    ],
)
def test_voxel_budget_rejects_invalid_inputs(key, value):
    with pytest.raises(ValueError, match=key):
        calc_tsdf_voxel_grid_budget(Q_("1 m^3"), Q_("1 cm"), **{key: value})


def test_voxel_budget_accepts_empty_map_and_zero_traffic():
    budget = calc_tsdf_voxel_grid_budget(Q_("1 m^3"), Q_("1 cm"), sparsity_ratio=0, ray_rate=0)
    assert budget["sparse_block_count"] == 0
    assert budget["sparse_memory"] == Q_("0 B")
    assert budget["sparse_dram_bandwidth"] == Q_("0 B/s")


@pytest.mark.parametrize("jerk", [None, Q_("2 m/s**3")])
def test_recorded_endpoint_keeps_forward_distance_without_constant_speed_inverses(jerk):
    opts = dict(speed=Q_("1 m/s"), delay=Q_("1 s"), deceleration=Q_("1 m/s**2"),
                clear_distance=Q_("1.5 m"), jerk=jerk)
    solver = StoppingBudgetModel()
    recorded = solver.solve(**opts, speed_at_delay_end=Q_("2 m/s"))
    assert recorded.delay_travel == Q_("1.5 m")
    assert not recorded.fits
    assert recorded.speed_ceiling is None
    assert recorded.rigid_speed_ceiling is None
    assert recorded.delay_ceiling is None
    assert solver.solve(**opts).speed_ceiling is not None


def test_frequency_and_angular_rate_have_distinct_input_contracts():
    phase = Q_("5 degree")
    frequency = Q_("20 Hz")
    angular_rate = Q_(2 * pi * frequency.m_as("Hz"), "rad/s")
    budget = calc_phase_lag_total(frequency, Q_("1 ms"), phase_allowance=phase)
    ceiling = calc_delay_phase_margin_ceiling(phase, angular_rate)
    assert ceiling.m_as("ms") == pytest.approx(budget["tau_allowed"].m_as("ms"))
    with pytest.raises(ValueError, match="crossover"):
        calc_phase_lag_total(angular_rate, Q_("1 ms"))
    with pytest.raises(ValueError, match="crossover"):
        calc_delay_phase_margin_ceiling(phase, frequency)
