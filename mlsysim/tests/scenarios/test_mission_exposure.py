"""Whole-mission planning under a constant hazard."""

import math

import pytest

from mlsysim import Q_, Scenarios
from mlsysim.physics import calc_zero_failure_mission_count


def test_whole_missions_are_the_minimum_for_the_poisson_bound():
    plan = Scenarios.WarehouseMissionExposure
    n = plan.missions_needed
    hazard_per_mission = (plan.hazard_rate * plan.mission).m_as("")
    assert isinstance(n, int)
    assert math.exp(-n * hazard_per_mission) <= 1 - plan.confidence
    assert math.exp(-(n - 1) * hazard_per_mission) > 1 - plan.confidence


def test_resets_consume_calendar_time_but_add_no_exposure_or_wheel_travel():
    plan = Scenarios.WarehouseMissionExposure
    uninterrupted = plan.variant(reset=Q_("0 s"))
    n = plan.missions_needed
    assert uninterrupted.missions_needed == n
    assert uninterrupted.calendar_time == (n * plan.mission).to("hour")
    assert plan.calendar_time == (n * (plan.mission + plan.reset)).to("hour")
    circumference = math.pi * plan.machine.drive_unit.wheel_diameter
    assert plan.wheel_revolutions == pytest.approx((n * plan.mission_distance / circumference).m_as(""))
    assert uninterrupted.wheel_revolutions == plan.wheel_revolutions


@pytest.mark.parametrize("duration", ["0 s", "-1 min"])
def test_mission_plans_require_positive_duration(duration):
    with pytest.raises(ValueError, match="mission"):
        _ = Scenarios.WarehouseMissionExposure.variant(mission=Q_(duration)).missions_needed


def test_mission_count_matches_the_constant_hazard_bound():
    hazard = Q_(0.2, "1/hour")
    count = calc_zero_failure_mission_count(hazard, Q_("1 hour"), 0.9)
    assert math.exp(-0.2 * count) == pytest.approx(1 - 0.9)
    # Total exposure sets the answer, so missions four times as long need a quarter as many.
    assert calc_zero_failure_mission_count(hazard, Q_("4 hour"), 0.9) == pytest.approx(count / 4)


def test_mission_count_accepts_a_mission_longer_than_the_mean_time_to_failure():
    count = calc_zero_failure_mission_count(Q_(2, "1/hour"), Q_("1 hour"), 0.95)
    assert math.exp(-2 * count) == pytest.approx(0.05)


def test_small_positive_confidence_requires_at_least_one_mission():
    plan = Scenarios.WarehouseMissionExposure.variant(confidence=1e-18)
    assert 0 < plan.continuous_exposure < plan.mission
    assert plan.missions_needed == 1
