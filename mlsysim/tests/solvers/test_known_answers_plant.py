"""Independent examples for plant."""

from types import SimpleNamespace

import pytest

from mlsysim import Q_
from mlsysim.engine.solvers.plant import (
    ContinuousDeratingModel,
    FreshnessProfileModel,
    GearedRotorModel,
    GearRatioCostModel,
    SpeedStepModel,
    StallDeratingModel,
    ThrottledStageModel,
)


def test_speed_step():
    result = SpeedStepModel().solve(Q_(2, "m/s"), Q_(3, "m/s"), Q_(4, "m/s**2"))
    # Velocity triangles cover 500 and 1125 mm. Base travel is 2 mm per ms.
    assert result.braking_added.m_as("mm") == pytest.approx(625)
    assert result.equivalent_delay.m_as("ms") == pytest.approx(312.5)


def test_freshness_profile():
    result = FreshnessProfileModel().solve(
        Q_(2, "m/s"),
        Q_(30, "mm"),
        Q_(4, "mm"),
        [("read", Q_(3, "ms"), Q_(5, "ms"), Q_(7, "ms")), ("infer", Q_(6, "ms"), Q_(8, "ms"), Q_(10, "ms"))],
        "infer",
        Q_(16, "ms"),
    )
    # Of 26 mm available, median travel uses 18 mm and tail travel uses 32.
    assert result.slack_p50.m_as("mm") == pytest.approx(8)
    assert result.overrun_tail.m_as("mm") == pytest.approx(6)
    assert result.focus_share == pytest.approx(2 / 3)


def test_geared_rotor():
    result = GearedRotorModel().solve(3, Q_(8, "kg"), Q_(2, "kg*m**2"), Q_(2, "m"), Q_(32, "kg*m**2"))
    # At unit output speed the rotor stores 9 J. A 2 m disk stores one J per kg.
    assert result.flywheel_mass.m_as("kg") == pytest.approx(9)
    assert result.matched_ratio == pytest.approx(4)


def test_gear_ratio_cost():
    motor = SimpleNamespace(torque_constant=Q_(2, "N*m/A"), peak_torque=Q_(12, "N*m"), rated_torque=Q_(5, "N*m"))
    result = GearRatioCostModel().solve(motor, Q_(3, "ohm"), Q_(2, "kg*m**2"), Q_(24, "N*m"), 0.75, [4, 8])
    # Motor torques of 8 and 4 Nm need 4 and 2 A through three ohms.
    assert result.copper_loss[4].m_as("W") == pytest.approx(48)
    assert result.copper_loss[8].m_as("W") == pytest.approx(12)
    assert result.reflected_inertia[4].m_as("kg*m**2") == pytest.approx(32)


def test_stall_derating():
    result = StallDeratingModel().solve(
        Q_(24, "N*m"), 5, 0.8, Q_(2, "N*m/A"), Q_(3, "ohm"), Q_(2, "K/W"), Q_(300, "K"), Q_(380, "K")
    )
    # Fourfold torque gain needs 6 Nm or 3 A. An 80 K margin permits 40 W.
    assert result.cold_loss.m_as("W") == pytest.approx(27)
    assert result.sustainable_loss.m_as("W") == pytest.approx(40)


def test_continuous_derating():
    result = ContinuousDeratingModel().solve(Q_(400, "K"), Q_(300, "K"), Q_(350, "K"), 2)
    # Half the headroom and double the resistance allow quarter power, hence half current.
    assert result.combined_share == pytest.approx(0.5)


def test_throttled_stage():
    result = ThrottledStageModel().solve(Q_(6, "ms"), 0.4, Q_(3, "m/s"))
    # Six cycles at 400 Hz take 15 ms, adding nine ms at 3 mm per ms.
    assert result.added_travel.m_as("mm") == pytest.approx(27)
