"""Integrate the returned acceleration phases independently of the duration solver."""

import pytest

from mlsysim.core.units import Q_
from mlsysim.solvers import ShoulderSwingModel


@pytest.mark.parametrize("distance_ratio", [0.125, 1, 4])
def test_swing_phases_recover_duration_speed_and_distance(distance_ratio):
    # Set the effective inertia to unity so the torque-rate limit sets the jerk directly.
    acceleration = Q_("2 rad/s**2")
    jerk = Q_("4 rad/s**3")
    threshold = 2 * acceleration**3 / jerk**2
    swing = distance_ratio * threshold
    result = ShoulderSwingModel().solve(
        payload=Q_("0 kg"), reach=Q_("1 m"), torque_limit=Q_("10 N*m"),
        reflected_inertia=Q_("1 kg*m**2"), swing=swing, acceleration_limit=acceleration,
        velocity_limit=Q_("10 rad/s"), torque_rate_limit=Q_("4 N*m/s"),
    )
    ramp, hold = result.ramp_time, result.hold_time
    assert result.reaches_plateau == (distance_ratio >= 1)
    if distance_ratio <= 1:
        assert hold.m_as("ms") == 0
    else:
        assert hold.m_as("ms") > 0
    assert (4 * ramp + 2 * hold).m_as("ms") == pytest.approx(result.jerk_limited_time.m_as("ms"))

    # The two sloped sides of the acceleration pulse together have one ramp's area at peak.
    peak_speed = jerk * ramp * (hold + ramp)
    assert peak_speed.m_as("rad/s") == pytest.approx(result.jerk_limited_peak_speed.m_as("rad/s"))
    assert (peak_speed * result.jerk_limited_time / 2).m_as("rad") == pytest.approx(swing.m_as("rad"))
