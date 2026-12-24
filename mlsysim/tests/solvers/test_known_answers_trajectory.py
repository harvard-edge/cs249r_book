from pytest import approx

import mlsysim.engine.solvers.trajectory as subject
from mlsysim import Q_


def test_SpillLimitedStopModel():
    # Half gravity tilts the surface by half the radius, exceeding 15 mm of headroom.
    r = subject.SpillLimitedStopModel().solve(
        Q_(2, "m/s"),
        Q_(0.5, "standard_gravity"),
        Q_(20, "m/s**3"),
        Q_(40, "ms"),
        Q_(3, "m"),
        Q_(60, "mm"),
        Q_(15, "mm"),
    )
    assert r.rise_at_free_deceleration.m_as("mm") == approx(30)
    assert r.spill_deceleration.m_as("standard_gravity") == approx(0.25)


def test_TrajectoryDeadlinesModel():
    # Cruise 35 ms at 2 mm/ms then brake for 80 mm, leaving 10 mm.
    r = subject.TrajectoryDeadlinesModel().solve(
        Q_(2, "ms"),
        50,
        Q_(10, "ms"),
        Q_(12, "ms"),
        Q_(15, "ms"),
        Q_(3, "ms"),
        Q_(4, "ms"),
        Q_(5, "ms"),
        Q_(40, "ms"),
        Q_(90, "ms"),
        Q_(80, "mm"),
        Q_(2, "m/s"),
        Q_(160, "mm"),
        Q_(8, "ms"),
    )
    assert r.preferred_admission.m_as("ms") == approx(30)
    assert r.late_breach.m_as("mm") == approx(16 - 10)


def test_SeamBridgeModel():
    # Tripling shaft speed multiplies kinetic energy by nine. Smoothstep peaks at 1.5 times mean.
    r = subject.SeamBridgeModel().solve(
        3,
        Q_(0.02, "kg*m**2"),
        Q_(8, "N*m"),
        Q_(15, "N*m"),
        Q_(500, "N*m/s"),
        Q_(4, "rad/s"),
        Q_(10, "ms"),
        Q_(200, "ms"),
    )
    assert r.reflected_inertia.m_as("kg*m**2") == approx(0.18)
    assert r.peak_torque.m_as("N*m") == approx(0.18 * 20 * 1.5)
