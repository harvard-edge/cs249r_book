from pytest import approx

import mlsysim.physics.robotics.learning as subject
from mlsysim import Q_


def test_calc_discount_effective_horizon():
    # Sum the first hundred discounted rewards, with a negligible tail.
    assert subject.calc_discount_effective_horizon(0.6) == approx(sum(0.6**i for i in range(100)))


def test_calc_discounted_weight():
    # Three quarters retained twice leaves nine sixteenths.
    assert subject.calc_discounted_weight(0.75, 2) == approx(9 / 16)


def test_calc_discount_for_retained_weight():
    # Three halvings retain an eighth.
    assert subject.calc_discount_for_retained_weight(3, 0.125) == approx(0.5)


def test_calc_iterative_decoder_latency():
    # Encode once, then pay for three half-millisecond evaluations.
    t = subject.calc_iterative_decoder_latency(Q_(4, "ms"), Q_(500, "us"), 3)
    assert t.m_as("ms") == approx(4 + 0.5 + 0.5 + 0.5)


def test_calc_series_stiffness():
    # At 12 N the springs stretch 2 cm and 3 cm.
    k = subject.calc_series_stiffness(Q_(600, "N/m"), Q_(400, "N/m"))
    assert k.m_as("N/m") == approx(12 / 0.05)


def test_calc_impact_stiffness_for_force():
    # 9 J under a triangular force curve peaking at 90 N spans 20 cm.
    k = subject.calc_impact_stiffness_for_force(Q_(90, "N"), Q_(3, "m/s"), Q_(2, "kg"))
    assert k.m_as("N/m") == approx(90 / 0.2)


def test_calc_penalty_stiffness_from_penetration():
    # Stopping 9 J in 5 cm takes 180 N on average and twice that at peak.
    k = subject.calc_penalty_stiffness_from_penetration(Q_(2, "kg"), Q_(3, "m/s"), Q_(5, "cm"))
    assert k.m_as("N/m") == approx(360 / 0.05)


def test_calc_contact_timescale():
    # At 2 cm displacement acceleration is 8 m/s², matching 20 rad/s oscillation.
    assert subject.calc_contact_timescale(Q_(3, "kg"), Q_(1200, "N/m")).m_as("ms") == approx(1000 / 20)
