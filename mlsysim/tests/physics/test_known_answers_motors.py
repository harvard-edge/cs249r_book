import math

from pytest import approx

import mlsysim.physics.motors as motors
from mlsysim.core.units import Q_


def test_copper_resistance_factor():
    # Fifty degrees at four tenths of a percent per degree adds twenty percent.
    assert motors.calc_copper_resistance_factor(Q_(70, "degC"), Q_(0.004, "1/K"), Q_(20, "degC")) == approx(1.2)


def test_first_order_temperature():
    # After two half-lives only a quarter of the initial 80 K gap remains.
    end = motors.calc_first_order_temperature(Q_(6 * math.log(4), "s"), Q_(300, "K"), Q_(380, "K"), Q_(6, "s"))
    assert end.to("K").magnitude == approx(380 - 80 / 4)


def test_voltage_limited_speed():
    # Three amps through four ohms gives a projected drop of 12 cos(30 degrees) volts.
    speed = motors.calc_voltage_limited_speed(Q_(6, "N*m"), Q_(2, "N*m/A"), Q_(4, "ohm"), Q_(24, "V"), Q_(2400, "rpm"))
    assert speed.to("rpm").magnitude == approx(2400 - 1200 * math.cos(math.pi / 6))


def test_inertia_matched_ratio():
    # Five rotor turns per two load turns balance kinetic energies (2 times 25 equals 12.5 times 4).
    assert motors.calc_inertia_matched_ratio(Q_(12.5, "kg*m^2"), Q_(2, "kg*m^2")) == approx(2.5)


def test_peak_normalized_response():
    # At triple gearing torque triples while total inertia rises from two to ten units.
    assert motors.calc_peak_normalized_response(3) == approx(3 * 2 / 10)
    assert motors.calc_peak_normalized_response(1 / 3) == approx(motors.calc_peak_normalized_response(3))


def test_contact_force_rate():
    # In a millisecond the spring compresses three millimeters.
    rate = motors.calc_contact_force_rate(Q_(7, "N/mm"), Q_(3, "m/s"))
    assert rate.to("N/ms").magnitude == approx(3 * 7)
