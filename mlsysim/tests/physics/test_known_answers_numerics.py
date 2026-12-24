import math

from pytest import approx

import mlsysim.physics.numerics as numerics


def test_float_round():
    # With two fraction bits the neighbors are -40 and -48. The tie favors even -48.
    assert numerics.calc_float_round(-44, 4, 2) == -48


def test_int_max():
    # The largest signed six-bit pattern has a clear sign bit.
    assert numerics.calc_int_max(6) == 0b011111


def test_repeated_add():
    # Eleven and fifteen tie upward to even significands. Nineteen rounds to twenty.
    assert numerics.calc_repeated_add(8, 3, 3, 4, 2) == [8, 12, 16, 20]


def test_float_decimal_digits():
    # Three fraction bits plus the hidden bit give sixteen distinguishable four-bit patterns.
    assert numerics.calc_float_decimal_digits(3) == approx(math.log10(16))


def test_symmetric_scale():
    # Seven positive codes cover the interval up to 21.
    assert numerics.calc_symmetric_scale(21, 4) == approx(3)


def test_accumulator_headroom():
    # Count seven-squared products that fit up to the signed nine-bit ceiling.
    assert numerics.calc_accumulator_headroom(4, 9) == len(range(49, 256, 49))


def test_accumulator_headroom_never_counts_an_overflowing_product():
    # Two-bit operands reach at most 1, and a signed byte holds sums up to 127.
    assert numerics.calc_accumulator_headroom(2, 8) == 127
