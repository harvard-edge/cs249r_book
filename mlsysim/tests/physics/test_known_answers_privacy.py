"""Independent examples for privacy."""

import math

import pytest

from mlsysim.physics.privacy import calc_basic_composition, calc_laplace_scale, calc_level_bits


def test_calc_laplace_scale():
    result = calc_laplace_scale(6, 0.25)
    # A six-unit shift spends a quarter of a unit of log likelihood at scale 24.
    assert result == pytest.approx(24)


def test_calc_basic_composition():
    result = calc_basic_composition([0.25, 0.5, 0.125])
    # The privacy spends use two, four and one eighths of the budget.
    assert result == pytest.approx(7 / 8)


def test_calc_level_bits():
    result = calc_level_bits(12)
    # Choose one of three groups then use two bits for one of four members.
    assert result == pytest.approx(math.log(3, 2) + 2)
