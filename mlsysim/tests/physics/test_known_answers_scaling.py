"""Power laws with known roots."""

import pytest

from mlsysim import Q_
from mlsysim.physics import scaling


def test_halving_multiple():
    # The fourth root of sixteen is two.
    assert scaling.calc_halving_multiple(0.25) == pytest.approx(16)


def test_compute_optimal_allocation():
    # Five parameters and 20 tokens cost 600 FLOPs at six per pair.
    assert scaling.calc_compute_optimal_allocation(Q_(0.6, "kflop"), 4, 6) == pytest.approx((5, 20))


def test_allocation_growth():
    # A square-root allocation triples, adding twice the original.
    assert scaling.calc_allocation_growth(9, 0.5) == pytest.approx(2)


def test_power_law_factor():
    # The reciprocal square root of 25 is one fifth.
    assert scaling.calc_power_law_factor(25, 0.5) == pytest.approx(0.2)


def test_loss_reduction_compute_multiple():
    # Leaving one quarter of the loss needs a fourfold square root.
    assert scaling.calc_loss_reduction_compute_multiple(0.5, 0.75) == pytest.approx(16)
