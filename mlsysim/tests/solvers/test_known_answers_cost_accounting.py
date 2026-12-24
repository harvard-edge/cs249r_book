"""Hourly serving costs."""

import pytest

from mlsysim import Q_
from mlsysim.engine.solvers.cost_accounting import DedicatedBreakEvenModel


def test_hourly_costs():
    # A quarter load delivers 2.5 million tokens per hour at either price.
    costs = DedicatedBreakEvenModel.hourly_costs(0.25, Q_(10_000_000, "1/hour"), 8, 12, 3)
    assert costs == pytest.approx((20, 12 + 7.5))
