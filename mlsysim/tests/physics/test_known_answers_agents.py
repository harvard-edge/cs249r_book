from itertools import product

from pytest import approx

import mlsysim.physics.agents as agents
from mlsysim.core.units import Q_


def test_setup_share():
    # Two seconds of an eight second run are setup.
    assert agents.calc_setup_share(Q_(2, "s"), Q_(6000, "ms")) == approx(2 / 8)


def test_work_for_setup_cap():
    # A fifth for setup leaves four equal shares for work.
    assert agents.calc_work_for_setup_cap(Q_(3, "s"), 0.2).to("s").magnitude == approx(4 * 3)


def test_split_straddle():
    # One of four equally likely outcomes assigns each attempt to training.
    counts = [row.count(2) for row in product(range(4), repeat=3)]
    assert agents.calc_split_straddle(0.25, 3) == approx(sum(0 < n < 3 for n in counts) / len(counts))


def test_cost_per_rejection():
    # Four checks costing six dollars each yield one rejection on average.
    assert agents.calc_cost_per_rejection(Q_(6, "USD"), 0.75).to("USD").magnitude == approx(4 * 6)
