"""Time and storage budgets."""

import pytest

from mlsysim import Q_
from mlsysim.physics import reliability


def test_downtime():
    # Five minutes out of each hundred are unavailable.
    assert reliability.calc_downtime(0.95, Q_(5, "hour")).m_as("minute") == pytest.approx(15)


def test_error_budget_spent():
    # Triple burn for eight hours consumes a day of a ten-day budget.
    assert reliability.calc_error_budget_spent(3, Q_(8, "hour"), Q_(10, "day")) == pytest.approx(0.1)


def test_group_commit_waits():
    # Four writers share 6 ms of service, the earliest waits another 8 ms.
    waits = reliability.calc_group_commit_waits(Q_(8, "ms"), Q_(6000, "us"), 4)
    assert [w.m_as("ms") for w in waits] == pytest.approx([1.5, 14, 6])


def test_snapshot_write_volume():
    # Five updates add ten bytes per snapshot. Deltas write each byte once.
    full, delta = reliability.calc_snapshot_write_volume(Q_(2, "byte"), 5, 3)
    assert full.m_as("byte") == 10 + 20 + 30
    assert delta.m_as("byte") == 30
