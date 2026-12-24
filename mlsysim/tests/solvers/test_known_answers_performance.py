"""Independent examples for performance."""

import pytest

from mlsysim import Q_
from mlsysim.engine.solvers.performance import IronLawModel


def test_iron_law():
    result = IronLawModel().solve(Q_(24, "ms"), Q_(15, "ms"), Q_(3, "ms"), 6, 3)
    # Memory initially dominates. Afterward five ms of compute hides four ms of memory.
    assert result.overlapped_time.m_as("ms") == pytest.approx(27)
    assert result.upgraded_overlapped_time.m_as("ms") == pytest.approx(8)
    assert result.upgraded_sequential_time.m_as("ms") == pytest.approx(12)
