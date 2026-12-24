"""Independent examples for perception."""

import math

import pytest

from mlsysim import Q_
from mlsysim.engine.solvers.perception import ThermalExpansionModel, VisibilityRangeModel


def test_visibility_range():
    result = VisibilityRangeModel().solve(Q_(math.log(2), "1/m"), 0.125)
    # Contrast halves every meter and reaches one eighth after three meters.
    assert result.visibility_range.m_as("m") == pytest.approx(3)


def test_thermal_expansion():
    result = ThermalExpansionModel().solve(Q_(0.000020, "1/K"), Q_(3, "m"), Q_(40, "K"))
    # Each meter grows 20 micrometers per kelvin, or 800 micrometers over the interval.
    assert result.expansion.m_as("mm") == pytest.approx(2.4)
