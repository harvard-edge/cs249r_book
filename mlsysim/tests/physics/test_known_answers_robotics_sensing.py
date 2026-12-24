"""Contrast attenuation."""

import math

import pytest

from mlsysim import Q_
from mlsysim.physics.robotics import sensing


def test_contrast_visibility_range():
    # Two e-folds per kilometer take 1.5 km to reach three e-folds.
    distance = sensing.calc_contrast_visibility_range(Q_(2, "1/km"), math.exp(-3))
    assert distance.m_as("m") == pytest.approx(1500)
