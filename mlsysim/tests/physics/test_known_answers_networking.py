"""Spherical distances."""

import math

import pytest

from mlsysim.physics import networking


def test_great_circle_distance():
    # Opposite meridians meet at the pole, 30 and 60 degrees away.
    arc = networking.calc_great_circle_distance(60, -40, 30, 140)
    assert arc.m_as("km") == pytest.approx(math.tau * 6371 / 4)
