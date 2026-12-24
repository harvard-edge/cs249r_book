"""Independent examples for communication."""

import pytest

from mlsysim.physics.communication import calc_fat_tree_switches


def test_calc_fat_tree_switches():
    result = calc_fat_tree_switches(6, 3)
    # Six pods each have three edge and three aggregation switches, plus nine cores.
    assert result == pytest.approx(45)
