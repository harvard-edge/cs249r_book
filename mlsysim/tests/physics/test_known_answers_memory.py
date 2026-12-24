"""Layer and tensor accounting."""

import pytest

from mlsysim.physics import memory


def test_checkpoint_memory_units():
    # Replay spans 3, 3, 3 and 2 layers on average over four saved inputs.
    assert memory.calc_checkpoint_memory_units(11, 4) == pytest.approx(4 + sum([3, 3, 3, 2]) / 4)


def test_update_step_traffic():
    # Four weight transfers (three reads), two transfers of each other tensor.
    assert memory.calc_update_step_traffic(2, 3, 7, 5) == (8 + 6 + 14 + 10, 6)


def test_sparse_breakeven_zero_share():
    # Ten dense entries cost 20 bytes, enough for four indexed entries.
    assert memory.calc_sparse_breakeven_zero_share(2, 5) == pytest.approx(6 / 10)
