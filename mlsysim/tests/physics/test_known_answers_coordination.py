from itertools import permutations

import mlsysim.physics.coordination as coordination


def test_full_mesh_deliveries():
    # Each ordered pair of distinct workers gets a delivery.
    assert coordination.calc_full_mesh_deliveries(5) == len(list(permutations(range(5), 2)))


def test_supervisor_deliveries():
    # Five assignments go out and five reports come back.
    assert coordination.calc_supervisor_deliveries(5) == 5 + 5
