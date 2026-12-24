
from pytest import approx

import mlsysim.engine.solvers.durability as durability
from mlsysim.core.units import Q_


def test_group_commit():
    # Four records split the flush work. Only the first waits for collection.
    r = durability.GroupCommitModel().solve(Q_(7, "ms"), Q_(10, "ms"), 4)
    assert r.work_per_record.to("ms").magnitude == approx(2.5)
    assert r.first_wait == Q_(7 + 10, "ms")
    assert r.last_wait == Q_(10, "ms")


def test_snapshot_volume():
    # Snapshots at turns three, six and nine omit two unfinished turns.
    r = durability.SnapshotVolumeModel().solve(11, 3, Q_(2, "byte"))
    assert r.checkpoints == 3
    assert r.full_bytes == Q_(6 + 12 + 18, "byte")
    assert r.delta_bytes == Q_(18, "byte")
    assert r.ratio == approx(36 / 18)


def test_retention_cost():
    # Five eight-byte entries plus sixty workspace bytes cost six dollars per byte over the period.
    r = durability.RetentionCostModel().solve(
        5, Q_(2, "byte"), Q_(6, "byte"), Q_(60, "byte"), Q_(2, "USD/byte/day"), Q_(3, "day"), Q_(800, "USD")
    )
    assert r.log_bytes == Q_(40, "byte")
    assert r.total_bytes == Q_(100, "byte")
    assert r.cost.to("USD").magnitude == approx(600)
    assert r.log_share == approx(240 / 800)
    assert r.attempt_share == approx(600 / 800)
    assert r.workspace_share == approx(0.6)
