from pytest import approx

import mlsysim.engine.solvers.storage as subject
from mlsysim import Q_


def test_TieredCheckpointModel():
    # Four parallel writers each save 6 GB in 3 s. The shared drain sees all 24 GB.
    r = subject.TieredCheckpointModel().solve(Q_(24, "GB"), 4, Q_(2, "GB/s"), Q_(3, "GB/s"), Q_(20, "s"))
    assert r.pause_fraction == approx(3 / 20)
    assert r.drain_time.m_as("s") == approx(8)
    faster = subject.TieredCheckpointModel().solve(Q_(24, "GB"), 4, Q_(2, "GB/s"), Q_(6, "GB/s"), Q_(20, "s"))
    assert faster.drain_time < r.drain_time
    assert faster.local_write_time == r.local_write_time


def test_CheckpointStormModel():
    # Three copies serialize at 2.5 seconds each.
    r = subject.CheckpointStormModel().solve(Q_(10, "GB"), 3, Q_(4, "GB/s"))
    assert r.storm_time.m_as("s") == approx(2.5 + 2.5 + 2.5)
    assert r.slowdown == approx(3)


def test_InputDemandModel():
    # Four workers each consume 15 MB per active step, active for two of eight steps.
    r = subject.InputDemandModel().solve(4, 5, Q_(3, "MB"), Q_(200, "ms"), 0.25)
    assert r.bandwidth.m_as("MB/s") == approx(120 / 1.6)


def test_TieredCacheModel():
    # Six hot GB take one second and two cold GB take two seconds.
    r = subject.TieredCacheModel().solve(0.75, hot_bandwidth=Q_(6, "GB/s"), miss_bandwidth=Q_(1000, "MB/s"))
    assert r.delivered_rate.m_as("GB/s") == approx(8 / 3)


def test_HostIoCpuModel():
    # Each thousand requests consumes 3 and 7 ms of CPU time respectively.
    r = subject.HostIoCpuModel().solve(20000, {"read": Q_(3, "us"), "write": Q_(7, "us")})
    assert r.cpu_seconds_per_second == approx({"read": 0.06, "write": 0.14})


def test_ObjectStorageBillModel():
    # Thirty GB-days, forty GB exported, and two and a half fee units.
    r = subject.ObjectStorageBillModel().solve(
        Q_(10, "GB"),
        Q_(0.2, "USD/GB/day"),
        Q_(3, "day"),
        Q_(0.5, "USD/GB"),
        4,
        250,
        Q_(2, "USD"),
        100,
        Q_(0.3, "USD/GB"),
    )
    assert r.storage_cost == approx(30 * 0.2)
    assert r.egress_cost == approx(40 * 0.5)
    assert r.request_cost == approx(2.5 * 2)
    assert r.archive_restore_cost == approx(3 + 5)


def test_UtilizationLossModel():
    # A quarter of four devices is idle for 36 hours.
    r = subject.UtilizationLossModel().solve(4, Q_(3, "USD/hour"), 0.85, 0.6, Q_(36, "hour"))
    assert r.loss_total == approx(36 * 3)


def test_SyntheticFootprintModel():
    # Write 10 GB with metadata and reread only the 8 GB payload three times.
    r = subject.SyntheticFootprintModel().solve(Q_(8, "GB"), 0.25, 3)
    assert r.stored_bytes.m_as("GB") == approx(10)
    assert r.pipeline_bytes.m_as("GB") == approx(10 + 8 + 8 + 8)
