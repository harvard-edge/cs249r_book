from pytest import approx

import mlsysim.engine.solvers.interconnect as subject
from mlsysim import Q_
from mlsysim.models.types import Workload


def test_GradientSyncModel():
    # Two 6 MB ring phases (3e6 parameters, two bytes each) follow 3 ms of compute.
    model = Workload(name="small", architecture="dense", parameters=Q_(3e6, "count"))
    r = subject.GradientSyncModel().solve(model, "fp16", {"bus": Q_(2, "GB/s")}, Q_(12, "ms"), compute_speedup=4)
    assert r.step_times["bus"].m_as("ms") == approx(3 + 6)
    assert r.sync_bytes.m_as("MB") == approx(12)


def test_AlphaBetaModel():
    # At 4 KB per microsecond a 20 KB message needs five ticks after startup.
    r = subject.AlphaBetaModel().solve({"bus": Q_(3, "us")}, {"bus": Q_(4, "GB/s")}, {"msg": Q_(20, "kB")})
    assert r.times["bus"]["msg"].m_as("us") == approx(3 + 5)
    assert r.transmission_times["bus"]["msg"].m_as("us") == approx(5)


def test_IncastModel():
    # Each microsecond brings 12 KB and drains 5 KB.
    r = subject.IncastModel().solve(3, Q_(4, "GB/s"), Q_(5, "GB/s"), Q_(21, "kB"), Q_(8, "us"))
    assert r.overflow_time.m_as("us") == approx(3)
    assert r.drain_time.m_as("us") == approx(21 / 5)
