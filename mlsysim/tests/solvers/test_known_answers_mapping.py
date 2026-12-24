from pytest import approx

import mlsysim.engine.solvers.mapping as subject
from mlsysim import Q_


def test_EncoderRateModel():
    # Five frames in a quarter second need 15 GFLOP against a budget of 10.
    r = subject.EncoderRateModel().solve(Q_(3000, "MFLOP"), Q_(20, "Hz"), Q_(40, "GFLOP/s"))
    assert r.shortfall == approx(15 / 10)
