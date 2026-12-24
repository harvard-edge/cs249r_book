from itertools import product

from pytest import approx

import mlsysim.engine.solvers.security as security


def test_injection_exposure():
    # Of eight equally likely outcomes two carry payloads and one escapes screening.
    r = security.InjectionExposureModel().solve(0.25, {"docs": 3}, 0.5, 512)
    rows = list(product(range(8), repeat=3))
    assert r.exposure["docs"] == approx(sum(min(row) < 2 for row in rows) / len(rows))
    assert r.screened_per_cohort["docs"] == approx(sum(0 in row for row in rows))
