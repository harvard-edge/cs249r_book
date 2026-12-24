"""Binomial intervals and sample planning."""

import pytest
from scipy.stats import binomtest, norm

from mlsysim.engine.solvers.acceptance import BinomialIntervalsModel, ProportionPlanningModel


def test_binomial_intervals():
    # Check the score interval against SciPy and the normal interval at SE .04.
    result = BinomialIntervalsModel().solve(100, [20, 35], 0.9)
    assert result.wilson[35] == pytest.approx(tuple(binomtest(35, 100).proportion_ci(0.9, method="wilson")))
    assert result.wald[20] == pytest.approx(norm.interval(0.9, loc=0.2, scale=0.04))


def test_proportion_planning():
    # 6.9 successes round to seven. Search for the first count meeting the width.
    result = ProportionPlanningModel().solve(0.3, 23, 0.08, [0.05], 2, 0.8, 0.9)
    lo, hi = binomtest(7, 23).proportion_ci(0.9, method="wilson")
    assert result.wilson_half_width == pytest.approx((hi - lo) / 2)
    assert result.samples_for_target == next(n for n in range(2, 200) if norm.ppf(0.95) * (0.21 / n) ** 0.5 <= 0.08)
    # A difference of independent indicators has variance .42 under the null.
    assert result.per_arm[0.05] == pytest.approx(0.42 / (0.05 / 2.8) ** 2)
