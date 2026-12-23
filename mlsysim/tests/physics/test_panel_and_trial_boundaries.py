"""Compare reviewer votes and whole-trial confidence bounds to exact event counts."""

import math
from fractions import Fraction
from statistics import NormalDist

import pytest

from mlsysim import Scenarios
from mlsysim.physics.coordination import calc_beta_binomial_pmf, calc_beta_tail
from mlsysim.physics.robotics.assurance import calc_zero_failure_sample_size


@pytest.mark.parametrize("correlation", [0.4, 1e-8, 1e-15, 1e-320])
def test_beta_binomial_votes_match_sequential_conditioning(correlation):
    case = Scenarios.FiveCorrelatedReviewers.variant(correlation=correlation)
    mean = Fraction(case.false_approval)
    rho = Fraction(correlation)
    # After k yes votes in j draws, the shared beta propensity has posterior
    # mean (a+k)/(a+b+j). Enumerate complete panels one draw at a time.
    probabilities = [Fraction(1)]
    for j in range(case.reviewers):
        updated = [Fraction(0)] * (len(probabilities) + 1)
        for k, mass in enumerate(probabilities):
            yes = (mean * (1 - rho) + k * rho) / (1 - rho + j * rho)
            updated[k] += mass * (1 - yes)
            updated[k + 1] += mass * yes
        probabilities = updated
    actual = calc_beta_binomial_pmf(case.reviewers, case.false_approval, correlation)
    assert actual == pytest.approx([float(p) for p in probabilities], rel=1e-13, abs=0)
    assert case.correlated_majority(case.reviewers) == pytest.approx(float(sum(probabilities[3:])))
    assert math.fsum(actual) == pytest.approx(1)


def test_large_panel_and_asymptotic_floor_keep_representable_error_probabilities():
    # Each voter has one approving outcome and seven rejecting outcomes.
    case = Scenarios.FiveCorrelatedReviewers.variant(false_approval=1 / 8)
    n = 999
    count = sum(math.comb(n, k) * 7 ** (n - k) for k in range(n // 2 + 1, n + 1))
    expected = float(Fraction(count, 8**n))
    assert case.independent_majority(n) == pytest.approx(expected, rel=2e-12, abs=0)

    pytest.importorskip("scipy.special")
    # The beta(1,b) survival probability at 1/2 is exactly (1/2)**b.
    b = 60
    case = case.variant(false_approval=1 / (1 + b), correlation=1 / (2 + b))
    assert case.floor == pytest.approx(0.5**b, rel=2e-13, abs=0)


@pytest.mark.parametrize("confidence", [1e-30, math.nextafter(0.75, 0), 0.75, math.nextafter(0.75, 1)])
def test_all_success_trials_are_sufficient_and_minimal(confidence):
    n = calc_zero_failure_sample_size(0.5, confidence)
    target = Fraction(1, 2)
    assert 1 - target**n >= Fraction(confidence)
    assert n >= 1 and 1 - target ** (n - 1) < Fraction(confidence)


def test_overflowing_beta_shapes_preserve_bounds_and_centered_tail():
    pytest.importorskip("scipy.special")
    rho = 2.0**-1029
    for threshold, expected in [(0, 1), (0.25, 1), (0.5, 0.5), (0.75, 0), (1, 0)]:
        assert calc_beta_tail(0.5, rho, threshold) == expected
    # Exact binary inputs put the threshold one standard deviation from the
    # mean (up to 1 - mean). Both gamma shapes exceed 1e24 here.
    mean = 2.0**-929
    delta = 2.0**-979
    assert calc_beta_tail(mean, rho, mean) == 0.5
    for sign in (1, -1):
        expected = NormalDist().cdf(-sign)
        assert calc_beta_tail(mean, rho, mean + sign * delta) == pytest.approx(expected, rel=0, abs=2e-12)
    with pytest.raises(ArithmeticError, match="numerical range"):
        calc_beta_tail(1e-300, rho, 1e-300)
