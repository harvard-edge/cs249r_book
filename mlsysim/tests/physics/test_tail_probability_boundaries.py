"""Discrete and exponential tail checks at attainable, limiting, and rare inputs."""

from decimal import Decimal, localcontext
import math

import pytest
from scipy.special import gammaincinv
from scipy.stats import gamma, poisson

from mlsysim import Q_
from mlsysim.physics.statistics import (
    calc_cross_entropy_exponential_proposal,
    calc_importance_sampling_exponential,
    calc_optimal_exponential_proposal_mean,
    calc_poisson_exact_interval,
    calc_poisson_mean_for_reserve,
    calc_poisson_reserve,
    calc_poisson_tail,
)
from mlsysim.solvers import ExponentialRareEventModel, FailureIntervalModel, ZeroFailureModel


@pytest.mark.parametrize("mean", [800, 999999, 10**6, 10**8])
def test_large_poisson_transition_and_strict_integer_reserve(mean):
    for k in (mean - math.isqrt(mean), mean, mean + math.isqrt(mean)):
        assert calc_poisson_tail(mean, k) == pytest.approx(poisson.sf(k - 1, mean), rel=1e-10, abs=0)
    target = 0.001
    reserve = calc_poisson_reserve(mean, target)
    assert poisson.sf(reserve - 1, mean) < target <= poisson.sf(reserve - 2, mean)
    lo, hi = calc_poisson_exact_interval(mean)
    assert (lo, hi) == pytest.approx((gamma.ppf(0.025, mean), gamma.isf(0.025, mean + 1)), rel=1e-10)


def test_large_poisson_far_tail_against_normalized_neighboring_masses():
    # Each neighboring pair obeys p(k+1)/p(k) = mean/(k+1). Normalize
    # a window of masses relative to the mode, summing well past the tail.
    mean = 10**8
    sigma = math.isqrt(mean)
    upper, lower = [1.0], []
    weight = 1.0
    for offset in range(1, 14 * sigma + 1):
        upper.append(upper[-1] * mean / (mean + offset))
        weight *= (mean - offset + 1) / mean
        lower.append(weight)
    expected = math.fsum(upper[8 * sigma:]) / (math.fsum(upper) + math.fsum(lower))
    assert calc_poisson_tail(mean, mean + 8 * sigma) == pytest.approx(expected, rel=1e-11, abs=0)


@pytest.mark.parametrize("target", [1e-7, 1e-40, 1e-160, 1e-300, math.ulp(0.0), math.nextafter(1, 0)])
def test_poisson_inverse_at_probability_boundaries(target):
    # For one event, the waiting time is exponential; for k events it has
    # the Erlang(k,1) distribution. Probe both inverses independently.
    assert calc_poisson_mean_for_reserve(1, target) == -math.log1p(-target)
    for reserve in (2, 5, 19):
        expected = gammaincinv(reserve, target)
        assert calc_poisson_mean_for_reserve(reserve, target) == pytest.approx(expected, rel=1e-12, abs=0)
    if target >= 1e-300:
        lo, _ = calc_poisson_exact_interval(1, target)
        assert lo == -math.log1p(-target / 2)


@pytest.mark.parametrize("count", [1.5, 0.5, True, math.nan, math.inf])
def test_poisson_counts_have_integer_domain(count):
    with pytest.raises(ValueError, match="integer"):
        calc_poisson_tail(0.7, count)
    with pytest.raises(ValueError, match="integer"):
        calc_poisson_mean_for_reserve(count, 0.1)
    with pytest.raises(ValueError, match="integer"):
        calc_poisson_mean_for_reserve(1, 0.1, iterations=count)
    with pytest.raises(ValueError, match="integer"):
        calc_poisson_exact_interval(count)


def test_cross_entropy_population_limit_and_reachable_neighbor():
    with pytest.raises(ValueError, match="cannot reach"):
        calc_cross_entropy_exponential_proposal(10, 1, 0.5)
    result = calc_cross_entropy_exponential_proposal(2, 1, 0.5)
    assert result["levels"][-1] == 2 and result["proposal_mean"] == 3


@pytest.mark.parametrize("threshold", [30, 38, 400])
def test_rare_exponential_budget_is_first_count_meeting_confidence(threshold):
    r = ExponentialRareEventModel().solve(Q_(threshold, "ms"), Q_("0.001 s"), 0.1, 0.1, 0.95)
    with localcontext() as ctx:
        ctx.prec = 500
        survival = 1 - Decimal.from_float(r.failure_probability)
        tail = 1 - Decimal.from_float(0.95)
        n = r.zero_failure_runs
        assert survival**n <= tail < survival**(n - 1)
    # Scale between the analytic conditional second moment and P^2 without
    # storing either small probability in binary floating point.
    with localcontext() as ctx:
        ctx.prec = 80
        eta = 1 / Decimal(threshold + 1)
        expected = (eta * threshold).exp() / (eta * (2 - eta)) - 1
    assert r.relative_variance == pytest.approx(float(expected), rel=1e-13)


def test_optimal_proposal_for_near_zero_threshold_and_equal_unit_scales():
    assert calc_optimal_exponential_proposal_mean(1e-20, 1) == pytest.approx(1)
    ordinary = calc_importance_sampling_exponential(2, 1, 2.5)
    for scale in (1e-200, 1e200):
        scaled = calc_importance_sampling_exponential(2 * scale, scale, 2.5 * scale)
        assert scaled == pytest.approx(ordinary)


def test_zero_exposure_rate_and_rare_binomial_bound():
    interval = FailureIntervalModel().solve(Q_("1000 h"), 100, Q_("0 day"))
    assert interval.expected_failures == 0
    assert interval.failures_per_day == pytest.approx(24 / (1000 / 100))
    result = ZeroFailureModel().solve(10**18, 0.95, 1e-18)
    with localcontext() as ctx:
        ctx.prec = 80
        alpha = 1 - Decimal.from_float(0.95)
        bound = 1 - alpha ** (1 / Decimal(10**18))
        target_survival = 1 - Decimal.from_float(1e-18)
        assert result.rate_upper_exact == pytest.approx(float(bound), rel=1e-14, abs=0)
        n = result.trials_for_target
        assert target_survival**n <= alpha < target_survival**(n - 1)
