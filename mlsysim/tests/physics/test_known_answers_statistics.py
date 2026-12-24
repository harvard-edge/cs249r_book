"""Independent checks of sampling, uncertainty, and distribution distances."""

import math
from statistics import NormalDist

import pytest
from scipy.integrate import quad
from scipy.stats import fisher_exact, t

from mlsysim.physics import statistics as stats


def test_fit_exponential_growth():
    # A decade every two steps, starting at ten at the origin.
    fit = stats.fit_exponential_growth([2, 4, 8], [100, 1000, 100000], period=3)
    assert fit == pytest.approx((10**1.5, 0.5, 1))


def test_chance_agreement():
    # Enumerate independent draws with replacement.
    labels = "aaabbc"
    matches = sum(a == b for a in labels for b in labels)
    assert stats.calc_chance_agreement([3 / 6, 2 / 6, 1 / 6]) == pytest.approx(matches / 36)


def test_ks_normal_location_shift():
    # Equal-width densities cross midway between their means.
    gap = NormalDist(-3, 2).cdf(-1) - NormalDist(1, 2).cdf(-1)
    assert stats.calc_ks_normal_location_shift(-2) == pytest.approx(gap)


def test_effective_sample_size():
    # Sum the AR correlations on both sides of a central observation.
    inflation = 1 + 2 * sum(0.6**lag for lag in range(1, 100))
    assert stats.calc_effective_sample_size(120, 0.6) == pytest.approx(120 / inflation)


def test_behavior_cloning_cost_bound():
    # Ten opportunities at 2% risk give a 20% union bound on losing all ten steps.
    assert stats.calc_behavior_cloning_cost_bound(10, 0.02) == pytest.approx(0.2 * 10)


def test_dagger_cost_bound():
    # Two expected mistakes, each costing three steps to recover.
    assert stats.calc_dagger_cost_bound(20, 0.1, 3) == pytest.approx(2 * 3)


def test_cdf_quantile():
    # The fourth of ten observations ends the second bin.
    values, cdf = [3, 7, 12], [0.2, 0.4, 1.0]
    assert stats.calc_cdf_quantile(values, cdf, 0.4) == 7
    assert stats.calc_cdf_quantile(values, cdf, 0.41) == 12


def test_sample_collection_time():
    # A quarter of 40 requests/s delivers ten observations per second.
    assert stats.calc_sample_collection_time(75, 40, 0.25) == pytest.approx(75 / 10)
    assert stats.calc_sample_collection_time(75, 40, 0.5) < 75 / 10


def test_gaussian_kl_terms():
    # Peak density ratio, squared offsets at P's two sigma points, twice Q's variance.
    p, q = NormalDist(3, 2), NormalDist(6, 4)
    terms = stats.calc_gaussian_kl_terms(3, 2, 6, 4)
    assert terms == pytest.approx((math.log(p.pdf(3) / q.pdf(6)), (25 + 1) / 2, 2 * 16))


def test_gaussian_kl():
    # Integrate the log density ratio over twelve standard deviations each way.
    p, q = NormalDist(3, 2), NormalDist(6, 4)
    expected, _ = quad(lambda x: p.pdf(x) * math.log(p.pdf(x) / q.pdf(x)), -21, 27)
    assert stats.calc_gaussian_kl(3, 2, 6, 4) == pytest.approx(expected)


def test_smoothing_radius():
    # Set the class probability to the mass below a known radius.
    probability = NormalDist(0, 3).cdf(5)
    assert stats.calc_smoothing_radius(3, probability) == pytest.approx(5)


def test_linf_corner_l2():
    # A corner has every coordinate at a signed bound.
    assert stats.calc_linf_corner_l2(0.3, 5) == pytest.approx(math.hypot(0.3, -0.3, 0.3, 0.3, -0.3))


def test_fisher_exact_two_sided():
    # SciPy sums both tails conditional on the margins.
    expected = fisher_exact([[2, 8], [7, 3]]).pvalue
    assert stats.calc_fisher_exact_two_sided(2, 8, 7, 3) == pytest.approx(expected)


def test_wald_interval():
    # At 20% success, the count SD is four in a hundred trials.
    assert stats.calc_wald_interval(20, 100, 2) == pytest.approx((12 / 100, 28 / 100))


def test_within_task_variance():
    # Equally likely tasks with rates .2 and .6 have mean .4 and variance .04.
    expected = (0.16 + 0.24) / 2
    assert stats.calc_within_task_variance(0.4, 0.04) == pytest.approx(expected)


def test_task_averaged_variance():
    # Fifteen observations share task effects in three blocks of five.
    covariances = [0.04 + (0.15 if i == j else 0) for i in range(5) for j in range(5)]
    assert stats.calc_task_averaged_variance(0.04, 0.15, 3, 5) == pytest.approx(3 * sum(covariances) / 15**2)


def test_jensen_shannon_divergence():
    # Entropy gain from mixing the two binary sources equally.
    def entropy(p):
        return -sum(x * math.log(x) for x in (p, 1 - p))

    expected = entropy(0.45) - (entropy(0.2) + entropy(0.7)) / 2
    assert stats.calc_jensen_shannon_divergence([0.2, 0.8], [0.7, 0.3]) == pytest.approx(expected)


def test_mean_half_width():
    # Nine observations with SD six give standard error two.
    upper = t.interval(0.9, df=8, scale=2)[1]
    assert stats.calc_mean_half_width(6, 9, 0.9) == pytest.approx(upper)


def test_samples_per_arm_for_difference():
    # A gap of two spans 2.8 standard errors. Paired independent draws have variance 18.
    assert stats.calc_samples_per_arm_for_difference(3, 2, 1.96, 0.84) == pytest.approx(18 / (2 / 2.8) ** 2)


def test_expected_calibration_error():
    # The bins overpredict by two hits and underpredict by three.
    bins = [(10, 0.8, 0.6), (30, 0.4, 0.5)]
    assert stats.calc_expected_calibration_error(bins) == pytest.approx(5 / 40)


def test_sprt_rejects_error_rates_whose_boundaries_cross():
    with pytest.raises(ValueError, match="cross"):
        stats.calc_sprt_boundaries(0.8, 0.6)
