"""Counts derived from ratios round correctly on both sides of an exact boundary."""

import math
from fractions import Fraction

import numpy as np
import pytest

from mlsysim import Q_
from mlsysim.core._rounding import ceil_count, floor_count
from mlsysim.physics.agents import (
    calc_injection_exposure,
    calc_injection_read_budget,
    calc_pass_at_k_unbiased,
    calc_pass_pow_k_unbiased,
)
from mlsysim.physics.robotics.learning import calc_max_decoder_evaluations
from mlsysim.physics.statistics import (
    calc_clopper_pearson_interval,
    calc_samples_for_half_width,
    calc_split_conformal_rank,
    calc_wilson_clean_runs,
    calc_wilson_interval,
)
from mlsysim.solvers import ReferentSetModel, ReplayBufferModel


def test_counts_match_exact_decimal_arithmetic():
    """Every k ms horizon at every rate from 1 to 400 Hz, against exact fractions."""
    for ms in range(1, 120):
        for hz in range(1, 401, 7):
            exact = Fraction(ms, 1000) * hz
            assert ceil_count(ms / 1000 * hz) == math.ceil(exact)
            assert floor_count(ms / 1000 * hz) == math.floor(exact)


def test_real_margins_are_not_rounded_away():
    assert ReplayBufferModel().solve(Q_(0.035, "s"), Q_(200, "Hz")).slots == 7
    assert ReplayBufferModel().solve(Q_(1.00000000001, "s"), Q_(10, "Hz")).slots == 11
    assert calc_max_decoder_evaluations(Q_(2.9999999999999, "ms"), Q_(1, "ms"), Q_(1, "ms")) == 1
    assert calc_samples_for_half_width(0.5, 0.05, 1) == 100
    assert calc_samples_for_half_width(0.5, 0.04999999999999, 1) == 101
    assert calc_split_conformal_rank(19, 0.05) == 19
    assert calc_split_conformal_rank(19, 0.0499999999999) == 20
    result = ReferentSetModel().solve([0.5000000000001, 0.4999999999999], 99, 0.1, 0.5)
    assert result.set_size == 1 and not result.refuse


@pytest.mark.parametrize("target,reads", [(0.19, 2), (0.18999999999999, 1)])
def test_read_budget_stays_under_its_ceiling(target, reads):
    assert calc_injection_read_budget(0.1, target) == reads
    assert calc_injection_exposure(0.1, reads) <= target * (1 + 1e-15) < calc_injection_exposure(0.1, reads + 1)


@pytest.mark.parametrize("target", [0.01, 0.05, 0.1, 0.2, 0.25])
@pytest.mark.parametrize("z", [1, 1.96, 2, 3])
def test_wilson_clean_runs_is_the_smallest_count_strictly_under_the_target(target, z):
    n = calc_wilson_clean_runs(target, z)
    limit = Fraction(str(target))
    square = Fraction(str(z)) ** 2
    assert square / (n + square) < limit <= square / (n - 1 + square)
    assert calc_wilson_interval(0, n, z)[1] < target


def test_impossible_pass_counts_and_angular_rates_raise():
    with pytest.raises(ValueError):
        calc_pass_pow_k_unbiased(2, 3, 1)
    with pytest.raises(ValueError):
        ReplayBufferModel().solve(Q_(1, "s"), Q_(600, "rpm"))


def test_exposure_accepts_scalars_and_curves():
    reads = np.array([0, 1, 10, 100])
    expected = [1 - 0.99**n for n in reads]
    assert calc_injection_exposure(0.01, reads) == pytest.approx(expected)
    assert [calc_injection_exposure(0.01, int(n)) for n in reads] == pytest.approx(expected)
    assert calc_injection_exposure(1.0, 0) == 0 and calc_injection_exposure(1.0, 3) == 1
    assert calc_injection_exposure(1e-18, 10) == pytest.approx(1e-17)


def test_exposure_curves_keep_tiny_rates():
    # 1 - (1 - 1e-9)**1e9 = 1 - 1/e to nine digits.
    rate = np.array([1e-9], dtype=np.float32)
    assert calc_injection_exposure(rate, 10**9) == pytest.approx(1 - np.exp(-1), rel=1e-6)
    assert calc_injection_exposure(np.array([1.0, 0.0]), np.array([0, 5])).tolist() == [0, 0]
    assert calc_injection_exposure(1.0, np.array([0, 1, 2])).tolist() == [0, 1, 1]


def test_a_real_half_unit_is_not_rounding_error():
    assert ceil_count(10.0**15 + 0.5) == 10**15 + 1
    assert floor_count(10.0**15 + 0.5) == 10**15


def test_small_sampling_probability_and_numpy_ranks():
    assert calc_pass_at_k_unbiased(10**17, 1, 1) == 1e-17
    assert calc_split_conformal_rank(np.int8(127), 0.5) == 64


def test_a_difference_keeps_its_whole_count_in_every_unit():
    # 2 s - 1.999 s leaves exactly one 1 ms slot.
    for budget in ("2 s", "2000 ms"):
        assert calc_max_decoder_evaluations(Q_(budget), Q_("1999 ms"), Q_("1 ms")) == 1


def test_plans_near_certainty_match_exact_decimals():
    for k in range(1, 10000, 37):
        p = Fraction(k, 10000)
        exact = math.ceil(p * (1 - p) * 10**8)
        assert calc_samples_for_half_width(k / 10000, 0.0001, 1) == exact, k
        assert calc_split_conformal_rank(9999, k / 10000) == 10000 - k
        assert calc_wilson_clean_runs(k / 10000, 1) == math.floor((1 - p) / p) + 1


def test_exposure_rejects_impossible_shares():
    for share, reads in ((-0.1, 2), ([0.1, 1.1], 2), (0.1, [1, -1]), (float("nan"), 1)):
        with pytest.raises(ValueError):
            calc_injection_exposure(share, reads)


def test_exact_interval_rejects_half_a_success():
    with pytest.raises(ValueError, match="whole"):
        calc_clopper_pearson_interval(0.5, 2, 0.9)


def test_read_budget_and_fairness_plan_match_exact_decimals():
    from mlsysim.physics.fairness import calc_gap_samples_per_group

    for tenths in range(1, 10):
        q = Fraction(tenths, 10)
        for reads in range(1, 9):
            assert calc_injection_read_budget(float(q), float(1 - (1 - q) ** reads)) == reads
    assert calc_injection_read_budget(0.96, 0.9984) == 2
    for k in range(1, 1000, 7):
        p = Fraction(k, 1000)
        assert calc_gap_samples_per_group(k / 1000, 0.01, 1) == math.ceil(2 * p * (1 - p) * 10**4), k
