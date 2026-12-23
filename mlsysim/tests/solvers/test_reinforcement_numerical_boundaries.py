"""Check tied rollout groups, fork resolution, and whole-worker provisioning."""

import math
from decimal import Decimal

import pytest

from mlsysim import Q_
from mlsysim.solvers import ForkValueModel, GroupCoefficientsModel, VerifierPoolModel


@pytest.mark.parametrize("bessel", [False, True])
def test_identical_rewards_have_no_contrast(bessel):
    rewards = [0.1] * 3
    model = GroupCoefficientsModel()
    with pytest.raises(ZeroDivisionError):
        model.solve(rewards, stabilizer=0, bessel=bessel)
    result = model.solve(rewards, stabilizer=1e-18, bessel=bessel)
    assert result.mean == rewards[0]
    assert result.std == 0
    assert result.coefficients == [0] * len(rewards)


@pytest.mark.parametrize("k", [18, 50])
@pytest.mark.parametrize("offset", [-1, 0, 1])
def test_fork_resolution_includes_equality_in_either_direction(k, offset):
    # The difference bound is sqrt(1/(2k)). Choose counts on either side of twice that bound.
    threshold = math.sqrt(2 / k)
    passes = round(k * threshold) + offset
    for before, after in [(0, passes), (passes, 0)]:
        result = ForkValueModel().solve(k, before, after)
        assert result.resolution_threshold == pytest.approx(threshold)
        assert result.resolved == (offset >= 0)


def test_empty_fork_does_not_define_a_pass_fraction():
    with pytest.raises(ValueError):
        ForkValueModel().solve(0, 0, 0)


@pytest.mark.parametrize("unit", ["ms", "s"])
@pytest.mark.parametrize("trials", [1, 3])
@pytest.mark.parametrize("trial_ms", [99, 100, 101])
def test_verifier_pool_provisions_the_smallest_sufficient_integer(trials, trial_ms, unit):
    trajectories, interval_ms, target = 3, 1000, Decimal("0.3")
    trial_time = Q_(trial_ms, "ms").to(unit)
    result = VerifierPoolModel().solve(trajectories, Q_(interval_ms, "ms"), trials, trial_time, float(target))
    demand = trajectories * trials * trial_ms
    capacity = interval_ms * target
    assert (result.slots - 1) * capacity < demand <= result.slots * capacity
    assert result.utilization <= float(target)
    assert result.utilization == pytest.approx(result.busy / result.slots)


def test_tighter_target_than_an_exact_fit_requires_another_worker():
    model = VerifierPoolModel()
    interval, duration, target = Q_("1 s"), Q_("0.1 s"), 0.3
    exact = model.solve(3, interval, 1, duration, target)
    tighter = model.solve(3, interval, 1, duration, math.nextafter(target, 0))
    assert tighter.slots == exact.slots + 1


@pytest.mark.parametrize("target", [0, 1.1])
def test_verifier_pool_requires_a_feasible_busy_fraction(target):
    with pytest.raises(ValueError, match="target_utilization"):
        VerifierPoolModel().solve(3, Q_("1 s"), 1, Q_("0.1 s"), target)
