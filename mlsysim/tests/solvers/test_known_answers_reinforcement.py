"""Independent examples for reinforcement."""

import pytest

from mlsysim import Q_
from mlsysim.engine.solvers.reinforcement import (
    GroupBarrierModel,
    LengthNormalizationModel,
    RatioClipModel,
    RepeatedVerificationModel,
    RolloutSlotCycleModel,
)


def test_length_normalization():
    result = LengthNormalizationModel().solve(4, 10)
    # A reward of 20 gives five per short token versus two per long token.
    assert result.per_token_ratio == pytest.approx(5 / 2)


def test_repeated_verification():
    result = RepeatedVerificationModel().solve(0.25, 0.8, 3, 2)
    # Of 16 wrong answers, four reach check two and one reaches three. Of 125 correct, 64 survive.
    assert result.expected_trials_incorrect == pytest.approx(21 / 16)
    assert result.incorrect_accepted == pytest.approx(1 / 64)
    assert result.correct_rejected == pytest.approx(61 / 125)


def test_ratio_clip():
    result = RatioClipModel().solve(0.25, 0.6)
    # Of 100 outcomes the cap allows 15 more than the original 60.
    assert result.ceiling == pytest.approx(0.75)
    assert result.rise == pytest.approx(0.15)
    assert result.binds is True
    assert not RatioClipModel().solve(0.25, 0.9).binds


def test_rollout_slot_cycle():
    result = RolloutSlotCycleModel().solve(4, 3, Q_(2, "s"), Q_(5, "s"), Q_(4, "s"), Q_(15, "s"), Q_(5, "s"))
    # Work takes 25 seconds. Each slot finishes 120 warm or 90 cold cycles per hour.
    assert result.snapshot_episodes_per_hour == pytest.approx(480)
    assert result.cold_episodes_per_hour == pytest.approx(360)


def test_group_barrier():
    result = GroupBarrierModel().solve([Q_(2, "ms"), Q_(8, "ms"), Q_(4, "ms")])
    # Workers wait six, zero and four ms across 24 worker milliseconds.
    assert result.idle_share == pytest.approx(10 / 24)
