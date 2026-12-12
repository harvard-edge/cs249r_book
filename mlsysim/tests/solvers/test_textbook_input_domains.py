"""Inputs that otherwise produce plausible but impossible textbook results."""

import pytest

from mlsysim import Models, Q_
from mlsysim.physics.robotics.control import (
    calc_action_chunk_streaming_amortization,
    calc_chunk_renewal_schedule,
    calc_temporal_ensemble_weights,
)
from mlsysim.solvers import AlignmentMemoryModel, AllToAllDispatchModel, TakeoverBudgetModel


def dispatch(**changes):
    inputs = dict(total_tokens=16, n_devices=2, n_experts=4, hidden_dim=8,
                  bytes_per_element=Q_("2 byte"), alpha=Q_("1 us"), bandwidth=Q_("1 GB/s"))
    return AllToAllDispatchModel().solve(**{**inputs, **changes})


@pytest.mark.parametrize("key,value", [
    ("total_tokens", -1), ("total_tokens", 3.5), ("n_devices", 0), ("n_experts", -2),
    ("hidden_dim", False), ("alpha", Q_("-1 us")), ("alpha", Q_("2 m")),
    ("bytes_per_element", Q_("0 byte")), ("bytes_per_element", Q_("2 token")),
    ("bandwidth", Q_("0 GB/s")), ("bandwidth", Q_("5 Hz")),
    ("receive_skew", -0.2), ("receive_skew", float("inf")),
])
def test_dispatch_rejects_invalid_inputs(key, value):
    with pytest.raises(ValueError, match=key):
        dispatch(**{key: value})


def test_empty_dispatch_still_charges_the_declared_round_startup():
    result = dispatch(total_tokens=0)
    assert result.sent_bytes == Q_("0 byte")
    assert result.injection_bound == Q_("1 us")


def alignment(**changes):
    model = Models.Language.Llama3_8B
    inputs = dict(tp_size=1, pp_size=1, rollout_sequences=1, rollout_tokens=128)
    return AlignmentMemoryModel().solve(model, model, **{**inputs, **changes})


@pytest.mark.parametrize("key,value", [
    ("tp_size", -1), ("pp_size", 0), ("rollout_sequences", 1.5), ("rollout_tokens", -1),
    ("device_memory", Q_("0 GB")), ("device_memory", Q_("100 token")),
])
def test_alignment_rejects_invalid_inputs(key, value):
    with pytest.raises(ValueError, match=key):
        alignment(**{key: value})


def test_empty_rollout_has_no_cached_tokens():
    assert alignment(rollout_sequences=0).kv_cache == Q_("0 byte")


@pytest.mark.parametrize("count", [True, 16.5])
def test_chunk_counts_are_discrete(count):
    with pytest.raises(ValueError, match="chunk_horizon"):
        calc_chunk_renewal_schedule(Q_("10 Hz"), Q_("10 ms"), count, Q_("5 ms"))
    with pytest.raises(ValueError, match="chunk_horizon"):
        calc_action_chunk_streaming_amortization(Q_("1 GB"), Q_("10 GB/s"), count)
    with pytest.raises(ValueError, match="predictions"):
        calc_temporal_ensemble_weights(0.1, count)


@pytest.mark.parametrize("efficiency", [0, -1, 1.1])
def test_sustained_bandwidth_is_positive_and_bounded_by_peak(efficiency):
    with pytest.raises(ValueError, match="bus_efficiency"):
        calc_action_chunk_streaming_amortization(Q_("1 GB"), Q_("10 GB/s"), 4, efficiency)


def takeover(**options):
    return TakeoverBudgetModel().solve(
        Q_("1 m/s"), Q_("0.1 s"), Q_("1 m/s**2"), Q_("2 m"), Q_("0.2 s"), **options
    )


@pytest.mark.parametrize("options,key", [
    (dict(configured_timeout=Q_("1 ms")), "tick"),
    (dict(configured_timeout=Q_("-1 ms"), tick=Q_("1 ms")), "configured_timeout"),
    (dict(configured_timeout=Q_("1 ms"), tick=Q_("0 ms")), "tick"),
    (dict(manual_lease=Q_("1 ms")), "chunk_lease"),
    (dict(manual_lease=Q_("-1 ms"), chunk_lease=Q_("0 ms")), "manual_lease"),
    (dict(chunk_lease=Q_("-1 ms")), "chunk_lease"),
])
def test_takeover_rejects_incomplete_or_negative_timer_inputs(options, key):
    with pytest.raises(ValueError, match=key):
        takeover(**options)


def test_permission_ticks_count_only_complete_intervals():
    assert takeover(tick=Q_("100 ms"), chunk_lease=Q_("20 ms")).timeout_ticks is None
    assert takeover(configured_timeout=Q_("0.3 s"), tick=Q_("100 ms")).timeout_ticks == 3
    assert takeover(configured_timeout=Q_("299.99999999 ms"), tick=Q_("100 ms")).timeout_ticks == 2
