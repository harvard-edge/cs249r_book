"""Constructed agent traces with independently enumerated charges and checkpoint ages."""

import pytest

from mlsysim import Q_
from mlsysim.solvers import CheckpointTraceModel, CompactionPaybackModel, ModelCascadeModel, WorkloadLeverModel


@pytest.mark.parametrize("labor", [{"human": 6}, {"handoff": 12}])
def test_token_share_threshold_prices_the_change_in_handoffs(labor):
    tasks, accepted, additional = 10, 5, 1
    model_cost = 4
    workload = dict(model=model_cost, environment=0, assessment=0, acceptance=accepted / tasks, **labor)
    row = WorkloadLeverModel().solve({"cohort": workload}, additional / tasks).rows["cohort"]

    def cost_per_success(successes):
        human = tasks * labor.get("human", 0) + (tasks - successes) * labor.get("handoff", 0)
        return (tasks * model_cost + human) / successes

    saving = 1 - cost_per_success(accepted + additional) / cost_per_success(accepted)
    assert row.acceptance_gain == pytest.approx(saving)
    assert row.token_threshold / 2 == pytest.approx(saving)
    assert (row.model_share < row.token_threshold) == (row.halve_tokens < saving)


def _cascade(exits, direct=9, harm=1):
    return ModelCascadeModel().solve(
        tasks=10,
        call_costs=[1, 3],
        gate_cost=0.1,
        call_times=[1, 2],
        gate_time=0.1,
        accepted_by_tier=exits,
        direct_accepted=direct,
        false_accept_rate=0.1,
        harm_per_false_accept=harm,
    )


@pytest.mark.parametrize("exits,harm", [([0, 9], 1), ([4, 5], 0)])
def test_no_false_accept_break_even_without_exposure(exits, harm):
    result = _cascade(exits, harm=harm)
    assert result.false_accept_breakeven is None
    assert result.harm_cost == 0
    assert result.per_accepted_with_harm == result.per_accepted


@pytest.mark.parametrize(
    "exits,direct",
    [
        ([-1, 9], 9),
        ([5, 6], 9),
        ([10, 0], 9),
        ([0, 0], 9),
        ([1.5, 8], 9),
        ([5], 9),
        ([5, 4], 0),
        ([5, 4], 11),
    ],
)
def test_cascade_rejects_impossible_or_undefined_cohorts(exits, direct):
    with pytest.raises(ValueError):
        _cascade(exits, direct)


@pytest.mark.parametrize("turn", [1, 2, 3])
def test_compaction_bills_each_token_fresh_on_first_appearance(turn):
    prompt, appended, summary, retained = 100, 10, 10, 20
    full_price, cached_fraction, output_price = 1, 0.5, 2
    r = CompactionPaybackModel().solve(
        3,
        prompt,
        appended,
        Q_(full_price, "USD/Mtoken"),
        cached_fraction,
        Q_(output_price, "USD/Mtoken"),
        turn,
        retained,
        summary,
    )
    # Enumerate the three input invoices without compaction in millionths of a dollar.
    charges = [prompt, appended + prompt * cached_fraction, appended + (prompt + appended) * cached_fraction]
    assert r.keep_cost.m_as("USD") == pytest.approx(full_price * sum(charges[turn - 1 :]) / 1e6)
    assert r.summary_cost.m_as("USD") == pytest.approx((full_price * charges[turn - 1] + summary * output_price) / 1e6)
    assert (r.compact_total - r.keep_cost).m_as("USD") == pytest.approx(r.net_by_calls[r.remaining_calls])


@pytest.mark.parametrize(
    "prompt,retained,summary,price_cents,output_cents",
    [
        (1000, 200, 100, 100, 200),
        (100, 20, 10, 15, 75),
    ],
)
def test_cold_compaction_exact_payback_includes_the_tie(prompt, retained, summary, price_cents, output_cents):
    result = CompactionPaybackModel().solve(
        10,
        prompt,
        10,
        Q_(price_cents / 100, "USD/Mtoken"),
        1 / 8,
        Q_(output_cents / 100, "USD/Mtoken"),
        1,
        retained,
        summary,
    )
    # Count eighths of a cent per million tokens to check the exact tie.
    upfront = 8 * (retained * price_cents + summary * output_cents)
    saving = (prompt - retained) * price_cents
    assert (result.breakeven_calls - 1) * saving == upfront
    assert result.gap_before > 0
    assert result.saving_at.m_as("USD") == 0


@pytest.mark.parametrize("turn,cached,retained", [(0, 0.5, 20), (4, 0.5, 20), (1, 0, 20), (1, 0.5, 100)])
def test_compaction_requires_an_existing_turn_and_positive_savings(turn, cached, retained):
    rate = Q_("1 USD/Mtoken")
    with pytest.raises(ValueError):
        CompactionPaybackModel().solve(3, 100, 10, rate, cached, 2 * rate, turn, retained, 10)


def test_final_checkpoint_covers_a_short_last_stride():
    turns, stride = 8, 3
    crashes = [0, 3, 5, 6, 7, turns]
    published = [0, 3, 6, turns]
    pause, restore, rebuild = Q_("1 s"), Q_("2 s"), Q_("0.1 s")
    trace = CheckpointTraceModel().solve(turns, crashes, [stride], pause, restore, rebuild, Q_("10 s"))
    lost = tuple(c - max(mark for mark in published if mark <= c) for c in crashes)
    assert trace.checkpoints[stride] == len(published) - 1
    assert trace.lost_turns[stride] == lost
    assert trace.recovery_time[stride] == len(crashes) * restore + sum(lost) * rebuild
