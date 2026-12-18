"""Check when another request, whole call, or token fits its resource budget."""

import math

import pytest

from mlsysim import Q_, Scenarios
from mlsysim.solvers import (
    BoundedLiabilityAdmissionModel,
    DeficitRoundRobinModel,
    KvBlockSharingModel,
    PagedAllocationModel,
)


def _sharing(common, *, output=0, pool=1200, headroom=0):
    return KvBlockSharingModel().solve(
        Q_("1 byte"), Q_(pool, "byte"), headroom, 12, output, common, 4, Q_("1 s"), Q_("1 s")
    )


@pytest.mark.parametrize("common,output", [(0, 0), (3, 0), (4, 0), (5, 0), (9, 0), (12, 1)])
def test_only_complete_prefix_blocks_are_shared(common, output):
    result = _sharing(common, output=output)
    # Count all blocks touching a private token, including the mixed block.
    private = len({token // 4 for token in range(common, 12 + output)})
    total = math.ceil((12 + output) / 4)
    assert result.private_blocks == private
    assert result.common_blocks + private == total
    assert result.share_bound == pytest.approx(total / private)
    used = result.common_blocks + result.fit_shared * private
    assert used <= result.usable_blocks < used + private


@pytest.mark.parametrize("common,output", [(-1, 0), (12, 0), (13, 4)])
def test_prefix_needs_input_tokens_and_a_private_suffix(common, output):
    with pytest.raises(ValueError, match="common"):
        _sharing(common, output=output)


def test_capacity_gain_requires_one_unshared_request_after_reserves():
    with pytest.raises(ValueError, match="pool"):
        _sharing(4, pool=12, headroom=0.25)
    with pytest.raises(ValueError, match="pool"):
        PagedAllocationModel().solve(Q_("1 byte"), Q_("11 byte"), 12, 4, 2, 4)


@pytest.mark.parametrize("headroom", [-0.1, 1])
def test_headroom_must_leave_a_positive_share_of_the_pool(headroom):
    with pytest.raises(ValueError, match="headroom"):
        _sharing(4, headroom=headroom)


def test_drr_needs_a_backlogged_class():
    with pytest.raises(ValueError, match="classes"):
        DeficitRoundRobinModel().solve(1, {}, 1)


@pytest.mark.parametrize(
    "quantum,weight,prompt,output,rounds",
    [
        (1, 1, -2, 1, 1),
        (1, 1, 2, -1, 1),
        (1, 1, 0, 0, 1),
        (1, 0, 1, 0, 1),
        (0, 1, 1, 0, 1),
        (math.inf, 1, 1, 0, 1),
        (1, math.nan, 1, 0, 1),
        (1, 1, 1, 0, 0),
        (1, 1, 2, 0, 1),  # No call completes, so finite-run shares are undefined.
    ],
)
def test_drr_rejects_invalid_or_empty_service(quantum, weight, prompt, output, rounds):
    classes = {"request": {"weight": weight, "input": prompt, "output": output}}
    with pytest.raises(ValueError):
        DeficitRoundRobinModel().solve(quantum, classes, rounds)


@pytest.mark.parametrize("rounds", [9, 10, 11])
def test_drr_carries_fractional_credit_until_the_call_fits(rounds):
    classes = {
        "light": {"weight": 0.1, "input": 1, "output": 0},
        "heavy": {"weight": 1, "input": 1, "output": 2},
    }
    result = DeficitRoundRobinModel().solve(1, classes, rounds)
    light, heavy = rounds // 10, rounds // 3
    assert result.simulated_call_share["light"] == light / (light + heavy)
    assert result.simulated_charge_share["light"] == light / (light + heavy * 3)


@pytest.mark.parametrize("delta", [-1, 0, 1])
def test_repair_admission_at_last_affordable_token(delta):
    case = Scenarios.RepairNextCallAdmission
    # Compute an independent integer budget in millionths of a dollar.
    budget = sum(
        sign * round(amount.m_as("USD") * 1_000_000)
        for sign, amount in zip(
            (1, -1, -1, -1), (case.allowance, case.settled, case.reserved, case.finalization_reserve)
        )
    )
    budget -= case.output_allowance * int(case.output_price.m_as("USD/Mtoken"))
    limit, remainder = divmod(budget, int(case.input_price.m_as("USD/Mtoken")))
    assert remainder == 0
    result = case.variant(input_tokens=limit + delta).result
    assert result.max_input_tokens == limit
    assert result.admitted == (delta <= 0)
    if delta == 0:
        assert result.headroom == result.liability
        assert result.finalization_shortfall == 0


def test_spend_check_admits_decimal_sum_equal_to_allowance():
    zero = Q_(0, "USD")
    result = BoundedLiabilityAdmissionModel().solve(
        Q_(0.30, "USD"), zero, zero, zero, 1, 1, Q_(0.10, "USD/token"), Q_(0.20, "USD/token"), zero
    )
    assert result.spend_check_admits and result.admitted
