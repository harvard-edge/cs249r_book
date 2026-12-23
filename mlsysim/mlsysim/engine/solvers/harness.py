"""Agent-harness solvers: what the runtime holds, shares, and admits (added 2026-10-20).

Domain implementations behind ``mlsysim.solvers``. Each model is arithmetic on
stated inputs: approval escrow sized by Little's law, weighted deficit
round-robin between request classes, bounded-liability admission of the next
model call, and one trajectory metered against its budget vector. None models
a particular serving engine, provider quota, or queueing burst.
"""

from __future__ import annotations

from decimal import Decimal
from numbers import Integral
from typing import Mapping

from ..results import (
    ApprovalEscrowResult,
    BoundedLiabilityAdmissionResult,
    DeficitRoundRobinResult,
    TrajectoryBudgetMeterResult,
)
from .base import ForwardModel
from ...core._validation import validate_nonnegative, validate_positive
from ...core.types import Quantity
from ...core.units import Q_
from ...physics.agents import calc_bounded_liability, calc_drr_calls_per_round, calc_used_fraction
from ...physics.serving import calc_littles_law_occupancy


def _per_token_usd(price: Quantity) -> float:
    return float(price.to("USD / token").magnitude)


def _decimal_amount(amount: Quantity, unit: str = "USD") -> Decimal:
    """Convert the quoted amount before rescaling, preserving exact budget ties."""
    return Q_(Decimal(str(amount.magnitude)), amount.units).m_as(unit)


def _count(q: Quantity) -> float:
    return float(q.to("").magnitude)


class ApprovalEscrowModel(ForwardModel):
    """
    What approval escrow holds for a long-running workload and an urgent one.

    Little's law gives the trajectories waiting for a decision, ``L = lambda W``.
    For the repair workload each keeps its workspace lease, so escrow binds on
    retained memory; for the remediation workload fewer than one waits, and
    the decision binds on time to mitigate, ``T = diagnose + decide + apply``.
    Means only: bursts and batch review hold more for as long as they last.
    """

    requires = ()
    produces = ApprovalEscrowResult

    def solve(
        self,
        repair_rate: Quantity,
        repair_wait: Quantity,
        lease: Quantity,
        remediation_rate: Quantity,
        diagnosis: Quantity,
        remediation_wait: Quantity,
        apply_verify: Quantity,
    ) -> ApprovalEscrowResult:
        """Estimate retained workspaces and remediation delay during approval.

        Parameters
        ----------
        repair_rate : Quantity
            Nonnegative repair arrivals per unit time.
        repair_wait : Quantity
            Mean nonnegative approval waiting time per repair.
        lease : Quantity
            Memory retained by each waiting repair, convertible to GiB.
        remediation_rate : Quantity
            Nonnegative remediation arrivals per unit time.
        diagnosis : Quantity
            Diagnosis duration, convertible to minutes.
        remediation_wait : Quantity
            Mean remediation approval wait, convertible to minutes.
        apply_verify : Quantity
            Application and verification duration, convertible to minutes.

        Returns
        -------
        ApprovalEscrowResult
            Mean counts held, retained memory in GiB, mitigation time in minutes,
            and dimensionless approval share of mitigation time.

        Notes
        -----
        Equation: held = repair_rate * repair_wait; retained = held * lease.
        Mitigation time is diagnosis + remediation_wait + apply_verify.
        Assumptions: stationary mean arrivals and waits, one lease per repair,
        and positive total mitigation duration.
        Excludes: bursts, batching of reviews, lease sharing, and queue transients.

        References
        ----------
        Derivation: Little's occupancy identity multiplies arrival rate by mean
        residence time. Retained memory multiplies occupancy by memory per resident.
        The mitigation phases are disjoint durations and therefore add.

        Examples
        --------
        >>> from mlsysim import Q_
        >>> result = ApprovalEscrowModel().solve(Q_(2, '1/hour'), Q_(1, 'hour'),
        ...     Q_(3, 'GiB'), Q_(1, '1/hour'), Q_(1, 'minute'),
        ...     Q_(2, 'minute'), Q_(1, 'minute'))
        >>> result.retained_memory.m_as('GiB') == 6
        True
        """
        held = _count(calc_littles_law_occupancy(repair_rate, repair_wait))
        ttm = (diagnosis + remediation_wait + apply_verify).to("minute")
        return ApprovalEscrowResult(
            held=held,
            retained_memory=(held * lease).to("GiB"),
            remediation_held=_count(calc_littles_law_occupancy(remediation_rate, remediation_wait)),
            time_to_mitigate=ttm,
            approval_share=float((remediation_wait / ttm).to("").magnitude),
        )


class DeficitRoundRobinModel(ForwardModel):
    """
    Weighted deficit round-robin between backlogged request classes.

    Each round a class earns ``w q`` charge units and spends ``c`` per call
    (input tokens plus the full output allowance), carrying unspent credit
    forward. Weights fix the token-charge shares, ``w / sum(w)``; the call
    shares follow ``w q / c`` and so depend on call size. A direct simulation
    of ``rounds`` rounds checks the long-run formula.
    """

    requires = ()
    produces = DeficitRoundRobinResult

    def solve(self, quantum: float, classes: Mapping[str, Mapping[str, float]], rounds: int) -> DeficitRoundRobinResult:
        """Compare token-charge shares and call shares under deficit round-robin.

        Parameters
        ----------
        quantum : float
            Positive token-charge credit allocated per unit weight per round.
        classes : Mapping[str, Mapping[str, float]]
            Backlogged classes, each with positive ``weight`` and nonnegative
            ``input`` and ``output`` token charges. Their sum must be positive.
        rounds : int
            Positive number of simulated rounds, sufficient to serve a call.

        Returns
        -------
        DeficitRoundRobinResult
            Credit and token charges, calls per round, rounds per call,
            dimensionless limiting shares, and finite-run simulated shares.

        Notes
        -----
        Equation: calls_per_round = weight * quantum / (input + output).
        Charge share is weight / sum(weights); call share normalizes calls_per_round.
        Assumptions: permanently backlogged classes, fixed per-call charge, and
        credit carried between rounds without a cap.
        Excludes: arrival processes, variable output length, latency, and GPU capacity.

        References
        ----------
        Derivation: each round adds weight times quantum credit and each completed
        call consumes its input-plus-output charge. Dividing credit by charge gives
        the long-run call rate; the loop retains integer-call residual credit.

        Examples
        --------
        >>> result = DeficitRoundRobinModel().solve(10,
        ...     {'short': {'weight': 1, 'input': 5, 'output': 5},
        ...      'long': {'weight': 1, 'input': 10, 'output': 10}}, 4)
        >>> result.call_ratio == 2
        True
        """
        validate_positive(quantum, "quantum")
        if not classes:
            raise ValueError("classes must contain at least one backlogged class")
        if not isinstance(rounds, Integral) or rounds <= 0:
            raise ValueError("rounds must be a positive integer")

        weight = {k: c["weight"] for k, c in classes.items()}
        charge = {k: c["input"] + c["output"] for k, c in classes.items()}
        for k, c in classes.items():
            validate_positive(weight[k], f"{k} weight")
            validate_nonnegative(c["input"], f"{k} input")
            validate_nonnegative(c["output"], f"{k} output")
            validate_positive(charge[k], f"{k} charge")
            validate_positive(weight[k] * quantum, f"{k} credit per round")

        per_round = {k: calc_drr_calls_per_round(weight[k], quantum, charge[k]) for k in classes}
        total_w, total_calls = sum(weight.values()), sum(per_round.values())
        calls = {}
        for k, c in classes.items():
            # Count whole calls independently of the long-run rate. Decimal
            # credit preserves ties when a class has a fractional weight.
            earned = Decimal(str(weight[k])) * Decimal(str(quantum))
            cost = Decimal(str(c["input"])) + Decimal(str(c["output"]))
            credit = Decimal(0)
            calls[k] = 0
            for _ in range(rounds):
                # Serve whole calls and carry the remainder to the next round.
                served, credit = divmod(credit + earned, cost)
                calls[k] += int(served)
        spent = {k: calls[k] * charge[k] for k in classes}
        sim_calls, sim_spent = sum(calls.values()), sum(spent.values())
        if not sim_calls:
            raise ValueError("rounds must be sufficient to serve at least one call")
        return DeficitRoundRobinResult(
            credit_per_round={k: weight[k] * quantum for k in classes},
            charge_per_call=charge,
            calls_per_round=per_round,
            rounds_per_call={k: 1 / per_round[k] for k in classes},
            charge_share={k: weight[k] / total_w for k in classes},
            call_share={k: per_round[k] / total_calls for k in classes},
            call_ratio=max(per_round.values()) / min(per_round.values()),
            simulated_rounds=rounds,
            simulated_call_share={k: calls[k] / sim_calls for k in classes},
            simulated_charge_share={k: spent[k] / sim_spent for k in classes},
        )


class BoundedLiabilityAdmissionModel(ForwardModel):
    """
    Bounded-liability admission of the next model call, against a check of settled spend.

    A spend check admits when the call's liability fits ``allowance - settled``.
    The reservation test admits only when settled spend, outstanding
    reservations, the call's liability, and the protected finalization reserve
    together fit the allowance. Liability prices every input token at the
    undiscounted rate and the whole output allowance (``calc_bounded_liability``).
    Dollars throughout.
    """

    requires = ()
    produces = BoundedLiabilityAdmissionResult

    def solve(
        self,
        allowance: Quantity,
        settled: Quantity,
        reserved: Quantity,
        finalization_reserve: Quantity,
        input_tokens: int,
        output_allowance: int,
        input_price: Quantity,
        output_price: Quantity,
        probe: Quantity,
    ) -> BoundedLiabilityAdmissionResult:
        """Reserve the next call's maximum token charge before admitting it.

        Parameters
        ----------
        allowance : Quantity
            Positive total spending limit in USD.
        settled : Quantity
            Nonnegative already billed spending in USD.
        reserved : Quantity
            Nonnegative outstanding reservations in USD.
        finalization_reserve : Quantity
            Nonnegative protected closing budget in USD.
        input_tokens : int
            Nonnegative full prompt token count.
        output_allowance : int
            Nonnegative maximum generated token count.
        input_price : Quantity
            Positive uncached input price in USD/token.
        output_price : Quantity
            Nonnegative output price in USD/token; total call liability must be positive.
        probe : Quantity
            Nonnegative comparison spending amount in USD.

        Returns
        -------
        BoundedLiabilityAdmissionResult
            Dollar liabilities and headrooms as floats, admission booleans,
            token ceilings, and dimensionless spending shares.

        Notes
        -----
        Equation: liability = input_tokens * input_price + output_allowance *
        output_price. Headroom = allowance - settled - reserved - finalization_reserve.
        Admission requires liability <= headroom.
        Assumptions: prices are fixed, all input is undiscounted, and output cannot
        exceed its allowance. Negative headroom represents an exhausted budget.
        Excludes: tool fees, taxes, provider rounding, and reconciliation of actual bills.

        References
        ----------
        Derivation: reserve each token's maximum charge before spending. Subtract
        settled, outstanding, and protected amounts from the same budget once each.

        Examples
        --------
        >>> from mlsysim import Q_
        >>> result = BoundedLiabilityAdmissionModel().solve(Q_(10, 'USD'),
        ...     Q_(2, 'USD'), Q_(3, 'USD'), Q_(1, 'USD'), 100, 100,
        ...     Q_(0.01, 'USD/token'), Q_(0.01, 'USD/token'), Q_(1, 'USD'))
        >>> result.admitted and result.headroom == 4
        True
        """
        c_max, actual, held, fin = map(_decimal_amount, (allowance, settled, reserved, finalization_reserve))
        p_in = _decimal_amount(input_price, "USD / token")
        p_out = _decimal_amount(output_price, "USD / token")
        c_in = calc_bounded_liability(input_tokens, 0, p_in, p_out)
        c_out = calc_bounded_liability(0, output_allowance, p_in, p_out)
        liability = c_in + c_out
        spend_headroom = c_max - actual
        headroom = spend_headroom - held - fin
        return BoundedLiabilityAdmissionResult(
            input_liability=float(c_in),
            output_liability=float(c_out),
            liability=float(liability),
            spend_headroom=float(spend_headroom),
            headroom=float(headroom),
            spend_check_admits=liability <= spend_headroom,
            admitted=liability <= headroom,
            finalization_shortfall=float(liability - headroom),
            input_share=float(c_in / liability),
            max_input_tokens=float((headroom - c_out) / p_in),
            tokens_per_probe=float(_decimal_amount(probe) / p_in),
            reservation_share=float(held / c_max),
        )


class TrajectoryBudgetMeterModel(ForwardModel):
    """
    One append-only trajectory metered against a budget vector of turns, tokens, time, and dollars.

    With prefix reuse every turn's earlier prompt is billed at the cached rate
    and only the newly appended tokens (and the whole first prompt) at the
    input rate; without reuse every input token is billed uncached. The token
    meter counts cached input in full, so only the dollar meter sees a cache
    miss. Each used fraction is ``used / allowance``; the leading meter is the
    largest.
    """

    requires = ()
    produces = TrajectoryBudgetMeterResult

    def solve(
        self,
        turns: int,
        input_tokens: int,
        uncached_tokens: int,
        output_tokens: int,
        input_price: Quantity,
        cached_price: Quantity,
        output_price: Quantity,
        allowances: Mapping[str, float],
        elapsed: float,
    ) -> TrajectoryBudgetMeterResult:
        """Compare a trajectory's token bill with and without prefix reuse.

        Parameters
        ----------
        turns : int
            Nonnegative completed turn count.
        input_tokens : int
            Nonnegative aggregate input tokens, including cached tokens.
        uncached_tokens : int
            Uncached subset of input_tokens, between zero and input_tokens.
        output_tokens : int
            Nonnegative aggregate generated tokens.
        input_price : Quantity
            Nonnegative uncached price in USD/token.
        cached_price : Quantity
            Nonnegative cached-input price in USD/token.
        output_price : Quantity
            Nonnegative generation price in USD/token; total reused bill must be positive.
        allowances : Mapping[str, float]
            Positive limits with keys ``turns``, ``tokens``, ``time``, and ``dollars``.
            Time uses the same unit as elapsed; dollars are USD.
        elapsed : float
            Nonnegative elapsed time in the unit selected for allowances['time'].

        Returns
        -------
        TrajectoryBudgetMeterResult
            Token counts, dollar bills as floats, dimensionless used fractions,
            and names of the largest used fractions for both billing policies.

        Notes
        -----
        Equation: reused cost = uncached_tokens * input_price +
        (input_tokens - uncached_tokens) * cached_price + output_tokens * output_price.
        Each budget meter is used / allowance; its leading name maximizes that ratio.
        Assumptions: the supplied aggregate tokens reflect an append-only trajectory
        and prices are constant for the accounting period. Cached tokens count in full
        against the token meter.
        Excludes: provider rounding, tool bills, burst quotas, and automatic admission.

        References
        ----------
        Derivation: partition input tokens into disjoint cached and uncached sets,
        price each set once, and add generated-token spending. Normalize each resource
        against its own allowance before comparing exhaustion fractions.

        Examples
        --------
        >>> from mlsysim import Q_
        >>> result = TrajectoryBudgetMeterModel().solve(2, 100, 50, 20,
        ...     Q_(0.02, 'USD/token'), Q_(0.01, 'USD/token'), Q_(0.01, 'USD/token'),
        ...     {'turns': 10, 'tokens': 1000, 'time': 100, 'dollars': 10}, 5)
        >>> result.cached_tokens == 50 and result.cost_with_reuse < result.cost_without_reuse
        True
        """
        p_in, p_cache, p_out = (_per_token_usd(p) for p in (input_price, cached_price, output_price))
        cached = input_tokens - uncached_tokens
        total = input_tokens + output_tokens
        with_reuse = uncached_tokens * p_in + cached * p_cache + output_tokens * p_out
        without = input_tokens * p_in + output_tokens * p_out
        common = {
            "turns": calc_used_fraction(turns, allowances["turns"]),
            "tokens": calc_used_fraction(total, allowances["tokens"]),
            "time": calc_used_fraction(elapsed, allowances["time"]),
        }
        used_r = dict(common, dollars=calc_used_fraction(with_reuse, allowances["dollars"]))
        used_n = dict(common, dollars=calc_used_fraction(without, allowances["dollars"]))
        return TrajectoryBudgetMeterResult(
            input_tokens=input_tokens,
            cached_tokens=cached,
            uncached_tokens=uncached_tokens,
            output_tokens=output_tokens,
            total_tokens=total,
            cost_with_reuse=with_reuse,
            cost_without_reuse=without,
            cost_ratio=without / with_reuse,
            used_with_reuse=used_r,
            used_without_reuse=used_n,
            leading_with_reuse=max(used_r, key=used_r.__getitem__),
            leading_without_reuse=max(used_n, key=used_n.__getitem__),
        )
