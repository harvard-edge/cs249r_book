"""How much work it takes to finish an agent task.

Start with HorizonCompoundingModel for a run that cannot recover from a mistake.
AcceptedTaskCostModel prices retries given the chance of acceptance. AppendOnlyContextModel
counts the input sent within a run. A reviewer can reject a correct run, so supply acceptance
separately.
"""

from __future__ import annotations

import datetime as dt
import math
from typing import Optional, Sequence


from ..results import (
    AcceptedTaskCostResult,
    AppendOnlyContextResult,
    HorizonCompoundingResult,
)
from .base import ForwardModel
from ...core.types import Quantity
from ...core.units import Q_
from ...physics.agents import (
    calc_append_only_context,
    calc_break_even_acceptance,
    calc_cost_per_accepted,
    calc_first_horizon_below,
    calc_independent_success,
    calc_step_error_for_target,
    calc_unchecked_success,
)


class HorizonCompoundingModel(ForwardModel):
    """
    How likely an unchecked task is to succeed as it grows longer.

    **The question.** How reliable must each step be for the whole task to succeed?

    Each step must succeed before the next can help. Multiply the chances of success along the
    path. To work backward from a task target, take the corresponding root of that target. The
    difference between certainty and that root is the largest tolerable step error.

    **A worked case.** With independent steps that each succeed with probability 0.9, a pair
    succeeds with probability 0.81. The run first falls short of the target in the solve
    example at turn 3.

    A mistake that the next step can repair need not end the task. Shared causes of failure
    also break the independence assumption.
    """

    requires = ()
    produces = HorizonCompoundingResult

    def solve(
        self, step_success: float, horizons: Sequence[int], target_success: float, target_horizon: int
    ) -> HorizonCompoundingResult:
        """Estimate unchecked success across independent task steps.

        Parameters
        ----------
        step_success : float
            Per-step success probability, dimensionless and in the open interval (0, 1).
        horizons : Sequence[int]
            Positive step counts at which to report task success.
        target_success : float
            Desired task success probability in the open interval (0, 1).
        target_horizon : int
            Positive number of steps over which the target must hold.

        Returns
        -------
        HorizonCompoundingResult
            Dimensionless success probabilities and error ratios, with the first
            integer horizon that falls below the target.

        Notes
        -----
        Equation: For per-step success p and horizon H, success is ``p**H``. The
        required per-step error is ``1 - target_success**(1 / target_horizon)``.

        Assumptions: Every step has the same independent success probability; failure
        of any unchecked step makes the whole task fail.

        Excludes: Error correlation, recovery, checking, and a prediction of model accuracy.

        References
        ----------
        Derivation: Independent steps succeed together with probability ``p**H``.
        Take the horizon root of the target and subtract it from one for the step
        error ceiling. Divide actual error by that ceiling for ``error_ratio``.
        For small errors, log step success is close to minus the error, so horizon
        times allowable error approaches minus the log of the target.

        Examples
        --------
        >>> from mlsysim.solvers import HorizonCompoundingModel
        >>> result = HorizonCompoundingModel().solve(0.9, [1, 2], 0.8, 2)
        >>> result.success[2] < result.success[1]
        True
        """
        eps = 1 - step_success
        needed = calc_step_error_for_target(target_success, target_horizon)
        return HorizonCompoundingResult(
            step_error=eps,
            success={h: calc_unchecked_success(step_success, h) for h in horizons},
            required_step_error=needed,
            error_ratio=eps / needed,
            required_error_horizon=needed * target_horizon,
            small_error_limit=-math.log(target_success),
            first_horizon_below_target=calc_first_horizon_below(step_success, target_success),
        )


def _usd(q) -> float:
    return q.to("USD").magnitude


class AcceptedTaskCostModel(ForwardModel):
    """
    Expected cost per accepted task, including rejected attempts.

    **The question.** Would a lower token price save more than a higher acceptance rate?

    A token discount saves only the token part of each bill. Avoiding a retry also saves the
    sandbox and review costs. Divide the whole attempt cost by the acceptance probability. The
    break-even probability gives the same cost as the discount.

    **A worked case.** When token and other costs split a $2 bill evenly, both recur on each
    retry. Acceptance takes 2 attempts on average, so the expected bill is $4.

    Repeated failures on the same hard task can make later attempts less likely to succeed.
    The estimate assumes the same odds on each try.
    """

    requires = ()
    produces = AcceptedTaskCostResult

    def solve(
        self,
        model_cost: Quantity,
        other_cost: Quantity,
        acceptance: float,
        token_price_cut: Optional[float] = None,
        improved_acceptance: Optional[float] = None,
        other_cost_cut: Optional[float] = None,
        acceptance_gain: Optional[float] = None,
        independent_attempts: Optional[int] = None,
        model_cost_growth: Optional[float] = None,
    ) -> AcceptedTaskCostResult:
        """Account for repeated attempts until a task is accepted.

        Parameters
        ----------
        model_cost : Quantity
            Nonnegative model cost per attempt, convertible to USD.
        other_cost : Quantity
            Nonnegative non-model cost per attempt in USD; total attempt cost must be positive.
        acceptance : float
            Acceptance probability per attempt in (0, 1].
        token_price_cut : float, optional
            Fraction of model cost removed, in [0, 1]. The discounted attempt must
            still cost something. None skips the comparison.
        improved_acceptance : float, optional
            Alternative acceptance probability in (0, 1]; None omits it.
        other_cost_cut : float, optional
            Fraction of non-model cost removed, in [0, 1]; None omits it.
        acceptance_gain : float, optional
            Additive acceptance gain; acceptance plus gain must be in (0, 1].
        independent_attempts : int, optional
            Positive count for the probability of at least one accepted attempt.
        model_cost_growth : float, optional
            Fractional increase in model cost; must be at least -1. None omits it.

        Returns
        -------
        AcceptedTaskCostResult
            Costs as USD-valued scalars, dimensionless cost shares and acceptance
            thresholds, and optional comparison fields.

        Notes
        -----
        Equation: Effective cost is (model_cost + other_cost) / acceptance. A
        model price cut c changes the numerator to model_cost * (1 - c) + other_cost.

        Assumptions: Attempts share fixed expected cost and acceptance. Repetition
        continues until acceptance; pricing comparisons hold other inputs fixed.

        Excludes: Correlated retries, a finite retry budget, queueing, and an estimate
        of how spending changes acceptance. A derived break-even probability can
        exceed one and therefore be unattainable.

        References
        ----------
        Derivation: The geometric expected attempt count is 1 / acceptance.
        Multiplying by attempt cost gives effective cost; equalizing two effective
        costs gives their break-even acceptance.

        Examples
        --------
        >>> from mlsysim import Q_
        >>> from mlsysim.solvers import AcceptedTaskCostModel
        >>> result = AcceptedTaskCostModel().solve(Q_(1, "USD"), Q_(1, "USD"), 0.5)
        >>> result.cost_per_accepted > result.attempt_cost
        True
        """
        tokens, other = _usd(model_cost), _usd(other_cost)
        attempt = tokens + other
        share = tokens / attempt
        c_eff = calc_cost_per_accepted(attempt, acceptance)
        out = dict(
            attempt_cost=attempt,
            token_share=share,
            attempts_per_acceptance=1 / acceptance,
            cost_per_accepted=c_eff,
            accepted_only_understatement=c_eff / attempt,
        )
        if token_price_cut is not None:
            cheaper = tokens * (1 - token_price_cut) + other
            out.update(
                cheaper_attempt_cost=cheaper,
                cost_per_accepted_cheaper_tokens=calc_cost_per_accepted(cheaper, acceptance),
                break_even_acceptance=calc_break_even_acceptance(acceptance, token_price_cut, share),
            )
        if improved_acceptance is not None:
            out.update(cost_per_accepted_improved=calc_cost_per_accepted(attempt, improved_acceptance))
        if other_cost_cut is not None:
            out.update(
                cost_per_accepted_cheaper_other=calc_cost_per_accepted(
                    tokens + other * (1 - other_cost_cut), acceptance
                )
            )
        if acceptance_gain is not None:
            out.update(cost_per_accepted_acceptance_gain=calc_cost_per_accepted(attempt, acceptance + acceptance_gain))
        if independent_attempts is not None:
            out.update(independent_success=calc_independent_success(acceptance, independent_attempts))
        if model_cost_growth is not None:
            # To hold cost per acceptance steady, acceptance must rise with attempt cost.
            grown = tokens * (1 + model_cost_growth) + other
            out.update(
                grown_attempt_cost=grown,
                grown_attempt_rise=grown / attempt - 1,
                grown_break_even_acceptance=acceptance * grown / attempt,
            )
        return AcceptedTaskCostResult(**out)


class AppendOnlyContextModel(ForwardModel):
    """
    How much history the last call sees and how many tokens the run sends.

    **The question.** Can a run fit in the context window and still send far more input than
    the window holds?

    Every call resends the full prompt. With a constant positive addition per call,
    the final prompt grows linearly and total input grows quadratically. With no
    additions, total input grows linearly. The window fraction counts only the final
    prompt. Reserve space for generated tokens if they share the window.

    **A worked case.** In the example below, the last prompt uses 14 tokens, or 0.14 of the
    window. Resending the earlier tokens brings total input to 36 tokens.

    A prefix cache can lower the bill for repeated input. The model counts tokens sent and
    never truncates a prompt.
    """

    requires = ()
    produces = AppendOnlyContextResult

    def solve(
        self, initial_tokens: Quantity, tokens_per_turn: Quantity, turns: int, context_window: Quantity
    ) -> AppendOnlyContextResult:
        """Account for history retained and resent across a task.

        Parameters
        ----------
        initial_tokens : Quantity
            Nonnegative first-prompt size in tokens; converted to an integer count.
        tokens_per_turn : Quantity
            Nonnegative appended size per turn in tokens; converted to an integer count.
        turns : int
            Positive number of calls; the first uses only initial_tokens.
        context_window : Quantity
            Positive context capacity in tokens, used for a reported occupancy ratio.

        Returns
        -------
        AppendOnlyContextResult
            Last-request and cumulative input sizes in tokens, a dimensionless
            window fraction, and a cumulative-to-last-request ratio.

        Notes
        -----
        Equation: For H calls, initial size S and increment D, the last request
        is S + ``D*(H-1)`` and cumulative input is ``H*S`` + ``D*H*(H-1)/2``.

        Assumptions: Every new call includes the full previous history; token counts
        are fixed. The last request must be nonempty for the reread ratio.

        Excludes: Prefix-cache billing, truncation, summarization, tokenizer boundary
        effects, and enforcement of the context capacity.

        References
        ----------
        Derivation: Summing the arithmetic sequence S, S+D, ..., ``S+(H-1)*D``
        gives cumulative input. calc_append_only_context owns this identity.

        Examples
        --------
        >>> from mlsysim import Q_
        >>> from mlsysim.solvers import AppendOnlyContextModel
        >>> result = AppendOnlyContextModel().solve(
        ...     Q_(10, "token"), Q_(2, "token"), 3, Q_(100, "token"))
        >>> result.cumulative_input_tokens > result.last_call_tokens
        True
        """
        s0 = round(initial_tokens.to("token").magnitude)
        delta = round(tokens_per_turn.to("token").magnitude)
        last, total = calc_append_only_context(s0, delta, turns)
        return AppendOnlyContextResult(
            last_call_tokens=Q_(last, "token"),
            window_fraction=last / context_window.to("token").magnitude,
            cumulative_input_tokens=Q_(total, "token"),
            reread_ratio=total / last,
        )


def _ordinal(s: str) -> int:
    return dt.date.fromisoformat(s).toordinal()
