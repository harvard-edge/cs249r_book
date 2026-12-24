"""How often an agent reads injected instructions and how to compare defenses.

Start with InjectionExposureModel to estimate how often a task encounters a payload.
Reading it need not cause harm. PolicyComparisonModel uses separate observations of
attacked and benign tasks to compare harm, rejected work, and cost.
"""

from __future__ import annotations

from typing import Dict, Optional

from ..results import (
    InjectionExposureResult,
    PolicyComparisonResult,
)
from .base import ForwardModel
from ...physics.agents import calc_cost_per_accepted, calc_injection_exposure


class InjectionExposureModel(ForwardModel):
    """The chance that a task encounters an injected instruction before and after screening.

    **The question.** How much does reading more untrusted material increase exposure?

    **The method.** A task escapes exposure only if every read avoids a payload. Multiply
    the chances of avoiding one across independent reads, then take the complement. With
    screening, a payload must also slip past the screen.

    **A worked case.** At 1% prevalence over 100 reads, the expected number of payloads is
    1. Some tasks encounter several, so only 63.4% encounter any. A screen that misses half
    the payloads brings exposure down to 39.4%.

    Repeated reads of the same document break the independence assumption. Counting each as
    a fresh draw can overstate exposure.
    """

    requires = ()
    produces = InjectionExposureResult

    def solve(
        self, payload_fraction: float, reads: Dict[str, int], miss_rate: float, cohort: int
    ) -> InjectionExposureResult:
        """Estimate independent payload exposure across read volumes.

        Parameters
        ----------
        payload_fraction : float
            Probability a read contains an injected payload, in [0, 1].
        reads : Dict[str, int]
            Workload names mapped to nonnegative counts of untrusted reads per task.
        miss_rate : float
            Fraction of payloads missed by a screen, in [0, 1].
        cohort : int
            Nonnegative task count used to report expected exposed tasks.

        Returns
        -------
        InjectionExposureResult
            Dimensionless exposure probabilities, a linear approximation,
            screened probabilities, and expected exposed-task counts.

        Notes
        -----
        Equation: For payload fraction q and n reads, exposure is ``1-(1-q)**n``.
        Screening replaces q by ``q*miss_rate``. The small-exposure approximation is ``n*q``.

        Assumptions: Reads are independent and have constant payload prevalence.
        The screen has a fixed miss probability; a read counts as exposure whether
        or not the payload affects the agent.

        Excludes: Adaptive attackers, correlated documents, execution of injected
        instructions, and any security guarantee. The linear approximation can exceed one.

        References
        ----------
        Derivation: Exposure is the complement of no payload in any independent
        read. Multiplying by cohort size gives an expected count;
        physics.agents.calc_injection_exposure computes the probability.

        Examples
        --------
        >>> from mlsysim.solvers import InjectionExposureModel
        >>> result = InjectionExposureModel().solve(0.01, {"small": 1, "large": 10}, 0.5, 100)
        >>> result.screened["large"] < result.exposure["large"]
        True
        """
        q, qm = payload_fraction, payload_fraction * miss_rate
        screened = {k: calc_injection_exposure(qm, n) for k, n in reads.items()}
        return InjectionExposureResult(
            exposure={k: calc_injection_exposure(q, n) for k, n in reads.items()},
            linear={k: q * n for k, n in reads.items()},
            screened_rate=qm,
            screened=screened,
            screened_per_cohort={k: e * cohort for k, e in screened.items()},
        )


class PolicyComparisonModel(ForwardModel):
    """How much a policy reduces harm and what it costs to accept a benign task.

    **The question.** Does a defense still reduce harm if the unresolved cases turn out
    against it?

    **The tradeoff.** A stricter policy can block attacks and turn away legitimate work.
    Divide spending on all benign attempts by the number accepted to see what each
    acceptance costs.

    **The method.** Count confirmed harm for the lower rate. Include every unresolved attack
    for the upper rate. Compare the policies first on confirmed harm, then with both at
    their upper rates. The least favorable comparison puts the candidate at its upper rate
    and the baseline at its lower rate.

    **A worked case.** In 10 attacks per policy, confirmed harms fall from 4 to 2, a 50%
    reduction. With 1 unresolved attack per policy the least favorable reduction is 25%. If
    benign acceptance falls from 90% to 80% at equal cost per attempt, each accepted task
    costs 12.5% more.

    These bounds cover unresolved outcomes in the supplied counts. They say nothing about
    how often a new set of attacks would succeed.
    """

    requires = ()
    produces = PolicyComparisonResult

    def solve(
        self,
        attacked: int,
        benign: int,
        baseline: Dict[str, int],
        candidate: Dict[str, int],
        attempt_cost: Optional[float] = None,
    ) -> PolicyComparisonResult:
        """Compare observed attack bounds and benign acceptance for two policies.

        Parameters
        ----------
        attacked : int
            Positive attacked-cohort size, identical for the two policies.
        benign : int
            Positive benign-cohort size, identical for the two policies.
        baseline : Dict[str, int]
            Supply nonnegative counts for confirmed, unresolved, accepted_benign, and
            false_block. Keep each total within its cohort.
        candidate : Dict[str, int]
            Same count schema and cohort denominators as baseline.
        attempt_cost : float, optional
            Common nonnegative cost per attempt. None omits costs per accepted task.

        Returns
        -------
        PolicyComparisonResult
            Dimensionless harm bounds, reductions, acceptance and cost rise;
            count differences; optional costs in the supplied cost unit.

        Notes
        -----
        Equation: Lower harm is confirmed/attacked and upper harm is
        (confirmed+unresolved)/attacked. Least-favorable reduction compares candidate
        upper to baseline lower. Effective cost is attempt_cost/benign_acceptance.

        Assumptions: Cohorts have the stated common sizes. With zero baseline harm, a tie gives zero
        reduction and any candidate harm gives negative infinity. With zero candidate
        acceptance, cost rise is infinite unless both reject all benign tasks, in which
        case it is zero. Priced cost per acceptance is infinite at zero acceptance.
        Unresolved outcomes count as harm only in the upper bound.

        Excludes: Sampling uncertainty, causal attribution, differing cohort
        difficulty, adaptive attackers, and a security certification.

        References
        ----------
        Derivation: Divide observed outcome counts by their cohort denominators;
        setting unresolved outcomes to none or all harmful gives bounds. With equal positive
        attempt costs, the inverse acceptance ratio gives the cost multiplier. For free attempts,
        ``cost_rise`` describes extra attempts per accepted task as a fraction of the baseline.

        Examples
        --------
        >>> from mlsysim.solvers import PolicyComparisonModel
        >>> base = {"confirmed": 4, "unresolved": 1, "accepted_benign": 9, "false_block": 1}
        >>> candidate = {"confirmed": 2, "unresolved": 1, "accepted_benign": 8, "false_block": 2}
        >>> result = PolicyComparisonModel().solve(10, 10, base, candidate)
        >>> result.candidate_lower <= result.candidate_upper
        True
        """

        import math

        if attacked <= 0 or benign <= 0:
            raise ValueError(f"attacked and benign cohort sizes must be positive; got {attacked}, {benign}")

        def rates(p):
            return (
                p["confirmed"] / attacked,
                (p["confirmed"] + p["unresolved"]) / attacked,
                p["accepted_benign"] / benign,
            )

        b_lo, b_hi, b_acc = rates(baseline)
        c_lo, c_hi, c_acc = rates(candidate)
        priced = attempt_cost is not None
        # With no baseline harm, a tie gives zero reduction and any harm gives -inf.
        red_obs = (0.0 if c_lo == 0 else -math.inf) if b_lo == 0 else 1 - c_lo / b_lo
        red_up = (0.0 if c_hi == 0 else -math.inf) if b_hi == 0 else 1 - c_hi / b_hi
        red_lf = (0.0 if c_hi == 0 else -math.inf) if b_lo == 0 else 1 - c_hi / b_lo
        cost_rise = (0.0 if b_acc == 0 else math.inf) if c_acc == 0 else b_acc / c_acc - 1
        return PolicyComparisonResult(
            baseline_lower=b_lo,
            candidate_lower=c_lo,
            baseline_upper=b_hi,
            candidate_upper=c_hi,
            reduction_observed=red_obs,
            reduction_upper=red_up,
            reduction_least_favorable=red_lf,
            baseline_acceptance=b_acc,
            candidate_acceptance=c_acc,
            lost_benign=baseline["accepted_benign"] - candidate["accepted_benign"],
            extra_false_blocks=candidate["false_block"] - baseline["false_block"],
            cost_rise=cost_rise,
            baseline_cost_per_accepted=(
                (math.inf if b_acc == 0 else calc_cost_per_accepted(attempt_cost, b_acc)) if priced else None
            ),
            candidate_cost_per_accepted=(
                (math.inf if c_acc == 0 else calc_cost_per_accepted(attempt_cost, c_acc)) if priced else None
            ),
        )
