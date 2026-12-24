"""How much evidence a set of graded tasks gives for choosing a configuration.

Read ``BinomialIntervalsModel`` first to see how uncertain a pass rate is. Use
``ProportionPlanningModel`` to budget independent trials or ``PairedComparisonModel`` when
both configurations attempt the same tasks.

The unit of a trial matters. ``TaskMixConsistencyModel`` shows what changes when a task
repeats. ``CappedSelectionCostModel`` charges the cost of failed candidates to the tasks that
pass.
"""

from __future__ import annotations

import math
from statistics import NormalDist
from typing import Sequence

from ..results import (
    BinomialIntervalsResult,
    CappedSelectionCostResult,
    PairedComparisonResult,
    ProportionPlanningResult,
    TaskMixConsistencyResult,
)
from ...core.types import Quantity
from ...core.units import USD
from ...physics.agents import calc_independent_success
from ...physics.statistics import (
    calc_mcnemar_exact_two_sided,
    calc_newcombe_paired_difference,
    calc_paired_difference_variance,
    calc_proportion_half_width,
    calc_samples_for_half_width,
    calc_two_proportion_sample_size,
    calc_wald_interval,
    calc_wilson_interval,
)
from .base import ForwardModel
from mlsysim.core._rounding import at_most, ceil_count


def z_for_confidence(confidence: float) -> float:
    """Return the standard-normal critical value for a two-sided interval.

    Parameters
    ----------
    confidence : float
        Central probability in (0, 1), dimensionless.

    Returns
    -------
    float
        Positive dimensionless normal quantile.

    Notes
    -----
    Equation: z = Phi^{-1}((1 + confidence) / 2).

    Assumptions: Equal probability is allocated to each tail of a standard normal distribution.

    Excludes: Student-t corrections and exact finite-sample binomial coverage.

    References
    ----------
    Derivation: symmetry places the upper tail at (1 - confidence) / 2;
    inverting the normal cumulative distribution gives the critical value.

    Examples
    --------
    >>> z_for_confidence(0.95) > z_for_confidence(0.90)
    True
    """
    return NormalDist().inv_cdf(0.5 + confidence / 2)


class BinomialIntervalsModel(ForwardModel):
    """
    Wald and Wilson confidence intervals for a pass rate.

    How much can we infer when no trial succeeds? Wald estimates the noise from the observed rate,
    so an unbroken string of failures gives zero width. Wilson tries each possible underlying
    rate and uses that rate to estimate the noise. It keeps the rates for which the observed
    count falls within the expected range.

    **A worked case.** With no successes in 100 trials, both Wald limits are zero. At the
    default confidence level, Wilson still allows a pass rate as high as 3.70%. Both methods
    assume independent trials with a common rate. Repeated attempts on the same difficult
    task may tell you much less about performance on fresh tasks.
    """

    requires = ()
    produces = BinomialIntervalsResult

    def solve(self, trials: int, successes: Sequence[int], confidence: float = 0.95) -> BinomialIntervalsResult:
        """Compare Wald and Wilson intervals for specified success counts.

        Parameters
        ----------
        trials : int
            Positive number of independent Bernoulli trials shared by each count.
        successes : Sequence[int]
            Success counts from zero through trials, inclusive.
        confidence : float, optional
            Central confidence probability in (0, 1); default 0.95.

        Returns
        -------
        BinomialIntervalsResult
            Dimensionless critical value and interval endpoints keyed by success count.

        See Also
        --------
        mlsysim.physics.statistics.calc_wald_interval
            Uncorrected normal interval for a binomial rate.
        mlsysim.physics.statistics.calc_wilson_interval
            Score interval that handles boundary success counts.

        Notes
        -----
        Equation: Wald uses p +/- z sqrt(p(1-p)/n); Wilson inverts the binomial score test. The
        normal quantile z is shared by both.

        Assumptions: Each count represents independent trials with a common success probability.

        Excludes: Repeated-task dependence, multiple-comparison correction, and exact coverage
        guarantees for the Wald approximation.

        References
        ----------
        Wilson (1927), Probable Inference, the Law of Succession, and Statistical Inference.
        https://www.jstor.org/stable/2276774
        The solver composes the two interval functions without changing their formulas.

        Examples
        --------
        >>> result = BinomialIntervalsModel().solve(10, [0, 5])
        >>> result.wald[0] == (0.0, 0.0) and result.wilson[0][1] > 0
        True
        """
        z = z_for_confidence(confidence)
        return BinomialIntervalsResult(
            z_critical=z,
            wald={x: calc_wald_interval(x, trials, z) for x in successes},
            wilson={x: calc_wilson_interval(x, trials, z) for x in successes},
        )


class ProportionPlanningModel(ForwardModel):
    """
    How many independent tasks a precision or detection target needs.

    How many trials will reveal a difference between configurations? Sampling noise falls as the
    inverse square root of the task count. A small improvement can take many more trials to detect
    than a large one.

    For a single rate, solve the normal interval formula for the count and round up. For separate
    groups, both rates contribute noise. The solver returns an unrounded count per group using the
    supplied detection thresholds. Pairing changes that calculation.
    """

    requires = ()
    produces = ProportionPlanningResult

    def solve(
        self,
        rate: float,
        planning_tasks: int,
        target_half_width: float,
        differences: Sequence[float],
        z_alpha: float,
        z_beta: float,
        confidence: float = 0.95,
    ) -> ProportionPlanningResult:
        """Plan independent trial counts from precision and detection targets.

        Parameters
        ----------
        rate : float
            Planning success probability in the open interval (0, 1).
        planning_tasks : int
            Positive number of independent tasks in the proposed evaluation.
        target_half_width : float
            Positive target half-width in probability units.
        differences : Sequence[float]
            Positive differences in probabilities to detect between independent arms.
        z_alpha : float
            Positive normal critical value selected for the detection significance level.
        z_beta : float
            Positive normal quantile selected for the desired detection power.
        confidence : float, optional
            Central probability for the single-rate interval; default 0.95.

        Returns
        -------
        ProportionPlanningResult
            Dimensionless interval widths, an integer sample count for the target
            half-width, and unrounded sample sizes per arm.

        See Also
        --------
        mlsysim.physics.statistics.calc_proportion_half_width
            Normal standard-error half-width for one proportion.
        mlsysim.physics.statistics.calc_samples_for_half_width
            Invert a requested one-rate interval half-width.
        mlsysim.physics.statistics.calc_two_proportion_sample_size
            Equal-arm normal-approximation detection planning.

        Notes
        -----
        Equation: h = z sqrt(p(1-p)/n); n_target = ceil(z^2 p(1-p)/h^2). Two-arm planning uses
        2(z_alpha+z_beta)^2 p(1-p)/delta^2 per arm, unrounded.

        Assumptions: Independent Bernoulli tasks; the planning rate is supplied, not estimated by
        this solver. The Wilson comparison rounds rate times planning_tasks to a whole success
        count.

        Excludes: Clustered tasks, paired-arm gains, attrition, and exact power calculations.

        References
        ----------
        Derivation: solve the normal-approximation standard error for the sample count.
        The two-arm expression adds equal independent Bernoulli variances.
        The Wilson comparison is implemented by calc_wilson_interval.

        Examples
        --------
        >>> result = ProportionPlanningModel().solve(0.5, 100, 0.1, [0.1, 0.2], 1.96, 0.84)
        >>> result.per_arm[0.1] > result.per_arm[0.2]
        True
        """
        z = z_for_confidence(confidence)
        lo, hi = calc_wilson_interval(round(rate * planning_tasks), planning_tasks, z)
        return ProportionPlanningResult(
            z_critical=z,
            half_width=calc_proportion_half_width(rate, planning_tasks, z),
            wilson_half_width=(hi - lo) / 2,
            samples_for_target=calc_samples_for_half_width(rate, target_half_width, z),
            per_arm={d: calc_two_proportion_sample_size(rate, d, z_alpha=z_alpha, z_beta=z_beta) for d in differences},
        )


class PairedComparisonModel(ForwardModel):
    """
    The pass-rate difference and its uncertainty when both systems attempt the same tasks.

    **The question.** Can we rule out an unacceptable loss, and can we claim a gain?

    **The method.** Subtract baseline-only wins from candidate-only wins and divide by all pairs.
    Ties cancel in the difference but still count toward the sample size. Compare the lower
    confidence limit with the largest allowed drop for noninferiority and with zero for
    superiority.

    **A worked case.** In the example below the candidate passes 70% of tasks and the baseline
    passes 60%. The lower limit is -0.77 percentage points. It clears the allowed loss of 5
    percentage points but still permits a small loss.

    **Planning another run.** The projections assume the distance to the lower limit shrinks with
    the inverse square root of the count. They give no guarantee of passing. McNemar's test
    separately checks whether either side wins disproportionately often among disagreements.
    """

    requires = ()
    produces = PairedComparisonResult

    def solve(
        self,
        both: int,
        candidate_only: int,
        baseline_only: int,
        neither: int,
        tolerance: float,
        confidence: float = 0.95,
    ) -> PairedComparisonResult:
        """Evaluate paired binary outcomes and approximate further sample needs.

        Parameters
        ----------
        both : int
            Nonnegative number of tasks accepted by both configurations.
        candidate_only : int
            Nonnegative number accepted only by the candidate.
        baseline_only : int
            Nonnegative number accepted only by the baseline.
        neither : int
            Nonnegative number accepted by neither; total pairs must be positive.
        tolerance : float
            Positive finite noninferiority margin in probability units.
        confidence : float, optional
            Central interval probability in (0, 1); default 0.95.

        Returns
        -------
        PairedComparisonResult
            Pass rates, interval limits, p-value, variance ratios, decisions and estimated total
            pairs. If the difference stays at or below ``-tolerance``, no sample size can clear
            that boundary, so ``pairs_if_gain_holds`` is None. Zero paired variance makes
            ``independent_multiple`` undefined (None). Zero independent variance does the same for
            ``paired_share``.

        See Also
        --------
        mlsysim.physics.statistics.calc_newcombe_paired_difference
            Paired difference with the method-10 score interval.
        mlsysim.physics.statistics.calc_mcnemar_exact_two_sided
            Exact equality test using discordant pair counts.

        Notes
        -----
        Equation: Score a candidate-only win as one, a baseline-only win as negative one and a tie
        as zero. The mean score is the rate difference. Squaring the scores counts disagreements,
        so the variance per pair is the disagreement fraction minus the squared mean. Newcombe
        method 10 combines Wilson limits for both rates using their correlation. Multiply the pair
        count by the squared ratio of current to desired distance from the estimate to the lower
        limit.

        Assumptions: Independent task pairs and stable population rates. Both methods observe the
        same tasks. The projected sample counts use inverse-square-root interval-width scaling.

        Excludes: Sequential testing, task clusters, and a power guarantee for the projected pair
        counts.

        References
        ----------
        Newcombe (1998), Improved confidence intervals for the difference between
        binomial proportions based on paired data.
        https://doi.org/10.1002/(SICI)1097-0258(19981130)17:22%3C2635::AID-SIM954%3E3.0.CO;2-C
        The projections estimate total pairs at which the lower limit reaches the boundary. A tie
        still fails. In the example, the projected 52 pairs at the observed gain are already
        covered by the sample.

        Examples
        --------
        >>> result = PairedComparisonModel().solve(50, 20, 10, 20, 0.05)
        >>> result.candidate_rate > result.baseline_rate and result.pairs == 100
        True
        """
        if not math.isfinite(tolerance) or tolerance <= 0:
            raise ValueError("tolerance must be finite and positive")
        z = z_for_confidence(confidence)
        n = both + candidate_only + baseline_only + neither
        delta, lower, upper = calc_newcombe_paired_difference(both, candidate_only, baseline_only, neither, z)
        lower_width = delta - lower
        # The lower limit can fall this far from the estimate before it hits the margin.
        clear_width = delta + tolerance
        pc, pb = (both + candidate_only) / n, (both + baseline_only) / n
        discordant = (candidate_only + baseline_only) / n
        var_paired = calc_paired_difference_variance(discordant, pc - pb)
        var_independent = pc * (1 - pc) + pb * (1 - pb)
        return PairedComparisonResult(
            pairs=n,
            candidate_rate=pc,
            baseline_rate=pb,
            difference=delta,
            lower=lower,
            upper=upper,
            noninferior=not at_most(lower, -tolerance),
            superior=lower > 0,
            exact_p=calc_mcnemar_exact_two_sided(baseline_only, candidate_only),
            lower_width=lower_width,
            clear_width=clear_width,
            pairs_if_gain_holds=ceil_count(n * (lower_width / clear_width) ** 2) if clear_width > 0 else None,
            pairs_if_no_gain=ceil_count(n * (lower_width / tolerance) ** 2),
            discordant_fraction=discordant,
            paired_variance=var_paired,
            independent_variance=var_independent,
            paired_share=var_paired / var_independent if var_independent > 0 else None,
            paired_half_width=z * math.sqrt(var_paired / n),
            independent_multiple=var_independent / var_paired if var_paired > 0 else None,
        )


class TaskMixConsistencyModel(ForwardModel):
    """
    The chance of passing every run on a repeated task or on fresh draws.

    Why does repeating a task favor a perfect record? An easy draw stays easy throughout the
    repeats. Raise each task's pass probability to the run count before averaging. With fresh
    draws, average first and then raise that mean to the run count. The gap disappears for equally
    difficult tasks. Both calculations assume independent runs given the tasks.
    """

    requires = ()
    produces = TaskMixConsistencyResult

    def solve(self, task_pass_rates: Sequence[float], repetitions: int) -> TaskMixConsistencyResult:
        """Compare all-pass probabilities for repeated versus newly sampled tasks.

        Parameters
        ----------
        task_pass_rates : Sequence[float]
            Nonempty sequence of per-task success probabilities in [0, 1].
        repetitions : int
            Positive number of runs in each all-pass event.

        Returns
        -------
        TaskMixConsistencyResult
            Dimensionless mean rate and all-pass probabilities under the two sampling policies.

        Notes
        -----
        Equation: same_task_all = mean(p_i^k); new_tasks_all = mean(p_i)^k.

        Assumptions: Task types have equal weight; runs are independent conditional on their task
        type. New tasks are sampled independently with replacement.

        Excludes: State carried across runs, correlated failures, and empirical uncertainty in task
        rates.

        References
        ----------
        Derivation: condition on task type before multiplying conditional pass
        probabilities; average the conditional products for repeated tasks.

        Examples
        --------
        >>> result = TaskMixConsistencyModel().solve([0.2, 0.8], 2)
        >>> result.same_task_all > result.new_tasks_all
        True
        """
        mean = sum(task_pass_rates) / len(task_pass_rates)
        same = 0.0
        for p in task_pass_rates:
            same += p**repetitions / len(task_pass_rates)
        return TaskMixConsistencyResult(mean_rate=mean, same_task_all=same, new_tasks_all=mean**repetitions)


class CappedSelectionCostModel(ForwardModel):
    """
    Cost per accepted task when candidates run together or stop at the first pass.

    What does it cost to start the whole batch at once? Both policies fail only if every candidate
    fails. A batch pays for every candidate even when the first passes. Sequential selection pays
    for another attempt only after a failure.

    Divide expected spend by the chance of acceptance to include tasks that exhaust the cap. For
    independent attempts at a constant price, sequential cost per acceptance reduces to price per
    attempt divided by pass rate. This gives no credit for finishing sooner in parallel.
    """

    requires = ()
    produces = CappedSelectionCostResult

    def solve(
        self, pass_rate: float, cap: int, generation_cost: Quantity, check_cost: Quantity
    ) -> CappedSelectionCostResult:
        """Compare batch and early-stopping selection under one candidate cap.

        Parameters
        ----------
        pass_rate : float
            Independent candidate acceptance probability in (0, 1].
        cap : int
            Positive maximum candidates per task.
        generation_cost : Quantity
            Nonnegative generation cost per candidate, convertible to USD.
        check_cost : Quantity
            Nonnegative exact-checker cost per candidate, convertible to USD; total unit cost must
            be positive.

        Returns
        -------
        CappedSelectionCostResult
            Availability, counts and costs in USD per trial and per acceptance.
            ``batch_premium`` is the fractional increase over sequential cost.

        See Also
        --------
        mlsysim.physics.agents.calc_independent_success
            Probability that at least one independent candidate passes.

        Notes
        -----
        Equation: q = 1 - (1-p)^cap; E[N_sequential] = q/p; batch cost per acceptance = ``cap*c/q``
        and sequential cost per acceptance = c/p.

        Assumptions: Independent identically distributed candidates, an exact checker, constant
        generation/check costs, and immediate stopping after acceptance.

        Excludes: Parallel latency, checker errors, correlated candidates, and a feasible
        interpretation of the doubled-rate counterfactual when 2p exceeds one.

        References
        ----------
        Derivation: sum the truncated geometric survival probabilities for expected
        starts and divide total trial cost by probability of acceptance.

        Examples
        --------
        >>> result = CappedSelectionCostModel().solve(0.25, 4, 1 * USD, 0.1 * USD)
        >>> result.batch_per_accepted > result.sequential_per_accepted
        True
        """
        p = pass_rate
        q = calc_independent_success(p, cap)
        expected_n = q / p
        unit = (generation_cost + check_cost).to(USD)
        batch = cap * unit
        sequential = expected_n * unit
        batch_per = batch / q
        sequential_per = sequential / q
        return CappedSelectionCostResult(
            availability=q,
            expected_candidates=expected_n,
            batch_trial_cost=batch,
            sequential_trial_cost=sequential,
            batch_per_accepted=batch_per,
            sequential_per_accepted=sequential_per,
            batch_premium=float((batch_per / sequential_per).to("").magnitude) - 1,
            doubled_rate_per_accepted=unit / (2 * p),
        )
