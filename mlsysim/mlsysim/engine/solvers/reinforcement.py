"""What a reward tells the learner and how much work it takes to obtain it.

A rollout is one attempt to solve a task. The model writes tokens, may call tools, and
submits an answer to a verifier. Start with RewardCompositionModel. A verifier can
accept the wrong answer, and the learner sees the verdict.

- RepeatedVerificationModel tests the cost of requiring several passes.
- CenteredRewardModel and GroupCoefficientsModel compare an attempt with a baseline or
  with its peers. LengthNormalizationModel and RatioClipModel show how that signal
  reaches individual tokens.
- ForkValueModel compares possible endings around a turn. ContinuationForkCostModel
  counts the extra tokens those endings require.
- RolloutStepBudgetModel counts attempts per mixed group. RolloutSlotCycleModel,
  GroupBarrierModel and VerifierPoolModel track the resources occupied along the way.

These calculations take success rates as inputs. They do not predict how the next update
changes them.
"""

from __future__ import annotations

import math
from fractions import Fraction

from ..results import (
    CenteredRewardResult,
    ContinuationForkCostResult,
    ForkValueResult,
    GroupBarrierResult,
    GroupCoefficientsResult,
    LengthNormalizationResult,
    RatioClipResult,
    RepeatedVerificationResult,
    RewardCompositionResult,
    RolloutSlotCycleResult,
    RolloutStepBudgetResult,
    VerifierPoolResult,
)
from .base import ForwardModel
from .utils import _time_fraction_seconds
from ...core._validation import validate_positive
from ...core.types import Quantity
from ...core.units import Q_
from ...physics.agents import (
    calc_independent_success,
    calc_mixed_outcome_fraction,
    calc_pass_posterior,
    calc_short_circuit_cost,
)
from ...physics.policy_gradient import (
    calc_binary_mean_se_bound,
    calc_continuation_fork_tokens,
    calc_group_relative_coefficients,
    calc_ratio_clip_room,
)
from ...physics.serving import calc_littles_law_occupancy
from mlsysim.core._rounding import at_most


def _ratio(a, b) -> float:
    r = a / b
    return float(r.to("").magnitude) if hasattr(r, "to") else float(r)


class RewardCompositionModel(ForwardModel):
    """How many accepted answers are wrong on average.

    **The question.** If the verifier rarely accepts mistakes, can mistakes still account
    for much of the reward?

    **The mix.** Separate correct attempts from incorrect ones. Multiply each count by its
    chance of acceptance. Divide the accepted mistakes by all accepts to get the chance that
    an accepted answer is wrong.

    **A worked case.** Suppose 10% of attempts are correct. The verifier accepts 90% of
    correct answers and 10% of mistakes. In 8 attempts each group contributes 0.72 accepts
    on average. Half the rewards go to mistakes. An individual batch can look quite
    different.
    """

    requires = ()
    produces = RewardCompositionResult

    def solve(
        self, tasks: int, group: int, pass_rate: float, false_accept_rate: float, valid_accept_rate: float
    ) -> RewardCompositionResult:
        """Separate true and false verifier acceptances in a rollout batch.

        Parameters
        ----------
        tasks : int
            Number of tasks in the update, a positive count.
        group : int
            Number of candidates per group, a positive count.
        pass_rate : float
            Underlying binary success probability in [0, 1].
        false_accept_rate : float
            Probability of accepting an incorrect rollout, in [0, 1].
        valid_accept_rate : float
            Probability of accepting a correct rollout, in [0, 1].

        Returns
        -------
        RewardCompositionResult
            Expected rollout and acceptance counts, plus the dimensionless false-accept share.

        Notes
        -----
        Equation: Multiply tasks by group size for total attempts. Multiply correct attempts by
        the valid acceptance rate and mistakes by the false acceptance rate. Their expected
        accepts must sum to a positive count to define the false share.

        Assumptions: Stationary conditional acceptance rates and a nonempty accepted population.

        Excludes: Correlated verifier errors and changes in policy quality.

        References
        ----------
        Derivation: Multiply rollout counts by correctness prevalence and conditional acceptance
        probabilities. The false-accept share divides the false joint count by all accepts, which is
        Bayes conditioning on acceptance.

        Examples
        --------
        >>> result = RewardCompositionModel().solve(2, 4, 0.5, 0.1, 0.9)
        >>> result.accepts == result.true_accepts + result.false_accepts
        True
        """
        n = tasks * group
        true_acc = n * pass_rate * valid_accept_rate
        false_acc = n * (1 - pass_rate) * false_accept_rate
        return RewardCompositionResult(
            rollouts=n,
            true_accepts=true_acc,
            false_accepts=false_acc,
            accepts=true_acc + false_acc,
            # Condition on acceptance with failure as the event of interest.
            false_share=calc_pass_posterior(1 - pass_rate, false_accept_rate, valid_accept_rate),
        )


class CenteredRewardModel(ForwardModel):
    """How far each terminal reward lies above or below a shared baseline.

    **The question.** Does a failed attempt receive a negative score?

    Subtract the baseline from each reward. A failure scores below zero only when its reward
    lies below the baseline. The gap between outcomes stays the same. Applying that score to
    every turn gives no way to distinguish a useful opening from a bad final move.
    """

    requires = ()
    produces = CenteredRewardResult

    def solve(self, baseline: float, passing_reward: float, failing_reward: float) -> CenteredRewardResult:
        """Subtract a shared baseline from passing and failing rewards.

        Parameters
        ----------
        baseline : float
            Fixed dimensionless reward baseline.
        passing_reward : float
            Dimensionless reward assigned to a passing rollout.
        failing_reward : float
            Dimensionless reward assigned to a failing rollout.

        Returns
        -------
        CenteredRewardResult
            Dimensionless centered scores for passing and failing outcomes.

        Notes
        -----
        Equation: score = reward - baseline for each outcome.

        Assumptions: A fixed baseline shared by both outcomes.

        Excludes: Gradient dynamics, temporal credit assignment, and learned baselines.

        References
        ----------
        Derivation: Centering translates each reward by the same baseline; it changes signs relative
        to that baseline without changing the difference between rewards.

        Examples
        --------
        >>> result = CenteredRewardModel().solve(0.5, 1.0, 0.0)
        >>> result.passing_score == -result.failing_score
        True
        """
        return CenteredRewardResult(passing_score=passing_reward - baseline, failing_score=failing_reward - baseline)


class ForkValueModel(ForwardModel):
    """How much the estimated chance of success changes across a turn.

    **The question.** Did a turn improve the odds of finishing correctly, or could sampling
    explain the change?

    **The comparison.** Generate independent endings from just before and just after the
    turn. Subtract the earlier pass fraction from the later one. Binary outcomes vary most
    when success and failure are equally likely. Use that worst case to bound each mean's
    variance, then add the variances because the samples are independent.

    In the example below the gain is 0.60 against a threshold of 0.14, twice the bound on
    the difference's standard error. This is a rule of thumb. Reusing random draws across
    forks changes the uncertainty.
    """

    requires = ()
    produces = ForkValueResult

    def solve(self, continuations: int, passes_before: int, passes_after: int) -> ForkValueResult:
        """Compare continuation pass fractions against sampling uncertainty.

        Parameters
        ----------
        continuations : int
            Positive number of independent continuations at each fork.
        passes_before : int
            Successful continuations before the turn, between zero and continuations.
        passes_after : int
            Successful continuations after the turn, between zero and continuations.

        Returns
        -------
        ForkValueResult
            Empirical success fractions, standard-error bounds, and the resolution decision.

        Notes
        -----
        Equation: Divide passes by continuations at each fork. The standard error of each fraction
        is bounded by one over twice the square root of the continuation count. A change in either
        direction is resolved at twice the difference's standard error bound.

        Assumptions: Independent Bernoulli continuations in the before and after samples.

        Excludes: Paired-sample covariance and a formal confidence-interval decision rule.

        References
        ----------
        Derivation: A binary outcome has variance at most one quarter. Divide by the continuation
        count to bound each mean's variance. For independent samples, add the bounds and take the
        square root to bound the standard error of the difference.

        Examples
        --------
        >>> result = ForkValueModel().solve(100, 20, 80)
        >>> result.value_after > result.value_before
        True
        """
        if not 0 <= passes_before <= continuations or not 0 <= passes_after <= continuations:
            raise ValueError("pass counts must lie between 0 and the continuations per fork")
        se = calc_binary_mean_se_bound(continuations)
        se_diff = math.sqrt(1 / (2 * continuations))
        delta = passes_after - passes_before
        # Squaring |delta| / k >= sqrt(2 / k) gives an exact comparison of counts.
        return ForkValueResult(
            value_before=passes_before / continuations,
            value_after=passes_after / continuations,
            difference=delta / continuations,
            se_bound=se,
            difference_se_bound=se_diff,
            resolution_threshold=2 * se_diff,
            resolved=delta**2 >= 2 * continuations,
        )


class ContinuationForkCostModel(ForwardModel):
    """How many extra tokens it takes to try alternate endings.

    **The question.** Where is it most expensive to branch?

    An early branch has almost the whole task left to generate. At each chosen boundary,
    multiply the turns left by tokens per turn and by the branch count. Add those tokens to
    the original run. Branching at every internal boundary makes total work grow
    quadratically with the number of turns.

    **A worked case.** In the example below, 40 original tokens become 160 generated tokens
    across the original run and its branches. Reading the shared opening again can add time
    even though it adds no generated tokens.
    """

    requires = ()
    produces = ContinuationForkCostResult

    def solve(self, turns: int, tokens_per_turn: int, branches: int, boundaries=None) -> ContinuationForkCostResult:
        """Count tokens generated by continuations from selected turn boundaries.

        Parameters
        ----------
        turns : int
            Positive number of turns in each base trajectory.
        tokens_per_turn : int
            Positive generated-token count per turn.
        branches : int
            Nonnegative continuation count at each selected boundary.
        boundaries : sequence, optional
            Distinct counts of completed turns at which to fork, after the start and before the
            end. None selects every internal boundary.

        Returns
        -------
        ContinuationForkCostResult
            Generated-token counts and the dimensionless expansion over the base trajectory.

        Notes
        -----
        Equation: Start with turns times tokens per turn. At each fork add remaining turns times
        tokens per turn times branches at that fork. The result counts branches across all forks.

        Assumptions: Equal token cost per turn and fixed branch count at selected boundaries.

        Excludes: Prompt rereads, caching, and variable-length continuations.

        References
        ----------
        Derivation: Each boundary retains its prefix and generates only the remaining turns for each
        branch. Adding those suffix lengths to the base transcript counts generated work without
        resending prefixes.

        Examples
        --------
        >>> result = ContinuationForkCostModel().solve(4, 10, 2)
        >>> result.total_tokens >= result.base_tokens
        True
        """
        base, count, total = calc_continuation_fork_tokens(turns, tokens_per_turn, branches, boundaries)
        return ContinuationForkCostResult(base_tokens=base, branches=count, total_tokens=total, multiple=total / base)


class GroupCoefficientsModel(ForwardModel):
    """How strongly each rollout scores relative to its group.

    **The question.** What distinguishes a pass in a struggling group from a pass among
    other successes?

    **The comparison.** Subtract the group's mean reward. A rare pass sits farther above
    that mean. Divide by the standard deviation plus a stabilizer to put the differences on
    a common scale. Using the sample deviation increases the divisor for a group with varied
    rewards, so the coefficients shrink.

    In the example below the mean is 0.5 and the passing coefficient is 0.83. Every token in
    that rollout receives the same coefficient. Its effect on the network also depends on
    the gradient.
    """

    requires = ()
    produces = GroupCoefficientsResult

    def solve(self, rewards, stabilizer: float, bessel: bool = False) -> GroupCoefficientsResult:
        """Center and scale rewards within a rollout group.

        Parameters
        ----------
        rewards : sequence of float
            Supply at least one dimensionless reward, or at least two for sample deviation.
        stabilizer : float
            Nonnegative term added to the denominator. Equal rewards require a positive value.
        bessel : bool
            Use sample standard deviation when True and population deviation otherwise.

        Returns
        -------
        GroupCoefficientsResult
            Group size, reward mean and standard deviation, and dimensionless coefficients.

        Notes
        -----
        Equation: coefficient_i=(reward_i-mean)/(std+stabilizer).

        Assumptions: One finite reward group; Bessel correction follows the supplied flag.

        Excludes: Policy updates, clipping, and the effect of these coefficients on learning.

        References
        ----------
        Derivation: Subtracting the group mean yields centered rewards. Dividing by the chosen
        standard deviation plus stabilizer defines the normalized update coefficients.

        Examples
        --------
        >>> result = GroupCoefficientsModel().solve([0.0, 1.0], 0.1)
        >>> abs(result.coefficient_sum) < 1e-12
        True
        """
        mean, std, coefs = calc_group_relative_coefficients(rewards, stabilizer, bessel)
        return GroupCoefficientsResult(
            group=len(coefs), mean=mean, std=std, coefficients=coefs, coefficient_sum=sum(coefs)
        )


class LengthNormalizationModel(ForwardModel):
    """How much weight each token gets when rollouts count equally.

    **The question.** Does equal weight per answer give equal weight per token?

    Averaging each answer's loss spreads its coefficient across its own tokens. Divide the
    longer length by the shorter to get the relative weight of a short answer's token. This
    compares loss weights. Actual parameter changes also depend on what each token teaches
    the model.
    """

    requires = ()
    produces = LengthNormalizationResult

    def solve(self, short_tokens: int, long_tokens: int) -> LengthNormalizationResult:
        """Compare per-token weights under equal trajectory weighting.

        Parameters
        ----------
        short_tokens : int
            Positive token count of the shorter rollout.
        long_tokens : int
            Positive token count of the longer rollout.

        Returns
        -------
        LengthNormalizationResult
            Dimensionless ratio of the shorter rollout's per-token coefficient to the longer one.

        Notes
        -----
        Equation: per_token_ratio=long_tokens/short_tokens.

        Assumptions: Equal rollout coefficients and separate per-rollout mean losses.

        Excludes: Actual gradients, reward differences, and predicted sequence-length drift.

        References
        ----------
        Derivation: Equal trajectory weight is divided among its tokens; the ratio of per-token
        weights is therefore the inverse ratio of trajectory lengths.

        Examples
        --------
        >>> result = LengthNormalizationModel().solve(10, 20)
        >>> result.per_token_ratio == 20 / 10
        True
        """
        return LengthNormalizationResult(per_token_ratio=long_tokens / short_tokens)


class RolloutStepBudgetModel(ForwardModel):
    """How many rollouts it takes to see both success and failure on the same task.

    **The question.** How much generation buys a comparison within a group?

    **The tradeoff.** Larger groups cost more but are less likely to agree unanimously.
    Subtract the probabilities of all passes and all failures from certainty. Divide group
    size by the remaining probability to count attempts per mixed group, including the
    groups spent waiting for one.

    **A worked case.** In the example below an update generates 240 tokens. A group has an
    87.5% chance of mixed outcomes, so a useful comparison costs 4.57 rollouts on average.
    Similar mistakes across attempts can make this independent sampling estimate optimistic.
    """

    requires = ()
    produces = RolloutStepBudgetResult

    def solve(
        self, tasks: int, group: int, turns: int, tokens_per_turn: int, pass_rate: float
    ) -> RolloutStepBudgetResult:
        """Count rollout tokens and groups containing both outcome classes.

        Parameters
        ----------
        tasks : int
            Number of tasks in the update, a positive count.
        group : int
            Number of candidates per group, a positive count.
        turns : int
            Positive number of turns in each base trajectory.
        tokens_per_turn : int
            Positive generated-token count per turn.
        pass_rate : float
            Underlying binary success probability in [0, 1].

        Returns
        -------
        RolloutStepBudgetResult
            Rollout and token counts, contrast probability and rollouts per informative group. The
            last is infinite when a group contains one rollout or the policy always passes or
            always fails.

        Notes
        -----
        Equation: Multiply tasks, group size, turns and tokens per turn for total tokens. For
        contrast, subtract the all-pass and all-fail probabilities from one. Each is the
        corresponding outcome probability raised to the group size.

        Assumptions: Independent binary outcomes with one shared pass probability.

        Excludes: Correlated outcomes, token-length variance, and update effectiveness.

        References
        ----------
        Derivation: Token volume multiplies tasks, rollouts, turns, and tokens per turn. Subtracting
        all-pass and all-fail group probabilities from one leaves groups with both outcomes.

        Examples
        --------
        >>> result = RolloutStepBudgetModel().solve(2, 4, 3, 10, 0.5)
        >>> result.step_tokens == result.rollouts * result.rollout_tokens
        True
        """
        contrast = calc_mixed_outcome_fraction(pass_rate, group)
        rollouts = tasks * group
        per_rollout = turns * tokens_per_turn
        return RolloutStepBudgetResult(
            rollouts=rollouts,
            rollout_tokens=per_rollout,
            step_tokens=rollouts * per_rollout,
            contrast=contrast,
            silent_share=1 - contrast,
            rollouts_per_informative_group=group / contrast if contrast > 0 else math.inf,
        )


class RepeatedVerificationModel(ForwardModel):
    """How often repeated checks accept mistakes and reject correct answers.

    **The question.** What does requiring every trial to pass buy?

    **The tradeoff.** An incorrect answer must get lucky repeatedly. A correct answer can
    lose on any trial. Multiply independent pass probabilities for the final verdict. For
    work, count a trial only if all earlier checks passed.

    **A worked case.** In the example below repeated checks accept 1% of wrong answers but
    reject 19% of correct ones. The separate group probability describes a single check per
    wrong answer. Repeating a verifier that always misses the same defect offers no such
    protection.
    """

    requires = ()
    produces = RepeatedVerificationResult

    def solve(self, incorrect_pass: float, correct_pass: float, trials: int, group: int) -> RepeatedVerificationResult:
        """Compute acceptance errors and trial cost for an all-pass rule.

        Parameters
        ----------
        incorrect_pass : float
            Probability an incorrect candidate passes one trial, in [0, 1].
        correct_pass : float
            Probability a correct candidate passes one trial, in [0, 1].
        trials : int
            Positive count of verification trials per candidate.
        group : int
            Number of candidates per group, a positive count.

        Returns
        -------
        RepeatedVerificationResult
            Acceptance and rejection probabilities and expected counts of executed trials.

        Notes
        -----
        Equation: With pass probability q per check, all n checks pass with probability ``q**n``.
        Rejection has the complementary probability. Expected checks sum ``q**j`` for j from zero
        through n minus one. The group result instead counts the chance that any wrong candidate
        passes a single check.

        Assumptions: Independent identically distributed trials and first-failure termination.

        Excludes: Persistent verifier bias and correlated repeated judgments.

        References
        ----------
        Derivation: Independent pass probabilities multiply across required trials. For early
        rejection, trial j is reached only after the preceding trials pass, so summing those
        survival probabilities gives expected work.

        Examples
        --------
        >>> result = RepeatedVerificationModel().solve(0.1, 0.9, 2, 4)
        >>> result.incorrect_accepted < 0.1
        True
        """
        # Unit trial costs make expected cost equal the expected number of checks.
        ones = [1.0] * trials
        e_bad, _ = calc_short_circuit_cost([incorrect_pass] * trials, ones)
        e_good, _ = calc_short_circuit_cost([correct_pass] * trials, ones)
        return RepeatedVerificationResult(
            group_false_pass=calc_independent_success(incorrect_pass, group),
            incorrect_accepted=incorrect_pass**trials,
            correct_rejected=1 - correct_pass**trials,
            expected_trials_incorrect=e_bad,
            expected_trials_correct=e_good,
        )


class RatioClipModel(ForwardModel):
    """Where the upper ratio clip takes effect for a token.

    **The question.** How far can a token's probability rise before clipping changes the
    objective?

    For a token with positive advantage, multiply its old probability by one plus epsilon. A rare
    token needs a smaller absolute rise to reach this threshold than a common token. No
    probability can reach a threshold above one. At zero old probability the ratio is undefined,
    even though the formula returns zero for the threshold. Clipping limits the token's
    contribution to the objective. The optimizer can still move past the threshold.
    """

    requires = ()
    produces = RatioClipResult

    def solve(self, epsilon: float, probability: float) -> RatioClipResult:
        """Translate a probability-ratio clip into absolute probability headroom.

        Parameters
        ----------
        epsilon : float
            Nonnegative dimensionless symmetric ratio-clip width.
        probability : float
            Old token probability in [0, 1].

        Returns
        -------
        RatioClipResult
            Dimensionless probability ceiling and rise, plus whether the ceiling lies below one.

        Notes
        -----
        Equation: The rise is old probability times epsilon. Add it to the old probability for the
        threshold. ``binds`` only tests whether that threshold is below one.

        Assumptions: A symmetric probability-ratio upper clip for one token.

        Excludes: Probability renormalization across tokens and optimizer dynamics.

        References
        ----------
        Derivation: Multiplying the original probability by the upper ratio clip gives its clipped
        ceiling; subtracting the original probability gives the rise to the clipping point.

        Examples
        --------
        >>> result = RatioClipModel().solve(0.2, 0.5)
        >>> result.binds
        True
        """
        ceiling, rise = calc_ratio_clip_room(probability, epsilon)
        return RatioClipResult(ceiling=ceiling, rise=rise, binds=not at_most(1.0, ceiling))


class RolloutSlotCycleModel(ForwardModel):
    """How many episodes a sandbox can run with a cold reset or a snapshot.

    **The question.** Will restoring a snapshot free enough time to run more episodes?

    **The cycle.** A slot stays occupied while the model decides, the tool runs, the
    verifier assesses the result and the sandbox resets. Divide the slot count by that full
    cycle time. A snapshot shortens only the last part.

    In the example below, halving reset time shortens the cycle from 12 s to 11 s. The other
    10 s remain even with an instant reset. Overlapping tool calls would change that floor.
    """

    requires = ()
    produces = RolloutSlotCycleResult

    def solve(
        self,
        slots: int,
        decisions: int,
        model_time: Quantity,
        tool_time: Quantity,
        assessment_time: Quantity,
        cold_reset: Quantity,
        snapshot_reset: Quantity,
    ) -> RolloutSlotCycleResult:
        """Estimate slot occupancy and throughput over rollout-reset cycles.

        Parameters
        ----------
        slots : int
            Positive count of independently occupied sandbox slots.
        decisions : int
            Nonnegative number of model/tool decisions per episode.
        model_time : Quantity
            Time quantity per model invocation, nonnegative.
        tool_time : Quantity
            Time quantity per tool invocation, nonnegative.
        assessment_time : Quantity
            Nonnegative time quantity for final assessment.
        cold_reset : Quantity
            Positive time quantity for a cold reset.
        snapshot_reset : Quantity
            Positive time quantity for a snapshot reset.

        Returns
        -------
        RolloutSlotCycleResult
            Work and cycle times in seconds, episodes per hour, and dimensionless capacity ratios.

        Notes
        -----
        Equation: Each decision takes model time plus tool time. Add assessment once for total
        work and a reset for the full cycle. Divide slots by cycle time in hours for episodes per
        hour.

        Assumptions: Serial fixed-duration stages and one episode per slot.

        Excludes: Queueing, overlapping stages, startup variance, and resource contention.

        References
        ----------
        Derivation: Serial model and tool stages accumulate over turns, then assessment and reset
        extend the cycle. Dividing available slots by cycle duration gives the capacity bound.

        Examples
        --------
        >>> from mlsysim.core.units import Q_
        >>> result = RolloutSlotCycleModel().solve(
        ...     2, 3, Q_("1 s"), Q_("2 s"), Q_("1 s"), Q_("2 s"), Q_("1 s"))
        >>> result.snapshot_cycle < result.cold_cycle
        True
        """
        work = (decisions * (model_time + tool_time) + assessment_time).to("s")
        cold = (work + cold_reset).to("s")
        snap = (work + snapshot_reset).to("s")
        cold_rate = (slots / cold).to("1/hour").magnitude
        snap_rate = (slots / snap).to("1/hour").magnitude
        return RolloutSlotCycleResult(
            work=work,
            cold_cycle=cold,
            snapshot_cycle=snap,
            cold_work_share=_ratio(work, cold),
            snapshot_work_share=_ratio(work, snap),
            cold_episodes_per_hour=cold_rate,
            snapshot_episodes_per_hour=snap_rate,
            capacity_ratio=snap_rate / cold_rate,
            reset_ratio=_ratio(cold_reset, snapshot_reset),
        )


class GroupBarrierModel(ForwardModel):
    """How long a group holds its slots and how much of that time goes unused.

    **The question.** What does a slow rollout cost the rest of its group?

    All members start together and keep their slots until the last finishes. The mean
    duration divided by the longest gives the busy fraction. In the example below, 25% of
    reserved time goes unused. A scheduler that starts new work in finished slots can
    reclaim that time.
    """

    requires = ()
    produces = GroupBarrierResult

    def solve(self, latencies) -> GroupBarrierResult:
        """Measure synchronous group delay and idle slot time.

        Parameters
        ----------
        latencies : sequence of Quantity
            Nonempty sequence of positive, mutually compatible time quantities.

        Returns
        -------
        GroupBarrierResult
            Number of rollouts in the group, shortest, mean and longest durations, and the
            fraction of reserved slot time spent idle.

        Notes
        -----
        Equation: barrier=max(latencies); idle_share=1-mean(latencies)/barrier.

        Assumptions: All group members begin together and reserve their slots until the barrier.

        Excludes: Staggered starts, slot reuse, and distributed synchronization traffic.

        References
        ----------
        Derivation: A barrier releases at the longest latency. Each shorter member idles for the
        difference; summing those differences and dividing by total reserved slot-time gives idle
        share.

        Examples
        --------
        >>> from mlsysim.core.units import Q_
        >>> result = GroupBarrierModel().solve([Q_("1 s"), Q_("2 s")])
        >>> result.fastest <= result.mean <= result.barrier
        True
        """
        group = len(latencies)
        barrier = max(latencies)
        mean = sum(latencies, 0 * latencies[0]) / group
        return GroupBarrierResult(
            group=group, fastest=min(latencies), barrier=barrier, mean=mean, idle_share=1 - _ratio(mean, barrier)
        )


class VerifierPoolModel(ForwardModel):
    """How many workers can keep up with a stream of verification requests.

    **The question.** How large a pool keeps average utilization below the chosen target or
    at it?

    **The method.** Each arrival occupies a worker for the sum of its trial times. Multiply
    by arrivals per second to find the average number busy. Divide by the target busy
    fraction and round up because workers come in whole units.

    **A worked case.** The example below keeps 2 workers busy on average and calls for 3 to
    leave spare capacity. Every trial runs here. Stopping on failure can lower demand, while
    bursts can still produce a queue.
    """

    requires = ()
    produces = VerifierPoolResult

    def solve(
        self, trajectories: int, interval: Quantity, trials: int, trial_time: Quantity, target_utilization: float
    ) -> VerifierPoolResult:
        """Size a verifier pool from arrival load and utilization target.

        Parameters
        ----------
        trajectories : int
            Positive completed-trajectory count in the observation interval.
        interval : Quantity
            Positive observation interval as a time quantity.
        trials : int
            Positive count of verification trials per candidate.
        trial_time : Quantity
            Positive service time quantity per verification trial.
        target_utilization : float
            Target busy fraction in (0, 1].

        Returns
        -------
        VerifierPoolResult
            Arrival rate in inverse seconds, mean busy-worker counts, integer slots, and utilization.

        Notes
        -----
        Equation: Arrivals per second times seconds per trial gives the mean busy workers for a
        single trial per arrival. Multiply by trials per arrival, divide by target utilization and
        round up for the worker count.

        Assumptions: Stationary arrivals, every trial executed, and identical workers.

        Excludes: Queueing-tail guarantees, early trial termination, and burst arrivals.

        References
        ----------
        Derivation: Arrival rate times trials per arrival times trial duration gives offered busy-
        slot demand. Divide by the utilization target and round up to obtain an integer pool size.

        Examples
        --------
        >>> from mlsysim.core.units import Q_
        >>> result = VerifierPoolModel().solve(10, Q_("1 s"), 2, Q_("0.1 s"), 0.8)
        >>> result.utilization <= 0.8
        True
        """
        validate_positive(trajectories, "trajectories")
        validate_positive(interval, "interval")
        validate_positive(trials, "trials")
        validate_positive(trial_time, "trial_time")
        if not 0 < target_utilization <= 1:
            raise ValueError("target_utilization must be in (0, 1]")
        # Preserve decimal inputs through the ceiling so an exact fit costs no extra worker.
        rate = trajectories / _time_fraction_seconds(interval)
        one = calc_littles_law_occupancy(rate, _time_fraction_seconds(trial_time))
        busy = trials * one
        slots = math.ceil(busy / Fraction(str(target_utilization)))
        return VerifierPoolResult(
            arrival_rate=Q_(float(rate), "1/s"),
            one_trial_busy=float(one),
            busy=float(busy),
            slots=slots,
            utilization=float(busy / slots),
        )
