"""What does an agent spend per task that passes its check?

Start with ``CohortAttemptCostModel``. A cohort is a group of tasks run under the same rules. A
check at the end of each attempt decides whether to accept the result. Even a rejected attempt used
tokens and ran tools. Its bill belongs in the total that the accepted tasks must cover.

The other models change what happens along the way. Read them in the order a task encounters the
costs.

- Admission and waiting. ``TrajectoryAdmissionModel`` counts the tokens that new tasks demand.
  ``KingmanQueueModel`` prices the time they spend in line.
- A conversation. ``PrefixCacheBillModel`` prices repeated text. ``CompactionPaybackModel`` compares
  that bill with the cost of writing a summary.
- Elapsed time. ``SerialEpisodeModel`` separates model calls from other work.
  ``SpeculativeEpisodeModel`` changes only decode time. Drafting can slow the episode when
  too few guesses pass verification.
- Rejection. ``RetryPolicyModel``, ``ModelCascadeModel``, and ``ArchitectureChoiceModel`` follow
  another attempt, a different model, or a handoff to a person.
- Spending limits. ``ConservedBudgetModel`` tracks what a parent can still promise while its
  children run.
- Investment. ``WorkloadLeverModel`` compares changes to the bill. ``DedicatedBreakEvenModel`` and
  ``AdaptationPaybackModel`` ask how much work repays an investment.
"""

from __future__ import annotations

from fractions import Fraction
from numbers import Integral
from typing import Dict, Mapping, Optional, Sequence


from ..results import (
    AdaptationPaybackResult,
    ArchitectureChoiceResult,
    CohortAttemptCostResult,
    CompactionPaybackResult,
    ConservedBudgetResult,
    DedicatedBreakEvenResult,
    KingmanQueueResult,
    ModelCascadeResult,
    PrefixCacheBillResult,
    RetryPolicyResult,
    SerialEpisodeResult,
    SpeculativeEpisodeResult,
    TokenPriceComparisonResult,
    TrajectoryAdmissionResult,
    WorkloadLeverResult,
    WorkloadLeverRow,
)
from .base import ForwardModel
from ...core._validation import validate_nonnegative, validate_positive, validate_range
from ...core.types import Quantity
from ...core.units import USD as _USD, ureg
from ...physics.agents import calc_independent_success
from ...physics.serving import calc_kingman_wait_ratio, calc_speculative_round_speedup
from mlsysim.core._rounding import ceil_count


_MTOK = 1_000_000


def _usd(q) -> float:
    return float(q.to("USD").magnitude)


def _per_mtok(price: Quantity) -> float:
    """Dollars per million tokens, as a plain number."""
    return float(price.to("USD / Mtoken").magnitude)


class CohortAttemptCostModel(ForwardModel):
    """
    Cost per accepted task, with and without paying someone to review rejections.

    **The question.** If a cheaper model fails more often, does it still save money?

    **The bill.** Each turn pays for the prompt, the reply, and the environment where the agent
    works. Each attempt pays for a final check. Divide the entire bill by the number that pass. For
    the second estimate, add the cost of reviewing every rejection before dividing.

    **A worked case.** Each attempt spends $1 on tokens, $1 on the environment, and $1 on the check.
    For 10 tasks the bill is $30. If 5 pass, each success costs $6. Paying $1 to review each
    rejection raises that to $7.

    **What counts as success.** Review adds expense without changing the accepted count. If a
    reviewer can resolve the task, see ``ArchitectureChoiceModel``.
    """

    requires = ()
    produces = CohortAttemptCostResult

    def solve(
        self,
        tasks: int,
        accepted: int,
        input_price: Quantity,
        output_price: Quantity,
        turns: int,
        input_tokens_per_turn: int,
        output_tokens_per_turn: int,
        environment_per_turn: Quantity,
        assessment_per_attempt: Quantity,
        triage_per_rejected: Quantity,
    ) -> CohortAttemptCostResult:
        """Calculate settled cohort spend per accepted task.

        Parameters
        ----------
        tasks : int
            Number of initiated tasks. Positive integer.
        accepted : int
            Accepted tasks, with 0 < accepted <= tasks.
        input_price : Quantity
            Fresh input tariff, as a quantity convertible to USD/Mtoken.
        output_price : Quantity
            Output tariff, as a quantity convertible to USD/Mtoken.
        turns : int
            Number of model turns. Positive integer.
        input_tokens_per_turn : int
            Fresh input count per turn, in tokens.
        output_tokens_per_turn : int
            Generated count per turn, in tokens.
        environment_per_turn : Quantity
            Environment charge per turn, convertible to USD.
        assessment_per_attempt : Quantity
            Assessment charge per attempt, convertible to USD.
        triage_per_rejected : Quantity
            Human triage charge per rejected attempt, convertible to USD.

        Returns
        -------
        CohortAttemptCostResult
            Per-attempt and cohort USD amounts as floats, rejected-task counts,
            USD per accepted task, and rejected-to-accepted count ratio.

        Notes
        -----
        Equation: Use prices per token. C = turns × (input_tokens × p_in + output_tokens × p_out +
        environment) + assessment. Cost per acceptance = tasks × C / accepted.

        Assumptions: Every task makes one bounded attempt with the same token budget. Accepted is
        positive and no greater than tasks.

        Excludes: Taxes, volume discounts, correlated retry costs, and time-varying tariffs.

        References
        ----------
        Derivation: Sum token charges and environment charges over turns, then add the
        once-per-attempt assessment. Multiply by initiated tasks before dividing
        by accepted tasks so rejected attempts remain in the numerator.

        Examples
        --------
        >>> from mlsysim.core.units import Q_
        >>> r = CohortAttemptCostModel().solve(10, 5, Q_('1 USD/Mtoken'), Q_('2 USD/Mtoken'), 1,
        ...     100, 10, Q_('1 USD'), Q_('1 USD'), Q_('1 USD'))
        >>> r.rejected == 5
        True
        """
        p_in, p_out = _per_mtok(input_price), _per_mtok(output_price)
        env, assess, triage = _usd(environment_per_turn), _usd(assessment_per_attempt), _usd(triage_per_rejected)
        model = turns * (input_tokens_per_turn * p_in + output_tokens_per_turn * p_out) / 1e6
        attempt = model + turns * env + assess
        total = tasks * attempt
        rejected = tasks - accepted
        total_h = total + rejected * triage
        return CohortAttemptCostResult(
            model_cost=model,
            environment_cost=turns * env,
            attempt_cost=attempt,
            cohort_cost=total,
            rejected=rejected,
            cost_per_accepted=total / accepted,
            rejected_per_accepted=rejected / accepted,
            cohort_cost_with_triage=total_h,
            cost_per_accepted_with_triage=total_h / accepted,
        )

    @staticmethod
    def compare(
        baseline: CohortAttemptCostResult,
        alternative: CohortAttemptCostResult,
        baseline_accepted: int,
        alternative_accepted: int,
    ) -> TokenPriceComparisonResult:
        """Compare cost and acceptance changes between equivalent cohorts.

        Parameters
        ----------
        baseline : CohortAttemptCostResult
            Baseline USD costs. Denominators must be positive.
        alternative : CohortAttemptCostResult
            Alternative USD costs under equivalent task definitions.
        baseline_accepted : int
            Positive baseline accepted count.
        alternative_accepted : int
            Alternative accepted count over the same cohort size.

        Returns
        -------
        TokenPriceComparisonResult
            Original cohort results and dimensionless alternative/baseline cost
            ratios and relative model, attempt, and acceptance reductions.

        Notes
        -----
        Equation: cost_ratio = alternative.cost_per_accepted / baseline.cost_per_accepted. Cuts =
        1-alternative/baseline.

        Assumptions: Equivalent task mix, acceptance gate, and cohort sizes.

        Excludes: Statistical uncertainty and causal attribution.

        References
        ----------
        Derivation: Normalize each alternative cost or count by its corresponding baseline. Subtract
        from one for a relative reduction.

        Examples
        --------
        >>> from mlsysim.core.units import Q_
        >>> r = CohortAttemptCostModel().solve(10, 5, Q_('1 USD/Mtoken'), Q_('2 USD/Mtoken'), 1,
        ...     100, 10, Q_('1 USD'), Q_('1 USD'), Q_('1 USD'))
        >>> CohortAttemptCostModel.compare(r, r, 5, 5).cost_ratio == 1
        True
        """
        return TokenPriceComparisonResult(
            baseline=baseline,
            alternative=alternative,
            cost_ratio=alternative.cost_per_accepted / baseline.cost_per_accepted,
            cost_ratio_with_triage=alternative.cost_per_accepted_with_triage / baseline.cost_per_accepted_with_triage,
            model_cut=1 - alternative.model_cost / baseline.model_cost,
            attempt_cut=1 - alternative.attempt_cost / baseline.attempt_cost,
            acceptance_cut=1 - alternative_accepted / baseline_accepted,
        )


class PrefixCacheBillModel(ForwardModel):
    """
    The bill for a growing conversation with and without prefix caching.

    **The question.** Why does the bill keep growing when the server remembers earlier turns?

    **What repeats.** Each call sends the conversation so far. Add the prompt lengths to count all
    input. The last prompt contains every token that appeared for the first time, so subtract its
    length to count rereads. Even a small charge per reread can dominate a long conversation.

    **A worked case.** Start with 100 tokens and append 10 for the next call. Across both calls the
    server sees 210 tokens. Only 110 are fresh. With perfect reuse the other 100 earn the discount.

    **Cache misses.** The result reports the extra charge for misses separately. Supply the miss
    fraction yourself if other conversations can evict the prefix.
    """

    requires = ()
    produces = PrefixCacheBillResult

    def solve(
        self,
        turns: int,
        first_prompt: int,
        appended: int,
        output_per_turn: int,
        input_price: Quantity,
        cached_fraction: float,
        output_price: Quantity,
        miss_fraction: float,
    ) -> PrefixCacheBillResult:
        """Price append-only prompts with ideal prefix reuse.

        Parameters
        ----------
        turns : int
            Number of model turns. Positive integer.
        first_prompt : int
            Initial prompt length, in tokens.
        appended : int
            Tokens appended between consecutive calls.
        output_per_turn : int
            Generated tokens per turn.
        input_price : Quantity
            Fresh input tariff, as a quantity convertible to USD/Mtoken.
        cached_fraction : float
            Cached-input price divided by fresh-input price, in [0,1].
        output_price : Quantity
            Output tariff, as a quantity convertible to USD/Mtoken.
        miss_fraction : float
            Fraction of reusable prefix charged fresh, in [0,1].

        Returns
        -------
        PrefixCacheBillResult
            Sent and fresh token counts, cached and uncached USD quantity bills,
            dimensionless cost ratios, and per-turn USD amounts as floats.

        Notes
        -----
        Equation: For H turns, initial length s0 and append length delta, sent = H × s0 + delta × H
        × (H - 1) / 2. Fresh tokens = s0 + (H - 1) × delta. Input bill = p_in × (fresh +
        cached_fraction × (sent - fresh)) at the per-token rate.

        Assumptions: Positive turn count. cached_fraction and miss_fraction lie in [0,1]. Only
        unchanged prefixes are eligible.

        Excludes: Cache capacity, eviction, cache-write charges, and changes in generation latency.

        References
        ----------
        Derivation: Sum the arithmetic progression of prompt lengths. Each token is
        fresh on its first appearance. Subsequent appearances form the cached
        portion. Apply the two tariffs separately, then add generated-token cost.

        Examples
        --------
        >>> from mlsysim.core.units import Q_
        >>> r = PrefixCacheBillModel().solve(2, 100, 10, 5, Q_('1 USD/Mtoken'), 0.1,
        ...     Q_('2 USD/Mtoken'), 0.0)
        >>> r.sent_tokens == 210 and r.fresh_tokens == 110
        True
        """
        p_in, p_out = _per_mtok(input_price) * _USD, _per_mtok(output_price) * _USD
        s0, delta, k, cs = first_prompt, appended, output_per_turn, cached_fraction
        # The earliest append appears in every prompt after the first, the last in only one.
        sent = turns * s0 + delta * turns * (turns - 1) // 2
        fresh = s0 + delta * (turns - 1)
        in_nocache = sent * p_in / 1_000_000
        in_cache = (fresh + cs * (sent - fresh)) * p_in / 1_000_000
        out_cost = turns * k * p_out / 1_000_000
        total_nocache, total_cache = in_nocache + out_cost, in_cache + out_cost
        cached_reads = cs * (sent - fresh) * p_in / 1_000_000
        # The cached bill already includes the discounted part of each miss.
        miss = miss_fraction * (sent - fresh) * (1 - cs) * p_in / 1_000_000
        pin, pc, pout = _per_mtok(input_price) / 1e6, cs * _per_mtok(input_price) / 1e6, _per_mtok(output_price) / 1e6
        lengths = [s0 + (t - 1) * delta for t in range(1, turns + 1)]
        per_no = [L * pin + k * pout for L in lengths]
        per_re = [
            (s0 if t == 1 else delta) * pin + (0 if t == 1 else L - delta) * pc + k * pout
            for t, L in enumerate(lengths, 1)
        ]
        return PrefixCacheBillResult(
            sent_tokens=sent,
            fresh_tokens=fresh,
            input_uncached=in_nocache,
            input_cached=in_cache,
            output_cost=out_cost,
            total_uncached=total_nocache,
            total_cached=total_cache,
            cache_ratio=float((total_nocache / total_cache).to_base_units().magnitude),
            cached_reread_cost=cached_reads,
            reread_share=float((cached_reads / total_cache).to_base_units().magnitude),
            miss_cost=miss,
            miss_share=float((miss / total_cache).to_base_units().magnitude),
            per_turn_uncached=per_no,
            per_turn_cached=per_re,
        )


class CompactionPaybackModel(ForwardModel):
    """
    How many calls it takes for a shorter transcript to repay the cost of summarizing it.

    **The question.** Will the conversation last long enough to recover the cost of a summary?

    **Where the saving starts.** Both paths read the original prompt. The shorter path also
    generates a summary and reads the replacement text at full price. Only later calls save money.
    Each avoids paying the cached rate on the tokens removed.

    Divide the extra charge by the saving per later call and round up. Include the call that made
    the change when comparing this count with the calls left. A summary that loses instructions can
    force retries and wipe out the saving.
    """

    requires = ()
    produces = CompactionPaybackResult

    def solve(
        self,
        turns: int,
        first_prompt: int,
        appended: int,
        input_price: Quantity,
        cached_fraction: float,
        output_price: Quantity,
        compact_turn: int,
        compact_to: int,
        summary_tokens: int,
    ) -> CompactionPaybackResult:
        """Compute when a context summary repays its token bill.

        Parameters
        ----------
        turns : int
            Number of model turns. Positive integer.
        first_prompt : int
            Initial prompt length, in tokens.
        appended : int
            Tokens appended between consecutive calls.
        input_price : Quantity
            Fresh input tariff, as a quantity convertible to USD/Mtoken.
        cached_fraction : float
            Cached-input price divided by fresh-input price, in (0,1] for finite payback.
        output_price : Quantity
            Output tariff, as a quantity convertible to USD/Mtoken.
        compact_turn : int
            One-based compaction call index within the trajectory.
        compact_to : int
            Summary context length in tokens, smaller than the replaced context.
        summary_tokens : int
            Generated summary tokens billed at the output tariff.

        Returns
        -------
        CompactionPaybackResult
            Context and remaining-call counts, USD quantity costs and savings,
            integer break-even call count, and per-horizon net USD floats.

        Notes
        -----
        Equation: upfront = p_out × summary_tokens + p_in × compact_to. Saving =
        (context_at_compaction-compact_to) × cached_fraction × p_in. Crossing =
        1+ceil(upfront/saving).

        Assumptions: The summary preserves the required task state. compact_turn is within the
        trajectory. Positive cached price and positive token reduction.

        Excludes: Changes in answer quality, latency, and later summary regeneration.

        References
        ----------
        Derivation: The summary generation and first fresh summary read are upfront
        charges. Each later call avoids the same cached-context bill. Divide
        upfront cost by this saving, round up, and include the compaction call.

        Examples
        --------
        >>> from mlsysim.core.units import Q_
        >>> r = CompactionPaybackModel().solve(10, 1000, 10, Q_('1 USD/Mtoken'), 0.5,
        ...     Q_('2 USD/Mtoken'), 2, 100, 10)
        >>> r.per_call_saving > Q_('0 USD')
        True
        """
        if not 1 <= compact_turn <= turns:
            raise ValueError("compact_turn must be within the trajectory")
        if not 0 < cached_fraction <= 1:
            raise ValueError("Finite payback requires cached_fraction in (0, 1]")
        # Account in USD per token at the stated decimal tariffs. A rounded
        # quotient just above an integer would delay payback by one call.
        fresh_rate = Fraction(str(_per_mtok(input_price))) / _MTOK
        cached_rate = fresh_rate * Fraction(str(cached_fraction))
        output_rate = Fraction(str(_per_mtok(output_price))) / _MTOK
        ctx_at = first_prompt + (compact_turn - 1) * appended
        rest = turns - compact_turn + 1
        if compact_to >= ctx_at or cached_rate <= 0:
            raise ValueError("Finite payback requires a shorter context and a positive cached price")

        def input_bill(context: int, first_fresh: int, calls: int) -> Fraction:
            """Charge the initial prompt and each append-only call at the two input rates."""
            sent = calls * context + appended * calls * (calls - 1) // 2
            fresh = first_fresh + (calls - 1) * appended
            return fresh * fresh_rate + (sent - fresh) * cached_rate

        # At turn one there is no cached prefix for the summary call to reuse.
        first_fresh = first_prompt if compact_turn == 1 else appended
        first_keep = input_bill(ctx_at, first_fresh, 1)
        summary_charge = summary_tokens * output_rate
        summary_cost = first_keep + summary_charge
        # Both paths read the original context. Only the summary and its first read are extra.
        upfront = summary_charge + compact_to * fresh_rate
        saving = (ctx_at - compact_to) * cached_rate
        n_star = 1 + ceil_count(upfront / saving)
        keep_cost = input_bill(ctx_at, first_fresh, rest)
        comp_cost = input_bill(compact_to, compact_to, rest)
        net = {n: float(upfront - (n - 1) * saving) for n in range(1, turns + 1)}
        return CompactionPaybackResult(
            context_at_compaction=ctx_at,
            remaining_calls=rest,
            summary_cost=float(summary_cost) * _USD,
            upfront=float(upfront) * _USD,
            per_call_saving=float(saving) * _USD,
            breakeven_calls=n_star,
            keep_cost=float(keep_cost) * _USD,
            compact_cost=float(comp_cost) * _USD,
            compact_total=float(comp_cost + summary_cost) * _USD,
            gap_before=float(upfront - (n_star - 2) * saving) * _USD,
            saving_at=float((n_star - 1) * saving - upfront) * _USD,
            net_by_calls=net,
        )


class RetryPolicyModel(ForwardModel):
    """
    Success probability and cost per accepted task for early stopping and parallel retries.

    **The question.** How much does it cost to launch every attempt at once?

    **The tradeoff.** A batch can finish sooner, but every attempt runs even if the first succeeds.
    Both policies fail only when every attempt fails. With early stopping, each attempt that runs
    has the same chance of success. Dividing the chance of any success by that chance per attempt
    gives the mean number run.

    **A worked case.** With a 50% chance per attempt and a limit of 2, both policies cover 75% of
    tasks. At $1 per attempt, stopping early costs $1.50 per task on average. The batch costs $2.
    Per success those costs are $2 and $2.67.

    Repeated attempts may all hit the same missing dependency. Independence then overstates
    coverage. The solver compares bills and leaves completion time open.
    """

    requires = ()
    produces = RetryPolicyResult

    def solve(
        self,
        pass_probability: float,
        attempt_cost: Quantity,
        max_attempts: int,
        strong_pass_probability: float,
        strong_attempt_cost: Quantity,
    ) -> RetryPolicyResult:
        """Compare bounded sequential retries with a paid batch.

        Parameters
        ----------
        pass_probability : float
            Independent per-attempt success probability in (0,1].
        attempt_cost : Quantity
            All-in attempt charge, convertible to USD.
        max_attempts : int
            Positive integer cap on attempts.
        strong_pass_probability : float
            Comparison configuration success probability in (0,1].
        strong_attempt_cost : Quantity
            Comparison configuration charge, convertible to USD.

        Returns
        -------
        RetryPolicyResult
            Coverage, expected attempts, spending and cost per acceptance in USD. Here
            ``batch_premium`` is batch cost divided by sequential cost. Subtract one to get the
            fractional increase reported by ``CappedSelectionCostModel``.

        Notes
        -----
        Equation: coverage = ``1 - (1 - p)**k``. Mean attempts = coverage / p. Sequential spend =
        attempt cost × mean attempts.

        Assumptions: Independent trials with constant success probability in (0,1]. Positive
        max_attempts and positive strong_pass_probability.

        Excludes: Correlation across retries, changing attempt difficulty, cancellation, and
        latency.

        References
        ----------
        Derivation: Trial j is reached only if the preceding trials fail. Sum those
        reach probabilities for expected sequential attempts. A batch pays for
        every attempt, even when an earlier member would have succeeded.

        Examples
        --------
        >>> from mlsysim.core.units import Q_
        >>> r = RetryPolicyModel().solve(0.5, Q_('1 USD'), 2, 0.8, Q_('2 USD'))
        >>> r.expected_attempts == 1.5
        True
        """
        for name, probability in (("pass_probability", pass_probability), ("strong_pass_probability", strong_pass_probability)):
            if not 0 < probability <= 1:
                raise ValueError(f"{name} must be in (0, 1]")
        if isinstance(max_attempts, bool) or not isinstance(max_attempts, Integral) or max_attempts < 1:
            raise ValueError("max_attempts must be a positive integer")
        validate_nonnegative(attempt_cost, "attempt_cost")
        validate_nonnegative(strong_attempt_cost, "strong_attempt_cost")
        p, c, k = pass_probability, attempt_cost.to(_USD), max_attempts
        coverage = calc_independent_success(p, k)
        # Each reached attempt succeeds with probability p; at most one succeeds.
        attempts = coverage / p
        seq_cost, par_cost = c * attempts, k * c
        return RetryPolicyResult(
            coverage=coverage,
            expected_attempts=attempts,
            sequential_cost=seq_cost,
            batch_cost=par_cost,
            sequential_per_accepted=seq_cost / coverage,
            batch_per_accepted=par_cost / coverage,
            strong_per_accepted=strong_attempt_cost.to(_USD) / strong_pass_probability,
            batch_premium=k / attempts,
        )


class SerialEpisodeModel(ForwardModel):
    """
    Elapsed time and the limit on speedup when only the model runs faster.

    **The question.** How much sooner will a task finish if the model answers faster?

    **The part that stays.** Add up the intervals spent calling the model. Divide only that sum by
    the speedup and add back tests, environment setup and teardown, and other runtime work. Even
    instant answers leave all that work on the clock. This is Amdahl's law.

    If a test runs during generation, adding both durations counts the overlap twice. Use disjoint
    intervals from the task timeline.
    """

    requires = ()
    produces = SerialEpisodeResult

    def solve(
        self,
        model_intervals: Sequence[float],
        tests: float,
        lifecycle_intervals: Sequence[float],
        runtime_intervals: Sequence[float],
        model_speedup: float,
    ) -> SerialEpisodeResult:
        """Apply a model-only speedup to a serial episode.

        Parameters
        ----------
        model_intervals : Sequence[float]
            Disjoint model execution durations in seconds.
        tests : float
            Test duration in seconds.
        lifecycle_intervals : Sequence[float]
            Disjoint startup and shutdown durations in seconds.
        runtime_intervals : Sequence[float]
            Other disjoint runtime durations in seconds.
        model_speedup : float
            Positive multiplicative acceleration of model intervals.

        Returns
        -------
        SerialEpisodeResult
            Component, total, changed, and saved durations as second quantities;
            model fraction and achieved/limiting speedups are dimensionless.

        Notes
        -----
        Equation: T_new = T_other + T_model/model_speedup. Speedup = T_total/T_new.

        Assumptions: Nonnegative disjoint intervals. Positive speedup and positive non-model time
        for the finite limiting ratio.

        Excludes: Overlap between intervals, queueing, and changes to non-model work.

        References
        ----------
        Derivation: Partition elapsed time into model and non-model intervals. Divide
        only the model sum by the supplied acceleration. Leave other intervals
        unchanged. Zero model time gives the limiting episode speedup.

        Examples
        --------
        >>> from mlsysim.core.units import Q_
        >>> r = SerialEpisodeModel().solve([2.0], 1.0, [1.0], [], 2.0)
        >>> r.changed_time == Q_('3 s')
        True
        """
        s = ureg.second
        model = sum(model_intervals)
        lifecycle = sum(lifecycle_intervals)
        runtime = sum(runtime_intervals)
        other = tests + lifecycle + runtime
        total = model + other
        changed = other + model / model_speedup
        return SerialEpisodeResult(
            model_time=model * s,
            tests_time=tests * s,
            lifecycle_time=lifecycle * s,
            runtime_time=runtime * s,
            other_time=other * s,
            total_time=total * s,
            model_fraction=model / total,
            changed_time=changed * s,
            saving=(total - changed) * s,
            speedup=total / changed,
            limiting_speedup=total / other,
            tests_half_saving=(tests / 2) * s,
        )


class SpeculativeEpisodeModel(ForwardModel):
    """
    Time to finish a task at high and low acceptance of draft tokens.

    **The question.** Does verifying a proposed stretch of text save enough time to matter to the
    user?

    **The tradeoff.** A small model drafts tokens and the target model checks them together. A round
    advances by the accepted prefix plus a token from the target. Divide that progress by the cost
    of drafting and checking, measured in ordinary target steps.

    **From tokens to time.** Divide the time spent generating tokens by that speedup. Leave
    everything else unchanged. Counting prompt processing as generation would exaggerate the benefit
    on long prompts.
    """

    requires = ()
    produces = SpeculativeEpisodeResult

    def solve(
        self,
        total_time: float,
        decode_fraction: float,
        draft_length: int,
        draft_cost_ratio: float,
        accepted_high: float,
        accepted_low: float,
    ) -> SpeculativeEpisodeResult:
        """Propagate decode speedup into serial episode time.

        Parameters
        ----------
        total_time : float
            Baseline episode duration in seconds.
        decode_fraction : float
            Fraction of episode spent decoding, in [0,1).
        draft_length : int
            Positive number of drafted tokens per round.
        draft_cost_ratio : float
            Draft-token cost relative to one target step, nonnegative.
        accepted_high : float
            Higher assumed mean accepted draft tokens per round.
        accepted_low : float
            Lower assumed mean accepted draft tokens per round.

        Returns
        -------
        SpeculativeEpisodeResult
            Decode speedups, accepted-token break-even count, episode times
            as second quantities, and dimensionless episode speedup bounds.

        Notes
        -----
        Equation: S = (accepted+1)/(draft_length × draft_cost_ratio+1). T_new = T × ((1-f)+f/S).

        Assumptions: Constant draft costs and accepted-token means. decode_fraction in [0,1).
        Accepted counts between zero and draft_length.

        Excludes: Prefill acceleration, variable-context memory costs, and overlap with other work.

        References
        ----------
        Derivation: A speculative round spends one target step plus the draft-step
        budget and returns accepted drafts plus a bonus token. Divide returned
        tokens by normalized round cost, then accelerate only the decode share.

        Examples
        --------
        >>> from mlsysim.core.units import Q_
        >>> r = SpeculativeEpisodeModel().solve(10.0, 0.5, 4, 0.1, 3.0, 1.0)
        >>> r.episode_time_high < r.episode_time_low
        True
        """
        s = ureg.second
        f = decode_fraction
        s_high = calc_speculative_round_speedup(accepted_high, draft_length, draft_cost_ratio)
        s_low = calc_speculative_round_speedup(accepted_low, draft_length, draft_cost_ratio)
        t_high = total_time * ((1 - f) + f / s_high)
        t_low = total_time * ((1 - f) + f / s_low)
        return SpeculativeEpisodeResult(
            break_even_accepted=draft_length * draft_cost_ratio,
            speedup_high=s_high,
            speedup_low=s_low,
            episode_time_high=t_high * s,
            episode_time_low=t_low * s,
            episode_speedup_high=total_time / t_high,
            episode_speedup_bound=1 / (1 - f),
        )


class ModelCascadeModel(ForwardModel):
    """
    Cost and mean completion time when rejected tasks move to a more expensive model.

    **The question.** Can cheap early answers pay for the extra checks on tasks that reach the last
    model?

    **Follow the tasks.** Charge each task that reaches a tier for the call and the check. Remove
    the accepted tasks before pricing the next tier. Divide spending by all acceptances, but divide
    elapsed time by all starts. Compare with sending everyone directly to the last model using its
    own acceptance count.

    **A mistaken pass.** An early mistake can look like a saving because it ends the search. The
    optional harm charge applies only to false accepts at the first tier. It cannot account for
    mistakes farther along.
    """

    requires = ()
    produces = ModelCascadeResult

    def solve(
        self,
        tasks: int,
        call_costs: Sequence[float],
        gate_cost: float,
        call_times: Sequence[float],
        gate_time: float,
        accepted_by_tier: Sequence[int],
        direct_accepted: int,
        false_accept_rate: Optional[float] = None,
        harm_per_false_accept: Optional[float] = None,
    ) -> ModelCascadeResult:
        """Price a completed cohort through sequential model tiers.

        Parameters
        ----------
        tasks : int
            Number of initiated tasks. Positive integer.
        call_costs : Sequence[float]
            Aligned tier call costs in USD per call.
        gate_cost : float
            Acceptance-check cost in USD per reached tier.
        call_times : Sequence[float]
            Aligned tier call durations in seconds.
        gate_time : float
            Check duration in seconds per reached tier.
        accepted_by_tier : Sequence[int]
            Counts exiting each tier, bounded by the cohort reaching it.
        direct_accepted : int
            Positive number accepted when using the final tier alone.
        false_accept_rate : Optional[float]
            Optional fraction of first-tier accepts that are false, in [0,1].
        harm_per_false_accept : Optional[float]
            Optional harm cost in USD per false first-tier accept.

        Returns
        -------
        ModelCascadeResult
            Reached/accepted counts, conditional acceptance fractions, USD
            cost floats, mean and worst-path seconds, and optional USD harm costs.
            Divide savings per acceptance times total acceptances by the harm if every first-tier
            acceptance were wrong. With no harm price or zero exposure the threshold is None. A
            negative threshold means the cascade already costs more. Above one, even the largest
            modeled loss leaves a saving.

        Notes
        -----
        Equation: reached[j+1] = reached[j]-accepted[j]. Spend = sum(reached[j] ×
        (call_cost[j]+gate_cost)). Cost per accepted = spend/sum(accepted).

        Assumptions: Each acceptance exits the cascade. Aligned tier sequences. Positive reached and
        accepted denominators.

        Excludes: Unobserved acceptance quality, correlated latency, and asynchronous tier overlap.

        References
        ----------
        Derivation: Only unresolved tasks reach the next tier. Multiply each tier
        charge and duration by its reached population, then normalize spend by
        all accepted exits and elapsed work by all initiated tasks.

        Examples
        --------
        >>> from mlsysim.core.units import Q_
        >>> r = ModelCascadeModel().solve(10, [1.0, 3.0], 0.1, [1.0, 2.0], 0.1, [5, 4], 9)
        >>> r.reached == [10, 5]
        True
        """
        n = len(call_costs)
        if not n or len(call_times) != n or len(accepted_by_tier) != n:
            raise ValueError("Each tier needs a call cost, call time, and accepted count")
        if any(isinstance(x, bool) or not isinstance(x, Integral) for x in (tasks, direct_accepted, *accepted_by_tier)):
            raise ValueError("Task and accepted counts must be integers")
        if not 0 < direct_accepted <= tasks:
            raise ValueError("direct_accepted must be positive and no larger than tasks")
        if false_accept_rate is not None:
            validate_range(false_accept_rate, 0, 1, "false_accept_rate")
        if harm_per_false_accept is not None:
            validate_nonnegative(harm_per_false_accept, "harm_per_false_accept")
        reached = []
        remaining = tasks
        spend, elapsed = 0.0, 0.0
        conditional, reaches = [], []
        for j, exits in enumerate(accepted_by_tier):
            if remaining == 0:
                raise ValueError(f"No tasks reach tier {j + 1} to estimate conditional acceptance")
            if not 0 <= exits <= remaining:
                raise ValueError(f"accepted_by_tier[{j}] must be between 0 and {remaining}")
            reached.append(remaining)
            conditional.append(exits / remaining)
            reaches.append(remaining / tasks)
            spend += remaining * (call_costs[j] + gate_cost)
            elapsed += remaining * (call_times[j] + gate_time)
            remaining -= exits
        accepted = tasks - remaining
        validate_positive(accepted, "total accepted count")
        validate_positive(spend, "cascade spend")
        per_accepted = spend / accepted
        direct_spend = tasks * (call_costs[-1] + gate_cost)
        direct_per = direct_spend / direct_accepted
        toll = 0.0
        for j in range(n - 1):
            toll += call_costs[j]
        toll += (n - 1) * gate_cost
        out = dict(
            reached=reached,
            conditional_acceptance=conditional,
            reach_shares=reaches,
            accepted=accepted,
            unresolved=remaining,
            spend=spend,
            per_initiated=spend / tasks,
            per_accepted=per_accepted,
            direct_spend=direct_spend,
            direct_per_accepted=direct_per,
            mean_time=elapsed / tasks,
            all_tiers_time=sum(call_times) + n * gate_time,
            direct_time=call_times[-1] + gate_time,
            direct_ratio=direct_per / per_accepted,
            lower_tier_toll=toll,
            saving_per_accepted=direct_per - per_accepted,
        )
        if harm_per_false_accept is not None:
            exposure = accepted_by_tier[0] * harm_per_false_accept
            if exposure > 0:
                out["false_accept_breakeven"] = (direct_per - per_accepted) * accepted / exposure
            if false_accept_rate is not None:
                harm = exposure * false_accept_rate
                out.update(harm_cost=harm, per_accepted_with_harm=(spend + harm) / accepted)
        return ModelCascadeResult(**out)


class TrajectoryAdmissionModel(ForwardModel):
    """
    Mean tasks in flight and the admission rate a token quota can sustain.

    **The question.** Can the service keep delivering as many accepted answers if more attempts
    fail?

    **Occupancy and demand.** A trajectory is the sequence of calls for one admission. Multiply
    admissions per second by mean time in the system to count active trajectories. Multiply that
    same rate by tokens per trajectory to get demand. Longer waits raise occupancy even if
    demand stays level.

    Keeping successful output steady requires more starts as acceptance falls. The unused fraction
    of the quota gives the relative drop in acceptance a service within quota can absorb. Bursts may
    exhaust a short billing window sooner.
    """

    requires = ()
    produces = TrajectoryAdmissionResult

    def solve(
        self,
        arrival: Quantity,
        residence: Quantity,
        calls: int,
        tokens_per_call: int,
        quota: Quantity,
        acceptance_drop: Optional[float] = None,
    ) -> TrajectoryAdmissionResult:
        """Compare mean trajectory traffic with a token quota.

        Parameters
        ----------
        arrival : Quantity
            Mean trajectory arrival rate, convertible to inverse seconds.
        residence : Quantity
            Mean trajectory residence time, convertible to seconds.
        calls : int
            Positive calls per trajectory.
        tokens_per_call : int
            Positive token count per call.
        quota : Quantity
            Positive token-count rate in inverse seconds. Token counts are dimensionless here.
        acceptance_drop : Optional[float]
            Optional relative acceptance reduction, in [0,1).

        Returns
        -------
        TrajectoryAdmissionResult
            Mean concurrent trajectories, call and demand rates in the supplied
            arrival units, tokens per trajectory, and dimensionless quota shares.

        Notes
        -----
        Equation: concurrent = arrival × residence. Demand = arrival × calls × tokens_per_call.
        Quota share = demand/quota.

        Assumptions: Stationary mean arrivals and fixed work per trajectory. Positive quota and
        tokens per trajectory. acceptance_drop in [0,1).

        Excludes: Burst admission, service-time variability, and enforcement of provider quotas.

        References
        ----------
        Derivation: Little's-law occupancy multiplies mean admission rate by residence
        time. Each admission induces a fixed number of calls and tokens. Their
        product with admission rate is the mean quota demand.

        Examples
        --------
        >>> from mlsysim.core.units import Q_
        >>> r = TrajectoryAdmissionModel().solve(Q_('1 / s'), Q_('2 s'), 2, 10, Q_('100 / s'))
        >>> r.concurrent == 2
        True
        """
        concurrent = (arrival * residence).to("").magnitude
        call_rate = arrival * calls
        tokens = calls * tokens_per_call
        demand = arrival * tokens
        share = (demand / quota).to("").magnitude
        return TrajectoryAdmissionResult(
            concurrent=concurrent,
            call_rate=call_rate,
            tokens_per_trajectory=tokens,
            demand=demand,
            quota_share=share,
            arrival_ceiling=quota / tokens,
            acceptance_margin=1 - share,
            quota_share_after_drop=None if acceptance_drop is None else share / (1 - acceptance_drop),
        )


class KingmanQueueModel(ForwardModel):
    """
    Mean waiting time and the cost of holding resources at two server loads.

    **The question.** What does it cost to keep the server busier if waiting tasks hold resources?

    **Why the line grows.** A burst leaves a backlog. Only spare capacity can clear it.
    Kingman's approximation scales mean service time by the ratio of busy time to idle time and
    by the average variability of arrival gaps and service durations.

    **A worked case.** Let service average 1 s and let both squared coefficients of variation equal
    1. Raising utilization from 50% to 75% raises mean wait from 1 s to 3 s. At $1 per second the
    holding cost rises from $1 to $3 per task.

    This estimates a mean for a single server. It cannot tell you how often a deadline will be
    missed.
    """

    requires = ()
    produces = KingmanQueueResult

    def solve(
        self, service: Quantity, arrival_scv: float, service_scv: float, low: float, high: float, holding_rate: float
    ) -> KingmanQueueResult:
        """Estimate mean queue wait and its resource holding cost.

        Parameters
        ----------
        service : Quantity
            Positive mean service duration, convertible to seconds.
        arrival_scv : float
            Squared coefficient of variation of interarrival times, nonnegative.
        service_scv : float
            Squared coefficient of variation of service times, nonnegative.
        low : float
            Lower utilization in (0,1).
        high : float
            Higher utilization in (0,1).
        holding_rate : float
            Holding cost in USD per second of waiting.

        Returns
        -------
        KingmanQueueResult
            Mean wait quantities in service-time units, holding costs as USD
            floats, and dimensionless variability and utilization. ``wait_ratio`` compares
            busy-to-idle ratios even when both waits are zero.

        Notes
        -----
        Equation: W = service × (arrival_scv+service_scv)/2 × rho/(1-rho). Holding cost = W_seconds
        × holding_rate.

        Assumptions: Single-server stationary renewal approximation. Positive service.
        0 < low, high < 1. With no variability nobody waits.

        Excludes: Tail latency, transient overload, and multiple-server scheduling.

        References
        ----------
        Derivation: The Kingman single-server approximation multiplies mean service
        time by a variability factor and rho/(1-rho). Convert the resulting wait
        to seconds before applying the holding tariff. This is an approximation,
        not an exact queueing identity. See calc_kingman_wait_ratio.

        Examples
        --------
        >>> from mlsysim.core.units import Q_
        >>> r = KingmanQueueModel().solve(Q_('1 s'), 1.0, 1.0, 0.5, 0.75, 1.0)
        >>> r.wait_high > r.wait_low
        True
        """
        v = (arrival_scv + service_scv) / 2
        wait_low = calc_kingman_wait_ratio(low, arrival_scv, service_scv) * service
        wait_high = calc_kingman_wait_ratio(high, arrival_scv, service_scv) * service
        return KingmanQueueResult(
            variability=v,
            wait_low=wait_low,
            wait_high=wait_high,
            holding_low=wait_low.to("second").magnitude * holding_rate,
            holding_high=wait_high.to("second").magnitude * holding_rate,
            # Without variability nobody waits, so the two waits have no ratio.
            wait_ratio=calc_kingman_wait_ratio(high, 1, 1) / calc_kingman_wait_ratio(low, 1, 1) if v > 0 else None,
            throughput_gain=high / low - 1,
            unit_wait_utilization=1 / (1 + v) if v > 0 else None,
        )


class DedicatedBreakEvenModel(ForwardModel):
    """
    The load at which dedicated capacity costs as much as a token API.

    **The question.** How busy must the hardware stay to cover its hourly bill?

    **What each output token saves.** An API charges for the reply and the input that produced it.
    Blend the fresh and cached input prices and charge each output token for its share of input.
    Subtract the variable cost on dedicated hardware.

    Divide the hourly bill for owning the hardware by the saving at the full reference rate over an
    hour. A crossing above full load means even continuous use at that rate falls short. Peaks that
    require extra machines change the hourly bill.
    """

    requires = ()
    produces = DedicatedBreakEvenResult

    @staticmethod
    def hourly_costs(load: float, reference_rate: Quantity, api_price: float, fixed: float, variable: float):
        """Price one hour of API usage and dedicated capacity.

        Parameters
        ----------
        load : float
            Delivered reference-capacity fraction, in [0,1].
        reference_rate : Quantity
            Positive token-count rate, convertible to inverse seconds.
        api_price : float
            Effective API price in USD per million output tokens.
        fixed : float
            Fixed ownership charge in USD per hour.
        variable : float
            Variable ownership price in USD per million output tokens.

        Returns
        -------
        tuple of float
            API bill followed by dedicated-capacity bill, both in USD for one hour.

        Notes
        -----
        Equation: tokens = load × reference_rate × one_hour. API = tokens × api_price/1e6. Dedicated
        = fixed+tokens × variable/1e6.

        Assumptions: Constant load and tariff for one hour.

        Excludes: Quality differences, autoscaling delays, and extra usage charges.

        References
        ----------
        Derivation: Integrate a constant count rate over an hour, multiply by per-token price, then
        add fixed ownership charges.

        Examples
        --------
        >>> from mlsysim.core.units import Q_
        >>> DedicatedBreakEvenModel.hourly_costs(0.0, Q_('100 / s'), 2.0, 1.0, 0.1)
        (0.0, 1.0)
        """
        tokens = load * (reference_rate * ureg.hour).to("").magnitude
        return tokens * api_price / 1_000_000, fixed + tokens * variable / 1_000_000

    def solve(
        self,
        input_per_output: float,
        cached_fraction: float,
        input_price: float,
        cached_price: float,
        output_price: float,
        fixed_per_hour: float,
        variable_price: float,
        reference_rate: Quantity,
        load: float,
    ) -> DedicatedBreakEvenResult:
        """Find the load where owned capacity matches API cost.

        Parameters
        ----------
        input_per_output : float
            Nonnegative input-token count per output token.
        cached_fraction : float
            Fraction of input tokens served from cache, in [0,1].
        input_price : float
            Nonnegative input price in USD per million tokens.
        cached_price : float
            Cached input price in USD per million tokens.
        output_price : float
            Nonnegative output price in USD per million tokens.
        fixed_per_hour : float
            Fixed ownership charge in USD per hour.
        variable_price : float
            Variable ownership charge in USD per million output tokens.
        reference_rate : Quantity
            Reference output-token count rate, convertible to inverse seconds.
        load : float
            Delivered fraction of reference capacity, in [0,1].

        Returns
        -------
        DedicatedBreakEvenResult
            Effective prices in USD per million tokens, hourly token counts,
            hourly USD cost floats, and dimensionless crossing loads.

        Notes
        -----
        Equation: API effective price = output_price + input_per_output × ((1-cached_fraction) ×
        input_price+cached_fraction × cached_price). Crossing =
        fixed_per_hour/(reference_hour_tokens × (API-variable_price)/1e6).

        Assumptions: Fixed hourly ownership bill. Proportional token cost. cached_fraction in [0,1].
        Effective API price exceeds variable_price.

        Excludes: Autoscaling delays, capacity acquisition, utilization variance, and quality
        differences.

        References
        ----------
        Derivation: Weight fresh and cached input tariffs by their traffic fractions
        and input/output mix. Equate linear API spend with fixed-plus-variable
        ownership spend and solve for the delivered fraction of reference capacity.

        Examples
        --------
        >>> from mlsysim.core.units import Q_
        >>> r = DedicatedBreakEvenModel().solve(1.0, 0.5, 2.0, 1.0, 3.0, 1.0, 0.1, Q_('100 / s'),
        ...     0.5)
        >>> r.delivered_hour_tokens == r.reference_hour_tokens * 0.5
        True
        """
        weighted = (1 - cached_fraction) * input_price + cached_fraction * cached_price
        api = output_price + input_per_output * weighted
        ref = (reference_rate * ureg.hour).to("").magnitude
        delivered = load * ref
        api_hour = delivered * api / 1_000_000
        ded_hour = fixed_per_hour + delivered * variable_price / 1_000_000
        crossing = fixed_per_hour / (ref * (api - variable_price) / 1_000_000)
        api_nc = output_price + input_per_output * input_price
        return DedicatedBreakEvenResult(
            weighted_input_price=weighted,
            api_price=api,
            reference_hour_tokens=ref,
            delivered_hour_tokens=delivered,
            api_hour=api_hour,
            dedicated_hour=ded_hour,
            crossing=crossing,
            saving_hour=api_hour - ded_hour,
            api_price_no_cache=api_nc,
            crossing_no_cache=fixed_per_hour / (ref * (api_nc - variable_price) / 1_000_000),
        )


class ConservedBudgetModel(ForwardModel):
    """
    How much of a parent budget remains safe to spend while child jobs finish.

    **The question.** When a child stops, can the parent immediately reuse its unspent funds?

    **Follow a reservation.** A grant moves free funds into a reservation. The first child finishes,
    pays its bill, and releases the rest. The second stops with a remote operation still pending.
    Its apparent balance includes money the operation may still claim.

    Keep the maximum pending charge aside until the bill arrives. Count repeated deliveries with the
    same identity only once. This calculation assumes the remote service honors the bound. It cannot
    enforce it.
    """

    requires = ()
    produces = ConservedBudgetResult

    def solve(
        self,
        budget: int,
        planning: int,
        allocations: Sequence[int],
        settled_children: Sequence[int],
        pending: int,
        late_charge: int,
        deliveries: int = 2,
    ) -> ConservedBudgetResult:
        """Track settled, reserved, and free budget through child completion.

        Parameters
        ----------
        budget : int
            Total nonnegative integer budget in milli-USD.
        planning : int
            Initial settled planning charge in milli-USD.
        allocations : Sequence[int]
            Two nonnegative child reservations in milli-USD.
        settled_children : Sequence[int]
            Two child settled charges in milli-USD.
        pending : int
            Second child pending reservation in milli-USD.
        late_charge : int
            Final charge for the pending operation in milli-USD.
        deliveries : int
            Positive count of repeated deliveries of the final bill. Default 2.

        Returns
        -------
        ConservedBudgetResult
            Ledger states and child balances in integer milli-USD, with
            settled, reserved, and free components at each transition.

        Notes
        -----
        Equation: budget = settled + reserved + free at every transition. Duplicate delivery of the
        same settlement identity is applied once.

        Assumptions: Both children use the same integer budget units. The solver checks only the
        parent ledger. Check that each child's charges and commitments fit its allocation and that
        the late charge fits the pending reservation.

        Excludes: Distributed durability, concurrent ledger races, and remote billing enforcement.

        References
        ----------
        Derivation: A grant transfers free funds to reservations. Settlement transfers
        a charge from reserved to settled and refunds the unused reservation.
        Deduplicating the final bill prevents repeated delivery from spending twice.

        Examples
        --------
        >>> from mlsysim.core.units import Q_
        >>> r = ConservedBudgetModel().solve(1000, 100, [300, 400], [200, 100], 100, 80)
        >>> r.settled_final + r.reserved_final + r.free_final == r.budget
        True
        """
        b_first, b_second = allocations
        e_first, e_second = settled_children
        f_plan = budget - planning
        r_deleg = b_first + b_second
        f_deleg = f_plan - r_deleg
        refund = b_first - e_first
        e_after = planning + e_first
        r_after = r_deleg - b_first
        f_after = f_deleg + refund
        free_at_stop = b_second - e_second - pending
        if refund < 0 or free_at_stop < 0:
            raise ValueError("a child has settled or reserved more than its allocation")
        apparent = b_second - e_second
        applied: Dict[str, int] = {}
        settled_second = e_second
        for key, charge in [("final_bill", late_charge)] * deliveries:
            if key in applied:
                if applied[key] != charge:
                    raise ValueError("conflicting payload for one settlement identity")
            else:
                applied[key] = charge
                settled_second += charge
        free_settled = free_at_stop + pending - late_charge
        e_final = e_after + settled_second
        r_final = r_after - b_second
        f_final = f_after + free_settled
        states = [
            (planning, 0, f_plan),
            (planning, r_deleg, f_deleg),
            (e_after, r_after, f_after),
            (e_after, r_after, f_after),
            (e_final, r_final, f_final),
        ]
        for s_, r_, f_ in states:
            if s_ + r_ + f_ != budget or min(s_, r_, f_) < 0:
                raise ValueError("budget not conserved")
        return ConservedBudgetResult(
            units_per_dollar=1000,
            budget=budget,
            planning=planning,
            allocations=(b_first, b_second),
            settled_children=(e_first, e_second),
            pending=pending,
            late_charge=late_charge,
            free_after_planning=f_plan,
            reserved_delegated=r_deleg,
            free_after_delegation=f_deleg,
            refund_first=refund,
            settled_after_first=e_after,
            reserved_after_first=r_after,
            free_after_first=f_after,
            child_free_at_stop=free_at_stop,
            child_apparent_free=apparent,
            child_free_settled=free_settled,
            settled_final=e_final,
            reserved_final=r_final,
            free_final=f_final,
            states=states,
        )


class ArchitectureChoiceModel(ForwardModel):
    """
    Cost per resolved ticket for a single call or a loop followed by human review.

    **The question.** Is another automated turn worth its cost if a person handles the remaining
    tickets?

    **Who pays for another turn.** Only rejected tickets continue. Multiply the rejection rates on
    earlier turns to find the fraction reaching each turn. Sum those fractions to get the mean
    number of calls and checks. Charge for every handoff and count only tickets a person resolves
    as additional successes.

    The same human resolution rate applies to every design. A loop that leaves only unusually
    difficult cases may make that estimate optimistic.
    """

    requires = ()
    produces = ArchitectureChoiceResult

    def solve(
        self,
        tickets: int,
        single_costs: Mapping[str, Quantity],
        single_acceptance: Mapping[str, float],
        loop_name: str,
        turn_cost: Quantity,
        turn_acceptance: Sequence[float],
        check_cost: Quantity,
        human_cost: Quantity,
        human_resolution: float,
        point: float,
    ) -> ArchitectureChoiceResult:
        """Compare automated attempts and human fallback per resolved ticket.

        Parameters
        ----------
        tickets : int
            Nonnegative number of initiated tickets in the reporting period.
        single_costs : Mapping[str, Quantity]
            Configuration names mapped to per-attempt USD quantities.
        single_acceptance : Mapping[str, float]
            Configuration names mapped to acceptance probabilities in (0,1].
        loop_name : str
            Name for the iterative configuration, distinct from single configurations.
        turn_cost : Quantity
            Charge per reached loop turn, convertible to USD.
        turn_acceptance : Sequence[float]
            Conditional probabilities of acceptance on each reached turn.
        check_cost : Quantity
            Charge for checking each attempt, convertible to USD.
        human_cost : Quantity
            Fallback human charge per unresolved automated ticket, convertible to USD.
        human_resolution : float
            Fraction of fallback tickets resolved by a person, in [0,1].
        point : float
            Dimensionless fraction of human cost used for point_value.

        Returns
        -------
        ArchitectureChoiceResult
            Per-configuration USD quantity costs, acceptance/resolution
            fractions, expected loop turns, and period spend and resolved counts.

        Notes
        -----
        Equation: reach[j] = product(1-turn_acceptance[:j]). Total cost = automated + (1-acceptance)
        × human_cost. Resolved = acceptance+(1-acceptance) × human_resolution.

        Assumptions: Conditional turn acceptance probabilities in [0,1]. Positive acceptance and
        resolution denominators. Constant fallback cost.

        Excludes: Quality comparability, correlated human/model mistakes, and queueing delays.

        References
        ----------
        Derivation: Multiply conditional rejection probabilities to obtain each turn
        reach share. Weight automated charges by reach, then add human fallback
        cost for rejected tickets and divide by total automated-plus-human resolution.

        Examples
        --------
        >>> from mlsysim.core.units import Q_
        >>> r = ArchitectureChoiceModel().solve(10, {'single': Q_('1 USD')}, {'single': 0.5},
        ...     'loop', Q_('1 USD'), [0.5, 0.5], Q_('0.1 USD'), Q_('5 USD'), 1.0, 0.01)
        >>> r.resolved['loop'] == 1.0
        True
        """
        turn_cost, check_cost, human_cost = turn_cost.to(_USD), check_cost.to(_USD), human_cost.to(_USD)
        single_costs = {k: v.to(_USD) for k, v in single_costs.items()}
        reach = [1.0]
        for r in turn_acceptance[:-1]:
            reach.append(reach[-1] * (1 - r))
        p_loop = 1 - reach[-1] * (1 - turn_acceptance[-1])
        turns = 0
        for x in reach:
            turns = turns + x
        auto, accept = {}, {}
        for name, c in single_costs.items():
            auto[name] = c + check_cost
            accept[name] = single_acceptance[name]
        auto[loop_name] = turns * (turn_cost + check_cost)
        accept[loop_name] = p_loop
        per_auto = {k: auto[k] / accept[k] for k in auto}
        combined = {k: auto[k] + (1 - accept[k]) * human_cost for k in auto}
        resolved = {k: accept[k] + (1 - accept[k]) * human_resolution for k in auto}
        per_res = {k: combined[k] / resolved[k] for k in auto}
        return ArchitectureChoiceResult(
            loop_acceptance=p_loop,
            loop_turns=turns,
            reach=reach,
            automated=auto,
            automated_per_accepted=per_auto,
            combined=combined,
            resolved=resolved,
            per_resolved=per_res,
            month_spend=tickets * combined[loop_name],
            month_resolved=tickets * resolved[loop_name],
            point_value=point * human_cost,
        )


class AdaptationPaybackModel(ForwardModel):
    """
    Task volume and time needed to recover the cost of adapting a model.

    **The question.** Will enough tasks arrive to repay data collection, training, and evaluation?

    **The comparison.** Price the inputs and outputs of a step in each design and multiply by its
    own step count. A cheaper step can save little if the adapted model needs more steps. Divide the
    investment by the saving per task and round up for the first whole task that covers the
    investment.

    The time estimates use the fractional crossing at each monthly volume. If the model needs
    retraining before then, the investment may never pay back.
    """

    requires = ()
    produces = AdaptationPaybackResult

    def solve(
        self,
        base: Mapping[str, float],
        adapted: Mapping[str, float],
        data_cost: Quantity,
        training_cost: Quantity,
        evaluation_cost: Quantity,
        monthly_volume: int,
        low_volume: int,
    ) -> AdaptationPaybackResult:
        """Calculate task volume needed to recover adaptation investment.

        Parameters
        ----------
        base : Mapping
            Numeric steps, input_tokens and output_tokens. Supply input_price and output_price as
            quantities convertible to USD per million tokens.
        adapted : Mapping
            Adapted workload with the same keys and units.
        data_cost : Quantity
            One-time data investment, convertible to USD.
        training_cost : Quantity
            One-time training investment, convertible to USD.
        evaluation_cost : Quantity
            One-time evaluation investment, convertible to USD.
        monthly_volume : int
            Positive tasks per month.
        low_volume : int
            Positive lower-volume tasks per month.

        Returns
        -------
        AdaptationPaybackResult
            Step, task, investment, and saving USD quantities. Fractional and
            rounded task break-even counts. Payback months and cost shares.

        Notes
        -----
        Equation: At per-token prices, task cost = steps × (input_tokens × input_price +
        output_tokens × output_price). Payback = investment / (base_task - adapted_task).

        Assumptions: Fixed token usage and tariffs. Adaptation lowers cost per task. Positive volume
        and investment.

        Excludes: Quality changes, model drift, recurring retraining, and discounting.

        References
        ----------
        Derivation: Sum data, training, and evaluation investment. Each completed
        task repays the difference between baseline and adapted usage bills.
        Divide investment by this difference, then divide tasks by monthly volume.

        Examples
        --------
        >>> from mlsysim.core.units import Q_
        >>> base = dict(steps=2, input_tokens=100, output_tokens=10,
        ...     input_price=Q_('1 USD/Mtoken'), output_price=Q_('2 USD/Mtoken'))
        >>> adapted = dict(base, steps=1)
        >>> r = AdaptationPaybackModel().solve(base, adapted, Q_('1 USD'), Q_('1 USD'),
        ...     Q_('1 USD'), 1000, 100)
        >>> r.payback_months_low > r.payback_months
        True
        """

        def price(q):
            return _per_mtok(q) * _USD / 1_000_000

        b_pin, b_pout = price(base["input_price"]), price(base["output_price"])
        a_pin, a_pout = price(adapted["input_price"]), price(adapted["output_price"])
        base_step = base["input_tokens"] * b_pin + base["output_tokens"] * b_pout
        base_task = base["steps"] * base_step
        adapt_step = adapted["input_tokens"] * a_pin + adapted["output_tokens"] * a_pout
        adapt_task = adapted["steps"] * adapt_step
        data_cost, training_cost, evaluation_cost = (x.to(_USD) for x in (data_cost, training_cost, evaluation_cost))
        invest = data_cost + training_cost + evaluation_cost
        delta = base_task - adapt_task
        n_star = (invest / delta).to("").magnitude
        input_saving = base["steps"] * base["input_tokens"] * b_pin - adapted["steps"] * adapted["input_tokens"] * a_pin
        return AdaptationPaybackResult(
            base_step=base_step,
            base_task=base_task,
            adapted_step=adapt_step,
            adapted_task=adapt_task,
            investment=invest,
            saving_per_task=delta,
            breakeven_tasks=n_star,
            breakeven_whole=ceil_count(n_star),
            payback_months=n_star / monthly_volume,
            payback_months_low=n_star / low_volume,
            input_saving_share=(input_saving / delta).to("").magnitude,
            evaluation_share=(evaluation_cost / invest).to("").magnitude,
            training_share=(training_cost / invest).to("").magnitude,
        )


class WorkloadLeverModel(ForwardModel):
    """
    Savings per accepted task from cheaper tokens, a smaller major expense, or better acceptance.

    **The question.** Which change saves the most for this workload?

    **What changes.** Halving a cost saves half its share of the attempt bill. Raising acceptance
    spreads that bill over more successes. If each rejection goes to a person, it also reduces the
    bill itself. The reported threshold is the model share below which better acceptance beats
    halving token costs.

    Compare the changes separately. A cheaper model that also fails more often changes both sides of
    the calculation.
    """

    requires = ()
    produces = WorkloadLeverResult

    def solve(self, workloads: Mapping[str, Mapping[str, float]], acceptance_gain: float) -> WorkloadLeverResult:
        """Compare token, dominant-cost, and acceptance improvements.

        Parameters
        ----------
        workloads : Mapping[str, Mapping[str, float]]
            Names mapped to model, environment, assessment, human costs in USD and acceptance in
            (0,1]. Optional handoff replaces human with (1-acceptance)*handoff.
        acceptance_gain : float
            Absolute increase in acceptance probability. Keeps each probability at most one.

        Returns
        -------
        WorkloadLeverResult
            Rows with USD attempt and accepted-task costs as floats, the
            dominant cost-term name, and dimensionless lever savings and shares.

        Notes
        -----
        Equation: cost per accepted = sum(attempt costs)/acceptance. Each lever recomputes this
        ratio after changing its specified term.

        Assumptions: Positive acceptance and total cost. acceptance_gain keeps acceptance at most
        one. Costs use a common currency.

        Excludes: Interactions among levers, causal predictions of acceptance, and changed task mix.

        References
        ----------
        Derivation: Recompute cost per accepted task after halving model cost, halving
        the largest cost term, or raising acceptance. If human cost is charged
        per rejection, recompute that term under the changed rejection fraction.

        Examples
        --------
        >>> from mlsysim.core.units import Q_
        >>> w = {'x': dict(model=1.0, environment=2.0, assessment=1.0, human=1.0, acceptance=0.5)}
        >>> r = WorkloadLeverModel().solve(w, 0.1)
        >>> r.rows['x'].largest_term == 'environment'
        True
        """
        dp = acceptance_gain
        rows = {}
        for name, w in workloads.items():
            p = w["acceptance"]
            handoff = w.get("handoff")
            human = (1 - p) * handoff if handoff is not None else w["human"]
            terms = {
                "model": w["model"],
                "environment": w["environment"],
                "assessment": w["assessment"],
                "human": human,
            }
            a = terms["model"] + terms["environment"] + terms["assessment"] + terms["human"]
            c = a / p
            big_name = max(terms, key=terms.get)
            big = max(terms["model"], terms["environment"], terms["assessment"], terms["human"])
            p2 = p + dp
            h2 = (1 - p2) * handoff if handoff is not None else human
            acceptance_saving = 1 - (a - human + h2) / p2 / c
            rows[name] = WorkloadLeverRow(
                model=terms["model"],
                environment=terms["environment"],
                assessment=terms["assessment"],
                human=human,
                acceptance=p,
                attempt=a,
                cost_per_accepted=c,
                model_share=terms["model"] / a,
                largest_term=big_name,
                halve_tokens=1 - (a - terms["model"] / 2) / p / c,
                halve_largest=1 - (a - big / 2) / p / c,
                acceptance_gain=acceptance_saving,
                token_threshold=2 * acceptance_saving,
            )
        return WorkloadLeverResult(rows=rows)
