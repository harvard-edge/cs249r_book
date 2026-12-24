"""What an agent can carry from turn to turn and what it pays to keep it.

A tool result arrives once. If the agent keeps it in the prompt, the server sees it
again on every later turn. Start with the token budget, then follow the cost that
matters for the application.

- ``ContextBudgetModel`` counts what fits and what gets sent again.
- ``AttentionDilutionModel`` shows how extra text competes with a useful clue.
- ``PrefixLayoutBillModel`` prices reuse of an unchanged opening.
- ``ContextInvalidationModel`` counts how much work an edit invalidates.
- ``CompactionCadenceModel`` finds how often the agent must shorten its history.
- ``ProtectedFieldCheckModel`` prices checks for instructions lost along the way.

Count tokens after formatting the messages. These models take those counts as inputs.
"""

from __future__ import annotations

from typing import Optional


from ..results import (
    AttentionDilutionResult,
    CompactionCadenceResult,
    ContextBudgetResult,
    ContextInvalidationResult,
    PrefixLayoutBillResult,
    ProtectedFieldCheckResult,
)
from .base import ForwardModel
from ...core._validation import validate_positive
from ...core.types import Quantity
from ...core.units import USD as _USD, ureg as _ureg
from ...physics.agents import (
    calc_append_only_context,
    calc_cost_per_accepted,
    calc_first_horizon_below,
    calc_step_error_for_target,
    calc_unchecked_success,
)
from ...physics.context import (
    calc_compaction_cycle,
    calc_equivalent_key_count,
    calc_observation_budget,
    calc_softmax_target_weight,
    calc_turns_that_fit,
    calc_zoned_prefill_tokens,
)


_TOKEN = _ureg.token


def _running(values):
    total, out = 0, []
    for v in values:
        total += v
        out.append(total)
    return out


class ContextBudgetModel(ForwardModel):
    """
    How many tool results fit and how many input tokens the agent sends.

    **The question.** Can the agent keep every result and still leave room for its answer?

    **The method.** Reserve the answer first. Subtract the instructions, tool definitions
    and current state. Each new result uses some of the space left over. The first result
    also travels with every later request, so the total grows quadratically with turns.

    **A worked case.** Start with 20 tokens of instructions, tools and state. Append
    10 tokens per turn. The requests carry 30, 40 and 50 tokens, or 120 in all.
    Keeping only 10 observation tokens each time brings the total down to 90.

    **What to check.** The bill includes requests that overflow. ``turns_fit`` applies only when
    appending. For selection, compare ``selected_request`` with ``input_limit``. Neither bill
    credits cached input or tells you whether the agent kept the clue it needed.
    """

    requires = ()
    produces = ContextBudgetResult

    def solve(
        self,
        window: int,
        output_reserve: int,
        system_tokens: int,
        tool_tokens: int,
        state_tokens: int,
        observation_per_turn: int,
        selected_observation: int,
        turns: int,
        digest_tokens: int,
    ) -> ContextBudgetResult:
        """Compare appending and selecting observations within a token budget.

        Parameters
        ----------
        window : int
            Positive total context-window capacity, in tokens.
        output_reserve : int
            Nonnegative reply reservation, in tokens, no larger than window.
        system_tokens : int
            Nonnegative serialized system-instruction count, in tokens.
        tool_tokens : int
            Nonnegative serialized tool-descriptor count, in tokens.
        state_tokens : int
            Nonnegative retained-state count, in tokens.
        observation_per_turn : int
            Positive count of observation tokens appended each turn.
        selected_observation : int
            Nonnegative observation tokens selected for each fixed-size request.
        turns : int
            Positive number of requests to account for.
        digest_tokens : int
            Positive tokens per digest, used for an alternative capacity calculation.

        Returns
        -------
        ContextBudgetResult
            Token budgets and per-turn request traces, integer overflow turns,
            cumulative token bills, and dimensionless ratios. ``evidence_tokens`` includes
            retained state. Subtract that state to get ``observation_budget``. The denominator
            of ``evidence_share`` is the whole window.

        Notes
        -----
        Equation: The observation budget is ``window - output_reserve - fixed``.
        Here ``fixed`` counts system, tool and state tokens.
        Appending sums ``fixed + t * observation_per_turn`` for t=1..turns.
        Selection sends ``turns * (fixed + selected_observation)``.

        Assumptions: Counts are already serialized tokens. Fixed roles fit inside
        the input budget; selected requests are nonempty. The append bill counts
        all requested turns even when their sizes exceed the supplied window.

        Excludes: Cache reuse, tokenization across joins, retrieval quality,
        compaction cost, and automatic rejection or truncation of oversized requests.

        References
        ----------
        Derivation: Subtract reserved roles from a finite capacity, then sum an
        arithmetic progression for appending and a constant sequence for selection.
        The helpers in physics.context compute remaining capacity and integer fit.

        Examples
        --------
        >>> from mlsysim.solvers import ContextBudgetModel
        >>> result = ContextBudgetModel().solve(100, 10, 5, 5, 10, 10, 10, 3, 5)
        >>> result.append_bill > result.select_bill
        True
        """
        fixed = system_tokens + tool_tokens + state_tokens
        limit = window - output_reserve
        budget = calc_observation_budget(window, output_reserve, fixed)
        fit = calc_turns_that_fit(budget, observation_per_turn)
        evidence = limit - system_tokens - tool_tokens
        selected = fixed + selected_observation
        # The first request already holds one result: turn t reads fixed + delta t.
        first = fixed + observation_per_turn
        appended = [first + observation_per_turn * (t - 1) for t in range(1, turns + 1)]
        last, append_bill = calc_append_only_context(first, observation_per_turn, turns)
        select_bill = turns * selected
        return ContextBudgetResult(
            input_limit=limit,
            fixed_tokens=fixed,
            evidence_tokens=evidence,
            evidence_share=evidence / window,
            observation_budget=budget,
            turns_fit=fit,
            overflow_turn=fit + 1,
            overflow_observations=(fit + 1) * observation_per_turn,
            digest_turns=calc_turns_that_fit(budget, digest_tokens),
            max_observation_per_turn=budget // turns,
            selected_request=selected,
            append_requests=appended,
            append_cumulative=_running(appended),
            select_cumulative=_running([selected] * turns),
            append_bill=append_bill,
            select_bill=select_bill,
            bill_ratio=append_bill / select_bill,
            final_append_request=last,
            final_append_with_reserve=last + output_reserve,
        )


class AttentionDilutionModel(ForwardModel):
    """
    The share of one attention head's weight that goes to a particular token.

    **The question.** Can a clue lose weight even if its score stays the same?

    **The method.** A head scores each key against the current query. Softmax divides
    the exponential of each score (logit) by the sum over all keys. Adding keys raises
    the denominator. A close match can contribute as much as many weak matches.

    **A worked case.** Give the target a score of 1 and every other key a score of 0.
    Going from 2 keys to 8 drops the target's share from 0.731 to 0.280. Both totals
    include the target. The optional look-alike and unrelated counts exclude it.

    A trained model can change its scores as the prompt grows. This calculation isolates
    competition for weight. It cannot tell whether the answer will change.
    """

    requires = ()
    produces = AttentionDilutionResult

    def solve(
        self,
        target_logit: float,
        background_logit: float,
        short_keys: int,
        long_keys: int,
        unrelated_keys: Optional[int] = None,
        lookalike_keys: Optional[int] = None,
        lookalike_logit: Optional[float] = None,
    ) -> AttentionDilutionResult:
        """Compare target attention mass under fixed-logit key populations.

        Parameters
        ----------
        target_logit : float
            Finite dimensionless logit of the target key.
        background_logit : float
            Finite dimensionless logit shared by ordinary competing keys.
        short_keys : int
            Positive total key count in the short case, including the target.
        long_keys : int
            Positive total key count in the long case, including the target.
        unrelated_keys : int, optional
            Nonnegative competitor count, excluding the target, for the look-alike case.
        lookalike_keys : int, optional
            Nonnegative look-alike competitor count; provide with unrelated_keys.
        lookalike_logit : float, optional
            Finite logit of each look-alike; required when both competitor counts are supplied.

        Returns
        -------
        AttentionDilutionResult
            Dimensionless target weights and optional equivalent-key counts
            under the supplied logit populations.

        Notes
        -----
        Equation: Target mass is ``exp(z_target) / (exp(z_target) + sum_j n_j*exp(z_j))``.
        Equivalent background keys equal ``n_look*exp(z_look-z_background)``.

        Assumptions: The logits stay fixed when competitors are added. Each member
        of a population has the same logit; counts are not learned.

        Excludes: Queries changing with context, positional effects, multiple heads,
        value aggregation, and any prediction of answer accuracy.

        References
        ----------
        Derivation: The softmax denominator sums one exponential per key. Grouping
        identical logits gives ``n_j*exp(z_j)``; equating denominator contributions
        yields equivalent-key count. Helpers live in physics.context.

        Examples
        --------
        >>> from mlsysim.solvers import AttentionDilutionModel
        >>> result = AttentionDilutionModel().solve(1.0, 0.0, 2, 8)
        >>> result.long_weight < result.short_weight
        True
        """
        out = dict(
            short_weight=calc_softmax_target_weight(target_logit, [(short_keys - 1, background_logit)]),
            long_weight=calc_softmax_target_weight(target_logit, [(long_keys - 1, background_logit)]),
        )
        if unrelated_keys is not None and lookalike_keys is not None:
            if lookalike_logit is None:
                raise ValueError(
                    "lookalike_logit is required when unrelated_keys and lookalike_keys are supplied."
                )
            look = (lookalike_keys, lookalike_logit)
            out.update(
                weight_without_lookalikes=calc_softmax_target_weight(
                    target_logit, [(unrelated_keys, background_logit)]
                ),
                weight_with_lookalikes=calc_softmax_target_weight(
                    target_logit, [(unrelated_keys, background_logit), look]
                ),
                lookalike_equivalent_keys=calc_equivalent_key_count(lookalike_keys, lookalike_logit, background_logit),
                weight_half_unrelated=calc_softmax_target_weight(
                    target_logit, [(unrelated_keys / 2, background_logit), look]
                ),
                weight_no_unrelated=calc_softmax_target_weight(target_logit, [look]),
            )
        return AttentionDilutionResult(**out)


class PrefixLayoutBillModel(ForwardModel):
    """
    The input bill when the server can reuse the beginning of a prompt.

    **The question.** How much can the agent save by moving changing text to the end?

    **The method.** The server computes the whole first prompt. On later calls it can
    reuse work up to the first change. Put permanent instructions first (root), occasional
    updates next (trunk) and the current question last (leaf). A trunk edit forces the
    server to process the leaf again too. A change at the start forces a full read.

    **A worked case.** Send 3 prompts with a 20-token root, an unchanged 10-token trunk
    and a new 5-token leaf. Of 105 input tokens, 45 need fresh work. At half price for
    the 60 reused tokens, the bill equals 75 full-price tokens.

    Eviction between calls cuts the savings. Output charges are separate.
    """

    requires = ()
    produces = PrefixLayoutBillResult

    def solve(
        self,
        turns: int,
        root_tokens: int,
        trunk_tokens: int,
        leaf_tokens: int,
        trunk_rewrites: int,
        input_price: Quantity,
        cached_fraction: float,
    ) -> PrefixLayoutBillResult:
        """Price repeated requests with root, trunk, and leaf cache zones.

        Parameters
        ----------
        turns : int
            Positive number of calls.
        root_tokens : int
            Nonnegative tokens in the unchanged root prefix.
        trunk_tokens : int
            Nonnegative tokens in the occasionally rewritten trunk.
        leaf_tokens : int
            Positive tokens in the per-call leaf.
        trunk_rewrites : int
            Number of trunk changes after the cold call, from zero through turns - 1.
        input_price : Quantity
            Positive uncached price in units convertible to USD/token. The model always
            divides the two bills to report their ratio.
        cached_fraction : float
            Cached-input price as a fraction of uncached price, in [0, 1].

        Returns
        -------
        PrefixLayoutBillResult
            Token counts, dimensionless reuse and cost ratios, and USD-valued
            total and per-call bills for the two layouts.

        Notes
        -----
        Equation: Total input is ``turns * (root + trunk + leaf)``. Fresh prefill is
        ``root + (1 + trunk_rewrites) * trunk + turns * leaf``.
        The server reuses the remaining tokens.

        Assumptions: The first call is cold. Compatible cached state remains
        available, and each trunk rewrite invalidates all following tokens.

        Excludes: Cache eviction, output-token bills, latency, and differences in
        answer quality between layouts.

        References
        ----------
        Derivation: Partition calls into cold, trunk-rewrite, and leaf-only cases.
        Sum their newly computed tokens, then charge cached tokens at the stated
        price fraction. physics.context.calc_zoned_prefill_tokens owns the count.

        Examples
        --------
        >>> from mlsysim import Q_
        >>> from mlsysim.solvers import PrefixLayoutBillModel
        >>> result = PrefixLayoutBillModel().solve(3, 20, 10, 5, 0, Q_(1, "USD/token"), 0.5)
        >>> result.stable_cost < result.unstable_cost
        True
        """
        validate_positive(input_price, "input_price")
        request = root_tokens + trunk_tokens + leaf_tokens
        total = turns * request
        uncached = calc_zoned_prefill_tokens(turns, root_tokens, trunk_tokens, leaf_tokens, trunk_rewrites)
        cached = total - uncached
        unstable = (total * _TOKEN * input_price).to(_USD)
        stable = ((uncached + cached_fraction * cached) * _TOKEN * input_price).to(_USD)
        # A changed trunk invalidates the leaf even if its text repeats.
        rewrite = trunk_tokens + leaf_tokens
        return PrefixLayoutBillResult(
            request_tokens=request,
            total_input=total,
            warm_calls=turns - 1 - trunk_rewrites,
            uncached_tokens=uncached,
            cached_tokens=cached,
            hit_rate=cached / total,
            unstable_cost=unstable,
            stable_cost=stable,
            cost_ratio=(unstable / stable).to("").magnitude,
            prefill_ratio=total / uncached,
            unstable_cost_per_call=unstable / turns,
            stable_cost_per_call=stable / turns,
            rewrite_tokens=rewrite,
            rewrite_in_leaf_calls=rewrite / leaf_tokens,
        )


def _trace(target: int, trigger: int, per_turn: int, turns: int):
    """Request length after each turn's append; a pass resets it to ``target``."""
    length, out = target, []
    for _ in range(turns):
        length += per_turn
        # The full result must fit before the agent can shorten it.
        out.append(length)
        if length >= trigger:
            length = target
    return out


class CompactionCadenceModel(ForwardModel):
    """
    How often the agent shortens its history and how much space it needs before each pass.

    **The question.** How early must the agent start shortening the prompt?

    **The tension.** The trigger is the length that starts a pass. The target is the
    length after it. Keeping more history leaves less room before the next
    one. Each turn adds a whole result before the agent checks the trigger. Divide the
    gap from target to trigger by tokens per turn and round up to count turns per pass.

    **Where to check space.** The last result can push the prompt past the trigger.
    The fit test adds the answer reserve to that peak, even for a run shorter than a
    cycle. The trace records lengths before each reset. Passes take no time here and
    always reach the target, so a longer summary can bring the next pass forward.
    """

    requires = ()
    produces = CompactionCadenceResult

    def solve(
        self,
        window: int,
        output_reserve: int,
        target: int,
        trigger: int,
        tokens_per_turn: int,
        turns: int,
        alternate_target: Optional[int] = None,
    ) -> CompactionCadenceResult:
        """Trace fixed-growth context between compaction watermarks.

        Parameters
        ----------
        window : int
            Positive context-window capacity, in tokens.
        output_reserve : int
            Nonnegative output-token reservation.
        target : int
            Nonnegative token count immediately after each compaction.
        trigger : int
            Token watermark above target that triggers a compaction.
        tokens_per_turn : int
            Positive token increment appended on every turn.
        turns : int
            Nonnegative number of appended turns to trace.
        alternate_target : int, optional
            Alternative nonnegative reset length below trigger; None omits its trace.

        Returns
        -------
        CompactionCadenceResult
            Integer cycle length and token traces, pass counts, overshoot,
            and whether the peak request plus reservation fits the window.

        Notes
        -----
        Equation: Cycle length is ceil((trigger - target)/tokens_per_turn).
        Peak length is target + ``cycle*tokens_per_turn``; passes equal turns//cycle.

        Assumptions: Compaction instantly resets length to target after the turn
        that reaches the trigger. The trigger is soft and can be overshot.

        Excludes: Summarizer runtime, fidelity loss, variable observation sizes,
        and interruptions while compaction runs.

        References
        ----------
        Derivation: The first integer increment count reaching the trigger is the
        ceiling of its distance from target divided by tokens_per_turn. Repeating
        that reset yields the trace in _trace and the cycle helper in physics.context.

        Examples
        --------
        >>> from mlsysim.solvers import CompactionCadenceModel
        >>> result = CompactionCadenceModel().solve(100, 10, 20, 60, 10, 8)
        >>> result.fits_window and result.passes > 0
        True
        """
        cycle = calc_compaction_cycle(trigger, target, tokens_per_turn)
        at_trigger = target + cycle * tokens_per_turn
        out = dict(
            input_limit=window - output_reserve,
            cycle_turns=cycle,
            trigger_length=at_trigger,
            overshoot=at_trigger - trigger,
            length_with_reserve=at_trigger + output_reserve,
            fits_window=at_trigger + output_reserve <= window,
            passes=turns // cycle,
            lengths=_trace(target, trigger, tokens_per_turn, turns),
        )
        if alternate_target is not None:
            alt = calc_compaction_cycle(trigger, alternate_target, tokens_per_turn)
            out.update(
                alternate_cycle_turns=alt,
                alternate_passes=turns // alt,
                alternate_lengths=_trace(alternate_target, trigger, tokens_per_turn, turns),
                frequency_ratio=cycle / alt,
            )
        return CompactionCadenceResult(**out)


class ContextInvalidationModel(ForwardModel):
    """
    The prompt length and the work to redo after correcting stale evidence.

    **The question.** Should the agent edit an old result or append a correction?

    **The trade-off.** Deleting the result saves space. Leaving a marker costs a few
    tokens. Either edit changes the context for everything that follows, so the server
    must process the entire suffix after the unchanged prefix again. Appending a notice
    lets the server process just the notice but keeps both versions in the prompt.

    This assumes the old prompt is still cached. The counts cannot tell which version
    the model will follow when it sees both.
    """

    requires = ()
    produces = ContextInvalidationResult

    def solve(
        self, request_tokens: int, prefix_tokens: int, superseded_tokens: int, marker_tokens: int, notice_tokens: int
    ) -> ContextInvalidationResult:
        """Count cache suffixes for three ways to retire stale text.

        Parameters
        ----------
        request_tokens : int
            Positive original request length, in tokens.
        prefix_tokens : int
            Nonnegative reusable prefix ending before the superseded passage.
        superseded_tokens : int
            Nonnegative passage length; prefix plus passage must fit the request.
        marker_tokens : int
            Nonnegative replacement-marker length.
        notice_tokens : int
            Positive length of a notice appended after the original request.

        Returns
        -------
        ContextInvalidationResult
            Total and newly prefilling suffix lengths in tokens for deletion,
            replacement, and append, plus a dimensionless suffix ratio.

        Notes
        -----
        Equation: Deletion leaves request_tokens - superseded_tokens; replacement
        adds marker_tokens. Their fresh suffix starts at prefix_tokens. Appending
        adds notice_tokens, all of which are new.

        Assumptions: Cached prefix validity ends exactly at the first edited token.
        The appended notice leaves every original token resident.

        Excludes: Semantic compliance with the notice, cache eviction, tokenization
        changes at edit boundaries, and the cost of editing.

        References
        ----------
        Derivation: Subtract removed spans and add inserted spans to obtain total
        length. Subtract the unchanged prefix to obtain work requiring fresh prefill.

        Examples
        --------
        >>> from mlsysim.solvers import ContextInvalidationModel
        >>> result = ContextInvalidationModel().solve(100, 20, 30, 5, 5)
        >>> result.removed_total < result.replaced_total < result.appended_total
        True
        """
        removed = request_tokens - superseded_tokens
        replaced = removed + marker_tokens
        return ContextInvalidationResult(
            removed_total=removed,
            removed_suffix=removed - prefix_tokens,
            replaced_total=replaced,
            replaced_suffix=replaced - prefix_tokens,
            appended_total=request_tokens + notice_tokens,
            appended_suffix=notice_tokens,
            suffix_ratio=(replaced - prefix_tokens) / notice_tokens,
        )


class ProtectedFieldCheckModel(ForwardModel):
    """
    The cost per accepted task when the agent checks for lost instructions.

    **The question.** Do checks save enough repeated attempts to cover their cost?

    **The method.** A protected field holds an instruction the agent must preserve.
    Each shortening pass gives each instruction another chance to
    disappear. Multiply the chances of surviving all those independent risks, then
    multiply by the chance of acceptance with everything intact. A check repairs the
    losses it detects but adds a charge on every pass. Divide each policy's cost per
    attempt by its acceptance probability to include retries.

    A missing instruction always spoils the attempt here. If a single bad summary
    often drops several instructions together, the independence assumption breaks down.
    """

    requires = ()
    produces = ProtectedFieldCheckResult

    def solve(
        self,
        constraints: int,
        loss_per_round: float,
        rounds: int,
        acceptance_if_intact: float,
        attempt_cost: Quantity,
        detection: float,
        check_cost_per_round: Quantity,
        survival_floor: float,
        target_survival: Optional[float] = None,
    ) -> ProtectedFieldCheckResult:
        """Compare acceptance cost with checks at context compactions.

        Parameters
        ----------
        constraints : int
            Positive number of protected constraints exposed at each compaction.
        loss_per_round : float
            Independent loss probability per constraint per round, in (0, 1).
        rounds : int
            Positive number of compaction rounds.
        acceptance_if_intact : float
            Task acceptance probability conditional on intact constraints, in (0, 1].
        attempt_cost : Quantity
            Positive unchecked attempt cost, convertible to USD.
        detection : float
            Fraction of losses detected and repaired, in [0, 1). Perfect detection
            would leave no loss to drive survival below the floor.
        check_cost_per_round : Quantity
            Nonnegative cost of each check in USD.
        survival_floor : float
            Probability in (0, 1) used to locate the first unacceptable round count.
        target_survival : float, optional
            Desired intact probability in (0, 1); None omits the inverse loss budget.

        Returns
        -------
        ProtectedFieldCheckResult
            Dimensionless survival and acceptance probabilities, USD-valued
            scalar costs, exposure counts, and optional maximum loss per exposure. With checks,
            compare this limit to the probability of an undetected loss. The limit itself
            depends only on exposure count and target survival.

        Notes
        -----
        Equation: With ``N = constraints * rounds`` and loss e, survival is ``(1-e)**N``.
        Checking changes e to ``e*(1-detection)`` and adds ``rounds*check_cost_per_round``
        to attempt cost. Effective cost divides attempt cost by acceptance.

        Assumptions: Losses are independent; all detected losses are repaired.
        Every constraint must remain intact. Cost per accepted task assumes each retry has the
        same cost and chance of acceptance, even after a failure.

        Excludes: Correlated loss, imperfect repairs, false alarms, and measured
        quality improvements; detection and conditional acceptance are inputs.

        References
        ----------
        Derivation: Multiply survival probabilities across constraint-round
        exposures, then multiply by conditional acceptance. Expected repeated-attempt
        cost follows the geometric identity implemented in physics.agents.

        Examples
        --------
        >>> from mlsysim import Q_
        >>> from mlsysim.solvers import ProtectedFieldCheckModel
        >>> result = ProtectedFieldCheckModel().solve(
        ...     2, 0.1, 3, 0.9, Q_(1, "USD"), 0.5, Q_(0.1, "USD"), 0.8)
        >>> result.survival_checked > result.survival_unchecked
        True
        """
        n = constraints * rounds
        attempt = attempt_cost.to(_USD).magnitude
        s_no = calc_unchecked_success(1 - loss_per_round, n)
        p_no = acceptance_if_intact * s_no
        undetected = loss_per_round * (1 - detection)
        s_chk = calc_unchecked_success(1 - undetected, n)
        p_chk = acceptance_if_intact * s_chk
        attempt_chk = attempt + rounds * check_cost_per_round.to(_USD).magnitude
        out = dict(
            exposures=n,
            survival_unchecked=s_no,
            acceptance_unchecked=p_no,
            cost_per_accepted_unchecked=calc_cost_per_accepted(attempt, p_no),
            undetected_loss=undetected,
            survival_checked=s_chk,
            acceptance_checked=p_chk,
            attempt_cost_checked=attempt_chk,
            cost_per_accepted_checked=calc_cost_per_accepted(attempt_chk, p_chk),
            checked_rounds_below_floor=calc_first_horizon_below(
                calc_unchecked_success(1 - undetected, constraints), survival_floor
            ),
        )
        if target_survival is not None:
            out.update(max_loss_for_target=calc_step_error_for_target(target_survival, n))
        return ProtectedFieldCheckResult(**out)
