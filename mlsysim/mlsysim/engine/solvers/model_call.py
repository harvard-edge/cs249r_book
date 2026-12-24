"""What fits in a model call, what it can return, and how long it takes.

Start with ``ContextAdmissionModel`` to reserve room for the answer. Follow a token through
``SamplingModel`` and a completed answer through ``CheckerPosteriorModel``. The first assigns
probabilities to possible next tokens. The second estimates how often an accepted answer is
wrong.

For timing, read ``ModelCallModel`` before ``TrajectoryResendModel``. A prompt costs time to
read even when the caller sent most of it on the last turn. A server that kept the earlier
computation can skip that work.
"""

from __future__ import annotations

import math
import sys
from typing import Dict, Optional, Sequence

from ..results import (
    CheckerPosteriorResult,
    ContextAdmissionResult,
    ModelCallResult,
    SamplingResult,
    TrajectoryResendResult,
)
from ...core._validation import validate_nonnegative, validate_positive, validate_range
from ...core.types import Quantity
from ...physics.agents import (
    _scaled_logit_gap,
    calc_nucleus,
    calc_pass_posterior,
    calc_append_only_context,
    calc_reused_prefix_prompt_tokens,
    calc_tempered_softmax,
)
from .base import ForwardModel


def _ratio(a, b) -> float:
    return (a / b).to("").magnitude


class ContextAdmissionModel(ForwardModel):
    """
    How much prompt fits after reserving space for the reply.

    Will the server admit the request? Subtract the reply allowance from the context window and
    compare the remaining space with the text and image tokens together. A short actual reply
    cannot rescue a request rejected at admission. This test says nothing about free device
    memory.
    """

    requires = ()
    produces = ContextAdmissionResult

    def solve(
        self, window: int, output_reserve: int, text_tokens: int, image_tokens: int = 0
    ) -> ContextAdmissionResult:
        """Check a serialized prompt against a reserved context capacity.

        Parameters
        ----------
        window : int
            Positive total context-window capacity, in tokens.
        output_reserve : int
            Nonnegative tokens reserved for output, at most window.
        text_tokens : int
            Nonnegative serialized text-token count.
        image_tokens : int, optional
            Nonnegative image charge expressed in tokens; defaults to zero.

        Returns
        -------
        ContextAdmissionResult
            Token-valued scalar capacity, demand and excess, with an admission
            boolean. Headroom is measured before the image charge.

        Notes
        -----
        Equation: Input ceiling is window - output_reserve. Total demand is
        text_tokens + image_tokens + output_reserve; admission requires demand <= window.

        Assumptions: All counts use the serving model's already serialized token
        accounting. A negative excess denotes spare capacity.

        Excludes: Tokenization, KV-memory feasibility, attention work, and any
        claim that an admitted request can meet a latency target.

        References
        ----------
        Derivation: The request must fit the sum of its text, image, and output
        reservation in a finite token capacity; this is a capacity-accounting identity.

        Examples
        --------
        >>> from mlsysim.solvers import ContextAdmissionModel
        >>> result = ContextAdmissionModel().solve(100, 10, 80, 20)
        >>> result.admitted
        False
        """
        if window <= 0:
            raise ValueError(f"window must be positive; got {window}")
        if output_reserve < 0 or output_reserve > window:
            raise ValueError(f"output_reserve must be in [0, window]; got {output_reserve} for window={window}")
        if text_tokens < 0 or image_tokens < 0:
            raise ValueError(
                f"text_tokens and image_tokens must be nonnegative; got {text_tokens}, {image_tokens}"
            )
        ceiling = window - output_reserve
        demand = text_tokens + image_tokens + output_reserve
        return ContextAdmissionResult(
            input_ceiling=ceiling,
            headroom=ceiling - text_tokens,
            total_demand=demand,
            excess=demand - window,
            admitted=demand <= window,
        )


class SamplingModel(ForwardModel):
    """
    Next-token probabilities at different temperatures and after a top-p cutoff.

    How much probability remains outside the leading token? Dividing the model's scores, or
    logits, by a lower temperature widens their gaps before softmax converts them to
    probabilities. A lower-scoring token loses ground relative to the leader.

    Top-p can remove it altogether. Starting from the base distribution, keep the most likely
    tokens until their combined probability reaches the cutoff. Divide by the retained mass so the
    probabilities sum to one. The next step can have different scores.
    """

    requires = ()
    produces = SamplingResult

    def solve(
        self, logits: Sequence[float], base_temperature: float, sharp_temperature: float, top_p: float
    ) -> SamplingResult:
        """Compare temperature and nucleus filtering for a fixed logit vector.

        Parameters
        ----------
        logits : Sequence[float]
            Finite dimensionless logits for at least two possible tokens.
        base_temperature : float
            Positive temperature used for the base distribution and top-p filter.
        sharp_temperature : float
            Positive comparison temperature; smaller values sharpen the distribution.
        top_p : float
            Cumulative probability threshold in (0, 1] for retaining the largest base probabilities.

        Returns
        -------
        SamplingResult
            The partition sum adds the base-temperature exponential weights. Each tail
            excludes the first highest-logit token. The ratio divides base tail mass by
            sharp tail mass. Nucleus size and retained mass use the base distribution.

        Notes
        -----
        Equation: At temperature T, p_i=exp(z_i/T)/sum_j exp(z_j/T). The
        nucleus is the smallest descending-probability prefix whose mass reaches top_p.

        Assumptions: Both distributions use identical finite logits. A partition
        sum or tail ratio above the floating-point range is reported as infinity.
        A threshold of one keeps every token with positive represented mass.

        Excludes: Random token draws, changes in future logits, and a prediction
        of quality, factuality, or diversity over a generated sequence.

        References
        ----------
        Derivation: Softmax normalizes positive exponential weights. Sorting
        probabilities and accumulating to the chosen threshold defines the nucleus;
        physics.agents.calc_tempered_softmax and calc_nucleus implement these steps.

        Examples
        --------
        >>> from mlsysim.solvers import SamplingModel
        >>> result = SamplingModel().solve([0.0, 1.0, 2.0], 1.0, 0.5, 0.8)
        >>> result.sharp_tail < result.base_tail
        True
        """
        if len(logits) < 2:
            raise ValueError("sampling comparisons require at least two logits")
        base = calc_tempered_softmax(logits, base_temperature)
        sharp = calc_tempered_softmax(logits, sharp_temperature)
        kept, mass, renorm = calc_nucleus(base, top_p)
        best = max(range(len(logits)), key=logits.__getitem__)
        base_tail = math.fsum(p for i, p in enumerate(base) if i != best)
        sharp_tail = math.fsum(p for i, p in enumerate(sharp) if i != best)
        log_partition = logits[best] / base_temperature - math.log(base[best])
        try:
            partition_sum = math.exp(log_partition)
        except OverflowError:
            partition_sum = math.inf
        if base_temperature == sharp_temperature:
            tail_ratio = 1.0
        elif min(base_tail, sharp_tail) >= sys.float_info.min:
            tail_ratio = base_tail / sharp_tail
        else:
            # Individual tail probabilities can underflow even when their
            # ratio is representable. Center the remaining logits separately.
            others = [z for i, z in enumerate(logits) if i != best]
            runner_up = max(others)

            def log_tail(temperature, top_probability):
                gap = _scaled_logit_gap(runner_up, logits[best], temperature)
                weights = (math.exp(_scaled_logit_gap(z, runner_up, temperature)) for z in others)
                return gap + math.log(math.fsum(weights)) + math.log(top_probability)

            base_log_tail = log_tail(base_temperature, base[best])
            sharp_log_tail = log_tail(sharp_temperature, sharp[best])
            if base_log_tail == sharp_log_tail == -math.inf:
                tail_ratio = math.inf if base_temperature > sharp_temperature else 0.0
            else:
                try:
                    tail_ratio = math.exp(base_log_tail - sharp_log_tail)
                except OverflowError:
                    tail_ratio = math.inf
        return SamplingResult(
            partition_sum=partition_sum,
            base_probabilities=base,
            sharp_probabilities=sharp,
            base_tail=base_tail,
            sharp_tail=sharp_tail,
            tail_ratio=tail_ratio,
            nucleus_size=kept,
            nucleus_mass=mass,
            nucleus_probabilities=renorm,
        )


class CheckerPosteriorModel(ForwardModel):
    """
    The fraction of accepted answers that still contain a defect.

    How much can a pass tell us? Divide the share of answers that are defective and pass by the
    share that pass at all. When defects are rare, valid answers can dominate the passes even if
    the checker misses many defects. Running it again may repeat the same mistakes.
    """

    requires = ()
    produces = CheckerPosteriorResult

    def solve(self, defect_rate: float, false_accept_rate: float, valid_accept_rate: float) -> CheckerPosteriorResult:
        """Compute defect prevalence among items that pass a fallible check.

        Parameters
        ----------
        defect_rate : float
            Prior defective-item fraction, in [0, 1].
        false_accept_rate : float
            Conditional probability of passing a defective item, in [0, 1].
        valid_accept_rate : float
            Conditional probability of passing a valid item, in [0, 1].

        Returns
        -------
        CheckerPosteriorResult
            Dimensionless joint defective-pass rate, overall pass share,
            posterior defect probability, catch rate, and valid rejection rate.

        Notes
        -----
        Equation: P(defect|pass) = ``defect_rate*false_accept_rate`` /
        ``(defect_rate*false_accept_rate + (1-defect_rate)*valid_accept_rate)``.

        Assumptions: The prior and conditional pass rates describe the same
        population; total pass probability must be positive.

        Excludes: Correlated repeated checks, prevalence drift, and estimating
        checker accuracy from data.

        References
        ----------
        Derivation: Partition passing items into defective and valid populations
        and normalize the defective joint probability by their sum (Bayes' rule).
        physics.agents.calc_pass_posterior owns the normalization.

        Examples
        --------
        >>> from mlsysim.solvers import CheckerPosteriorModel
        >>> result = CheckerPosteriorModel().solve(0.2, 0.1, 0.9)
        >>> result.posterior < 0.2
        True
        """
        defective_pass = false_accept_rate * defect_rate
        return CheckerPosteriorResult(
            defective_pass=defective_pass,
            pass_share=defective_pass + valid_accept_rate * (1 - defect_rate),
            posterior=calc_pass_posterior(defect_rate, false_accept_rate, valid_accept_rate),
            catch_rate=1 - false_accept_rate,
            valid_reject_rate=1 - valid_accept_rate,
        )


class ModelCallModel(ForwardModel):
    """
    Time to read a prompt and generate a reply, with fresh input time shown separately.

    **The question.** How much work can a cached prompt save?

    **The method.** Prefill processes the prompt. Decode produces the reply one token at a time.
    Multiply each token count by its supplied time per token and add the times for a cold call. A
    cached prefix saves prefill work only. The deadline ratio still uses the cold time.

    **A worked case.** In the example below, prefill takes 10 ms and decode takes 4 ms. Reusing
    the prefix cuts fresh prefill to 5 ms. The reported total stays at 14 ms.

    **What it leaves out.** The rates stay constant. With long contexts, reading more cached keys
    and values at each decode step can slow the reply.
    """

    requires = ()
    produces = ModelCallResult

    def solve(
        self,
        prefill_per_token: Quantity,
        decode_per_token: Quantity,
        prompt_tokens: int,
        output_tokens: int,
        shared_prefix_tokens: int = 0,
        deadline: Optional[Quantity] = None,
        stage_success: Optional[Dict[str, float]] = None,
    ) -> ModelCallResult:
        """Account for one model call at supplied per-token timing floors.

        Parameters
        ----------
        prefill_per_token : Quantity
            Nonnegative time per counted prompt token, convertible to seconds.
            With no output, use positive prefill time so the time share is defined.
        decode_per_token : Quantity
            Positive time per counted output token, convertible to seconds.
        prompt_tokens : int
            Nonnegative prompt-token count.
        output_tokens : int
            Nonnegative generated-token count; prompt plus output must be positive.
        shared_prefix_tokens : int, optional
            Reused prompt-token count from zero through prompt_tokens; defaults to zero.
        deadline : Quantity, optional
            Nonnegative response-time target in seconds; None omits its ratio.
        stage_success : Dict[str, float], optional
            Named stage-success probabilities in [0, 1]; multiplied when nonempty.

        Returns
        -------
        ModelCallResult
            Durations in seconds, decode rate in inverse seconds, token
            counts and dimensionless shares. Acceptance is None without stages.

        Notes
        -----
        Equation: Total cold time is ``prompt_tokens*prefill_per_token`` +
        ``output_tokens*decode_per_token``. Fresh prefill subtracts shared_prefix_tokens
        from prompt_tokens; it does not replace the reported cold total.

        Assumptions: Per-token floors stay constant and phases execute serially.
        Total time is positive; supplied stage probabilities multiply independently.

        Excludes: Queueing, attention-context growth, batching, framework overhead,
        cache maintenance, and any inference of acceptance from timing.

        References
        ----------
        Derivation: Multiply per-token time by its token count, then sum serial
        phases. Independent stage success probabilities multiply. Timing bounds
        are supplied inputs, not measurements produced by this model.

        Examples
        --------
        >>> from mlsysim import Q_
        >>> from mlsysim.solvers import ModelCallModel
        >>> result = ModelCallModel().solve(Q_(1, "ms"), Q_(2, "ms"), 10, 2, 5)
        >>> result.fresh_prefill_time < result.prefill_time
        True
        """
        validate_nonnegative(prompt_tokens, "prompt_tokens")
        validate_nonnegative(output_tokens, "output_tokens")
        validate_positive(prompt_tokens + output_tokens, "prompt_tokens + output_tokens")
        validate_range(shared_prefix_tokens, 0, prompt_tokens, "shared_prefix_tokens")
        for stage, p in (stage_success or {}).items():
            validate_range(p, 0, 1, f"stage_success[{stage!r}]")
        pre = (prompt_tokens * prefill_per_token).to("second")
        dec = (output_tokens * decode_per_token).to("second")
        total = pre + dec
        acceptance = None
        if stage_success:
            acceptance = 1.0
            for p in stage_success.values():
                acceptance *= p
        return ModelCallResult(
            prompt_tokens=prompt_tokens,
            output_tokens=output_tokens,
            prefill_time=pre,
            decode_time=dec,
            total_time=total,
            output_token_share=output_tokens / (prompt_tokens + output_tokens),
            output_time_share=_ratio(dec, total),
            fresh_prefill_time=((prompt_tokens - shared_prefix_tokens) * prefill_per_token).to("second"),
            decode_rate=(1 / decode_per_token).to("1/second"),
            deadline_margin=_ratio(deadline, total) if deadline is not None else None,
            acceptance=acceptance,
        )


class TrajectoryResendModel(ForwardModel):
    """
    How much input an agent resends as its conversation grows.

    Why can a sequence of short replies take so long? Each turn sends the opening prompt again,
    followed by every earlier reply and tool result. The earliest additions travel the most times.
    A constant positive addition makes total input grow quadratically with turns.
    With no additions, each turn costs the same.

    If the server retains each prompt, it processes only the opening prompt and each new block
    once. Decode work stays the same. Eviction can force it to read an old block again.
    """

    requires = ()
    produces = TrajectoryResendResult

    def solve(
        self,
        prefill_per_token: Quantity,
        decode_per_token: Quantity,
        first_prompt: int,
        appended: int,
        output_per_turn: int,
        turns: int,
    ) -> TrajectoryResendResult:
        """Count repeated prompt work across an append-only trajectory.

        Parameters
        ----------
        prefill_per_token : Quantity
            Nonnegative time per input token, convertible to seconds.
        decode_per_token : Quantity
            Nonnegative time per generated token, convertible to seconds.
        first_prompt : int
            Positive number of tokens in the first request.
        appended : int
            Nonnegative output-plus-observation tokens added between calls.
        output_per_turn : int
            Nonnegative output tokens generated on each turn.
        turns : int
            Positive number of calls.

        Returns
        -------
        TrajectoryResendResult
            Token counts, dimensionless reuse reduction and input share,
            and prefill/decode durations in seconds. ``reuse_reduction`` divides all
            resent input tokens by the fresh input tokens needed with reuse.

        Notes
        -----
        Equation: H counts turns, S counts initial prompt tokens, and D counts tokens
        added between turns. Without reuse, input is ``H*S`` + ``D*H*(H-1)/2``. Perfect
        reuse computes ``S+(H-1)*D`` fresh tokens; output is ``H*output_per_turn``.

        Assumptions: Each turn appends the same token count. Reuse retains every
        earlier compatible prompt prefix, and per-token timing floors stay fixed.

        Excludes: Cache eviction, context-window admission, cache-transfer time,
        and the context dependence of attention or decode work.

        References
        ----------
        Derivation: The resend total is an arithmetic-series sum. Counting the
        first prompt and each later increment only once gives fresh work under
        prefix reuse; helpers in physics.agents own both token identities.

        Examples
        --------
        >>> from mlsysim import Q_
        >>> from mlsysim.solvers import TrajectoryResendModel
        >>> result = TrajectoryResendModel().solve(Q_(1, "ms"), Q_(2, "ms"), 10, 2, 1, 3)
        >>> result.reused_prefill_time < result.prefill_time
        True
        """
        resent = calc_append_only_context(first_prompt, appended, turns)[1]
        reused = calc_reused_prefix_prompt_tokens(turns, first_prompt, appended)
        out = turns * output_per_turn
        return TrajectoryResendResult(
            turns=turns,
            first_prompt_term=turns * first_prompt,
            appended_term=resent - turns * first_prompt,
            resent_tokens=resent,
            reused_prefix_tokens=reused,
            reuse_reduction=resent / reused,
            output_tokens=out,
            input_share=resent / (resent + out),
            prefill_time=(resent * prefill_per_token).to("second"),
            reused_prefill_time=(reused * prefill_per_token).to("second"),
            decode_time=(out * decode_per_token).to("second"),
        )
