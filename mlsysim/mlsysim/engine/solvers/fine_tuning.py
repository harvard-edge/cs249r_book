"""Which tokens teach a policy and how much space their training examples occupy.

Start with TargetMaskModel. A transcript contains both what the policy saw and what it wrote.
The model reads both, but the training loss can select just the responses the policy should
learn to produce.

PerInvocationSerializationModel counts repeated history when each call becomes a record.
LossNormalizationModel shows why that choice can change a trajectory's weight.
SequencePackingModel counts unused space in a batch. PreferencePairModel follows a different
training signal, the comparison between a chosen response and a rejected one.
"""

from __future__ import annotations

from ..results import (
    LossNormalizationResult,
    PerInvocationSerializationResult,
    PreferencePairResult,
    SequencePackingResult,
    TargetMaskResult,
)
from .base import ForwardModel
from ...core._validation import validate_count
from ...physics.agents import calc_append_only_context
from ...physics.fine_tuning import (
    calc_example_average_share,
    calc_first_fit_decreasing,
    calc_preference_pair,
    calc_token_average_shares,
)


class TargetMaskModel(ForwardModel):
    """How many predictions contribute to training with and without rationale tokens.

    **The question.** How much weight would a selected answer lose if every prediction counted?

    The first token supplies context for the next prediction. It has no earlier position from
    which to predict it. Count stored positions for storage shares and predictable positions for
    an unmasked average. Masking leaves observations and excluded responses visible as context.

    **A worked case.** The example below stores 10 tokens and has 9 prediction terms. Only 3
    response tokens count. Including the rationale raises that to 4. Averaging over all
    predictions instead of just those 4 dilutes each selected term by a factor of 2.25.

    These weights describe the average. Individual tokens can still produce very different
    gradients.
    """

    requires = ()
    produces = TargetMaskResult

    def solve(
        self, prompt: int, task: int, rationale: int, response: int, observation: int, unselected_response: int
    ) -> TargetMaskResult:
        """Count stored context and selected prediction targets.

        Parameters
        ----------
        prompt : int
            Nonnegative prompt length. Prompt and task together must provide
            a token from which to predict the next one.
        task : int
            Task-description token count, nonnegative.
        rationale : int
            Rationale token count, nonnegative.
        response : int
            Response token count, positive.
        observation : int
            Observation token count, nonnegative.
        unselected_response : int
            Response tokens retained as context; from zero to response minus one.

        Returns
        -------
        TargetMaskResult
            Token counts and dimensionless target shares and dilution ratios.

        Notes
        -----
        Equation: stored = prompt + task + rationale + response + observation; selected = response -
            unselected_response; predicted = stored - 1.

        Assumptions: Counts refer to a single serialized sequence; the first position has no
            preceding predictor.

        Excludes: Tokenizer behavior, model quality, and loss values.

        References
        ----------
        Derivation: Subtract excluded response tokens and add the rationale if supervised.
            Divide targets by stored positions for their share. Divide predictable positions
            by targets to see how much averaging over all predictions dilutes each target.

        Examples
        --------
        >>> TargetMaskModel().solve(2, 1, 1, 4, 2, 1).selected_response
        3
        """
        for name, count in (("prompt", prompt), ("task", task), ("rationale", rationale), ("observation", observation)):
            validate_count(count, name, minimum=0)
        if prompt + task < 1:
            raise ValueError("give at least one prompt or task token: nothing comes before the first token to predict it")
        validate_count(response, "response")
        validate_count(unselected_response, "unselected_response", minimum=0)
        if unselected_response >= response:
            raise ValueError("unselected responses must be fewer than all responses")
        stored = prompt + task + rationale + response + observation
        predicted = stored - 1
        selected = response - unselected_response
        with_rat = selected + rationale
        return TargetMaskResult(
            stored=stored,
            predicted=predicted,
            selected_response=selected,
            targets_with_rationale=with_rat,
            targets_without_rationale=selected,
            observation_share=observation / stored,
            share_with_rationale=with_rat / stored,
            share_without_rationale=selected / stored,
            context_with_rationale=stored - with_rat,
            context_without_rationale=stored - selected,
            other_context_share=(stored - observation - selected) / stored,
            dilution_without_rationale=predicted / selected,
            dilution_with_rationale=predicted / with_rat,
            unselected_vs_selected=unselected_response / selected,
            unselected_share_of_responses=unselected_response / response,
        )


class PerInvocationSerializationModel(ForwardModel):
    """How much storage repeats when each model call becomes a training example.

    **The question.** How many copies of the conversation does the training set hold?

    The opening turn appears in every record. The last turn appears only once. With equal
    additions per turn, the average record length lies halfway between the opening and final
    lengths. Multiply that average by the number of calls and compare with storing the final
    transcript once.

    The calculation assumes each record contains its entire history. A dataset that stores shared
    prefixes separately can use less space.
    """

    requires = ()
    produces = PerInvocationSerializationResult

    def solve(self, turns: int, tokens_per_turn: int) -> PerInvocationSerializationResult:
        """Compare repeated call prefixes with one stored transcript.

        Parameters
        ----------
        turns : int
            Positive number of turns.
        tokens_per_turn : int
            Positive number of tokens appended per turn.

        Returns
        -------
        PerInvocationSerializationResult
            Token counts and a dimensionless storage expansion.

        Notes
        -----
        Equation: transcript = a H; per_invocation = a H (H + 1) / 2.

        Assumptions: Every turn appends the same a tokens and stores its full prefix.

        Excludes: Compression, deduplication, tokenization, and model execution.

        References
        ----------
        Derivation: Summing prefix lengths a, 2a, ..., Ha yields the arithmetic-series total.

        Examples
        --------
        >>> PerInvocationSerializationModel().solve(3, 10).expansion
        2.0
        """
        last, total = calc_append_only_context(tokens_per_turn, tokens_per_turn, turns)
        return PerInvocationSerializationResult(
            per_invocation_tokens=total, transcript_tokens=last, expansion=total / last
        )


class LossNormalizationModel(ForwardModel):
    """A trajectory's share of the loss under token averaging and record averaging.

    **The question.** Can splitting a transcript change its influence without changing any
    targets?

    A token average gives each selected prediction equal weight. A record average first averages
    within each record, then gives every record equal weight. Splitting the trajectory gives it
    more votes in the latter average.

    **A worked case.** Set ``focus_pieces=3`` in the example below. The focus trajectory still
    supplies half of the 40 targets. It now occupies 3 of 5 records, so its share under record
    averaging is 0.60.

    This assumes the pieces collectively select each original target once. Training on repeated
    prefixes would change the count too.
    """

    requires = ()
    produces = LossNormalizationResult

    def solve(
        self, focus_targets: int, other_examples: int, other_targets: int, focus_pieces: int = 1
    ) -> LossNormalizationResult:
        """Compare target-token weighting with equal-record weighting.

        Parameters
        ----------
        focus_targets : int
            Positive selected-target count of the focus trajectory.
        other_examples : int
            Positive count of other records.
        other_targets : int
            Positive target count in each other record.
        focus_pieces : int, optional
            Positive number of focus records after splitting; default one.

        Returns
        -------
        LossNormalizationResult
            Counts and dimensionless weighting shares.

        Notes
        -----
        Equation: focus_token_share = focus_targets / (focus_targets + other_examples *
            other_targets); focus_example_share = focus_pieces / (focus_pieces + other_examples).

        Assumptions: Splitting preserves all focus targets; other records have equal target counts.

        Excludes: Gradient magnitudes, optimization dynamics, and changes in training quality.

        References
        ----------
        Derivation: Token averaging normalizes by target counts; equal-record averaging normalizes
            by the count of records.

        Examples
        --------
        >>> LossNormalizationModel().solve(20, 2, 10).focus_token_share
        0.5
        """
        # Splitting changes the record count but preserves the total selected tokens.
        shares = calc_token_average_shares([focus_targets] + [other_targets] * other_examples)
        records = focus_pieces + other_examples
        return LossNormalizationResult(
            examples=records,
            total_targets=focus_targets + other_examples * other_targets,
            focus_token_share=shares[0],
            other_token_share=shares[1],
            focus_example_share=calc_example_average_share(focus_pieces, records),
            other_example_share=calc_example_average_share(1, records),
            focus_over_other=focus_targets / other_targets,
        )


class SequencePackingModel(ForwardModel):
    """The fraction of allocated token positions used by padding and by packing.

    **The question.** How much room does a batch waste when its examples differ in length?

    Padding gives every example a row as long as the longest example. Packing tries the longest
    examples first and puts each into the first buffer with enough space. This can fill gaps with
    shorter examples. Each buffer costs its full capacity. If no pair fits together,
    packing can waste more space than padding.

    Both context and targets occupy space. The result cannot predict speedup because attention
    must also keep unrelated examples separate.
    """

    requires = ()
    produces = SequencePackingResult

    def solve(self, lengths, capacity: int) -> SequencePackingResult:
        """Compare padding with first-fit-decreasing sequence packing.

        Parameters
        ----------
        lengths : sequence of int
            Nonempty sequence of positive token counts, each no larger than capacity.
        capacity : int
            Positive token capacity of each packing buffer.

        Returns
        -------
        SequencePackingResult
            Token-position counts, buffer loads, and dimensionless occupancies.

        Notes
        -----
        Equation: padded = N * max(lengths); packed = number_of_buffers * capacity; occupancy =
            sum(lengths) / allocated_positions.

        Assumptions: Examples remain whole; first-fit decreasing determines the buffer placement.

        Excludes: Attention masking costs, runtime throughput, and optimal bin packing.

        References
        ----------
        Derivation: Allocated positions count rectangular padding or equal-size buffers; occupancy
            is occupied divided by allocated positions.

        Examples
        --------
        >>> SequencePackingModel().solve([2, 2], 4).packed_occupancy
        1.0
        """
        lengths = list(lengths)
        stored = sum(lengths)
        longest = max(lengths)
        padded = len(lengths) * longest
        loads = calc_first_fit_decreasing(lengths, capacity)
        packed = len(loads) * capacity
        return SequencePackingResult(
            examples=len(lengths),
            stored=stored,
            longest=longest,
            mean_length=stored / len(lengths),
            padded_positions=padded,
            buffers=len(loads),
            buffer_loads=loads,
            packed_positions=packed,
            padded_occupancy=stored / padded,
            packed_occupancy=stored / packed,
            position_ratio=padded / packed,
        )


class PreferencePairModel(ForwardModel):
    """Loss and gradient weight for a chosen response paired with a rejected one.

    **The question.** How strongly does direct preference optimization (DPO) still push the policy
    toward the chosen answer?

    For each response, subtract the reference log probability from the policy log probability.
    Subtract the rejected response's change from the chosen response's change. This rewards a
    relative gain even if both responses become less likely.

    Scale the difference by beta and apply the logistic function. As the comparison becomes
    easier, the loss flattens and the gradient weight falls. The solver also evaluates a tie for
    comparison. The score depends on beta and cannot tell how often the policy will succeed.
    """

    requires = ()
    produces = PreferencePairResult

    def solve(
        self,
        policy_preferred: float,
        reference_preferred: float,
        policy_dispreferred: float,
        reference_dispreferred: float,
        beta: float,
    ) -> PreferencePairResult:
        """Evaluate one DPO preference margin and logistic loss.

        Parameters
        ----------
        policy_preferred : float
            Log probability of the preferred response under the policy, dimensionless.
        reference_preferred : float
            Log probability of the preferred response under the reference, dimensionless.
        policy_dispreferred : float
            Log probability of the dispreferred response under the policy, dimensionless.
        reference_dispreferred : float
            Log probability of the dispreferred response under the reference, dimensionless.
        beta : float
            Positive dimensionless scale of the policy/reference log-ratio margin.

        Returns
        -------
        PreferencePairResult
            Dimensionless margin, logistic score, loss, saturation, and gradient coefficient.

        Notes
        -----
        Equation: margin = beta * ((policy_preferred - reference_preferred) - (policy_dispreferred -
            reference_dispreferred)); loss = -log(sigmoid(margin)).

        Assumptions: The supplied log probabilities describe one preferred/dispreferred pair;
            initialization has zero log-ratio margin.

        Excludes: Sequence generation, empirical success probability, and training dynamics.

        References
        ----------
        Derivation: Differentiate the negative log of the sigmoid with respect to the
            scaled margin. The derivative is the sigmoid minus one. Its magnitude gives
            the saturation factor. Multiplying by beta gives the gradient magnitude
            with respect to the unscaled difference.

        Examples
        --------
        >>> PreferencePairModel().solve(0.0, 0.0, 0.0, 0.0, 0.2).preference_score
        0.5
        """
        zw, zl, margin, score, loss, sat, coef = calc_preference_pair(
            policy_preferred, reference_preferred, policy_dispreferred, reference_dispreferred, beta
        )
        # Equal policy and reference scores isolate the effect of beta at a tie.
        _, _, _, _, loss0, sat0, coef0 = calc_preference_pair(0.0, 0.0, 0.0, 0.0, beta)
        return PreferencePairResult(
            score_preferred=zw,
            score_dispreferred=zl,
            margin=margin,
            preference_score=score,
            loss=loss,
            initial_loss=loss0,
            saturation_factor=sat,
            initial_saturation_factor=sat0,
            gradient_coefficient=coef,
            initial_gradient_coefficient=coef0,
        )
