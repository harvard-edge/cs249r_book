"""What an agent spends on a task and how often it finishes with an acceptable answer.

Start with ``HorizonCompoundingScenario``. A repair can fail at any unchecked step. The next
scenarios price repeated attempts, then separate the time spent reading a prompt from the
time spent writing a reply.

An agent can use extra calls to search for answers, check them or revise a plan. The context
and retrieval scenarios follow the evidence those calls need, from a file on disk to tokens
in a prompt. The tool and sandbox scenarios account for changes that survive a timeout,
workspaces that sit idle during approval and bills that arrive after a budget decision.

The monitoring scenarios ask what a trace or a sample of outcomes can establish. For a team
of agents, start with ``PartitionScreenScenario`` and follow the costs of sharing work, files
and deadlines through to ``DelegationCohortScenario``, which prices the whole team's attempts.
"""

from __future__ import annotations
import math as _math
from typing import Any, Dict, List, Optional
from pydantic import BaseModel
from ...core.types import Quantity
from ...core.units import Q_
from ...hardware.types import HardwareNode
from .base import BaseScenario
from .serving import DecodeScenario
from mlsysim.core._rounding import at_most, floor_count


# Keep the public module name on each class so schemas and pickled scenarios can find it.
class HorizonCompoundingScenario(BaseScenario):
    """A repair succeeds only if every unchecked step goes right.

    Even a small risk repeats each time the agent acts. Compare success across horizons in
    ``result`` to see how accurate each step must be to meet the long-run target.
    In the example, each step succeeds 99% of the time. The chance of completing the repair
    falls from 90.4% at 10 steps to 36.6% at 100 steps.

    Notes
    -----
    Equation: ``HorizonCompoundingModel`` computes success probabilities and required step accuracy.
    Success = step success raised to the number of steps.

    Assumptions: Steps succeed independently at the same rate.

    Excludes: Recovery after a mistake.

    References
    ----------
    Implementation reference: ``mlsysim.solvers.HorizonCompoundingModel``.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.UncheckedRepairHorizon
    >>> type(case.horizons).__name__
    'tuple'
    """

    __module__ = "mlsysim.engine.scenario_types"
    step_success: float  # probability of a correct unchecked step
    short_horizon: int  # unchecked steps in the shorter run
    long_horizon: int  # the horizon the target must hold at
    target_success: float  # minimum probability of a successful run
    extended_horizon: Optional[int] = None  # optional longer run in steps

    @property
    def horizons(self):
        """Unchecked run lengths in steps, in the order requested.

        Equation: Keep the short and long horizons and the extended horizon if present.
        """
        return tuple(h for h in (self.short_horizon, self.long_horizon, self.extended_horizon) if h is not None)

    @property
    def result(self):
        """Success probabilities and required step accuracy.

        Equation: success = step success raised to the number of steps.
        Calculation: ``mlsysim.solvers.HorizonCompoundingModel.solve``.
        """
        from ..solvers import HorizonCompoundingModel

        return HorizonCompoundingModel().solve(self.step_success, self.horizons, self.target_success, self.long_horizon)


class AcceptedTaskCostScenario(BaseScenario):
    """An agent keeps trying repairs until one passes.

    Each failure buys another round of tests as well as more tokens. Compare the costs in ``result``
    before cutting token prices. A better pass rate saves both kinds of work.
    The example costs $2.10 per attempt. At an average of 2.5 attempts per acceptance, the
    service spends $5.25 per accepted repair.

    Notes
    -----
    Equation: ``AcceptedTaskCostModel`` computes attempts and dollars per accepted repair. Cost per
    acceptance = (model cost + other cost) / acceptance probability.

    Assumptions: Retries cost the same and have the same independent chance of passing.

    Excludes: Learning from failed attempts.

    References
    ----------
    Implementation reference: ``mlsysim.solvers.AcceptedTaskCostModel``.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.RepairAttemptCostLevers
    >>> type(case.result).__name__
    'AcceptedTaskCostResult'
    """

    __module__ = "mlsysim.engine.scenario_types"
    model_cost: Quantity  # USD per attempt
    other_cost: Quantity  # USD per attempt: sandbox, tests, review
    acceptance: float  # probability an attempt passes
    token_price_cut: Optional[float] = None  # fraction of the token price removed
    improved_acceptance: Optional[float] = None
    other_cost_cut: Optional[float] = None  # fraction of the other cost removed
    acceptance_gain: Optional[float] = None  # added to acceptance
    independent_attempts: Optional[int] = None  # number of trials for the repeat comparison
    # More model calls per attempt, as a fraction
    # added to the model cost (1.0 doubles it), and the acceptance that keeps
    # cost per accepted task unchanged at the costlier attempt.
    model_cost_growth: Optional[float] = None

    @property
    def result(self):
        """Attempts and dollars per accepted repair.

        Equation: cost per acceptance = (model cost + other cost) / acceptance probability.
        Calculation: ``mlsysim.solvers.AcceptedTaskCostModel.solve``.
        """
        from ..solvers import AcceptedTaskCostModel

        return AcceptedTaskCostModel().solve(
            self.model_cost,
            self.other_cost,
            self.acceptance,
            self.token_price_cut,
            self.improved_acceptance,
            self.other_cost_cut,
            self.acceptance_gain,
            self.independent_attempts,
            self.model_cost_growth,
        )


class AppendOnlyContextScenario(BaseScenario):
    """An agent sends its entire conversation back on every turn.

    The last prompt determines whether the conversation fits. Read ``result`` for the total input
    bill in tokens. Early messages count again on every later turn.

    Notes
    -----
    Equation: ``AppendOnlyContextModel`` computes last and cumulative input lengths in tokens. Each
    prompt contains the initial text plus one increment per earlier turn.

    Assumptions: Each turn adds equal text.

    Excludes: Truncation and cache discounts.

    References
    ----------
    Implementation reference: ``mlsysim.solvers.AppendOnlyContextModel``.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.AppendOnlyRepairContext
    >>> type(case.result).__name__
    'AppendOnlyContextResult'
    """

    __module__ = "mlsysim.engine.scenario_types"
    initial_tokens: Quantity
    tokens_per_turn: Quantity
    turns: int
    context_window: Quantity

    @property
    def result(self):
        """Last and cumulative input lengths in tokens.

        Equation: each prompt contains the initial text plus one increment per earlier turn.
        Calculation: ``mlsysim.solvers.AppendOnlyContextModel.solve``.
        """
        from ..solvers import AppendOnlyContextModel

        return AppendOnlyContextModel().solve(
            self.initial_tokens, self.tokens_per_turn, self.turns, self.context_window
        )


class ContextAdmissionScenario(BaseScenario):
    """Text and an image must leave room for a reply.

    An image consumes space even when the text alone fits. Check ``result`` for the admission
    decision and the size of any shortfall.

    Notes
    -----
    Equation: ``ContextAdmissionModel`` computes admission and spare or excess tokens. Demand = text
    tokens + image tokens + reserved output.

    Assumptions: The image charge is known before admission.

    Excludes: Resizing or trimming the request.

    References
    ----------
    Implementation reference: ``mlsysim.solvers.ContextAdmissionModel``.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.MultimodalContextAdmission
    >>> type(case.result).__name__
    'ContextAdmissionResult'
    """

    __module__ = "mlsysim.engine.scenario_types"
    window: int  # context capacity in tokens
    output_reserve: int  # tokens held for the reply
    text_tokens: int
    image_tokens: int = 0

    @property
    def result(self):
        """Admission and spare or excess tokens.

        Equation: demand = text tokens + image tokens + reserved output.
        Calculation: ``mlsysim.solvers.ContextAdmissionModel.solve``.
        """
        from ..solvers import ContextAdmissionModel

        return ContextAdmissionModel().solve(self.window, self.output_reserve, self.text_tokens, self.image_tokens)


class SamplingScenario(BaseScenario):
    """A model chooses its next token from a set of scores.

    Lowering temperature concentrates probability on high scores. Compare the distributions in
    ``result``. A nucleus cutoff instead drops the least likely tokens and redistributes their mass.

    Notes
    -----
    Equation: ``SamplingModel`` computes token probabilities and nucleus size in tokens. Weights are
    proportional to exp(score / temperature) until the cutoff.

    Assumptions: The nucleus keeps the highest probabilities up to and including the threshold
    crossing at base temperature.

    Excludes: Changes in scores after a draw.

    References
    ----------
    Implementation reference: ``mlsysim.solvers.SamplingModel``.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.TemperatureNucleusExample
    >>> type(case.result).__name__
    'SamplingResult'
    """

    __module__ = "mlsysim.engine.scenario_types"
    logits: List[float]  # unnormalized scores in token order
    base_temperature: float
    sharp_temperature: float
    top_p: float  # cumulative probability to retain

    @property
    def result(self):
        """Token probabilities and nucleus size in tokens.

        Equation: weights are proportional to exp(score / temperature) until the cutoff.
        Calculation: ``mlsysim.solvers.SamplingModel.solve``.
        """
        from ..solvers import SamplingModel

        return SamplingModel().solve(self.logits, self.base_temperature, self.sharp_temperature, self.top_p)


class CheckerPosteriorScenario(BaseScenario):
    """A checker sometimes approves a defective patch.

    A low false acceptance rate can still leave many bad patches among the winners. Read ``result``
    for the risk after a pass. Its denominator includes both good and bad patches that passed.

    Notes
    -----
    Equation: ``CheckerPosteriorModel`` computes pass probability and defect probability among
    passes. Defect risk after a pass = defective passes / all passes.

    Assumptions: Pass rates are conditional on patch validity.

    Excludes: Repeated checks on the same patch.

    References
    ----------
    Implementation reference: ``mlsysim.solvers.CheckerPosteriorModel``.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.PatchCheckerPosterior
    >>> type(case.result).__name__
    'CheckerPosteriorResult'
    """

    __module__ = "mlsysim.engine.scenario_types"
    defect_rate: float  # fraction defective before checking
    false_accept_rate: float  # P(PASS | defective)
    valid_accept_rate: float  # P(PASS | valid)

    @property
    def result(self):
        """Pass probability and defect probability among passes.

        Equation: defect risk after a pass = defective passes / all passes.
        Calculation: ``mlsysim.solvers.CheckerPosteriorModel.solve``.
        """
        from ..solvers import CheckerPosteriorModel

        return CheckerPosteriorModel().solve(self.defect_rate, self.false_accept_rate, self.valid_accept_rate)


class ModelCallScenario(BaseScenario):
    """A model reads instructions and a prompt, then writes a reply.

    The device can process prompt tokens together but must generate the reply in order. Compare
    token share with time share in ``result``. A short reply can occupy most of the call.
    In the example the reply accounts for 2.4% of the tokens and 88.1% of the call time.

    Notes
    -----
    Equation: ``ModelCallModel`` computes prompt and generation times in seconds and output shares.
    Call time = prompt processing time + output tokens times time per decode step.

    Assumptions: The device sustains the supplied processing rates.

    Excludes: Queueing and network time.

    References
    ----------
    Implementation reference: ``mlsysim.solvers.ModelCallModel``.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.CodingAgentFirstTurnCall
    >>> type(case.result).__name__
    'ModelCallResult'
    """

    __module__ = "mlsysim.engine.scenario_types"
    floors: DecodeScenario  # device limits for prompt processing and generation
    prompt_tokens: int
    output_tokens: int
    instruction_tokens: int = 0  # format instructions added to the prompt
    shared_prefix_tokens: int = 0  # prompt prefix served from cache
    deadline: Optional[Quantity] = None  # elapsed time limit
    stage_success: Optional[Dict[str, float]] = None  # stages a reply must clear to be accepted

    @property
    def result(self):
        """Prompt and generation times in seconds and output shares.

        Equation: call time = prompt processing time + output tokens times time per decode step.
        Calculation: ``mlsysim.solvers.ModelCallModel.solve``.
        """
        from ..solvers import ModelCallModel

        f = self.floors.result
        return ModelCallModel().solve(
            f.compute_time,
            f.memory_time,
            self.prompt_tokens + self.instruction_tokens,
            self.output_tokens,
            self.shared_prefix_tokens,
            self.deadline,
            self.stage_success,
        )


class StreamCancelScenario(BaseScenario):
    """A reader cancels a streamed answer as soon as it fails a check.

    The rejected token has already cost a decode step. Only the unused allowance contributes to
    ``decode_time_avoided``. That saving assumes the stream would have used the entire allowance.

    Notes
    -----
    Equation: saved time = unused tokens times weight read time per step.

    Assumptions: Cancellation takes effect before the next step.

    Excludes: Prompt processing and cancellation delay.

    References
    ----------
    Derivation: Each canceled step avoids one read of the weights.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.CanceledStreamDecodeSavings
    >>> round(case.skipped_steps, 4)
    4000
    """

    __module__ = "mlsysim.engine.scenario_types"
    floors: DecodeScenario  # device limits for prompt processing and generation
    output_allowance: int  # maximum generated tokens
    reject_step: int  # last generated token, included in the bill

    @property
    def skipped_steps(self) -> int:
        """Unused output allowance in tokens.

        Equation: allowance minus the rejection step.
        """
        return self.output_allowance - self.reject_step

    @property
    def decode_time_avoided(self) -> Quantity:
        """Seconds of generation avoided.

        Equation: skipped steps times memory time per step.
        """
        return (self.skipped_steps * self.floors.result.memory_time).to("second")

    @property
    def allowance_decode_time(self) -> Quantity:
        """Seconds to generate the full allowance at the memory limit.

        Equation: allowed tokens times memory time per step.
        """
        return (self.output_allowance * self.floors.result.memory_time).to("second")


class TrajectoryResendScenario(BaseScenario):
    """An agent resends old tool replies along with each new request.

    The first prompt travels on every call. Each addition travels on every subsequent call. Compare
    the input totals in ``result`` to see how prefix reuse changes the work even though the
    conversation stays the same.

    Notes
    -----
    Equation: ``TrajectoryResendModel`` computes input and output token counts and prompt time in
    seconds. Resent input = turns times initial prompt plus the sum of all earlier additions across
    calls.

    Assumptions: Each turn appends equal amounts and the reusable prefix stays intact.

    Excludes: Cache eviction.

    References
    ----------
    Implementation reference: ``mlsysim.solvers.TrajectoryResendModel``.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.CodingAgentResend30Turns
    >>> type(case.result).__name__
    'TrajectoryResendResult'
    """

    __module__ = "mlsysim.engine.scenario_types"
    floors: DecodeScenario  # device limits for prompt processing and generation
    first_prompt: int  # tokens in the initial request
    appended: int  # model output plus tool observation added per turn
    output_per_turn: int  # generated tokens per call
    turns: int

    @property
    def result(self):
        """Input and output token counts and prompt time in seconds.

        Equation: resent input = turns times initial prompt plus the sum of all earlier additions
        across calls.
        Calculation: ``mlsysim.solvers.TrajectoryResendModel.solve``.
        """
        from ..solvers import TrajectoryResendModel

        f = self.floors.result
        return TrajectoryResendModel().solve(
            f.compute_time, f.memory_time, self.first_prompt, self.appended, self.output_per_turn, self.turns
        )


class ProbeVsAnswerScenario(BaseScenario):
    """An agent can explain its answer or run a prepared test.

    Generating an explanation ties up the decoder for every word. Use ``result`` to compare that
    time with running the test. The faster option may answer a different question.

    Notes
    -----
    Equation: ``ProbeVsAnswerModel`` computes generation time in seconds, cost in dollars and time
    ratio. Answer time = output tokens times time per decode step.

    Assumptions: The test is ready to run.

    Excludes: Test preparation and evidence quality.

    References
    ----------
    Implementation reference: ``mlsysim.solvers.ProbeVsAnswerModel.solve``.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.ProbeVsGeneratedExplanation
    >>> round(float(case.result.token_time.to('s').magnitude), 3)
    0.021
    """

    __module__ = "mlsysim.engine.scenario_types"
    floors: DecodeScenario  # device limits for prompt processing and generation
    answer_tokens: int
    probe_time: Quantity
    output_price: Quantity  # USD per generated token

    @property
    def result(self):
        """Generation time in seconds, cost in dollars and time ratio.

        Equation: answer time = output tokens times time per decode step.
        """
        from ..solvers import ProbeVsAnswerModel

        return ProbeVsAnswerModel().solve(
            self.floors.result.memory_time, self.answer_tokens, self.probe_time, self.output_price
        )


class AllocationAxesScenario(BaseScenario):
    """An agent writes a long answer, generates parallel answers or revises after checks.

    Each parallel answer costs another prompt but all run together. Revisions wait for checks
    and carry reports forward. Compare costs and times in ``result``. For equal output work,
    match the token totals below.

    Notes
    -----
    Equation: ``AllocationAxesModel`` computes tokens, seconds and dollars for each allocation.
    The long answer uses ``ceiling`` tokens. Multiply ``candidate_tokens`` by ``candidates`` for
    parallel answers or by ``rounds`` for revisions. Price input and output tokens separately.

    Assumptions: Parallel streams can run at the stated rate.

    Excludes: Prompt processing time and quality gains from extra work.

    References
    ----------
    Implementation reference: ``mlsysim.solvers.AllocationAxesModel.solve``.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.OutputCeilingThreeAllocations
    >>> round(float(case.result.token_time.to('s').magnitude), 3)
    0.021
    """

    __module__ = "mlsysim.engine.scenario_types"
    floors: DecodeScenario  # device limits for prompt processing and generation
    prompt: int  # input tokens per call
    ceiling: int  # output tokens for the long answer
    candidates: int  # breadth: concurrent streams, each billed its own prompt
    candidate_tokens: int  # generated tokens per breadth or feedback candidate
    rounds: int  # feedback rounds
    report_tokens: int  # check report appended after each round
    check_time: Quantity  # per feedback check
    input_price: Quantity  # USD per input token
    output_price: Quantity  # USD per generated token
    context_growth: Optional[int] = None  # a grown prompt, to price breadth's premium again

    @property
    def result(self):
        """Tokens, seconds and dollars for each allocation.

        Equation: token cost = input tokens times input price plus output tokens times output price.
        """
        from ..solvers import AllocationAxesModel

        return AllocationAxesModel().solve(
            self.floors.result.memory_time,
            self.prompt,
            self.ceiling,
            self.candidates,
            self.candidate_tokens,
            self.rounds,
            self.report_tokens,
            self.check_time,
            self.input_price,
            self.output_price,
            self.context_growth,
        )


class BestOfNPoolScenario(BaseScenario):
    """An agent tries several answers to the same problem.

    A larger pool helps only when all earlier answers failed. Compare the mixed and pooled estimates
    in ``result``. Repeated attempts on a hard task stay hard even when easy tasks lift the average.

    Notes
    -----
    Equation: ``BestOfNPoolModel`` computes pass probabilities and expected candidates per success.
    Pool success = ``1 - (1 - pass rate)^pool size`` for a single difficulty group.

    Assumptions: Draws are independent within a difficulty group and the groups have equal weight.

    Excludes: Shared mistakes across draws within a group.

    References
    ----------
    Implementation reference: ``mlsysim.solvers.BestOfNPoolModel.solve``.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.IndependentCandidatePools
    >>> round(float(case.result.last_gain), 3)
    0.025
    """

    __module__ = "mlsysim.engine.scenario_types"
    pass_rate: float  # probability a single candidate passes
    pool_sizes: List[int]  # ascending; the last is the pool compared with retry
    easy_pass_rate: float  # half the mixed workload
    hard_pass_rate: float  # the other half

    @property
    def result(self):
        """Pass probabilities and expected candidates per success.

        Equation: pool success = ``1 - (1 - pass rate)^pool size`` for a single difficulty group.
        """
        from ..solvers import BestOfNPoolModel

        return BestOfNPoolModel().solve(self.pass_rate, self.pool_sizes, self.easy_pass_rate, self.hard_pass_rate)


class VerifiedPoolScenario(BaseScenario):
    """An agent returns the first answer that passes an imperfect test.

    The agent pays for the whole pool before selecting in a set order. More candidates reduce
    the chance that none pass. Among returned answers, the error fraction stays the same.
    Compare both probabilities in ``result``.

    Notes
    -----
    Equation: ``VerifiedPoolModel`` computes selection probabilities and generation and incident
    costs in dollars. Precision = valid passes divided by all passes.

    Assumptions: Candidates are independent with the same conditional test errors.

    Excludes: Ranking passing answers by quality.

    References
    ----------
    Implementation reference: ``mlsysim.solvers.VerifiedPoolModel.solve``.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.SparseValidPoolFirstPass
    >>> round(float(case.result.valid_pass), 3)
    0.045
    """

    __module__ = "mlsysim.engine.scenario_types"
    pool_size: int
    valid_rate: float  # v
    false_reject_rate: float  # eps_FR, P(FAIL | valid)
    false_accept_rate: float  # eps_FA, P(PASS | invalid)
    tokens_per_candidate: Quantity
    output_price: Quantity  # USD per generated token
    incident_loss: Quantity  # USD per defective selection

    @property
    def result(self):
        """Selection probabilities and generation and incident costs in dollars.

        Equation: precision = valid passes divided by all passes.
        """
        from ..solvers import VerifiedPoolModel

        return VerifiedPoolModel().solve(
            self.pool_size,
            self.valid_rate,
            self.false_reject_rate,
            self.false_accept_rate,
            self.tokens_per_candidate,
            self.output_price,
            self.incident_loss,
        )


class ArgmaxNoiseScenario(BaseScenario):
    """A scorer ranks answers that are equally good.

    With more draws the winning score tends to rise even though quality stays level. Read ``result``
    for the expected winning noise and the chance that some answer exploits a gap in the test.

    Notes
    -----
    Equation: ``ArgmaxNoiseModel`` computes maximum noise in standard deviations and exploit
    probability. Exploit presence = ``1 - (1 - exploit rate)^pool size``.

    Assumptions: Independent standard normal score errors.

    Excludes: Whether the scorer picks an exploit.

    References
    ----------
    Implementation reference: ``mlsysim.solvers.ArgmaxNoiseModel.solve``.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.ArgmaxScoreNoise
    >>> round(float(case.result.exploit_presence), 3)
    0.274
    """

    __module__ = "mlsysim.engine.scenario_types"
    pool_sizes: List[int]
    small_pool: int
    large_pool: int
    exploit_rate: float  # fraction of single samples that exploit a check gap

    @property
    def result(self):
        """Maximum noise in standard deviations and exploit probability.

        Equation: exploit presence = ``1 - (1 - exploit rate)^pool size``.
        """
        from ..solvers import ArgmaxNoiseModel

        return ArgmaxNoiseModel().solve(self.pool_sizes, self.large_pool, self.exploit_rate)


class ScopedRevisionScenario(BaseScenario):
    """A failed premise forces part of a plan to be rewritten.

    Keeping unaffected steps saves generation. The output share in ``result`` depends on how far the
    error spreads through the plan, even if only one premise failed.

    Notes
    -----
    Equation: ``ScopedRevisionModel`` computes replacement and full plan lengths in tokens. Output
    share = replaced nodes / total nodes.

    Assumptions: Every node costs the same number of tokens.

    Excludes: Work to identify affected nodes.

    References
    ----------
    Implementation reference: ``mlsysim.solvers.ScopedRevisionModel.solve``.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.ScopedPlanRevision
    >>> round(float(case.result.full_output), 3)
    1800.0
    """

    __module__ = "mlsysim.engine.scenario_types"
    total_nodes: int
    replaced_nodes: int
    tokens_per_node: int

    @property
    def result(self):
        """Replacement and full plan lengths in tokens.

        Equation: output share = replaced nodes / total nodes.
        """
        from ..solvers import ScopedRevisionModel

        return ScopedRevisionModel().solve(self.total_nodes, self.replaced_nodes, self.tokens_per_node)


class PrunedSearchTreeScenario(BaseScenario):
    """A search checks each new step before expanding it.

    Rejecting a step also removes every continuation below it. Look at the effective branching
    factor in ``result``. The search can still grow with depth even when most children fail.

    Notes
    -----
    Equation: ``PrunedSearchTreeModel`` computes expected node and leaf counts after pruning.
    Expected surviving children = branching times the chance of passing.

    Assumptions: Every level has the same branching and rejection rate.

    Excludes: Mistaken pruning of good paths.

    References
    ----------
    Implementation reference: ``mlsysim.solvers.PrunedSearchTreeModel.solve``.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.StepCheckedSearchTree
    >>> round(float(case.result.effective_branching), 3)
    1.6
    """

    __module__ = "mlsysim.engine.scenario_types"
    branching: int  # children per expanded node
    rejection_rate: float
    depth: int  # number of expansion steps
    wide_branching: Optional[int] = None  # an unpruned tree to size by its leaves
    wide_depth: Optional[int] = None

    @property
    def result(self):
        """Expected node and leaf counts after pruning.

        Equation: expected surviving children = branching times the chance of passing.
        """
        from ..solvers import PrunedSearchTreeModel

        return PrunedSearchTreeModel().solve(
            self.branching, self.rejection_rate, self.depth, self.wide_branching, self.wide_depth
        )


class SearchAccountsScenario(BaseScenario):
    """A search generates whole answers or keeps only promising prefixes.

    A beam keeps a limited set of prefixes and extends each in several directions. Scoring longer
    prefixes can consume the tokens saved by pruning. Compare generation, scoring and test work in
    ``result``.

    Notes
    -----
    Equation: ``SearchAccountsModel`` computes tokens, elapsed seconds and charges in dollars for
    both searches. Generated tokens = sum of generated segments across frontiers times segment
    length.

    Assumptions: Streams and tests run in groups limited by their slots.

    Excludes: Prediction of which search finds a better answer.

    References
    ----------
    Implementation reference: ``mlsysim.solvers.SearchAccountsModel.solve``.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.FlatVsBeamSearch
    >>> round(float(case.result.token_time.to('s').magnitude), 3)
    0.021
    """

    __module__ = "mlsysim.engine.scenario_types"
    floors: DecodeScenario  # device limits for prompt processing and generation
    segments: int  # candidate length in equal segments
    segment_tokens: int
    prompt_tokens: int
    flat_candidates: int
    beam_width: int  # prefixes kept per stage
    extensions: int  # extensions per retained prefix
    generation_slots: int  # concurrent streams at an unchanged rate
    test_slots: int  # concurrent final tests
    score_time: Quantity  # per full-prefix score
    test_time: Quantity  # per final test
    input_price: Quantity  # USD per input token
    output_price: Quantity  # USD per generated token
    scorer_price: Quantity  # per scorer input token

    @property
    def result(self):
        """Tokens, elapsed seconds and charges in dollars for both searches.

        Equation: generated tokens = sum of generated segments across frontiers times segment
        length.
        """
        from ..solvers import SearchAccountsModel

        return SearchAccountsModel().solve(
            self.floors.result.memory_time,
            self.segments,
            self.segment_tokens,
            self.prompt_tokens,
            self.flat_candidates,
            self.beam_width,
            self.extensions,
            self.generation_slots,
            self.test_slots,
            self.score_time,
            self.test_time,
            self.input_price,
            self.output_price,
            self.scorer_price,
        )


class DeadlinePolicyScenario(BaseScenario):
    """A repair must pass its tests before a deadline.

    Parallel attempts need capacity to generate and check every answer at once. A revision
    can use the failure report but must wait for it. Read ``result`` for rounds and costs.
    Check token, test and concurrency limits separately. The solver ignores those fields.

    Notes
    -----
    Equation: ``DeadlinePolicyModel`` computes round counts, pass probabilities and dollar costs.
    Each serial round consumes generation time plus a check before another can start.

    Assumptions: After an initial failure, the policy allows at most one revision. Its pass
    rate is conditional on that failure.

    Excludes: Prompt processing time and variable test duration.

    References
    ----------
    Implementation reference: ``mlsysim.solvers.DeadlinePolicyModel.solve``.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.DeadlineBoundRepairPolicies
    >>> round(float(case.result.token_time.to('s').magnitude), 3)
    0.021
    """

    __module__ = "mlsysim.engine.scenario_types"
    floors: DecodeScenario  # device limits for prompt processing and generation
    prompt: int  # input tokens per call
    output: int  # generated tokens per candidate
    diagnostic: int  # failure-report tokens fed to a revision
    breadth: int  # parallel candidates
    max_rounds: int  # requested feedback rounds, before the deadline
    deadline: Quantity  # elapsed time limit
    check_time: Quantity
    initial_pass: float  # first attempt success probability
    revision_pass: float  # conditional, after a failed first candidate
    input_price: Quantity  # USD per input token
    output_price: Quantity  # USD per generated token
    input_ceiling: Optional[int] = None  # input tokens per decision for comparison
    output_ceiling: Optional[int] = None  # generated tokens per decision
    check_ceiling: Optional[int] = None  # checks per decision
    concurrency: Optional[int] = None  # generator and check capacity

    @property
    def result(self):
        """Round counts, pass probabilities and dollar costs.

        Equation: each serial round consumes generation time plus a check before another can start.
        """
        from ..solvers import DeadlinePolicyModel

        return DeadlinePolicyModel().solve(
            self.floors.result.memory_time,
            self.prompt,
            self.output,
            self.diagnostic,
            self.breadth,
            self.max_rounds,
            self.deadline,
            self.check_time,
            self.initial_pass,
            self.revision_pass,
            self.input_price,
            self.output_price,
        )


class ContextBudgetScenario(BaseScenario):
    """An agent needs room for evidence after loading its tools and instructions.

    Appending every observation eventually crowds out the reply. Compare the first overflow in
    ``result`` with the space a selected excerpt or a digest needs. Tool descriptions occupy space
    even on turns that never use them.

    Notes
    -----
    Equation: ``ContextBudgetModel`` computes evidence allowance in tokens and turns before
    overflow. Observation budget = window less reply reserve, system text, tools and state.

    Assumptions: Each raw observation has the same size.

    Excludes: Evidence lost during selection.

    References
    ----------
    Implementation reference: ``mlsysim.solvers.ContextBudgetModel.solve``.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.RepairContextBudget
    >>> round(float(case.result.input_limit), 3)
    120000.0
    """

    __module__ = "mlsysim.engine.scenario_types"
    window: int  # context capacity in tokens
    output_reserve: int  # tokens held for the reply
    system_tokens: int
    tool_tokens: int
    state_tokens: int
    observation_per_turn: int  # tool result appended per turn
    selected_observation: int  # observations a selecting policy keeps on every call
    turns: int
    digest_tokens: int  # a compacted per-turn result

    @property
    def result(self):
        """Evidence allowance in tokens and turns before overflow.

        Equation: observation budget = window less reply reserve, system text, tools and state.
        """
        from ..solvers import ContextBudgetModel

        return ContextBudgetModel().solve(
            self.window,
            self.output_reserve,
            self.system_tokens,
            self.tool_tokens,
            self.state_tokens,
            self.observation_per_turn,
            self.selected_observation,
            self.turns,
            self.digest_tokens,
        )


class AttentionDilutionScenario(BaseScenario):
    """An attention head must find one relevant token in a long prompt.

    Compare ``short_weight`` and ``long_weight`` in ``result``. Many weak matches can outweigh
    a strong one. To test close matches too, supply ``unrelated_keys``, ``lookalike_keys``
    and ``lookalike_logit``. The example leaves these unset.

    Notes
    -----
    Equation: ``AttentionDilutionModel`` computes fraction of attention assigned to the target.
    Target weight = exp(target score) / sum of exp(score) over all keys.

    Assumptions: Scores stay unchanged as keys are added.

    Excludes: Other heads and downstream answer quality.

    References
    ----------
    Implementation reference: ``mlsysim.solvers.AttentionDilutionModel.solve``.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.ToyHeadAttentionDilution
    >>> round(float(case.result.short_weight), 3)
    0.968
    """

    __module__ = "mlsysim.engine.scenario_types"
    target_logit: float
    background_logit: float
    short_keys: int  # total keys, target included
    long_keys: int
    unrelated_keys: Optional[int] = None  # competitors at the background logit
    lookalike_keys: Optional[int] = None  # competitors that share the evidence's identifiers
    lookalike_logit: Optional[float] = None

    @property
    def result(self):
        """Fraction of attention assigned to the target.

        Equation: target weight = exp(target score) / sum of exp(score) over all keys.
        """
        from ..solvers import AttentionDilutionModel

        return AttentionDilutionModel().solve(
            self.target_logit,
            self.background_logit,
            self.short_keys,
            self.long_keys,
            self.unrelated_keys,
            self.lookalike_keys,
            self.lookalike_logit,
        )


class PrefixLayoutBillScenario(BaseScenario):
    """A service can put changing text before or after a reusable prompt.

    A change near the front breaks reuse for everything that follows. Compare the bills in
    ``result``. Moving stable text first can cut charges without shortening a single request.

    Notes
    -----
    Equation: ``PrefixLayoutBillModel`` computes cached token counts and input charges in dollars.
    Bill = full price times (fresh tokens + discounted fraction times reused tokens).

    Assumptions: Every call starts with the same root. Rewriting the next section (the trunk)
    preserves the cached root. The final section (the leaf) changes on each call.

    Excludes: Eviction between calls.

    References
    ----------
    Implementation reference: ``mlsysim.solvers.PrefixLayoutBillModel.solve``.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.RepairPrefixLayoutBill
    >>> round(float(case.result.request_tokens), 3)
    47000.0
    """

    __module__ = "mlsysim.engine.scenario_types"
    turns: int
    root_tokens: int  # stable text shared across requests
    trunk_tokens: int  # text reusable until the next rewrite
    leaf_tokens: int  # text unique to this request
    trunk_rewrites: int  # calls after the first that rewrite the trunk
    input_price: Quantity  # USD per uncached input token
    cached_fraction: float  # reused tokens billed at this fraction of the price

    @property
    def result(self):
        """Cached token counts and input charges in dollars.

        Equation: bill = full price times (fresh tokens + discounted fraction times reused tokens).
        """
        from ..solvers import PrefixLayoutBillModel

        return PrefixLayoutBillModel().solve(
            self.turns,
            self.root_tokens,
            self.trunk_tokens,
            self.leaf_tokens,
            self.trunk_rewrites,
            self.input_price,
            self.cached_fraction,
        )


class CompactionCadenceScenario(BaseScenario):
    """An agent shortens its history whenever a turn crosses a trigger.

    Keeping more history after each pass leaves less room before the next one. Inspect ``result``
    for the actual trigger length. A whole turn can push the request past the threshold and into the
    reply reserve.

    Notes
    -----
    Equation: ``CompactionCadenceModel`` computes turns per cycle, pass count and prompt lengths in
    tokens. Turns per cycle = gap from target to trigger divided by turn size, rounded up.

    Assumptions: Each pass resets the prompt to the target.

    Excludes: Summary quality and time to compact.

    References
    ----------
    Implementation reference: ``mlsysim.solvers.CompactionCadenceModel.solve``.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.RepairCompactionWatermarks
    >>> round(float(case.result.input_limit), 3)
    120000.0
    """

    __module__ = "mlsysim.engine.scenario_types"
    window: int  # context capacity in tokens
    output_reserve: int  # tokens held for the reply
    target: int  # request length a pass resets to
    trigger: int  # request length that fires a pass
    tokens_per_turn: int
    turns: int
    alternate_target: Optional[int] = None  # a narrower gap to compare

    @property
    def result(self):
        """Turns per cycle, pass count and prompt lengths in tokens.

        Equation: turns per cycle = gap from target to trigger divided by turn size, rounded up.
        """
        from ..solvers import CompactionCadenceModel

        return CompactionCadenceModel().solve(
            self.window,
            self.output_reserve,
            self.target,
            self.trigger,
            self.tokens_per_turn,
            self.turns,
            self.alternate_target,
        )


class ContextInvalidationScenario(BaseScenario):
    """A cached prompt contains an excerpt that is out of date.

    Deleting the excerpt shortens the prompt but changes the suffix that follows it. Compare fresh
    token counts in ``result``. Appending a correction can preserve more cached work while keeping
    the stale text visible.

    Notes
    -----
    Equation: ``ContextInvalidationModel`` computes total and newly processed tokens for each edit.
    Fresh suffix = edited request length less the unchanged cached prefix.

    Assumptions: The old request remains reusable through the first change.

    Excludes: Whether the model obeys the correction.

    References
    ----------
    Implementation reference: ``mlsysim.solvers.ContextInvalidationModel.solve``.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.SupersededExcerptInvalidation
    >>> round(float(case.result.removed_total), 3)
    46150.0
    """

    __module__ = "mlsysim.engine.scenario_types"
    request_tokens: int
    prefix_tokens: int  # reused prefix before the excerpt
    superseded_tokens: int
    marker_tokens: int  # in-place replacement marker
    notice_tokens: int  # appended notice, with its framing

    @property
    def result(self):
        """Total and newly processed tokens for each edit.

        Equation: fresh suffix = edited request length less the unchanged cached prefix.
        """
        from ..solvers import ContextInvalidationModel

        return ContextInvalidationModel().solve(
            self.request_tokens, self.prefix_tokens, self.superseded_tokens, self.marker_tokens, self.notice_tokens
        )


class ProtectedFieldCheckScenario(BaseScenario):
    """An agent must preserve constraints as it summarizes its history.

    Each pass risks losing each constraint. A host check costs money every round but can prevent a
    wasted attempt. Compare cost per accepted task in ``result`` with and without repair.

    Notes
    -----
    Equation: ``ProtectedFieldCheckModel`` computes survival probabilities and dollars per
    acceptance. Survival = ``(1 - unrepaired loss probability)^(constraints * rounds)``.

    Assumptions: Losses are independent and detected losses are repaired.

    Excludes: Partial credit for a damaged set.

    References
    ----------
    Implementation reference: ``mlsysim.solvers.ProtectedFieldCheckModel.solve``.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.ProtectedFieldCheckPayback
    >>> round(float(case.result.exposures), 3)
    36.0
    """

    __module__ = "mlsysim.engine.scenario_types"
    constraints: int
    loss_per_round: float  # probability of losing one constraint in a pass
    rounds: int
    acceptance_if_intact: float
    attempt_cost: Quantity  # USD
    detection: float  # share of losses the check detects and repairs
    check_cost_per_round: Quantity  # USD
    survival_floor: float  # survival level whose first crossing is reported
    target_survival: Optional[float] = None  # survival to hold without a check

    @property
    def result(self):
        """Survival probabilities and dollars per acceptance.

        Equation: survival = ``(1 - unrepaired loss probability)^(constraints * rounds)``.
        """
        from ..solvers import ProtectedFieldCheckModel

        return ProtectedFieldCheckModel().solve(
            self.constraints,
            self.loss_per_round,
            self.rounds,
            self.acceptance_if_intact,
            self.attempt_cost,
            self.detection,
            self.check_cost_per_round,
            self.survival_floor,
            self.target_survival,
        )


class RetrievalPayloadScenario(BaseScenario):
    """A retrieval call must return whole records inside a prompt.

    Every record carries its source as well as its text. Check the count in ``result`` before
    packing the response. Ignoring metadata can produce a request that exceeds the window.

    Notes
    -----
    Equation: ``RetrievalPayloadModel`` computes record count and remaining tokens. Records =
    ``floor((allowance - envelope) / (body + metadata))`` in token units.

    Assumptions: Records have equal length and share one envelope.

    Excludes: Partial records.

    References
    ----------
    Implementation reference: ``mlsysim.solvers.RetrievalPayloadModel.solve`` documents
    the composed equation and its sources.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> scenario = Scenarios.RetrievalRecordsInAllowance
    >>> scenario.result.allowance
    6144
    """

    __module__ = "mlsysim.engine.scenario_types"
    window: int  # context capacity in tokens
    output_reserve: int  # tokens held for the reply
    other_input: int  # system prompt, tool schemas, history
    envelope: int  # response envelope, paid once
    body: int  # body tokens per record
    metadata: int  # provenance tokens per record
    metadata_scale: Optional[int] = None  # a metadata multiple to compare

    @property
    def result(self):
        """Record count and remaining tokens.

        Equation: records = ``floor((allowance - envelope) / (body + metadata))`` in token units.
        """
        from ..solvers import RetrievalPayloadModel

        return RetrievalPayloadModel().solve(
            self.window,
            self.output_reserve,
            self.other_input,
            self.envelope,
            self.body,
            self.metadata,
            self.metadata_scale,
        )


class Bm25PairScenario(BaseScenario):
    """A search term appears in a short file and a long one.

    BM25 gives diminishing credit for repeated matches. Compare the scores in ``result``. Length
    normalization can favor the shorter file even when the longer one has more hits.

    Notes
    -----
    Equation: ``Bm25PairModel`` scores f matches as ``IDF * f * (k1 + 1) / (f + K)``.
    For n matching documents out of N, rarity is ``IDF = ln((N + 1) / (n + 0.5))``.
    The length penalty is ``K = k1 * (1 - b + b * length / average_length)``.
    Each extra match helps less because f also increases the denominator.

    Assumptions: Both files use the same corpus statistics and tokenizer.

    Excludes: Other terms and phrase order.

    References
    ----------
    Implementation reference: ``mlsysim.solvers.Bm25PairModel.solve`` documents
    the composed equation and its sources.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> scenario = Scenarios.Bm25ShortAgainstLongFile
    >>> round(scenario.result.idf, 6)
    9.808187
    """

    __module__ = "mlsysim.engine.scenario_types"
    documents: int
    matching_documents: int
    average_length: float  # analyzer terms
    short_length: float  # terms in the shorter document
    short_frequency: float  # query term occurrences in the shorter document
    long_length: float  # terms in the longer document
    long_frequency: float  # query term occurrences in the longer document
    k1: float  # term frequency saturation parameter
    b: float  # strength of length normalization

    @property
    def result(self):
        """Unitless BM25 scores and length normalizers.

        Equation: score = ``IDF * f * (k1 + 1) / (f + length normalizer)``, where f counts matches
        and IDF measures term rarity across documents.
        """
        from ..solvers import Bm25PairModel

        return Bm25PairModel().solve(
            self.documents,
            self.matching_documents,
            self.average_length,
            self.short_length,
            self.short_frequency,
            self.long_length,
            self.long_frequency,
            self.k1,
            self.b,
        )


class ExactScanScenario(BaseScenario):
    """A host compares a query with every eligible vector.

    Every comparison requires reading the vector. Compare memory and arithmetic times in ``result``.
    Restricting the search before scanning saves those reads even when the query stays the same
    size.

    Notes
    -----
    Equation: ``ExactScanFloorModel`` computes bytes read and per-scan bounds in milliseconds.
    Stream time = vector count times dimensions times bytes per value divided by bandwidth.

    Assumptions: Vectors stream at the host bandwidth.

    Excludes: Filter construction and result sorting.

    References
    ----------
    Implementation reference: ``mlsysim.solvers.ExactScanFloorModel.solve`` documents
    the composed equation and its sources.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> scenario = Scenarios.ExactScanTenMillionVectors
    >>> round((scenario.result.footprint).to('B').magnitude, 6)
    15360000000
    """

    __module__ = "mlsysim.engine.scenario_types"
    host: HardwareNode
    vectors: int
    dimension: int  # coordinates per vector
    bytes_per_value: Quantity
    searches: Optional[int] = None  # searches in one trajectory
    filtered_vectors: Optional[int] = None  # eligible set after a scope filter
    budget: Optional[Quantity] = None  # per-search latency budget

    @property
    def result(self):
        """Bytes read and per-scan bounds in milliseconds.

        Equation: stream time = vector count times dimensions times bytes per value divided by
        bandwidth.
        """
        from ..solvers import ExactScanFloorModel

        return ExactScanFloorModel().solve(
            self.host,
            self.vectors,
            self.dimension,
            self.bytes_per_value,
            self.searches,
            self.filtered_vectors,
            self.budget,
        )


class AnnFootprintScenario(BaseScenario):
    """A vector index can store graph links or compact codes.

    Graph links add bytes to the original vectors. Product quantization replaces each group of
    coordinates with a code. Compare resident bytes in ``result`` and account separately for the
    lookup table used during a query.

    Notes
    -----
    Equation: ``AnnFootprintModel`` computes vector, link and code sizes in bytes and lookup table
    size in KB. Code storage = vectors times groups per vector times bytes per code.

    Assumptions: Each node has the same link count.

    Excludes: Recall loss and index construction.

    References
    ----------
    Implementation reference: ``mlsysim.solvers.AnnFootprintModel.solve`` documents
    the composed equation and its sources.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> scenario = Scenarios.AnnIndexesTenMillionVectors
    >>> round((scenario.result.raw).to('B').magnitude, 6)
    15360000000
    """

    __module__ = "mlsysim.engine.scenario_types"
    vectors: int
    dimension: int  # coordinates per vector
    bytes_per_value: Quantity
    links_per_node: int
    link_bytes: Quantity
    subvectors: int
    centroids: int  # codebook entries per subvector
    code_bytes: Quantity
    table_entry_bytes: Quantity

    @property
    def result(self):
        """Vector, link and code sizes in bytes and lookup table size in KB.

        Equation: code storage = vectors times groups per vector times bytes per code.
        """
        from ..solvers import AnnFootprintModel

        return AnnFootprintModel().solve(
            self.vectors,
            self.dimension,
            self.bytes_per_value,
            self.links_per_node,
            self.link_bytes,
            self.subvectors,
            self.centroids,
            self.code_bytes,
            self.table_entry_bytes,
        )


class GraphNeighborhoodScenario(BaseScenario):
    """An agent follows links from a seed and packs the neighbors into a prompt.

    Each extra hop multiplies the size of the next layer. Compare the required tokens with the
    allowance in ``result``. The outer layer alone can exceed the entire budget.

    Notes
    -----
    Equation: ``GraphNeighborhoodModel`` computes node counts and serialized lengths in tokens.
    Starting at depth zero, layer d adds ``children ** d`` nodes. Sum all layers through d,
    then multiply by ``node_tokens`` and add ``envelope_tokens`` once.

    Assumptions: Each child is new and costs the same number of tokens.

    Excludes: Cycles and shared descendants.

    References
    ----------
    Implementation reference: ``mlsysim.solvers.GraphNeighborhoodModel.solve`` documents
    the composed equation and its sources.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> scenario = Scenarios.TypedTraversalDepthThree
    >>> scenario.result.allowance
    6144
    """

    __module__ = "mlsysim.engine.scenario_types"
    window: int  # context capacity in tokens
    output_reserve: int  # tokens held for the reply
    other_input: int  # tokens already committed to the prompt
    children: int  # new nodes per parent
    depth: int  # the seed is depth zero
    node_tokens: int  # serialized tokens per node, provenance included
    envelope_tokens: int  # edges and envelope, paid once

    @property
    def result(self):
        """Cumulative node counts and prompt lengths in tokens through each depth.

        Equation: prompt length = envelope tokens + total nodes times tokens per node.
        """
        from ..solvers import GraphNeighborhoodModel

        return GraphNeighborhoodModel().solve(
            self.window,
            self.output_reserve,
            self.other_input,
            self.children,
            self.depth,
            self.node_tokens,
            self.envelope_tokens,
        )


class IndexMaintenanceScenario(BaseScenario):
    """A file edit makes search results stale.

    Rebuilding immediately delays the writer. Marking old entries as unavailable shifts work to
    every query. Compare the times in ``result`` before choosing where to pay.

    Notes
    -----
    Equation: ``IndexMaintenanceModel`` computes update times in milliseconds or seconds and query
    checks in microseconds. Local embedding time = number of batches times time per batch, counting
    a partial batch in full.

    Assumptions: Each file yields equal chunks and each candidate needs an exclusion check.

    Excludes: Background rebuild contention.

    References
    ----------
    Implementation reference: ``mlsysim.solvers.IndexMaintenanceModel.solve`` documents
    the composed equation and its sources.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> scenario = Scenarios.RepairEditIndexMaintenance
    >>> scenario.result.chunks
    16
    """

    __module__ = "mlsysim.engine.scenario_types"
    files: int
    chunks_per_file: int
    parse_time: Quantity  # per file
    postings_time: Quantity  # per chunk
    local_batch_time: Quantity  # one local embedding batch
    batch: int  # chunks per embedding batch
    remote_request_time: Quantity  # one remote embedding request
    exclusion_write_time: Quantity  # per exclusion entry
    candidates: int  # candidates checked per query
    exclusion_check_time: Quantity  # per candidate

    @property
    def result(self):
        """Update times in milliseconds or seconds and query checks in microseconds.

        Equation: local embedding time = number of batches times time per batch, counting a partial
        batch in full.
        """
        from ..solvers import IndexMaintenanceModel

        return IndexMaintenanceModel().solve(
            self.files,
            self.chunks_per_file,
            self.parse_time,
            self.postings_time,
            self.local_batch_time,
            self.batch,
            self.remote_request_time,
            self.exclusion_write_time,
            self.candidates,
            self.exclusion_check_time,
        )


class StorageAmplificationScenario(BaseScenario):
    """A search service adds links or dense vectors to a word index.

    Both designs pay for lists of term occurrences. Vectors also need space per passage and time to
    regenerate after edits. Compare auxiliary bytes and rebuild times in ``result`` against the raw
    files.

    Notes
    -----
    Equation: ``StorageAmplificationModel`` computes storage in bytes and reindexing time in
    milliseconds. Extra storage = postings plus either graph edges or vectors and their links.

    Assumptions: Files have uniform size and update rates stay constant.

    Excludes: Replication and temporary build space.

    References
    ----------
    Implementation reference: ``mlsysim.solvers.StorageAmplificationModel.solve`` documents
    the composed equation and its sources.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> scenario = Scenarios.LexicalGraphAgainstDenseStore
    >>> round((scenario.result.raw).to('B').magnitude, 6)
    40000000
    """

    __module__ = "mlsysim.engine.scenario_types"
    files: int
    tokens_per_file: int
    bytes_per_file: Quantity
    postings_per_token: Quantity  # bytes of postings per token
    edges_per_file: int
    edge_bytes: Quantity
    passage_tokens: int  # tokens per dense chunk
    dimension: int  # coordinates per vector
    bytes_per_value: Quantity
    links_per_node: int
    link_bytes: Quantity
    edited_files: int
    lexical_rate: float  # files per second
    parse_rate: float  # files per second
    embed_rate: float  # chunks per second

    @property
    def result(self):
        """Storage in bytes and reindexing time in milliseconds.

        Equation: extra storage = postings plus either graph edges or vectors and their links.
        """
        from ..solvers import StorageAmplificationModel

        return StorageAmplificationModel().solve(
            self.files,
            self.tokens_per_file,
            self.bytes_per_file,
            self.postings_per_token,
            self.edges_per_file,
            self.edge_bytes,
            self.passage_tokens,
            self.dimension,
            self.bytes_per_value,
            self.links_per_node,
            self.link_bytes,
            self.edited_files,
            self.lexical_rate,
            self.parse_rate,
            self.embed_rate,
        )


class BlindRetryScenario(BaseScenario):
    """A worker times out after asking a tool to change state.

    The request may have vanished or the change may have succeeded and only the reply vanished. A
    retry can apply the change twice. Compare the duplicate count in ``result`` with the number of
    status checks needed to resolve every timeout.

    Notes
    -----
    Equation: ``BlindRetryModel`` computes timeout and duplicate probabilities and daily counts.
    Duplicate probability = probability the first request arrives, its reply is lost and the retry
    arrives.

    Assumptions: Losses are independent and every timeout triggers one retry.

    Excludes: Duplicate suppression by the tool.

    References
    ----------
    Implementation reference: ``mlsysim.solvers.BlindRetryModel.solve`` documents
    the composed equation and its sources.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> scenario = Scenarios.BlindRetryTwoPercentLoss
    >>> scenario.calls
    200000
    """

    __module__ = "mlsysim.engine.scenario_types"
    request_loss: float  # probability a request is lost
    reply_loss: float  # probability a reply is lost
    workers: int
    calls_per_worker: int  # mutating calls per worker per day
    # What a duplicated change and a read-only
    # status lookup cost, to price blind retry against settlement by status.
    duplicate_cost: Optional[Quantity] = None  # USD per duplicated change
    status_lookup_cost: Optional[Quantity] = None  # USD per status query

    @property
    def calls(self) -> int:
        """Original change requests per day.

        Equation: workers times daily calls per worker.
        """
        return self.workers * self.calls_per_worker

    @property
    def result(self):
        """Timeout and duplicate probabilities and daily counts.

        Equation: duplicate probability = probability the first request arrives, its reply is lost
        and the retry arrives.
        """
        from ..solvers import BlindRetryModel

        return BlindRetryModel().solve(self.request_loss, self.reply_loss, self.calls)

    @property
    def lost_request_share(self) -> float:
        """Fraction of timeouts due to request loss, defined only if timeouts are possible.

        Equation: request loss probability / timeout probability.
        """
        return self.request_loss / self.result.timeout_probability

    @property
    def unapplied_closures(self) -> float:
        """Expected changes per day left undone if every timeout is treated as success.

        Equation: daily calls times request loss probability.
        """
        return self.calls * self.request_loss

    @property
    def duplicate_cost_per_day(self) -> Quantity:
        """Expected daily cost of duplicate changes in dollars.

        Equation: expected duplicates times the required price per change, ``duplicate_cost``.
        """
        return (self.result.duplicates * self.duplicate_cost).to("USD")

    @property
    def lookup_cost_per_day(self) -> Quantity:
        """Daily cost in dollars of checking every timeout.

        Equation: expected timeouts times the required lookup price, ``status_lookup_cost``.
        """
        return (self.result.timeouts * self.status_lookup_cost).to("USD")


class ObservationCarryScenario(BaseScenario):
    """A tool returns a log much larger than a prompt.

    The agent extracts a short view, then carries it on later calls. Read ``result`` for the
    cumulative cost. Even a cached excerpt can incur another charge on each call.

    Notes
    -----
    Equation: ``ObservationCarryModel`` computes raw window count, carried tokens and cost in
    dollars. Carried tokens = excerpt length times later calls.

    Assumptions: The byte to token ratio is constant and the same excerpt travels each time.

    Excludes: Extraction cost and omitted evidence.

    References
    ----------
    Implementation reference: ``mlsysim.solvers.ObservationCarryModel.solve`` documents
    the composed equation and its sources.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> scenario = Scenarios.TwentyFourMegabyteLogObservation
    >>> round((scenario.result.raw_tokens).to('token').magnitude, 6)
    8000000.0
    """

    __module__ = "mlsysim.engine.scenario_types"
    raw_bytes: Quantity
    bytes_per_token: Quantity  # assumed serialization ratio, byte/token
    window: int  # context window, tokens
    shaped_tokens: int  # staged observation, tokens
    carry_calls: int  # later calls that carry it
    input_price: Quantity  # USD per uncached input token
    cached_fraction: float  # cached input billed at this share of the price

    @property
    def result(self):
        """Raw window count, carried tokens and cost in dollars.

        Equation: carried tokens = excerpt length times later calls.
        """
        from ..solvers import ObservationCarryModel

        return ObservationCarryModel().solve(
            self.raw_bytes,
            self.bytes_per_token,
            self.window,
            self.shaped_tokens,
            self.carry_calls,
            self.input_price,
            self.cached_fraction,
        )


class ModelPollingScenario(BaseScenario):
    """A model polls a running job at regular intervals.

    Longer intervals reduce the bill but delay discovery of completion. Compare worst delay with
    cost in ``result``. Each poll also pays for the context needed to ask again.

    Notes
    -----
    Equation: ``ModelPollingModel`` computes poll count, token charges in dollars and detection
    delay in seconds. Incremental status-query calls = job duration divided by the interval,
    rounded up (including the final status query that observes completion).

    Assumptions: All model-directed status queries avoided by runtime detection count and each
    uses the same prompt and output lengths.

    Excludes: Jitter, job notifications, and the shared dispatch and post-completion decision
    calls.

    References
    ----------
    Implementation reference: ``mlsysim.solvers.ModelPollingModel.solve`` documents
    the composed equation and its sources.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> scenario = Scenarios.ModelPollingEveryFiveSeconds
    >>> scenario.result.polls
    60
    """

    __module__ = "mlsysim.engine.scenario_types"
    job_duration: Quantity
    poll_interval: Quantity
    context_tokens: int  # selected input per status call
    output_tokens: int  # generated tokens per status call
    cache_hit: float  # share of input billed as cached
    input_price: Quantity  # USD per uncached input token
    cached_fraction: float  # cached input billed at this share of the price
    output_price: Quantity  # USD per output token

    @property
    def result(self):
        """Poll count, token charges in dollars and detection delay in seconds.

        Equation: incremental status-query calls = job duration divided by the interval, rounded
        up.
        """
        from ..solvers import ModelPollingModel

        return ModelPollingModel().solve(
            self.job_duration,
            self.poll_interval,
            self.context_tokens,
            self.output_tokens,
            self.cache_hit,
            self.input_price,
            self.cached_fraction,
            self.output_price,
        )


class ToolCatalogSelectionScenario(BaseScenario):
    """An agent loads descriptions for all tools or selects a subset.

    Selection consumes prompt space of its own. Use ``result`` to see how many unused descriptions
    must disappear before the prompt shrinks. A small catalog may fit more cheaply in full.

    Notes
    -----
    Equation: ``ToolCatalogSelectionModel`` computes prompt lengths and savings in tokens. Selected
    length = selected tools times tokens per description plus selection overhead.

    Assumptions: Descriptions have equal size.

    Excludes: Cost of leaving out a needed tool.

    References
    ----------
    Implementation reference: ``mlsysim.solvers.ToolCatalogSelectionModel.solve`` documents
    the composed equation and its sources.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> scenario = Scenarios.FiftyToolCatalogSixSelected
    >>> scenario.result.full_tokens
    15000
    """

    __module__ = "mlsysim.engine.scenario_types"
    registered: int  # tools registered
    selected: int  # tools staged by selection
    descriptor_tokens: int  # per descriptor, final serialization
    selection_overhead: int  # selection interface and metadata, tokens

    @property
    def result(self):
        """Prompt lengths and savings in tokens.

        Equation: selected length = selected tools times tokens per description plus selection
        overhead.
        """
        from ..solvers import ToolCatalogSelectionModel

        return ToolCatalogSelectionModel().solve(
            self.registered, self.selected, self.descriptor_tokens, self.selection_overhead
        )


class ToolkitGranularityScenario(BaseScenario):
    """An agent can use specialized tools or a single shell.

    The shell saves description tokens on each call. Compare cost per accepted task in ``result``. A
    small increase in unwanted changes can consume the savings.

    Notes
    -----
    Equation: ``ToolkitGranularityModel`` computes descriptor savings in tokens and cost per
    acceptance in dollars. Expected cost per acceptance = (attempt cost + chance of unwanted change
    times loss) / acceptance rate.

    Assumptions: The shell saves descriptor charges and both designs face the same loss per change.

    Excludes: Differences in severity between incidents.

    References
    ----------
    Implementation reference: ``mlsysim.solvers.ToolkitGranularityModel.solve`` documents
    the composed equation and its sources.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> scenario = Scenarios.ShellAgainstTwelveStructuredTools
    >>> scenario.result.structured_descriptor_tokens
    4200
    """

    __module__ = "mlsysim.engine.scenario_types"
    tools: int  # structured tools
    tool_tokens: int  # per structured descriptor
    shell_tokens: int  # the one shell descriptor
    calls: int  # model calls per trajectory
    input_price: Quantity  # USD per uncached input token
    structured_attempt: Quantity  # USD per structured attempt
    structured_acceptance: float
    structured_change: float  # probability of an unconfined change
    shell_acceptance: float
    shell_change: float
    change_cost: Quantity  # USD to detect and repair one unconfined change

    @property
    def result(self):
        """Descriptor savings in tokens and cost per acceptance in dollars.

        Equation: expected cost per acceptance = (attempt cost + chance of unwanted change times
        loss) / acceptance rate.
        """
        from ..solvers import ToolkitGranularityModel

        return ToolkitGranularityModel().solve(
            self.tools,
            self.tool_tokens,
            self.shell_tokens,
            self.calls,
            self.input_price,
            self.structured_attempt,
            self.structured_acceptance,
            self.structured_change,
            self.shell_acceptance,
            self.shell_change,
            self.change_cost,
        )


class SyscallTaxScenario(BaseScenario):
    """A program makes many system calls inside an isolated environment.

    Some calls pass through a filter while others require a switch to an emulator. Compare total
    times in ``result``. Even a short extra step repeats on every call.

    Notes
    -----
    Equation: ``SyscallTaxModel`` computes microseconds per call and total seconds for each
    isolation method. Total overhead = call count times the sum of delays on that path.

    Assumptions: Each call takes the same path within an environment.

    Excludes: Useful application work.

    References
    ----------
    Implementation reference: ``mlsysim.solvers.SyscallTaxModel.solve`` documents
    the composed equation and its sources.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> scenario = Scenarios.SyscallTaxPerMillionCalls
    >>> round((scenario.result.container_call).to('μs').magnitude, 6)
    0.15
    """

    __module__ = "mlsysim.engine.scenario_types"
    calls: int
    trap: Quantity  # trap into a kernel
    filter: Quantity  # in-kernel filter (shared-kernel container)
    emulate: Quantity  # user-space kernel emulation
    switch: Quantity  # switch to the emulator

    @property
    def result(self):
        """Microseconds per call and total seconds for each isolation method.

        Equation: total overhead = call count times the sum of delays on that path.
        """
        from ..solvers import SyscallTaxModel

        return SyscallTaxModel().solve(self.calls, self.trap, self.filter, self.emulate, self.switch)


class EnvelopeAmortizationScenario(BaseScenario):
    """A sequence of short jobs can share one execution environment.

    Starting fresh isolates jobs but repeats setup. Read ``result`` for the speedup from reuse.
    Setup takes the largest share when the job itself is short.

    Notes
    -----
    Equation: ``EnvelopeAmortizationModel`` computes setup and execution times in milliseconds and
    speedup ratio. Time saved = setup duration times the number of starts after the first.

    Assumptions: Jobs run in sequence and can reuse the environment.

    Excludes: Cleanup between jobs.

    References
    ----------
    Implementation reference: ``mlsysim.solvers.EnvelopeAmortizationModel.solve`` documents
    the composed equation and its sources.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> scenario = Scenarios.ParserCallsEnvelopeSetup
    >>> round((scenario.result.useful_work).to('ms').magnitude, 6)
    300
    """

    __module__ = "mlsysim.engine.scenario_types"
    calls: int
    setup: Quantity  # envelope preparation through readiness for useful work
    work_per_call: Quantity
    overhead_cap: float  # largest acceptable setup share of a fresh call

    @property
    def result(self):
        """Setup and execution times in milliseconds and speedup ratio.

        Equation: time saved = setup duration times the number of starts after the first.
        """
        from ..solvers import EnvelopeAmortizationModel

        return EnvelopeAmortizationModel().solve(self.calls, self.setup, self.work_per_call, self.overhead_cap)


class WorkspaceProvisioningScenario(BaseScenario):
    """Workers start from the same files and then make private edits.

    Copying on write delays copying until a worker changes data. Compare the bytes in ``result``. A
    tiny edit can still force a copy of an entire file if the system shares files instead of blocks.

    Notes
    -----
    Equation: ``WorkspaceProvisioningModel`` computes copy sizes in bytes and multiples of bytes and
    drive time in seconds. Full copy volume = workspace count times base image size.

    Assumptions: Workers share one base and the drive sustains its stated rate.

    Excludes: Random access and metadata overhead.

    References
    ----------
    Implementation reference: ``mlsysim.solvers.WorkspaceProvisioningModel.solve`` documents
    the composed equation and its sources.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> scenario = Scenarios.CopyOnWriteRepairWorkspaces
    >>> round((scenario.result.full_copy).to('GB').magnitude, 6)
    76.8
    """

    __module__ = "mlsysim.engine.scenario_types"
    workspaces: int
    base_image: Quantity  # repository, toolchain, and dependencies
    written: Quantity  # edits and build outputs per workspace
    bandwidth: Quantity  # one drive's sequential rate
    fixture: Quantity  # a large shared file each task modifies
    block: Quantity  # block-granular copying unit
    modified: Quantity  # bytes each task changes in the fixture

    @property
    def result(self):
        """Copy sizes in bytes and multiples of bytes and drive time in seconds.

        Equation: full copy volume = workspace count times base image size.
        """
        from ..solvers import WorkspaceProvisioningModel

        return WorkspaceProvisioningModel().solve(
            self.workspaces, self.base_image, self.written, self.bandwidth, self.fixture, self.block, self.modified
        )


class SandboxPoolReserveScenario(BaseScenario):
    """A sandbox pool keeps spare instances ready while replacements start.

    Longer leases raise the active population. Slower restores also increase the spare pool needed
    to cover arrivals. Look in ``result`` for the smallest reserve that meets the miss target.

    Notes
    -----
    Equation: ``SandboxPoolReserveModel`` computes active and spare counts, miss probability and
    memory in GB. Mean active leases equal arrival rate times mean lease duration. A request
    misses if arrivals during the preceding restore interval used up all spares. Choose the

    smallest reserve whose Poisson tail probability meets the miss target at a steady rate.

    Assumptions: Arrivals follow a Poisson process at a steady rate.

    Excludes: Bursts and contention during restore.

    References
    ----------
    Implementation reference: ``mlsysim.solvers.SandboxPoolReserveModel.solve`` documents
    the composed equation and its sources.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> scenario = Scenarios.CodingSandboxPoolTwoPerSecond
    >>> round(scenario.result.active, 6)
    600.0
    """

    __module__ = "mlsysim.engine.scenario_types"
    arrival_rate: Quantity  # requests per unit time
    hold: Quantity  # lease held for the whole trajectory
    restore: Quantity  # one clean instance from its snapshot
    guest_memory: Quantity  # full private guest image
    dirty: Quantity  # private pages written per active lease
    standby: Quantity  # private state per standby instance
    target_miss: float  # request-level miss target
    initial_reserve: int = 1  # candidate evaluated before the minimum
    slow_factor: float = 10  # a cold boot this many times slower than restore

    @property
    def result(self):
        """Active and spare counts, miss probability and memory in GB.

        Equation: miss probability = P(arrivals during restore >= spares). The Poisson mean
        is arrival rate times restore duration.
        """
        from ..solvers import SandboxPoolReserveModel

        return SandboxPoolReserveModel().solve(
            self.arrival_rate,
            self.hold,
            self.restore,
            self.guest_memory,
            self.dirty,
            self.standby,
            self.target_miss,
            self.initial_reserve,
            self.slow_factor,
        )


class ApprovalEscrowScenario(BaseScenario):
    """A repair waits for approval while its workspace stays allocated.

    The service pays for the wait in memory. During urgent remediation the same delay also postpones
    recovery. Compare retained memory and time to mitigation in ``result``.

    Notes
    -----
    Equation: ``ApprovalEscrowModel`` computes pending approvals, memory in GiB and mitigation time
    in minutes. Mean pending approvals = request rate times mean decision delay.

    Assumptions: Rates are steady and each pending repair holds its lease.

    Excludes: Releasing and rebuilding workspaces.

    References
    ----------
    Implementation reference: ``mlsysim.solvers.ApprovalEscrowModel.solve``.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> scenario = Scenarios.RepairRemediationApprovalEscrow
    >>> round(float(scenario.result.held), 4)
    12.0
    """

    __module__ = "mlsysim.engine.scenario_types"
    repair_rate: Quantity  # review requests per unit time
    repair_wait: Quantity  # mean time to a review decision
    lease: Quantity  # workspace each held trajectory keeps
    remediation_rate: Quantity  # urgent approval requests per unit time
    diagnosis: Quantity  # before the proposal
    remediation_wait: Quantity  # mean time to an on-call decision
    apply_verify: Quantity  # after approval

    @property
    def result(self):
        """Pending approvals, memory in GiB and mitigation time in minutes.

        Equation: mean pending approvals = request rate times mean decision delay.
        """
        from ..solvers import ApprovalEscrowModel

        return ApprovalEscrowModel().solve(
            self.repair_rate,
            self.repair_wait,
            self.lease,
            self.remediation_rate,
            self.diagnosis,
            self.remediation_wait,
            self.apply_verify,
        )


class DeficitRoundRobinScenario(BaseScenario):
    """Queues of different weights compete for model calls.

    Each round adds credit and a queue can save it for an expensive call. Compare shares of calls
    and charges in ``result``. Equal credit need not buy equal numbers of calls.

    Notes
    -----
    Equation: ``DeficitRoundRobinModel`` computes calls per round and fractions of calls and
    charges. Average calls per round = weight times quantum divided by charge per call.

    Assumptions: Queues stay busy and carry unused credit forward.

    Excludes: Idle queues and changing request sizes.

    References
    ----------
    Implementation reference: ``mlsysim.solvers.DeficitRoundRobinModel.solve``.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> scenario = Scenarios.InteractiveMaintenanceDrr
    >>> round(float(scenario.result.credit_per_round['interactive']), 4)
    24000.0
    """

    __module__ = "mlsysim.engine.scenario_types"
    quantum: float  # charge units per unit weight per round
    classes: Dict[str, Dict[str, int]]  # name -> weight, input, output (allowance)
    simulated_rounds: int = 10_000

    @property
    def result(self):
        """Calls per round and fractions of calls and charges.

        Equation: average calls per round = weight times quantum divided by charge per call.
        """
        from ..solvers import DeficitRoundRobinModel

        return DeficitRoundRobinModel().solve(self.quantum, self.classes, self.simulated_rounds)


class BoundedLiabilityAdmissionScenario(BaseScenario):
    """An agent must afford its next call and still finish the task.

    Outstanding calls can spend money that has yet to appear on the bill. Check the admission
    decision in ``result``. A call that fits the balance after settled charges may leave too little
    for cleanup.

    Notes
    -----
    Equation: ``BoundedLiabilityAdmissionModel`` computes maximum call cost and remaining budget in
    dollars. Available dollars = allowance less settled spend, outstanding reservations and
    finalization reserve.

    Assumptions: The entire output allowance may be used.

    Excludes: Refunds from early stopping.

    References
    ----------
    Implementation reference: ``mlsysim.solvers.BoundedLiabilityAdmissionModel.solve``.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> scenario = Scenarios.RepairNextCallAdmission
    >>> round(float(scenario.result.input_liability), 4)
    0.15
    """

    __module__ = "mlsysim.engine.scenario_types"
    allowance: Quantity  # USD
    settled: Quantity  # actual spend so far
    reserved: Quantity  # outstanding reservations of unsettled work
    finalization_reserve: Quantity  # protected for checks, report, and cleanup
    input_tokens: int
    output_allowance: int  # maximum generated tokens
    input_price: Quantity  # USD per token (undiscounted)
    output_price: Quantity  # USD per generated token
    probe: Quantity  # an unsettled amount for expressing sensitivity

    @property
    def result(self):
        """Maximum call cost and remaining budget in dollars.

        Equation: available dollars = allowance less settled spend, outstanding reservations and
        finalization reserve.
        """
        from ..solvers import BoundedLiabilityAdmissionModel

        return BoundedLiabilityAdmissionModel().solve(
            self.allowance,
            self.settled,
            self.reserved,
            self.finalization_reserve,
            self.input_tokens,
            self.output_allowance,
            self.input_price,
            self.output_price,
            self.probe,
        )


class TrajectoryBudgetMeterScenario(BaseScenario):
    """An agent tracks turns, tokens, time and money as its history grows.

    Each turn sends earlier text again. Compare the largest budget fractions in ``result`` with and
    without reuse. Cheaper cached input can change which limit binds while leaving token counts
    unchanged.

    Notes
    -----
    Equation: ``TrajectoryBudgetMeterModel`` computes token totals, dollars and fractions of each
    allowance used. Usage fraction = accumulated use divided by the corresponding allowance.

    Assumptions: Elapsed time is supplied and cached input receives a uniform discount.

    Excludes: Changes in behavior near a limit.

    References
    ----------
    Implementation reference: ``mlsysim.solvers.TrajectoryBudgetMeterModel.solve``.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> scenario = Scenarios.RepairTrajectoryBudgetMeter
    >>> round(float(scenario.result.input_tokens), 4)
    892500.0
    """

    __module__ = "mlsysim.engine.scenario_types"
    trajectory: TrajectoryResendScenario
    input_price: Quantity  # USD per input token
    cached_fraction: float  # cached input billed at this share of the input price
    output_price: Quantity  # USD per generated token
    turn_allowance: int
    token_allowance: int
    time_allowance: Quantity
    dollar_allowance: Quantity
    elapsed: Quantity  # wall clock at the readout

    @property
    def result(self):
        """Token totals, dollars and fractions of each allowance used.

        Equation: usage fraction = accumulated use divided by the corresponding allowance.
        """
        from ..solvers import TrajectoryBudgetMeterModel

        t = self.trajectory.result
        allowances = {
            "turns": self.turn_allowance,
            "tokens": self.token_allowance,
            "time": float(self.time_allowance.to("second").magnitude),
            "dollars": float(self.dollar_allowance.to("USD").magnitude),
        }
        return TrajectoryBudgetMeterModel().solve(
            t.turns,
            t.resent_tokens,
            t.reused_prefix_tokens,
            t.output_tokens,
            self.input_price,
            self.input_price * self.cached_fraction,
            self.output_price,
            allowances,
            float(self.elapsed.to("second").magnitude),
        )


class InjectionExposureScenario(BaseScenario):
    """An agent reads untrusted items that may contain hostile instructions.

    Every read gives a payload another chance to reach the agent. Compare exposure in ``result``
    before and after screening. A small miss rate can still matter on tasks that read many items.

    Notes
    -----
    Equation: ``InjectionExposureModel`` computes exposure probabilities and expected exposed tasks
    per cohort. Screened exposure = ``1 - (1 - payload fraction * miss rate)^reads``.

    Assumptions: Items and screening misses are independent.

    Excludes: Whether an exposed agent follows the instructions.

    References
    ----------
    Implementation reference: ``mlsysim.solvers.InjectionExposureModel.solve``.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> scenario = Scenarios.InjectionExposureByReadVolume
    >>> round(float(scenario.result.exposure['repair']), 4)
    0.1821
    """

    __module__ = "mlsysim.engine.scenario_types"
    payload_fraction: float  # probability an item carries a payload
    reads: Dict[str, int]  # untrusted items read per task, by workload
    miss_rate: float  # fraction of payloads the screen misses
    cohort: int  # tasks in the per-cohort count

    @property
    def result(self):
        """Exposure probabilities and expected exposed tasks per cohort.

        Equation: screened exposure = ``1 - (1 - payload fraction * miss rate)^reads``.
        """
        from ..solvers import InjectionExposureModel

        return InjectionExposureModel().solve(self.payload_fraction, self.reads, self.miss_rate, self.cohort)


class PolicyComparisonScenario(BaseScenario):
    """A stricter policy blocks some attacks and some harmless tasks.

    Unresolved incidents leave a range of possible harm rates. Compare the bounds in ``result``
    alongside benign acceptance. Fewer confirmed incidents alone may leave the policies
    indistinguishable.

    Notes
    -----
    Equation: ``PolicyComparisonModel`` computes harm and acceptance fractions and lost benign task
    counts. Divide confirmed harms by attacked episodes for the lower bound. For the upper
    bound, count every unresolved episode as harmful too.

    Assumptions: Both policies see equal cohort sizes and unresolved outcomes are distinct from
    confirmed harm.

    Excludes: Differences in harm severity.

    References
    ----------
    Implementation reference: ``mlsysim.solvers.PolicyComparisonModel.solve``.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> scenario = Scenarios.FixtureReleasePolicyComparison
    >>> round(float(scenario.result.baseline_lower), 4)
    0.2
    """

    __module__ = "mlsysim.engine.scenario_types"
    attacked: int  # attacked episodes per policy
    benign: int  # harmless episodes per policy
    baseline: Dict[str, int]  # outcome counts by verdict
    candidate: Dict[str, int]  # outcome counts by verdict
    attempt_cost: Optional[float] = None  # USD per attempt, to price cost per accepted task

    @property
    def result(self):
        """Harm and acceptance fractions and lost benign task counts.

        Equation: divide confirmed harms alone or confirmed plus unresolved cases by the
        attacked episode count for the lower and upper bounds, respectively.
        """
        from ..solvers import PolicyComparisonModel

        return PolicyComparisonModel().solve(
            self.attacked, self.benign, self.baseline, self.candidate, self.attempt_cost
        )


class SpanCriticalPathScenario(BaseScenario):
    """A trace records operations that overlap and operations that wait.

    Adding durations counts overlapping work twice. Compare elapsed time with the dependency path in
    ``result``. Speeding up one operation may simply move the last finish to another path.

    Notes
    -----
    Equation: ``SpanCriticalPathModel`` computes elapsed time and intervention savings in seconds. A
    chain takes the sum of its durations and the longest chain limits completion.

    Assumptions: Span timestamps share a clock and the intervention preserves dependencies.

    Excludes: Unrecorded causes of waiting.

    References
    ----------
    Implementation reference: ``mlsysim.solvers.SpanCriticalPathModel.solve``.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.RepairTrialSpanTimeline
    >>> value = case.result
    >>> print(f"{value.critical_path:.3f~P}")
    11.200 s
    """

    __module__ = "mlsysim.engine.scenario_types"
    intervals: Dict[str, Any]  # span -> (start, end) Quantity pair after segment start
    depends_on: Dict[str, List[str]]  # span names mapped to their prerequisites
    intervention: Dict[str, Any] = {}  # span -> new duration (Quantity); others keep theirs

    @property
    def result(self):
        """Elapsed time and intervention savings in seconds.

        Equation: a chain takes the sum of its durations and the longest chain limits completion.
        """
        from ..solvers import SpanCriticalPathModel

        return SpanCriticalPathModel().solve(self.intervals, self.depends_on, self.intervention)

    def duration(self, span: str) -> Quantity:
        """Duration of a recorded span in seconds.

        Equation: end time minus start time.
        """
        start, end = self.intervals[span]
        return (end - start).to("s")


class HeadSamplingMissScenario(BaseScenario):
    """A logger decides whether to keep a trace before it knows the outcome.

    Keeping fewer traces saves storage. Read ``miss`` for the risk of losing every example of a
    failure. Frequent failures are easier to capture at the same sampling rate.

    Notes
    -----
    Equation: miss probability = rejection probability raised to the occurrence count.

    Assumptions: Retention decisions are independent.

    Excludes: Sampling based on the verdict.

    References
    ----------
    Derivation: Every occurrence must escape sampling for all evidence to disappear.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.RareFailureUnderHeadSampling
    >>> value = case.miss
    >>> round(value, 3)
    0.59
    """

    __module__ = "mlsysim.engine.scenario_types"
    retention_probability: float
    occurrences: int  # trials showing the failure

    @property
    def miss(self) -> float:
        """Probability of missing every occurrence.

        Equation: raise the chance of dropping one trace to the occurrence count.
        """
        from ...physics.agents import calc_independent_miss

        return calc_independent_miss(self.retention_probability, self.occurrences)


class TraceRetentionScenario(BaseScenario):
    """A service can wait for a verdict before choosing which traces to keep.

    Keeping all failures and unresolved trials protects rare evidence. Compare storage in
    ``result``. Even discarding every ordinary trace leaves a minimum storage requirement.

    Notes
    -----
    Equation: ``TraceRetentionModel`` computes retained trace counts and storage in GB. Storage =
    retained traces per period times trace size times periods in the window.

    Assumptions: Verdicts are disjoint and trace bodies have equal size.

    Excludes: Index overhead and compression.

    References
    ----------
    Implementation reference: ``mlsysim.solvers.TraceRetentionModel.solve``.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.VerdictAwareTraceRetention
    >>> value = case.result
    >>> print(f"{value.tail_volume:.3f~P}")
    23.184 GB
    """

    __module__ = "mlsysim.engine.scenario_types"
    failed: int  # failed a criterion or violated a policy
    unresolved: int  # pending or unknown verdict
    ordinary: int  # ordinary accepted
    cohort_period: Quantity  # the period the counts cover
    trace_size: Quantity  # one permitted trace body
    window: Quantity  # retention duration
    head_probability: float  # chance of retaining a trial before seeing its outcome
    control_probability: float  # control sample of ordinary accepted trials
    control_step: float = 0.01  # one percentage point of control sampling

    @property
    def trials(self) -> int:
        """Trials per cohort period.

        Equation: failed plus unresolved plus ordinary trials.
        """
        return self.failed + self.unresolved + self.ordinary

    @property
    def result(self):
        """Retained trace counts and storage in GB.

        Equation: storage = retained traces per period times trace size times periods in the window.
        """
        from ..solvers import TraceRetentionModel

        return TraceRetentionModel().solve(
            self.failed,
            self.unresolved,
            self.ordinary,
            self.cohort_period,
            self.trace_size,
            self.window,
            self.head_probability,
            self.control_probability,
            self.control_step,
        )


class ControlledBranchScenario(BaseScenario):
    """Several strategies continue from the same saved state.

    More runs narrow the Wilson interval at the same success fraction. A new failure can
    widen it. Even perfect runs leave a positive upper bound on failure probability.
    Use ``clean_runs_for_target`` to size a run of successes.

    Notes
    -----
    Equation: with no failures the Wilson upper bound is z squared divided by (runs + z squared).

    Assumptions: Trials are independent within a branch at the given two-sided confidence.

    Excludes: Generalization to other starting states.

    References
    ----------
    Derivation: Invert the Wilson upper limit for a sample with no failures using
    ``calc_wilson_clean_runs`` and ``calc_wilson_interval``.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.InterfaceRepairBranches
    >>> value = case.clean_runs_for_target
    >>> value
    73
    """

    __module__ = "mlsysim.engine.scenario_types"
    outcomes: Dict[str, Dict[str, int]]  # branch -> outcome class -> runs
    accepted_class: str = "accepted"
    target_bound: float  # failure-rate upper limit to demonstrate
    confidence: float = 0.95  # two-sided

    @property
    def z(self) -> float:
        """Distance from the mean in standard deviations at the confidence boundary.

        Equation: split the excluded probability equally between normal tails and take the upper
        cutoff.
        """
        from statistics import NormalDist

        return NormalDist().inv_cdf(1 - (1 - self.confidence) / 2)

    def runs(self, branch: str) -> int:
        """Run count for a branch.

        Equation: sum counts over its outcomes.
        """
        return sum(self.outcomes[branch].values())

    def accepted(self, branch: str) -> int:
        """Accepted run count for a branch.

        Equation: use the accepted outcome count or zero if absent.
        """
        return self.outcomes[branch].get(self.accepted_class, 0)

    def acceptance_interval(self, branch: str):
        """Wilson interval for the branch's acceptance probability.

        Equation: invert the binomial score test using accepted runs out of total runs.
        """
        from ...physics.statistics import calc_wilson_interval

        return calc_wilson_interval(self.accepted(branch), self.runs(branch), self.z)

    def failure_upper(self, branch: str) -> float:
        """Wilson upper limit on the branch's failure probability.

        Equation: take the upper endpoint for total runs minus acceptances out of total runs.
        """
        from ...physics.statistics import calc_wilson_interval

        n = self.runs(branch)
        return calc_wilson_interval(n - self.accepted(branch), n, self.z)[1]

    def clean_failure_upper(self, runs: int) -> float:
        """Upper failure probability after a run of successes.

        Equation: z squared / (runs + z squared).
        """
        from ...physics.statistics import calc_wilson_interval

        return calc_wilson_interval(0, runs, self.z)[1]

    @property
    def clean_runs_for_target(self) -> int:
        """Fewest consecutive successes in a failure-free sample meeting the bound.

        Equation: round up z squared times (one minus target) divided by target.
        """
        from ...physics.statistics import calc_wilson_clean_runs

        return calc_wilson_clean_runs(self.target_bound, self.z)


class ToolDriftScenario(BaseScenario):
    """A new policy changes how often an agent chooses each tool.

    Compare the tool mixes with ``divergence``. A tool used by only one policy still contributes a
    finite amount because both distributions are compared with their average.

    Notes
    -----
    Equation: Jensen-Shannon divergence averages the two relative entropies to the midpoint
    distribution.

    Assumptions: Both mappings give probabilities and omitted tools have zero mass.

    Excludes: Call order and task success.

    References
    ----------
    Derivation: The shared midpoint in ``calc_jensen_shannon_divergence`` gives positive mass to any
    tool used by either policy.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.TestLintToolDrift
    >>> value = case.divergence
    >>> round(value, 3)
    0.021
    """

    __module__ = "mlsysim.engine.scenario_types"
    baseline: Dict[str, float]  # probability by tool name
    candidate: Dict[str, float]  # probability by tool name

    @property
    def divergence(self) -> float:
        """Jensen-Shannon divergence in nats.

        Equation: average each policy's relative entropy to the mean mix, assigning absent tools
        zero probability.
        """
        from ...physics.statistics import calc_jensen_shannon_divergence

        keys = sorted(self.baseline.keys() | self.candidate.keys())
        return calc_jensen_shannon_divergence([self.baseline.get(k, 0.0) for k in keys], [self.candidate.get(k, 0.0) for k in keys])

    @property
    def maximum(self) -> float:
        """Largest divergence in nats for disjoint tool choices.

        Equation: natural logarithm of two.
        """
        return _math.log(2)

    @property
    def share_of_maximum(self) -> float:
        """Fraction of maximum possible divergence.

        Equation: divergence / maximum.
        """
        return self.divergence / self.maximum


class SequentialCanaryScenario(BaseScenario):
    """A service sends a fraction of traffic to a new policy and watches for a drop in acceptance.

    A larger test fraction produces evidence sooner but exposes more tasks while labels are pending.
    Read ``result`` for the estimated decision time if acceptance falls to ``p_degraded``.

    Notes
    -----
    Equation: ``SequentialCanaryModel`` computes expected sample count, hours to a decision and
    pending tasks. Wald's approximation divides the expected evidence needed to stop by the
    mean evidence per verdict under degradation. Divide the sample count by the candidate
    arrival rate and add the label delay. Faster traffic cannot remove that delay.

    Assumptions: Independent verdicts distinguish the baseline from a specified lower acceptance
    rate.

    Excludes: Gradual drift, variable delays and evidence beyond the stopping boundary.

    References
    ----------
    Implementation reference: ``mlsysim.solvers.SequentialCanaryModel.solve``.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.AcceptanceCanaryMonitor
    >>> value = case.result
    >>> print(f"{value.decision_time:.3f~P}")
    15.579 h
    """

    __module__ = "mlsysim.engine.scenario_types"
    p_base: float  # baseline acceptance probability
    p_degraded: float  # lower acceptance probability to detect
    alpha: float  # target probability of a false hold
    beta: float  # target probability of missing degradation
    arrival_rate: Quantity  # eligible tasks per hour
    fraction: float  # share of eligible traffic sent to the candidate
    label_delay: Quantity  # time from admission to verdict

    @property
    def result(self):
        """Estimated samples, hours to a decision and pending tasks under degradation.

        Equation: decision time = expected samples divided by candidate arrival rate plus label
        delay.
        """
        from ..solvers import SequentialCanaryModel

        return SequentialCanaryModel().solve(
            self.p_base, self.p_degraded, self.alpha, self.beta, self.arrival_rate, self.fraction, self.label_delay
        )


class PartitionScreenScenario(BaseScenario):
    """Workers split a job but spend time coordinating.

    More workers shorten only the parallel part. Each extra worker adds overhead even when little
    work remains to divide. Read ``best_workers`` for the fastest allowed team.

    Notes
    -----
    Equation: elapsed fraction = serial share + parallel share / workers + overhead per extra worker
    times extra workers.

    Assumptions: The work divides evenly and coordination grows linearly.

    Excludes: Uneven partitions and changing communication patterns.

    References
    ----------
    Derivation: Only the parallel term shrinks with team size. Balancing its marginal saving against
    the cost of a worker gives the continuous optimum.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.RepairPartitionScreen
    >>> value = case.best_workers
    >>> print(value)
    6
    """

    __module__ = "mlsysim.engine.scenario_types"
    parallel_fraction: float  # share of serial time that can be divided
    overhead_per_extra_worker: float  # fraction of serial time
    max_workers: int

    @property
    def elapsed(self) -> Dict[int, float]:
        """Elapsed time as a fraction of serial time at each team size.

        Equation: serial share + parallel share / workers + total coordination overhead.
        Calculation: ``mlsysim.physics.coordination.calc_partition_elapsed``.
        """
        from ...physics.coordination import calc_partition_elapsed

        return {
            n: calc_partition_elapsed(n, self.parallel_fraction, self.overhead_per_extra_worker)
            for n in range(1, self.max_workers + 1)
        }

    @property
    def best_workers(self) -> int:
        """Fastest allowed worker count.

        Equation: take the smallest count attaining minimum elapsed time.
        """
        t = self.elapsed
        return min(t, key=t.get)

    @property
    def best_time(self) -> float:
        """Shortest elapsed time as a fraction of serial time.

        Equation: minimum elapsed fraction across allowed counts.
        """
        return self.elapsed[self.best_workers]

    @property
    def best_speedup(self) -> float:
        """Largest speedup factor.

        Equation: reciprocal of the shortest elapsed fraction.
        """
        return 1 / self.best_time

    @property
    def speedup_cap(self) -> float:
        """Speedup limit from serial work alone.

        Equation: reciprocal of the serial fraction.
        """
        return 1 / (1 - self.parallel_fraction)

    @property
    def continuous_best(self) -> float:
        """Optimal worker count before rounding or limits, for positive overhead.

        With parallel work and free coordination, each extra worker saves time. Use
        ``best_workers`` for the fastest team within the limit.
        Equation: square root of (parallel fraction / overhead per extra worker).
        """
        return _math.sqrt(self.parallel_fraction / self.overhead_per_extra_worker)


class ScalabilityLawScenario(BaseScenario):
    """Adding workers can slow a service below its original throughput.

    Workers compete for shared resources and spend time keeping each other up to date. Compare
    ``best_workers`` with ``first_slower``. Capacity can fall for some time before it drops below
    the rate of a lone worker.

    Notes
    -----
    Equation: for N workers, relative capacity = ``N / (1 + (N - 1) * (contention + N *
    coherency))``.

    Assumptions: Contention and pairwise coordination coefficients stay constant.

    Excludes: Changes in the workload mix.

    References
    ----------
    Derivation: Divide ideal linear capacity by the combined penalty for contention and pairwise
    coordination.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.RepairPartitionScalability
    >>> value = case.best_workers
    >>> print(value)
    6
    """

    __module__ = "mlsysim.engine.scenario_types"
    contention: float  # sigma
    coherency: float  # kappa
    search_limit: int  # largest worker count tested

    @property
    def capacity(self) -> Dict[int, float]:
        """Throughput relative to one worker at each team size.

        Equation: divide worker count by one plus contention and pairwise coordination costs.
        Calculation: ``mlsysim.physics.performance.calc_universal_scalability_law``.
        """
        from ...physics.performance import calc_universal_scalability_law

        return {
            n: calc_universal_scalability_law(n, self.contention, self.coherency)
            for n in range(1, self.search_limit + 1)
        }

    @property
    def best_workers(self) -> int:
        """Worker count with the highest throughput in the search.

        Equation: take the smallest count attaining maximum relative capacity.
        """
        c = self.capacity
        return max(c, key=c.get)

    @property
    def peak_capacity(self) -> float:
        """Peak throughput as a multiple of single-worker throughput.

        Equation: maximum capacity across tested counts.
        """
        return self.capacity[self.best_workers]

    @property
    def continuous_peak(self) -> float:
        """Worker count at the continuous peak.

        Equation: square root of ((one minus contention) / coherency).
        Calculation: ``mlsysim.physics.performance.calc_usl_optimal_concurrency``.
        """
        from ...physics.performance import calc_usl_optimal_concurrency

        return calc_usl_optimal_concurrency(self.contention, self.coherency)

    @property
    def retrograde_threshold(self) -> float:
        """Worker threshold beyond which a team loses to one worker.

        Equation: (one minus contention) / coherency.
        """
        return (1 - self.contention) / self.coherency

    @property
    def first_slower(self) -> Optional[int]:
        """First tested team size slower than one worker, or None.

        Equation: find the smallest team with relative capacity below unity.
        """
        return next((n for n, c in self.capacity.items() if n > 1 and c < 1), None)


class DelegationTokenBreakEvenScenario(BaseScenario):
    """Delegating a task spends extra tokens on every attempt.

    The extra work pays for itself only if acceptance rises in proportion. Compare
    ``required_multi_acceptance`` with certainty. Even perfect delegation cannot break even when the
    original success rate is already too high.

    Notes
    -----
    Equation: relative cost per acceptance = token multiple times single acceptance / delegated
    acceptance.

    Assumptions: All tokens cost the same. Treating the score gain as a relative acceptance
    gain would push the example's acceptance probability above certainty.

    Excludes: Evidence that a score gain translates into more accepted tasks.

    References
    ----------
    Derivation: Divide each policy's attempt cost by its acceptance probability, then compare
    the resulting costs.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.ResearchSystemTokenBreakEven
    >>> value = case.cost_ratio_if_gain_is_acceptance
    >>> print(f"{value:.3g}")
    1.97
    """

    __module__ = "mlsysim.engine.scenario_types"
    agent_tokens_vs_chat: float  # single agent's tokens over a chat answer's
    multi_agent_tokens_vs_chat: float  # delegated system's tokens over a chat answer's
    reported_gain: float  # a reported relative score gain, read as acceptance
    single_acceptance: Optional[float] = None  # a stated single-agent acceptance to test

    @property
    def token_multiple(self) -> float:
        """Delegated tokens per attempt as a multiple of single-agent tokens.

        Equation: divide the delegated token factor by the single-agent factor.
        """
        return self.multi_agent_tokens_vs_chat / self.agent_tokens_vs_chat

    @property
    def max_single_acceptance(self) -> float:
        """Highest single-agent acceptance probability that permits break-even.

        Equation: reciprocal of the token multiple.
        """
        return 1 / self.token_multiple

    @property
    def acceptance_multiplier(self) -> float:
        """Hypothetical factor increase in acceptance.

        Equation: one plus the relative score gain.
        """
        return 1 + self.reported_gain

    @property
    def cost_ratio_if_gain_is_acceptance(self) -> float:
        """Hypothetical cost per acceptance relative to a single agent.

        The ratio is unattainable if ``single_acceptance * acceptance_multiplier`` exceeds one.
        Equation: token multiple / acceptance multiplier.
        """
        return self.token_multiple / self.acceptance_multiplier

    @property
    def required_multi_acceptance(self) -> Optional[float]:
        """Delegated acceptance probability needed to break even, if a baseline is supplied.

        Equation: token multiple times baseline acceptance, with values above unity infeasible.
        """
        return None if self.single_acceptance is None else self.token_multiple * self.single_acceptance


class DependencyScheduleScenario(BaseScenario):
    """Tasks can run together once their inputs are ready.

    The longest chain sets a lower bound even with unlimited workers. Compare ``makespan`` with
    ``work_bound`` for the available slots. If ``peak_slots`` exceeds capacity, the earliest
    schedule cannot run as drawn.

    Notes
    -----
    Equation: completion time is at least the larger of longest chain duration and total work
    divided by slots.

    Assumptions: Each task occupies one slot and can start when its last parent finishes.

    Excludes: Scheduling delays from slot contention in the earliest schedule.

    References
    ----------
    Derivation: A chain must run in order, while each slot can supply at most one unit of work per
    unit of time.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.InterfaceMigrationSchedule
    >>> value = case.makespan
    >>> print(f"{value:.3g~}")
    174 s
    """

    __module__ = "mlsysim.engine.scenario_types"
    durations: Dict[int, Quantity]
    predecessors: Dict[int, List[int]]  # task IDs mapped to prerequisite task IDs
    slots: int  # workers available for the work bound

    @property
    def schedule(self):
        """Earliest start and finish times by task in the supplied time units.

        Equation: start after the last parent finishes and add the task duration.
        Calculation: ``mlsysim.physics.coordination.calc_earliest_schedule``.
        """
        from ...physics.coordination import calc_earliest_schedule

        return calc_earliest_schedule(self.durations, self.predecessors)

    @property
    def start(self) -> Dict[int, Quantity]:
        """Earliest start time by task in the input time units.

        Equation: latest parent finish or zero for a root.
        """
        return self.schedule[0]

    @property
    def finish(self) -> Dict[int, Quantity]:
        """Earliest finish time by task in the input time units.

        Equation: start plus duration.
        """
        return self.schedule[1]

    @property
    def work(self) -> Quantity:
        """Total slot time in the input time units.

        Equation: sum every task duration.
        """
        return sum(self.durations.values(), 0 * next(iter(self.durations.values())))

    @property
    def makespan(self) -> Quantity:
        """Completion time with unlimited slots in the input time units.

        Equation: latest finish time.
        """
        return max(self.finish.values())

    @property
    def work_bound(self) -> Quantity:
        """Minimum time implied by slot capacity in the input time units.

        Equation: total work / slots.
        """
        return self.work / self.slots

    @property
    def speedup(self) -> float:
        """Ideal speedup factor over serial execution.

        Equation: total work / earliest makespan.
        """
        return (self.work / self.makespan).to("").magnitude

    @property
    def peak_slots(self) -> int:
        """Most slots occupied at once in the earliest schedule.

        Equation: at each start count tasks already started but unfinished and take the maximum.
        """
        s, f = self.start, self.finish
        return max(sum(1 for m in self.durations if s[m] <= s[n] < f[m]) for n in self.durations)

    @property
    def free_float(self) -> Dict[int, Quantity]:
        """Delay each nonterminal task can absorb in the input time units.

        Equation: earliest child start minus task finish.
        """
        s, f = self.start, self.finish
        out = {}
        for n in self.durations:
            succ = [m for m, preds in self.predecessors.items() if n in preds]
            if succ:
                out[n] = min(s[m] for m in succ) - f[n]
        return out


class ReferencePassingScenario(BaseScenario):
    """Workers receive either a copy of the source or a pointer to it.

    A pointer saves tokens only when workers skip enough of the source. Read
    ``break_even_read_tokens`` for the per-worker limit. Reading everything costs more than pasting
    because the pointer also occupies space.

    Notes
    -----
    Equation: tokens saved per worker = slice length less reference length and subsequent reads.

    Assumptions: All workers read the same amount at one input price.

    Excludes: Caching and file access latency.

    References
    ----------
    Derivation: Subtract the reference length from the pasted length to find the read allowance.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.SixChildReferencePassing
    >>> value = case.reduction
    >>> print(f"{value:.3g}")
    12.2
    """

    __module__ = "mlsysim.engine.scenario_types"
    workers: int
    slice_tokens: int  # pasted into each child
    reference_tokens: int  # the envelope's reference instead
    read_tokens: int  # files each child then reads
    input_price: Quantity  # USD per million input tokens

    @property
    def pasted_tokens(self) -> int:
        """Total pasted input in tokens.

        Equation: workers times slice length.
        """
        return self.workers * self.slice_tokens

    @property
    def reference_total_tokens(self) -> int:
        """Total input in tokens when workers follow references.

        Equation: workers times (reference length + tokens read).
        """
        return self.workers * (self.reference_tokens + self.read_tokens)

    @property
    def full_read_tokens(self) -> int:
        """Total input in tokens if every worker follows the reference and reads everything.

        Equation: workers times (reference length + slice length).
        """
        return self.workers * (self.reference_tokens + self.slice_tokens)

    @property
    def pasted_cost(self) -> Quantity:
        """Cost of pasting in dollars.

        Equation: pasted tokens times input price.
        """
        return (Q_(self.pasted_tokens, "token") * self.input_price).to("dollar")

    @property
    def reference_cost(self) -> Quantity:
        """Cost of passing references and reading files in dollars.

        Equation: reference and read tokens times input price.
        """
        return (Q_(self.reference_total_tokens, "token") * self.input_price).to("dollar")

    @property
    def reduction(self) -> float:
        """Factor by which pasting exceeds the reference token count.

        Equation: pasted tokens / total tokens with references.
        """
        return self.pasted_tokens / self.reference_total_tokens

    @property
    def read_fraction(self) -> float:
        """Share of the source each worker reads.

        Equation: tokens read / slice length.
        """
        return self.read_tokens / self.slice_tokens

    @property
    def break_even_read_tokens(self) -> int:
        """Read allowance per worker in tokens at equal cost.

        Equation: slice length minus reference length.
        """
        return self.slice_tokens - self.reference_tokens


class SharedWriteScenario(BaseScenario):
    """Several workers edit files in the same repository.

    Even small edits can overlap as the number of worker pairs grows. Read ``collision`` for the
    risk at each team size. Shared files do not necessarily imply conflicting lines.

    Notes
    -----
    Equation: multiply each successive worker's fraction of possible file sets that avoid all
    earlier writes to get the chance of no overlap.

    Assumptions: Workers independently choose uniform sets of distinct files.

    Excludes: Popular files and line-level conflicts.

    References
    ----------
    Derivation: Condition on earlier choices being disjoint before counting sets available to the
    next worker.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.ThousandFileSharedWrites
    >>> value = case.disjoint[case.small_fleet]
    >>> print(f"{value:.3g}")
    0.904
    """

    __module__ = "mlsysim.engine.scenario_types"
    files: int
    writes_per_worker: int
    max_fleet: int  # largest number of workers to test
    small_fleet: int  # fleet sizes the comparison quotes
    large_fleet: int

    @property
    def disjoint(self) -> Dict[int, float]:
        """Probability of no shared files at each team size.

        Equation: multiply fractions of choices avoiding earlier files, conditional on no earlier
        overlap.
        Calculation: ``mlsysim.physics.coordination.calc_disjoint_writes``.
        """
        from ...physics.coordination import calc_disjoint_writes

        return {n: calc_disjoint_writes(n, self.files, self.writes_per_worker) for n in range(1, self.max_fleet + 1)}

    @property
    def disjoint_approx(self) -> Dict[int, float]:
        """Approximate probability of no overlap for sparse writes.

        Equation: exp(negative expected overlaps), with expected overlaps equal to worker pairs
        times squared writes per worker divided by files.
        Calculation: ``mlsysim.physics.coordination.calc_disjoint_writes_approx``.
        """
        from ...physics.coordination import calc_disjoint_writes_approx

        return {
            n: calc_disjoint_writes_approx(n, self.files, self.writes_per_worker) for n in range(1, self.max_fleet + 1)
        }

    @property
    def collision(self) -> Dict[int, float]:
        """Probability that workers share a file at each team size.

        Equation: one minus the disjoint probability.
        """
        return {n: 1 - p for n, p in self.disjoint.items()}

    @property
    def even_odds_fleet(self) -> Optional[int]:
        """First tested worker count where overlap is more likely than not, or None.

        Equation: find the first disjoint probability below half.
        """
        return next((n for n, p in self.disjoint.items() if p < 0.5), None)


class CorrelatedReviewersScenario(BaseScenario):
    """Reviewers can share a blind spot when judging a bad answer.

    More votes help less when a misleading answer fools most reviewers. Compare
    ``correlated_majority`` with ``independent_majority``. Even a very large panel retains the error
    probability given by ``floor`` in the limit.

    Notes
    -----
    Equation: given an answer's false approval probability, sum the binomial probabilities above
    half the panel and average over answers.

    Assumptions: Each answer draws a shared probability from a beta distribution and votes are
    independent given that draw.

    Excludes: Discussion among reviewers.

    References
    ----------
    Derivation: Averaging independent votes conditional on a beta-distributed approval probability
    gives the beta-binomial count distribution.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.FiveCorrelatedReviewers
    >>> value = case.unanimous_ratio
    >>> print(f"{value:.3g}")
    122
    """

    __module__ = "mlsysim.engine.scenario_types"
    reviewers: int  # an odd panel
    false_approval: float  # marginal false-approval rate
    correlation: float  # pairwise correlation of the beta mixture
    large_ensemble: int  # a larger odd panel to compare

    @property
    def shape(self):
        """Unitless shape parameters for the shared approval probability.

        Equation: scale the mean and its complement by (one minus correlation) divided by
        correlation.
        Calculation: ``mlsysim.physics.coordination.calc_beta_mixture_shape``.
        """
        from ...physics.coordination import calc_beta_mixture_shape

        return calc_beta_mixture_shape(self.false_approval, self.correlation)

    def independent_majority(self, panel: int) -> float:
        """Probability that an independent majority approves a bad answer.

        Equation: sum binomial probabilities for more than half the votes.
        Calculation: ``mlsysim.physics.coordination.calc_binomial_tail``.
        """
        from ...physics.coordination import calc_binomial_tail

        return calc_binomial_tail(panel, self.false_approval, panel // 2 + 1)

    def correlated_majority(self, panel: int) -> float:
        """Probability that a majority with shared errors approves a bad answer.

        Equation: sum beta-binomial probabilities for more than half the votes.
        Calculation: ``mlsysim.physics.coordination.calc_beta_binomial_pmf``.
        """
        from ...physics.coordination import calc_beta_binomial_pmf

        return sum(calc_beta_binomial_pmf(panel, self.false_approval, self.correlation)[panel // 2 + 1 :])

    @property
    def independent_unanimous(self) -> float:
        """Probability of unanimous error with independent votes.

        Equation: false approval rate raised to panel size.
        """
        return self.false_approval**self.reviewers

    @property
    def correlated_unanimous(self) -> float:
        """Probability of unanimous error with shared difficulty.

        Equation: beta-binomial probability that the approval count equals panel size.
        Calculation: ``mlsysim.physics.coordination.calc_beta_binomial_pmf``.
        """
        from ...physics.coordination import calc_beta_binomial_pmf

        return calc_beta_binomial_pmf(self.reviewers, self.false_approval, self.correlation)[-1]

    @property
    def unanimous_ratio(self) -> float:
        """Factor by which correlation changes unanimous error.

        Equation: correlated probability / independent probability.
        """
        return self.correlated_unanimous / self.independent_unanimous

    @property
    def floor(self) -> float:
        """Limiting majority error probability as panels grow.

        Equation: beta probability above one half.
        Calculation: ``mlsysim.physics.coordination.calc_beta_tail``.
        """
        from ...physics.coordination import calc_beta_tail

        return calc_beta_tail(self.false_approval, self.correlation, 0.5)

    @property
    def panels(self) -> List[int]:
        """Odd reviewer counts to compare.

        Equation: start at one and advance by pairs through the panel limit.
        """
        return list(range(1, self.large_ensemble + 1, 2))


class FanoutDeadlineScenario(BaseScenario):
    """A request fans out to workers that share a deadline.

    Waiting for every reply lets a single straggler delay the request. Compare ``all_on_time`` with
    ``quorum_on_time``. Accepting a subset can improve reliability without speeding up any worker.

    Notes
    -----
    Equation: the chance all finish is ``p^workers``, where p is the probability one worker finishes
    on time.

    Assumptions: Workers finish independently with equal on-time probability. Supply a new
    probability when the deadline changes. The model has no worker timing data.

    Excludes: Shared outages and quality loss from missing replies.

    References
    ----------
    Derivation: A quorum accepts every outcome with enough replies, so sum their probabilities.
    See ``mlsysim.physics.agents.calc_first_horizon_below``,
    ``mlsysim.physics.agents.calc_unchecked_success``,
    ``mlsysim.physics.coordination.calc_binomial_tail``.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> scenario = Scenarios.EightWorkerDeadlineFanout
    >>> value = scenario.all_on_time
    >>> round(float(value), 3)
    0.43
    """

    __module__ = "mlsysim.engine.scenario_types"
    workers: int
    required: int  # minimum timely replies
    on_time_probability: float
    deadline: Quantity  # elapsed time limit
    max_fleet: int  # fleet sizes to tabulate

    @property
    def all_on_time(self) -> float:
        """Probability that all workers finish on time.

        Equation: on-time probability raised to worker count.
        """
        from ...physics.agents import calc_unchecked_success

        return calc_unchecked_success(self.on_time_probability, self.workers)

    @property
    def quorum_on_time(self) -> float:
        """Probability of receiving enough timely replies.

        Equation: sum binomial probabilities from the required count through the full team.
        """
        from ...physics.coordination import calc_binomial_tail

        return calc_binomial_tail(self.workers, self.on_time_probability, self.required)

    @property
    def even_odds_workers(self) -> int:
        """Smallest worker count with less than even odds of complete timely results.

        Equation: find the first power of the individual success probability below half.
        """
        from ...physics.agents import calc_first_horizon_below

        return calc_first_horizon_below(self.on_time_probability, 0.5)

    @property
    def all_on_time_by_fleet(self) -> Dict[int, float]:
        """Probability of complete timely results by fleet size.

        Equation: raise individual success probability to each fleet size.
        """
        from ...physics.agents import calc_unchecked_success

        return {n: calc_unchecked_success(self.on_time_probability, n) for n in range(1, self.max_fleet + 1)}


class CreditWindowScenario(BaseScenario):
    """A producer sends work faster than a model can consume it.

    Without a limit the queue grows throughout the run. A credit lets the producer send an item and
    returns when that item finishes. Read ``window_for_target`` for the largest window that keeps
    mean residence within the target.

    Notes
    -----
    Equation: mean residence = occupied credits / completion rate.

    Assumptions: The unbounded queue starts empty under sustained overload and the limited window
    stays full.

    Excludes: Arrival bursts and variable item sizes.

    References
    ----------
    Derivation: Service rate is decode_rate/tokens_per_item; fluid backlog is
    ``(producer_rate-service_rate)*horizon``; saturated window residence is
    credits/service_rate. This is declared scenario accounting rather than a fitted
    empirical law.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> scenario = Scenarios.DiffReviewCreditWindow
    >>> value = scenario.service_rate
    >>> str(value.units)
    '1/s'
    """

    __module__ = "mlsysim.engine.scenario_types"
    producer_rate: Quantity  # items per second
    decode_rate: Quantity  # consumer tokens per second
    tokens_per_item: Quantity
    horizon: Quantity  # duration of unbounded production
    credits: int  # maximum outstanding items
    residence_target: Quantity  # a mean residence to size a window for

    @property
    def service_rate(self) -> Quantity:
        """Consumer throughput in items per second.

        Equation: decode tokens per second / tokens per item.
        """
        return (self.decode_rate / self.tokens_per_item).to("1/s")

    @property
    def growth_rate(self) -> Quantity:
        """Net input in items per second.

        Equation: production rate minus service rate.
        """
        return (self.producer_rate - self.service_rate).to("1/s")

    @property
    def backlog(self) -> float:
        """Net items accumulated during overload.

        Equation: growth rate times duration, without clipping negative values.
        """
        return (self.growth_rate * self.horizon).to("").magnitude

    @property
    def backlog_wait(self) -> Quantity:
        """Seconds to serve the accumulated backlog.

        Equation: backlog / service rate.
        """
        return (self.backlog / self.service_rate).to("s")

    @property
    def window_residence(self) -> Quantity:
        """Mean seconds per item in a full window.

        Equation: credits / service rate.
        """
        return (self.credits / self.service_rate).to("s")

    @property
    def window_for_target(self) -> int:
        """Largest whole credit count meeting the mean residence target.

        Equation: round down target seconds times items served per second. The helper
        ``floor_count`` treats values within rounding error of an integer as that integer.
        """
        return floor_count((self.residence_target * self.service_rate).to("").magnitude)


class CohortArmRecord(BaseModel):
    """A service records outcomes and resource use for one policy.

    An attempt can miss the deadline yet still count as accepted by the cutoff. The totals include
    failed and canceled work. Use ``DelegationCohortScenario.spend`` to price the totals without
    adding discarded usage again.

    Notes
    -----
    Equation: total usage for each resource includes retained and discarded usage.

    Assumptions: All counts and charges cover the same cohort.

    Excludes: Verification of the recorded outcomes.

    References
    ----------
    Derivation: Discarded work is a subset of the metered totals, so adding it again would double
    charge the policy.

    Examples
    --------
    >>> from mlsysim import Q_
    >>> record = CohortArmRecord(accepted=1, on_time=1, median_accepted_time=Q_(1, "s"),
    ...     input_tokens=Q_(1, "token"), output_tokens=Q_(1, "token"), service_time=Q_(1, "s"),
    ...     discard_input_tokens=Q_(0, "token"), discard_output_tokens=Q_(0, "token"),
    ...     discard_service_time=Q_(0, "s"))
    >>> record.accepted
    1
    """

    __module__ = "mlsysim.engine.scenario_types"
    accepted: int  # accepted by the final cutoff
    on_time: int  # accepted by the deadline
    median_accepted_time: Quantity  # among accepted tasks
    input_tokens: Quantity
    output_tokens: Quantity
    service_time: Quantity  # metered tool, assessment, and cleanup time
    discard_input_tokens: Quantity  # failed attempts and canceled branches, included above
    discard_output_tokens: Quantity  # abandoned output included in total output
    discard_service_time: Quantity  # abandoned work included in total service time


class DelegationCohortScenario(BaseScenario):
    """A single controller and a team attempt the same tasks.

    A team may finish more tasks on time while spending more on abandoned work. Check ``passes`` for
    each policy. The ``marginal_on_time_cost`` property divides extra spending by the gain in
    timely acceptances. It requires different on-time counts.

    Notes
    -----
    Equation: cost per acceptance = all token and service charges divided by accepted tasks.

    Assumptions: Both policies use the same prices and outcome cutoffs. Supply counts of
    acceptances by the cutoff and by the earlier deadline. Recount when either changes
    because ``passes`` checks totals without inspecting timestamps.

    Excludes: Differences in task mix across cohorts.

    References
    ----------
    Derivation: Spend sums token counts times their prices and service duration times its
    price; accepted-task cost divides spend by accepted count.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> scenario = Scenarios.MatchedDelegationCohort
    >>> value = scenario.extra_spend
    >>> str(value.units)
    'dollar'
    """

    __module__ = "mlsysim.engine.scenario_types"
    attempted: int
    accepted_floor: int  # minimum accepted task count by cutoff
    on_time_floor: int  # minimum accepted task count by deadline
    deadline: Quantity  # elapsed time limit
    cutoff: Quantity  # last time an acceptance counts
    budget: Quantity  # maximum cohort spend in USD
    input_price: Quantity  # USD per million tokens
    output_price: Quantity  # USD per generated token
    service_price: Quantity  # USD per second
    single: CohortArmRecord
    delegated: CohortArmRecord

    def spend(self, arm: CohortArmRecord) -> Quantity:
        """Total policy spend in dollars.

        Equation: sum input tokens, output tokens and service time each multiplied by its price.
        """
        return (
            arm.input_tokens * self.input_price
            + arm.output_tokens * self.output_price
            + arm.service_time * self.service_price
        ).to("dollar")

    def discarded(self, arm: CohortArmRecord) -> Quantity:
        """Dollars already charged for abandoned work.

        Equation: price only discarded input, output and service time at the same rates.
        """
        return (
            arm.discard_input_tokens * self.input_price
            + arm.discard_output_tokens * self.output_price
            + arm.discard_service_time * self.service_price
        ).to("dollar")

    def cost_per_accepted(self, arm: CohortArmRecord) -> Quantity:
        """Dollars per accepted task.

        Equation: total spend / accepted count.
        """
        return self.spend(arm) / arm.accepted

    def passes(self, arm: CohortArmRecord) -> bool:
        """Whether the policy meets both outcome targets within budget.

        Equation: both counts must reach their floors and total spend must stay at or below budget.
        """
        return (
            arm.accepted >= self.accepted_floor and arm.on_time >= self.on_time_floor and at_most(self.spend(arm), self.budget)
        )

    @property
    def extra_spend(self) -> Quantity:
        """Change in spend in dollars.

        Equation: delegated spend minus single-controller spend.
        """
        return self.spend(self.delegated) - self.spend(self.single)

    @property
    def extra_on_time(self) -> int:
        """Change in the number of timely acceptances.

        Equation: delegated on-time count minus single-controller on-time count.
        """
        return self.delegated.on_time - self.single.on_time

    @property
    def marginal_on_time_cost(self) -> Quantity:
        """Dollars per additional timely acceptance when counts differ.

        Equation: change in spend / change in timely count.
        """
        return self.extra_spend / self.extra_on_time

    @property
    def cost_ratio(self) -> float:
        """Relative cost per accepted task.

        Equation: delegated cost per acceptance / single-controller cost per acceptance.
        """
        return (self.cost_per_accepted(self.delegated) / self.cost_per_accepted(self.single)).to("").magnitude

    @property
    def discard_share(self) -> float:
        """Fraction of the team's bill spent on abandoned work.

        Equation: discarded delegated spend / total delegated spend.
        """
        return (self.discarded(self.delegated) / self.spend(self.delegated)).to("").magnitude


class ResidualViolationScenario(BaseScenario):
    """An agent can propose a forbidden action at any step.

    A low rate per step can still affect many long runs. Read ``violating_per_day`` for the number
    of affected runs. A run counts once even if it contains several violations.

    Notes
    -----
    Equation: trajectory risk = one minus the chance that every step avoids a violation.

    Assumptions: Steps have equal independent risks.

    Excludes: Whether a proposal reaches execution.

    References
    ----------
    Derivation: Only a run with no violations escapes the daily count.
    See ``mlsysim.physics.agents.calc_unchecked_success``.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> scenario = Scenarios.ResidualViolationsFiftyTurns
    >>> value = scenario.trajectory_violation
    >>> round(float(value), 3)
    0.049
    """

    __module__ = "mlsysim.engine.scenario_types"
    step_violation: float  # per-step rate of violating proposals that training leaves
    horizon: int  # steps per trajectory
    trajectories_per_day: int

    @property
    def trajectory_violation(self) -> float:
        """Probability of any violating proposal in a run.

        Equation: ``1 - (1 - step risk)^horizon``.
        """
        from ...physics.agents import calc_unchecked_success

        return 1 - calc_unchecked_success(1 - self.step_violation, self.horizon)

    @property
    def violating_per_day(self) -> float:
        """Expected affected runs per day.

        Equation: daily runs times trajectory violation probability.
        """
        return self.trajectory_violation * self.trajectories_per_day


class ShortenedWindowScenario(BaseScenario):
    """A monitor uses a shorter window to report changes sooner.

    The shorter window collects fewer samples. Read ``interval_widening`` for the resulting
    uncertainty penalty. Interval width grows more slowly than the inverse of the retained time.

    Notes
    -----
    Equation: interval width scales with the inverse square root of sample count.

    Assumptions: Independent samples arrive at a steady rate with unchanged variance.

    Excludes: Correlation and changes in confidence level.

    References
    ----------
    Derivation: Half-width changes by 1/sqrt(window_share) when independent sample count is
    proportional to window length. This is declared scenario accounting rather than a fitted
    empirical law.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> scenario = Scenarios.HalvedHealthWindow
    >>> value = scenario.interval_widening
    >>> round(float(value), 3)
    1.414
    """

    __module__ = "mlsysim.engine.scenario_types"
    window_share: float  # fraction of the original observation period retained

    @property
    def interval_widening(self) -> float:
        """Factor by which the confidence interval widens.

        Equation: reciprocal of the square root of the retained window fraction.
        """
        return 1 / _math.sqrt(self.window_share)


class CounterfactualSearchScenario(BaseScenario):
    """An investigator replays alternative actions to locate a failure.

    Every extra step multiplies the possible histories. Intermediate checks can narrow the search to
    the interval where the failure first appears. Read ``window_search_time`` for the cost of trying
    all paths in that interval.

    Notes
    -----
    Equation: paths = choices per step raised to the number of steps.

    Assumptions: Every path costs the same to replay and replays run serially.

    Excludes: Pruning impossible histories and running checks.

    References
    ----------
    Derivation: Leaf paths number ``branching**depth``; serial replay time is checked-window
    path count times time per path. This is declared scenario accounting rather than a
    fitted empirical law.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> scenario = Scenarios.CheckedWindowBlameSearch
    >>> value = scenario.full_paths
    >>> round(float(value), 3)
    1.2676506002282294e+30
    """

    __module__ = "mlsysim.engine.scenario_types"
    branching: int  # candidate actions per step
    horizon: int  # steps in the task
    window: int  # steps between intermediate checks
    replay_time: Quantity  # time per replayed check

    @property
    def full_paths(self) -> int:
        """Complete paths through the task.

        Equation: branching factor raised to the full horizon.
        """
        return self.branching**self.horizon

    @property
    def full_exponent(self) -> float:
        """Order of magnitude of the full path count.

        Equation: base-ten logarithm of the path count.
        """
        return _math.log10(self.full_paths)

    @property
    def window_paths(self) -> int:
        """Paths between successive checks.

        Equation: branching factor raised to the window length.
        """
        return self.branching**self.window

    @property
    def window_search_time(self) -> Quantity:
        """Minutes to replay all paths in one window.

        Equation: window path count times duration per replay.
        """
        return (self.window_paths * self.replay_time).to("minute")


class SerialTailExposureScenario(BaseScenario):
    """An agent waits for several model calls in sequence.

    Each call gives a rare slowdown another chance to occur. Read ``any_tail`` for the chance of
    seeing one or more slow calls. This alone cannot tell you how late the entire task will finish.

    Notes
    -----
    Equation: chance of any slowdown = one minus the probability all calls stay within their
    thresholds.

    Assumptions: Calls have independent and equal chances of crossing their own thresholds.

    Excludes: Common congestion and the magnitude of each delay.

    References
    ----------
    Derivation: Multiply the probabilities of ordinary calls and subtract the product from unity.
    See ``mlsysim.physics.agents.calc_independent_success``.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> scenario = Scenarios.ThirtyCallTailExposure
    >>> value = scenario.any_tail
    >>> round(float(value), 3)
    0.26
    """

    __module__ = "mlsysim.engine.scenario_types"
    calls: int
    tail_probability: float  # 0.01 for a 99th percentile

    @property
    def any_tail(self) -> float:
        """Probability of at least one slow call.

        Equation: ``1 - (1 - tail probability)^calls``.
        """
        from ...physics.agents import calc_independent_success

        return calc_independent_success(self.tail_probability, self.calls)
