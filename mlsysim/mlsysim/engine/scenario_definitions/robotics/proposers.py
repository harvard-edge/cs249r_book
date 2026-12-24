"""Start with ``VlaEvaluationScenario`` to time a vision-language-action model that turns images
and a prompt into movement. Then count tokens and cached history, compare decoders and weight
formats, and check whether the models share enough bandwidth to keep up with a moving part.
"""

from __future__ import annotations
from typing import Any, Dict, Optional
from ....core.types import Quantity
from ..base import BaseScenario
from mlsysim.core._rounding import at_most


class VlaEvaluationScenario(BaseScenario):
    """A robot reads images and instructions to propose an action.

    In serial decoding, the input pass (prefill) produces the first action token. Each remaining
    token needs another pass through the weights. Parallel decoding puts all action positions
    into prefill. The larger pass can save enough weight reads to reduce ``result.t_total``.

    Notes
    -----
    Equation: add prefill time and the time for any separate decode passes. Each pass takes the
    longer of the arithmetic time and the time to read the weights.

    Assumptions: The machine supplies defaults for omitted settings. Compute utilization
    and memory efficiency stay constant.

    Excludes: Vision encoding, attention and cache reads during serial decode, queueing and
    actuator motion.

    References
    ----------
    Derivation: ``VlaEvaluationModel`` computes time in ms for input processing and action
    generation.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.IntentModelEvaluationFp16
    >>> round(float(case.bytes_per_param.to('B/param').magnitude), 3)
    2.0
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    machine: Any  # EmbodiedMobileManipulator
    weight_bytes_per_param: Optional[Quantity] = None  # default: the deployed precision
    input_tokens: Optional[int] = None  # default: machine.intent_input_tokens
    action_tokens: Optional[int] = None  # default: the model's action dimension
    parallel_decode: Optional[bool] = None  # default: machine.intent_parallel_decode

    @property
    def bytes_per_param(self) -> Quantity:
        """Stored weight bytes per parameter, taking the machine's deployed format unless
        overridden.

        Equation: use the override if present, otherwise the machine's weight format.
        """
        return (
            self.machine.intent_weight_bytes_per_param
            if self.weight_bytes_per_param is None
            else self.weight_bytes_per_param
        )

    @property
    def tokens_in(self) -> int:
        """Input-token count, taking the deployed machine setting unless explicitly overridden.

        Equation: use the override or the machine's input count.
        """
        return self.machine.intent_input_tokens if self.input_tokens is None else self.input_tokens

    @property
    def tokens_out(self) -> int:
        """Output-token count, taking the model's action dimension unless explicitly overridden.

        Equation: use the override or the number of action components.
        """
        return self.machine.intent_model.action_dim if self.action_tokens is None else self.action_tokens

    @property
    def result(self):
        """Time in ms for input processing and action generation.

        Equation: evaluation time equals prefill time plus decode time.
        """
        from ...solvers import VlaEvaluationModel

        rm = self.machine
        parallel = rm.intent_parallel_decode if self.parallel_decode is None else self.parallel_decode
        return VlaEvaluationModel().solve(
            rm.intent_model,
            rm.brain_soc,
            self.bytes_per_param,
            self.tokens_in,
            self.tokens_out,
            rm.dram_efficiency,
            rm.intent_compute_utilization,
            parallel_decode=parallel,
        )


class RateTargetScenario(BaseScenario):
    """A robot needs a fresh proposal at every update.

    Decoding claims part of each period before any time can be allocated to reading images. If
    decoding alone overruns, even removing every input token cannot meet the target. The sign of
    ``slack`` tells you about the time left in each period.

    Notes
    -----
    Equation: subtract total evaluation time from the reciprocal of the update rate.

    Assumptions: One fresh evaluation must complete per period without pipelining. Prefill time
    scales linearly for the token-budget approximation.

    Excludes: Overlap across evaluations, nonlinear prefill scaling, and clamping a negative
    token budget to zero.

    References
    ----------
    Derivation: ``slack`` follows from a serial schedule for prefill and decoding.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.IntentModelFiveHertz
    >>> round(float(case.period.to('ms').magnitude), 3)
    200.0
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    evaluation: VlaEvaluationScenario  # model pass to time
    target_rate: Quantity  # required evaluations per second

    @property
    def period(self) -> Quantity:
        """Required interval between fresh evaluations in milliseconds, inverse of target rate.

        Equation: reciprocal of target frequency.
        """
        return (1 / self.target_rate).to("ms")

    @property
    def fits(self) -> bool:
        """True if a fresh evaluation finishes within the period.

        Equation: evaluation time ≤ period.
        """
        return at_most(self.evaluation.result.t_total, self.period)

    @property
    def slack(self) -> Quantity:
        """Spare time in ms, negative when the evaluation runs late.

        Equation: period minus evaluation time.
        """
        return (self.period - self.evaluation.result.t_total).to("ms")

    @property
    def slack_fraction(self) -> float:
        """Remaining period as a dimensionless share, which may be negative.

        Equation: slack / period.
        """
        return (self.slack / self.period).to("").magnitude

    @property
    def prefill_budget(self) -> Quantity:
        """Milliseconds available to prefill after reserving the modeled decode duration.

        Equation: period minus decode time.
        """
        return (self.period - self.evaluation.result.t_decode).to("ms")

    @property
    def token_fraction(self) -> float:
        """Affordable share of the current prefill work, dimensionless and unclipped.

        Equation: prefill budget / current prefill time.
        """
        return (self.prefill_budget / self.evaluation.result.t_prefill).to("").magnitude

    @property
    def tokens_within(self) -> float:
        """Estimated prefill positions that fit, possibly fractional or negative.

        Equation: current prefill positions × allowed prefill fraction. For parallel decoding,
        subtract the action positions from this total to find room for input tokens.
        """
        return self.token_fraction * self.evaluation.result.prefill_tokens


class VlaTokenBudgetScenario(BaseScenario):
    """A robot divides each camera view into square patches.

    Smaller patches show finer detail but increase the token count along both image axes. The
    memory calculation uses the configured context length, which can differ from the count of
    incoming tokens. ``total_tokens`` gives the count before rounding.

    Notes
    -----
    Equation: add prompt and state tokens to the number of complete patches across all views.

    Assumptions: Views are square, one token represents each complete patch, and keys and values
    use full hidden width.

    Excludes: Image encoder intermediates, grouped-query or compressed caches, padding patches,
    and runtime workspace.

    References
    ----------
    Derivation: ``total_tokens`` follows from counting complete patches and adding nonvisual
    inputs.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.ThreeViewVlaTokens
    >>> round(float(case.patches_per_view), 3)
    256.0
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    model: Any  # EmbodiedWorkload (layers, hidden width)
    views: int  # simultaneous camera images
    frame_px: int  # pixels along an image side
    patch_px: int  # pixels along a patch side
    prompt_tokens: int
    state_tokens: int
    context_tokens: int  # context length for memory accounting
    element_bytes: Quantity  # bytes per stored activation, key, or value

    @property
    def patches_per_view(self) -> int:
        """Patch-token count per square view, discarding pixels outside complete patches.

        Equation: complete patches per side squared.
        """
        return (self.frame_px // self.patch_px) ** 2

    @property
    def patches_per_side(self) -> int:
        """Complete patches along one image side, using integer division.

        Equation: round down image side / patch side.
        """
        return self.frame_px // self.patch_px

    @property
    def visual_tokens(self) -> int:
        """Visual-token count across all views, one token per complete square patch.

        Equation: views × patches per view.
        """
        return self.views * self.patches_per_view

    @property
    def total_tokens(self) -> int:
        """Combined visual, prompt, and state token count before context rounding.

        Equation: visual tokens plus prompt and state tokens.
        """
        return self.visual_tokens + self.prompt_tokens + self.state_tokens

    @property
    def single_view_tokens(self) -> int:
        """Patch and prompt tokens for a single view, excluding state.

        Equation: patches per view plus prompt tokens.
        """
        return self.patches_per_view + self.prompt_tokens

    @property
    def embedding_memory(self) -> Quantity:
        """Embedding-state memory in MB for the stated context and model hidden width.

        Equation: context length × hidden width × bytes per element.
        """
        return (self.context_tokens * self.model.hidden_dim * self.element_bytes).to("MB")

    @property
    def kv_per_token(self) -> Quantity:
        """Full-width key and value storage per token in bytes across every layer.

        Equation: layers × hidden width × bytes per element for both keys and values.
        """
        return (2 * self.model.layers * self.model.hidden_dim * self.element_bytes).to("byte")


class KvHistoryScenario(BaseScenario):
    """A robot keeps past observations in its attention cache.

    Each step stores keys and values for every layer alongside a shared copy of the weights.
    Sampling more often grows the cache even when the history covers the same span of time.
    ``combined_share`` gives the fraction of processor memory occupied.

    Notes
    -----
    Equation: divide weights plus full history bytes by processor memory capacity.

    Assumptions: Frames retain the full declared context independently. History rate and window
    use compatible units.

    Excludes: Cache sharing between frames, eviction policy, activations, allocator reserve, and
    memory-access latency.

    References
    ----------
    Derivation: ``combined_share`` follows from counting independent copies of each cached
    context.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.ThreeViewKvHistory
    >>> round(float(case.frames), 3)
    50.0
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    tokens: VlaTokenBudgetScenario  # per-step token and storage counts
    machine: Any  # EmbodiedMobileManipulator (module memory, intent model)
    history_window: Quantity  # time retained (s)
    history_rate: Quantity  # samples per second
    weight_bytes_per_param: Quantity  # the stored weights the history sits beside

    @property
    def frames(self) -> int:
        """Retained frame count, rounding history duration times sampling rate.

        Equation: round the product of history duration and sampling rate.
        """
        return round((self.history_window * self.history_rate).to("").magnitude)

    @property
    def kv_per_frame(self) -> Quantity:
        """Visual key-value memory per multi-view frame in MB.

        Equation: visual tokens × cache bytes per token.
        """
        return (self.tokens.kv_per_token * self.tokens.visual_tokens).to("MB")

    @property
    def kv_per_step(self) -> Quantity:
        """Key-value memory for the full declared context of one step in MB.

        Equation: context length × cache bytes per token.
        """
        return (self.tokens.kv_per_token * self.tokens.context_tokens).to("MB")

    @property
    def visual_history(self) -> Quantity:
        """Retained visual-only key-value history in GB.

        Equation: frames × visual cache per frame.
        """
        return (self.kv_per_frame * self.frames).to("GB")

    @property
    def history(self) -> Quantity:
        """Retained full-context key-value history in GB.

        Equation: frames × full cache per step.
        """
        return (self.kv_per_step * self.frames).to("GB")

    @property
    def weights(self) -> Quantity:
        """Intent-model weight memory in GB at the stipulated storage precision.

        Equation: parameters × stored bytes per parameter.
        """
        return (self.machine.intent_model.parameters * self.weight_bytes_per_param).to("GB")

    @property
    def combined(self) -> Quantity:
        """Weights and full history in GB, excluding workspace.

        Equation: weight storage plus full history.
        """
        return (self.weights + self.history).to("GB")

    @property
    def module_memory(self) -> Quantity:
        """Application-processor memory capacity in GB from the hardware specification.

        Equation: use the application processor's installed capacity.
        """
        return self.machine.brain_soc.memory.capacity.to("GB")

    @property
    def combined_share(self) -> float:
        """Fraction of application-processor memory occupied by weights and retained history.

        Equation: combined storage / installed capacity.
        """
        return (self.combined / self.module_memory).to("").magnitude


class DecoderFamiliesScenario(BaseScenario):
    """Different decoders turn the same observation into a sequence of actions.

    A shorter token sequence can save repeated passes through the model. A separate action
    network can also make several passes, but each pass reads its own weights. Compare the times
    in ``result`` for the same sequence of movements.

    Notes
    -----
    Equation: each sequence costs the shared input pass plus the decoder's work.

    Assumptions: The decoders use the same input and action horizon.

    Excludes: Differences in action quality.

    References
    ----------
    Derivation: ``DecoderFamiliesModel`` computes time in ms per action sequence for each
    decoder.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.IntentBackboneDecoderFamilies
    >>> round(float(case.result.binned_tokens), 3)
    112.0
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    backbone: VlaEvaluationScenario  # shared input model and processor
    fast_tokens: int  # compressed action tokens per sequence
    expert_params: Quantity  # parameters in the action network
    expert_steps: int  # action network passes per sequence
    expert_bytes_per_param: Quantity
    kv_bytes_per_value: Quantity

    @property
    def result(self):
        """Time in ms per action sequence for each decoder.

        Equation: each sequence costs the shared input pass plus the decoder's work.
        """
        from ...solvers import DecoderFamiliesModel

        b = self.backbone
        rm = b.machine
        return DecoderFamiliesModel().solve(
            rm.intent_model,
            rm.brain_soc,
            b.bytes_per_param,
            b.tokens_in,
            rm.dram_efficiency,
            rm.intent_compute_utilization,
            rm.chunk_horizon,
            rm.intent_model.action_dim,
            self.fast_tokens,
            self.expert_params,
            self.expert_steps,
            self.expert_bytes_per_param,
            self.kv_bytes_per_value,
            rm.chunk_period,
        )


class ProposerTrafficScenario(BaseScenario):
    """Two models read their weights over the same memory bus.

    One proposes an intent and the other a sequence of movements. Each can fit alone while their
    combined reads exceed the available bandwidth. ``result`` compares their combined demand
    with sustained bandwidth.

    Notes
    -----
    Equation: sum each model's bytes per read times its reads per second.

    Assumptions: The models share the machine's memory bandwidth.

    Excludes: Activations and competing camera traffic.

    References
    ----------
    Derivation: ``ProposerTrafficModel`` computes weight traffic in bytes per second and its
    share of bandwidth.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.WarehouseProposerTraffic
    >>> round(float(case.result.sustained_bandwidth.to('GB/s').magnitude), 3)
    142.8
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    machine: Any  # EmbodiedMobileManipulator
    fp16_bytes_per_param: Quantity  # reference weight storage for bus traffic

    @property
    def result(self):
        """Weight traffic in bytes per second and its share of bandwidth.

        Equation: sum each model's bytes per read times its reads per second.
        """
        from ...solvers import ProposerTrafficModel

        return ProposerTrafficModel().solve(self.machine, self.fp16_bytes_per_param)


class EvidenceHorizonScenario(BaseScenario):
    """A conveyor carries a part away from its last observed position.

    Tracking compensates for belt motion but leaves slip. A long action sequence can outlast the
    observation that justified it, especially if inference consumes much of the available time.
    Compare the age at replacement with ``result.horizon``.

    Notes
    -----
    Equation: untracked travel grows with belt speed times elapsed time while slip grows with
    time squared.

    Assumptions: Slip acceleration and renewal rate use site and machine defaults unless
    overridden.

    Excludes: A measured grasp-success probability or a certified stopping/control guarantee.

    References
    ----------
    Derivation: ``EvidenceHorizonModel`` computes the validity window and renewal period in ms.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.ConveyorMugEvidenceHorizon
    >>> round(float(case.a_slip.to('m/s²').magnitude), 3)
    0.5
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    site: Any  # EmbodiedSiteScenario (conveyor, tolerance, initial error, slip)
    machine: Any  # EmbodiedMobileManipulator (chunk schedule)
    slip_acceleration: Optional[Quantity] = None  # default: the site's residual slip
    chunk_rate: Optional[Quantity] = None  # default: the machine's renewal rate

    @property
    def a_slip(self) -> Quantity:
        """Residual acceleration of the part relative to the belt in m/s².

        Equation: use the override or the site's slip acceleration.
        """
        return self.site.a_conveyor_slip if self.slip_acceleration is None else self.slip_acceleration

    @property
    def renewal_rate(self) -> Quantity:
        """Fresh action sequences requested per second.

        Equation: use the override or the machine's chunk frequency.
        """
        return self.machine.chunk_rate if self.chunk_rate is None else self.chunk_rate

    @property
    def result(self):
        """The validity window and renewal period in ms.

        Equation: untracked travel grows with belt speed times elapsed time while slip grows
        with time squared.
        """
        from ...solvers import EvidenceHorizonModel

        rm = self.machine
        return EvidenceHorizonModel().solve(
            self.site.grasp_tolerance,
            self.site.grasp_initial_error,
            self.site.v_conveyor,
            self.a_slip,
            self.renewal_rate,
            rm.chunk_step,
            rm.chunk_horizon,
            rm.chunk_inference_latency,
        )


class WeightOnlyQuantizationScenario(BaseScenario):
    """A robot runs the same model with different weight formats.

    Smaller weights save traffic but each group may need a scale. Compare the timing gain with
    ``score_drop`` because faster inference can change the quality of the action.
    ``measured_speedup`` gives the ratio of measured times.

    Notes
    -----
    Equation: divide the reference measurement by the deployed measurement.

    Assumptions: Every label names the same workload and hardware configuration across modeled
    and measured mappings. Group size and bit widths are positive.

    Excludes: A universal quantization speedup, statistical uncertainty in measurements, and
    automatic quality validation.

    References
    ----------
    Derivation: ``measured_speedup`` follows from the supplied timing pair for the same
    workload.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.OpenVlaOrinQuantization
    >>> round(float(case.measured_speedup), 3)
    2.5
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    formats: Dict[str, VlaEvaluationScenario]  # label to model configuration
    measured: Dict[str, Quantity]  # label to observed latency (ms)
    scores: Dict[str, float]  # format label to task score
    deployed: str  # label of the deployed format
    reference: str  # label of the 16-bit reference format
    group_size: int  # weights sharing a scale
    scale_bits: int  # bits per shared scale
    weight_bits: int  # payload bits per weight

    def computed(self, label: str) -> Quantity:
        """Predicted evaluation time in ms for the selected format.

        Equation: prefill plus decode time for this format.
        """
        return self.formats[label].result.t_total

    def gap(self, label: str) -> float:
        """Signed fractional latency error relative to the supplied measurement for the same label.

        Equation: (modeled time minus measured time) / measured time.
        """
        return ((self.computed(label) - self.measured[label]) / self.measured[label]).to("").magnitude

    @property
    def measured_speedup(self) -> float:
        """Measured speedup of the deployed format as a ratio.

        Equation: reference time / deployed time using the supplied measurements.
        """
        return (self.measured[self.reference] / self.measured[self.deployed]).to("").magnitude

    @property
    def score_drop(self) -> float:
        """Reference task score minus deployed task score, in the supplied score's units.

        Equation: reference score minus deployed score.
        """
        return self.scores[self.reference] - self.scores[self.deployed]

    @property
    def scale_overhead(self) -> float:
        """Scale-storage bits per weight divided by payload bits per weight, a fractional overhead.

        Equation: scale bits / (weights per group × bits per weight).
        """
        return self.scale_bits / self.group_size / self.weight_bits
