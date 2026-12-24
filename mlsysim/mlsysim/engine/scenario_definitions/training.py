"""What training costs, from one matrix product to a fleet running an entire job.

Start with ``DenseLayerScenario``. A batch reads the matrix once, yet every example
brings fresh inputs and outputs. The convolution, recurrent and network cases follow
the same distinction between arithmetic and bytes moved.

Training also keeps values for the backward pass. ``TrainingStateFitScenario`` separates
the arrays that persist from those that grow with the batch. The activation, sharding
and pipeline cases show what a device can rebuild or share and how long it waits.
``TrainingRunScenario`` connects sustained throughput to elapsed time.

Other cases follow a local update through personalization, upload and private training.
For preference training, start with ``TargetMaskScenario`` to see which tokens contribute
to loss. The rollout cases follow generated answers through scoring, sandbox resets
and verification.

Public compatibility imports remain in ``mlsysim.engine.scenario_types``.
"""

from __future__ import annotations
from typing import Dict, List, Optional
from ...core.types import Quantity
from ...core.units import Q_
from ...hardware.types import HardwareNode
from ...models.types import Workload
from ...systems.types import Fleet
from ...datasets.types import DatasetProfile
from ...physics.memory import FLASH_ATTENTION_ROW_STATISTICS
from ...physics.layers import calc_separable_cost_fraction as _separable_fraction
from .base import BaseScenario
from .optimization import SelfContainedReplicaScenario
from mlsysim.core._rounding import at_most, floor_count


class TrainingRunScenario(BaseScenario):
    """A fleet trains a language model from scratch.

    Each accelerator delivers only part of its peak rate. Coordination costs another share. Follow
    ``result`` from ideal compute time to elapsed time to see why later delays also extend earlier
    ones.

    Notes
    -----
    Equation: ``TrainingRunModel`` estimates 6 FLOPs per active parameter per training token for the
    forward product and both gradient products. It ignores recorded work, divides estimated work
    by fleet peak rate and both efficiencies, then compounds the overheads.

    Assumptions: Efficiency stays constant throughout the run.

    Excludes: Changing utilization and overlapping overheads.

    References
    ----------
    Implementation reference: ``mlsysim.solvers.TrainingRunModel``.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.Gpt3PretrainingFrontier8K
    >>> type(case.result).__name__
    'TrainingRunResult'
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    workload: Workload
    fleet: Fleet
    precision: str = "fp8"
    local_efficiency: float  # fraction of peak sustained on one device
    scaling_efficiency: float  # fraction of ideal fleet throughput retained
    overheads: Dict[str, float]  # applied in order, each to the subtotal before it

    @property
    def result(self):
        """Elapsed time in hours.

        Equation: Divide peak time by both efficiencies, then apply each overhead to the running
        total.
        """
        from ..solvers import TrainingRunModel

        return TrainingRunModel().solve(
            self.workload, self.fleet, self.local_efficiency, self.scaling_efficiency, self.overheads, self.precision
        )


class TrainingStateScenario(BaseScenario):
    """A model trained with Adam occupies several arrays on each device.

    Splitting a layer divides its weights among devices. Replicating the layer can duplicate those
    weights again. Compare the shards in ``result`` before adding the space for saved activations.

    Notes
    -----
    Equation: ``TrainingStateModel`` divides FP16 weights and gradients, an FP32 master copy and
    FP32 Adam moments among layer shards. The master copy preserves small updates. Adam tracks the
    running averages of gradients and squared gradients. Replicas can share the moments.

    Assumptions: Shards have equal sizes.

    Excludes: Temporary buffers and allocator overhead.

    References
    ----------
    Implementation reference: ``mlsysim.solvers.TrainingStateModel``.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.Gpt3TrainingStateTp8
    >>> type(case.result).__name__
    'TrainingStateResult'
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    workload: Workload
    tp_size: int  # devices sharing each layer
    dp_size: int  # replicas processing different examples
    activations: Quantity  # stated total for the whole model

    @property
    def result(self):
        """Training state and shard sizes in bytes.

        Equation: Divide weights, gradients, master weights and both moments by their respective
        owner counts.
        """
        from ..solvers import TrainingStateModel

        return TrainingStateModel().solve(self.workload, self.tp_size, self.dp_size, self.activations)


class SustainedThroughputScenario(BaseScenario):
    """A training job runs below the rate used to reserve its devices.

    The example reserves 1,000 GPU-hours at peak. The devices sustain 40% of peak, so
    ``required_device_hours`` rises to 2,500 GPU-hours. Every operation runs at the lower rate,
    which is why the reservation grows in inverse proportion to throughput.

    Notes
    -----
    Equation: Planned device-hours / sustained fraction.

    Assumptions: The work budget is fixed and the positive sustained fraction scales delivered
    arithmetic capacity uniformly.

    Excludes: Changes to algorithmic work and time-varying utilization are absent.

    References
    ----------
    Derivation: A slower device completes fewer operations per hour, so the same work takes longer.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.PeakPlannedTrainingBudget
    >>> round(case.required_device_hours, 4)
    2500.0
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    planned_device_hours: float
    sustained_fraction: float

    @property
    def required_device_hours(self) -> float:
        """Reservation in device-hours at the sustained rate.

        Equation: Planned device-hours / sustained fraction.
        """
        return self.planned_device_hours / self.sustained_fraction

    @property
    def stretch(self) -> float:
        """Time relative to the peak-rate plan.

        Equation: Reciprocal of the sustained fraction.
        """
        return 1 / self.sustained_fraction


class ScalingOverheadScenario(BaseScenario):
    """Workers spend part of each training step coordinating.

    The plan assumes that all the time goes to computation. ``realized_speedup`` discounts the plan
    by the fraction of the longer step spent waiting.

    Notes
    -----
    Equation: Planned speedup times the useful fraction of the scaled step.

    Assumptions: The overhead fraction describes the scaled step, so the useful fraction multiplies
    the ideal speedup.

    Excludes: An overhead fraction measured against baseline time cannot be substituted unchanged.

    References
    ----------
    Derivation: The useful share of elapsed time scales the ideal processing rate.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.CoordinationOverheadExample
    >>> round(case.realized_speedup, 4)
    1.8
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    planned_speedup: float
    overhead_fraction: float

    @property
    def realized_speedup(self) -> float:
        """Speedup relative to the original job.

        Equation: Planned speedup times the share left after overhead.
        """
        return self.planned_speedup * (1 - self.overhead_fraction)


class PowerLawScenario(BaseScenario):
    """More compute reduces one part of the training loss.

    A power law makes equal resource multiples remove equal fractions of the remaining term. At a
    small exponent even halving that term can be expensive. Read ``halving_multiple`` for the
    resource cost.

    Notes
    -----
    Equation: Resource multiple raised to the negative exponent.

    Assumptions: The reducible term obeys a fixed positive power-law exponent. Optional resource and
    reduction inputs must be supplied for their properties.

    Excludes: Irreducible loss floors and extrapolation failure are not modeled.

    References
    ----------
    Derivation: Dividing final loss by initial loss cancels the coefficient of the power law.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.KaplanTenPercentLowerLoss
    >>> round(case.halving_multiple, 4)
    1048576.0
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    exponent: float
    # Optional: a fractional reduction of the term. The
    # resource multiple that buys it is ``reduction_multiple``.
    loss_reduction: Optional[float] = None  # desired fraction removed
    # Optional: a resource multiple. The term falls to
    # ``multiple_factor`` of its value, a fractional reduction ``multiple_reduction``.
    resource_multiple: Optional[float] = None

    @property
    def multiple_factor(self) -> float:
        """Fraction of the reducible loss remaining.

        Equation: Resource multiple raised to the negative exponent.
        """
        from ...physics.scaling import calc_power_law_factor

        return calc_power_law_factor(self.resource_multiple, self.exponent)

    @property
    def multiple_reduction(self) -> float:
        """Fraction of the term removed.

        Equation: One minus the remaining fraction.
        """
        return 1 - self.multiple_factor

    @property
    def halving_multiple(self) -> float:
        """Resource factor needed to halve the term.

        Equation: Raise two to the reciprocal exponent.
        """
        from ...physics.scaling import calc_halving_multiple

        return calc_halving_multiple(self.exponent)

    @property
    def reduction_multiple(self) -> float:
        """Resource factor for the requested saving.

        Equation: Raise the desired remaining fraction to the negative reciprocal exponent.
        """
        from ...physics.scaling import calc_loss_reduction_compute_multiple

        return calc_loss_reduction_compute_multiple(self.exponent, self.loss_reduction)


class PublishedRunScenario(BaseScenario):
    """A published run reports work and time across many accelerators.

    Divide the work among all the accelerator-hours to get ``achieved_rate``. A fast fleet can still
    have a low ``peak_fraction`` because each device contributes only part of its advertised rate.

    Notes
    -----
    Equation: Training FLOPs / total accelerator time.

    Assumptions: Published workload fields and externally supplied accelerator-time describe the
    same training run. The fallback work estimate uses parameter-token accounting.

    Excludes: Facility cooling and changes in device power during the run.

    References
    ----------
    Derivation: Each device contributes its running time to the denominator of the fleet average.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.Gpt3PublishedRun
    >>> str(case.training_operations)
    '3.14×10²³ flop'
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    workload: Workload
    accelerator: HardwareNode  # the part the run used, for its peak rate
    accelerator_hours: Optional[Quantity] = None  # sum of device running times in hours
    device_power: Optional[Quantity] = None  # average watts per device

    @property
    def training_operations(self) -> Quantity:
        """Training work in FLOPs.

        Equation: Use recorded work when available, otherwise estimate work from active parameters
        and training tokens with calc_transformer_training_flops.
        """
        w = self.workload
        if w.training_ops is not None:
            return w.training_ops
        from ...physics.transformer import calc_transformer_training_flops

        return calc_transformer_training_flops(w.effective_compute_parameters, w.training_tokens).to("flop")

    @property
    def achieved_rate(self) -> Quantity:
        """Mean TFLOP/s per device.

        Equation: Divide work by supplied device-hours, or recorded work by reference device count
        times duration.
        """
        w = self.workload
        if self.accelerator_hours is not None:
            return (self.training_operations / self.accelerator_hours).to("TFLOP/s")
        n = w.training_accelerators_ref.to("count").magnitude
        return (w.training_ops / (n * w.training_days_ref)).to("TFLOP/s")

    @property
    def energy(self) -> Quantity:
        """Device energy in GWh, available only with explicit accelerator-hours and device power.

        Equation: Accelerator-hours times power per accelerator.
        """
        return (self.accelerator_hours * self.device_power).to("GWh")

    @property
    def peak_fraction(self) -> float:
        """Fraction of catalog peak delivered.

        Equation: Achieved rate / peak rate on one device.
        """
        return (self.achieved_rate / self.accelerator.compute.peak_flops).to("").magnitude


class ParallelLayoutScenario(BaseScenario):
    """A training job splits layers, stacks them into stages and replicates the pipeline.

    Splitting a layer reduces the work per device. More stages can leave devices waiting for a
    batch to arrive. Compare step time and state in ``result`` for layouts with the same
    ``n_devices``.

    Notes
    -----
    Equation: ``ParallelLayoutModel`` divides compute time by the busy fraction of the pipeline and
    adds exposed gradient exchange time. The time hidden is the smaller of useful compute time and
    the requested fraction of exchange time. Idle stages cannot hide transfers.

    Assumptions: Each replica uses the same layout. ``precision`` sets peak throughput and
    ``gradient_precision`` sizes transfers. Resident Adam state always uses FP16 weights and
    gradients with an FP32 master copy and moments.

    Excludes: Exchanges within split layers, transfers between stages and placement constraints.

    References
    ----------
    Implementation reference: ``mlsysim.solvers.ParallelLayoutModel``.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.Gpt3DataParallel1K
    >>> round(case.n_devices, 4)
    1024
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    workload: Workload
    tp_size: int = 1  # devices sharing each layer
    pp_size: int = 1  # stages per pipeline
    dp_size: int  # replicas processing different examples
    microbatches: int = 1  # per replica per update
    batch_tokens: float  # tokens per optimizer update
    flops_per_param_token: float
    accelerator: HardwareNode
    precision: str = "fp8"  # the compute precision whose peak sets the window
    local_efficiency: float  # share of peak before communication
    link_bandwidth: Quantity  # per-device data-parallel link
    overlap_fraction: float  # share of the AllReduce that may hide under compute
    gradient_precision: str = "fp16"  # gradient values sent between replicas
    window_resolution: Optional[Quantity] = None  # carry the compute window at this precision
    device_memory: Optional[Quantity] = None  # for the fewest devices that hold the state

    @property
    def n_devices(self) -> int:
        """Accelerators in the fleet layout.

        Equation: Tensor degree times pipeline stages times replicas.
        """
        return self.tp_size * self.pp_size * self.dp_size

    @property
    def result(self):
        """Step time in seconds and state in bytes per device.

        Equation: Combine local compute time, exposed communication and pipeline idle time.
        """
        from ..solvers import ParallelLayoutModel

        return ParallelLayoutModel().solve(
            self.workload,
            self.tp_size,
            self.pp_size,
            self.dp_size,
            self.microbatches,
            self.batch_tokens,
            self.flops_per_param_token,
            self.accelerator.compute.precision_flops[self.precision],
            self.local_efficiency,
            self.link_bandwidth,
            self.overlap_fraction,
            self.gradient_precision,
            self.window_resolution,
            self.device_memory,
        )


class ActivationMemoryScenario(BaseScenario):
    """A transformer saves intermediate values for the backward pass.

    Each new token adds a row and a column to every attention matrix. Selective replay rebuilds
    the softmax probabilities, dropout mask and probabilities after dropout. Compare
    ``score_activations`` with ``per_token_activations`` to see how much storage this frees and how
    much remains.

    Notes
    -----
    Equation: Saved segment inputs + activations for the segment being rebuilt.

    Assumptions: Transformer layers share geometry. Aggregate Korthikanti-style coefficients and
    explicit tensor line items are separate approximations. Segment sizes use integer division.

    Excludes: Allocator reserves, runtime workspaces, unequal layer shapes, and leftover segment
    layers are absent from the simple segment estimate.

    References
    ----------
    Derivation: Every segment keeps its input until replay. Only the segment being replayed needs
    its internal values at the same time.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.Gpt3ActivationsMicrobatch4
    >>> round(case.sequence, 4)
    2048
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    workload: Workload
    micro_batch: int  # sequences processed together
    seq_len: Optional[int] = None  # defaults to the model's context length
    # Optional: bytes per stored activation (2 for 16-bit),
    # and a stated normalization buffer per layer for the per-layer line items.
    precision_bytes: float = 2
    normalization_per_layer: Optional[Quantity] = None
    ffn_multiple: int = 4  # expanded width relative to hidden width
    # Optional: checkpoint the layers in this many equal
    # segments, keeping each segment's input and rebuilding one segment at a
    # time in the backward pass.
    checkpoint_segments: Optional[int] = None

    @property
    def sequence(self) -> int:
        """Tokens per sequence.

        Equation: Use the requested length or fall back to the model context.
        """
        return self.seq_len if self.seq_len is not None else self.workload.context_length

    # Korthikanti et al. Table 2 per layer, sbh(34 + 5as/h).
    @property
    def per_token_bytes_coefficient(self) -> float:
        """Linear storage in bytes per hidden value.

        Equation: 34 bytes per hidden value times the stored element width divided by the
        reference width of 2 bytes.
        """
        from ...physics.memory import KORTHIKANTI_PER_TOKEN_BYTES

        return KORTHIKANTI_PER_TOKEN_BYTES * self.precision_bytes / 2

    @property
    def score_bytes_coefficient(self) -> float:
        """Attention probabilities and mask in bytes per hidden value.

        Equation: Each query saves 5 bytes per key per head at the reference width of 2 bytes.
        Multiply by sequence length, head count and the element width ratio. Divide by hidden
        width to spread the bytes over the query's hidden values.
        """
        from ...physics.memory import KORTHIKANTI_SCORE_BYTES

        w = self.workload
        return KORTHIKANTI_SCORE_BYTES * w.heads * self.sequence / w.hidden_dim * self.precision_bytes / 2

    @property
    def score_share(self) -> float:
        """Fraction of saved bytes occupied by attention probabilities and the dropout mask.

        Equation: Score coefficient / sum of linear and score coefficients.
        """
        c = self.score_bytes_coefficient
        return c / (self.per_token_bytes_coefficient + c)

    @property
    def per_sequence_activations(self) -> Quantity:
        """Saved GB per sequence when attention matrices and masks are recomputed.

        Equation: Linear activation bytes / sequences in the microbatch.
        """
        return (self.per_token_activations / self.micro_batch).to("GB")

    # Segment checkpointing.
    @property
    def segment_layers(self) -> int:
        """Whole layers per segment.

        Equation: Divide layer count by segment count and round down.
        """
        return self.workload.layers // self.checkpoint_segments

    @property
    def segment_input(self) -> Quantity:
        """Hidden state in MB at one segment boundary.

        Equation: Microbatch sequences times tokens per sequence times hidden width times bytes per
        value.
        """
        return Q_(self._elements(self.workload.hidden_dim) * self.precision_bytes, "byte").to("MB")

    @property
    def segment_inputs(self) -> Quantity:
        """Storage in GB for all segment boundaries.

        Equation: Segment count times one boundary size.
        """
        return (self.checkpoint_segments * self.segment_input).to("GB")

    @property
    def live_segment(self) -> Quantity:
        """GB needed to rebuild the active segment.

        Equation: Linear activation bytes per layer times layers per segment.
        """
        return (self.per_token_activations / self.workload.layers * self.segment_layers).to("GB")

    @property
    def checkpointed_activations(self) -> Quantity:
        """Peak activation storage in GB during segment replay.

        Equation: Boundary storage + live segment storage.
        """
        return (self.segment_inputs + self.live_segment).to("GB")

    def checkpoint_memory_units(self, checkpoints: int) -> float:
        """Storage in layer equivalents for evenly spaced checkpoints.

        Equation: Checkpoint count + layer count / checkpoint count. This gives a saved input and
        a rebuilt layer equal weight. ``checkpointed_activations`` sizes them separately.
        """
        from ...physics.memory import calc_checkpoint_memory_units

        return calc_checkpoint_memory_units(self.workload.layers, checkpoints)

    def activations(self, strategy: str) -> Quantity:
        """Saved activation bytes for the chosen replay strategy.

        Equation: Full replay saves layer inputs. Selective replay keeps the linear term. Without
        replay, add the attention matrices and masks.
        """
        from ...physics.memory import calc_activation_memory

        w = self.workload
        return calc_activation_memory(
            w.layers,
            self.sequence,
            self.micro_batch,
            w.hidden_dim,
            n_heads=w.heads,
            precision_bytes=self.precision_bytes,
            strategy=strategy,
        )

    @property
    def per_token_activations(self) -> Quantity:
        """GB retained across the microbatch after discarding attention matrices and masks.

        Equation: Retain the linear term across all tokens and layers.
        """
        return self.activations("selective").to("GB")

    @property
    def score_activations(self) -> Quantity:
        """GB released by recomputing attention matrices and masks.

        Equation: Storage without replay minus storage with selective replay.
        """
        return (self.activations("none") - self.activations("selective")).to("GB")

    # Per-layer line items: the tensors a reader can name.
    def _elements(self, width) -> float:
        return self.micro_batch * self.sequence * width

    @property
    def projection_activations_per_layer(self) -> Quantity:
        """Saved projections in MB per layer.

        Equation: Sum the hidden-width query, key, value and output tensors.
        """
        return Q_(4 * self._elements(self.workload.hidden_dim) * self.precision_bytes, "byte").to("MB")

    @property
    def ffn_activations_per_layer(self) -> Quantity:
        """Expanded feed-forward tensor in MB per layer.

        Equation: Hidden tensor size times the feed-forward expansion factor.
        """
        return Q_(self._elements(self.ffn_multiple * self.workload.hidden_dim) * self.precision_bytes, "byte").to("MB")

    @property
    def score_activations_per_layer(self) -> Quantity:
        """Attention matrices and masks in MB per layer.

        Equation: Total attention matrix and mask bytes / layer count.
        """
        return (self.score_activations / self.workload.layers).to("MB")

    @property
    def line_items_per_layer(self) -> Quantity:
        """Named tensors in MB for one layer.

        Equation: Projections + feed-forward tensor + attention matrices and masks + optional
        normalization buffer.
        """
        norm = self.normalization_per_layer if self.normalization_per_layer is not None else Q_(0, "MB")
        return (
            self.projection_activations_per_layer
            + self.ffn_activations_per_layer
            + self.score_activations_per_layer
            + norm
        ).to("MB")

    @property
    def line_items_total(self) -> Quantity:
        """Named tensors in GB across the model.

        Equation: Per-layer subtotal times layer count.
        """
        return (self.line_items_per_layer * self.workload.layers).to("GB")

    @property
    def forward_equivalents(self) -> float:
        """Training work in forward passes.

        Equation: Training FLOPs per token / forward FLOPs per token.
        """
        from ...physics.transformer import calc_transformer_training_flops, calc_transformer_decode_flops

        p = self.workload.effective_compute_parameters
        return (calc_transformer_training_flops(p, 1) / calc_transformer_decode_flops(p, 1)).to("").magnitude

    @property
    def recompute_forward_equivalents(self) -> float:
        """Work with full replay in forward passes.

        Equation: Ordinary training work times the ratio of replay to ordinary work.
        """
        return self.forward_equivalents * (1 + self.recompute_overhead)

    @property
    def recompute_overhead(self) -> float:
        """Fractional increase in work from full replay.

        Equation: Extra FLOPs / ordinary training FLOPs.
        """
        from ...physics.transformer import calc_transformer_training_flops

        p = self.workload.effective_compute_parameters
        full = calc_transformer_training_flops(p, 1, activation_checkpointing=True)
        base = calc_transformer_training_flops(p, 1)
        return (full / base).to("").magnitude - 1


class ZeroShardingScenario(BaseScenario):
    """Replicas share the memory cost of training with Adam.

    ZeRO first divides optimizer state among devices. Sharing gradients and then weights saves
    more space, but a device may have to fetch weights before using them. ``result.stage_state``
    counts persistent arrays only. ``result.zero3_total_per_device`` adds local activations, which
    count as zero unless supplied.

    Notes
    -----
    Equation: ``ZeroShardingModel`` counts each replicated array in full and divides each sharded
    array by the device count.

    Assumptions: Devices own equal shares and retain local activations.

    Excludes: Uneven partitions and allocator overhead.

    References
    ----------
    Implementation reference: ``mlsysim.solvers.ZeroShardingModel``.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.Llama2_7B_ZeroStages64
    >>> type(case.result).__name__
    'ZeroShardingResult'
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    workload: Workload
    n_devices: int
    activations: Optional[ActivationMemoryScenario] = None
    activation_strategy: str = "full"
    link_bandwidth: Optional[Quantity] = None  # bytes per second

    @property
    def result(self):
        """State in bytes per device by ZeRO stage.

        Equation: Add replicated arrays in full and divide shared arrays by device count.
        """
        from ..solvers import ZeroShardingModel

        act = None if self.activations is None else self.activations.activations(self.activation_strategy)
        return ZeroShardingModel().solve(self.workload, self.n_devices, act, self.link_bandwidth)


class DataParallelScaleOutScenario(BaseScenario):
    """A job profiled on one device spreads across several nodes.

    Each replica processes its own examples but must exchange gradients before the update.
    Accumulating gradients spreads that exchange over more local work. Read ``result`` for the time
    and cost of the run.

    Notes
    -----
    Equation: ``DataParallelScaleOutModel`` divides single-device training time by speedup. Speedup
    is the device count times the fraction of each update spent computing.

    Assumptions: Replicas have equal speed and batch size. After local accumulation they exchange
    the full gradient within nodes and then across nodes, with no overlap or startup delay.

    Excludes: Changes in convergence with batch size and competing network traffic.

    References
    ----------
    Implementation reference: ``mlsysim.solvers.DataParallelScaleOutModel``.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.Gpt2DataParallelOneNode
    >>> type(case.result).__name__
    'DataParallelScaleOutResult'
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    workload: Workload
    precision: str = "fp16"
    step_time: Quantity  # one device, one local step
    training_time: Quantity  # one device, whole run
    per_device_batch: int
    devices_per_node: int
    nodes: int = 1
    intra_bandwidth: Quantity  # bytes per second within a node
    inter_bandwidth: Optional[Quantity] = None  # bytes per second between nodes
    accumulation_steps: int = 1  # local steps per gradient exchange
    node_hour_rate: Optional[Quantity] = None  # price per node-hour

    @property
    def result(self):
        """Run time in hours and optional cost in dollars.

        Equation: Divide single-device hours by speedup. Multiply elapsed hours by node count and
        the hourly node price for cost.
        """
        from ..solvers import DataParallelScaleOutModel

        return DataParallelScaleOutModel().solve(
            self.workload,
            self.precision,
            self.step_time,
            self.training_time,
            self.per_device_batch,
            self.devices_per_node,
            self.nodes,
            self.intra_bandwidth,
            self.inter_bandwidth,
            self.accumulation_steps,
            self.node_hour_rate,
        )


class PipelineScheduleScenario(BaseScenario):
    """A batch moves through a line of training stages.

    A stage waits while work reaches it or drains from the pipeline. More microbatches spread those
    idle slots over more useful work. ``bubble`` gives the fraction of time lost.

    Notes
    -----
    Equation: Idle slots / total slots.

    Assumptions: All pipeline stages take equal time and use the noninterleaved synchronous
    fill/drain abstraction.

    Excludes: Communication, stage imbalance, and interleaved virtual stages are absent.

    References
    ----------
    Derivation: The first microbatch crosses every stage before the pipeline fills. Each later
    microbatch adds one slot per phase.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.GPipeFourStageWalkthrough
    >>> round(case.bubble, 4)
    0.4286
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    stages: int
    microbatches: int  # per replica per update

    @property
    def bubble(self) -> float:
        """Fraction of stage time spent idle.

        Equation: Idle slots / total slots.
        """
        from ...physics.performance import calc_pipeline_bubble

        return calc_pipeline_bubble(self.stages, self.microbatches)

    @property
    def slots(self) -> int:
        """Slots per stage across both passes.

        Equation: Twice the slots in one phase.
        """
        return 2 * (self.microbatches + self.stages - 1)

    @property
    def idle_slots(self) -> int:
        """Idle slots per stage.

        Equation: One fill and one drain of equal duration.
        """
        return 2 * (self.stages - 1)

    @property
    def fill_slots(self) -> int:
        """Slots before the last stage starts.

        Equation: Number of gaps between consecutive stages.
        """
        return self.stages - 1

    @property
    def phase_slots(self) -> int:
        """Slots in a forward or backward pass.

        Equation: Microbatches + fill slots.
        """
        return self.microbatches + self.stages - 1

    def microbatches_for_bubble(self, target: float) -> float:
        """Unrounded microbatch count for a target idle fraction.

        Equation: Fill slots times the target busy fraction divided by the target idle fraction.
        """
        return (self.stages - 1) * (1 - target) / target


class TensorParallelLayerScenario(BaseScenario):
    """Several devices share the matrix products in one transformer layer.

    Each device does less arithmetic but still has to exchange partial results. Use ``result`` to
    compare the exchange time on each link with the time available to hide it.

    Notes
    -----
    Equation: ``TensorParallelLayerModel`` compares local FLOPs divided by sustained rate with
    exchange bytes divided by link bandwidth.

    Assumptions: Devices split the layer evenly. ``precision`` sets the compute rate. Devices
    exchange FP16 values even when they compute at another precision.

    Excludes: Contention from other jobs and load imbalance.

    References
    ----------
    Implementation reference: ``mlsysim.solvers.TensorParallelLayerModel``.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.Gpt3TensorParallelLayerTp8
    >>> type(case.result).__name__
    'TensorParallelLayerResult'
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    workload: Workload
    tp_size: int  # devices sharing each layer
    tokens: int  # tokens processed by the layer
    accelerator: HardwareNode
    precision: str = "fp16_dense"
    local_efficiency: float  # fraction of peak sustained on one device
    links: Dict[str, Quantity]  # bandwidth by link in bytes per second
    collectives_per_layer: int = 2

    @property
    def result(self):
        """Compute and exchange times per layer in ms.

        Equation: Divide local work by sustained throughput and exchange bytes by link bandwidth.
        """
        from ..solvers import TensorParallelLayerModel

        return TensorParallelLayerModel().solve(
            self.workload,
            self.tp_size,
            self.tokens,
            self.accelerator.compute.precision_flops[self.precision],
            self.local_efficiency,
            self.links,
            self.collectives_per_layer,
        )


class AlignmentMemoryScenario(BaseScenario):
    """A policy learns from preferences with or without a separate critic.

    PPO needs space for models that score responses and estimate their value. DPO learns from pairs
    of responses and can avoid those copies. Compare ``result.ppo_total`` with ``result.dpo_total``
    before budgeting for the rollout cache.

    Notes
    -----
    Equation: ``AlignmentMemoryModel`` adds reward weights and value training state to the policy
    and reference for PPO. It reports the rollout cache separately.

    Assumptions: Reward and value models have the critic's size. Data replicas repeat the layout.

    Excludes: Sharing state across data replicas and allocator overhead.

    References
    ----------
    Implementation reference: ``mlsysim.solvers.AlignmentMemoryModel``.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.Llama2_70B_PpoAlignment
    >>> type(case.result).__name__
    'AlignmentMemoryResult'
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    policy: Workload
    critic: Workload
    tp_size: int  # devices sharing each layer
    pp_size: int  # stages per pipeline
    dp_size: int = 1  # replica count for context. The solver sizes one replica.
    rollout_sequences: int
    rollout_tokens: int  # tokens per generated sequence
    device_memory: Optional[Quantity] = None

    @property
    def result(self):
        """Model totals in bytes for PPO and DPO, plus separate cache sizes.

        Equation: DPO holds policy state and reference weights. PPO also holds reward weights and
        value state.
        """
        from ..solvers import AlignmentMemoryModel

        return AlignmentMemoryModel().solve(
            self.policy,
            self.critic,
            self.tp_size,
            self.pp_size,
            self.rollout_sequences,
            self.rollout_tokens,
            self.device_memory,
        )


class ReferenceTrainingStepScenario(BaseScenario):
    """A fleet processes a global batch before updating its weights.

    Each replica takes whole sequences, so the requested token budget can shrink. Inspect
    ``global_batch_tokens`` before using ``step_time`` to estimate throughput. A partial replica
    cannot take another share of the batch.

    Notes
    -----
    Equation: ``DistributedModel`` estimates step time from local work, exposed communication and
    pipeline stalls for the rounded batch.

    Assumptions: The declared replica layout and global batch admit whole microbatches. The local
    efficiency and communication-overlap choice are inputs.

    Excludes: Convergence changes and work assigned to incomplete replicas or microbatches.

    References
    ----------
    Implementation reference: ``mlsysim.solvers.DistributedModel``.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.DenseLLMPretrainingStep
    >>> round(float(case.tensor_parallel), 3)
    8.0
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    replica: SelfContainedReplicaScenario
    fleet: Fleet
    batch_tokens: float  # global token budget per update
    batch_divisor: int  # required multiple for the sequence count
    sequences_per_microbatch: int
    precision: str
    local_efficiency: float  # fraction of peak sustained on one device
    overlap_comm: bool

    @property
    def tensor_parallel(self) -> int:
        """Devices sharing each layer.

        Equation: Use the replica's tensor degree.
        """
        return self.replica.tensor_parallel

    @property
    def pipeline_depth(self) -> int:
        """Stages per replica.

        Equation: Use the replica's pipeline depth.
        """
        return self.replica.pipeline_depth

    @property
    def data_parallel(self) -> int:
        """Complete replicas in the fleet.

        Equation: Divide accelerator count by devices per replica and round down.
        """
        return self.fleet.total_accelerators // self.replica.replica_gpus

    @property
    def context_length(self) -> int:
        """Tokens in one full sequence.

        Equation: Use the workload context length.
        """
        return self.replica.workload.context_length

    @property
    def global_batch_sequences(self) -> int:
        """Sequences in the global batch.

        Equation: Divide token budget by context length and round down to a multiple of
        batch_divisor.
        """
        return floor_count(self.batch_tokens / self.context_length) // self.batch_divisor * self.batch_divisor

    @property
    def global_batch_tokens(self) -> int:
        """Tokens used per update.

        Equation: Rounded sequence count times context length.
        """
        return self.global_batch_sequences * self.context_length

    @property
    def microbatches_per_replica(self) -> int:
        """Whole microbatches per replica.

        Equation: Divide global sequences by replicas and sequences per microbatch, then round down.
        """
        return self.global_batch_sequences // (self.data_parallel * self.sequences_per_microbatch)

    @property
    def state_per_gpu(self) -> Quantity:
        """Parameter state in bytes per GPU before data-parallel sharding.

        Equation: Parameter count times state bytes per parameter / GPUs per replica.
        """
        return (
            self.replica.workload.parameters.to("param").magnitude
            * self.replica.bytes_per_param
            / self.replica.replica_gpus
        )

    @property
    def result(self):
        """Time per optimizer update in ms.

        Equation: Combine computation and communication for the rounded batch with the selected
        overlap. Nodes beyond the complete replicas stay idle.
        """
        from ..solvers import DistributedModel

        busy_nodes, split = divmod(self.data_parallel * self.replica.replica_gpus, self.fleet.node.accelerators_per_node)
        fleet = self.fleet if split else self.fleet.model_copy(update={"count": busy_nodes})
        return DistributedModel().solve(
            self.replica.workload,
            fleet,
            batch_size=self.global_batch_sequences,
            precision=self.precision,
            efficiency=self.local_efficiency,
            tp_size=self.tensor_parallel,
            pp_size=self.pipeline_depth,
            microbatch_count=self.microbatches_per_replica,
            overlap_comm=self.overlap_comm,
            seq_len=self.context_length,
        )

    @property
    def step_time(self) -> Quantity:
        """Elapsed time per optimizer update in ms.

        Equation: Use the total step latency from DistributedModel.
        """
        return self.result.step_latency_total


class UpdateWorkingSetScenario(BaseScenario):
    """A device holds the arrays for an Adam update and moves them through memory.

    ``total`` tells you whether the arrays fit together. ``step_traffic`` can be much larger because
    the forward pass, backward pass and optimizer all read the weights.

    Notes
    -----
    Equation: Weights + gradients + optimizer moments + saved activations.

    Assumptions: Gradients use weight width. Optimizer moments are weight-sized arrays. Activation
    factors are declared inputs.

    Excludes: Master-weight precision differences, allocator reserve, and runtime workspace.

    References
    ----------
    Implementation references: ``mlsysim.physics.calc_update_step_traffic``.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> scenario = Scenarios.PhoneFullUpdateWorkingSet
    >>> round(scenario.amplification, 6)
    9.0
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    parameters: float
    bytes_per_param: Quantity
    optimizer_moments: int  # weight-sized arrays
    activation_factor: float  # saved bytes relative to weight bytes
    activation_factor_high: float  # upper estimate in weight copies
    bandwidth: Optional[Quantity] = None  # device DRAM bandwidth, for the traffic floor

    @property
    def weights(self) -> Quantity:
        """Weight storage in MB.

        Equation: Parameters times bytes per weight.
        """
        return (self.parameters * self.bytes_per_param).to("MB")

    @property
    def gradients(self) -> Quantity:
        """Gradient storage in MB.

        Equation: One gradient of the same width per weight.
        """
        return self.weights

    @property
    def optimizer_state(self) -> Quantity:
        """Optimizer storage in MB.

        Equation: Moment count times weight storage.
        """
        return (self.optimizer_moments * self.weights).to("MB")

    @property
    def activations(self) -> Quantity:
        """Saved activations in MB.

        Equation: Activation factor times weight storage.
        """
        return (self.activation_factor * self.weights).to("MB")

    @property
    def persistent(self) -> Quantity:
        """Persistent arrays in MB.

        Equation: Weights + gradients + optimizer moments.
        """
        return (self.weights + self.gradients + self.optimizer_state).to("MB")

    @property
    def total(self) -> Quantity:
        """Working set in MB.

        Equation: Persistent arrays + saved activations.
        """
        return (self.persistent + self.activations).to("MB")

    @property
    def amplification(self) -> float:
        """Working set in weight copies.

        Equation: Total bytes / weight bytes.
        """
        return (self.total / self.weights).to("").magnitude

    @property
    def floor(self) -> float:
        """Weight copies needed before saving activations.

        Equation: Persistent bytes / weight bytes.
        """
        return (self.persistent / self.weights).to("").magnitude

    @property
    def ceiling(self) -> float:
        """Working set in weight copies at the high activation estimate.

        Equation: Activation-free copies + high activation factor.
        """
        return self.floor + self.activation_factor_high

    @property
    def step_traffic(self) -> Quantity:
        """DRAM traffic in MB per step.

        Equation: Count a weight read in each pass and the optimizer, a weight write and a read and
        write of every other array.
        """
        from ...physics import calc_update_step_traffic

        traffic, _ = calc_update_step_traffic(self.weights, self.gradients, self.optimizer_state, self.activations)
        return traffic.to("MB")

    @property
    def weight_reads(self) -> Quantity:
        """Weight reads in MB per step.

        Equation: Add the reads for forward, backward and optimization.
        """
        from ...physics import calc_update_step_traffic

        _, reads = calc_update_step_traffic(self.weights, self.gradients, self.optimizer_state, self.activations)
        return reads.to("MB")

    @property
    def traffic_ratio(self) -> float:
        """Traffic in multiples of weight storage.

        Equation: Step traffic / weight bytes.
        """
        return (self.step_traffic / self.weights).to("").magnitude

    @property
    def weight_read_share(self) -> float:
        """Fraction of traffic spent reading weights.

        Equation: Weight reads / step traffic.
        """
        return (self.weight_reads / self.step_traffic).to("").magnitude

    @property
    def step_floor(self) -> Quantity:
        """Minimum transfer time in ms.

        Equation: Step traffic / DRAM bandwidth.
        """
        return (self.step_traffic / self.bandwidth).to("millisecond")


class LowRankUpdateScenario(BaseScenario):
    """A pair of thin matrices represents a change to a dense layer.

    Raising the rank gives the update more freedom and increases both matrices. Check ``reduction``
    before assuming a saving. At high rank the factors can outgrow the original matrix.

    Notes
    -----
    Equation: Rank times the sum of input and output widths.

    Assumptions: Bias-free matrix and positive rank/dimensions. Byte properties require
    bytes_per_param.

    Excludes: Accuracy effects, optimizer state, and the frozen backbone when interpreting
    update_bytes.

    References
    ----------
    Implementation references: ``mlsysim.physics.calc_low_rank_update_params``.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> scenario = Scenarios.TransformerLayerRank4Update
    >>> scenario.update_params
    6144
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    in_dim: int
    out_dim: int
    rank: int

    @property
    def full_params(self) -> int:
        """Weights in the original matrix.

        Equation: Input width times output width.
        """
        return self.in_dim * self.out_dim

    @property
    def update_params(self) -> int:
        """Weights across both factors.

        Equation: Rank times the sum of input and output widths.
        """
        from ...physics import calc_low_rank_update_params

        return calc_low_rank_update_params(self.in_dim, self.out_dim, self.rank)

    @property
    def reduction(self) -> float:
        """Fraction of parameters saved, negative if the factors are larger.

        Equation: Removed parameters / original count.
        """
        return 1 - self.update_params / self.full_params

    # Optional: the stored width of each value, so the same
    # rank-r product prices a factorized layer (two thin factors replacing the
    # dense matrix, r (d_in + d_out) values) as well as a LoRA update.
    bytes_per_param: Optional[Quantity] = None

    @property
    def compression(self) -> float:
        """Dense-to-factor size ratio.

        Equation: Dense count / factor count.
        """
        return self.full_params / self.update_params

    @property
    def full_bytes(self) -> Quantity:
        """Dense matrix size in MB.

        Equation: Dense count times bytes per weight.
        """
        return (self.full_params * self.bytes_per_param).to("MB")

    @property
    def update_bytes(self) -> Quantity:
        """Factor storage in MB without the base matrix.

        Equation: Factor count times bytes per weight.
        """
        return (self.update_params * self.bytes_per_param).to("MB")


class ResidualAdapterScenario(BaseScenario):
    """A small side path narrows a hidden vector and then restores its width.

    Restoring the width lets the model add the restored vector to the input. A narrow bottleneck
    saves weights, but every insertion still needs output biases. ``params_total`` counts all sites.

    Notes
    -----
    Equation: Multiply the site count by the weights and biases of both projections.

    Assumptions: Identical adapter shape at every site and uniform parameter storage width.

    Excludes: Base-model weights, optimizer state, and adapter quality.

    References
    ----------
    Implementation references: ``mlsysim.physics.calc_residual_adapter_params``.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> scenario = Scenarios.CompactEncoderResidualAdapters
    >>> scenario.params_per_adapter
    25360
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    width: int
    bottleneck: int
    sites: int  # adapter insertion points
    bytes_per_param: Quantity

    @property
    def params_per_adapter(self) -> int:
        """Parameters in one adapter including biases.

        Equation: Both width-by-bottleneck matrices plus a bias per output of each.
        """
        from ...physics import calc_residual_adapter_params

        return calc_residual_adapter_params(self.width, self.bottleneck)

    @property
    def params_total(self) -> int:
        """Parameters across insertion sites.

        Equation: Site count times parameters per adapter.
        """
        return self.params_per_adapter * self.sites

    @property
    def adapter_bytes(self) -> Quantity:
        """Storage in KB at one site.

        Equation: Parameters per adapter times bytes per parameter.
        """
        return (self.params_per_adapter * self.bytes_per_param).to("KB")

    @property
    def total_bytes(self) -> Quantity:
        """Storage in MB across sites.

        Equation: Total adapter parameters times bytes per parameter.
        """
        return (self.params_total * self.bytes_per_param).to("MB")


class PersonalizationStorageScenario(BaseScenario):
    """Personalized models share a common set of weights.

    Each new user adds only an adapter to the shared copy. ``total_savings`` includes the cost of
    keeping that copy, so it can be much smaller than ``per_context_savings`` for a small group.

    Notes
    -----
    Equation: One backbone + one adapter per context.

    Assumptions: One backbone can be reused across all contexts and parameters share the declared
    storage width.

    Excludes: Activation caches, optimizer state, and context-switching overhead.

    References
    ----------
    Implementation references: ``mlsysim.physics.memory_from_params``.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> scenario = Scenarios.CameraModelTenContextPersonalization
    >>> round(scenario.total_savings, 6)
    9.52381
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    model_params: Quantity  # in param
    adapter_params: Quantity  # in param, per context
    bytes_per_param: Quantity  # bytes per param
    contexts: int

    @property
    def model_size(self) -> Quantity:
        """Backbone storage in bytes.

        Equation: Model parameters times bytes per parameter.
        """
        from ...physics import memory_from_params

        return memory_from_params(self.model_params, self.bytes_per_param)

    @property
    def adapter_size(self) -> Quantity:
        """Adapter storage in bytes per context.

        Equation: Adapter parameters times bytes per parameter.
        """
        from ...physics import memory_from_params

        return memory_from_params(self.adapter_params, self.bytes_per_param)

    @property
    def total_copies(self) -> Quantity:
        """Bytes for independent models.

        Equation: Context count times backbone size.
        """
        return self.contexts * self.model_size

    @property
    def total_shared(self) -> Quantity:
        """Bytes with shared weights.

        Equation: Backbone size + context count times adapter size.
        """
        return self.model_size + self.contexts * self.adapter_size

    @property
    def total_savings(self) -> float:
        """Storage ratio including the shared copy.

        Equation: Independent bytes / shared bytes.
        """
        return (self.total_copies / self.total_shared).to_base_units().magnitude

    @property
    def per_context_savings(self) -> float:
        """Storage ratio for each additional context.

        Equation: Backbone bytes / adapter bytes.
        """
        return (self.model_size / self.adapter_size).to_base_units().magnitude


class FederatedUplinkScenario(BaseScenario):
    """A device can upload raw samples or send updates trained on them.

    Smaller updates allow more rounds within the same weekly budget. ``break_even_rounds`` tells you
    when repeated uploads consume the entire saving.

    Notes
    -----
    Equation: Weekly sample bytes / bytes per update.

    Assumptions: Each round sends a full quantized update of the same size.

    Excludes: Protocol overhead, retries, secure aggregation, and convergence effects of cadence.

    References
    ----------
    Derivation: Raw weekly volume counts items times item bytes. An update counts parameters times
    bits per parameter, converted to bytes. Multiplying update size by cadence gives weekly traffic.
    Equality of the two volumes gives the break-even round count.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> scenario = Scenarios.PhoneImagesVersusQuantizedUpdates
    >>> round(scenario.break_even_rounds, 6)
    80.0
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    items_per_week: int
    item_size: Quantity  # bytes per captured sample
    update_params: float
    update_bits_per_param: int
    rounds_per_week: Dict[str, int]  # cadence name -> rounds a week

    @property
    def raw_volume(self) -> Quantity:
        """Raw bytes captured per week.

        Equation: Weekly items times bytes per item.
        """
        return self.items_per_week * self.item_size

    @property
    def update_size(self) -> Quantity:
        """Payload in MB per update.

        Equation: Parameters times bits per parameter divided by bits per byte.
        """
        from ...core.units import BITS_PER_BYTE

        return (self.update_params * self.update_bits_per_param / BITS_PER_BYTE * Q_(1, "byte")).to("MB")

    @property
    def reduction(self) -> float:
        """Weekly raw volume in units of one update.

        Equation: Raw bytes / update bytes.
        """
        return (self.raw_volume / self.update_size).to_base_units().magnitude

    @property
    def break_even_rounds(self) -> float:
        """Unrounded rounds per week at equal traffic.

        Equation: Weekly raw volume / one update.
        """
        return self.reduction

    def weekly_upload(self, cadence: str) -> Quantity:
        """Uploaded MB per week at the chosen cadence.

        Equation: Weekly rounds times update size.
        """
        return (self.rounds_per_week[cadence] * self.update_size).to("MB")


class DenseLayerScenario(BaseScenario):
    """A dense layer uses the same matrix for every example in a batch.

    Batching spreads a weight read over many products. Each example still brings its own input and
    output, so ``traffic_intensity`` levels off even as ``intensity`` keeps climbing.

    Notes
    -----
    Equation: Batch FLOPs / (input bytes + matrix bytes + output bytes).

    Assumptions: Dense multiplication, one weight read shared by the batch, and one read/write of
    activations in the traffic variant.

    Excludes: Cache effects, bias and activation FLOPs, and kernel scheduling.

    References
    ----------
    Derivation: Every output dot product reads n weights, so m outputs require ``n*m`` weights and
    MACs per example. Counting one multiply and one add per MAC gives ``2*B*n*m`` FLOPs. The traffic
    variant separately counts input reads, shared weight reads, and output writes.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> s = Scenarios.MnistMlpFirstLayer
    >>> s.variant(batch_size=2*s.batch_size).flops == 2*s.flops
    True
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    in_features: int
    out_features: int
    bytes_per_weight: Quantity
    batch_size: int = 1

    @property
    def weights(self) -> int:
        """Matrix weight count.

        Equation: Input width times output width.
        """
        return self.in_features * self.out_features

    @property
    def biases(self) -> int:
        """Bias count.

        Equation: One bias per output.
        """
        return self.out_features

    @property
    def parameters(self) -> int:
        """Trainable scalar count.

        Equation: Weights + biases.
        """
        return self.weights + self.biases

    @property
    def macs_per_example(self) -> int:
        """Multiply-accumulates per example.

        Equation: One per matrix weight.
        """
        return self.weights

    @property
    def weight_bytes(self) -> Quantity:
        """Matrix size in bytes excluding biases.

        Equation: Weight count times bytes per weight.
        """
        return (self.weights * self.bytes_per_weight).to("byte")

    @property
    def intensity(self) -> float:
        """FLOPs per weight byte.

        Equation: Batch FLOPs / matrix bytes.
        """
        flops = 2 * self.batch_size * self.weights
        return flops / self.weight_bytes.to("byte").magnitude

    def batch_for_intensity(self, target: float) -> float:
        """Unrounded examples needed for the target FLOPs per weight byte.

        Equation: Target / intensity for one example.
        """
        return target / self.variant(batch_size=1).intensity

    # One-pass traffic model: the layer reads its input and
    # weights once and writes its output once. ``activation_bytes_per_value``
    # sizes inputs and outputs. None uses ``bytes_per_weight``.
    activation_bytes_per_value: Optional[Quantity] = None

    @property
    def _act_bytes(self) -> float:
        b = self.activation_bytes_per_value or self.bytes_per_weight
        return b.to("byte").magnitude

    @property
    def flops(self) -> Quantity:
        """Batch work in FLOPs.

        Equation: Count a multiply and an add per weight per example.
        """
        return Q_(2 * self.batch_size * self.weights, "flop")

    @property
    def input_bytes(self) -> Quantity:
        """Input bytes read per batch.

        Equation: Batch size times input width times bytes per activation.
        """
        return Q_(self.batch_size * self.in_features * self._act_bytes, "byte")

    @property
    def output_bytes(self) -> Quantity:
        """Output bytes written per batch.

        Equation: Batch size times output width times bytes per activation.
        """
        return Q_(self.batch_size * self.out_features * self._act_bytes, "byte")

    @property
    def traffic_bytes(self) -> Quantity:
        """Total bytes moved per batch.

        Equation: Input bytes + weight bytes + output bytes.
        """
        return self.input_bytes + self.weight_bytes + self.output_bytes

    @property
    def traffic_intensity(self) -> float:
        """FLOPs per byte including activations.

        Equation: Batch FLOPs / total bytes moved.
        """
        return (self.flops / self.traffic_bytes).to("flop/byte").magnitude

    def batch_for_traffic_intensity(self, target: float) -> float:
        """Unrounded examples needed for the target FLOPs per byte.

        Equation: Target times matrix bytes / (FLOPs per example minus target times activation
        traffic per example). The target must be positive and below the large-batch limit.
        """
        n, m = self.in_features, self.out_features
        a, w = self._act_bytes, self.bytes_per_weight.to("byte").magnitude
        limit = 2 * n * m / (a * (n + m))  # intensity as the batch grows without bound
        if not 0 < target < limit:
            raise ValueError(f"target must lie in (0, {limit:g}) FLOP/byte, got {target}")
        return target * n * m * w / (2 * n * m - target * a * (n + m))


class ConvLayerScenario(BaseScenario):
    """A filter slides across an image and reuses its weights at every position.

    A larger image can leave the filter size unchanged while increasing both work and output
    storage. Read ``traffic_intensity`` for the work per byte. ``separable_ratio`` shows what
    changes if filtering and channel mixing use separate kernels.

    Notes
    -----
    Equation: Output positions times filter weights across all channels.

    Assumptions: Stride one, same or valid padding, and one-pass traffic at the declared precisions.

    Excludes: Dilation, groups other than the separate depthwise illustration, workspace, and
    measured kernel traffic.

    References
    ----------
    Derivation: A convolution filter contains ``k*k*Cin`` weights for each output channel. Applying
    that filter at each output location repeats its MACs without adding new parameters. The separate
    depthwise-plus-pointwise construction uses one spatial filter per input channel followed by
    channel mixing.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> s = Scenarios.MnistFirstConvLayer
    >>> s.variant(batch_size=2*s.batch_size).flops == 2*s.flops
    True
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    height: int
    width: int
    kernel: int  # side length in pixels
    in_channels: int
    out_channels: int
    bytes_per_value: Quantity
    same_padding: bool = True

    @property
    def weights(self) -> int:
        """Filter weight count.

        Equation: Kernel area times input channels times output channels.
        """
        return self.kernel * self.kernel * self.in_channels * self.out_channels

    @property
    def output_height(self) -> int:
        """Rows per output map.

        Equation: Keep input height with same padding, otherwise subtract the kernel span beyond its
        first row.
        """
        return self.height if self.same_padding else self.height - self.kernel + 1

    @property
    def output_width(self) -> int:
        """Columns per output map.

        Equation: Keep input width with same padding, otherwise subtract the kernel span beyond its
        first column.
        """
        return self.width if self.same_padding else self.width - self.kernel + 1

    @property
    def positions(self) -> int:
        """Positions per output map.

        Equation: Output rows times output columns.
        """
        return self.output_height * self.output_width

    @property
    def macs(self) -> int:
        """Multiply-accumulates per image.

        Equation: Positions times filter weights.
        """
        return self.positions * self.weights

    @property
    def outputs(self) -> int:
        """Output values per image.

        Equation: Positions times output channels.
        """
        return self.positions * self.out_channels

    # Batch and one-pass traffic model: ``batch_size``
    # examples share one read of the weights. Inputs are read and outputs
    # written once. ``weight_bytes_per_value`` sizes the weights when they use a
    # different format from the activations (INT8 weights, FP16 activations).
    batch_size: int = 1
    weight_bytes_per_value: Optional[Quantity] = None

    @property
    def weight_bytes(self) -> Quantity:
        """Filter storage in bytes.

        Equation: Weights times bytes per weight, defaulting to activation width.
        """
        return (self.weights * (self.weight_bytes_per_value or self.bytes_per_value)).to("byte")

    @property
    def activation_bytes(self) -> Quantity:
        """Output storage in bytes per image.

        Equation: Output values times bytes per activation.
        """
        return (self.outputs * self.bytes_per_value).to("byte")

    @property
    def flops(self) -> Quantity:
        """Batch work in FLOPs.

        Equation: Count a multiply and an add per multiply-accumulate across all images.
        """
        return Q_(2 * self.batch_size * self.macs, "flop")

    @property
    def batch_input_bytes(self) -> Quantity:
        """Input bytes read per batch.

        Equation: Images times input values per image times bytes per value.
        """
        return (self.batch_size * self.input_values * self.bytes_per_value).to("byte")

    @property
    def batch_output_bytes(self) -> Quantity:
        """Output bytes written per batch.

        Equation: Images times output storage per image.
        """
        return (self.batch_size * self.outputs * self.bytes_per_value).to("byte")

    @property
    def traffic_bytes(self) -> Quantity:
        """Bytes moved per batch.

        Equation: Batch input + filters + batch output.
        """
        return self.batch_input_bytes + self.weight_bytes + self.batch_output_bytes

    @property
    def traffic_intensity(self) -> float:
        """FLOPs per byte moved.

        Equation: Batch work / batch traffic.
        """
        return (self.flops / self.traffic_bytes).to("flop/byte").magnitude

    @property
    def activation_to_weight_ratio(self) -> float:
        """Output-to-filter storage ratio.

        Equation: One image's output bytes / filter bytes.
        """
        return (self.activation_bytes / self.weight_bytes).to("").magnitude

    @property
    def input_values(self) -> int:
        """Input values per image.

        Equation: Height times width times input channels.
        """
        return self.height * self.width * self.in_channels

    @property
    def dense_weights(self) -> int:
        """Dense weights for one output per output channel.

        Equation: Input values times output channels.
        """
        return self.input_values * self.out_channels

    @property
    def sharing_ratio(self) -> float:
        """Dense-to-filter weight ratio.

        Equation: Dense weights / filter weights.
        """
        return self.dense_weights / self.weights

    def dense_weight_growth(self, height: int, width: int) -> float:
        """Dense weight growth factor at the requested image size.

        Equation: New image area / original image area.
        """
        return (height * width) / (self.height * self.width)

    @property
    def unfolded_entries(self) -> int:
        """Values in the unfolded patch matrix.

        Equation: Positions times kernel area times input channels.
        """
        return self.positions * self.kernel * self.kernel * self.in_channels

    @property
    def max_copies(self) -> int:
        """Upper bound on patch copies of one value.

        Equation: One copy for each possible offset in the kernel.
        """
        return self.kernel * self.kernel

    @property
    def depthwise_weights(self) -> int:
        """Weights for independent channel filters.

        Equation: Kernel area times input channels.
        """
        return self.kernel * self.kernel * self.in_channels

    @property
    def pointwise_weights(self) -> int:
        """Weights for mixing channels.

        Equation: Input channels times output channels.
        """
        return self.in_channels * self.out_channels

    @property
    def separable_weights(self) -> int:
        """Weights for filtering and mixing separately.

        Equation: Depthwise weights + pointwise weights.
        """
        return self.depthwise_weights + self.pointwise_weights

    @property
    def separable_ratio(self) -> float:
        """Weight reduction factor for separable filtering.

        Equation: Ordinary weights / separable weights.
        """
        return self.weights / self.separable_weights

    @property
    def separable_fraction(self) -> float:
        """Fraction of original work retained.

        Equation: Reciprocal of output channels plus reciprocal of kernel area.
        """
        return _separable_fraction(self.kernel, self.out_channels)

    @property
    def separable_limit(self) -> int:
        """Limiting reduction factor as output channels grow.

        Equation: Kernel area.
        """
        return self.kernel * self.kernel


class LayerStackScenario(BaseScenario):
    """A network combines convolution filters with dense layers.

    A filter can do work at every pixel with the same ``weights``. ``dense_share`` can therefore be
    large even when convolutions do most of the arithmetic.

    Notes
    -----
    Equation: Dense weights / (dense weights + convolution weights).

    Assumptions: A nonempty dense-layer sequence with compatible widths and positive total weight
    count.

    Excludes: Biases, activation state, and training work. Use neural solvers for those costs.

    References
    ----------
    Derivation: Convolution filters and dense matrices are disjoint parameter sets, so their counts
    add. Dividing the dense subtotal by the combined count expresses its share. Biases are omitted
    consistently from both numerator and denominator.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> s = Scenarios.MnistMlpLayerStack
    >>> s.weights == s.conv_weights + s.dense_weights
    True
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    conv_layers: List[ConvLayerScenario] = []
    dense_layers: List[DenseLayerScenario]

    @property
    def widths(self) -> List[int]:
        """Dense layer widths in units, input first.

        Equation: Prepend the first input width to all output widths.
        """
        return [self.dense_layers[0].in_features] + [d.out_features for d in self.dense_layers]

    @property
    def conv_weights(self) -> int:
        """Filter weight count.

        Equation: Sum the weights of all convolution layers.
        """
        return sum(c.weights for c in self.conv_layers)

    @property
    def dense_weights(self) -> int:
        """Matrix weight count.

        Equation: Sum the weights of all dense layers.
        """
        return sum(d.weights for d in self.dense_layers)

    @property
    def weights(self) -> int:
        """Network weight count excluding biases.

        Equation: Filter weights + matrix weights.
        """
        return self.conv_weights + self.dense_weights

    @property
    def macs_per_example_dense(self) -> int:
        """Dense multiply-accumulates per example.

        Equation: One per matrix weight.
        """
        return self.dense_weights

    @property
    def dense_share(self) -> float:
        """Fraction of weights in dense layers.

        Equation: Matrix weights / network weights.
        """
        return self.dense_weights / self.weights


class ElementwiseIntensityScenario(BaseScenario):
    """A kernel processes each array element independently.

    Reading another operand costs bytes even if the operation takes little arithmetic. ``intensity``
    stays the same as the array grows because traffic and work grow together.

    Notes
    -----
    Equation: Operations per element / bytes moved per element.

    Assumptions: Every declared operand is transferred once and transfer width is positive.

    Excludes: Fusion, caching, and extra address or indexing traffic.

    References
    ----------
    Derivation: One element moves operands_moved values of the declared byte width. Arithmetic
    intensity is defined as its useful FLOP count divided by those transferred bytes. No hardware
    efficiency estimate enters this ratio.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> s = Scenarios.ResidualAddFp32
    >>> s.bytes_per_element.to("byte").magnitude > 0
    True
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    flops_per_element: int
    operands_moved: int  # reads and writes per element
    bytes_per_value: Quantity

    @property
    def bytes_per_element(self) -> Quantity:
        """Bytes moved per element.

        Equation: Values transferred times bytes per value.
        """
        return (self.operands_moved * self.bytes_per_value).to("byte")

    @property
    def intensity(self) -> float:
        """FLOPs per byte moved.

        Equation: FLOPs per element / bytes per element.
        """
        return self.flops_per_element / self.bytes_per_element.to("byte").magnitude


class FrameRateHeadroomScenario(BaseScenario):
    """An accelerator must finish each video frame before the next arrives.

    A more expensive model leaves less time to spare. ``headroom`` compares demand with the lower
    sustained rate, so a stream below peak can still miss its deadline.

    Notes
    -----
    Equation: Lower sustained rate / (frames per second times work per frame).

    Assumptions: Constant frame complexity and declared utilization, with no frame dropping.

    Excludes: Memory limits, input preprocessing, deadline jitter, and measured sustained
    efficiency.

    References
    ----------
    Derivation: A stream of equally costly frames requires frames/second times FLOPs/frame.
    Multiplying peak FLOP/s by a declared utilization gives the assumed sustained supply. Dividing
    supply by demand gives dimensionless headroom.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> s = Scenarios.ResNet50ThirtyFpsStream
    >>> s.required_rate.to("GFLOP/s").magnitude > 0
    True
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    workload: Workload
    frame_rate: Quantity  # frames per second
    peak_rate: Quantity
    utilization_low: float
    utilization_high: float
    alternative_flops: Quantity  # work per frame

    @property
    def flops_per_frame(self) -> Quantity:
        """Work in GFLOPs per frame.

        Equation: Use the workload's inference work.
        """
        return self.workload.inference_flops.to("GFLOP")

    @property
    def required_rate(self) -> Quantity:
        """Demand in GFLOP/s.

        Equation: Frames per second times work per frame.
        """
        return (self.frame_rate * self.flops_per_frame).to("GFLOP/s")

    @property
    def sustained_low(self) -> Quantity:
        """Lower sustained rate in TFLOP/s.

        Equation: Peak times low utilization.
        """
        return (self.peak_rate * self.utilization_low).to("TFLOP/s")

    @property
    def sustained_high(self) -> Quantity:
        """Upper sustained rate in TFLOP/s.

        Equation: Peak times high utilization.
        """
        return (self.peak_rate * self.utilization_high).to("TFLOP/s")

    @property
    def headroom(self) -> float:
        """Supply as a multiple of demand.

        Equation: Lower sustained rate / required rate.
        """
        return (self.sustained_low / self.required_rate).to("").magnitude

    @property
    def alternative_required_rate(self) -> Quantity:
        """Alternative demand in TFLOP/s.

        Equation: Frame rate times alternative work per frame.
        """
        return (self.frame_rate * self.alternative_flops).to("TFLOP/s")

    @property
    def alternative_headroom(self) -> float:
        """Supply relative to alternative demand.

        Equation: Lower sustained rate / alternative demand.
        """
        return (self.sustained_low / self.alternative_required_rate).to("").magnitude

    @property
    def peak_frame_rate(self) -> Quantity:
        """Peak frames per second.

        Equation: Peak rate / work per frame.
        """
        return (self.peak_rate / self.flops_per_frame).to("1/s")


class RecurrentStepScenario(BaseScenario):
    """A recurrent layer combines a new input with its previous state.

    Each gate reads both vectors. Widening the state grows the recurrent part of ``macs_per_step``
    quadratically, while extending the sequence reuses the same ``weights``.

    Notes
    -----
    Equation: Gate rows times the sum of input and hidden widths.

    Assumptions: Dense gates and a retained hidden vector of H values at the declared width.

    Excludes: Biases, nonlinear gate work, LSTM cell-state extras, and recomputation policies.

    References
    ----------
    Derivation: Each recurrent gate applies a matrix to the input and another to the preceding
    hidden state, giving ``H*I`` + ``H*H`` MACs. Gates multiply that work. Time steps reuse the same
    weights but retain separate states when full history is stored.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> s = Scenarios.ElmanRnnStep
    >>> s.macs_per_step == s.input_macs + s.recurrent_macs
    True
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    input_dim: int
    hidden_dim: int
    bytes_per_value: Quantity
    gates: int = 1  # affine transforms per step
    steps: int = 1  # time steps in the sequence

    @property
    def gate_rows(self) -> int:
        """Rows across all gate matrices.

        Equation: Gate count times state width.
        """
        return self.gates * self.hidden_dim

    @property
    def recurrent_macs(self) -> int:
        """Multiply-accumulates on the old state per step.

        Equation: Gate rows times state width.
        """
        return self.gate_rows * self.hidden_dim

    @property
    def input_macs(self) -> int:
        """Multiply-accumulates on the input per step.

        Equation: Gate rows times input width.
        """
        return self.gate_rows * self.input_dim

    @property
    def macs_per_step(self) -> int:
        """Total multiply-accumulates per step.

        Equation: Input work + recurrent work.
        """
        return self.recurrent_macs + self.input_macs

    @property
    def weights(self) -> int:
        """Shared matrix weight count.

        Equation: One weight per multiply-accumulate in a step.
        """
        return self.macs_per_step

    @property
    def state_bytes(self) -> Quantity:
        """Bytes in one hidden vector.

        Equation: State width times bytes per value.
        """
        return (self.hidden_dim * self.bytes_per_value).to("byte")

    @property
    def training_states(self) -> int:
        """State vectors saved for training.

        Equation: One per time step.
        """
        return self.steps


class KernelShareScenario(BaseScenario):
    """A profiler groups one kind of matrix operation across a model.

    ``share`` counts how much arithmetic belongs to that group. A kernel that waits for memory can
    take more than its ``share`` of elapsed time.

    Notes
    -----
    Equation: Kernel count / whole-model count for the same example.

    Assumptions: Both counts use the same MAC convention and the total is nonzero.

    Excludes: Latency attribution and memory traffic. An operation share is not a runtime share.

    References
    ----------
    Derivation: The kernel MAC count is a subset of total model MACs for the same example. Their
    ratio is an accounting fraction. Converting that fraction into elapsed-time attribution would
    additionally require execution and memory information.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> s = Scenarios.ResNet50ConvKernelShare
    >>> 0 <= s.share <= 1
    True
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    workload: Workload
    kernel_macs: Quantity  # multiply-adds of the kernel class, per example
    total_macs: Quantity  # multiply-adds of the whole model, per example

    @property
    def share(self) -> float:
        """Fraction of model arithmetic in the kernel group.

        Equation: Group multiply-accumulates / total multiply-accumulates.
        """
        return (self.kernel_macs / self.total_macs).to("").magnitude


class DenseNetworkScenario(BaseScenario):
    """A batch passes through a stack of dense layers.

    Every example uses the same matrices but leaves its own values for the backward pass. Inspect
    ``result`` to see why increasing the batch changes activation storage without adding parameters.

    Notes
    -----
    Equation: ``DenseNetworkModel`` sums adjacent width products for the weights and counts the
    values saved for each example.

    Assumptions: ``flops_per_example`` counts forward matrix products. ``forward_flops_per_example``
    adds bias and activation work. Training counts matrix products only and skips the gradient of
    the network input. Only complete batches count toward ``steps_per_epoch``.

    Excludes: Attention, convolution, and architecture-specific kernel execution.

    References
    ----------
    Implementation reference: ``mlsysim.solvers.DenseNetworkModel``.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> s = Scenarios.MnistDenseNetwork
    >>> s.result.macs_per_example > 0
    True
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    layer_widths: List[int]
    batch_size: int = 1
    bytes_per_value: Quantity
    optimizer_bytes_per_parameter: Quantity
    dataset: Optional[DatasetProfile] = None

    @property
    def result(self):
        """Parameter counts, work in FLOPs and storage in bytes.

        Equation: Sum adjacent width products for matrix weights and scale per-example work by batch
        size.
        """
        from ..solvers import DenseNetworkModel

        examples = None
        if self.dataset is not None and self.dataset.training_examples is not None:
            examples = int(self.dataset.training_examples.to("count").magnitude)
        return DenseNetworkModel().solve(
            self.layer_widths, self.batch_size, self.bytes_per_value, self.optimizer_bytes_per_parameter, examples
        )

    @property
    def architecture(self) -> str:
        """Network label showing unit counts from input to output.

        Equation: Join successive widths with arrows.
        """
        return " → ".join(str(w) for w in self.layer_widths)


class DenseScalingSweepScenario(BaseScenario):
    """A dense network grows wider or deeper while its endpoints stay the same.

    Widening an interior matrix grows both dimensions. Adding another layer adds just one matrix.
    Compare ``width_double_factor`` and ``depth_double_factor`` with
    ``saved_activations_double_factor`` to separate work from storage.

    Notes
    -----
    Equation: Sum the products of adjacent widths for each network.

    Assumptions: The width list contains its final width halved. Max_depth is at least two for
    doubling comparisons.

    Excludes: Runtime, hardware saturation, and accuracy changes with model size.

    References
    ----------
    Derivation: Every input to a dense layer connects to every output. Saving the input and each
    successive output instead adds the widths.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> s = Scenarios.DenseWidthDepthSweep
    >>> len(s.width_sweep_macs) == len(s.widths)
    True
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    input_dim: int
    output_dim: int
    hidden_layers: int
    widths: List[int]
    fixed_width: int
    max_depth: int

    def net(self, hidden_layers: int, width: int) -> List[int]:
        """Unit counts for a network of the requested shape.

        Equation: Place the repeated hidden width between input and output widths.
        """
        return [self.input_dim] + [width] * hidden_layers + [self.output_dim]

    @property
    def depths(self) -> List[int]:
        """Hidden layer counts in the sweep.

        Equation: Include every positive count through max_depth.
        """
        return list(range(1, self.max_depth + 1))

    @property
    def width_sweep_macs(self) -> List[int]:
        """Multiply-accumulates per example at each width.

        Equation: Sum adjacent width products at constant depth.
        """
        from ...physics.neural import calc_dense_macs

        return [calc_dense_macs(self.net(self.hidden_layers, w)) for w in self.widths]

    @property
    def depth_sweep_macs(self) -> List[int]:
        """Multiply-accumulates per example at each depth.

        Equation: Sum adjacent width products at constant hidden width.
        """
        from ...physics.neural import calc_dense_macs

        return [calc_dense_macs(self.net(d, self.fixed_width)) for d in self.depths]

    @property
    def depth_sweep_saved_activations(self) -> List[int]:
        """Values saved per example at each depth.

        Equation: Sum input and all layer output widths.
        """
        from ...physics.neural import calc_dense_saved_activations

        return [calc_dense_saved_activations(self.net(d, self.fixed_width)) for d in self.depths]

    @property
    def width_doubled_from(self) -> int:
        """Starting width in units for the doubling comparison.

        Equation: Halve the final width and round down.
        """
        return self.widths[-1] // 2

    @property
    def depth_doubled_from(self) -> int:
        """Starting hidden layer count for the depth comparison.

        Equation: Halve maximum depth and round down.
        """
        return self.max_depth // 2

    @property
    def width_double_factor(self) -> float:
        """Work factor for the width change.

        Equation: Final work / work at the starting width.
        """
        m = self.width_sweep_macs
        return m[-1] / m[self.widths.index(self.width_doubled_from)]

    @property
    def depth_double_factor(self) -> float:
        """Work factor for the depth change.

        Equation: Deepest network work / work at the starting depth.
        """
        m = self.depth_sweep_macs
        return m[-1] / m[self.depth_doubled_from - 1]

    @property
    def saved_activations_double_factor(self) -> float:
        """Storage factor for the depth change.

        Equation: Final saved values / saved values at the starting depth.
        """
        a = self.depth_sweep_saved_activations
        return a[-1] / a[self.depth_doubled_from - 1]


class EpochOverheadScenario(BaseScenario):
    """A host and an accelerator each process one pass over a dataset.

    Starting a kernel takes time even for a tiny matrix. Batching reduces the number of starts.
    Compare the epoch times in ``result`` to see when faster arithmetic pays off.

    Notes
    -----
    Equation: ``EpochOverheadModel`` adds dispatch time per operation on both machines and launch
    time on the accelerator alone. Epoch time is the number of complete batches times the sum of
    work and overhead per batch.

    Assumptions: Training runs at the lower of peak throughput and memory bandwidth times forward
    FLOPs per byte. Backward and optimizer traffic do not enter that rate.

    Excludes: Measured overlap, dynamic power, and training quality.

    References
    ----------
    Implementation reference: ``mlsysim.solvers.EpochOverheadModel``.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> s = Scenarios.MnistEpochCpuVersusH100
    >>> s.network.result.steps_per_epoch > 0
    True
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    network: DenseNetworkScenario
    host: HardwareNode
    accelerator: HardwareNode
    precision: str = "fp32"
    dispatch: Quantity  # dispatch time on both paths per operation
    launch: Quantity  # additional accelerator time per operation
    dram_energy_per_byte: Quantity
    flop_energy: Quantity

    @property
    def result(self):
        """Epoch times in ms and energy ratios.

        Equation: Divide epoch training FLOPs by the attainable rate. Add dispatch time for every
        operation and launch time for every accelerator operation.
        """
        from ..solvers import EpochOverheadModel

        net = self.network.result
        return EpochOverheadModel().solve(
            net,
            self.network.variant(batch_size=1).result,
            self.host,
            self.accelerator,
            self.precision,
            self.dispatch,
            self.launch,
            net.steps_per_epoch,
            self.dram_energy_per_byte,
            self.flop_energy,
        )


class ParadigmCostScenario(BaseScenario):
    """An image classifier uses rules, hand-built features or a neural network.

    The feature grid trades spatial detail for a shorter description. ``network_to_rule_ratio``
    compares operation counts, but a matrix multiply and a sequence of comparisons can run at very
    different rates.

    Notes
    -----
    Equation: Network multiply-accumulates / rule comparisons.

    Assumptions: The three supplied work budgets refer to the same input but may count different
    operation kinds.

    Excludes: Accuracy equivalence and conversion of work-count ratios into latency ratios.

    References
    ----------
    Derivation: The rule path stores one value per image pixel. The feature path places a fixed
    number of orientation bins in every grid cell. The neural path obtains MACs from
    DenseNetworkModel. A comparison and a multiply-accumulate can take different amounts of time.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> s = Scenarios.DigitRecognitionParadigms
    >>> s.feature_count == s.feature_grid**2 * s.feature_bins
    True
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    image_pixels: int
    bytes_per_pixel: Quantity
    rule_comparisons: int
    feature_grid: int  # cells along each side
    feature_bins: int  # bins per cell
    feature_operations: int
    feature_memory: Quantity
    network: DenseNetworkScenario

    @property
    def rule_memory(self) -> Quantity:
        """Image bytes for the rules.

        Equation: Pixel count times bytes per pixel.
        """
        return (self.image_pixels * self.bytes_per_pixel).to("byte")

    @property
    def feature_count(self) -> int:
        """Feature vector length in values.

        Equation: Grid area times bins per cell.
        """
        return self.feature_grid**2 * self.feature_bins

    @property
    def feature_to_rule_ratio(self) -> float:
        """Feature operations per rule comparison.

        Equation: Feature operations / comparisons.
        """
        return self.feature_operations / self.rule_comparisons

    @property
    def network_to_rule_ratio(self) -> float:
        """Network multiply-accumulates per rule comparison.

        Equation: Work per example / comparisons.
        """
        return self.network.result.macs_per_example / self.rule_comparisons


class ActivationLogicCostScenario(BaseScenario):
    """A chip designer compares circuits for different activation functions.

    An expensive circuit leaves less room for parallel copies. ``ratio`` gives the relative
    transistor budget without predicting how fast either circuit runs.

    Notes
    -----
    Equation: Larger transistor budget / smaller budget.

    Assumptions: Both budgets count transistor equivalents at a comparable implementation boundary.

    Excludes: Process scaling, area routing overhead, power, and measured synthesized circuits.

    References
    ----------
    Derivation: Dividing two explicitly supplied transistor-equivalent budgets compares the assumed
    activation implementations. The ratio is defined by those budgets. It is not a universal
    sigmoid-to-ReLU cost law.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> s = Scenarios.ReluVersusSigmoidLogic
    >>> s.ratio > 0
    True
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    cheap_label: str
    cheap_transistors: int
    costly_label: str
    costly_transistors: int

    @property
    def ratio(self) -> float:
        """Relative transistor cost.

        Equation: Costly circuit count / cheap circuit count.
        """
        return self.costly_transistors / self.cheap_transistors


class GradientChainScenario(BaseScenario):
    """A gradient travels backward through a stack of sigmoid functions.

    Each sigmoid attenuates the signal even at its steepest point. ``surviving_fraction`` shows how
    those losses compound before the weights affect the gradient.

    Notes
    -----
    Equation: Peak sigmoid slope raised to the layer count.

    Assumptions: Every layer is evaluated at the sigmoid derivative maximum. Weight Jacobians are
    treated separately.

    Excludes: Weight-matrix amplification, residual paths, and actual training-gradient
    distributions.

    References
    ----------
    Derivation: The chain rule multiplies activation derivatives across layers. The maximum sigmoid
    derivative is supplied by mlsysim.physics.neural.calc_sigmoid_slope at zero. Raising it to depth
    isolates the activation-only factor without assigning values to the weight Jacobians.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> s = Scenarios.TwentySigmoidLayers
    >>> s.variant(depth=s.depth+1).surviving_fraction <= s.surviving_fraction
    True
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    depth: int
    activation: str = "sigmoid"

    @property
    def peak_slope(self) -> float:
        """Largest sigmoid slope, dimensionless.

        Equation: Evaluate the sigmoid derivative at zero.
        """
        from ...physics.neural import calc_sigmoid_slope

        if self.activation != "sigmoid":
            raise ValueError(f"unsupported activation {self.activation!r}")
        return calc_sigmoid_slope(0.0)

    @property
    def surviving_fraction(self) -> float:
        """Fraction of gradient magnitude retained by activations.

        Equation: Peak slope raised to the layer count.
        """
        return self.peak_slope**self.depth


class CrossEntropyScenario(BaseScenario):
    """A classifier assigns little probability to the correct answer.

    ``misread_loss`` grows as the correct probability falls. The gradient on the correct logit stays
    bounded even when the ``loss`` grows without bound.

    Notes
    -----
    Equation: Negative natural logarithm of the correct probability.

    Assumptions: Valid nonzero correct-class probabilities and one categorical target per example.

    Excludes: Calibration quality, label smoothing, and class weighting.

    References
    ----------
    Derivation: Uses mlsysim.physics.neural.calc_cross_entropy for -ln(p) of the correct class.
    Differentiating softmax cross-entropy with respect to a logit gives p-y, so the true-class
    target is one and a wrong-class target is zero.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> s = Scenarios.DigitCrossEntropyExamples
    >>> s.uniform_loss > 0
    True
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    classes: int
    probabilities: Dict[str, float]
    misread: Dict[str, float]

    def loss(self, key: str) -> float:
        """Loss in nats for the named prediction.

        Equation: Negative natural log of its correct-class probability.
        """
        from ...physics.neural import calc_cross_entropy

        return calc_cross_entropy(self.probabilities[key])

    @property
    def uniform_loss(self) -> float:
        """Loss in nats for equal probabilities.

        Equation: Natural log of the class count.
        """
        from ...physics.neural import calc_cross_entropy

        return calc_cross_entropy(1 / self.classes)

    @property
    def misread_loss(self) -> float:
        """Loss in nats on the misclassified example.

        Equation: Negative natural log of the true class probability.
        """
        from ...physics.neural import calc_cross_entropy

        return calc_cross_entropy(self.misread["true"])

    @property
    def misread_gradient_true(self) -> float:
        """Loss derivative per unit of the true logit.

        Equation: True class probability minus one.
        """
        return self.misread["true"] - 1.0

    @property
    def misread_gradient_wrong(self) -> float:
        """Loss derivative per unit of the wrong logit.

        Equation: Predicted probability of that wrong class.
        """
        return self.misread["wrong"] - 0.0


class TrainingStateFitScenario(BaseScenario):
    """A device trains every weight or keeps the base model frozen and trains adapters.

    Frozen weights still occupy memory but need no gradients or optimizer state. ``fits`` checks
    parameter state alone. Supply ``activations`` before comparing ``training_total`` with device
    capacity.

    Notes
    -----
    Equation: Count all arrays for trained parameters and only weights for frozen parameters.

    Assumptions: ``training_total`` adds the supplied activation budget unchanged. ``batch_size``
    identifies the batch that budget describes. Only ``activations_at`` rescales it for a requested
    batch.

    Excludes: Runtime workspaces, allocator reserve, optimizer-specific extra temporaries, and
    capacity safety margins.

    References
    ----------
    Derivation: Uses the neural training-state accounting for full-model weights, gradients, and
    optimizer state, then adds an explicitly configured master copy. In adapter mode the base
    weights remain resident while trained adapter parameters receive their own state. The activation
    budget is supplied separately, so parameter-state fit and total training fit are different
    questions.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> s = Scenarios.Gpt2Fp32AdamOnH100
    >>> s.weights.to("byte").magnitude > 0
    True
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    workload: Workload
    hardware: Optional[HardwareNode] = None
    bytes_per_value: Quantity
    optimizer_bytes_per_parameter: Quantity
    # Optional: the activations training saves for the
    # backward pass at ``batch_size``, a stated estimate. Saved activations
    # grow in proportion to the batch.
    batch_size: Optional[int] = None
    activations: Optional[Quantity] = None
    # Optional: mixed precision keeps a higher-precision
    # master copy of every trained weight (4 B, FP32) beside the 16-bit
    # weights and gradients. None for a single-precision recipe.
    master_bytes_per_parameter: Optional[Quantity] = None
    # Optional: trainable adapter parameters beside a
    # frozen base (low-rank adapters). The base keeps only its weights. Each
    # adapter parameter carries weights, gradients, an optional master copy, and
    # optimizer state.
    adapter_parameters: Optional[int] = None
    # Optional: low-rank adapters stated by shape instead of
    # a count: rank r on ``adapted_matrices`` d_out-by-d_in matrices in each of
    # the workload's layers, r (d_in + d_out) parameters per matrix. Used when
    # ``adapter_parameters`` is None.
    adapter_rank: Optional[int] = None
    adapted_matrices: Optional[int] = None
    adapter_in_dim: Optional[int] = None
    adapter_out_dim: Optional[int] = None

    @property
    def adapter_count(self) -> Optional[int]:
        """Trainable adapter count in parameters, or None without adapters.

        Equation: Use the explicit count first, otherwise multiply layers by adapted matrices per
        layer, rank and the sum of matrix dimensions.
        """
        if self.adapter_parameters is not None:
            return self.adapter_parameters
        if self.adapter_rank is None:
            return None
        from ...physics.memory import calc_low_rank_update_params

        return (
            self.workload.layers
            * self.adapted_matrices
            * calc_low_rank_update_params(self.adapter_in_dim, self.adapter_out_dim, self.adapter_rank)
        )

    def activations_at(self, batch_size: int) -> Quantity:
        """Saved activation bytes at the requested batch size.

        Equation: Reference activation bytes times requested batch / reference batch.
        """
        return (self.activations * batch_size / self.batch_size).to("byte")

    @property
    def training_total(self) -> Quantity:
        """Training bytes including saved activations.

        Equation: Resident parameter state + saved activations.
        """
        return (self.total + self.activations).to("byte")

    @property
    def training_copies(self) -> float:
        """Training storage in base weight copies.

        Equation: Training bytes / base weight bytes.
        """
        return (self.training_total / self.weights).to("").magnitude

    def _state(self):
        from ...physics.neural import calc_training_state

        p = self.workload.parameters.to("count").magnitude
        return [q.to("byte") for q in calc_training_state(p, self.bytes_per_value, self.optimizer_bytes_per_parameter)]

    @property
    def weights(self) -> Quantity:
        """Base weight storage in bytes.

        Equation: Base parameters times bytes per value.
        """
        return self._state()[0]

    @property
    def gradients(self) -> Quantity:
        """Gradient bytes for full training.

        Equation: One gradient of weight width per base parameter.
        """
        return self._state()[1]

    @property
    def optimizer_state(self) -> Quantity:
        """Optimizer bytes for full training.

        Equation: Base parameters times optimizer bytes per parameter.
        """
        return self._state()[2]

    @property
    def optimizer_values_per_parameter(self) -> float:
        """Optimizer storage in weight-width values per parameter.

        Equation: Optimizer bytes per parameter / bytes per value.
        """
        return (self.optimizer_bytes_per_parameter / self.bytes_per_value).to("").magnitude

    @property
    def master_weights(self) -> Quantity:
        """Full-model master copy in bytes, zero when omitted.

        Equation: Base parameters times master width.
        """
        if self.master_bytes_per_parameter is None:
            return Q_(0, "byte")
        return (self.workload.parameters.to("count").magnitude * self.master_bytes_per_parameter).to("byte")

    @property
    def bytes_per_trained_parameter(self) -> Quantity:
        """State bytes per trained parameter.

        Equation: Sum weight, gradient, optional master and optimizer widths.
        """
        master = Q_(0, "byte") if self.master_bytes_per_parameter is None else self.master_bytes_per_parameter
        return (2 * self.bytes_per_value + master + self.optimizer_bytes_per_parameter).to("byte")

    @property
    def adapter_state(self) -> Quantity:
        """Training bytes for adapters alone.

        Equation: Adapter count times state bytes per trained parameter.
        """
        return (self.adapter_count * self.bytes_per_trained_parameter).to("byte")

    # Adapter state by array: one resident copy of each.
    @property
    def adapter_weights(self) -> Quantity:
        """Adapter weight bytes.

        Equation: Adapter count times weight width.
        """
        return (self.adapter_count * self.bytes_per_value).to("byte")

    @property
    def adapter_gradients(self) -> Quantity:
        """Adapter gradient bytes.

        Equation: One gradient of weight width per adapter parameter.
        """
        return (self.adapter_count * self.bytes_per_value).to("byte")

    @property
    def adapter_master(self) -> Quantity:
        """Adapter master bytes.

        Equation: Adapter count times optional master width.
        """
        master = Q_(0, "byte") if self.master_bytes_per_parameter is None else self.master_bytes_per_parameter
        return (self.adapter_count * master).to("byte")

    @property
    def adapter_optimizer_state(self) -> Quantity:
        """Adapter optimizer bytes.

        Equation: Adapter count times optimizer bytes per parameter.
        """
        return (self.adapter_count * self.optimizer_bytes_per_parameter).to("byte")

    @property
    def adapter_fraction(self) -> float:
        """Adapter size as a fraction of the base.

        Equation: Adapter parameters / base parameters.
        """
        return self.adapter_count / self.workload.parameters.to("count").magnitude

    # Adapter run against full fine-tuning, state before activations.
    @property
    def full_state(self) -> Quantity:
        """Full training state in bytes before activations.

        Equation: Train all base parameters with adapters disabled.
        """
        return self.variant(adapter_parameters=None, adapter_rank=None).total

    @property
    def adapter_saved(self) -> Quantity:
        """State bytes saved by freezing the base.

        Equation: Full state minus current state.
        """
        return (self.full_state - self.total).to("byte")

    @property
    def adapter_reduction(self) -> float:
        """State reduction factor.

        Equation: Full state / current state.
        """
        return (self.full_state / self.total).to("").magnitude

    @property
    def adapter_kept_share(self) -> float:
        """Fraction of full state retained.

        Equation: Current state / full state.
        """
        return (self.total / self.full_state).to("").magnitude

    @property
    def frozen_share(self) -> float:
        """Fraction of state in base weights, frozen only during adapter training.

        Equation: Base weight bytes / current state bytes.
        """
        return (self.weights / self.total).to("").magnitude

    @property
    def adapter_reduction_ceiling(self) -> float:
        """Limiting reduction factor as adapter count approaches zero.

        Equation: State bytes per trained parameter / bytes per frozen weight.
        """
        return (self.bytes_per_trained_parameter / self.bytes_per_value).to("").magnitude

    @property
    def total(self) -> Quantity:
        """Resident bytes before activations.

        Equation: Add adapter state to frozen weights or count full training state including any
        master copy.
        """
        if self.adapter_count is not None:
            return (self.weights + self.adapter_state).to("byte")
        return sum(self._state()[1:], self._state()[0]) + self.master_weights

    @property
    def copies(self) -> float:
        """Resident state in base weight copies.

        Equation: Resident bytes / base weight bytes.
        """
        return (self.total / self.weights).to("").magnitude

    @property
    def fits(self) -> bool:
        """Whether the specified device holds parameter state. Missing hardware gives ``False``.

        Equation: Require a device with capacity at least as large as resident state.
        """
        return self.hardware is not None and at_most(self.total, self.hardware.memory.capacity)

    @property
    def capacity_share(self) -> float:
        """Fraction of device memory used before activations.

        Equation: Resident bytes / capacity.
        """
        return (self.total / self.hardware.memory.capacity).to("").magnitude

    @property
    def training_capacity_multiple(self) -> float:
        """Training storage in units of device capacity.

        Equation: Training bytes / capacity.
        """
        return (self.training_total / self.hardware.memory.capacity).to("").magnitude

    @property
    def resident_batch_limit(self) -> float:
        """Unrounded sequence count that fits beside resident state.

        Equation: (capacity minus resident bytes) / activation bytes per sequence.
        """
        per_sequence = self.activations / self.batch_size
        return ((self.hardware.memory.capacity - self.total) / per_sequence).to("").magnitude

    @property
    def max_resident_batch(self) -> int:
        """Whole sequences that fit, negative if state alone exceeds capacity.

        Equation: Round the resident batch limit down.
        """
        return floor_count(self.resident_batch_limit)

    @property
    def checkpoint(self) -> Quantity:
        """Full-model checkpoint bytes even in adapter mode, excluding gradients.

        Equation: Base weights + full master copy + full optimizer state.
        """
        return (self.weights + self.master_weights + self.optimizer_state).to("byte")

    def checkpoint_write_time(self, bandwidth: Quantity) -> Quantity:
        """Seconds to write the full checkpoint.

        Equation: Checkpoint bytes / write bandwidth.
        """
        return (self.checkpoint / bandwidth).to("second")

    @property
    def update_bytes_per_parameter(self) -> Quantity:
        """Bytes moved per base parameter in a full optimizer update.

        Equation: Read the gradient and read and write both optimizer state and the master or
        working weight.
        """
        p = self.workload.parameters.to("count").magnitude
        updated = (self.master_weights if self.master_bytes_per_parameter is not None else self.weights) / p
        return (self.gradients / p + 2 * updated + 2 * self.optimizer_state / p).to("byte")

    @property
    def update_traffic(self) -> Quantity:
        """Full update traffic in GB.

        Equation: Base parameter count times update bytes per parameter.
        """
        return (self.update_bytes_per_parameter * self.workload.parameters.to("count").magnitude).to("GB")

    @property
    def update_time(self) -> Quantity:
        """Minimum full update time in ms.

        Equation: Full update traffic / device memory bandwidth.
        """
        return (self.update_traffic / self.hardware.memory.bandwidth).to("ms")


class DpSgdRunScenario(BaseScenario):
    """A private training run samples examples independently at each step.

    A larger expected batch raises ``sampling_rate`` but reduces ``steps`` for the same epoch
    budget. Both matter to a privacy accountant. The requested privacy budget alone cannot tell you
    whether the run meets it.

    Notes
    -----
    Equation: Expected batch size / dataset size.

    Assumptions: The caller supplies DP-SGD training choices and an intended privacy target.

    Excludes: Computation or certification of epsilon, gradient clipping behavior, and
    remainder-batch handling beyond integer truncation.

    References
    ----------
    Derivation: An epoch samples a dataset worth of examples in expectation. Each step consumes one
    expected batch.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> scenario = Scenarios.Cifar10DpSgdRun
    >>> round(float(scenario.sampling_rate), 4)
    0.08
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    dataset_size: int
    batch_size: int  # expected examples per step under independent sampling
    clip_norm: float  # maximum gradient norm per example
    noise_multiplier: float  # noise standard deviation relative to the clipping bound
    epochs: int
    target_epsilon: float
    delta: float  # failure probability parameter for privacy accounting

    @property
    def sampling_rate(self) -> float:
        """Probability of selecting an example in one step.

        Equation: Expected batch size / dataset size.
        """
        return self.batch_size / self.dataset_size

    @property
    def steps(self) -> int:
        """Whole steps in the training budget.

        Equation: Divide epochs times dataset size by expected batch size and round down.
        """
        return floor_count(self.epochs * self.dataset_size / self.batch_size)


class AdversarialTrainingPassesScenario(BaseScenario):
    """A training step first searches for a perturbation and then learns from it.

    A longer search leaves less time for updates. ``slowdown`` counts the search even when the final
    update costs the same as ordinary training.

    Notes
    -----
    Equation: Sum of attack and update passes / ordinary passes.

    Assumptions: All declared forward-backward passes have equal cost and no reusable work.

    Excludes: Actual kernel runtime, cache reuse, and attack effectiveness.

    References
    ----------
    Derivation: Each search pass costs as much as an update pass, so their counts add.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> scenario = Scenarios.PgdSevenTraining
    >>> round(float(scenario.passes), 4)
    8.0
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    attack_passes: int  # passes spent finding the perturbation
    update_passes: int  # passes spent on the update (2 for a doubled clean-plus-adversarial batch)
    standard_passes: int = 1  # one pass per batch for standard training

    @property
    def passes(self) -> int:
        """Forward-backward passes per batch.

        Equation: Attack passes + update passes.
        """
        return self.attack_passes + self.update_passes

    @property
    def slowdown(self) -> float:
        """Work relative to ordinary training.

        Equation: Total passes / standard passes.
        """
        return self.passes / self.standard_passes


class DpTrainingPlanScenario(BaseScenario):
    """A team budgets for stronger privacy during training.

    ``cost_strong`` applies a planning multiplier to the baseline bill. Changing the privacy target
    alone leaves that estimate unchanged because the cost premium is a separate input.

    Notes
    -----
    Equation: Baseline cost times the assumed multiplier.

    Assumptions: The privacy cost multiplier is a supplied illustrative planning input.

    Excludes: A DP accountant, epsilon certification, and measured training slowdown.

    References
    ----------
    Derivation: The premium applies to the entire baseline bill. Privacy targets do not enter the
    multiplication.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> scenario = Scenarios.Gpt3PrivacyPlan
    >>> round(float(scenario.cost_strong.magnitude), 4)
    13800000.0
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    epsilon_strong: float
    epsilon_moderate: float
    epsilon_weak: float
    base_cost: Quantity  # baseline training bill in USD
    cost_multiplier: float
    accuracy_drop_strong: float  # percent
    accuracy_drop_moderate: float  # percent
    clipped_share: float  # percent of per-example gradients clipped
    overhead_moderate: float  # percent

    @property
    def cost_strong(self) -> Quantity:
        """Budget in USD for stronger privacy.

        Equation: Baseline bill times the assumed cost multiplier.
        """
        return (self.base_cost * self.cost_multiplier).to("USD")


class AttentionTilingScenario(BaseScenario):
    """An attention kernel works on a square of scores or on small tiles.

    Each query compares with every key. Tiling lets the kernel retain row summaries instead of
    entire score matrices. ``stored_ratio`` compares retained bytes even though both kernels
    consider the same pairs.

    Notes
    -----
    Equation: Storage ratio = (input and output bytes + square matrix bytes) / (input and output
    bytes + row summary bytes).

    Assumptions: Dense square scores use fixed precision and tiles divide the sequence length
    exactly.

    Excludes: Kernel workspace, inter-head buffer reuse, and measured FlashAttention memory or
    speed.

    References
    ----------
    Derivation: Dense scores need a value per query and key pair. A row summary needs space only per
    query.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.AttentionScores4096TokensFp32
    >>> value = case.score_matrix
    >>> print(f"{value:.3f~P}")
    67.109 MB
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    seq_len: int  # tokens per sequence
    head_dim: int
    tile: int  # tokens along each side
    heads: int
    bytes_per_value: Quantity
    io_tensors: int = 4  # Q, K, V, and the output
    stored_square_matrices: int = 2  # scores and probabilities
    row_statistics: int = FLASH_ATTENTION_ROW_STATISTICS  # summary values kept per query

    @property
    def score_matrix(self) -> Quantity:
        """Score storage in MB for one head.

        Equation: Sequence length squared times bytes per value.
        """
        return (self.seq_len**2 * self.bytes_per_value).to("MB")

    @property
    def all_heads_scores(self) -> Quantity:
        """Score storage in GB across heads.

        Equation: Head count times bytes per score matrix.
        """
        return (self.heads * self.score_matrix).to("GB")

    @property
    def tile_bytes(self) -> Quantity:
        """One square tile in KB.

        Equation: Tile side squared times bytes per value.
        """
        return (self.tile**2 * self.bytes_per_value).to("KB")

    @property
    def tiles_per_side(self) -> int:
        """Whole tiles along one axis.

        Equation: Sequence length / tile side rounded down.
        """
        return self.seq_len // self.tile

    @property
    def tile_count(self) -> int:
        """Tiles in one score matrix.

        Equation: Square the count along one axis.
        """
        return self.tiles_per_side**2

    @property
    def qkv_bytes(self) -> Quantity:
        """Query, key and value storage in MB per head.

        Equation: Sum the token-by-head-width arrays at the chosen precision.
        """
        return (3 * self.seq_len * self.head_dim * self.bytes_per_value).to("MB")

    @property
    def io_bytes(self) -> Quantity:
        """Input and output storage in MB per head.

        Equation: Tensor count times sequence length times head width times bytes per value.
        """
        return (self.io_tensors * self.seq_len * self.head_dim * self.bytes_per_value).to("MB")

    @property
    def stored_standard(self) -> Quantity:
        """Standard storage in MB per head.

        Equation: Input and output bytes + stored square matrices.
        """
        return (self.io_bytes + self.stored_square_matrices * self.score_matrix).to("MB")

    @property
    def stored_flash(self) -> Quantity:
        """Tiled storage in MB per head.

        Equation: Input and output bytes + statistics per row times rows times bytes per value.
        """
        return (self.io_bytes + self.row_statistics * self.seq_len * self.bytes_per_value).to("MB")

    @property
    def stored_ratio(self) -> float:
        """Storage reduction factor.

        Equation: Standard bytes / tiled bytes.
        """
        return (self.stored_standard / self.stored_flash).to("").magnitude


class TokenizedBatchFeedScenario(BaseScenario):
    """A host converts text to token IDs and sends each batch to an accelerator.

    The device waits for both operations before computing. ``busy_fraction`` uses a single host
    core. Adding workers changes ``parallel_tokenization_time`` alone, so that estimate still leaves
    the copy to pay for.

    Notes
    -----
    Equation: Compute time / (tokenization time + copy time + compute time).

    Assumptions: Preparation and compute are serial. Multiple workers scale tokenization ideally in
    the separate parallel estimate.

    Excludes: Overlap, tokenizer imbalance, and parallel workers in busy_fraction, which uses
    single-core prep_time.

    References
    ----------
    Derivation: The host finishes tokenization before transfer, and the device starts after
    transfer, so the durations add.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.Gpt2XlSingleCoreTokenizerFeed
    >>> value = case.tokenization_time
    >>> print(f"{value:.3f~P}")
    0.655 s
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    compute_time: Quantity  # accelerator time per batch
    tokens_per_batch: int
    token_rate: Quantity  # tokens per second on one host core
    bytes_per_token: Quantity  # token ids as stored for the copy
    link_bandwidth: Quantity  # bytes per second
    workers: int = 1  # parallel host tokenizers

    @property
    def tokenization_time(self) -> Quantity:
        """Seconds to tokenize a batch on one core.

        Equation: Batch tokens / single-core rate.
        """
        return (self.tokens_per_batch / self.token_rate).to("s")

    @property
    def parallel_tokenization_time(self) -> Quantity:
        """Ideal seconds to tokenize across workers.

        Equation: Single-core time / worker count.
        """
        return (self.tokenization_time / self.workers).to("s")

    @property
    def batch_bytes(self) -> Quantity:
        """Token ID bytes per batch.

        Equation: Batch tokens times bytes per token.
        """
        return (self.tokens_per_batch * self.bytes_per_token).to("byte")

    @property
    def transfer_time(self) -> Quantity:
        """Seconds to copy the batch.

        Equation: Batch bytes / link bandwidth.
        """
        return (self.batch_bytes / self.link_bandwidth).to("s")

    @property
    def prep_time(self) -> Quantity:
        """Seconds to prepare a batch on one core and copy it.

        Equation: Single-core tokenization time + transfer time.
        """
        return (self.tokenization_time + self.transfer_time).to("s")

    @property
    def busy_fraction(self) -> float:
        """Fraction of time the accelerator computes.

        Equation: Compute time / (single-core preparation time + compute time).
        """
        return (self.compute_time / (self.prep_time + self.compute_time)).to("").magnitude


class TargetMaskScenario(BaseScenario):
    """Only selected tokens in a conversation count toward the training loss.

    A response can stay visible as context without contributing to the loss. Compare the target
    counts in ``result`` to see what including the reviewed rationale adds.

    Notes
    -----
    Equation: ``TargetMaskModel`` counts selected response tokens with and without rationale tokens.

    Assumptions: The prompt includes the initial boundary position.

    Excludes: Padding and any weighting among selected tokens.

    References
    ----------
    Implementation reference: ``mlsysim.solvers.TargetMaskModel``.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.RecoveryRecordTargetMask
    >>> value = case.result.targets_without_rationale
    >>> print(value)
    800
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    prompt: int  # includes the initial boundary position
    task: int  # task tokens
    rationale: int  # optional reviewed rationale
    response: int  # policy responses with their stop tokens
    observation: int  # observation tokens
    unselected_response: int  # responses retained as context, not targets

    @property
    def result(self):
        """Supervised token counts.

        Equation: Subtract context-only responses from response tokens and optionally add rationale
        tokens.
        """
        from ..solvers import TargetMaskModel

        return TargetMaskModel().solve(
            self.prompt, self.task, self.rationale, self.response, self.observation, self.unselected_response
        )


class PerInvocationSerializationScenario(BaseScenario):
    """A conversation becomes a separate training record for each model call.

    Later calls need the earlier turns as context. ``result.expansion`` shows why saving each prefix
    makes storage grow faster than conversation length.

    Notes
    -----
    Equation: ``PerInvocationSerializationModel`` divides the sum of prefix lengths by the length of
    the final record.

    Assumptions: Every turn adds the same number of tokens.

    Excludes: Prefix sharing across records.

    References
    ----------
    Implementation reference: ``mlsysim.solvers.PerInvocationSerializationModel``.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.RepairTrajectoryPerCallExamples
    >>> value = case.result.expansion
    >>> print(f"{value:.3g}")
    15.5
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    turns: int
    tokens_per_turn: int

    @property
    def result(self):
        """Storage expansion factor.

        Equation: Sum all prefix lengths and divide by final conversation length.
        """
        from ..solvers import PerInvocationSerializationModel

        return PerInvocationSerializationModel().solve(self.turns, self.tokens_per_turn)


class LossNormalizationScenario(BaseScenario):
    """A long conversation shares a batch with shorter examples.

    Splitting it into records gives it more votes when each record counts equally.
    ``result.focus_token_share`` stays unchanged if the same tokens still supply the targets.

    Notes
    -----
    Equation: ``LossNormalizationModel`` compares the focus trajectory's share of all targets with
    its share of all records.

    Assumptions: Splitting preserves the selected targets.

    Excludes: Changes to context or target selection at split boundaries.

    References
    ----------
    Implementation reference: ``mlsysim.solvers.LossNormalizationModel``.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.RepairTraceWithLookupWeighting
    >>> value = case.result.focus_token_share
    >>> print(f"{value:.3g}")
    0.97
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    focus_targets: int  # selected tokens across all focus records
    other_examples: int
    other_targets: int  # selected tokens per other example
    focus_pieces: int = 1  # records made from the long trajectory

    @property
    def result(self):
        """Loss shares as fractions.

        Equation: Divide focus targets by all targets or focus records by all records.
        """
        from ..solvers import LossNormalizationModel

        return LossNormalizationModel().solve(
            self.focus_targets, self.other_examples, self.other_targets, self.focus_pieces
        )


class SequencePackingScenario(BaseScenario):
    """Examples of different lengths must fit into equal token buffers.

    Padding every example to the longest wastes room. Packing several into a buffer can help, but a
    poor fit leaves gaps. Read ``result.packed_occupancy`` for the fraction filled.

    Notes
    -----
    Equation: ``SequencePackingModel`` places the longest examples first and divides used tokens by
    allocated capacity.

    Assumptions: Each example fits intact in a buffer and takes the first available space that fits.

    Excludes: Splitting examples and finding an optimal packing.

    References
    ----------
    Implementation reference: ``mlsysim.solvers.SequencePackingModel``.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.EightExamplePackingBatch
    >>> value = case.result.packed_occupancy
    >>> print(f"{value:.3g}")
    0.766
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    lengths: List[int]  # tokens per record
    capacity: int  # tokens per buffer

    @property
    def result(self):
        """Fraction of packed capacity used.

        Equation: Divide stored tokens by capacity across buffers filled longest first.
        """
        from ..solvers import SequencePackingModel

        return SequencePackingModel().solve(self.lengths, self.capacity)


class PreferencePairScenario(BaseScenario):
    """A policy and a reference model score a preferred answer and a rejected answer.

    The policy can favor the preferred answer yet favor it less strongly than the reference does.
    ``result.loss`` depends on that change in preference.

    Notes
    -----
    Equation: ``PreferencePairModel`` takes the negative log sigmoid of the scaled policy margin
    relative to the reference margin.

    Assumptions: Scores sum log probabilities over selected tokens.

    Excludes: Sequence length correction and extra supervised losses.

    References
    ----------
    Implementation reference: ``mlsysim.solvers.PreferencePairModel``.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.RepairPreferencePair
    >>> value = case.result.loss
    >>> print(f"{value:.3g}")
    0.437
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    policy_preferred: float  # sum of selected token log probabilities
    reference_preferred: float  # sum of selected token log probabilities
    policy_dispreferred: float  # sum of selected token log probabilities
    reference_dispreferred: float  # sum of selected token log probabilities
    beta: float  # scale on the preference margin

    @property
    def result(self):
        """Pair loss in nats.

        Equation: Apply negative log sigmoid to the scaled difference between policy and reference
        log probability margins.
        """
        from ..solvers import PreferencePairModel

        return PreferencePairModel().solve(
            self.policy_preferred,
            self.reference_preferred,
            self.policy_dispreferred,
            self.reference_dispreferred,
            self.beta,
        )


class RewardCompositionScenario(BaseScenario):
    """A verifier accepts some incorrect answers along with correct ones.

    When the policy rarely succeeds, failures have many more chances to slip through.
    ``result.false_share`` measures contamination among accepted answers.

    Notes
    -----
    Equation: ``RewardCompositionModel`` divides expected false accepts by all expected accepts.

    Assumptions: Conditional acceptance rates apply across tasks.

    Excludes: Differences in difficulty and sampling fluctuations.

    References
    ----------
    Implementation reference: ``mlsysim.solvers.RewardCompositionModel``.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.VerifierFalseAcceptsAtTenPercentPass
    >>> value = case.result.false_share
    >>> print(f"{value:.3g}")
    0.184
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    tasks: int
    group: int  # rollouts per task
    pass_rate: float  # true pass probability of one rollout
    false_accept_rate: float  # P(accept | failure)
    valid_accept_rate: float  # P(accept | pass)

    @property
    def result(self):
        """Fraction of accepts that are wrong.

        Equation: Expected false accepts / expected total accepts.
        """
        from ..solvers import RewardCompositionModel

        return RewardCompositionModel().solve(
            self.tasks, self.group, self.pass_rate, self.false_accept_rate, self.valid_accept_rate
        )


class CenteredRewardScenario(BaseScenario):
    """A passing answer and a failing answer receive scores relative to a baseline.

    Moving the baseline changes the sign a score can take. The gap between the scores in ``result``
    stays the same.

    Notes
    -----
    Equation: ``CenteredRewardModel`` subtracts the same baseline from each reward.

    Assumptions: Both outcomes use the same baseline.

    Excludes: Group scaling and intermediate rewards.

    References
    ----------
    Implementation reference: ``mlsysim.solvers.CenteredRewardModel``.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.BinaryRewardFixedBaseline
    >>> value = case.result.passing_score
    >>> print(f"{value:.3g}")
    0.75
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    baseline: float
    passing_reward: float
    failing_reward: float

    @property
    def result(self):
        """Centered scores in reward units.

        Equation: Subtract the common baseline from each terminal reward.
        """
        from ..solvers import CenteredRewardModel

        return CenteredRewardModel().solve(self.baseline, self.passing_reward, self.failing_reward)


class ForkValueScenario(BaseScenario):
    """A model samples endings before and after a turn to estimate whether it helped.

    More endings cost more generation but reduce sampling uncertainty. Compare ``result.difference``
    with the resolution threshold before attributing a small gain to the turn.

    Notes
    -----
    Equation: ``ForkValueModel`` divides the change in passes by endings per side. A change counts
    as resolved when its magnitude reaches twice the worst-case standard error of the difference.
    This is a rule of thumb for sampling noise.

    Assumptions: Both sets contain equally many independent binary trials.

    Excludes: Correlation between paired endings and systematic verifier errors.

    References
    ----------
    Implementation reference: ``mlsysim.solvers.ForkValueModel``.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.DebuggerTurnForkValue
    >>> value = case.result.difference
    >>> print(f"{value:.3g}")
    0.55
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    continuations: int  # per fork
    passes_before: int
    passes_after: int

    @property
    def result(self):
        """Change in pass probability.

        Equation: Divide the change in passes by continuations per fork.
        """
        from ..solvers import ForkValueModel

        return ForkValueModel().solve(self.continuations, self.passes_before, self.passes_after)


class ContinuationForkCostScenario(BaseScenario):
    """A model tries several endings from selected points in a conversation.

    An early branch has more turns left to generate. ``result.multiple`` shows why moving a fork
    earlier can cost more even with the same branch count.

    Notes
    -----
    Equation: ``ContinuationForkCostModel`` adds the tokens remaining at each fork for every branch
    and compares the total including the original path with the original length.

    Assumptions: Each branch completes the remaining turns at the same length per turn.

    Excludes: Time to process prefixes and verify answers.

    References
    ----------
    Implementation reference: ``mlsysim.solvers.ContinuationForkCostModel``.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.ThirtyTurnForksAtEveryBoundary
    >>> value = case.result.multiple
    >>> print(f"{value:.3g}")
    117
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    turns: int
    tokens_per_turn: int
    branches: int  # continuations per fork
    boundaries: Optional[List[int]] = None  # completed turns at forks. None selects all turns

    @property
    def result(self):
        """Generation cost relative to the original path.

        Equation: Divide original plus branch tokens by original tokens.
        """
        from ..solvers import ContinuationForkCostModel

        return ContinuationForkCostModel().solve(self.turns, self.tokens_per_turn, self.branches, self.boundaries)


class GroupCoefficientsScenario(BaseScenario):
    """Answers to the same task receive scores relative to their group.

    Subtracting the mean rewards an unusually good answer. Dividing by the spread changes the size
    of that reward. Read ``result.coefficients`` to see why a unanimous group gives no direction
    with a positive stabilizer.

    Notes
    -----
    Equation: ``GroupCoefficientsModel`` divides centered rewards by the group standard deviation
    plus the stabilizer.

    Assumptions: The variance divides the sum of squared deviations by group size by default. With
    ``bessel=True`` the divisor is group size minus one.

    Excludes: Comparisons across groups and clipping.

    References
    ----------
    Implementation reference: ``mlsysim.solvers.GroupCoefficientsModel``.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.RepairGroupOnePassOfThree
    >>> value = case.result.std
    >>> print(f"{value:.3g}")
    0.471
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    rewards: List[float]
    stabilizer: float  # epsilon added to the dispersion
    bessel: bool = False  # divide the variance by G - 1 instead of G

    @property
    def result(self):
        """Dimensionless coefficients.

        Equation: Divide each centered reward by the standard deviation plus the stabilizer.
        """
        from ..solvers import GroupCoefficientsModel

        return GroupCoefficientsModel().solve(self.rewards, self.stabilizer, self.bessel)


class LengthNormalizationScenario(BaseScenario):
    """A short answer and a long answer carry equal total weight.

    Averaging within each answer spreads that weight over its tokens. ``result.per_token_ratio``
    shows how much more influence each short-answer token gets.

    Notes
    -----
    Equation: ``LengthNormalizationModel`` divides the longer length by the shorter to compare token
    weights.

    Assumptions: The answers share a coefficient and have positive lengths.

    Excludes: Differences in token gradients.

    References
    ----------
    Implementation reference: ``mlsysim.solvers.LengthNormalizationModel``.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.ShortAndLongFailureLengths
    >>> value = case.result.per_token_ratio
    >>> print(f"{value:.3g}")
    32
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    short_tokens: int
    long_tokens: int

    @property
    def result(self):
        """Short-to-long token weight ratio.

        Equation: Long answer length / short answer length.
        """
        from ..solvers import LengthNormalizationModel

        return LengthNormalizationModel().solve(self.short_tokens, self.long_tokens)


class RolloutStepBudgetScenario(BaseScenario):
    """A policy generates a group of answers for every training task.

    Larger groups consume more tokens but make a mix of successes and failures more likely. Read
    ``result.step_tokens`` alongside ``result.contrast`` because unanimous groups offer no
    within-task comparison.

    Notes
    -----
    Equation: ``RolloutStepBudgetModel`` multiplies group size by task count and tokens per answer.
    For pass probability p and group size g, contrast is ``1 - p**g - (1 - p)**g``. This removes
    groups where everyone passes or everyone fails.

    Assumptions: Independent answers share a pass probability and length.

    Excludes: Variable stopping times and correlated attempts.

    References
    ----------
    Implementation reference: ``mlsysim.solvers.RolloutStepBudgetModel``.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.HardTaskRolloutStep
    >>> value = case.result.step_tokens
    >>> print(value)
    62914560
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    tasks: int
    group: int  # answers sampled per task
    turns: int
    tokens_per_turn: int
    pass_rate: float  # success probability per answer

    @property
    def result(self):
        """Generated tokens per update.

        Equation: Tasks times answers per task times turns times tokens per turn.
        """
        from ..solvers import RolloutStepBudgetModel

        return RolloutStepBudgetModel().solve(self.tasks, self.group, self.turns, self.tokens_per_turn, self.pass_rate)


class RepeatedVerificationScenario(BaseScenario):
    """A candidate must pass every repeat of a noisy check.

    Repeating the check filters out lucky mistakes but also rejects more correct answers. Compare
    ``result.incorrect_accepted`` with ``result.correct_rejected``. Separately,
    ``result.group_false_pass`` gives the chance that at least one incorrect candidate passes when
    all candidates are wrong and each gets a single trial.

    Notes
    -----
    Equation: ``RepeatedVerificationModel`` raises the probability of passing a trial to the number
    of independent trials required.

    Assumptions: Trials are independent with constant odds for each candidate type.

    Excludes: Shared timing disturbances across trials.

    References
    ----------
    Implementation reference: ``mlsysim.solvers.RepeatedVerificationModel``.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.FlakyRaceTestAllPassRule
    >>> value = case.result.group_false_pass
    >>> print(f"{value:.3g}")
    0.972
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    incorrect_pass: float  # P(one trial passes | incorrect candidate)
    correct_pass: float  # P(one trial passes | correct candidate)
    trials: int
    group: int  # candidates graded once each in one group

    @property
    def result(self):
        """Acceptance and rejection probabilities.

        Equation: Raise the single-trial pass probability to the trial count for acceptance.
        """
        from ..solvers import RepeatedVerificationModel

        return RepeatedVerificationModel().solve(self.incorrect_pass, self.correct_pass, self.trials, self.group)


class RatioClipScenario(BaseScenario):
    """A training objective clips the ratio of new to old token probability.

    The same relative allowance gives a rare token a smaller absolute increase. ``result.ceiling``
    marks where the objective clips the ratio. A threshold above certainty lies beyond any
    possible probability, so the upper clip cannot bind. The optimizer can still move past a
    reachable threshold.

    Notes
    -----
    Equation: ``RatioClipModel`` adds the old probability times the clip allowance to the old
    probability.

    Assumptions: The clip is symmetric around an unchanged probability ratio.

    Excludes: Redistribution among other tokens and the actual optimizer step.

    References
    ----------
    Implementation reference: ``mlsysim.solvers.RatioClipModel``.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.DominantTokenRatioClip
    >>> value = case.result.ceiling
    >>> print(f"{value:.3g}")
    1.08
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    epsilon: float  # relative clip allowance
    probability: float  # token probability before the update

    @property
    def result(self):
        """Upper clip threshold in probability units.

        Equation: Old probability + old probability times the relative clip allowance.
        """
        from ..solvers import RatioClipModel

        return RatioClipModel().solve(self.epsilon, self.probability)


class RolloutSlotCycleScenario(BaseScenario):
    """A sandbox runs an episode and then resets for the next one.

    Restoring a snapshot frees a slot sooner. ``result.capacity_ratio`` shows why a large reset
    saving can make little difference when model calls dominate.

    Notes
    -----
    Equation: ``RolloutSlotCycleModel`` divides slot count by episode duration including reset time.

    Assumptions: Each slot runs one episode at a time with serial calls.

    Excludes: Queueing for shared tools and model servers.

    References
    ----------
    Implementation reference: ``mlsysim.solvers.RolloutSlotCycleModel``.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.RepairRolloutSlotResets
    >>> value = case.result.capacity_ratio
    >>> print(f"{value:.3g}")
    1.77
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    slots: int  # concurrent sandbox instances
    decisions: int  # model calls per episode
    model_time: Quantity  # per decision
    tool_time: Quantity  # per decision
    assessment_time: Quantity  # per episode
    cold_reset: Quantity  # time to start a fresh sandbox
    snapshot_reset: Quantity  # time to restore saved state

    @property
    def result(self):
        """Episode rates per hour and their ratio.

        Equation: Divide available slots by decision, assessment and reset time combined.
        """
        from ..solvers import RolloutSlotCycleModel

        return RolloutSlotCycleModel().solve(
            self.slots,
            self.decisions,
            self.model_time,
            self.tool_time,
            self.assessment_time,
            self.cold_reset,
            self.snapshot_reset,
        )


class GroupBarrierScenario(BaseScenario):
    """A group of workers waits for its slowest answer.

    Fast workers finish early but cannot start the next group. ``result.idle_share`` measures the
    fraction of available worker time lost to that wait.

    Notes
    -----
    Equation: ``GroupBarrierModel`` divides the difference between maximum and mean latency by
    maximum latency.

    Assumptions: Workers start together and each runs one answer.

    Excludes: Reassigning workers as they finish.

    References
    ----------
    Implementation reference: ``mlsysim.solvers.GroupBarrierModel``.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.RolloutGroupOfFourBarrier
    >>> value = case.result.idle_share
    >>> print(f"{value:.3g}")
    0.653
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    latencies: List[Quantity]  # elapsed time per answer

    @property
    def result(self):
        """Idle fraction of worker time.

        Equation: Divide the gap between maximum and mean latency by maximum latency.
        """
        from ..solvers import GroupBarrierModel

        return GroupBarrierModel().solve(self.latencies)


class VerifierPoolScenario(BaseScenario):
    """A pool checks incoming trajectories several times each.

    Extra trials occupy more slots. A lower utilization target reserves spare capacity for bursts.
    ``result.slots`` rounds the required pool up to whole workers.

    Notes
    -----
    Equation: ``VerifierPoolModel`` rounds up arrival rate times worker time per trajectory divided
    by target utilization.

    Assumptions: Every trial runs and workers serve one trial at a time.

    Excludes: Early exits and a bound on queueing delay.

    References
    ----------
    Implementation reference: ``mlsysim.solvers.VerifierPoolModel``.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.RepairVerifierPool
    >>> value = case.result.slots
    >>> print(value)
    960
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    trajectories: int  # per interval
    interval: Quantity  # time between arrivals of batches
    trials: int  # per trajectory. All execute in this sizing case
    trial_time: Quantity  # worker time per trial
    target_utilization: float  # desired busy fraction per worker

    @property
    def result(self):
        """Required worker count.

        Equation: Divide arrival rate times trials times trial duration by target utilization and
        round up.
        """
        from ..solvers import VerifierPoolModel

        return VerifierPoolModel().solve(
            self.trajectories, self.interval, self.trials, self.trial_time, self.target_utilization
        )


class PerExampleGradientScenario(BaseScenario):
    """A private training step keeps a separate gradient for each example.

    Separate gradients let the trainer limit each example's influence before averaging.
    ``per_batch`` shows why a model that fits easily can still exhaust memory when all those
    gradients coexist.

    Notes
    -----
    Equation: Batch size times the bytes of one full gradient.

    Assumptions: Each example retains a separate dense full-parameter gradient at the selected
    precision.

    Excludes: Ghost clipping, microbatching, optimizer state, activations, and a
    differential-privacy guarantee.

    References
    ----------
    Derivation: Each example contributes a gradient value for every parameter before the batch is
    reduced.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> scenario = Scenarios.DpSgdPerExampleGradients
    >>> value = scenario.per_batch(next(iter(scenario.models)))
    >>> str(value.units)
    'B'
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    models: Dict[str, Workload]
    batch_size: int
    bytes_per_param: Quantity

    def per_example(self, name: str) -> Quantity:
        """Gradient bytes for one example of the named model.

        Equation: Model parameters times bytes per gradient value.
        """
        return self.models[name]._training_bytes(self.bytes_per_param).to("byte")

    def per_batch(self, name: str) -> Quantity:
        """Gradient bytes retained across the batch.

        Equation: Batch size times gradient bytes per example.
        """
        return (self.per_example(name) * self.batch_size).to("byte")
