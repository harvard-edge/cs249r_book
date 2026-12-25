"""How long a batch takes on one accelerator and what limits its speed.

Start with Engine.solve. It counts the arithmetic and the bytes that must move,
then times each at the rate the device can sustain under the chosen assumptions.
Read PerformanceProfile.feasible first. A time can appear even when the weights
do not fit. Use Engine.sweep to compare inference batches, devices, and formats.
"""

import math
import warnings

from pydantic import BaseModel, ConfigDict, Field, computed_field, field_serializer, field_validator
from typing import Optional, List
from ..core.units import ureg, Q_, resolve_precision
from . import calibration as cal
from ..physics import calc_bottleneck
from ..physics.memory import _storage_bytes
from ..core.exceptions import OOMError
from ..core._validation import validate_count, validate_nonnegative, validate_range, validate_zero_stage
from ..core.types import require_unit_family, serialize_quantity
from ..models.types import DiffusionWorkload, SSMWorkload, TransformerWorkload, Workload
from ..hardware.types import HardwareNode, Quantity

__all__ = ["PerformanceProfile", "Engine"]


def _training_pass_policy(activation_recomputation: bool) -> tuple[int, str]:
    """Executed forward-equivalent passes and the activation recomputation policy."""
    return (4, "full") if activation_recomputation else (3, "none")


# Adapter rank for Transformers, matching TransformerWorkload.training_memory's default.
_LORA_RANK = 16


def _lora_adapter_fraction(model, tp_size=1, pp_size=1, ep_size=1):
    """Adapter parameters on each device as a fraction of its base weights."""
    if isinstance(model, TransformerWorkload):
        return model._lora_trainable_fraction(_LORA_RANK, tp_size, pp_size, ep_size)
    return 0.01  # assumed: other models have no adapter geometry to count


_NO_ACTIVATION_ESTIMATE = (
    "Memory counts training state only: this kind of model has no estimate for saved activations."
)


def _saved_feature_map_bytes(model, bytes_per_value, batch_size):
    """Feature maps a training step keeps for the backward pass, or None when the model lists none.

    Backpropagation needs every layer's output from the forward pass, so one
    copy of the feature maps stays resident for each sample in the batch.
    """
    feature_maps = getattr(model, "feature_map_elements", None)
    if feature_maps is None:
        return None
    return feature_maps.m_as("count") * bytes_per_value.m_as("byte") * batch_size * ureg.byte


def _weight_count(model, weight_bytes, bytes_per_param):
    """Trainable values in a model. A recommender declares its table entries, not parameters."""
    for declared in (model.parameters, model.embedding_entries):
        if declared is not None:
            return declared.m_as(ureg.count)
    return (weight_bytes / bytes_per_param).m_as("dimensionless")


def _fallback_training_state(weight_bytes, weight_count, *, is_lora, zero_stage, dp_size):
    """Frozen and trained bytes on one rank, for models with no memory model of their own.

    ZeRO splits the optimizer state across data-parallel ranks at stage 1, the gradients
    as well at stage 2, and the weights as well at stage 3. Saved activations are not counted.
    """
    if is_lora:
        frozen = weight_bytes
        weights = gradients = weight_bytes * _lora_adapter_fraction(None)
        optimizer = weight_bytes * 0.1 - weights - gradients  # 10% allowed for all adapter state
    else:
        frozen = weight_bytes * 0
        weights = gradients = weight_bytes
        # Adam keeps full-precision master weights and two moments.
        optimizer = weight_count * Q_(cal.TRAINING_OPTIMIZER_BYTES_ADAM, "byte")
    optimizer = optimizer / (dp_size if zero_stage >= 1 else 1)
    gradients = gradients / (dp_size if zero_stage >= 2 else 1)
    kept = dp_size if zero_stage >= 3 else 1
    return frozen / kept, weights / kept + gradients + optimizer


def _warn_training_context(model, seq_len, *, stacklevel):
    """Flag training estimates beyond the model's declared context."""
    limit = getattr(model, "context_length", None)
    if limit and seq_len > limit:
        warnings.warn(
            f"seq_len ({seq_len}) exceeds the {limit}-token context of {model.name}. "
            "Training work scales with seq_len, so pass the sequence length you train on.",
            stacklevel=stacklevel,
        )


def _training_work_per_sample(model, reference_ops, seq_len, include_attention_flops):
    """Forward FLOPs and tokens per complete training sample, before partitioning."""
    if isinstance(model, TransformerWorkload):
        _warn_training_context(model, seq_len, stacklevel=4)
        work = model.training_forward_ops(
            seq_len, reference_ops=reference_ops, include_attention_flops=include_attention_flops
        )
        return work, seq_len
    if isinstance(model, SSMWorkload):
        return reference_ops * seq_len, seq_len
    if isinstance(model, DiffusionWorkload):
        return model._denoising_step_ops(), 1
    return reference_ops, 1


class PerformanceProfile(BaseModel):
    """Roofline and capacity estimates for one batch.

    Engine.solve profiles one accelerator. DistributedModel uses the same
    fields for a replica’s local batch before fleet communication and pipeline
    bubbles. Capacity and bandwidth are per accelerator in both cases.
    Read ``feasible`` before interpreting the latency.
    """
    model_config = ConfigDict(arbitrary_types_allowed=True)
    latency: Quantity
    """Milliseconds for the batch, including the larger of compute and memory time plus dispatch
    and layer overhead."""
    latency_compute: Quantity
    """Milliseconds of batch arithmetic at the efficiency-adjusted compute ceiling."""
    latency_memory: Quantity
    """Milliseconds to move the modeled batch traffic through the selected memory tiers."""
    latency_overhead: Quantity
    """Milliseconds of device dispatch and framework layer overhead for the batch."""
    throughput: Quantity
    """Samples per second, computed as batch size divided by batch latency. A training sample is
    one sequence for sequence models."""
    bottleneck: str
    """Larger of the compute and memory bounds. See overhead_dominated for the separate dispatch
    and layer costs."""
    arithmetic_intensity: Quantity
    """Batch FLOPs divided by modeled memory traffic in bytes, in FLOP/byte."""
    energy: Quantity = Field(description="Modeled batch joules, or a NaN joule quantity when unestimated.")
    """Joules over the full batch latency, summed across accelerators in a model-parallel replica.
    The magnitude is NaN when device power is unavailable."""
    memory_footprint: Quantity
    """Resident bytes on one accelerator. Inference counts weights. Training uses the workload’s
    training_memory method when available. A model that lists feature_map_elements adds one copy of its feature maps per
    sample. A model with neither has no estimate for saved activations, and its trace says so."""
    peak_flops_actual: Quantity
    """Compute ceiling in FLOP/s after applying the selected precision and assumed efficiency."""
    peak_bw_actual: Quantity
    """Bandwidth in bytes/s used for this batch, including the effective rate across memory tiers
    when offloading."""
    mfu: float # Model FLOPs Utilization
    """Fraction of peak FLOP/s used by the model’s required work over batch latency. Excludes
    recomputation."""
    hfu: float # Hardware FLOPs Utilization
    """Fraction of peak FLOP/s used by all modeled batch work, including recomputation."""
    feasible: bool
    """True when the modeled footprint fits device memory. When false, returned timings assume
    host offload, except on an execute-in-place MCU, which has no host tier and keeps its on-chip
    timing. Inference omits KV and runtime workspaces."""
    constraint_trace: Optional[List[str]] = Field(
        default=None,
        description="A trace of physical constraints evaluated during the solve. If feasible=False, this explains why."
    )
    """Descriptions of the constraints and assumptions evaluated for this batch."""
    offload_spill_bytes: Optional[Quantity] = None
    """Bytes of modeled footprint above device capacity, or None when the footprint fits or the
    device (an execute-in-place MCU) has no host tier to spill into."""
    offload_effective_bw: Optional[Quantity] = None
    """Effective bytes/s across device and host memory. None means the footprint fits or the
    device has no modeled host offload path."""
    overhead_dominated: bool = False
    """True when dispatch and framework overhead together exceed both roofline timing terms."""

    @computed_field
    @property
    def energy_available(self) -> bool:
        """Indicate whether this model estimated batch energy.

        Returns
        -------
        bool
            True for finite joules, including a modeled zero.

        Notes
        -----
        Equation: ``isfinite(energy_in_joules)``.
        Assumptions: unavailable estimates carry a NaN joule quantity.
        Excludes: energy uncertainty, validation against power traces, and
        distinguishing different reasons for a missing estimate.

        References
        ----------
        Derivation: inspect whether the reported energy magnitude is finite.

        Examples
        --------
        >>> from mlsysim import Engine, Hardware, Models
        >>> Engine.solve(Models.Vision.ResNet50, Hardware.Cloud.T4).energy_available
        True
        """
        return math.isfinite(self.energy.m_as("joule"))

    @field_serializer("energy")
    def _serialize_energy(self, energy: Quantity) -> Optional[str]:
        return serialize_quantity(energy) if self.energy_available else None

    @field_validator("energy", mode="before")
    @classmethod
    def _restore_unavailable_energy(cls, value):
        return Q_(math.nan, "joule") if value is None else value

    @property
    def energy_per_inference(self) -> Quantity:
        """Return energy for the batch-latency window.

        Returns
        -------
        Quantity
            Stored batch energy in joules. Despite this legacy property name,
            the value is not divided by batch size. An unavailable energy
            estimate carries a NaN magnitude and energy_available is false.

        Notes
        -----
        Equation: energy_per_inference = energy. Per-sample energy is energy / B,
        where B is the batch size supplied to Engine.solve.

        Assumptions: the caller retains B; PerformanceProfile does not store it.
        The underlying energy estimate uses average power over the batch time.

        Excludes: a separate measurement of individual sample energy, device
        power-meter traces, and division by the number of samples.

        References
        ----------
        Derivation: this compatibility property returns the stored batch energy
        without arithmetic. Dividing total energy by the sample count gives
        an average per sample, not a separately simulated quantity.

        Examples
        --------
        >>> from mlsysim import Engine, Hardware, Models
        >>> profile = Engine.solve(Models.Vision.ResNet50, Hardware.Cloud.H100)
        >>> profile.energy_per_inference == profile.energy
        True
        """
        return self.energy

    def summary(self) -> str:
        """Returns a human-readable summary of the performance profile."""
        lines = [
            f"Feasible: {self.feasible}",
            f"Bottleneck: {self.bottleneck}",
            f"Latency: {self.latency:~P}",
            f"  Compute: {self.latency_compute:~P}",
            f"  Memory: {self.latency_memory:~P}",
            f"  Overhead: {self.latency_overhead:~P}",
            f"Throughput: {self.throughput:~P}",
            f"MFU: {self.mfu:.3f}",
            f"HFU: {self.hfu:.3f}",
            f"Memory Footprint: {self.memory_footprint:~P}",
        ]
        return "\n".join(lines)


class Engine:
    """Batch latency, throughput, energy, and memory requirements on one accelerator.

    **The question.** How much faster can the device process images if it takes
    several at a time?

    **The tension.** Images in a batch share a read of the weights. Each image
    still needs its own arithmetic and its own intermediate results, called
    activations. Once arithmetic takes longer than memory transfers, sharing
    the weight read saves little time.

    **The method.** Divide operations by the assumed compute rate and bytes by
    bandwidth. The roofline estimate lets the two run together, so the longer
    time sets the limit. Dispatch and per-layer overhead come on top.

    **A worked case.** ResNet50 inference on an H100 with the defaults.
    All times are in milliseconds for the whole batch.

    | Images | Arithmetic | Memory | Overhead | Batch time | Images per s |
    |-------:|-----------:|-------:|---------:|-----------:|-------------:|
    |      1 |      0.017 |  0.029 |    0.010 |      0.039 |       25,673 |
    |     16 |      0.265 |  0.234 |    0.010 |      0.275 |       58,115 |
    |     64 |      1.061 |  0.892 |    0.010 |      1.071 |       59,742 |

    At batch 16 the arithmetic already takes longer. Moving to 64 buys little
    extra throughput and makes each image wait for a much longer batch.

    **What it leaves out.** Each layer may wait on a different resource.
    Combining all the work before taking the longer time can hide those stalls.
    Inference checks space for weights alone. Use ServingModel when the cache
    of earlier tokens takes up a substantial share of memory.

    Source: Williams et al. (2009), "Roofline: An Insightful Visual
    Performance Model for Floating-Point Programs and Multicore Architectures."
    """

    @staticmethod
    def solve(model: Workload, hardware: HardwareNode, batch_size: int = 1,
              precision: str = "fp16", efficiency: float = 0.5,
              raise_errors: bool = False, is_training: bool = False,
              seq_len: int = 2048, zero_stage: int = 0, dp_size: int = 1,
              is_lora: bool = False, activation_recomputation: bool = False,
              activation_bytes_per_sample: Optional[Quantity] = None,
              layer_overhead_ms: float = cal.FRAMEWORK_LAYER_TAX_MS,
              include_attention_flops: bool = False, use_flash_attention: bool = False,
              microbatch_count: int = 1) -> PerformanceProfile:
        """Estimate one device's compute, memory, and capacity limits.

        Parameters
        ----------
        model : Workload
            Workload whose lower method supplies FLOPs and weight bytes. A dense
            autoregressive Transformer graph represents one token; a vision
            graph represents one input. A state-space model graph represents
            one recurrent step. Sequence training resolves the forward work
            for all tokens before batching. Diffusion training evaluates one
            sampled noise level per example. Inference runs the denoising schedule.
        hardware : HardwareNode
            Device specification with FLOP/s, byte/s, byte capacity, dispatch
            time, and optional TDP in watts and alternate memory tiers.
        batch_size : int, default: 1
            Positive number of samples per batch, or sequences during training.
        precision : str, default: 'fp16'
            Registered numeric format controlling bytes per weight and the
            precision-specific compute ceiling. Missing device precision
            throughput falls back to the device's default peak.
        efficiency : float, default: 0.5
            Declared compute efficiency in [1e-9, 1]. It derates FLOP/s only;
            bandwidth remains the selected tier's peak specification. This
            input is an assumption, not a fitted bandwidth efficiency.
        raise_errors : bool, default: False
            Raise OOMError for a footprint above device capacity. Otherwise
            retain feasible=False and estimate offload-limited latency (an
            execute-in-place MCU has no host tier, so it reports no spill).
        is_training : bool, default: False
            Include backward work and training state. Inference capacity
            checks weights only; use ServingModel for KV-aware capacity.
        seq_len : int, default: 2048
            Positive tokens per training sequence. Scales Transformer and
            state-space work and activation traffic, and Transformer activation
            storage. State-space capacity accounts only for model state.
        zero_stage : int, default: 0
            ZeRO stage 0, 1, 2, or 3. Splits training state across data-parallel ranks.
        dp_size : int, default: 1
            Positive data-parallel count used for ZeRO state sharding. Does
            not add distributed execution or communication to this solver.
        is_lora : bool, default: False
            Use the training-memory adapter approximation. The generic
            non-Transformer fallback takes adapters as 1% of the weights, and allows 10% of
            the weight bytes for adapters, their gradients, and optimizer state.
            On an execute-in-place MCU the frozen base weights (this rank's
            shard under ZeRO-3) are checked against flash and the mutable
            state the step writes against SRAM, each reported separately.
        activation_recomputation : bool, default: False
            Count one forward pass and approximate backpropagation as two more,
            one for input gradients and one for weight gradients. Enable recomputation
            to rebuild discarded activations with another forward pass.
            A model that lists feature_map_elements keeps one copy of its feature maps per sample for the
            backward pass, with or without recomputation. A model that lists neither
            a training memory method nor feature maps has no estimate for saved
            activations, so its footprint is training state alone and the trace says so.
        activation_bytes_per_sample : Quantity, optional
            Explicit per-sample forward activation read+write bytes, overriding
            ``model.activation_traffic_bytes``. Scaled by pass count in training.
        layer_overhead_ms : float, default: cal.FRAMEWORK_LAYER_TAX_MS
            Nonnegative extra time per layer in milliseconds, for work that the
            compute and memory terms do not cover: host launch overhead in eager
            execution, and GPU time that compiled graphs do not remove. The 0.0
            default gives a lower bound. The solver charges this once per layer
            per forward-equivalent pass, including recomputation.
        include_attention_flops : bool, default: False
            During Transformer training, model quadratic attention explicitly.
            Decoder-only models use causal attention. For an encoder with
            a complete-sequence reference, replace its included attention
            contribution at the requested length.
        use_flash_attention : bool, default: False
            Use tiled attention's saved activation footprint during Transformer training.
            Both kernels use the same residual-stream traffic floor and pass count.
            Timing excludes dense attention spills and kernel-internal softmax replay.
        microbatch_count : int, default: 1
            Training only. Pieces the batch is split into and run one after another. Each
            piece that holds a sample reads the weights again. The memory footprint and
            layer overhead still describe the whole batch run at once.

        Returns
        -------
        PerformanceProfile
            Modeled batch latency in milliseconds, throughput in samples/s,
            energy in joules, byte footprint, utilization fractions, selected
            resource bound, and feasibility trace. A false capacity flag remains
            false even when an offload-latency estimate is returned.

        See Also
        --------
        mlsysim.physics.performance.calc_bottleneck : Compute and memory bounds.
        mlsysim.solvers.ServingModel : KV-aware prefill and decode estimates.
        mlsysim.models.types.TransformerWorkload.training_memory : Training state.

        Notes
        -----
        Equation: ``T = max(T_compute, T_mem) + T_dispatch + L * T_layer * ops_multiplier``.
        Here ``T_compute = F_batch / (eta * F_peak)``.
        Total traffic is ``M_traffic = W * weight_passes + B * A_sample``, where ``A_sample`` comes
        from ``model.activation_traffic_bytes`` (or ``activation_bytes_per_sample``).
        Inference reads weights once per graph weight pass. Training reads the weights, and any
        LoRA adapters, once per nonempty microbatch.
        Without host offload, ``T_mem = M_traffic / BW``. With host offload, the
        resident fraction ``f_res = M_cap / M_footprint`` uses HBM bandwidth and
        spilled fraction ``1 - f_res`` uses ``min(BW_HBM, BW_PCIe)``, giving
        ``T_mem = M_traffic * (f_res / BW_HBM + (1 - f_res) / BW_offload)``. This splits traffic
        in proportion to storage and adds transfer times. It can overstate the delay if
        frequently read weights stay local or the transfers overlap.

        Assumptions: architecture-derived activation traffic follows
        ``Workload.activation_traffic_bytes`` (feature-map read+write for CNNs,
        residual-stream sublayer traffic for Transformers/SSMs). For mixture-of-experts
        workloads, W includes all resident experts. A routed step that fetches
        only its selected experts can transfer fewer bytes. Compute and memory
        bounds overlap ideally. Average power is TDP times ``idle_fraction + dynamic_fraction *
        HFU``, with fractions from ``engine.calibration``. The device draws idle power even
        while arithmetic units wait for data. Multiply watts by batch time in seconds to get
        joules. Missing TDP yields a NaN joule quantity in Python and null in serialized output.

        Excludes: gradient and optimizer-state memory traffic in training (see
        ``physics.calc_update_step_traffic``), which can make a small-batch step
        memory-bound; KV-cache capacity, attention-context work in generic inference,
        allocator reserve, kernel workspaces, queueing, serving concurrency,
        and communication between devices. Feasibility is a footprint check,
        not a deployment guarantee. The bottleneck label compares compute and
        memory terms; overhead_dominated separately flags a larger additive tax.

        References
        ----------
        Williams et al. (2009), "Roofline: An Insightful Visual Performance Model
        for Multicore Architectures."
        https://doi.org/10.1145/1498765.1498785 (bibliography key: williams2009).

        Examples
        --------
        >>> from mlsysim import Engine, Hardware, Models
        >>> result = Engine.solve(Models.Vision.ResNet50, Hardware.Cloud.H100)
        >>> result.feasible
        True
        >>> result.latency >= max(result.latency_compute, result.latency_memory)
        True
        """
        for name, value, example in (("model", model, "Models.Vision.ResNet50"), ("hardware", hardware, "Hardware.Cloud.H100")):
            if isinstance(value, str):
                raise TypeError(f"{name} must be a registry entry such as {example}, not the string {value!r}")
        if not isinstance(model, Workload):
            raise TypeError(f"model must be a Workload such as Models.Vision.ResNet50, got {type(model).__name__}")
        if not isinstance(hardware, HardwareNode):
            raise TypeError(f"hardware must be a HardwareNode such as Hardware.Cloud.H100, got {type(hardware).__name__}")
        validate_range(efficiency, 1e-9, 1.0, "efficiency")  # >0 to prevent division by zero
        validate_count(batch_size, "batch_size")
        validate_count(seq_len, "seq_len")
        validate_count(dp_size, "dp_size")
        validate_count(microbatch_count, "microbatch_count")
        validate_zero_stage(zero_stage)
        validate_nonnegative(layer_overhead_ms, "layer_overhead_ms")
        validate_nonnegative(hardware.memory.capacity, "memory capacity")
        validate_nonnegative(hardware.dispatch_tax, "dispatch_tax")
        if activation_bytes_per_sample is not None:
            require_unit_family(
                activation_bytes_per_sample, ureg.byte, "activation_bytes_per_sample", "data"
            )
            validate_nonnegative(activation_bytes_per_sample.to("byte").magnitude, "activation_bytes_per_sample")

        # Canonicalize precision and map it to bytes per parameter. Unknown
        # precision names fail here instead of falling back to FP16 storage.
        precision, bpp = resolve_precision(precision)

        peak_flops = hardware.peak_for_precision(
            precision, warn_on_fallback=precision not in ("fp16", "bf16") and bool(hardware.compute.precision_flops)
        )

        graph = model.lower(bpp)
        weight_bytes = model._training_bytes(bpp) if is_training else graph.weight_bytes
        # Sequence training batches contain complete sequences. Other graphs
        # (for example, a CNN image) already represent one complete sample.
        if is_training:
            sample_ops, tokens_per_sample = _training_work_per_sample(
                model, graph.total_ops, seq_len, include_attention_flops
            )
        else:
            sample_ops = graph.total_ops

        if is_training:
            # Backpropagation computes gradients for both inputs and weights.
            # Rebuilding discarded activations costs another forward pass.
            ops_multiplier, strategy = _training_pass_policy(activation_recomputation)
            base_ops = sample_ops * ops_multiplier
            
            if hasattr(model, 'training_memory'):
                memory_kwargs = dict(
                    batch_size=batch_size, seq_len=seq_len, precision=precision,
                    strategy=strategy, zero_stage=zero_stage, dp_size=dp_size, is_lora=is_lora,
                    **({"use_flash_attention": True} if use_flash_attention else {}),
                )
                memory_footprint = model.training_memory(**memory_kwargs)
                if is_lora:
                    # Local to this rank: ZeRO-3 shards the frozen base too.
                    frozen_bytes, mutable_bytes = model.training_memory_pools(**memory_kwargs)
            else:
                frozen_bytes, mutable_bytes = _fallback_training_state(
                    weight_bytes, _weight_count(model, weight_bytes, bpp),
                    is_lora=is_lora, zero_stage=zero_stage, dp_size=dp_size,
                )
                memory_footprint = frozen_bytes + mutable_bytes
                saved_activations = _saved_feature_map_bytes(model, bpp, batch_size)
                if saved_activations is not None:
                    mutable_bytes = mutable_bytes + saved_activations
                    memory_footprint = memory_footprint + saved_activations
        else:
            ops_multiplier = 1
            base_ops = graph.total_ops
            memory_footprint = weight_bytes

        footprint_bytes = _storage_bytes(memory_footprint)
        # On an execute-in-place MCU, capacity is the flash that holds the
        # weights; gradients and optimizer state are written every step and
        # must fit the working SRAM instead.
        mem = hardware.memory
        holds_model_in_flash = (
            mem.flash_capacity is not None and mem.sram_capacity is not None
            and _storage_bytes(mem.capacity) == _storage_bytes(mem.flash_capacity)
        )
        available_capacity = mem.sram_capacity if (is_training and holds_model_in_flash) else mem.capacity
        capacity_bytes = _storage_bytes(available_capacity)
        offload_spill = None
        offload_bw = None
        constraint_trace = []
        counts_activations = hasattr(model, "training_memory") or (
            _saved_feature_map_bytes(model, bpp, batch_size) is not None
        )
        if is_training and not counts_activations:
            constraint_trace.append(_NO_ACTIVATION_ESTIMATE)
        if is_training and holds_model_in_flash and is_lora:
            # Frozen weights can stay in flash. Spare flash cannot hold the
            # changing adapter state when working SRAM runs out.
            pools = (
                ("frozen base weights", frozen_bytes, "flash", mem.flash_capacity),
                ("mutable LoRA state", mutable_bytes, "SRAM", mem.sram_capacity),
            )
            pool_reports = []
            oom_pool = None
            for label, required, tier, capacity in pools:
                fits = _storage_bytes(required) <= _storage_bytes(capacity)
                pool_reports.append(
                    f"{label} {required.m_as('byte'):,.0f} B {'<=' if fits else '>'} "
                    f"{tier} {capacity.m_as('byte'):,.0f} B"
                )
                if not fits and oom_pool is None:
                    oom_pool = (label, tier, required, capacity)
            feasible = oom_pool is None
            constraint_trace.append(
                f"Memory Wall: {'Passed' if feasible else 'FAILED'}. "
                f"{'; '.join(pool_reports)} on {hardware.name}."
            )
            if not feasible and raise_errors:
                label, tier, required, capacity = oom_pool
                raise OOMError(
                    f"Model '{model.name}' needs {required.m_as('byte'):,.0f} B of {tier} "
                    f"for its {label} but hardware '{hardware.name}' has only "
                    f"{capacity.m_as('byte'):,.0f} B.",
                    required_bytes=required,
                    available_bytes=capacity,
                )
        else:
            feasible = footprint_bytes <= capacity_bytes
            verdict, relation = ("Passed", "<=") if feasible else ("FAILED", ">")
            if feasible and is_training and not counts_activations:
                verdict = "Passed for training state only"
            constraint_trace.append(
                f"Memory Wall: {verdict}. Required {memory_footprint.to('GB'):~P} {relation} "
                f"Available {available_capacity.to('GB'):~P} on {hardware.name}."
            )
            if not feasible and raise_errors:
                raise OOMError(
                    f"Model '{model.name}' requires {memory_footprint.to('GB'):~P} "
                    f"but hardware '{hardware.name}' has only "
                    f"{available_capacity.to('GB'):~P}.",
                    required_bytes=memory_footprint,
                    available_bytes=available_capacity,
                )

        effective_flops = peak_flops * efficiency
        batch_ops = base_ops * batch_size

        if batch_ops.magnitude == 0:
            compute_time = Q_("0 ms")
        else:
            compute_time = (batch_ops / effective_flops).to("ms")

        # Weight traffic grows with the number of passes through the model, and activation
        # traffic grows with the number of samples.
        if activation_bytes_per_sample is not None:
            per_sample_activation_bytes = activation_bytes_per_sample.to(ureg.byte) * ops_multiplier
        elif is_training:
            per_sample_activation_bytes = model.activation_traffic_bytes(
                bpp, tokens_per_sample=tokens_per_sample, ops_multiplier=ops_multiplier
            )
        else:
            per_sample_activation_bytes = model.activation_traffic_bytes(bpp, ops_multiplier=ops_multiplier)
            if isinstance(model, TransformerWorkload) and model.inference_flops_tokens is None:
                constraint_trace.append(
                    "Activation I/O omitted: the forward FLOP reference has no recorded token count. "
                    "Supply activation_bytes_per_sample to include this traffic."
                )
        activation_bytes = per_sample_activation_bytes * batch_size
        # One training step runs the network at one noise level, so only inference repeats the read.
        # Training repeats it for each microbatch that holds a sample.
        weight_passes = min(batch_size, microbatch_count) if is_training else graph.weight_passes
        weights_read = weight_bytes
        if is_training and is_lora:
            weights_read = weights_read * (1 + _lora_adapter_fraction(model))
        actual_memory_traffic = weights_read * weight_passes + activation_bytes

        # An execute-in-place MCU has no host tier behind its flash and SRAM,
        # so an infeasible step there gets no PCIe spill estimate; its timing
        # uses the on-chip tiers and feasible=False carries the verdict.
        if not feasible and not holds_model_in_flash:
            # Spilled-bytes offload path: resident capacity fraction streams at HBM
            # bandwidth while the spilled fraction streams across PCIe/host link.
            offload_spill = Q_(footprint_bytes - capacity_bytes, "byte")
            pcie_fallback = Q_(cal.FALLBACK_PCIE_BANDWIDTH_GB_S, "GB/s")
            pcie_bw = (
                getattr(
                    hardware.interconnect,
                    'bandwidth_per_direction',
                    getattr(hardware.interconnect, 'bandwidth', pcie_fallback),
                )
                if hardware.interconnect else pcie_fallback
            )
            hbm_bw = hardware.memory.bandwidth
            offload_bw = min(hbm_bw, pcie_bw)
            resident_frac = capacity_bytes / footprint_bytes
            spilled_frac = (footprint_bytes - capacity_bytes) / footprint_bytes
            if actual_memory_traffic.magnitude == 0 or hbm_bw.magnitude == 0 or offload_bw.magnitude == 0:
                memory_time = Q_("0 ms")
                effective_bw = offload_bw
            else:
                memory_time = (
                    actual_memory_traffic * resident_frac / hbm_bw
                    + actual_memory_traffic * spilled_frac / offload_bw
                ).to("ms")
                effective_bw = (
                    (actual_memory_traffic / memory_time).to(hbm_bw.units)
                    if memory_time.magnitude > 0
                    else offload_bw
                )
        else:
            if (hardware.memory.sram_capacity is not None
                    and hardware.memory.sram_bandwidth is not None
                    and _storage_bytes(weight_bytes) <= _storage_bytes(hardware.memory.sram_capacity)):
                effective_bw = hardware.memory.sram_bandwidth
            elif hardware.memory.flash_bandwidth is not None:
                effective_bw = hardware.memory.flash_bandwidth
            else:
                effective_bw = hardware.memory.bandwidth
            if effective_bw.magnitude == 0:
                memory_time = Q_("0 ms")
            else:
                memory_time = (actual_memory_traffic / effective_bw).to("ms")

        roofline = calc_bottleneck(
            batch_ops, actual_memory_traffic, effective_flops, effective_bw
        )
        bottleneck = roofline["bottleneck"]

        # Latency = max(compute, memory) + dispatch overhead + layer tax
        dispatch_tax = hardware.dispatch_tax
        num_layers = getattr(model, 'layers', 1) or 1
        layer_tax = Q_(num_layers * layer_overhead_ms * ops_multiplier, "ms")
        
        latency = max(compute_time.to("ms").magnitude, memory_time.to("ms").magnitude) * ureg.ms + dispatch_tax + layer_tax

        if latency.magnitude > 0:
            throughput = Q_(batch_size / latency.to("s").magnitude, "1/s")
        else:
            throughput = Q_(0, "1/s")

        # MFU counts work the model requires. HFU also counts work repeated
        # to rebuild activations. Both divide by peak FLOP/s times batch time.
        # Source: Chowdhery et al. (2022), "PaLM", Appendix B;
        #         Korthikanti et al. (2022), "Reducing Activation Recomputation".
        latency_s = latency.to("s")
        model_ops = sample_ops * (3 if is_training else 1) * batch_size
        if latency_s.magnitude > 0 and peak_flops.magnitude > 0:
            mfu = ((model_ops / latency_s).to(peak_flops.units) / peak_flops).to_base_units().magnitude
            mfu = max(0.0, min(mfu, 1.0))
            # batch_ops carries the 4x multiplier when recomputation is on,
            # so hfu/mfu = 4/3 under recompute and hfu == mfu otherwise.
            hfu = ((batch_ops / latency_s).to(peak_flops.units) / peak_flops).to_base_units().magnitude
            hfu = max(0.0, min(hfu, 1.0))
        else:
            mfu = 0.0
            hfu = 0.0

        # Energy estimate (energy-proportional model)
        # Consistent with SustainabilityModel: 30% idle + 70% * utilization.
        # HFU measures the share of peak arithmetic throughput, including
        # recomputation. HFU equals MFU when recomputation is off.
        # Source: Barroso & Hölzle (2007), "The Case for Energy-Proportional Computing"
        if hardware.tdp is not None:
            validate_nonnegative(hardware.tdp, "tdp")
            avg_power = hardware.tdp * (cal.ENERGY_IDLE_FRACTION + cal.ENERGY_DYNAMIC_FRACTION * hfu)
            energy = (avg_power * latency.to("s")).to("J")
        else:
            energy = Q_(math.nan, "joule")

        return PerformanceProfile(
            latency=latency,
            latency_compute=compute_time,
            latency_memory=memory_time,
            latency_overhead=dispatch_tax + layer_tax,
            throughput=throughput,
            bottleneck=bottleneck,
            arithmetic_intensity=Q_(roofline["intensity"], "flop/byte"),
            energy=energy,
            memory_footprint=memory_footprint,
            peak_flops_actual=effective_flops,
            peak_bw_actual=effective_bw,
            mfu=mfu,
            hfu=hfu,
            feasible=feasible,
            constraint_trace=constraint_trace,
            offload_spill_bytes=offload_spill,
            offload_effective_bw=effective_bw if offload_spill is not None else None,
            overhead_dominated=(
                (dispatch_tax + layer_tax).to("ms").magnitude
                > max(compute_time.to("ms").magnitude, memory_time.to("ms").magnitude)
            ),
        )

    @staticmethod
    def sweep(model: Workload, hardware_list: list, batch_sizes: list = None,
              precisions: list = None, efficiency: float = 0.5) -> list:
        """Evaluate feasible inference configurations over a Cartesian product.

        Parameters
        ----------
        model : Workload
            Fixed workload to lower for each device and precision.
        hardware_list : list of HardwareNode
            Devices to evaluate in their supplied order; an empty list gives
            no results.
        batch_sizes : list of int, optional
            Positive sample counts. None or an empty list uses [1].
        precisions : list of str, optional
            Registered numeric formats. None or an empty list uses ['fp16'].
        efficiency : float, default: 0.5
            Declared compute efficiency in [1e-9, 1], shared by all configurations.

        Returns
        -------
        list of dict
            One entry per supported, capacity-feasible combination, containing hardware
            name, batch_size, precision, and a PerformanceProfile with units.
            Capacity failures are omitted rather than returned as failed rows.

        See Also
        --------
        mlsysim.engine.engine.Engine.solve : Per-configuration model and limits.

        Notes
        -----
        Equation: results = [solve(model, h, b, p) for h, b, p in
        hardware_list x batch_sizes x precisions if the format passes the device filter
        and the footprint fits]. The
        latency and energy equations are those of Engine.solve.

        Assumptions: every point uses generic inference and the same efficiency;
        input order determines result order. A device with a precision list skips
        formats absent from that list before validation. For calls that reach solve, the sweep
        catches only OOMError. Other exceptions propagate.

        Excludes: training configuration sweeps, optimization, queueing, measured
        hardware execution, and a record of omitted infeasible configurations.
        No runtime bound follows from the number of configurations alone.

        References
        ----------
        Derivation: enumeration of the Cartesian product delegates each point
        to Engine.solve and filters its capacity failures. There is no separate
        performance equation or cross-configuration scheduling model.

        Examples
        --------
        >>> from mlsysim import Engine, Hardware, Models
        >>> rows = Engine.sweep(Models.Vision.ResNet50, [Hardware.Cloud.H100], [1, 2])
        >>> [row['batch_size'] for row in rows]
        [1, 2]
        >>> all(row['profile'].feasible for row in rows)
        True
        """
        results = []
        batch_sizes = batch_sizes or [1]
        precisions = precisions or ["fp16"]
        for hw in hardware_list:
            for bs in batch_sizes:
                for prec in precisions:
                    supported = hw.compute.supported_precisions
                    if supported is not None and prec.lower() not in {s.lower() for s in supported}:
                        # Skip formats the silicon cannot execute, as for OOM.
                        continue
                    try:
                        profile = Engine.solve(
                            model, hw, batch_size=bs, precision=prec,
                            efficiency=efficiency, raise_errors=True,
                        )
                        results.append({
                            "hardware": hw.name,
                            "batch_size": bs,
                            "precision": prec,
                            "profile": profile,
                        })
                    except OOMError:
                        pass
        return results
