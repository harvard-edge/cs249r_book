"""How much work a training run needs, where the bytes go, and how long the fleet runs.

Start with TrainingStateModel. A training device keeps a working copy of the weights for
the forward pass and a more precise copy for updates. It also saves intermediate results
called activations so it can trace errors backward through the network.

- TrainingMemoryModel adds the activations and communication buffers to the state on
  each device.
- ScalingModel splits a compute budget between model size and training tokens.
- TrainingRunModel turns that work into hours on a fleet.
- CheckpointModel prices a pause to save enough state to resume training.

Saving activations and saving a checkpoint serve different purposes. The backward pass
consumes activations within a step. A restart needs state that survives across steps.
"""

from __future__ import annotations

import math
import warnings
from typing import Optional

from ..results import (
    CheckpointResult,
    ScalingResult,
    TrainingMemoryResult,
    TrainingRunResult,
    TrainingStateResult,
)
from ...core.units import ureg, Q_, resolve_precision
from ...literature.registry import Literature
from .. import calibration as cal
from ..engine import _warn_training_context
from ...core.types import Quantity
from ...core._validation import validate_count, validate_nonnegative, validate_positive, validate_range, validate_zero_stage
from ...models.types import Workload, TransformerWorkload, SparseTransformerWorkload
from ...hardware.types import HardwareNode
from .base import ForwardModel

class CheckpointModel(ForwardModel):
    """How much data a checkpoint writes and how long training stops.

    **The question.** How often can the cluster save its progress before writes crowd out
    training?

    **The tradeoff.** Frequent saves leave less work to repeat after a failure. Each save
    stalls every device while writers send weights and optimizer state to storage. More
    writers help until their combined rate reaches the filesystem limit.

    **A worked case.** With the defaults, saving Llama 3.1 8B with Adam on an H100 sends
    112.42 GB through a writer at 7 GB/s. Training pauses for 16.06 s. A system that copies
    state in the background may hide much of that pause. The model does not price lost work
    after a failure.

    Literature Source:

    1. Eisenman et al. (2022), "Check-N-Run: A Checkpointing System for
       Training Deep Learning Recommendation Models."
    """
    requires = ("workload", "hardware")
    produces = CheckpointResult

    def solve(self, model: Workload, hardware: HardwareNode, optimizer: str = "adam",
              checkpoint_interval_hours: float = 4.0, n_writers: int = 1,
              filesystem_limit_gbs: float = 500.0) -> CheckpointResult:
        """Estimate synchronous checkpoint size, write time, and stall fraction.

        Parameters
        ----------
        model : Workload
            Workload whose parameter count sets the checkpoint payload.
        hardware : HardwareNode
            Device with storage bandwidth in bytes/second. Missing or zero storage
            bandwidth uses the declared fallback in ``engine.calibration``, with
            a warning and a ``constraint_trace`` entry.
        optimizer : str, optional
            ``"adam"`` and ``"adamw"`` select mixed-precision Adam checkpoint
            bytes; ``"sgd"`` and ``"none"`` (weights only) select the FP32
            weight layout; any other name raises ``ValueError``. Gradients are not persisted.
        checkpoint_interval_hours : float, optional
            Positive hours between checkpoints. The write-time fraction is capped at one.
        n_writers : int, optional
            Positive number of writers sharing the checkpoint payload.
        filesystem_limit_gbs : float, optional
            Positive aggregate filesystem ceiling in decimal GB/second.

        Returns
        -------
        CheckpointResult
            Checkpoint size in GB, write duration in seconds, and a dimensionless
            stall fraction in ``mfu_penalty_pct`` (not multiplied by 100).
            ``storage_bottleneck`` flags writes longer than one minute; it does
            not certify that a checkpoint schedule fits the interval.

        See Also
        --------
        mlsysim.physics.memory.calc_checkpoint_size : Persisted state accounting.

        Notes
        -----
        Equation: ``M = P * b``. The aggregate bandwidth is
        ``min(n_writers * device_bandwidth, filesystem_limit)``. The write time is
        ``M / bandwidth``. The penalty is
        the smaller of one and write_time / checkpoint_interval for a positive interval.

        Assumptions: writers partition one payload without duplicated writes;
        checkpointing synchronously blocks useful training. Byte conventions
        come from ``engine.calibration`` and are separate from storage rates.

        Excludes: asynchronous overlap, filesystem metadata, serialization CPU
        work, network contention, and checkpoint recovery. The penalty
        stops at one: a write that outlasts its interval leaves no time to train,
        and the constraint trace says so.

        References
        ----------
        Derivation: payload size is parameter count times persisted bytes per
        parameter; elapsed transfer time is payload divided by available rate.
        The writer minimum is a shared-bandwidth capacity constraint.

        Examples
        --------
        >>> from mlsysim import Models, Hardware
        >>> result = CheckpointModel().solve(Models.Language.Llama3_8B, Hardware.Cloud.H100)
        >>> result.checkpoint_size.to("GB").magnitude > 0
        True
        >>> result.write_time_seconds.to("second").magnitude > 0
        True
        """
        from ...physics import calc_checkpoint_size

        validate_count(n_writers, "n_writers")
        validate_positive(checkpoint_interval_hours, "checkpoint_interval_hours")
        validate_positive(filesystem_limit_gbs, "filesystem_limit_gbs")

        # Adam and AdamW save working weights, master weights and both moments.
        # The next backward pass supplies fresh gradients.
        from ...physics.memory import optimizer_state_bytes
        optimizer_state_bytes(optimizer)  # raises ValueError on unknown names
        key = optimizer.lower()
        if key in ("adam", "adamw"):
            bytes_per_param = cal.CHECKPOINT_BYTES_PER_PARAM_ADAM
        elif key in ("sgd", "none"):
            # Plain SGD keeps no optimizer state beyond the FP32 weights, so a
            # weights-only checkpoint ("none") has the same 4-byte layout.
            bytes_per_param = cal.CHECKPOINT_BYTES_PER_PARAM_SGD
        else:
            raise ValueError(f"CheckpointModel has no checkpoint layout for optimizer '{optimizer}'; use adam, adamw, sgd, or none")

        values = model.parameters if model.parameters is not None else model.embedding_entries
        if values is None:
            raise ValueError(f"CheckpointModel needs a parameter count, and '{model.name}' declares none.")
        ckpt_size = calc_checkpoint_size(values, bytes_per_param=bytes_per_param)

        trace = None
        storage_bw = getattr(hardware.storage, "bandwidth", None)
        if storage_bw is None or storage_bw.magnitude == 0:
            storage_bw = Q_(cal.FALLBACK_STORAGE_BANDWIDTH_GB_S, "GB/s")
            fallback = f"{hardware.name} declares no storage bandwidth; assuming {storage_bw:~P} per writer."
            trace = [fallback]
            warnings.warn(fallback, stacklevel=2)

        # Writers share the same filesystem even when each writes a separate shard.
        fs_limit = Q_(filesystem_limit_gbs, "GB/s")
        effective_write_bw = min(storage_bw * n_writers, fs_limit)

        t_write = (ckpt_size / effective_write_bw).to("second")

        # MFU penalty: the fraction of each checkpoint interval the cluster spends
        # blocked on the synchronous write (training stalls while state drains).
        interval_s = Q_(checkpoint_interval_hours, "hour").to("second")
        if interval_s > t_write:
            penalty_pct = (t_write / interval_s).to_base_units().magnitude
        else:
            # The next write is due before this one ends: no time is left to train.
            penalty_pct = 1.0
            trace = (trace or []) + [
                f"Checkpointing: a {t_write:~.1f} write does not finish within the {interval_s:~.1f} interval."
            ]

        return CheckpointResult(
            constraint_trace=trace,
            checkpoint_size=ckpt_size.to("GB"),
            write_time_seconds=t_write,
            max_bandwidth_required=storage_bw,
            storage_bottleneck=t_write.m_as("second") > 60.0,
            mfu_penalty_pct=penalty_pct
        )

class TrainingMemoryModel(ForwardModel):
    """How much memory each accelerator needs for training and whether the batch fits.

    **The question.** If the weights fit, will the device also have room for the backward
    pass?

    **What stays in memory.** Each device keeps its share of the weights, gradients and
    optimizer state. Tensor parallelism splits operations across devices. Pipeline
    parallelism assigns layers to stages. Expert parallelism divides routed experts among
    devices while shared layers stay replicated across that group.

    Data replicas process different samples. ZeRO lets them share storage too. Successive
    stages divide optimizer state, then gradients, then weights across replicas.

    **What grows with the batch.** A stage saves activations until the matching backward
    pass. Several microbatches can be waiting at once, even though the send buffer only has
    to hold the largest one. Recomputing activations saves space at the cost of extra
    arithmetic.

    **A worked case.** Train Llama 3.1 8B on an H100 with a single sample and default
    settings. The weights take 16.06 GB, but Adam state alone takes 96.36 GB. The total
    reaches 137.61 GB against 85.90 GB available. Even discarding all activations would
    leave the device short. A close fit also needs room for temporary workspaces the
    estimate omits.

    Literature Source:

    1. Shoeybi et al. (2019), "Megatron-LM" (tensor/pipeline parallel state).
    2. Rajbhandari et al. (2020), "ZeRO" (data-parallel state sharding).
    3. Korthikanti et al. (2023), activation recomputation accounting.
    """
    requires = ("workload", "hardware")
    produces = TrainingMemoryResult

    def solve(
        self,
        model: TransformerWorkload,
        hardware: HardwareNode,
        batch_size: int,
        seq_len: int = 2048,
        precision: str = "fp16",
        optimizer: str = "adam",
        activation_checkpointing: str = "selective",
        tp_size: int = 1,
        pp_size: int = 1,
        dp_size: int = 1,
        ep_size: int = 1,
        zero_stage: int = 0,
        gradient_accumulation_steps: int = 1,
        trainable_fraction: float = 1.0,
        communication_buffer_fraction: Optional[float] = None,
        sequence_parallel: bool = True,
        pipeline_microbatches: int = 1,
        use_flash_attention: bool = False,
        lora_rank: Optional[int] = None,
    ) -> TrainingMemoryResult:
        """Estimate per-accelerator training memory from local state and activations.

        Parameters
        ----------
        model : TransformerWorkload
            Parameter count, layer count, hidden width, and attention-head geometry.
        hardware : HardwareNode
            Device memory capacity used for the residency comparison.
        batch_size : int
            Global sequence count per update; must be at least one.
        seq_len : int, optional
            Tokens per sequence; must be at least one.
        precision : str, optional
            Parameter and gradient storage precision, resolved to bytes/element.
        optimizer : str, optional
            Optimizer storage convention supported by ``optimizer_state_bytes``.
        activation_checkpointing : {'none', 'selective', 'full'}, optional
            Activation retention strategy passed to the activation-memory model.
        tp_size : int, optional
            Tensor-parallel degree, at least one.
        pp_size : int, optional
            Pipeline-parallel degree, at least one.
        dp_size : int, optional
            Data-parallel degree, at least one.
        ep_size : int, optional
            Expert-parallel degree, at least one.
        zero_stage : {0, 1, 2, 3}, optional
            Cumulative DP sharding: optimizer state, then gradients, then weights.
        gradient_accumulation_steps : int, optional
            Sequential accumulation steps per optimizer update. Activations from
            one accumulation step can be freed before the next starts.
        trainable_fraction : float, optional
            Fraction in [0, 1] receiving gradients and optimizer state.
        communication_buffer_fraction : float, optional
            Gradient staging buffer as a fraction in [0, 1] of local gradients.
            Defaults to 0.05 for a data-parallel collective and zero for one DP rank.
        sequence_parallel : bool, optional
            If true, split stored activations across the TP group. If false,
            retain the unsharded activation estimate as a conservative bound.
        pipeline_microbatches : int, optional
            Microbatches per replica within one accumulation step. Under the
            one-forward/one-backward schedule (1F1B), the first stage can retain
            activations for up to min(pp_size, pipeline_microbatches) microbatches.
            Its send and receive buffers each hold only the largest microbatch.
        use_flash_attention : bool, default: False
            Count two FP32 row statistics in place of dense attention intermediates
            when activation checkpointing is disabled.
        lora_rank : int, optional
            Add adapters of this rank on four square projections per layer.
            Leave trainable_fraction at its default. The base model is frozen.

        Returns
        -------
        TrainingMemoryResult
            Weights, gradients, optimizer state, activations, buffers, and total
            memory in GB. ``feasible`` compares that modeled total with device
            capacity; it excludes unmodeled runtime reserves.

        See Also
        --------
        mlsysim.physics.memory.calc_activation_memory : Activation retention model.
        mlsysim.physics.memory.optimizer_state_bytes : Optimizer storage convention.

        Notes
        -----
        Equation: total = weights + gradients + optimizer + activations +
        communication_buffers. Parameter state first shards via
        ``model.sharded_parameter_count(tp_size, pp_size, ep_size)`` (splitting
        shared MoE parameters by ``TP * PP`` and routed experts by ``TP * PP * EP``);
        ZeRO then divides selected terms by DP. Split the slowest replica's
        accumulation step across the specified pipeline microbatches. Layers per stage
        are max(1, ceil(layers / PP)). Activation bytes follow
        ``calc_activation_memory`` and divide by TP when sequence parallelism
        is enabled. Buffers contain a gradient fraction plus send/receive
        pipeline boundary activations.

        Assumptions: balanced parameter sharding and uniform layer geometry.
        The precision byte count rescales the activation model's FP16 baseline.
        ZeRO stages are cumulative. Trainable fraction affects gradients and
        optimizer state for a subset of existing weights. LoRA instead adds
        adapter weights and trains only those adapters.

        Excludes: allocator reserves, implementation workspaces, fragmentation,
        uneven expert placement, and detailed interleaved pipeline lifetimes.
        A capacity pass does not guarantee a runnable deployment.

        References
        ----------
        Rajbhandari et al. (2020), "ZeRO: Memory Optimizations Toward Training
        Trillion Parameter Models." https://arxiv.org/abs/1910.02054 (bibliography key: rajbhandari2020).
        Korthikanti et al. (2023), "Reducing Activation Recomputation in Large
        Transformer Models." https://arxiv.org/abs/2205.05198 (bibliography key: korthikanti2023).

        Examples
        --------
        >>> from mlsysim import Models, Hardware
        >>> result = TrainingMemoryModel().solve(Models.Language.Llama3_8B,
        ...     Hardware.Cloud.H100, batch_size=1, seq_len=128)
        >>> result.total_memory.to("GB").magnitude > 0
        True
        >>> result.feasible == (result.total_memory <= result.available_memory)
        True

        With two stages, both microbatches can retain activations at once.
        Splitting one batch into two halves the pipeline buffer when the
        gradient staging buffer is disabled.

        >>> solve = TrainingMemoryModel().solve
        >>> args = (Models.Language.Llama3_8B, Hardware.Cloud.H100)
        >>> setup = dict(batch_size=2, seq_len=128, pp_size=2, communication_buffer_fraction=0)
        >>> one = solve(*args, **setup, pipeline_microbatches=1)
        >>> two = solve(*args, **setup, pipeline_microbatches=2)
        >>> two.activations == one.activations
        True
        >>> two.communication_buffers * 2 == one.communication_buffers
        True
        """
        from ...physics.memory import _storage_bytes

        precision, precision_bytes = resolve_precision(precision)
        optimizer_key = optimizer.lower()

        if activation_checkpointing not in {"none", "selective", "full"}:
            raise ValueError("activation_checkpointing must be 'none', 'selective', or 'full'")
        validate_count(batch_size, "batch_size")
        validate_count(seq_len, "seq_len")
        _warn_training_context(model, seq_len, stacklevel=3)
        validate_count(tp_size, "tp_size")
        validate_count(pp_size, "pp_size")
        validate_count(dp_size, "dp_size")
        validate_count(ep_size, "ep_size")
        validate_count(gradient_accumulation_steps, "gradient_accumulation_steps")
        validate_count(pipeline_microbatches, "pipeline_microbatches")
        validate_range(trainable_fraction, 0.0, 1.0, "trainable_fraction")
        if communication_buffer_fraction is None:
            communication_buffer_fraction = 0.05 if dp_size > 1 else 0.0
        validate_range(communication_buffer_fraction, 0.0, 1.0, "communication_buffer_fraction")
        validate_zero_stage(zero_stage)

        local_samples = math.ceil(batch_size / (dp_size * gradient_accumulation_steps))
        samples_per_microbatch, remainder = divmod(local_samples, pipeline_microbatches)
        largest_microbatch = samples_per_microbatch + int(remainder > 0)
        # With an uneven split, each of the first remainder microbatches has
        # one extra sample. Summing the largest live microbatches bounds the
        # saved activations while preserving the replica's sample count.
        in_flight = min(pp_size, pipeline_microbatches)
        live_samples = samples_per_microbatch * in_flight + min(in_flight, remainder)
        weights, gradients, optimizer_state, activations = model._training_memory_components(
            live_samples, seq_len, precision_bytes, optimizer_key, activation_checkpointing,
            zero_stage, dp_size, trainable_fraction=trainable_fraction, lora_rank=lora_rank,
            tp_size=tp_size, pp_size=pp_size, ep_size=ep_size, sequence_parallel=sequence_parallel,
            use_flash_attention=use_flash_attention,
        )

        # Gradient bucket: the staging buffer the DP allreduce drains from,
        # modeled as a small fraction of the gradient footprint.
        grad_bucket = gradients * communication_buffer_fraction
        pipeline_buffer = Q_("0 byte")
        if pp_size > 1:
            # Pipeline boundary activations: one send + one receive buffer, each
            # holding a microbatch's worth of hidden states at the stage boundary.
            # Sequence parallelism splits them over the TP ranks, as it does
            # the stored activations.
            pipeline_buffer = 2 * largest_microbatch * seq_len * (model.hidden_dim or 4096) * precision_bytes
            if sequence_parallel:
                pipeline_buffer = pipeline_buffer / tp_size
        communication_buffers = grad_bucket + pipeline_buffer

        total_memory = (weights + gradients + optimizer_state + activations + communication_buffers).to("GB")
        available_memory = hardware.memory.capacity.to("GB")
        memory_utilization = (total_memory / available_memory).to_base_units().magnitude if available_memory.magnitude > 0 else float("inf")
        feasible = _storage_bytes(total_memory) <= _storage_bytes(hardware.memory.capacity)

        trace = [
            (
                "Training Memory: "
                f"weights={weights.to('GB'):~P}, gradients={gradients.to('GB'):~P}, "
                f"optimizer={optimizer_state.to('GB'):~P}, activations={activations.to('GB'):~P}, "
                f"buffers={communication_buffers.to('GB'):~P}."
            )
        ]
        if zero_stage > 0:
            trace.append(f"ZeRO-{zero_stage}: data-parallel state sharding applied across {dp_size} ranks.")
        if isinstance(model, SparseTransformerWorkload) and ep_size > 1:
            trace.append(
                "MoE memory sharding: shared parameters shard by TP * PP while routed experts shard by "
                "TP * PP * EP; routing imbalance is modeled separately by MoERoutingModel."
            )

        return TrainingMemoryResult(
            feasible=feasible,
            constraint_trace=trace,
            total_memory=total_memory,
            available_memory=available_memory,
            memory_utilization=memory_utilization,
            weights=weights.to("GB"),
            gradients=gradients.to("GB"),
            optimizer_state=optimizer_state.to("GB"),
            activations=activations.to("GB"),
            communication_buffers=communication_buffers.to("GB"),
            precision=precision,
            optimizer=optimizer_key,
            activation_checkpointing=activation_checkpointing,
            parallelism={"dp": dp_size, "tp": tp_size, "pp": pp_size, "ep": ep_size},
        )

class ScalingModel(ForwardModel):
    """How many parameters and training tokens a compute budget buys.

    **The question.** Should extra compute go to a larger network or more examples?

    **The method.** Each token uses the model's parameters, so work grows with the product
    of the two counts. The Chinchilla rule here keeps tokens proportional to parameters.
    Substituting that ratio makes work grow with the square of model size. If you supply a
    size, the solver spends the budget on tokens at that size instead.

    **A worked case.** At 1.2e20 FLOPs the rule gives 1 billion parameters and 20 billion
    tokens. It treats every token alike. Repeating a small dataset may buy less improvement
    than that allocation suggests.

    Literature Source:

    1. Hoffmann et al. (2022), "Training Compute-Optimal Large Language Models."
    2. Kaplan et al. (2020), "Scaling Laws for Neural Language Models."
    3. McCandlish et al. (2018), "An Empirical Model of Large-Batch Training."
    """
    requires = ("compute_budget",)
    produces = ScalingResult

    def solve(self, compute_budget: Quantity, target_model_size: Optional[Quantity] = None) -> ScalingResult:
        """Allocate a training compute budget between parameters and tokens.

        Parameters
        ----------
        compute_budget : Quantity
            Finite positive training work in FLOPs, or a finite positive duration interpreted
            as reference-H100 compute time at the declared sustained efficiency.
            Any compatible FLOP prefix is accepted and normalized before calculation.
        target_model_size : Quantity, optional
            Finite positive fixed parameter count. If omitted, use the registered
            compute-optimal tokens-per-parameter ratio.

        Returns
        -------
        ScalingResult
            Modeled parameter and token counts, compute budget, and dimensionless
            tokens per parameter. The result does not include a quality estimate
            or a memory-feasibility decision.

        Notes
        -----
        Equation: C = k P D. The coefficient k counts FLOPs per parameter per token.
        A dense layer multiplies and accumulates in the forward pass. Backpropagation
        does comparable work for each of the weight and input gradients.
        With D = r P, P = sqrt(C / (k r)); when P is fixed, D = C / (k P).
        A time input becomes C = duration * reference_peak * reference_MFU.

        Assumptions: parameter-dominated dense training work and a constant
        registered optimal token ratio. The time conversion uses a declared
        reference accelerator rather than an arbitrary fleet supplied by a user.

        Excludes: inference cost, data-quality variation, architecture-dependent
        loss prediction, attention work, and hardware memory capacity.

        References
        ----------
        Hoffmann et al. (2022), "Training Compute-Optimal Large Language Models."
        https://arxiv.org/abs/2203.15556 (bibliography key: hoffmann2022chinchilla).
        The fixed-ratio allocation is the package's simplified accounting form.

        Examples
        --------
        >>> result = ScalingModel().solve(Q_(1200000, "flop"))
        >>> result.optimal_parameters.to("count").magnitude > 0
        True
        >>> result.optimal_tokens.to("count").magnitude > 0
        True
        """
        # A duration represents time on the reference accelerator.
        c_flops = compute_budget
        if compute_budget.dimensionality == ureg.day.dimensionality:
            # Sustained utilization discounts the peak for time spent waiting.
            # Source: NVIDIA H100 datasheet (989 TFLOPs FP16 dense)
            c_flops = (compute_budget * (cal.REFERENCE_HARDWARE_TFLOPS * ureg.TFLOPs / ureg.second) * cal.REFERENCE_MFU_SUSTAINED).to(ureg.flop)

        # Prefixes describe the same work: normalize before extracting magnitude.
        c_flops = c_flops.to(ureg.flop)
        validate_positive(c_flops, "compute_budget")

        if target_model_size is not None:
            # Pinned model size: spend the whole budget on tokens via C = 6PD,
            # i.e. D = C / (6P). The result may be over- or under-trained
            # relative to the Chinchilla-optimal D = 20P.
            p_opt = target_model_size.to(ureg.count).magnitude
            validate_positive(p_opt, "target_model_size")
            d_opt = (c_flops.magnitude / (Literature.Chinchilla.ComputeConstant * p_opt))
        else:
            # Compute-optimal point: substituting D = 20P into C = 6PD gives
            # C = 120 P^2, so P = sqrt(C / 120).
            p_opt = math.sqrt(c_flops.magnitude / (Literature.Chinchilla.ComputeConstant * Literature.Chinchilla.TokensPerParam))
            d_opt = Literature.Chinchilla.TokensPerParam * p_opt

        return ScalingResult(
            optimal_parameters=Q_(p_opt, ureg.count),
            optimal_tokens=Q_(d_opt, ureg.count),
            compute_budget_flops=c_flops,
            tokens_per_parameter=d_opt / p_opt if p_opt > 0 else 0,
        )


class TrainingRunModel(ForwardModel):
    """How long training takes on a fleet, including pauses.

    **The question.** How much of the fleet's advertised speed reaches training?

    **The method.** Count work using the parameters active on each token. Divide by fleet
    peak speed, then allow for time a device loses locally and time devices spend waiting
    for each other. Each operational overhead adds a fraction of the time accumulated so
    far.

    **A worked case.** Train Llama 3.1 8B for 100 billion tokens on Research_256. Peak time
    is 5.29 hours. At 50% local efficiency and 80% scaling efficiency the run takes 13.22
    hours. Adding 10% for checkpoints brings it to 14.54 hours. Charge only the exposed
    pause if writing overlaps computation.

    Literature Source:

    1. Kaplan et al. (2020) and Hoffmann et al. (2022), the 6PD rule.
    2. Narayanan et al. (2021), scaling efficiency at cluster scale.
    """
    requires = ("workload", "fleet")
    produces = TrainingRunResult

    def solve(self, model: Workload, fleet, local_efficiency: float, scaling_efficiency: float,
              overheads: dict, precision: str = "fp16", tokens: Quantity = None) -> TrainingRunResult:
        """Compose compute, scaling, and operational factors into training time.

        Parameters
        ----------
        model : Workload
            Parameter count and, when tokens is omitted, training-token count.
        fleet : Fleet
            Accelerator count and per-device peak compute at the chosen precision.
        local_efficiency : float
            Positive fraction of local peak before cluster losses, at most one.
        scaling_efficiency : float
            Positive fraction of compute throughput retained after communication
            and pipeline effects, at most one.
        overheads : dict
            Ordered mapping from stage name to nonnegative fractional time
            overhead. Each fraction applies to the preceding subtotal.
        precision : str, optional
            Compute precision key; unsupported keys use the hardware's base peak.
        tokens : Quantity, optional
            Positive total training-token count overriding model.training_tokens.

        Returns
        -------
        TrainingRunResult
            Work in FLOPs and peak, compute, scaled, intermediate, and total times
            in hours. Delivered fraction is peak time divided by total time;
            this calculation does not check model residency.

        See Also
        --------
        mlsysim.physics.transformer.calc_transformer_training_flops : Training work.
        mlsysim.physics.performance.dTime : Work divided by effective compute rate.

        Notes
        -----
        Equation: F = 6 P_active D (P_active = P for dense workloads); T_peak = F / (N peak);
        T_compute = T_peak / eta;
        T_scaled = T_compute / scaling_efficiency. Each overhead f multiplies
        its preceding subtotal by (1 + f).

        Assumptions: homogeneous accelerator throughput and supplied efficiencies
        that already summarize kernel and cluster behavior. The overhead mapping
        is an ordered accounting scenario, not a measured trace.

        Excludes: overlap among overhead stages, explicit communication schedules,
        activation residency, data starvation, and changing efficiency during a run.

        References
        ----------
        Derivation: work divided by aggregate rate gives elapsed compute time;
        sequential fractional overheads multiply the running subtotal.
        Parameter-dominated training work follows the cited contract in
        ``mlsysim.physics.transformer.calc_transformer_training_flops``.

        Examples
        --------
        >>> from mlsysim import Models, Systems
        >>> result = TrainingRunModel().solve(Models.Language.Llama3_8B,
        ...     Systems.Clusters.Research_256, local_efficiency=0.5,
        ...     scaling_efficiency=0.8, overheads={"checkpoint": 0.1},
        ...     tokens=Q_(1000, "count"))
        >>> result.total_time > result.scaled_time > result.peak_time
        True
        """
        from ..results import TrainingRunResult
        from ...physics.performance import dTime
        from ...physics.transformer import calc_transformer_training_flops

        hardware = fleet.node.accelerator
        peak = hardware.peak_for_precision(precision)
        validate_positive(scaling_efficiency, "scaling_efficiency")
        validate_range(scaling_efficiency, 0.0, 1.0, "scaling_efficiency")
        n_tokens = tokens if tokens is not None else model.training_tokens
        flops = calc_transformer_training_flops(model.effective_compute_parameters, n_tokens)
        n = fleet.total_accelerators
        t_peak = dTime(flops, n, peak, 1.0).to("hour")
        t_compute = dTime(flops, n, peak, local_efficiency).to("hour")
        t = t_compute / scaling_efficiency
        t_scaled = t
        stages = {}
        for name, fraction in overheads.items():
            validate_nonnegative(fraction, f"overheads[{name!r}]")
            # Each fraction applies to the subtotal, including earlier pauses.
            t = t * (1 + fraction)
            stages[name] = t
        return TrainingRunResult(
            total_flops=flops,
            peak_time=t_peak,
            compute_time=t_compute,
            scaled_time=t_scaled,
            stage_times=stages,
            total_time=t,
            delivered_fraction=(t_peak / t).to("").magnitude,
        )


class TrainingStateModel(ForwardModel):
    """How much Adam state each device holds before and after sharding.

    **The question.** Which bytes can data replicas stop duplicating?

    **The copies.** The forward pass reads low precision weights. The optimizer applies
    gradients to a more precise master copy and tracks two running averages, one of
    gradients and one of squared gradients. Tensor parallelism splits all these arrays. The
    additional data parallel split shown here applies only to the averages, also called
    moments.

    **A worked case.** Llama 3.1 8B has 64.24 GB of moments. Split each tensor across two
    devices and share moments across four replicas. Each device now holds 8.03 GB of
    moments. The result for weights plus moments still omits gradients and master weights.
    Use TrainingMemoryModel to check capacity.

    Literature Source:

    1. Rajbhandari et al. (2020), "ZeRO" (16 B/param accounting, sharding).
    2. Shoeybi et al. (2019), "Megatron-LM" (tensor parallelism).
    """
    requires = ("workload",)
    produces = TrainingStateResult

    def solve(self, model: Workload, tp_size: int, dp_size: int, activations: Quantity) -> TrainingStateResult:
        """Account for mixed-precision Adam state under selected sharding choices.

        Parameters
        ----------
        model : Workload
            Model parameter count; this accounting uses FP16 weights and gradients.
        tp_size : int
            Positive tensor-parallel degree splitting each state term.
        dp_size : int
            Positive data-parallel degree additionally splitting Adam moments in
            the reported moments-sharded comparison.
        activations : Quantity
            Nonnegative total activation storage in bytes, supplied by the caller
            rather than derived from a batch shape.

        Returns
        -------
        TrainingStateResult
            Full and per-device state components in GB, including TP-only,
            offloaded, and moments-sharded comparisons. Offloading moves master weights
            and Adam moments off device but retains gradients and activations.
            These totals do not imply
            device feasibility because no capacity is supplied.

        See Also
        --------
        mlsysim.engine.solvers.training.TrainingMemoryModel.solve : Full state budget.

        Notes
        -----
        Equation: W = G = 2 P bytes; master = 4 P bytes; moments = 8 P bytes.
        Persistent state is W + G + master + moments. TP-only total is
        (persistent + activations) / TP. The moments-sharded term is
        moments / (TP * DP); weights remain W / TP in that comparison.

        Assumptions: uniform dense parameter storage and even sharding. The
        moments-only comparison does not shard the master copy and must not be
        read as a complete implementation of every ZeRO state transition.

        Excludes: communication buffers, activation recomputation, allocator
        reserve, offload transfer latency, and a hardware capacity check.

        References
        ----------
        Rajbhandari et al. (2020), "ZeRO: Memory Optimizations Toward Training
        Trillion Parameter Models." https://arxiv.org/abs/1910.02054 (bibliography key: rajbhandari2020).
        The moments-only output is a declared partial-sharding comparison;
        ``TrainingMemoryModel`` provides cumulative ZeRO-stage accounting.

        Examples
        --------
        >>> from mlsysim import Models
        >>> result = TrainingStateModel().solve(Models.Language.Llama3_8B,
        ...     tp_size=2, dp_size=4, activations=Q_(1, "GB"))
        >>> result.zero_moments_per_device < result.tp_moments_per_device
        True
        """
        from ..results import TrainingStateResult
        from ...core.units import BYTES_FP16, BYTES_FP32

        p = model.parameters
        weights = model._training_bytes(BYTES_FP16).to("GB")
        gradients = weights
        master = (p.to("count").magnitude * BYTES_FP32).to("GB")
        moment = master
        moments = 2 * moment
        persistent = weights + gradients + master + moments
        act = activations.to("GB")
        tp = tp_size
        zero = tp_size * dp_size
        return TrainingStateResult(
            weights=weights, gradients=gradients, master_weights=master,
            adam_moment=moment, optimizer_moments=moments, persistent_state=persistent,
            activations=act,
            tp_weights_per_device=weights / tp, tp_gradients_per_device=gradients / tp,
            tp_master_per_device=master / tp, tp_moments_per_device=moments / tp,
            tp_activations_per_device=act / tp,
            tp_total_per_device=(persistent + act) / tp,
            tp_offloaded_per_device=(persistent + act - master - moments) / tp,
            zero_moments_per_device=moments / zero,
            zero_moments_per_tp_group=moments / dp_size,
            zero_weights_and_moments_per_device=weights / tp + moments / zero,
        )


__all__ = [
    "CheckpointModel",
    "TrainingMemoryModel",
    "ScalingModel",
    "TrainingRunModel",
    "TrainingStateModel",
]
