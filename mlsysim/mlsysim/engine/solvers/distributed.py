"""How long a training step takes when accelerators share the work.

Start with ``DistributedModel``. A replica holds a complete model, even when its
weights span several devices. Data parallelism (DP) gives each replica different
samples. Before updating the weights, the replicas must agree on a gradient.

Inside a replica, tensor parallelism (TP) divides a layer, pipeline parallelism
(PP) divides the stack of layers, and expert parallelism (EP) divides the experts
that process selected tokens. Each split changes what the devices must exchange.

- ``MoERoutingModel`` follows tokens to their experts for a single dispatch.
- ``TopologyModel`` estimates how much traffic can cross the middle of a network.
- ``ParallelismOptimizer`` tries layouts and ranks them with ``DistributedModel``.

The routing and network estimates stand alone. The training solver computes its
own traffic from the layout and fleet.
"""

from __future__ import annotations

import math
import warnings
from typing import Callable, Optional

from ...core._validation import (
    validate_at_least, validate_count, validate_nonnegative, validate_positive, validate_range, validate_zero_stage,
)
from .. import calibration as cal
from ..engine import (
    Engine, PerformanceProfile, _LORA_RANK, _NO_ACTIVATION_ESTIMATE, _fallback_training_state,
    _lora_adapter_fraction, _saved_feature_map_bytes, _training_pass_policy,
    _training_work_per_sample, _weight_count,
)
from ..results import (
    DistributedResult,
    MoERoutingResult,
    TopologyResult,
    ParallelismOptimizerResult,
)
from ...physics import (
    calc_bottleneck,
    calc_ring_allreduce_time,
    calc_hierarchical_allreduce_time,
    calc_all_to_all_time,
    calc_pipeline_bubble,
)
from ...core.exceptions import SLAViolation
from ...core.types import Quantity
from ...core.units import ureg, Q_, resolve_precision
from ...models.types import Workload, TransformerWorkload, SparseTransformerWorkload
from ...systems.types import Fleet, NetworkFabric
from ...core._rounding import at_most
from .base import BaseOptimizer, ForwardModel
from .training import TrainingMemoryModel
from .utils import _inter_node_latency, _intra_node_latency

# Megatron-LM tensor parallelism: each transformer layer all-reduces activations
# after attention and after the MLP in the forward pass (g operators), and
# all-reduces the matching activation gradients in the backward pass
# (f operators). Source: Shoeybi et al. (2019), arXiv 1909.08053, p.4.
TP_ALLREDUCES_PER_LAYER_FORWARD = 2
TP_ALLREDUCES_PER_LAYER_TRAINING = 2 * TP_ALLREDUCES_PER_LAYER_FORWARD


def _replica_profile(model: Workload, fleet: Fleet, *, batch_size: int,
                     local_batch: int, precision: str, efficiency: float,
                     seq_len: int, tp_size: int, pp_size: int, ep_size: int,
                     dp_size: int, zero_stage: int, is_lora: bool,
                     activation_recomputation: bool, microbatch_count: int,
                     gradient_accumulation_steps: int,
                     layer_overhead_ms: float = cal.FRAMEWORK_LAYER_TAX_MS,
                     include_attention_flops: bool = False, use_flash_attention: bool = False) -> PerformanceProfile:
    """Roofline profile of one model-parallel replica for one training step."""
    accelerator = fleet.node.accelerator
    replica_accelerators = tp_size * pp_size * ep_size
    is_transformer = isinstance(model, TransformerWorkload)
    if not is_transformer and replica_accelerators == 1:
        return Engine.solve(
            model, accelerator, batch_size=local_batch,
            precision=precision, efficiency=efficiency,
            is_training=True, seq_len=seq_len, zero_stage=zero_stage,
            dp_size=dp_size, is_lora=is_lora,
            activation_recomputation=activation_recomputation,
            layer_overhead_ms=layer_overhead_ms,
            include_attention_flops=include_attention_flops,
            use_flash_attention=use_flash_attention,
            microbatch_count=microbatch_count * gradient_accumulation_steps,
        )

    precision, bpp = resolve_precision(precision)
    peak_flops = accelerator.peak_for_precision(precision)
    graph = model.lower(bpp)

    sample_ops, tokens_per_sample = _training_work_per_sample(
        model, graph.total_ops, seq_len, include_attention_flops
    )
    ops_multiplier, checkpoint_strategy = _training_pass_policy(activation_recomputation)
    # Replaying activations keeps the hardware busy without advancing the model.
    model_ops = sample_ops * 3 * local_batch
    hardware_ops = sample_ops * ops_multiplier * local_batch
    effective_flops = peak_flops * efficiency
    compute_time = (hardware_ops / (effective_flops * replica_accelerators)).to("ms")

    sharded_params = (
        model.sharded_parameter_count(tp_size=tp_size, pp_size=pp_size, ep_size=ep_size)
        if model.parameters is not None
        else None
    )
    if sharded_params is not None:
        weight_shard = sharded_params.to(ureg.count).magnitude * bpp.to(ureg.byte).magnitude * ureg.byte
    else:
        weight_shard = graph.weight_bytes / replica_accelerators
    if is_transformer:
        memory = TrainingMemoryModel().solve(
            model, accelerator, batch_size=batch_size, seq_len=seq_len,
            precision=precision,
            activation_checkpointing=checkpoint_strategy,
            tp_size=tp_size, pp_size=pp_size, dp_size=dp_size, ep_size=ep_size,
            zero_stage=zero_stage,
            gradient_accumulation_steps=gradient_accumulation_steps,
            pipeline_microbatches=microbatch_count,
            lora_rank=_LORA_RANK if is_lora else None, use_flash_attention=use_flash_attention,
        )
        memory_footprint = memory.total_memory
        feasible = memory.feasible
        memory_trace = list(memory.constraint_trace or [])
    else:
        frozen, trained = _fallback_training_state(
            weight_shard, _weight_count(model, graph.weight_bytes, bpp) / replica_accelerators,
            is_lora=is_lora, zero_stage=zero_stage, dp_size=dp_size,
        )
        memory_footprint = frozen + trained
        memory_trace = [_NO_ACTIVATION_ESTIMATE]
        saved_activations = _saved_feature_map_bytes(model, bpp, local_batch)
        if saved_activations is not None:
            # Each accelerator of the replica keeps the outputs of its own layers.
            memory_footprint = memory_footprint + saved_activations / replica_accelerators
            memory_trace = []
        memory_footprint = memory_footprint.to("GB")
        feasible = at_most(memory_footprint, accelerator.memory.capacity)

    if is_lora:
        weight_shard = weight_shard * (1 + _lora_adapter_fraction(model, tp_size, pp_size, ep_size))
    act_traffic = (
        model.activation_traffic_bytes(bpp, tokens_per_sample=tokens_per_sample, ops_multiplier=ops_multiplier)
        * local_batch
        / replica_accelerators
    )
    # Each microbatch passes through every layer in turn, so the weights leave memory once
    # for each. One read covers forward and backward, as in Engine. Empty slots read nothing.
    weight_reads = min(local_batch, microbatch_count * gradient_accumulation_steps)
    memory_traffic = weight_shard * weight_reads + act_traffic

    offload_spill = None
    offload_bw = None
    if feasible:
        effective_bw = accelerator.memory.bandwidth
        memory_time = (memory_traffic / effective_bw).to("ms") if effective_bw.magnitude > 0 else Q_("0 ms")
    else:
        offload_spill = memory_footprint - accelerator.memory.capacity
        pcie_fallback = Q_(cal.FALLBACK_PCIE_BANDWIDTH_GB_S, "GB/s")
        pcie_bw = (
            getattr(
                accelerator.interconnect,
                "bandwidth_per_direction",
                getattr(accelerator.interconnect, "bandwidth", pcie_fallback),
            )
            if accelerator.interconnect else pcie_fallback
        )
        hbm_bw = accelerator.memory.bandwidth
        offload_bw = min(hbm_bw, pcie_bw)
        cap_b = accelerator.memory.capacity.to("byte").magnitude
        foot_b = memory_footprint.to("byte").magnitude
        resident_frac = max(0.0, min(1.0, cap_b / foot_b)) if foot_b > 0 else 0.0
        spilled_frac = 1.0 - resident_frac
        if memory_traffic.magnitude == 0 or hbm_bw.magnitude == 0 or offload_bw.magnitude == 0:
            memory_time = Q_("0 ms")
            effective_bw = offload_bw
        else:
            memory_time = (
                memory_traffic * resident_frac / hbm_bw
                + memory_traffic * spilled_frac / offload_bw
            ).to("ms")
            effective_bw = (
                (memory_traffic / memory_time).to(hbm_bw.units)
                if memory_time.magnitude > 0
                else offload_bw
            )
    roofline = calc_bottleneck(
        hardware_ops / replica_accelerators, memory_traffic, effective_flops, effective_bw
    )

    dispatch_tax = accelerator.dispatch_tax
    layers_per_stage = math.ceil((getattr(model, "layers", None) or 1) / pp_size)
    launches_per_layer = gradient_accumulation_steps * microbatch_count * ops_multiplier
    layer_tax = Q_(layers_per_stage * launches_per_layer * layer_overhead_ms, "ms")
    latency = max(compute_time.magnitude, memory_time.magnitude) * ureg.ms + dispatch_tax + layer_tax
    latency_s = latency.to("s")
    replica_peak = peak_flops * replica_accelerators
    mfu = min(1.0, max(0.0, ((model_ops / latency_s) / replica_peak).to_base_units().magnitude))
    hfu = min(1.0, max(0.0, ((hardware_ops / latency_s) / replica_peak).to_base_units().magnitude))
    if accelerator.tdp is not None:
        power = accelerator.tdp * (cal.ENERGY_IDLE_FRACTION + cal.ENERGY_DYNAMIC_FRACTION * hfu)
        energy = (power * replica_accelerators * latency_s).to("J")
    else:
        energy = Q_(float("nan"), "J")

    fits = "fits" if feasible else "exceeds"
    trace = [
        f"Replica: TP{tp_size} x PP{pp_size} x EP{ep_size} = {replica_accelerators} accelerators "
        f"process {local_batch} samples of {tokens_per_sample} tokens per step.",
        f"Memory Wall: {memory_footprint.to('GB'):~.1fP} per accelerator {fits} "
        f"{accelerator.memory.capacity.to('GB'):~.1fP} on {accelerator.name}.",
    ] + memory_trace

    return PerformanceProfile(
        latency=latency,
        latency_compute=compute_time,
        latency_memory=memory_time,
        latency_overhead=dispatch_tax + layer_tax,
        throughput=Q_(local_batch / latency_s.magnitude, "1/s"),
        bottleneck=roofline["bottleneck"],
        arithmetic_intensity=Q_(roofline["intensity"], "flop/byte"),
        energy=energy,
        memory_footprint=memory_footprint,
        peak_flops_actual=effective_flops,
        peak_bw_actual=effective_bw,
        mfu=mfu,
        hfu=hfu,
        feasible=feasible,
        constraint_trace=trace,
        offload_spill_bytes=offload_spill,
        offload_effective_bw=effective_bw if not feasible else None,
        overhead_dominated=(
            (dispatch_tax + layer_tax).to("ms").magnitude
            > max(compute_time.magnitude, memory_time.magnitude)
        ),
    )

def _node_links(fleet: Fleet) -> tuple[Quantity, Quantity]:
    """Bandwidth and startup time between accelerators of one node."""
    return fleet.node.intra_node_bw, _intra_node_latency(fleet.node)


def _fabric_links(fleet: Fleet) -> tuple[Quantity, Quantity]:
    """Bandwidth and startup time between nodes, after oversubscription."""
    return fleet.fabric.bandwidth / fleet.fabric.oversubscription_ratio, _inter_node_latency(fleet.fabric)


def _groups_per_node(fleet: Fleet, group_size: int) -> int:
    """How many whole groups each node holds, or zero if some group must span nodes.

    The groups fill every accelerator of the fleet, so none is left over to avoid a split.
    Three 8-accelerator nodes hold one whole group of 6 each, and the fourth group spans them.
    """
    groups, left_over = divmod(fleet.node.accelerators_per_node, group_size)
    return 0 if left_over else groups


def _gradient_sync_time(fleet: Fleet, gradient: Quantity, ranks: int, *, ranks_per_node: int) -> Quantity:
    """Return the time for ``ranks`` copies of a weight to sum their gradients.

    A ring uses local links within a node and fabric links for one rank per node.
    Otherwise each node sums and splits the gradients. Matching ranks sum their
    pieces across nodes, then a local gather restores the full gradient. This
    estimate counts a partially occupied last node as full.
    """
    if ranks == 1 or not gradient.magnitude:
        return Q_("0 ms")
    ranks_per_node = max(1, ranks_per_node)
    # Even a partly occupied last node requires a trip over the fabric.
    nodes = math.ceil(ranks / ranks_per_node)
    local, fabric = _node_links(fleet), _fabric_links(fleet)
    if nodes == 1:
        return calc_ring_allreduce_time(gradient, ranks, *local)
    if ranks_per_node == 1:
        return calc_ring_allreduce_time(gradient, ranks, *fabric)
    return calc_hierarchical_allreduce_time(
        message_bytes=gradient, n_nodes=nodes, gpus_per_node=ranks_per_node,
        intra_node_bw=local[0], intra_node_lat=local[1],
        inter_node_bw=fabric[0], inter_node_lat=fabric[1],
    )


class DistributedModel(ForwardModel):
    """Step time, throughput, and scaling efficiency for a distributed training run.

    **The question.** How much of the time saved by dividing the work goes back
    into moving data and waiting for other devices?

    **The tension.** More replicas give each device fewer samples to process.
    The gradient still has an entry for every trainable weight. Splitting layers
    instead makes each device hold less state, but the devices must combine
    partial results before the next layer can use them.

    **The method.** Time the replica with the largest batch. Its arithmetic and
    memory transfers can run together, so the slower sets the pace. Add the
    exchanges within layers and the idle time as a pipeline fills and drains.
    Only the last backward computation can hide the gradient exchange because
    earlier microbatches still have gradients to contribute.

    **A worked case.** Train ``BERT_Base`` on ``Research_256`` with the defaults.
    A batch of 256 takes 10.37 ms, or 24,685 samples per second. At 1,024 samples
    the step takes 16.78 ms, yet throughput reaches 61,036 samples per second.
    Each replica now does more work between gradient exchanges.

    **What it leaves out.** Pipeline stages wait for their first inputs, but the
    model charges no time to send those inputs between stages. Slow links between
    stages can make the estimate optimistic. Check ``node_profile.feasible`` before
    using the time. A result can describe a layout that exceeds device memory.

    Literature Source:

    1. Shoeybi et al. (2019), "Megatron-LM: Training Multi-Billion Parameter
       Language Models Using Model Parallelism." (3D Parallelism Framework)
    2. Narayanan et al. (2019), "PipeDream: Generalized Pipeline Parallelism
       for DNN Training." (1F1B Pipeline Bubble Model)
    3. Patarasuk & Yuan (2009), "Bandwidth-Optimal All-Reduce Algorithms
       for Clusters of Workstations." (Ring All-Reduce)

    Formula contract:

    - Each replica uses ``TP * PP * EP`` accelerators. Divide the fleet size by
      that product to get the replica count (DP). The division must be exact.
    - Local step time is one model-parallel replica's training step on the
      per-DP local batch (``_replica_profile``): step FLOPs shared across the
      replica's TP * PP * EP accelerators, with per-accelerator sharded
      training state deciding feasibility. Each nonempty microbatch reads the
      weight shard, and any LoRA adapters, from memory once.
    - Exposed communication = unhidden DP gradient time + TP activation
      collectives (2 forward and 2 backward AllReduces per layer per
      microbatch, plus 2 for full forward recomputation) + EP dispatch and
      return AllToAlls on each pass. Only DP can overlap with compute.
    - Total step latency = replica latency + exposed communication + pipeline
      bubble, adjusted by explicit congestion and straggler multipliers.
    """
    requires = ("workload", "fleet")
    produces = DistributedResult
    _fallacies = {
        "Doubling GPUs halves training time": "Reality: communication overhead grows with N. Amdahl's Law always applies — there is a serial fraction (AllReduce, pipeline bubble) that limits speedup.",
        "Tensor parallelism is free within a node": "Each microbatch runs two forward and two backward AllReduces per layer. Full recomputation repeats the two forward collectives. Each collective incurs link startup and transfer time.",
        "More data parallelism is always better": "Reality: beyond the critical batch size (McCandlish et al. 2018), additional DP provides diminishing returns in convergence per step.",
    }

    def solve(self,
              model: Workload,
              fleet: Fleet,
              batch_size: int = 1,
              precision: str = "fp16",
              efficiency: float = 0.5,
              tp_size: int = 1,
              pp_size: int = 1,
              ep_size: int = 1,
              v_stages: int = 1,
              microbatch_count: int = 1,
              topology_override: Optional[str] = None,
              zero_stage: int = 0,
              is_lora: bool = False,
              activation_recomputation: bool = False,
              overlap_comm: bool = False,
              overlap_efficiency: float = 0.85,
              congestion_factor: float = 1.0,
              straggler_factor: float = 1.0,
              moe_routing_imbalance_factor: float = 1.0,
              gradient_accumulation_steps: int = 1,
              seq_len: int = 2048,
              layer_overhead_ms: float = cal.FRAMEWORK_LAYER_TAX_MS,
              include_attention_flops: bool = False, use_flash_attention: bool = False) -> DistributedResult:
        """Calculate distributed training performance using the 3D/4D Parallelism model.

        Parameters
        ----------
        model : Workload
            The model architecture to analyze.
        fleet : Fleet
            The hardware cluster and network topology.
        batch_size : int
            Total samples across data-parallel replicas. With an uneven split,
            the largest local batch determines step time. Fleet throughput counts
            the submitted samples once.
        precision : str
            Numerical precision (fp16, fp32, int8).
        efficiency : float
            Fraction of peak compute throughput, from 1e-9 through 1 inclusive.
        tp_size : int
            Tensor Parallelism degree. Splits individual layers across GPUs,
            usually within a single node over high-speed NVLink.
        pp_size : int
            Pipeline Parallelism degree. Chains model layers across multiple
            nodes, introducing 'pipeline bubbles' while saving memory.
        ep_size : int
            Expert Parallelism degree for MoE models. The replica's tokens
            split evenly across EP ranks. Tokens travel over the node's own links
            when nodes hold whole TP x EP groups, and over the fabric otherwise.
        v_stages : int
            Virtual stages split each physical stage into shorter pieces. Interleaving
            requires at least as many microbatches as physical stages. The pipeline
            spends ``pp_size - 1`` slots filling and draining for every
            ``microbatch_count * v_stages`` useful slots.
        microbatch_count : int
            Pipeline schedule slots per replica. More slots reduce the modeled
            pipeline bubble. Each slot incurs TP and EP collective startup and
            reads the weights again. A slot needs at least one sample, so a count
            above the replica's local batch is reduced to it with a warning.
        topology_override : str, optional
            Reserved for topology selection. Supplying this parameter currently
            leaves the collective calculation unchanged.
        zero_stage : int
            ZeRO stage (0, 1, 2, 3) for sharding resident training state.
            Step timing retains the gradient AllReduce overlap proxy at every
            stage; post-update parameter AllGather (stages 1-2) and on-demand
            forward/backward parameter gathers (stage 3) are not modeled
            separately.
        is_lora : bool
            Whether using Low-Rank Adaptation (PEFT).
        activation_recomputation : bool
            Store all training activations when false. Full recomputation stores
            layer inputs and executes one additional forward pass when true.
            Models other than Transformers have no estimate for saved activations, so
            their footprint is training state alone and the trace says so.
        overlap_comm : bool
            Whether to overlap DP communication with backward pass compute.
        overlap_efficiency : float
            Maximum fraction of DP communication eligible for overlap (0.0-1.0).
            Actual overlap is bounded by ``W``, the backward compute in the last
            nonempty pipeline microbatch of the optimizer update
            (``local_batch // launches`` sequences when ``local_batch >= launches``,
            or 1 sequence when trailing slots are empty). Retains the AllReduce
            overlap proxy across ZeRO stages (omitting separate timing for
            post-update parameter AllGather at stages 1-2 and on-demand
            parameter gathers at stage 3). Default 0.85 is an assumed modeling
            input, not a measured guarantee.
        congestion_factor : float
            Multiplier of at least one on exchange time. Include only congestion
            beyond the oversubscription already charged to fabric bandwidth.
        straggler_factor : float
            Multiplier of at least one on final step latency.
        moe_routing_imbalance_factor : float
            Balanced routing uses 1.0. Higher factors multiply the experts reached
            per token, up to the expert count when known. Only payload grows.
            The trace prints the inflation that results.
        gradient_accumulation_steps : int
            Sequential accumulation microsteps in the supplied global batch.
            Each repeats the pipeline schedule; the optimizer update synchronizes gradients once.
        seq_len : int
            Tokens per sequence for transformer work, memory, and activation traffic.
        layer_overhead_ms : float, default: cal.FRAMEWORK_LAYER_TAX_MS
            Nonnegative extra time per layer in milliseconds, for work that the
            compute, memory and communication terms do not cover, such as host
            launch overhead in eager execution. The 0.0 default gives a lower
            bound. The solver charges this once per layer of a pipeline stage, for
            each accumulation step, microbatch and forward-equivalent pass,
            including recomputation. A non-Transformer model without TP, PP or EP
            is charged once per layer per pass, whatever the accumulation or
            microbatch count.
        include_attention_flops : bool, default: False
            Model the quadratic attention products in Transformer training.
            Decoder workloads use causal attention. Encoder sequence references
            replace their included bidirectional attention at the requested length.
        use_flash_attention : bool, default: False
            Use tiled attention saved-state accounting without a full-layer checkpoint.
            This affects residency. Both kernels use the same residual-stream traffic
            floor. Timing excludes dense attention spills and kernel-internal replay.

        Returns
        -------
        DistributedResult
            Communication times include congestion before overlap. Step time includes
            only exposed communication and applies the straggler multiplier. Scaling
            efficiency compares throughput with the replica count times the throughput
            of one replica running the largest local batch.

        See Also
        --------
        TrainingMemoryModel.solve : Per-device state and activation accounting.

        Notes
        -----
        Equation: step time adds replica Roofline latency, pipeline idle time
        and exposed DP/TP/EP communication. For balanced pipeline stages,
        idle time is ``(T_replica + T_stage_TP + T_stage_EP) * bubble / (1 - bubble)``.
        With uneven layer counts, fill/drain counts the actual remaining layers.
        Data parallelism is ``N / (TP * PP * EP)``; transformer work counts tokens.
        Assumptions: homogeneous accelerators, ideal model partitioning, analytic
        collective traffic, and declared overlap/congestion factors. Transformer LoRA
        synchronizes rank-16 adapters on four square projections per layer, as in
        the gradient-memory model. Other LoRA workloads read and synchronize
        adapters equal to 1% of parameters.
        Attention adapters replicate across EP and
        partition across TP and PP. DP synchronization is outside the pipeline schedule.
        Shared weights and adapters synchronize across every DP and EP rank, routed
        experts across DP ranks only. TP groups, and EP groups with their TP lanes, use the
        node's links when every node holds whole groups. Otherwise some group spans
        nodes, and the exchange is charged to the fabric in full.
        Each TP lane sends full hidden vectors for its EP rank's tokens, with
        one copy per selected expert. Dispatch and return have equal volume.
        The backward pass reverses both exchanges. Full replay repeats the
        forward pair. Saved activation memory retains the conservative replica
        batch estimate from ``TrainingMemoryModel``.
        Excludes: measured kernel scheduling, interleaved activation deallocation,
        network contention traces, and point-to-point activation transfers between
        pipeline stages. ``fabric.bandwidth`` is read as the share of one accelerator;
        ``node.nics_per_node`` does not divide it, so pass a fabric with the shared
        bandwidth when accelerators share a NIC.
        ``topology_override`` issues a warning and leaves the calculation unchanged.
        Inspect ``node_profile.feasible``;
        a latency returned for spilled state is not an in-HBM deployment claim.

        References
        ----------
        Derivation: sum the resource-specific times after sharding the workload;
        subtract the permitted overlap window and add pipeline idle time.

        Examples
        --------
        >>> from mlsysim import Models, Systems
        >>> result = DistributedModel().solve(Models.Vision.ResNet50,
        ...     Systems.Clusters.Research_256, batch_size=256)
        >>> result.step_latency_total.m_as("second") > 0
        True
        >>> from math import isclose
        >>> isclose((result.effective_throughput * result.step_latency_total).m_as(""), 256)
        True
        """
        validate_count(seq_len, "seq_len")
        validate_count(v_stages, "v_stages")
        validate_zero_stage(zero_stage)
        validate_count(tp_size, "tp_size")
        validate_count(pp_size, "pp_size")
        validate_count(ep_size, "ep_size")
        validate_count(batch_size, "batch_size")
        validate_count(microbatch_count, "microbatch_count")
        validate_count(gradient_accumulation_steps, "gradient_accumulation_steps")
        validate_range(efficiency, 1e-9, 1.0, "efficiency")
        validate_range(overlap_efficiency, 0.0, 1.0, "overlap_efficiency")
        validate_at_least(congestion_factor, 1.0, "congestion_factor")
        validate_at_least(straggler_factor, 1.0, "straggler_factor")
        validate_at_least(moe_routing_imbalance_factor, 1.0, "moe_routing_imbalance_factor")
        validate_nonnegative(layer_overhead_ms, "layer_overhead_ms")

        n_accelerators = fleet.total_accelerators
        parallel_group_size = tp_size * pp_size * ep_size

        # The remaining accelerators become data-parallel replicas. Require an
        # exact split so invalid TP/PP/EP choices do not silently drop hardware.
        if parallel_group_size > n_accelerators:
            raise ValueError(f"Infeasible 4D Parallelism: TP({tp_size}) * PP({pp_size}) * EP({ep_size}) > Total({n_accelerators})")
        if n_accelerators % parallel_group_size != 0:
            raise ValueError(
                f"Infeasible 4D Parallelism: TP({tp_size}) * PP({pp_size}) * EP({ep_size}) "
                f"must divide total accelerators ({n_accelerators}) exactly."
            )
        if isinstance(model, TransformerWorkload) and pp_size > model.layers:
            raise ValueError(
                f"Pipeline parallelism ({pp_size} stages) exceeds the transformer's {model.layers} layers."
            )
        dp_size = n_accelerators // parallel_group_size

        if topology_override is not None:
            warnings.warn("topology_override is reserved and does not change the result.", stacklevel=2)

        # Global batch is divided by DP size (TP/PP/EP split the model, not the batch).
        # Synchronous DP is gated by the largest local batch when the split is uneven.
        local_batch = math.ceil(batch_size / dp_size)
        if microbatch_count > local_batch:
            # A slot with no sample does no work. Counting it as useful would
            # shrink the fill and drain time below one sample's trip through the stages.
            warnings.warn(
                f"microbatch_count ({microbatch_count}) exceeds the {local_batch} "
                f"sample(s) each replica holds. Using {local_batch} microbatch(es).",
                stacklevel=2,
            )
            microbatch_count = local_batch
        if batch_size < dp_size:
            warnings.warn(
                f"batch_size ({batch_size}) < dp_size ({dp_size}): "
                f"some ranks will be idle. Using local_batch=1.",
                stacklevel=2,
            )
        trainable_fraction = 1.0
        if is_lora:
            # The FP16/FP32 adapter payload and resident gradient state count
            # the same parameters before ZeRO state partitioning.
            trainable_fraction = _lora_adapter_fraction(model, tp_size, pp_size, ep_size)
        node_perf = _replica_profile(
            model, fleet, batch_size=batch_size, local_batch=local_batch,
            precision=precision, efficiency=efficiency, seq_len=seq_len,
            tp_size=tp_size, pp_size=pp_size, ep_size=ep_size, dp_size=dp_size,
            zero_stage=zero_stage, is_lora=is_lora,
            activation_recomputation=activation_recomputation,
            microbatch_count=microbatch_count,
            gradient_accumulation_steps=gradient_accumulation_steps,
            layer_overhead_ms=layer_overhead_ms,
            include_attention_flops=include_attention_flops,
            use_flash_attention=use_flash_attention,
        )

        precision, precision_bytes = resolve_precision(precision)
        # Each rank holds sharded_parameter_count(tp_size, pp_size, ep_size)
        # parameters (shared MoE weights divide by TP * PP, routed experts by
        # TP * PP * EP).
        if model.parameters is not None:
            sharded_p = model.sharded_parameter_count(tp_size=tp_size, pp_size=pp_size, ep_size=ep_size)
            gradient_size = (
                sharded_p.to(ureg.count).magnitude
                * precision_bytes.to(ureg.byte).magnitude
                * ureg.byte
            )
        else:
            gradient_size = model._training_bytes(precision_bytes) / (tp_size * pp_size)
        gradient_size = gradient_size * trainable_fraction

        # Every copy of a weight must see the same gradient. Without expert
        # parallelism the copies sit in the DP replicas. With it, each expert still
        # has one copy per replica, but attention and the other shared weights have
        # a copy on every EP rank too, and each rank saw different tokens.
        shared_gradient = Q_("0 byte")
        if ep_size > 1:
            shared_gradient = gradient_size  # LoRA adapters sit on attention only
            if not is_lora:
                # Expert parallelism shrinks only the routed part of a rank's weights.
                unsplit = model.sharded_parameter_count(tp_size=tp_size, pp_size=pp_size, ep_size=1)
                routed = (unsplit - sharded_p) / (ep_size - 1)
                shared_gradient = gradient_size * (1 - routed / sharded_p).m_as("")
        experts_share_node = _groups_per_node(fleet, tp_size * ep_size) > 0
        t_comm_dp = _gradient_sync_time(
            fleet, gradient_size - shared_gradient, dp_size,
            ranks_per_node=_groups_per_node(fleet, tp_size * pp_size * ep_size),
        )
        if ep_size > 1:
            shared_ranks_per_node = _groups_per_node(fleet, tp_size * pp_size)
            if experts_share_node:
                shared_ranks_per_node = max(shared_ranks_per_node, ep_size)
            t_comm_dp += _gradient_sync_time(
                fleet, shared_gradient, dp_size * ep_size, ranks_per_node=shared_ranks_per_node,
            )

        # The longest pipeline stage processes every microbatch. Split the
        # replica's tokens over EP ranks and launches, charging startup each time.
        bubble_fraction = calc_pipeline_bubble(pp_size, microbatch_count, v_stages=v_stages)
        total_layers = getattr(model, 'layers', None) or pp_size
        n_layers = math.ceil(total_layers / pp_size)
        launches = microbatch_count * gradient_accumulation_steps
        hidden_dim = getattr(model, 'hidden_dim', None)
        if hidden_dim is None:
            if tp_size > 1 or ep_size > 1:
                warnings.warn(
                    f"'{model.name}' has no hidden_dim, so its tensor- and expert-parallel communication is priced at zero.",
                    stacklevel=2,
                )
            hidden_dim = 0  # no activation collectives to price
        activation_bytes = local_batch * seq_len * hidden_dim * precision_bytes / (ep_size * launches)

        if tp_size > 1:
            # A group spanning nodes runs at the speed of its slower links.
            tp_in_node = _groups_per_node(fleet, tp_size) > 0
            tp_bw, tp_lat = _node_links(fleet) if tp_in_node else _fabric_links(fleet)
            collectives_per_layer = TP_ALLREDUCES_PER_LAYER_TRAINING
            if activation_recomputation:
                collectives_per_layer += TP_ALLREDUCES_PER_LAYER_FORWARD
            t_comm_tp = calc_ring_allreduce_time(
                activation_bytes,
                tp_size,
                tp_bw,
                tp_lat
            ) * launches * collectives_per_layer * n_layers
            if not hidden_dim:
                t_comm_tp = Q_("0 ms")  # Without a width the model skips even startup.
        else:
            t_comm_tp = Q_("0 ms")

        if ep_size > 1:
            # The exchange formula already excludes the local destination.
            # Dispatch and return occur once each in forward, backward and any replay.
            top_k = getattr(model, 'active_experts_per_token', 1)
            routing_passes = 3 if activation_recomputation else 2
            # Imbalance cannot route a token to more experts than the model has.
            experts_hit = min(top_k * moe_routing_imbalance_factor, getattr(model, 'experts', None) or math.inf)
            # Experts that share a node exchange tokens over its own links.
            ep_bw, ep_lat = _node_links(fleet) if experts_share_node else _fabric_links(fleet)
            exchange = calc_all_to_all_time(
                message_bytes=activation_bytes * experts_hit,
                n_gpus=ep_size,
                bandwidth_bytes_s=ep_bw,
                latency_s=ep_lat,
            )
            t_comm_ep = exchange * 2 * routing_passes * launches * n_layers if hidden_dim else Q_("0 ms")
        else:
            t_comm_ep = Q_("0 ms")

        # Source: Narayanan et al. (2019), "PipeDream: Generalized Pipeline Parallelism for DNN Training"
        # Fill/drain adds the remaining layers' collectives once per accumulation
        # schedule. DP gradients synchronize outside the pipeline.
        # Compute is split evenly over the stages. The fixed cost of launching a
        # layer is not: twelve layers on eight stages make the busiest stage run
        # two, and a microbatch still crosses twelve, not sixteen.
        layer_tax = node_perf.latency_overhead - fleet.node.accelerator.dispatch_tax
        t_bubble = (node_perf.latency - layer_tax) * bubble_fraction / (1 - bubble_fraction)
        other_stage_layers = total_layers - n_layers
        per_layer = layer_tax + (t_comm_tp + t_comm_ep) * congestion_factor
        t_bubble += per_layer * other_stage_layers / (n_layers * microbatch_count * v_stages)

        t_comm_dp = t_comm_dp * congestion_factor
        t_comm_tp = t_comm_tp * congestion_factor
        t_comm_ep = t_comm_ep * congestion_factor
        total_comm_latency = t_comm_dp + t_comm_tp + t_comm_ep

        if overlap_comm:
            # Gradients synchronize once per optimizer update. Only backward
            # compute in the last nonempty pipeline microbatch of the optimizer
            # update can hide that exchange. Front-loaded assignment (matching
            # TrainingMemoryModel) gives that last nonempty slot
            # max(1, local_batch // launches) sequences; trailing empty slots
            # (launches > local_batch) hold no sequences and do not delay
            # synchronization past that last nonempty slot.
            passes, _ = _training_pass_policy(activation_recomputation)
            last_launch_seqs = max(1, local_batch // launches)
            backward_window = (
                node_perf.latency_compute
                * (passes - 1)
                / passes
                * (last_launch_seqs / local_batch)
            )
            exposed_dp_latency = t_comm_dp - min(t_comm_dp * overlap_efficiency, backward_window)
            step_latency_total = node_perf.latency + exposed_dp_latency + t_comm_tp + t_comm_ep + t_bubble
        else:
            step_latency_total = node_perf.latency + total_comm_latency + t_bubble

        # Straggler effect: BSP training is gated by the slowest worker.
        # Source: Dean & Barroso (2013), "The Tail at Scale"
        step_latency_total = step_latency_total * straggler_factor

        # The largest local batch sets the step time. Use the submitted global
        # batch in the numerator so idle ranks and uneven splits add no samples.
        effective_throughput = (batch_size / step_latency_total).to("1/s")
        ideal_throughput = dp_size * node_perf.throughput
        scaling_efficiency = (effective_throughput / ideal_throughput).to_base_units().magnitude

        constraint_trace = [
            (
                f"Distributed Wall: dp={dp_size}, tp={tp_size}, pp={pp_size}, ep={ep_size}; "
                f"step latency {step_latency_total.to('ms'):~P}."
            )
        ]
        if ep_size > 1 and hidden_dim and experts_hit > top_k:
            constraint_trace.append(
                f"MoE Routing: expert-parallel traffic inflated by {experts_hit / top_k:.2f}x for hot-expert imbalance."
            )

        return DistributedResult(
            constraint_trace=constraint_trace,
            node_profile=node_perf,
            dp_communication_latency=t_comm_dp,
            tp_communication_latency=t_comm_tp,
            ep_communication_latency=t_comm_ep,
            communication_latency=total_comm_latency,
            pipeline_bubble_latency=t_bubble,
            bubble_fraction=bubble_fraction,
            step_latency_total=step_latency_total,
            scaling_efficiency=scaling_efficiency,
            effective_throughput=effective_throughput,
            parallelism={"dp": dp_size, "tp": tp_size, "pp": pp_size, "ep": ep_size},
        )

class MoERoutingModel(ForwardModel):
    """How much work and network traffic uneven expert routing adds to a layer.

    **The question.** How many copies of each token's hidden vector leave its
    device when a mixture of experts routes tokens unevenly?

    **The method.** A busy expert can keep the rest of the group waiting. Treat
    that extra work as if each token visited more experts, up to the number
    available. Only expert weights grow in this estimate. Each destination needs
    a vector, but a local expert can read its copy without a network transfer.

    **A worked case.** For ``Mixtral_8x7B``, a single sequence of 128 tokens visits
    2 experts per token. With 4 devices and uniform placement, the group sends
    1.573 MB in one dispatch. The return trip costs extra.

    This approximation cannot tell whether a busy expert queues or drops tokens.
    Use it to vary the load, not to predict which tokens finish.
    """
    requires = ("workload",)
    produces = MoERoutingResult

    def solve(
        self,
        model: SparseTransformerWorkload,
        batch_size: int,
        seq_len: int,
        precision: str = "fp16",
        ep_size: int = 1,
        routing_imbalance_factor: float = 1.0,
        fleet: Optional[Fleet] = None,
    ) -> MoERoutingResult:
        """Estimate effective active parameters and optional EP all-to-all latency.

        Single-factor imbalance model: a router that overloads hot experts
        behaves as if each token activated
        ``top_k * routing_imbalance_factor`` experts (capped at the model's
        expert count). Each additional expert contributes its share of
        the normally inactive weights. Shared parameters execute once.
        The routed payload per step is
        ``batch * seq_len * hidden_dim * bytes_per_element * effective_experts`` bytes.
        The fraction ``(ep_size - 1) / ep_size``
        crosses ranks (a token's target expert is local with probability
        1/ep_size under uniform placement).

        Parameters
        ----------
        model : SparseTransformerWorkload
            MoE workload (experts, active_experts_per_token, hidden_dim,
            active_parameters).
        batch_size : int
            Sequences per step (>= 1).
        seq_len : int
            Tokens per sequence (>= 1).
        precision : str
            Numerical precision; sets bytes per routed activation element.
        ep_size : int
            Expert-parallel group size (1 = no expert parallelism, no
            all-to-all cost).
        routing_imbalance_factor : float
            >= 1.0; 1.0 is perfectly balanced routing, larger values
            approximate hot experts.
        fleet : Fleet, optional
            If given (and ep_size > 1), prices the all-to-all exchange. A group
            that fits in one node uses the node's links; a larger one uses the
            fabric, with bandwidth divided by oversubscription.

        Returns
        -------
        MoERoutingResult
            Effective active experts/parameters, the dispatch volume (MB),
            and latency (ms) when a fleet is supplied and the group spans devices.

        Notes
        -----
        Equation: effective experts are ``min(experts, top_k * imbalance)``;
        routed bytes are ``B * S * H * bytes * effective_experts * (EP-1)/EP``.
        For k nominal active experts out of E, each additional expert contributes
        ``(total_parameters - active_parameters) / (E - k)``. When k = E,
        the declared active count already covers every expert. The parameter
        multiplier is effective active parameters divided by nominal active parameters.
        Assumptions: equal-size routed experts and uniform placement.
        The batch is split evenly over the EP ranks; latency covers one dispatch
        of one layer, while the dispatch volume totals the whole group.
        Excludes: per-expert queues, token dropping, capacity-factor admission,
        and measured routing distributions. No fleet means latency is unset,
        not a zero-cost exchange.

        References
        ----------
        Derivation: count hidden-state elements dispatched per token and multiply
        by the fraction of destinations outside the local expert-parallel rank.

        Examples
        --------
        >>> from mlsysim.models.types import SparseTransformerWorkload
        >>> model = SparseTransformerWorkload(name="example", architecture="transformer",
        ...     parameters=Q_(1000, "count"),
        ...     active_parameters=Q_(250, "count"), experts=4,
        ...     active_experts_per_token=1, layers=1, hidden_dim=16, heads=1)
        >>> result = MoERoutingModel().solve(model, batch_size=1, seq_len=8)
        >>> result.token_dispatch_bytes.m_as("byte") == 0
        True
        """

        precision, precision_bytes = resolve_precision(precision)
        validate_count(batch_size, "batch_size")
        validate_count(seq_len, "seq_len")
        validate_count(ep_size, "ep_size")
        validate_range(routing_imbalance_factor, 1.0, float("inf"), "routing_imbalance_factor")

        top_k = model.active_experts_per_token
        validate_range(top_k, 1, model.experts, "active_experts_per_token")
        validate_positive(model.active_parameters, "active_parameters")
        effective_active_experts = min(float(model.experts), top_k * routing_imbalance_factor)
        effective_active_parameters = model.active_parameters
        if top_k < model.experts:
            # The E-k normally idle experts account for all T-A inactive weights.
            added_fraction = (effective_active_experts - top_k) / (model.experts - top_k)
            inactive_parameters = model.parameters - model.active_parameters
            effective_active_parameters = model.active_parameters + inactive_parameters * added_fraction
        active_parameter_multiplier = (effective_active_parameters / model.active_parameters).m_as("")

        bpp = precision_bytes.to(ureg.byte).magnitude
        hidden_dim = model.hidden_dim or 4096
        routed_fraction = (ep_size - 1) / ep_size if ep_size > 1 else 0.0
        routing_payload_bytes = batch_size * seq_len * hidden_dim * bpp * effective_active_experts * ureg.byte
        token_dispatch_bytes = routing_payload_bytes * routed_fraction

        all_to_all_latency = None
        if fleet is not None and ep_size > 1:
            in_node = ep_size <= fleet.node.accelerators_per_node
            bandwidth, latency = _node_links(fleet) if in_node else _fabric_links(fleet)
            # The exchange takes one sender's buffer and discounts local traffic itself.
            all_to_all_latency = calc_all_to_all_time(
                message_bytes=routing_payload_bytes / ep_size,
                n_gpus=ep_size,
                bandwidth_bytes_s=bandwidth,
                latency_s=latency,
            )

        trace = [
            (
                f"MoE Routing: top-{top_k} routing with imbalance {routing_imbalance_factor:.2f} "
                f"acts like {effective_active_experts:.2f} active experts per token."
            )
        ]
        if all_to_all_latency is not None:
            trace.append(f"Expert Parallelism: all-to-all latency is {all_to_all_latency.to('ms'):~P}.")

        return MoERoutingResult(
            constraint_trace=trace,
            effective_active_experts=effective_active_experts,
            effective_active_parameters=effective_active_parameters.to(ureg.count),
            active_parameter_multiplier=active_parameter_multiplier,
            routing_imbalance_factor=routing_imbalance_factor,
            token_dispatch_bytes=token_dispatch_bytes.to("MB"),
            all_to_all_latency=all_to_all_latency.to("ms") if all_to_all_latency is not None else None,
            ep_size=ep_size,
        )

class TopologyModel(ForwardModel):
    """Bandwidth across an even network split and the average distance between nodes.

    **The question.** If half the nodes send to the other half, how much of
    each link's rated bandwidth can they use?

    **The limit.** A ring grows by adding links, but traffic between contiguous
    halves still shares the same pair of links. Compare the links crossing the
    split with those of a full fat-tree. Limit each sender to its own link rate
    and divide by the fabric's oversubscription ratio.

    **A worked case.** An 8-node ring on ``InfiniBand_HDR`` has 50% of the
    fat-tree cut capacity. The effective rate per sender is 12.5 GB/s.

    The hop estimate is separate. It adds no startup delay, so bandwidth alone
    cannot tell how quickly a short message arrives.

    Literature Source:

    1. Leiserson (1985), "Fat-Trees: Universal Networks for Hardware-Efficient
       Supercomputing." (Fat-tree bisection bandwidth.)
    2. Kim et al. (2008), "Technology-Driven, Highly-Scalable Dragonfly Topology."
       (Dragonfly topology model.)
    3. Dally & Towles (2003), "Principles and Practices of Interconnection
       Networks." (Torus and ring analysis.)
    """
    requires = ("fabric",)
    produces = TopologyResult

    # Bisection bandwidth fractions (β) relative to full fat-tree.
    # Ring and torus_3d are computed dynamically from num_nodes in solve().
    TOPOLOGY_BETA = {
        "fat_tree": 1.0,
        "dragonfly": 0.85,
    }

    TOPOLOGY_HOPS = {
        "fat_tree": 4,       # 2 up + 2 down in 3-level fat-tree
        "dragonfly": 3,      # Local + global + local
        "torus_3d": None,    # Computed from num_nodes
        "ring": None,         # Computed from num_nodes
    }

    def solve(self, fabric: NetworkFabric, topology: str = "fat_tree",
              num_nodes: int = 64) -> TopologyResult:
        """Solve for effective network bandwidth under a given topology.

        Parameters
        ----------
        fabric : NetworkFabric
            The network fabric specification (link bandwidth, oversubscription).
        topology : str
            Network topology ('fat_tree', 'dragonfly', 'torus_3d', 'ring').
        num_nodes : int
            Positive number of nodes in the network.

        Returns
        -------
        TopologyResult
            Effective bandwidth, bisection fraction, and average hops.

        Notes
        -----
        Equation: effective bandwidth is ``link_bandwidth * min(beta, 1) / oversubscription``;
        the bisection bandwidth is ``link_bandwidth * beta * (num_nodes / 2) / oversubscription``.
        Beta is the number of links that an even split cuts, divided by the ``N/2``
        links of a full fat-tree. A ring's split cuts 2 links, so beta is ``4/N``. A
        three-dimensional torus cuts ``2*N**(2/3)``, so beta is ``4*N**(-1/3)``.
        A small torus can cut more links than the fat-tree (beta above 1), but one
        node pair still gets at most the link rate.
        Assumptions: Links are alike and both node count and oversubscription are
        positive. An even ring splits exactly, as does a cubic torus with an even
        edge length. Other sizes use a continuous approximation. A shortest path
        travels a quarter ring on average along each dimension. For fat-tree and
        dragonfly networks, see ``TOPOLOGY_BETA`` and ``TOPOLOGY_HOPS`` for the
        assumed capacity fractions and path lengths.
        Excludes: routing simulation and packet contention.

        References
        ----------
        Derivation: count the links across the cut, divide by ``N/2``, then
        apply the declared oversubscription ratio to the shared capacity.

        Examples
        --------
        >>> from mlsysim import Systems
        >>> result = TopologyModel().solve(Systems.Fabrics.InfiniBand_HDR,
        ...     topology="ring", num_nodes=8)
        >>> result.bisection_bw_fraction == 4 / 8
        True
        """
        validate_count(num_nodes, "num_nodes")
        known = sorted({"ring", "torus_3d", *self.TOPOLOGY_BETA})
        if topology not in known:
            raise ValueError(f"Unknown topology {topology!r}. Choose one of: {', '.join(known)}.")

        # Links across an even split, over the N/2 links of a full fat-tree.
        # Both rings and tori wrap around, so a split cuts each ring twice.
        if num_nodes < 2:
            beta = 1.0  # one node has nothing to split
        elif topology == "ring":
            beta = 2 / (num_nodes / 2)
        elif topology == "torus_3d":
            beta = 2 * num_nodes ** (2 / 3) / (num_nodes / 2)
        else:
            beta = self.TOPOLOGY_BETA.get(topology, 1.0)

        link_bw = fabric.bandwidth
        oversubscription = fabric.oversubscription_ratio

        effective_bw = (link_bw * min(beta, 1.0) / oversubscription).to("GB/s")
        bisection_bw = (link_bw * beta * num_nodes / 2 / oversubscription).to("GB/s")

        fixed_hops = self.TOPOLOGY_HOPS.get(topology)
        if fixed_hops is not None:
            hops_avg = fixed_hops
        elif topology == "torus_3d":
            # 3D torus: avg hops ≈ 3/4 × (N^(1/3))
            hops_avg = 0.75 * (num_nodes ** (1.0 / 3.0))
        elif topology == "ring":
            # Ring: avg hops ≈ N/4
            hops_avg = num_nodes / 4.0
        else:
            hops_avg = 4  # Default to fat-tree

        return TopologyResult(
            effective_bw=effective_bw,
            bisection_bw=bisection_bw,
            bisection_bw_fraction=beta,
            hops_avg=hops_avg,
            topology=topology,
            num_nodes=num_nodes,
        )

class ParallelismOptimizer(BaseOptimizer):
    """The training layout with the highest modeled utilization among those that fit.

    **The question.** How much of the model should each device hold?

    **The tradeoff.** Splitting the model makes room for training state. It also
    adds exchanges within layers or leaves stages waiting for work. Try powers
    of two for tensor and pipeline parallelism. Use the remaining devices for
    replicas. Screen the weights, gradients, and optimizer state first, then
    time each surviving layout with ``DistributedModel`` and check its memory use.

    **A worked case.** For ``BERT_Base`` on ``Research_256`` at batch 256, cap
    both degrees at 2. All 4 layouts fit. Pure data parallelism wins at 11.93%
    model FLOPs utilization, the share of fleet peak spent on useful training
    work. The search allows gradient overlap by default.

    Expert placement and microbatch size stay outside the search. A pipeline
    that needs larger microbatches to run efficiently can rank too low.

    Literature Source:

    1. Narayanan et al. (2021), "Efficient Large-Scale Language Model
       Training on GPU Clusters Using Megatron-LM."
    """
    requires = ("workload", "fleet")
    produces = ParallelismOptimizerResult

    def solve(self, model: Workload, fleet: Fleet, batch_size: int,
              precision: str = "fp16", efficiency: float = 0.5,
              max_tp: Optional[int] = None, max_pp: Optional[int] = None,
              overlap_comm: bool = True, seq_len: int = 2048,
              activation_recomputation: bool = False, use_flash_attention: bool = False,
              accept: Optional[Callable[[dict], bool]] = None) -> ParallelismOptimizerResult:
        """Search for the parallelism split (TP x PP x DP) that maximizes MFU.

        Exhaustive sweep over power-of-two TP and PP degrees with
        ``TP * PP * DP = total_accelerators``. TP is capped at the node size
        by default (tensor parallelism needs NVLink-class bandwidth).
        A first screen requires per-device weights, gradients, and Adam state
        to fit within 90% of HBM under ZeRO stage 0. For each survivor,
        ``DistributedModel`` checks memory against full capacity. Split nontransformers
        omit activations and communication buffers. Without a hidden width, tensor
        and expert exchanges also cost no time. These omissions can favor a split
        that would run slowly or exhaust memory. Pipelined candidates use one sample
        per microbatch. The search ranks feasible layouts by useful model
        FLOPs divided by elapsed step time and aggregate
        peak FLOP/s. Repeating the forward pass adds elapsed time while the useful
        FLOP count stays fixed.

        Parameters
        ----------
        model : Workload
            The model to train.
        fleet : Fleet
            The cluster (total accelerators, node size, fabric).
        batch_size : int
            Global batch size in samples.
        precision : str
            Numerical precision.
        efficiency : float
            Fraction of peak compute throughput, from 1e-9 through 1 inclusive.
        max_tp : int, optional
            Cap on tensor-parallel degree (default: accelerators per node).
        max_pp : int, optional
            Cap on pipeline-parallel degree (default: cluster size).
        overlap_comm : bool
            Whether DP communication overlaps the backward pass. The search assumes
            it does; ``DistributedModel`` assumes it does not. Pass the same value
            to both before comparing their step times.
        seq_len : int
            Tokens per sample, for step FLOPs and activation memory.
        activation_recomputation : bool
            Whether replicas recompute activations (full recomputation).
        use_flash_attention : bool, default: False
            Use tiled attention saved-state accounting when testing candidates.
        accept : callable, optional
            Limits on the layout. Receives a single dictionary with ``config``, ``mfu``,
            ``throughput``, and ``step_time``; the search ranks those it returns True for.

        Returns
        -------
        ParallelismOptimizerResult
            Best {tp, pp, dp} config with its MFU, throughput, step time,
            and the top-5 candidate list.

        Raises
        ------
        ValueError
            If no factorization is memory-feasible for this cluster.
        SLAViolation
            If layouts fit in memory but ``accept`` rejects them all.

        See Also
        --------
        DistributedModel.solve : Performance model used to rank each candidate.

        Notes
        -----
        Equation: maximize useful model FLOPs per step divided by fleet peak
        FLOP/s and elapsed step time, searching over power-of-two
        TP/PP layouts with integer ``DP = N/(TP*PP)`` and EP fixed to one.
        Assumptions: homogeneous fleet, one-sample pipeline microbatches, and the
        underlying distributed solver's communication and memory approximations.
        Excludes: non-power-of-two layouts, EP search, measured scheduling, and
        allocator workspace. A feasible winner is feasible only under this model;
        the static-state check is followed by full modeled-state checking.

        References
        ----------
        Derivation: enumerate the bounded discrete layout set, discard candidates
        that violate modeled memory capacity, and rank remaining objective values.

        Examples
        --------
        >>> from mlsysim import Models, Systems
        >>> result = ParallelismOptimizer().solve(Models.Vision.ResNet50,
        ...     Systems.Clusters.Research_256, batch_size=256, max_tp=1, max_pp=1)
        >>> result.best_config["tp"] == 1
        True
        """
        n_gpus = fleet.total_accelerators
        gpus_per_node = fleet.node.accelerators_per_node


        precision, bpp = resolve_precision(precision)
        validate_count(batch_size, "batch_size")
        validate_count(seq_len, "seq_len")
        validate_range(efficiency, 1e-9, 1.0, "efficiency")
        limit_tp = gpus_per_node if max_tp is None else max_tp
        limit_pp = n_gpus if max_pp is None else max_pp
        for name, limit in (("max_tp", limit_tp), ("max_pp", limit_pp)):
            validate_count(limit, name)
        if isinstance(model, TransformerWorkload):
            limit_pp = min(limit_pp, model.layers)

        # The 90% policy applies to static state at the requested precision.
        weights = model._training_bytes(bpp)
        optimizer_state = Q_(_weight_count(model, weights, bpp) * cal.TRAINING_OPTIMIZER_BYTES_ADAM, "byte")
        static_state = 2 * weights + optimizer_state
        static_budget = fleet.node.accelerator.memory.capacity * 0.9

        tp_options = [2**i for i in range(min(limit_tp, n_gpus).bit_length())]
        pp_options = [2**i for i in range(min(limit_pp, n_gpus).bit_length())]
        candidates = []
        dist_model = DistributedModel()
        for tp in tp_options:
            for pp in pp_options:
                model_ranks = tp * pp
                if n_gpus % model_ranks or static_state / model_ranks > static_budget:
                    continue
                dp = n_gpus // model_ranks
                res = dist_model.solve(
                    model, fleet, batch_size=batch_size,
                    precision=precision, efficiency=efficiency,
                    tp_size=tp, pp_size=pp, overlap_comm=overlap_comm,
                    seq_len=seq_len,
                    activation_recomputation=activation_recomputation,
                    use_flash_attention=use_flash_attention,
                    microbatch_count=math.ceil(batch_size / dp) if pp > 1 else 1,
                )
                if not res.node_profile.feasible:
                    continue
                candidates.append({
                    "config": {"tp": tp, "pp": pp, "dp": dp},
                    "mfu": res.scaling_efficiency * res.node_profile.mfu,
                    "throughput": res.effective_throughput,
                    "step_time": res.step_latency_total,
                })

        if not candidates:
            raise ValueError(
                "No valid parallelism configuration: no TP x PP x DP split of this cluster "
                "meets the 90% static-state budget and fits its activations and buffers in accelerator memory. "
                "Enable activation_recomputation, lower batch_size or seq_len, or add accelerators."
            )

        total = len(candidates)
        if accept is not None:
            shortest = min(candidate["step_time"] for candidate in candidates)
            candidates = [candidate for candidate in candidates if accept(candidate)]
            if not candidates:
                raise SLAViolation(
                    f"None of the {total} layouts that fit in memory meets the limits. "
                    f"The shortest step among them takes {shortest.to('ms'):~.4g}."
                )

        # A model with no FLOP count ties at zero utilization, so the faster step decides.
        top_n = sorted(candidates, key=lambda x: (-x["mfu"], x["step_time"]))[:5]
        best = top_n[0]

        return ParallelismOptimizerResult(
            objective_value=best["mfu"],
            best_config=best["config"],
            best_mfu=best["mfu"],
            best_throughput=best["throughput"],
            best_step_time=best["step_time"],
            total_searched=total,
            search_space_size=total,
            top_candidates=top_n
        )

__all__ = [
    "DistributedModel",
    "MoERoutingModel",
    "TopologyModel",
    "ParallelismOptimizer",
]
