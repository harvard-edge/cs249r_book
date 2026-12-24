"""How a training job divides work, memory, and communication among devices.

Start with ParallelLayoutModel. Tensor parallelism (TP) splits each layer. Pipeline
parallelism (PP) assigns successive layers to different stages. Data parallelism (DP) gives
copies of the model different examples and combines their gradients before an update.

Use the other models to examine a particular constraint.

    - ``ZeroShardingModel`` covers which training arrays each device keeps.
    - ``DataParallelScaleOutModel`` covers time and cost as copies span nodes.
    - ``TensorParallelLayerModel`` covers link traffic inside a split layer.
    - ``AlignmentMemoryModel`` covers state for training and scoring a policy.
"""

from __future__ import annotations

import math
from typing import Dict, Optional

from ..results import (AlignmentMemoryResult, DataParallelScaleOutResult, ParallelLayoutResult,
                       TensorParallelLayerResult, ZeroShardingResult)
from ...core._validation import validate_count, validate_positive
from ...core.types import Quantity, require_unit_family
from ...core.units import BYTES_FP16, Q_, param, ureg
from ...models.types import TransformerWorkload, Workload
from ...physics.communication import calc_ring_allreduce_data_factor, calc_ring_allreduce_time
from ...physics.performance import calc_pipeline_bubble
from ...physics.quantities import memory_from_params, transfer_time
from .base import ForwardModel
from mlsysim.core._rounding import ceil_count


def _adam_bytes():
    """Mixed-precision Adam bytes per parameter: (all persistent state, optimizer only)."""
    from ...reference_stats.registry import ReferenceStats
    adam = ReferenceStats.MixedPrecisionAdam
    return adam.TrainingStateBytesPerParameter, adam.OptimizerStateBytesPerParameter


def _round_to(t: Quantity, resolution: Optional[Quantity]) -> Quantity:
    """``t`` carried at ``resolution`` (a time interval)."""
    if resolution is None:
        return t
    res = resolution.to(t.units).magnitude
    digits = round(-math.log10(res))
    if abs(10 ** -digits - res) < 1e-12:
        return round(t.magnitude, digits) * t.units
    return round(t.magnitude / res) * res * t.units


class ParallelLayoutModel(ForwardModel):
    """Step time and memory per device for a parallel training layout.

    **The question.** How much of the time saved by splitting the work survives communication and
    pipeline stalls?

    **The method.** Multiply active parameters by tokens and the supplied work per parameter per
    token. Divide by the combined sustained arithmetic rate. Each pipeline stage waits while the
    pipeline fills or drains. More microbatches spread that idle time over more useful work.

    Devices holding corresponding pieces of the model sum their gradients around a ring. Only the
    part that runs alongside useful computation disappears from the step time. Pipeline idle time
    earns no extra overlap here.

    **A worked case.** In the example below, 2 devices compute for 61.67 ms and exchange gradients
    for 160.60 ms. Even though half the transfer can overlap, computation ends first. The
    remaining 98.93 ms brings the step to 160.60 ms.

    **What it leaves out.** This exchange covers data parallelism. Transfers within layers and
    between stages can slow a heavily partitioned model. The memory figures omit activations.

    Literature Source:

    1. Narayanan et al. (2021), Megatron-LM 3D parallelism.
    2. Rajbhandari et al. (2020), ZeRO (16 B/param, optimizer sharding).
    3. Huang et al. (2019), GPipe (bubble fraction).
    """
    requires = ("workload", "tp_size", "pp_size", "dp_size")
    produces = ParallelLayoutResult

    def solve(self, model: Workload, tp_size: int, pp_size: int, dp_size: int, microbatches: int,
              batch_tokens: float, flops_per_param_token: float, peak_flops: Quantity,
              local_efficiency: float, link_bandwidth: Quantity, overlap_fraction: float,
              gradient_precision="fp16", window_resolution: Optional[Quantity] = None,
              device_memory: Optional[Quantity] = None) -> ParallelLayoutResult:
        """Estimate a specified parallel training layout.

        Parameters
        ----------
        model : Workload
            Workload with parameter count and weight-size conversion.
        tp_size : int
            Positive tensor-parallel group size.
        pp_size : int
            Positive pipeline stage count.
        dp_size : int
            Positive data-parallel group size.
        microbatches : int
            Positive microbatch count per pipeline iteration.
        batch_tokens : float
            Positive total tokens per optimizer update.
        flops_per_param_token : float
            Positive FLOP count per parameter per token, supplied by the caller.
        peak_flops : Quantity
            Positive per-device peak compute rate in FLOP/s.
        local_efficiency : float
            Fraction of peak compute achieved, greater than zero and at most one.
        link_bandwidth : Quantity
            Required link bandwidth in bytes per second. Supply a positive rate.
        overlap_fraction : float
            Fraction of communication eligible for hiding, between zero and one.
        gradient_precision : str or Quantity
            Precision name or bytes per element for gradient traffic, defaulting to fp16. Memory
            estimates always store gradients in FP16.
        window_resolution : Optional[Quantity]
            Optional positive time resolution for decimal rounding of compute duration.
        device_memory : Optional[Quantity]
            Optional positive memory capacity in bytes for a state-only device-count bound.

        Returns
        -------
        ParallelLayoutResult
            Compute, idle time fraction, and gradient transfer costs for one update. State sizes
            exclude activations. Fleet utilization includes local efficiency once.

        Notes
        -----
        Equation: T = compute/(1-bubble) + communication - min(overlap_fraction communication,
            compute); bubble=(PP-1)/(microbatches+PP-1).

        Assumptions: a bandwidth-only ring with equal partitions and mixed-precision Adam.
        Sparse models use active parameters for arithmetic. All parameters contribute to
        state and gradient traffic.

        Excludes: Activation memory, runtime workspaces, and detailed pipeline schedules.

        References
        ----------
        Derivation: Useful work occupies the nonidle fraction of pipeline time. Divide its
        duration by that fraction to recover elapsed time. Only useful work can hide a transfer
        here, so a longer stall never hides more bytes.

        Examples
        --------
        >>> from mlsysim.core.units import Q_
        >>> from mlsysim import Models
        >>> r = ParallelLayoutModel().solve(
        ...     Models.Language.Llama3_8B, 1, 1, 2, 2, 128, 6, Q_('100 TFLOP/s'), 0.5,
        ...     Q_('100 GB/s'), 0.5)
        >>> r.step_time >= r.compute_time
        True
        """
        from ...core._validation import validate_at_least, validate_range

        validate_at_least(tp_size, 1, "tp_size")
        validate_at_least(dp_size, 1, "dp_size")
        validate_positive(batch_tokens, "batch_tokens")
        validate_positive(flops_per_param_token, "flops_per_param_token")
        validate_positive(peak_flops, "peak_flops")
        validate_positive(link_bandwidth, "link_bandwidth")
        validate_positive(local_efficiency, "local_efficiency")
        validate_range(local_efficiency, 0, 1, "local_efficiency")
        validate_range(overlap_fraction, 0, 1, "overlap_fraction")
        if window_resolution is not None:
            validate_positive(window_resolution, "window_resolution")
        if device_memory is not None:
            validate_positive(device_memory, "device_memory")
        bubble = calc_pipeline_bubble(pp_size, microbatches)
        n = tp_size * pp_size * dp_size
        active_params = model.effective_compute_parameters.to(param).magnitude
        step_flops = Q_(flops_per_param_token * active_params * batch_tokens, "flop")
        compute = _round_to((step_flops / (n * peak_flops * local_efficiency)).to("second"),
                            window_resolution)
        if compute.magnitude == 0:
            raise ValueError("window_resolution rounds the positive compute time to zero")
        grad = model._training_bytes(gradient_precision).to("GB")
        shard = grad / (tp_size * pp_size)
        # Reduce-scatter and all-gather each send (DP - 1) / DP of the local shard.
        ring = (calc_ring_allreduce_data_factor(dp_size) * shard).to("GB")
        comm = (ring / link_bandwidth).to("second")
        # A transfer can overlap useful work only until the last computation ends.
        hidden = min(comm * overlap_fraction, compute)
        exposed = comm - hidden
        stretched = compute / (1 - bubble)
        step = stretched + exposed
        eff = (compute / step).to("").magnitude
        eff_raw = (compute / (stretched + comm)).to("").magnitude
        state_bpp, opt_bpp = _adam_bytes()
        state = memory_from_params(model.parameters, state_bpp).to("GB")
        wg = memory_from_params(model.parameters, 2 * BYTES_FP16 / param)
        opt = memory_from_params(model.parameters, opt_bpp)
        zero1 = (wg / (tp_size * pp_size) + opt / (tp_size * pp_size * dp_size)).to("GB")
        min_dev = None
        if device_memory is not None:
            min_dev = ceil_count((state / device_memory).to("").magnitude)
        return ParallelLayoutResult(
            n_devices=n, step_flops=step_flops, compute_time=compute, gradient_bytes=grad,
            dp_shard=shard, ring_bytes=ring, allreduce_time=comm, hidden_time=hidden,
            exposed_time=exposed, bubble=bubble, efficiency=eff, efficiency_no_overlap=eff_raw,
            overlap_share=(hidden / comm).m_as("") if comm.magnitude > 0 else 0.0,
            step_time=step.to("second"),
            state_total=state, state_per_device=state / (tp_size * pp_size),
            zero1_state_per_device=zero1, fleet_mfu=local_efficiency * eff,
            double_counted_mfu=local_efficiency * eff * eff, min_devices_for_state=min_dev,
        )


class ZeroShardingModel(ForwardModel):
    """Training memory per device and network traffic at each stage of ZeRO.

    **The question.** Which copies can a device give up to make the model fit?

    Distributed data parallelism (DDP) keeps all weights, gradients, and optimizer state locally.
    ZeRO first divides the optimizer state among devices, then gradients, then weights. Once
    weights are split, each device must fetch the missing pieces before it can use a layer.

    **A worked case.** In the example below, DDP needs 128.48 GB per device. Sharing optimizer
    state brings that down to 80.30 GB. Full sharding needs 64.24 GB but moves 24.09 GB per device
    for the forward and backward weight gathers and the gradient reduction.

    **When to doubt the fit.** Add the supplied activations separately to the stage figures. Even
    the full-sharding total with activations leaves out space to assemble a layer.

    Literature Source:

    1. Rajbhandari et al. (2020), "ZeRO" (stages and communication volume).
    """
    requires = ("workload", "n_devices")
    produces = ZeroShardingResult

    def solve(self, model: Workload, n_devices: int, activations: Optional[Quantity] = None,
              link_bandwidth: Optional[Quantity] = None) -> ZeroShardingResult:
        """Account for persistent state at each ZeRO stage.

        Parameters
        ----------
        model : Workload
            Workload with parameter count and weight-size conversion.
        n_devices : int
            Positive integer device count.
        activations : Optional[Quantity]
            Optional nonnegative unsharded activation memory; None contributes zero bytes.
        link_bandwidth : Optional[Quantity]
            Positive link rate in bytes per second; None skips optional transfer timing.

        Returns
        -------
        ZeroShardingResult
            Persistent state per device by stage, traffic relative to DDP, and full-sharding
            transfer bytes and optional time. Only the full-sharding total adds activations.

        Notes
        -----
        Equation: State is W+G+O, W+G+O/N, W+(G+O)/N, or (W+G+O)/N for DDP through ZeRO-3.

        Assumptions: FP16 weights/gradients and registry mixed-precision Adam state; supplied
            activations remain unsharded.
        Each ZeRO-3 AllGather or ReduceScatter moves (N-1)/N of the full tensor per rank.
        At N=1 all peer traffic and its reported multiples are zero.

        Excludes: Allocator reserve, temporary gather buffers, and communication startup.

        References
        ----------
        Derivation: Each device keeps its full copy of replicated arrays and an equal slice of
        shared ones. ZeRO shards optimizer state first, then gradients, then weights. DDP
        scatters reduced gradients and gathers the result. ZeRO-3 scatters gradients but gathers
        weights for both forward and backward passes. Each phase moves the same number of bytes
        because weights and gradients have equal size.

        Examples
        --------
        >>> from mlsysim.core.units import Q_
        >>> from mlsysim import Models
        >>> r = ZeroShardingModel().solve(Models.Language.Llama3_8B, 2)
        >>> r.stage_state['ZeRO-3'] < r.stage_state['DDP']
        True
        """
        from ...core._validation import validate_at_least, validate_nonnegative

        validate_at_least(n_devices, 1, "n_devices")
        if activations is not None:
            validate_nonnegative(activations, "activations")
        if link_bandwidth is not None:
            validate_positive(link_bandwidth, "link_bandwidth")
        _, opt_bpp = _adam_bytes()
        w = model._training_bytes(BYTES_FP16).to("GB")
        g = w
        o = memory_from_params(model.parameters, opt_bpp).to("GB")
        n = n_devices
        stages = {
            "DDP": w + g + o,
            "ZeRO-1": w + g + o / n,
            "ZeRO-2": w + (g + o) / n,
            "ZeRO-3": (w + g + o) / n,
        }
        # Each rank already holds its own fraction of the weights.
        phase_bytes = w * ((n - 1) / n)
        gather = 3 * phase_bytes  # two weight AllGathers and one gradient ReduceScatter
        ddp_multiple = 1.0 if n > 1 else 0.0
        act = (activations if activations is not None else Q_(0, "GB")).to("GB")
        return ZeroShardingResult(
            weights=w, gradients=g, optimizer_state=o, stage_state=stages,
            traffic_multiple={"DDP": ddp_multiple, "ZeRO-1": ddp_multiple, "ZeRO-2": ddp_multiple,
                              "ZeRO-3": 1.5 * ddp_multiple},
            activations=act, zero3_total_per_device=stages["ZeRO-3"] + act, gather_traffic=gather,
            gather_time=None if link_bandwidth is None else transfer_time(gather, link_bandwidth).to("second"),
        )


class DataParallelScaleOutModel(ForwardModel):
    """Training time, speedup, and optional cost from a single-device run.

    **The question.** Will more nodes save enough time to offset the cost of exchanging gradients?

    Each device can accumulate gradients over several local steps before sending them. That
    spreads a single exchange over more work but increases the batch contributing to an update.

    **The exchange.** Devices first sum and partition gradients inside a node. Nodes combine
    corresponding pieces over a shared link. Devices then collect the finished pieces locally.
    Each ring moves a fraction of the gradient during reduction and again during distribution. Add
    local and remote transfer times to compute time. The fraction spent computing sets the
    fraction of ideal speedup achieved.

    The estimate assumes the same total training work. If a larger batch changes how many examples
    the model needs, the cost estimate changes too.
    """
    requires = ("workload", "devices_per_node", "nodes")
    produces = DataParallelScaleOutResult

    def solve(self, model: Workload, precision, step_time: Quantity, training_time: Quantity,
              per_device_batch: int, devices_per_node: int, nodes: int, intra_bandwidth: Quantity,
              inter_bandwidth: Optional[Quantity] = None, accumulation_steps: int = 1,
              node_hour_rate: Optional[Quantity] = None) -> DataParallelScaleOutResult:
        """Estimate data-parallel speedup from a device profile.

        Parameters
        ----------
        model : Workload
            Workload with parameter count and weight-size conversion.
        precision : str or Quantity
            Gradient precision name or bytes-per-element quantity.
        step_time : Quantity
            Positive one-device compute duration per local step.
        training_time : Quantity
            Positive baseline one-device training duration.
        per_device_batch : int
            Positive samples per local step per device.
        devices_per_node : int
            Positive devices per node.
        nodes : int
            Positive node count.
        intra_bandwidth : Quantity
            Positive within-node bandwidth in bytes per second.
        inter_bandwidth : Optional[Quantity]
            Positive between-node bandwidth in bytes per second; required for multiple nodes.
        accumulation_steps : int
            Positive local steps per synchronized update; defaults to one.
        node_hour_rate : Optional[Quantity]
            Optional nonnegative node rental rate in USD/hour.

        Returns
        -------
        DataParallelScaleOutResult
            Local and remote transfer times per update, global batch, speedup, training hours, and
            optional cost in dollars.

        Notes
        -----
        Equation: speedup = N compute/(compute + intra_ring + inter_ring); compute =
            accumulation_steps step_time.

        Assumptions: Serial intra/inter exchanges and unchanged one-device work per sample.

        Excludes: Overlap, startup, convergence changes from larger batches, and capacity.

        References
        ----------
        Derivation: N is the total device count. Each device processes a different batch, so a
        single device would need N times the local compute time to do the same work. Divide that
        time by the elapsed update time including both rings.

        Examples
        --------
        >>> from mlsysim.core.units import Q_
        >>> from mlsysim import Models
        >>> r = DataParallelScaleOutModel().solve(
        ...     Models.Language.Llama3_8B, 'fp16', Q_('1 s'), Q_('1 hour'), 1, 2, 1, Q_('100 GB/s'))
        >>> 0 < r.efficiency <= 1
        True
        """
        n = devices_per_node * nodes
        grad = model._training_bytes(precision)
        zero = Q_(0, "ms")
        # Each ring of g participants sends 2(g - 1)/g gradient bytes per input byte.
        # The inter-node link carries the combined traffic of all local devices.
        intra_bytes = grad * calc_ring_allreduce_data_factor(devices_per_node)
        intra = calc_ring_allreduce_time(grad, devices_per_node, intra_bandwidth, zero).to("ms")
        if nodes > 1:
            inter_bytes = grad * calc_ring_allreduce_data_factor(nodes)
            inter = calc_ring_allreduce_time(grad, nodes, inter_bandwidth, zero).to("ms")
        else:
            inter_bytes, inter = 0 * grad, zero
        comm = intra + inter
        compute = (accumulation_steps * step_time).to("ms")
        update = compute + comm
        speedup = n * (compute / update).to("").magnitude
        hours = (training_time / speedup).to("hour")
        cost = None
        if node_hour_rate is not None:
            cost = (hours * nodes * node_hour_rate).to("USD").magnitude
        return DataParallelScaleOutResult(
            n_devices=n, gradient_bytes=grad, intra_bytes=intra_bytes, inter_bytes=inter_bytes,
            intra_time=intra, inter_time=inter, communication_time=comm, compute_time=compute,
            update_time=update, communication_overhead=(comm / compute).to("").magnitude,
            compute_share=(compute / update).to("").magnitude,
            communication_share=(comm / update).to("").magnitude,
            speedup=speedup, efficiency=speedup / n,
            global_batch=per_device_batch * n * accumulation_steps, training_time=hours, cost=cost,
        )


class TensorParallelLayerModel(ForwardModel):
    """Forward time for a split layer and the time its activation exchanges take on each link.

    **The question.** Can the link move the partial results in less time than the layer spends
    computing?

    Dividing the layer gives each device fewer weights to multiply. The output still has the full
    hidden width. After attention and again after the feed-forward network in the default layout,
    devices sum their partial outputs and distribute the result around a ring.

    The solver divides active parameters evenly among layers and compares transfer times with
    arithmetic time. A short transfer can still delay the next operation if it needs the sum
    immediately. Long sequences also add attention work beyond the linear estimate.

    Literature Source:

    1. Shoeybi et al. (2019), "Megatron-LM" (two AllReduces per layer per pass).
    """
    requires = ("workload", "tp_size")
    produces = TensorParallelLayerResult

    def solve(self, model: TransformerWorkload, tp_size: int, tokens: int, peak_flops: Quantity,
              local_efficiency: float, links: Dict[str, Quantity],
              collectives_per_layer: int = 2) -> TensorParallelLayerResult:
        """Compare layer compute with tensor-parallel communication.

        Parameters
        ----------
        model : TransformerWorkload
            Workload with parameter count and weight-size conversion.
        tp_size : int
            Positive tensor-parallel group size.
        tokens : int
            Positive tokens processed by the layer.
        peak_flops : Quantity
            Positive per-device peak compute rate in FLOP/s.
        local_efficiency : float
            Fraction of peak compute achieved, greater than zero and at most one.
        links : Dict[str, Quantity]
            Mapping of link names to positive bandwidth quantities in bytes per second.
        collectives_per_layer : int
            Positive number of activation AllReduces; defaults to two.

        Returns
        -------
        TensorParallelLayerResult
            Work for the whole layer, arithmetic time per device, bytes sent per device, and
            transfer time in milliseconds for each link.

        Notes
        -----
        Equation: Compute = 2(P/L) tokens/(TP peak efficiency); bytes = collectives tokens
            hidden_dim FP16_bytes 2(TP-1)/TP.

        Assumptions: Equal active parameter share per layer and FP16 activation collectives.

        Excludes: Attention quadratic work, startup, overlap scheduling, and capacity.

        References
        ----------
        Derivation: Each active weight contributes a multiply and an add per token. The ring has
        a separate pair of costs. It scatters partial sums and gathers the reduced slices. In
        each phase a device sends all but its own share of the activation array.

        Examples
        --------
        >>> from mlsysim.core.units import Q_
        >>> from mlsysim import Models
        >>> r = TensorParallelLayerModel().solve(
        ...     Models.Language.Llama3_8B, 2, 128, Q_('100 TFLOP/s'), 0.5, {'link': Q_('100 GB/s')})
        >>> r.transfer_times['link'].m_as('ms') > 0
        True
        """
        active_params = model.effective_compute_parameters.to(param).magnitude
        flops = Q_(2 * (active_params / model.layers) * tokens, "flop")
        compute = (flops / tp_size / (peak_flops * local_efficiency)).to("ms")
        layer_bytes = (collectives_per_layer * tokens * model.hidden_dim * BYTES_FP16
                       * calc_ring_allreduce_data_factor(tp_size))
        return TensorParallelLayerResult(
            layer_flops=flops, compute_time=compute, layer_bytes=layer_bytes,
            transfer_times={k: (layer_bytes / bw).to("ms") for k, bw in links.items()},
        )


class AlignmentMemoryModel(ForwardModel):
    """Memory for policy training with PPO or DPO and the cache for generated sequences.

    **The question.** Which models need optimizer state, and which need only weights?

    Proximal policy optimization (PPO) updates both a policy and a value model. It also runs a
    frozen reference policy and a reward model. The solver sizes the reward and value models from
    the same critic. Direct preference optimization (DPO) keeps the policy and reference alone.

    **What fits.** Divide policy state, reference weights, and the rollout cache across the
    model-parallel devices. The cache holds keys and values for each live sequence. The minimum
    device count uses PPO model state alone, so longer rollouts can exceed that budget even before
    training activations enter memory.
    """
    requires = ("policy", "critic")
    produces = AlignmentMemoryResult

    def solve(self, policy: TransformerWorkload, critic: Workload, tp_size: int, pp_size: int,
              rollout_sequences: int, rollout_tokens: int,
              device_memory: Optional[Quantity] = None) -> AlignmentMemoryResult:
        """Compare PPO and DPO model-state storage.

        Parameters
        ----------
        policy : TransformerWorkload
            Transformer policy supplying parameters and KV-cache geometry.
        critic : Workload
            Value/reward workload supplying parameter count.
        tp_size : int
            Positive tensor-parallel group size.
        pp_size : int
            Positive pipeline stage count.
        rollout_sequences : int
            Nonnegative concurrent rollout sequence count.
        rollout_tokens : int
            Nonnegative cached tokens per rollout sequence.
        device_memory : Optional[Quantity]
            Optional positive memory capacity in bytes for a state-only device-count bound.

        Returns
        -------
        AlignmentMemoryResult
            Total state for each method, policy and reference shares per device, and separate
            rollout cache sizes. The optional device bound covers PPO state alone.

        Notes
        -----
        Equation: PPO = policy_train + reference + reward + value_train; DPO = policy_train +
            reference; KV is divided by TP PP.

        Assumptions: Mixed-precision Adam trainable state and FP16 frozen state; equal model
            partitions.

        Excludes: Training activations, rollout compute, workspace, and deployment feasibility.

        References
        ----------
        Derivation: Trainable models carry gradients and optimizer state. Frozen models need
        only weights. For each live sequence, the policy stores a key and a value for each
        cached token in each attention layer. The policy sets their widths. Count the FP16 bytes
        across sequences and divide evenly across tensor and pipeline partitions.

        Examples
        --------
        >>> from mlsysim.core.units import Q_
        >>> from mlsysim import Models
        >>> r = AlignmentMemoryModel().solve(
        ...     Models.Language.Llama3_8B, Models.Language.Llama3_8B, 1, 1, 1, 128)
        >>> r.ppo_total > r.dpo_total
        True
        """
        validate_count(tp_size, "tp_size")
        validate_count(pp_size, "pp_size")
        validate_count(rollout_sequences, "rollout_sequences", minimum=0)
        validate_count(rollout_tokens, "rollout_tokens", minimum=0)
        if device_memory is not None:
            device_memory = require_unit_family(device_memory, ureg.byte, "device_memory", "data")
            validate_positive(device_memory, "device_memory")

        state_bpp, _ = _adam_bytes()
        infer = BYTES_FP16 / param
        pol = memory_from_params(policy.parameters, state_bpp)
        ref = memory_from_params(policy.parameters, infer)
        rew = memory_from_params(critic.parameters, infer)
        val = memory_from_params(critic.parameters, state_bpp)
        ppo = pol + ref + rew + val
        dpo = pol + ref
        n = tp_size * pp_size
        # An idle rollout holds no cache. The per-batch formula requires a resident request.
        kv = (policy.get_kv_cache_size(rollout_tokens, rollout_sequences, BYTES_FP16)
              if rollout_sequences else 0 * ureg.byte)
        min_dev = None
        if device_memory is not None:
            min_dev = ceil_count((ppo / device_memory).to("").magnitude)
        return AlignmentMemoryResult(
            policy_state=pol, reference_weights=ref, reward_weights=rew, value_state=val,
            ppo_total=ppo, dpo_total=dpo, dpo_reduction=((ppo - dpo) / ppo).to("").magnitude,
            model_parallel_devices=n, policy_per_device=pol / n, reference_per_device=ref / n,
            kv_cache=kv, kv_per_device=kv / n, min_devices_for_ppo=min_dev,
        )
