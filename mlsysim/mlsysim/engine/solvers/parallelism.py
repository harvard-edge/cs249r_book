"""Distributed-training solvers: parallel layouts, ZeRO sharding, data-parallel
scale-out, tensor-parallel layer exchanges, and alignment-training state.

Domain implementations behind ``mlsysim.solvers`` (the public import path,
derived from ``engine.solvers.__init__``). Added 2026-10-20.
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
    """``t`` carried at ``resolution`` (a power of ten), the napkin-math convention."""
    if resolution is None:
        return t
    res = resolution.to(t.units).magnitude
    digits = round(-math.log10(res))
    if abs(10 ** -digits - res) < 1e-12:
        return round(t.magnitude, digits) * t.units
    return round(t.magnitude / res) * res * t.units


class ParallelLayoutModel(ForwardModel):
    """
    One training step of a TP x PP x DP layout, read through the Fleet Law.

    Compute: the step's ``6 P D`` FLOPs (``flops_per_param_token`` per
    parameter per token, ``D`` tokens per update) spread over every device at
    a local share of peak. Communication: each data-parallel rank reduces its
    gradient shard (the full gradient over TP x PP) with a ring AllReduce of
    ``2 * (DP - 1) / DP`` times the shard; up to ``overlap_fraction`` of that transfer hides
    under the compute window, never more than the window itself. Pipeline
    stages idle ``(p-1)/(m+p-1)`` of the step, which stretches the compute
    window by ``1/(1 - bubble)``. State: 16 B per parameter of mixed-precision
    Adam split over TP x PP; ZeRO-1 also shards the 12 B of optimizer state
    across the data-parallel group.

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
            Positive link rate in bytes per second; None skips optional transfer timing.
        overlap_fraction : float
            Fraction of communication eligible for hiding, between zero and one.
        gradient_precision : str or Quantity
            Gradient precision name or bytes-per-element quantity; defaults to fp16.
        window_resolution : Optional[Quantity]
            Optional positive time resolution for decimal rounding of compute duration.
        device_memory : Optional[Quantity]
            Optional positive memory capacity in bytes for a state-only device-count bound.

        Returns
        -------
        ParallelLayoutResult
            Modeled accounting components with unit-bearing sizes and times; ratios
            are dimensionless. These components do not certify deployment feasibility.

        Notes
        -----
        Equation: T = compute/(1-bubble) + communication - min(overlap_fraction communication, compute); bubble=(PP-1)/(microbatches+PP-1).

        Assumptions: a bandwidth-only ring with equal partitions and mixed-precision Adam.
        Sparse training counts active parameters for compute and all parameters for state and gradient synchronization.

        Excludes: Activation memory, runtime workspaces, and detailed pipeline schedules.

        References
        ----------
        Derivation: T = compute/(1-bubble) + communication - min(overlap_fraction communication, compute); bubble=(PP-1)/(microbatches+PP-1). The class documentation describes
        the accounting sequence and its modeling context.

        Examples
        --------
        >>> from mlsysim.core.units import Q_
        >>> from mlsysim import Models
        >>> r = ParallelLayoutModel().solve(Models.Language.Llama3_8B, 1, 1, 2, 2, 128, 6, Q_('100 TFLOP/s'), 0.5, Q_('100 GB/s'), 0.5)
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
        grad = model.size_in_bytes(gradient_precision).to("GB")
        shard = grad / (tp_size * pp_size)
        ring = (calc_ring_allreduce_data_factor(dp_size) * shard).to("GB")
        comm = (ring / link_bandwidth).to("second")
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
    """
    Per-device training state at each ZeRO stage, and what full sharding sends.

    DDP replicates weights (W), gradients (G), and optimizer state (O) on every
    device. ZeRO-1 shards O over N devices, ZeRO-2 also G, and ZeRO-3 (FSDP)
    also W. Stages 1 and 2 move DDP's bytes (a ring AllReduce, about 2W per
    device); ZeRO-3 gathers every layer's weights in forward and again in
    backward and reduce-scatters the gradients, about 3W, 1.5x as much.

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
            Modeled accounting components with unit-bearing sizes and times; ratios
            are dimensionless. These components do not certify deployment feasibility.

        Notes
        -----
        Equation: State is W+G+O, W+G+O/N, W+(G+O)/N, or (W+G+O)/N for DDP through ZeRO-3.

        Assumptions: FP16 weights/gradients and registry mixed-precision Adam state; supplied activations remain unsharded.
        Each ZeRO-3 AllGather or ReduceScatter moves (N-1)/N of the full tensor per rank.
        At N=1 all peer traffic and its reported multiples are zero.

        Excludes: Allocator reserve, temporary gather buffers, and communication startup.

        References
        ----------
        Derivation: State is W+G+O, W+G+O/N, W+(G+O)/N, or (W+G+O)/N for DDP through ZeRO-3. The class documentation describes
        the accounting sequence and its modeling context.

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
        w = model.size_in_bytes(BYTES_FP16).to("GB")
        g = w
        o = memory_from_params(model.parameters, opt_bpp).to("GB")
        n = n_devices
        stages = {
            "DDP": w + g + o,
            "ZeRO-1": w + g + o / n,
            "ZeRO-2": w + (g + o) / n,
            "ZeRO-3": (w + g + o) / n,
        }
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
    """
    A data-parallel job inside one node and across nodes, from its one-device profile.

    Every update reduces the full gradient with a hierarchical ring AllReduce:
    an intra-node ReduceScatter and AllGather on the fast intra-node link
    (combined byte factor ``2(G-1)/G`` for ``G = devices_per_node``), and,
    with more than one node, an inter-node ring AllReduce across the ``nodes``
    nodes over one shared inter-node link per node (byte factor
    ``2(M-1)/M`` for ``M = nodes``). Gradient accumulation runs
    ``accumulation_steps`` local steps per update, so the same exchange serves
    more compute and the global batch grows. Speedup is the device count times
    the compute share of each update; training time and cost follow from the
    one-device run.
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
            Modeled accounting components with unit-bearing sizes and times; ratios
            are dimensionless. These components do not certify deployment feasibility.

        Notes
        -----
        Equation: speedup = N compute/(compute + intra_ring + inter_ring); compute = accumulation_steps step_time.

        Assumptions: Serial intra/inter exchanges and unchanged one-device work per sample.

        Excludes: Overlap, startup, convergence changes from larger batches, and capacity.

        References
        ----------
        Derivation: speedup = N compute/(compute + intra_ring + inter_ring); compute = accumulation_steps step_time. The class documentation describes
        the accounting sequence and its modeling context.

        Examples
        --------
        >>> from mlsysim.core.units import Q_
        >>> from mlsysim import Models
        >>> r = DataParallelScaleOutModel().solve(Models.Language.Llama3_8B, 'fp16', Q_('1 s'), Q_('1 hour'), 1, 2, 1, Q_('100 GB/s'))
        >>> 0 < r.efficiency <= 1
        True
        """
        n = devices_per_node * nodes
        grad = model.size_in_bytes(precision)
        zero = Q_(0, "ms")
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
    """
    One Transformer layer's forward compute against its tensor-parallel exchange.

    The layer's forward pass is ``2 (P/L)`` FLOPs per token, split over the TP
    group and run at a sustained share of peak. Megatron-style tensor
    parallelism sums an activation of ``tokens x d_model`` once after attention
    and once after the MLP, each a ring AllReduce of ``2(t-1)/t`` times the
    payload per device. The exchange must fit inside the compute on the link
    that carries it.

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
            Modeled accounting components with unit-bearing sizes and times; ratios
            are dimensionless. These components do not certify deployment feasibility.

        Notes
        -----
        Equation: Compute = 2(P/L) tokens/(TP peak efficiency); bytes = collectives tokens hidden_dim FP16_bytes 2(TP-1)/TP.

        Assumptions: Equal active parameter share per layer and FP16 activation collectives.

        Excludes: Attention quadratic work, startup, overlap scheduling, and capacity.

        References
        ----------
        Derivation: Compute = 2(P/L) tokens/(TP peak efficiency); bytes = collectives tokens hidden_dim FP16_bytes 2(TP-1)/TP. The class documentation describes
        the accounting sequence and its modeling context.

        Examples
        --------
        >>> from mlsysim.core.units import Q_
        >>> from mlsysim import Models
        >>> r = TensorParallelLayerModel().solve(Models.Language.Llama3_8B, 2, 128, Q_('100 TFLOP/s'), 0.5, {'link': Q_('100 GB/s')})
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
    """
    Model state of PPO-style RLHF against DPO, and its split over a model-parallel group.

    PPO trains a policy and a value model (16 B per parameter of mixed-precision
    Adam each) and runs a frozen reference copy of the policy and a reward model
    forward only (16-bit weights). DPO keeps only the policy and the reference.
    During rollout the policy also holds a KV cache for every generated sequence.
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
            Modeled accounting components with unit-bearing sizes and times; ratios
            are dimensionless. These components do not certify deployment feasibility.

        Notes
        -----
        Equation: PPO = policy_train + reference + reward + value_train; DPO = policy_train + reference; KV is divided by TP PP.

        Assumptions: Mixed-precision Adam trainable state and FP16 frozen state; equal model partitions.

        Excludes: Training activations, rollout compute, workspace, and deployment feasibility.

        References
        ----------
        Derivation: PPO = policy_train + reference + reward + value_train; DPO = policy_train + reference; KV is divided by TP PP. The class documentation describes
        the accounting sequence and its modeling context.

        Examples
        --------
        >>> from mlsysim.core.units import Q_
        >>> from mlsysim import Models
        >>> r = AlignmentMemoryModel().solve(Models.Language.Llama3_8B, Models.Language.Llama3_8B, 1, 1, 1, 128)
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
