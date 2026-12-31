"""What sets the time for a machine learning step and which upgrade would shorten it.

Start with ``IronLawModel``. Moving bytes and doing arithmetic both take time. When the
chip can do both together, the slower task sets the pace. A roofline compares the rates
the chip can sustain under those limits.

``SingleNodeModel`` applies that comparison to a workload. ``EfficiencyModel`` looks
inside a kernel, ``DecodeBoundModel`` isolates a token step, and ``NetworkRooflineModel``
compares training with exchanging gradients.

Use ``SensitivitySolver`` to try hardware changes and ``SynthesisSolver`` to work
backward from a deadline. ``AmdahlModel`` puts a faster stage back into the request that
uses it.
"""

from __future__ import annotations

import math
from numbers import Real
from typing import Optional

from .. import calibration as cal
from ..engine import Engine, PerformanceProfile
from ..results import (
    AmdahlResult,
    DecodeBoundResult,
    EfficiencyResult,
    IronLawResult,
    SensitivityResult,
    SynthesisResult,
)
from ...core.units import ureg, Q_, resolve_precision
from ...core.types import Quantity
from ...core._validation import validate_count, validate_positive, validate_range
from ...models.types import SSMWorkload, Workload
from ...hardware.types import HardwareNode
from ...systems.types import Fleet
from ._decode import validate_decoder
from .base import BaseSolver, ForwardModel


class SingleNodeModel(ForwardModel):
    """Whether a workload fits on a device and how fast a batch can run.

    **The question.** Once the weights fit, what makes the chip wait?

    Capacity tells how many bytes can stay on the device. Bandwidth tells how fast the chip
    can read them. ``Engine.solve`` counts the work and traffic, takes the longer time and
    adds overhead. A larger batch can share weights but needs room for more intermediate
    results.

    **A worked case.** With the default settings, Llama 3.1 8B on an H100 takes 4.80 ms. This
    is a forward step. Use ``ServingModel`` for a request that must read a growing history of
    tokens.

    Literature Source: Williams et al. (2009), "Roofline: An Insightful Visual
    Performance Model for Floating-Point Programs and Multicore Architectures."
    """

    requires = ("workload", "hardware")
    produces = PerformanceProfile
    _fallacies = {
        "Peak FLOPS determines training speed": "Reality: most ML workloads are memory-bandwidth-bound at small batch sizes. A GPU with 2x FLOPS but the same memory bandwidth gives < 2x speedup.",
        "Bigger GPU always means faster inference": "Reality: if the workload is memory-bound (batch=1 LLM decode), memory bandwidth matters more than compute. H100 has 1.7x the bandwidth of A100, not 3.2x the speedup.",
        "Model fits in memory = it will run well": "Reality: fitting in memory is necessary but not sufficient. The bottleneck may be bandwidth, compute, or framework overhead.",
    }

    def solve(
        self,
        model: Workload,
        hardware: HardwareNode,
        batch_size: int = 1,
        precision: str = "fp16",
        efficiency: float = 0.5,
        raise_errors: bool = False,
        *,
        is_training: bool = False,
        seq_len: int = 2048,
        zero_stage: int = 0,
        dp_size: int = 1,
        is_lora: bool = False,
        activation_recomputation: bool = False,
        activation_bytes_per_sample: Quantity | None = None,
        layer_overhead_ms: float = cal.FRAMEWORK_LAYER_TAX_MS,
        include_attention_flops: bool = False,
        use_flash_attention: bool = False,
    ) -> PerformanceProfile:
        """Calculate the Roofline performance profile for a single hardware node.

        Thin wrapper that delegates to ``Engine.solve`` (the core Roofline
        implementation in ``engine/engine.py``), exposing it through the
        resolver interface so it can participate in pipelines.

        Parameters
        ----------
        model : Workload
            The workload to profile.
        hardware : HardwareNode
            The accelerator node (compute, memory, interconnect specs).
        batch_size : int
            Samples per forward pass (>= 1).
        precision : str
            The format sets bytes per parameter. If the device lacks a matching rate, the lookup
            can use a fallback peak.
        efficiency : float
            Software efficiency factor in (0, 1] applied to peak FLOPS.
        raise_errors : bool
            If True, raise ``OOMError`` on memory infeasibility instead of
            returning a profile with ``feasible=False``.

        is_training : bool
            Include backward work and training state.
        seq_len : int
            Tokens per training sequence for workloads with token-level work.
        zero_stage, dp_size : int
            ZeRO stage and data-parallel group size for training state.
        is_lora, activation_recomputation : bool
            Select adapter training or activation recomputation, respectively.
        activation_bytes_per_sample : Quantity, optional
            Override activation traffic per sample with a byte quantity.
        layer_overhead_ms : float
            Framework overhead per modeled layer in milliseconds.
        include_attention_flops : bool
            Include sequence-length-dependent attention in supported training workloads.
        use_flash_attention : bool
            Use tiled attention saved-state accounting during Transformer training.

        Returns
        -------
        PerformanceProfile
            Latency breakdown, throughput, bottleneck, MFU, and memory footprint.

        See Also
        --------
        mlsysim.engine.engine.Engine.solve : Generic node calculation.

        Notes
        -----
        Equation: T = max(F / (eta * peak), traffic / bandwidth) + overhead.
        This wrapper delegates the workload lowering, memory accounting, and
        constraint traces to ``Engine.solve``.

        Assumptions: architecture-derived activation traffic from
        ``Workload.activation_traffic_bytes`` and one forward step unless
        additional engine options select training. Efficiency scales compute
        capacity, not peak memory bandwidth.
        Excludes: explicit KV-aware serving and distributed collectives.

        References
        ----------
        Williams, Waterman, and Patterson (2009), "Roofline."
        https://doi.org/10.1145/1498765.1498785 (bibliography key: williams2009).
        Activation traffic and runtime taxes are separate modeling conventions.

        Examples
        --------
        >>> from mlsysim import Hardware, Models
        >>> from mlsysim.solvers import SingleNodeModel
        >>> r = SingleNodeModel().solve(Models.Language.Llama3_8B, Hardware.Cloud.H100)
        >>> bool(r.feasible and r.latency.m_as("ms") > 0)
        True
        """
        return Engine.solve(
            model,
            hardware,
            batch_size=batch_size,
            precision=precision,
            efficiency=efficiency,
            raise_errors=raise_errors,
            is_training=is_training,
            seq_len=seq_len,
            zero_stage=zero_stage,
            dp_size=dp_size,
            is_lora=is_lora,
            activation_recomputation=activation_recomputation,
            activation_bytes_per_sample=activation_bytes_per_sample,
            layer_overhead_ms=layer_overhead_ms,
            include_attention_flops=include_attention_flops,
            use_flash_attention=use_flash_attention,
        )


class NetworkRooflineModel(ForwardModel):
    """Which takes longer in a training step, arithmetic or exchanging gradients.

    **The question.** Will adding accelerators shorten a step if each must still exchange
    gradients for the whole model?

    The fleet divides the arithmetic. Each accelerator still sends chunks of the gradient
    around a ring to sum them and circulate the result. Compare the fleet's arithmetic time
    with the time a single port takes to send its share. More sequences per step add work
    without enlarging the gradient.

    Each weight contributes a multiply and an add in the forward pass. Computing gradients
    for inputs and weights costs about another forward pass each. In a ring, each rank keeps
    its share of the gradient and sends the rest in chunks to form partial sums. A second
    trip moves the same amount of data to give every rank the completed sums.

    **A worked case.** For Llama 3.1 8B on ``Research_256`` with the defaults, arithmetic
    takes 200 ms and exchange takes 2,560 ms. Even perfect overlap leaves the network in
    charge. Startup delays and incomplete overlap can lengthen the step.

    Literature Source:

    1. Williams et al. (2009), "Roofline: An Insightful Visual Performance
       Model for Multicore Architectures." (Theoretical basis)
    """

    requires = ("workload", "fleet")
    produces = PerformanceProfile

    def solve(
        self, model: Workload, fleet: Fleet, precision: str = "fp16", efficiency: float = 0.5,
        batch_size: Optional[int] = None, seq_len: int = 2048,
    ) -> PerformanceProfile:
        """Solve for the fleet-scale performance bound (network roofline).

        Models one data-parallel training step as two independent limits. It times
        compute and gradient synchronization and takes the slower as the
        binding latency (ideal overlap is assumed, so this is a lower-bound
        model). The conventions used:

        - communication intensity ``CI = training_ops / sync_bytes``
          [FLOP/byte], with ``training_ops = 6 * P`` FLOPs per token
          (Kaplan/Chinchilla forward+backward convention) over the global
          batch and ``sync_bytes = 2 * (N-1)/N * P * bytes_per_param``, the
          bytes each of N ranks sends in a ring AllReduce;
        - network ridge ``= fleet_peak_FLOPS / port_BW`` [FLOP/byte], where
          ``port_BW`` is one accelerator's fabric bandwidth after
          oversubscription. At ``efficiency = 1`` the fleet is compute-bound
          above this CI.

        Parameters
        ----------
        model : Workload
            Workload with a parameter count (required).
        fleet : Fleet
            The cluster; supplies total accelerators, per-accelerator FLOPS,
            and fabric bandwidth / oversubscription ratio.
        precision : str
            The format sets bytes per parameter. The device may supply a fallback compute rate.
        efficiency : float
            Software efficiency factor in (0, 1] applied to fleet peak FLOPS.
        batch_size : int, optional
            Sequences per step across the fleet; None uses one per accelerator.
        seq_len : int
            Tokens per sequence (default 2048, as in DistributedModel).

        Returns
        -------
        PerformanceProfile
            ``latency_compute`` holds the compute ceiling, ``latency_memory``
            the network ceiling (both in ms); ``throughput`` counts sequences
            per second across the fleet; ``bottleneck`` is 'Network' or 'Compute';
            ``arithmetic_intensity`` carries CI. This timing model
            leaves energy unavailable (NaN joules in Python, null in JSON).

        Notes
        -----
        Equation: T = max(``6P*B*S`` / (eta * fleet_peak), ``2(N-1)/N * P*b`` / port_BW),
        where P is parameter count, B sequences per step, S tokens per sequence,
        N accelerators, and b bytes per gradient element. The reported ridge
        uses fleet peak without eta.

        Assumptions: a dense token model, uniform data-parallel replicas, a flat
        ring over the fabric, and ideal overlap between the two ceilings.
        Excludes: faster links inside a node, ring startup latency, optimizer state,
        capacity checks, and pipeline bubbles. ``feasible=True`` does not check
        whether training state fits; the stored footprint is sync traffic.

        References
        ----------
        Williams, Waterman, and Patterson (2009), "Roofline."
        https://doi.org/10.1145/1498765.1498785 (bibliography key: williams2009).
        Derivation: replace memory traffic and its rate by gradient traffic and
        per-accelerator fabric bandwidth; ring traffic follows Patarasuk and Yuan (2009).

        Examples
        --------
        >>> from mlsysim import Models, Systems
        >>> from mlsysim.solvers import NetworkRooflineModel
        >>> r = NetworkRooflineModel().solve(
        ...     Models.Language.Llama3_8B, Systems.Clusters.Research_256)
        >>> bool(r.latency >= r.latency_compute and r.latency >= r.latency_memory)
        True
        """
        from ...core._validation import validate_range

        validate_range(efficiency, 1e-9, 1.0, "efficiency")
        if model.parameters is None:
            raise ValueError("NetworkRooflineModel requires a workload with a parameter count.")

        # 1. Supply: fleet compute, and the fabric bandwidth of one accelerator
        n_devices = fleet.total_accelerators
        total_flops = (fleet.node.accelerator.peak_for_precision(precision) * n_devices).to("TFLOPs/s")
        port_bw = (fleet.fabric.bandwidth / fleet.fabric.oversubscription_ratio).to("GB/s")

        # 2. Demand: 6P FLOPs per token over the global batch, and the bytes each
        # rank moves in a ring AllReduce of its gradients (zero on one device).
        if batch_size is None:
            batch_size = n_devices
        validate_count(batch_size, "batch_size")
        validate_count(seq_len, "seq_len")
        precision, prec_bytes = resolve_precision(precision)
        n_params = model.parameters.to(ureg.count).magnitude
        training_ops = 6 * n_params * batch_size * seq_len * ureg.flop
        # Each rank sends (N-1)/N of the gradient to sum the pieces and
        # the same amount again to distribute the sums.
        sync_bytes = 2 * (n_devices - 1) / n_devices * n_params * prec_bytes.to(ureg.byte)
        ci_value = training_ops.magnitude / sync_bytes.magnitude if n_devices > 1 else math.inf
        ci = Q_(ci_value, "flop/byte")
        network_ridge = (total_flops / port_bw.to("byte/s")).to("flop/byte")

        # 3. Compute and network are independent ceilings; the slower one binds.
        effective_flops = total_flops * efficiency
        compute_time = (training_ops / effective_flops).to("ms")
        network_time = (sync_bytes / port_bw).to("ms")
        is_network_bound = network_time > compute_time
        latency = max(compute_time.to("ms").magnitude, network_time.to("ms").magnitude) * ureg.ms

        # MFU follows from the binding ceiling: useful FLOPs delivered per step
        # over fleet peak. This model counts only model FLOPs (no recomputation
        # is modeled), so HFU equals MFU by definition (PaLM App. B).
        achieved_rate = (training_ops / latency.to("s")).to(total_flops.units)
        mfu = min((achieved_rate / total_flops).to_base_units().magnitude, 1.0)
        hfu = mfu
        throughput = (batch_size / latency.to("s")).to("1/s")

        return PerformanceProfile(
            latency=latency,
            latency_compute=compute_time,
            latency_memory=network_time,
            latency_overhead=Q_("0 ms"),
            throughput=throughput,
            bottleneck="Network" if is_network_bound else "Compute",
            arithmetic_intensity=ci,
            # This network bound models no power or energy.
            energy=Q_(float("nan"), "joule"),
            memory_footprint=sync_bytes,
            peak_flops_actual=effective_flops,
            peak_bw_actual=port_bw,
            mfu=mfu,
            hfu=hfu,
            feasible=True,
            constraint_trace=[
                f"Network Roofline: CI {ci:~P} vs ridge {network_ridge:~P}; "
                f"binding ceiling is {'network' if is_network_bound else 'compute'}."
            ],
        )


class EfficiencyModel(ForwardModel):
    """The fraction of peak arithmetic a kernel can sustain.

    **The question.** Can memory feed the arithmetic units as fast as software can use them?

    Count operations per byte and multiply by memory bandwidth. Divide by peak arithmetic
    rate and cap the result at the supplied compute efficiency. The reported occupancy loss
    comes from that input. The solver never counts busy processors.

    **A worked case.** For Llama 3.1 8B attention on an H100 at default sequence length, the
    estimate rises from 10.2% to 50.0% with FlashAttention. Keeping scores on chip avoids
    writing and rereading a growing square array. The estimate ignores extra reads when tiles
    do not fit.

    Literature Source:

    1. Chowdhery et al. (2022), "PaLM: Scaling Language Modeling with Pathways."
       (First systematic MFU reporting for large Transformers.)
    2. Dao et al. (2022), "FlashAttention: Fast and Memory-Efficient Exact
       Attention with IO-Awareness." (FlashAttention MFU improvement.)
    """

    requires = ("workload", "hardware")
    produces = EfficiencyResult

    def solve(
        self,
        model: Workload,
        hardware: HardwareNode,
        workload_type: str = "ffn",
        use_flash_attention: bool = False,
        precision: str = "fp16",
        efficiency: float = 0.5,
        seq_len: int = 2048,
        batch_size: int = 1,
    ) -> EfficiencyResult:
        """Estimate achievable MFU and FLOPS from kernel IO-complexity and Roofline bounds.

        Parameters
        ----------
        model : Workload
            Workload supplying hidden geometry or lowered graph work/bytes.
        hardware : HardwareNode
            Target accelerator supplying precision peak FLOP/s and HBM bandwidth.
        workload_type : str, default: 'ffn'
            Dominant kernel family: ``'attention'``, ``'ffn'``, or ``'conv'``.
        use_flash_attention : bool, default: False
            Tile attention in SRAM so HBM traffic avoids ``O(S^2)`` score/softmax
            materialization (applies when ``workload_type == 'attention'``).
        precision : str, default: 'fp16'
            The format sets element width. A fallback peak does not establish hardware support.
        efficiency : float, default: 0.5
            Fraction of peak arithmetic throughput attainable with ample bandwidth, in ``[0, 1]``.
        seq_len : int, default: 2048
            Positive sequence length ``S`` for attention and FFN kernel intensity.
        batch_size : int, default: 1
            Positive batch size ``B`` scaling token count or image batch reuse.

        Returns
        -------
        EfficiencyResult
            MFU, achievable FLOP/s and peak FLOP/s. The assumed compute ceiling accounts for
            ``occupancy_loss``. Any further shortfall goes to ``memory_stall``. Neither term
            measures idle cycles.

        Notes
        -----
        Equation: with ``eta_comp = efficiency`` and peak ridge
        point ``I_peak = F_peak / BW_HBM``, ``mfu = min(eta_comp, I_kernel / I_peak)``,
        ``occupancy_loss = 1 - eta_comp``, and ``memory_stall = eta_comp - mfu``.
        Kernel arithmetic intensity ``I_kernel`` at byte width ``b`` is:
        unfused causal attention ``S^2 * (d_qk + d_v) / ((2 * S * (d_qk + d_v) + 4 * S^2) * b)``;
        FlashAttention ``2 * S^2 * d_h / (4 * S * d_h * b) = S / (2 * b)``;
        two-projection ``H x 4H`` FFN over ``T = B * S`` tokens
        ``16 * T * H^2 / ((8 * H^2 + 4 * T * H) * b)``;
        convolution/generic ``(B * F_sample) / (W + B * A_sample)``.

        Assumptions: HBM bandwidth is evaluated at peak device rate. FlashAttention transfers
        queries, keys, values and outputs once each at a common width, so the width cancels.
        Unfused attention writes and rereads both scores and probabilities. The FFN counts a
        multiply and an add per weight per token in each projection. Its activation allowance
        counts a hidden-width input and output per projection and omits traffic for the expanded
        intermediate. ``eta_comp`` caps compute throughput. Missing hidden width defaults to 4096.
        Missing head width uses integer division of hidden width by head count.

        Excludes: SRAM tile-size capacity spills for huge head dimensions,
        kernel launch latency, and multi-device communication.

        References
        ----------
        Williams, Waterman, and Patterson (2009), "Roofline: An Insightful
        Visual Performance Model for Multicore Architectures."
        https://doi.org/10.1145/1498765.1498785 (bibliography key: williams2009).
        Dao et al. (2022), "FlashAttention: Fast and Memory-Efficient Exact
        Attention with IO-Awareness."
        https://arxiv.org/abs/2205.14135 (bibliography key: dao2022).

        Examples
        --------
        >>> from mlsysim import Hardware, Models
        >>> from mlsysim.solvers import EfficiencyModel
        >>> r = EfficiencyModel().solve(Models.Language.Llama3_8B, Hardware.Cloud.H100)
        >>> bool(0 <= r.mfu <= 1 and r.achievable_flops <= r.peak_flops)
        True
        """
        from ...core._validation import validate_at_least

        validate_at_least(seq_len, 1, "seq_len")
        validate_at_least(batch_size, 1, "batch_size")
        precision_key, bpp_qty = resolve_precision(precision)
        bpp = bpp_qty.to("byte").magnitude

        peak_flops = hardware.peak_for_precision(precision_key)
        bw_bytes_s = hardware.memory.bandwidth.to("byte/second").magnitude
        peak_flops_s = peak_flops.to("flop/second").magnitude

        validate_range(efficiency, 0.0, 1.0, "efficiency")
        eta_comp = float(efficiency)

        h_dim = getattr(model, "hidden_dim", None) or 4096
        n_heads = getattr(model, "heads", None) or 32
        d_head = getattr(model, "head_dim", None) or (h_dim // n_heads)

        if workload_type not in ("attention", "ffn", "conv"):
            raise ValueError(f"workload_type must be 'attention', 'ffn' or 'conv', got {workload_type!r}.")
        if workload_type == "attention":
            if use_flash_attention:
                # Dao et al. (2022): single HBM pass over Q, K, V, O (4 * S * d_h * b)
                # for causal self-attention FLOPs (2 * S^2 * d_h).
                kernel_intensity = seq_len / (2.0 * bpp)
            else:
                # Standard unfused attention materializes S x S score and softmax
                # matrices in HBM: (2 * S * (d_qk + d_v) + 4 * S^2) * b bytes per head.
                key_width = getattr(model, "qk_head_dim", None) or d_head
                projected_width = key_width + d_head
                flops_head = (seq_len ** 2) * projected_width
                bytes_head = (2.0 * seq_len * projected_width + 4.0 * (seq_len ** 2)) * bpp
                kernel_intensity = flops_head / bytes_head
        elif workload_type == "ffn":
            tokens = float(batch_size * seq_len)
            flops_ffn = 16.0 * tokens * (h_dim ** 2)
            bytes_ffn = (8.0 * (h_dim ** 2) + 4.0 * tokens * h_dim) * bpp
            kernel_intensity = flops_ffn / bytes_ffn
        else:
            graph = model.lower(bpp_qty)
            act_bytes = model.activation_traffic_bytes(bpp_qty) * batch_size
            total_bytes = (graph.weight_bytes * graph.weight_passes + act_bytes).to("byte").magnitude
            total_flops = (graph.total_ops * batch_size).to("flop").magnitude
            kernel_intensity = (total_flops / total_bytes) if total_bytes > 0 else 0.0

        if peak_flops_s > 0 and bw_bytes_s > 0:
            peak_ridge = peak_flops_s / bw_bytes_s
            eta = min(eta_comp, kernel_intensity / peak_ridge)
        else:
            eta = 0.0
        eta = max(0.0, min(eta, 1.0))

        achievable_flops = peak_flops * eta
        occupancy_loss = 1.0 - eta_comp
        memory_stall = max(0.0, eta_comp - eta)

        return EfficiencyResult(
            mfu=eta,
            achievable_flops=achievable_flops,
            peak_flops=peak_flops,
            workload_type=workload_type,
            use_flash_attention=use_flash_attention,
            overhead_breakdown={
                "occupancy_loss": occupancy_loss,
                "memory_stall": memory_stall,
            },
        )


class SensitivitySolver(BaseSolver):
    """How much latency changes when each hardware resource changes on its own.

    **The question.** Which upgrade makes the largest difference for this workload?

    Run the same step on separate copies of the device. Change arithmetic rate, memory
    bandwidth or capacity and report the time change as a fraction of the original time. A
    negative value means the step finished sooner.

    The largest absolute change wins for a feasible workload unless all changes vanish. If
    the workload spills out of memory, capacity takes priority. Small upgrades may all look
    useless until the workload fits. A larger change can cross that boundary and give a
    different ranking.

    Literature Source:

    1. Williams et al. (2009), "Roofline: An Insightful Visual Performance
       Model for Multicore Architectures."
    2. Ofenbeck et al. (2014), "Applying the Roofline Model."
    """

    requires = ("workload", "hardware")
    produces = SensitivityResult

    def solve(
        self,
        model: Workload,
        hardware: HardwareNode,
        precision: str = "fp16",
        perturbation_pct: float = 10.0,
        efficiency: float = 0.5,
    ) -> SensitivityResult:
        """Solve for parameter sensitivities and identify the binding constraint.

        Numerically perturbs each hardware parameter (peak FLOPS, memory
        bandwidth, memory capacity) by ``perturbation_pct`` and re-solves the
        single-node Roofline. Each sensitivity is the normalized latency
        response ``(T_perturbed - T_base) / T_base`` (dimensionless; negative
        means the upgrade helps). The binding constraint is the parameter with
        the largest absolute sensitivity. If no perturbation changes a feasible baseline,
        the result reports ``none``.

        Parameters
        ----------
        model : Workload
            The workload to analyze.
        hardware : HardwareNode
            The baseline hardware configuration.
        precision : str
            Numerical precision used for both baseline and perturbed solves.
        perturbation_pct : float
            Finite percentage change above -100. A negative change reduces the
            resource, zero keeps it fixed, and the default increases it by 10%.
        efficiency : float
            Software efficiency factor in (0, 1].

        Returns
        -------
        SensitivityResult
            Per-parameter sensitivities, the binding constraint name, the
            baseline latency, and ``feasible``. If the baseline does not fit
            in memory, ``feasible`` is False, ``binding_constraint`` is
            ``"memory_capacity"``, and ``constraint_trace`` carries the Memory
            Wall failure. Capacity takes priority because the workload spills. More capacity can
            reduce the spill, and faster memory can shorten the resident reads.

        See Also
        --------
        mlsysim.engine.engine.Engine.solve : Baseline and perturbed evaluator.

        Notes
        -----
        Equation: response_j = ``(T(x_j*(1+p/100)) - T(x)) / T(x)``, where p is
        ``perturbation_pct``. The reported response is a finite fractional
        change, not a derivative divided by the perturbation size.

        Assumptions: each hardware field changes alone; all other inputs and
        the generic engine's assumptions remain fixed. Use positive p for an
        upgrade experiment. Capacity-infeasible baselines are labeled separately.
        Excludes: coupled hardware costs, changes in kernel efficiency, and
        uncertainty intervals. Near a regime boundary the finite step matters.

        References
        ----------
        Derivation: compute a finite difference in latency and normalize by the
        baseline; rank the absolute responses of compute, bandwidth, and capacity.

        Examples
        --------
        >>> from mlsysim import Hardware, Models
        >>> from mlsysim.solvers import SensitivitySolver
        >>> r = SensitivitySolver().solve(Models.Language.Llama3_8B, Hardware.Cloud.H100)
        >>> sorted(r.sensitivities)
        ['memory_bandwidth', 'memory_capacity', 'peak_flops']
        """
        if (isinstance(perturbation_pct, bool) or not isinstance(perturbation_pct, Real)
                or not math.isfinite(perturbation_pct) or perturbation_pct <= -100):
            raise ValueError("perturbation_pct must be a finite number greater than -100")
        baseline = Engine.solve(model, hardware, precision=precision, efficiency=efficiency)
        t_base = baseline.latency.to("ms").magnitude
        factor = 1.0 + perturbation_pct / 100.0
        sensitivities = {}

        # Give each trial its own copy of the shared hardware description.
        hw_flops = hardware.model_copy(
            update={
                "compute": hardware.compute.model_copy(
                    update={
                        "peak_flops": hardware.compute.peak_flops * factor,
                        "precision_flops": {k: v * factor for k, v in hardware.compute.precision_flops.items()},
                    }
                )
            }
        )
        t_flops = Engine.solve(model, hw_flops, precision=precision, efficiency=efficiency).latency.to("ms").magnitude
        sensitivities["peak_flops"] = (t_flops - t_base) / t_base if t_base > 0 else 0.0

        # The forward model selects a memory tier from the working set. Vary
        # the rates together so the same tier is exercised at both settings.
        rates = {
            field: value * factor
            for field in ("bandwidth", "sram_bandwidth", "flash_bandwidth")
            if (value := getattr(hardware.memory, field)) is not None
        }
        hw_bw = hardware.model_copy(update={"memory": hardware.memory.model_copy(update=rates)})
        t_bw = Engine.solve(model, hw_bw, precision=precision, efficiency=efficiency).latency.to("ms").magnitude
        sensitivities["memory_bandwidth"] = (t_bw - t_base) / t_base if t_base > 0 else 0.0

        hw_mem = hardware.model_copy(
            update={"memory": hardware.memory.model_copy(update={"capacity": hardware.memory.capacity * factor})}
        )
        t_mem = Engine.solve(model, hw_mem, precision=precision, efficiency=efficiency).latency.to("ms").magnitude
        sensitivities["memory_capacity"] = (t_mem - t_base) / t_base if t_base > 0 else 0.0

        if baseline.feasible and not any(sensitivities.values()):
            binding = "none"
            trace = ["Sensitivity: no latency change at the selected perturbation."]
        elif baseline.feasible:
            # The binding constraint is the parameter whose upgrade moves latency
            # most (abs() because improvements show up as negative sensitivities).
            binding = max(sensitivities, key=lambda k: abs(sensitivities[k]))
            trace = [
                f"Sensitivity: {binding} is binding "
                f"({sensitivities[binding]:+.4f} latency change for a {perturbation_pct:+g}% resource change)."
            ]
        else:
            # Offload can hide local speed changes until the model fits.
            binding = "memory_capacity"
            trace = list(baseline.constraint_trace or []) + [
                "Sensitivity: infeasible baseline. The model does not fit in memory, so "
                "memory_capacity is binding and the perturbation sensitivities are not a "
                "ranking of hardware levers until the configuration fits."
            ]

        return SensitivityResult(
            constraint_trace=trace,
            feasible=baseline.feasible,
            sensitivities=sensitivities,
            binding_constraint=binding,
            baseline_latency=baseline.latency,
            perturbation_pct=perturbation_pct,
        )


class SynthesisSolver(BaseSolver):
    """Minimum weight storage, bandwidth and peak arithmetic rate for a deadline.

    **The question.** What must a device deliver even if reads and arithmetic overlap
    perfectly?

    Give each task the entire deadline. Divide the weight bytes by that time for bandwidth
    and the operation count by that time for useful arithmetic rate. Divide again by compute
    efficiency to get the required peak rate.

    These are lower bounds. A part with just enough storage for weights may have nowhere to
    put intermediate results. Launch time also leaves less time for useful work.

    Literature Source:

    1. Williams et al. (2009), "Roofline: An Insightful Visual Performance
       Model for Multicore Architectures."
    2. Jouppi et al. (2017), "In-Datacenter Performance Analysis of a TPU."
    """

    requires = ("workload", "target_latency")
    produces = SynthesisResult

    def solve(
        self, model: Workload, target_latency: Quantity, precision: str = "fp16", efficiency: float = 0.5
    ) -> SynthesisResult:
        """Synthesize minimum hardware requirements from a latency SLA.

        A single pass reads each weight once. Divide the bytes by the deadline
        for bandwidth and the operations by the deadline and efficiency for peak
        compute rate. Their ratio in operations per byte describes the balance
        between compute and memory on a device that just meets both requirements.

        Parameters
        ----------
        model : Workload
            The workload to serve; sets weight bytes and operation count.
        target_latency : Quantity
            The SLA latency target (any time unit; converted to seconds).
        precision : str
            Numerical precision; sets bytes per parameter.
        efficiency : float
            Expected software efficiency in (0, 1]; lower values inflate the
            required FLOPS to compensate.

        Returns
        -------
        SynthesisResult
            Required bandwidth, FLOPS, memory capacity, and the
            compute:memory balance ratio.

        Notes
        -----
        Equation: BW_required = weight_bytes / T; peak_required = F / ``(T*eta)``.
        Required capacity is weight storage alone and the reported balance is
        peak_required / BW_required.

        Assumptions: positive target time and efficiency in (0, 1], batch one,
        one full weight read, and the workload's lowered forward operation count.
        Excludes: activations, KV cache, dispatch overhead, and communication.
        These are screening requirements, not a sufficient deployment specification.

        References
        ----------
        Williams, Waterman, and Patterson (2009), "Roofline."
        https://doi.org/10.1145/1498765.1498785 (bibliography key: williams2009).
        Derivation: solve each resource-time inequality for its required rate.

        Examples
        --------
        >>> from mlsysim import Models, Q_
        >>> from mlsysim.solvers import SynthesisSolver
        >>> r = SynthesisSolver().solve(Models.Language.Llama3_8B, Q_("50 ms"))
        >>> bool(r.required_bw.m_as("GB/s") > 0 and r.required_memory.m_as("GB") > 0)
        True
        """
        validate_positive(target_latency.to("second"), "target_latency")
        validate_positive(efficiency, "efficiency")
        validate_range(efficiency, 0.0, 1.0, "efficiency")
        precision, bpp = resolve_precision(precision)
        weight_bytes = model.size_in_bytes(bpp)
        graph = model.lower(bpp)
        total_ops = graph.total_ops
        t_target = target_latency.to("s")

        required_bw = (weight_bytes / t_target).to("GB/s")
        required_flops = (total_ops / (t_target * efficiency)).to("TFLOP/s")
        required_memory = weight_bytes.to("GB")
        compute_memory_ratio = (required_flops / required_bw).to("flop/byte")

        return SynthesisResult(
            required_bw=required_bw,
            required_flops=required_flops,
            required_memory=required_memory,
            compute_memory_ratio=compute_memory_ratio,
            target_latency=target_latency,
            model_size=weight_bytes.to("GB"),
            total_ops=total_ops,
        )


class DecodeBoundModel(ForwardModel):
    """Arithmetic and weight read times for the next token in each request.

    **The question.** Does the batch spend longer reading weights or doing arithmetic?

    Every request adds work but the batch reads the weights together. Split both evenly
    across devices. For a mixture of experts only active parameters contribute arithmetic,
    yet the estimate reads every resident expert.

    **A worked case.** Llama 3.1 8B on an H100 at default batch size takes 0.016 ms for
    arithmetic and 4.79 ms to read weights. Faster arithmetic alone saves no time under
    perfect overlap. Long prompts add cache reads and splitting across devices adds
    communication. Neither appears here.

    Literature Source:

    1. Williams, Waterman, and Patterson (2009), "Roofline."
    2. Kaplan et al. (2020), the 2P forward-FLOP rule.
    """

    requires = ("workload", "hardware")
    produces = DecodeBoundResult

    def solve(
        self,
        model: Workload,
        hardware: HardwareNode,
        precision: str = "fp16",
        batch_size: int = 1,
        peak_flops: Quantity = None,
        tp_size: int = 1,
    ) -> DecodeBoundResult:
        """Compute a weight-only decode Roofline bound per tensor-parallel shard.

        Parameters
        ----------
        model : Workload
            Model supplying parameter count and weight storage.
        hardware : HardwareNode
            Device supplying peak FLOP/s and memory bandwidth in bytes/s.
        precision : str, optional
            Weight storage format and hardware compute precision. Defaults to FP16.
        batch_size : int, optional
            Positive requests decoded together; default one.
        peak_flops : Quantity, optional
            Positive compute-rate override for mixed-precision execution. By
            default the solver selects the device rate for the requested format,
            falling back to the generic peak when that rate is unavailable.
        tp_size : int, optional
            Positive count of ideal equal weight/work shards; default one.

        Returns
        -------
        DecodeBoundResult
            Compute and memory times, weight bytes, work in FLOPs, intensity
            in FLOP/byte, attainable FLOP/s, and the binding resource. No
            residency or deployment-feasibility check is performed. ``bound_ratio`` divides read
            time by compute time. ``memory_share`` divides read time by their sum, as if the work
            ran in sequence.

        See Also
        --------
        mlsysim.physics.performance.calc_bottleneck : Compare resource times.
        mlsysim.physics.transformer.calc_transformer_decode_flops : Linear work.

        Notes
        -----
        Equation: F = ``2 * P_active * B / TP``, W = ``P_total * b / TP``;
        T_compute = F/peak and T_memory = W/BW. Attainable rate is
        min(peak, ``BW * F / W``).

        Assumptions: equal sharding, one full resident weight read shared across
        the batch, full use of supplied peak rates, and active-parameter forward
        work. A routed MoE implementation can skip unselected experts and
        achieve a shorter memory time than this full-shard estimate.
        Excludes: KV-cache reads, attention over context, communication,
        activations, runtime overhead, and memory-capacity checks.

        References
        ----------
        Williams, Waterman, and Patterson (2009), "Roofline."
        https://doi.org/10.1145/1498765.1498785 (bibliography key: williams2009).
        Kaplan et al. (2020), "Scaling Laws for Neural Language Models."
        https://arxiv.org/abs/2001.08361 (bibliography key: kaplan2020scaling).

        Examples
        --------
        >>> from mlsysim import Hardware, Models
        >>> from mlsysim.solvers import DecodeBoundModel
        >>> r = DecodeBoundModel().solve(Models.Language.Llama3_8B, Hardware.Cloud.H100)
        >>> bool(r.memory_time.m_as("ms") > 0 and r.compute_time.m_as("ms") > 0)
        True
        """
        from ..results import DecodeBoundResult
        from ...physics.performance import calc_bottleneck
        from ...physics.transformer import calc_transformer_decode_flops

        # A state-space model also emits one token per step, so only its work count needs no check.
        if not isinstance(model, SSMWorkload):
            validate_decoder(model)
        validate_count(batch_size, "batch_size")
        validate_count(tp_size, "tp_size")
        precision, _ = resolve_precision(precision)
        # tp_size: each device holds a 1/tp_size resident weight
        # shard while arithmetic executes effective_compute_parameters (active MoE params).
        weights = model.size_in_bytes(precision) / tp_size
        flops = calc_transformer_decode_flops(model.effective_compute_parameters) * batch_size / tp_size
        peak = peak_flops if peak_flops is not None else hardware.peak_for_precision(precision)
        bw = hardware.memory.bandwidth
        b = calc_bottleneck(flops, weights, peak, bw)
        compute_time = Q_(b["compute_ms"], "millisecond")
        memory_time = Q_(b["memory_ms"], "millisecond")
        intensity = (flops / weights).to("flop/byte")
        attainable = min(peak.to("flop/second"), (bw * intensity).to("flop/second"))
        return DecodeBoundResult(
            weight_bytes=weights,
            flops_per_step=flops,
            compute_time=compute_time,
            memory_time=memory_time,
            memory_share=(memory_time / (memory_time + compute_time)).to("").magnitude,
            bound_ratio=(memory_time / compute_time).to("").magnitude,
            intensity=intensity,
            attainable_flops=attainable,
            peak_fraction=(attainable / peak).to("").magnitude,
            bottleneck=b["bottleneck"],
        )



from ...physics.performance import calc_amdahls_speedup  # noqa: E402


class IronLawModel(ForwardModel):
    """Step time before and after an upgrade with sequential or overlapping work.

    **The question.** Can a faster memory system save time if arithmetic already takes
    longer?

    When reads finish before arithmetic starts, add both times. When reads run alongside
    arithmetic, take the longer time. Divide each term by its own speedup before repeating
    the comparison. Overhead remains in both totals.

    Faster reads save their full time reduction in the sequential case. They save nothing if
    arithmetic already hides them. Partial overlap requires a schedule.
    """

    requires = ("memory_time", "compute_time", "overhead")
    produces = IronLawResult

    def solve(
        self,
        memory_time: Quantity,
        compute_time: Quantity,
        overhead: Quantity,
        memory_speedup: float = 1.0,
        compute_speedup: float = 1.0,
    ) -> IronLawResult:
        """Compare sequential and ideally overlapped memory and compute times.

        Parameters
        ----------
        memory_time : Quantity
            Nonnegative memory-transfer duration, convertible to overhead's unit.
        compute_time : Quantity
            Nonnegative compute duration, convertible to overhead's unit.
        overhead : Quantity
            Nonnegative fixed time unaffected by either upgrade; total must be positive.
        memory_speedup : float, optional
            Positive divisor of memory time; default one leaves it unchanged.
        compute_speedup : float, optional
            Positive divisor of compute time; default one leaves it unchanged.

        Returns
        -------
        IronLawResult
            Original and upgraded times in overhead's units and the dimensionless
            sequential-time reduction. For comparison, ``naive_upgraded_time`` divides the entire
            serial time by the product of both speedups. That gives each upgrade credit for
            unrelated work, even the unchanged overhead. The solver skips capacity checks.

        Notes
        -----
        Equation: T_serial = M+C+O; T_overlap = max(M,C)+O. Upgrade terms are
        M/s_memory and C/s_compute while O remains fixed.

        Assumptions: distinct memory, compute, and overhead components; either
        serial execution or complete overlap between memory and compute.
        Excludes: partial overlap schedules, resource contention, and workload changes.

        References
        ----------
        Derivation: add disjoint durations for serial execution and take the
        longer duration for simultaneous memory/compute execution.

        Examples
        --------
        >>> from mlsysim import Q_
        >>> from mlsysim.solvers import IronLawModel
        >>> r = IronLawModel().solve(Q_("2 ms"), Q_("3 ms"), Q_("1 ms"), memory_speedup=2)
        >>> bool(r.upgraded_sequential_time < r.sequential_time)
        True
        """
        unit = overhead.units
        m, c, o = memory_time.to(unit), compute_time.to(unit), overhead.to(unit)
        m2, c2 = m / memory_speedup, c / compute_speedup
        seq, seq2 = m + c + o, m2 + c2 + o
        return IronLawResult(
            memory_time=m,
            compute_time=c,
            overhead=o,
            sequential_time=seq,
            overlapped_time=max(m, c) + o,
            upgraded_memory_time=m2,
            upgraded_compute_time=c2,
            upgraded_sequential_time=seq2,
            upgraded_overlapped_time=max(m2, c2) + o,
            naive_upgraded_time=seq / (memory_speedup * compute_speedup),
            sequential_reduction=(1 - seq2 / seq).to("").magnitude,
        )


class AmdahlModel(ForwardModel):
    """End-to-end speedup and its limit when a single stage runs faster.

    **The question.** How much of a faster stage will the user notice?

    Set aside the time spent elsewhere. Divide the chosen stage's time by its speedup and add
    the untouched time back. Even an instantaneous stage leaves that remainder, which sets
    the speedup limit.

    This assumes the request visits each stage in sequence. Overlapping stages may hide some
    of the saving.
    """

    requires = ("stages", "stage", "speedup")
    produces = AmdahlResult

    def solve(self, stages: dict, stage: str, speedup: float) -> AmdahlResult:
        """Evaluate the end-to-end effect of accelerating one sequential stage.

        Parameters
        ----------
        stages : dict
            Stage names mapped to nonnegative time quantities in compatible units.
            Total and untouched time must both be positive for the reported bound.
        stage : str
            Existing key identifying the stage to accelerate.
        speedup : float
            Positive stage speedup; positive infinity represents its zero-time limit.

        Returns
        -------
        AmdahlResult
            Original and upgraded times in the selected stage's units, fractional
            reductions, overall speedup, and the untouched-time speedup ceiling.

        See Also
        --------
        mlsysim.physics.performance.calc_amdahls_speedup : Fractional form.

        Notes
        -----
        Equation: T_new = T_other + T_stage/s; speedup_total = T_total/T_new.
        With p = T_stage/T_total, this is 1/(1-p+p/s).

        Assumptions: sequential stages and only the named stage changes.
        Excludes: stage overlap, workload growth, and acceleration overhead.

        References
        ----------
        Derivation: partition total duration into the accelerated stage and
        untouched stages, divide only the former by its speedup, and sum.

        Examples
        --------
        >>> from mlsysim import Q_
        >>> from mlsysim.solvers import AmdahlModel
        >>> r = AmdahlModel().solve({"compute": Q_("3 ms"), "io": Q_("1 ms")}, "compute", 2)
        >>> bool(r.upgraded_total_time < r.total_time and r.overall_speedup < r.speedup_bound)
        True
        """
        unit = stages[stage].units
        total = sum((t.to(unit) for t in stages.values()), Q_(0, unit))
        part = stages[stage].to(unit)
        rest = total - part
        p = (part / total).to("").magnitude
        overall = calc_amdahls_speedup(p, speedup)
        return AmdahlResult(
            total_time=total,
            stage_time=part,
            upgraded_stage_time=part / speedup,
            upgraded_total_time=rest + part / speedup,
            untouched_time=rest,
            stage_fraction=p,
            overall_speedup=overall,
            end_to_end_reduction=1 - 1 / overall,
            stage_reduction=1 - 1 / speedup,
            speedup_bound=(total / rest).to("").magnitude,
        )


__all__ = [
    "SingleNodeModel",
    "NetworkRooflineModel",
    "EfficiencyModel",
    "SensitivitySolver",
    "SynthesisSolver",
    "DecodeBoundModel",
    "IronLawModel",
    "AmdahlModel",
]
