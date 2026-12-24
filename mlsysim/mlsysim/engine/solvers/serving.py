"""LLM serving, batching, tail-latency, and inference-scaling solvers.

Domain implementations behind ``mlsysim.solvers`` (the public import
path, derived from ``engine.solvers.__init__``); kept per-domain so the logic stays reviewable.
"""

from __future__ import annotations

import math
from numbers import Integral
from typing import Optional

from ..results import (
    ServingResult,
    ServingCapacityResult,
    ContinuousBatchingResult,
    WeightStreamingResult,
    TailLatencyResult,
    InferenceScalingResult,
    BatchingOptimizerResult,
)
from ...core.units import ureg, Q_, resolve_precision
from .. import calibration as cal
from ...core.types import Quantity
from ...models.types import TransformerWorkload
from ...physics.transformer import calc_transformer_decode_flops
from ...physics.serving import calc_speculative_expected_tokens
from ...physics.memory import _storage_bytes
from ...hardware.types import HardwareNode
from .base import BaseOptimizer, ForwardModel
from ._decode import decode_step as _decode_step
from ...core._validation import (
    validate_count,
    validate_nonnegative,
    validate_positive,
    validate_range,
)


def _request_latency(ttft: Quantity, itl: Quantity, output_tokens: int) -> Quantity:
    """Return elapsed request time at a fixed inter-token latency.

    TTFT includes the first output. A one-token response ends at TTFT. The
    zero-output reasoning case charges prefill alone.
    """
    return ttft + max(0, output_tokens - 1) * itl


def _prefill_time(
    model: TransformerWorkload,
    hardware: HardwareNode,
    *,
    weights: Quantity,
    precision: str,
    efficiency: float,
    seq_len: int,
    batch_size: int,
    causal: bool,
    cached_prefix_len: int = 0,
    chunk_size: Optional[int] = None,
) -> tuple[Quantity, Quantity]:
    """Sum serial chunk times and return the longest chunk for the stall estimate."""
    peak = hardware.peak_for_precision(precision)
    validate_positive(peak, "prefill peak FLOP/s")
    validate_positive(hardware.memory.bandwidth, "prefill memory bandwidth")
    active = model.effective_compute_parameters
    # Across tokens, an MoE may use more distinct experts than a single token.
    # Its active share of the resident bytes is a lower bound under uniform storage.
    if active < model.parameters:
        weights = weights * (active / model.parameters).m_as("")
    weight_read = (weights / hardware.memory.bandwidth).to("ms")
    new_tokens = seq_len - cached_prefix_len
    chunk_size = new_tokens if chunk_size is None else chunk_size
    total = Q_(0, "ms")
    longest = Q_(0, "ms")
    offset = cached_prefix_len
    while offset < seq_len:
        queries = min(chunk_size, seq_len - offset)
        keys = offset + queries / 2 if causal else seq_len
        linear = calc_transformer_decode_flops(active, queries) * batch_size
        attention = model.attention_matmul_flops(queries, keys, batch_size)
        compute = ((linear + attention) / (peak * efficiency)).to("ms")
        duration = max(compute, weight_read) + hardware.dispatch_tax
        total += duration
        longest = max(longest, duration)
        offset += queries
    return total, longest


class ServingModel(ForwardModel):
    """
    Analyzes the two-phase LLM serving lifecycle: Pre-fill vs. Decoding.

    LLM inference is not a single mathematical operation; it is a stateful
    process with two phases. Prefill compares compute time with the time to
    read active weights. Decode additionally accounts for KV-cache reads.

    Literature Source:
    1. Pope et al. (2023), "Efficiently Scaling Transformer Inference."
    2. Agrawal et al. (2024), "Sarathi-Serve" (chunked prefill scheduling).
    3. Patel et al. (2024), "Splitwise" and Zhong et al. (2024),
       "DistServe" (prefill/decode disaggregation).

    Formula contract:
    - Each prefill pass costs the larger of compute time and one active-weight
      read, plus dispatch. TTFT sums the passes and any disaggregated KV transfer.
    - ITL is max(decode compute time, weight/KV memory time), plus the
      configured framework layer tax. Efficiency derates compute only.
    - KV memory always covers the full sequence, even when prompt caching skips
      part of the prefill computation.
    """

    requires = ("workload", "hardware")
    produces = ServingResult

    def solve(
        self,
        model: TransformerWorkload,
        hardware: HardwareNode,
        seq_len: int,
        batch_size: int = 1,
        precision: str = "fp16",
        efficiency: float = 0.5,
        decode_hardware: Optional[HardwareNode] = None,
        network_bandwidth: Quantity = Q_("100 GB/s"),
        draft_model: Optional[TransformerWorkload] = None,
        draft_acceptance_rate: float = 0.7,
        cached_prefix_len: int = 0,
        prefill_chunk_tokens: Optional[int] = None,
        causal: bool = True,
        layer_overhead_ms: float = cal.FRAMEWORK_LAYER_TAX_MS,
    ) -> ServingResult:
        """Solve for LLM serving performance.

        Parameters
        ----------
        model : TransformerWorkload
            Autoregressive model with a per-token work estimate.
        hardware : HardwareNode
            The hardware node for serving (or pre-fill node in disaggregated serving).
        seq_len : int
            Positive context length in tokens per request, including cached prefix.
        batch_size : int
            Positive simultaneous requests sharing one decode iteration.
        precision : str
            Weight and KV element precision, such as fp16 or int8.
        efficiency : float
            Dimensionless compute fraction in (0, 1]; memory uses peak bandwidth.
        decode_hardware : HardwareNode, optional
            If provided, models Disaggregated Serving where 'hardware' does pre-fill
            and 'decode_hardware' does decoding. KV-cache is transferred over the network.
        network_bandwidth : Quantity
            Positive transfer rate in bytes/time between prefill and decode nodes.
        draft_model : TransformerWorkload, optional
            If provided, models Speculative Decoding using this smaller draft model.
        draft_acceptance_rate : float
            Expected acceptance rate (0.0 to 1.0) of draft tokens per step.
        cached_prefix_len : int
            Nonnegative count of tokens with precomputed KV cache (prefix caching).
            Must be smaller than seq_len. Only new prompt tokens incur projection
            work. Their queries still attend to the cached prefix, which remains
            resident in KV memory.
        prefill_chunk_tokens : int, optional
            If provided, split new prefill tokens into chunks of at most this size. This estimates
            a Sarathi-Serve-style chunked-prefill stall proxy: total TTFT keeps the same compute
            work, with one weight read and dispatch per chunk. decode_stall_bound reports the slowest
            single chunk that can interfere with ongoing decode iterations. It is not a full
            scheduler simulation.
        causal : bool, default: True
            Apply causal triangular self-attention masking during prefill
            (``2 * L * d_attn * B * S^2`` at zero cached prefix) rather than full
            bidirectional ``S^2`` attention.
        layer_overhead_ms : float, default: cal.FRAMEWORK_LAYER_TAX_MS
            Nonnegative extra time per layer in milliseconds, for work that the
            compute and memory terms do not cover: host launch overhead in eager
            execution, and GPU time that compiled graphs do not remove. The 0.0
            default gives a lower bound. The solver charges this once per layer
            per decode step.

        Returns
        -------
        ServingResult
            TTFT and ITL in time units, required memory, and constraint traces.
            Feasibility checks modeled resident storage on each device;
            it does not guarantee a serving engine can deploy the configuration.

        Notes
        -----
        Equation: T_step = max(F_step / (eta * peak), (W + KV) / BW)
        + T_layer. F_step includes linear work and both attention matrix
        products; W is resident weight storage and KV covers all requests.
        The helper shared with ContinuousBatchingModel implements this bound.

        Assumptions: peak memory bandwidth, one weight read per decode step,
        and ideal compute/memory overlap. Efficiency eta changes compute only.
        The per-layer tax is a separate runtime assumption.
        MLA uses compressed cache storage and projected query/key and value
        widths for the two attention products. Absorbed MLA kernels have a
        different operation count.
        Excludes: runtime workspaces, allocator reserve, and tensor-parallel
        collectives.
        Speculation adds draft weights and KV storage; disaggregation checks
        prefill and decode capacities independently. For K draft proposals,
        target verification evaluates K+1 query positions, including the
        bonus-token distribution, before amortizing by expected output tokens.
        Prefill reads the dense weight footprint once per chunk at peak
        bandwidth, shared across the batch. For MoE, one token's active share
        of resident weight bytes bounds the traffic from below; distinct
        routes can read more experts. The model assumes no on-chip retention
        across chunks and omits activation and KV-cache traffic during prefill.

        References
        ----------
        Williams, Waterman, and Patterson (2009), "Roofline: An Insightful
        Visual Performance Model for Multicore Architectures."
        https://doi.org/10.1145/1498765.1498785 (bibliography key: williams2009).
        Pope et al. (2023), "Efficiently Scaling Transformer Inference."
        https://arxiv.org/abs/2211.05102 (bibliography key: pope2023efficiently).
        Leviathan et al. (2023), "Fast Inference from Transformers via
        Speculative Decoding," Algorithm 1 (bibliography key: leviathan2023fast).
        https://arxiv.org/abs/2211.17192.
        These sources motivate the bounds; the layer tax and feasibility
        conventions above are MLSysIM modeling choices.

        Examples
        --------
        >>> from mlsysim import Hardware, Models
        >>> from mlsysim.solvers import ServingModel
        >>> result = ServingModel().solve(
        ...     Models.Language.Llama3_8B, Hardware.Cloud.H100, seq_len=2048)
        >>> bool(result.feasible and result.itl.m_as("ms") > 0)
        True
        """
        precision, bpp = resolve_precision(precision)

        # An encoder pass over a reference sequence cannot price a decode token.
        for decoder in (model, draft_model):
            if decoder is not None and decoder.inference_flops is not None and decoder.inference_flops_tokens != 1:
                raise ValueError(f"{decoder.name}: autoregressive serving requires per-token inference_flops")
        validate_count(seq_len, f"seq_len ({seq_len})")
        validate_count(batch_size, f"batch_size ({batch_size})")
        validate_range(efficiency, 1e-9, 1.0, "efficiency")
        validate_count(cached_prefix_len, "cached_prefix_len", minimum=0)
        if cached_prefix_len >= seq_len:
            raise ValueError(f"cached_prefix_len ({cached_prefix_len}) must be < seq_len ({seq_len})")
        validate_range(draft_acceptance_rate, 0.0, 1.0, "draft_acceptance_rate")
        if prefill_chunk_tokens is not None:
            validate_count(prefill_chunk_tokens, "prefill_chunk_tokens")
        validate_positive(network_bandwidth.to("B/s"), "network_bandwidth")
        validate_positive(hardware.memory.capacity, "prefill memory capacity")
        validate_positive((decode_hardware or hardware).memory.capacity, "decode memory capacity")
        validate_nonnegative(layer_overhead_ms, "layer_overhead_ms")

        # Prefill reads the active weights on the prefill node once per chunk.
        model_weights_bytes = model.size_in_bytes(bpp)
        t_prefill, longest_chunk = _prefill_time(
            model,
            hardware,
            weights=model_weights_bytes,
            precision=precision,
            efficiency=efficiency,
            seq_len=seq_len,
            batch_size=batch_size,
            causal=causal,
            cached_prefix_len=cached_prefix_len,
            chunk_size=prefill_chunk_tokens,
        )
        prefill_chunks = 1
        prefill_chunk_time = decode_stall_bound = None
        if prefill_chunk_tokens is not None:
            prefill_chunks = math.ceil((seq_len - cached_prefix_len) / prefill_chunk_tokens)
            prefill_chunk_time = decode_stall_bound = longest_chunk

        # KV-cache covers the full sequence (cached prefix + new tokens)
        kv_cache_bytes = model.get_kv_cache_size(seq_len=seq_len, batch_size=batch_size, precision=bpp)

        # 2. Disaggregated Serving (KV-Cache Transfer)
        # Splitwise/DistServe style: prefill and decode run on different nodes, so
        # the prompt's KV cache must cross the network before decoding can start.
        # That transfer lands on TTFT (the first token waits for it); decode then
        # reads from the decode node's own HBM.
        if decode_hardware:
            t_transfer = (kv_cache_bytes / network_bandwidth).to("ms")
            t_prefill += t_transfer
            decode_hw = decode_hardware
        else:
            decode_hw = hardware

        # 3. Decode Phase
        # Per decode step: load weights once (W) + load KV cache for all B requests.
        # kv_cache_bytes already includes batch_size from get_kv_cache_size().
        # Per-token ITL = step_time (each step produces 1 token per request).
        step = _decode_step(
            model,
            decode_hw,
            batch_size=batch_size,
            context_tokens=seq_len,
            precision=precision,
            bytes_per_element=bpp,
            kv_bytes=kv_cache_bytes,
            efficiency=efficiency,
            layer_overhead_ms=layer_overhead_ms,
        )
        t_decode_per_token = step.latency
        draft_kv_cache = Q_("0 byte")

        # 5. Speculative Decoding
        # A small draft model proposes K tokens cheaply; the target model verifies
        # them in one parallel pass. The win comes from amortizing the target's
        # memory-bound weight load over several accepted tokens per step.
        if draft_model:
            # Time to generate 1 token with draft model (uses draft model's own KV cache, not target's)
            draft_kv_cache = draft_model.get_kv_cache_size(seq_len=seq_len, batch_size=batch_size, precision=bpp)
            t_draft_token = _decode_step(
                draft_model,
                decode_hw,
                batch_size=batch_size,
                context_tokens=seq_len,
                precision=precision,
                bytes_per_element=bpp,
                kv_bytes=draft_kv_cache,
                efficiency=efficiency,
                layer_overhead_ms=layer_overhead_ms,
            ).latency

            # Speculative decoding batches K draft tokens (e.g., K=4)
            K = cal.SPECULATIVE_GAMMA
            t_draft_phase = t_draft_token * K

            # Verification evaluates K proposed tokens and the bonus-token
            # distribution (Leviathan et al., Algorithm 1: p_1 ... p_(K+1)).
            # One weight read, but K+1 queries worth of compute work.
            t_verify = _decode_step(
                model,
                decode_hw,
                batch_size=batch_size,
                context_tokens=seq_len + K,
                precision=precision,
                bytes_per_element=bpp,
                kv_bytes=kv_cache_bytes,
                efficiency=efficiency,
                query_tokens=K + 1,
                layer_overhead_ms=layer_overhead_ms,
            ).latency

            expected_tokens = calc_speculative_expected_tokens(draft_acceptance_rate, K)

            # Effective ITL
            t_decode_per_token = (t_draft_phase + t_verify) / expected_tokens

        # Memory-wall feasibility on the decode node: weights + full-sequence KV
        # (+ draft weights and KV when speculating on the decode device).
        total_memory_required = model_weights_bytes + kv_cache_bytes
        if draft_model:
            total_memory_required += draft_model.size_in_bytes(bpp) + draft_kv_cache
        decode_feasible = _storage_bytes(total_memory_required) <= _storage_bytes(decode_hw.memory.capacity)
        prefill_memory_required = model_weights_bytes + kv_cache_bytes
        prefill_feasible = _storage_bytes(prefill_memory_required) <= _storage_bytes(hardware.memory.capacity)
        feasible = decode_feasible and prefill_feasible

        constraint_trace = [
            f"Decode roofline: {step.bottleneck}; compute={step.compute:~P}, "
            f"memory={step.memory:~P}, layer overhead={step.overhead:~P}. "
            "Terms describe the target step before speculative amortization.",
        ]
        if decode_hardware is not None:
            status = "Passed" if prefill_feasible else "FAILED"
            constraint_trace.append(
                f"Prefill Memory Wall: {status}. Required {prefill_memory_required.to('GB'):~P} "
                f"against capacity {hardware.memory.capacity.to('GB'):~P} on {hardware.name}; "
                "prefill offload is not modeled."
            )
        if draft_model is not None:
            constraint_trace.append(f"Draft KV cache included: {draft_kv_cache.to('GB'):~P}.")
        if decode_feasible:
            constraint_trace.append(
                f"Memory Wall: Passed. Required {total_memory_required.to('GB'):~P} (Weights: {model_weights_bytes.to('GB'):~P}, KV Cache: {kv_cache_bytes.to('GB'):~P}) <= Available {decode_hw.memory.capacity.to('GB'):~P} on {decode_hw.name}."
            )
        else:
            constraint_trace.append(
                f"Memory Wall: FAILED. Required {total_memory_required.to('GB'):~P} (Weights: {model_weights_bytes.to('GB'):~P}, KV Cache: {kv_cache_bytes.to('GB'):~P}) > Available {decode_hw.memory.capacity.to('GB'):~P} on {decode_hw.name}."
            )
        if prefill_chunk_tokens is not None and decode_stall_bound is not None:
            constraint_trace.append(
                f"Serving Wall: Chunked prefill uses {prefill_chunks} chunks of up to {prefill_chunk_tokens} tokens; "
                f"decode interference is bounded by {decode_stall_bound.to('ms'):~P} per prefill chunk."
            )

        cache_hit_ratio = cached_prefix_len / seq_len if seq_len > 0 else 0.0

        return ServingResult(
            feasible=feasible,
            constraint_trace=constraint_trace,
            ttft=t_prefill,
            itl=t_decode_per_token,
            kv_cache_size=kv_cache_bytes.to("GB"),
            model_weights_size=model_weights_bytes.to("GB"),
            total_memory_required=total_memory_required.to("GB"),
            memory_utilization=(total_memory_required / decode_hw.memory.capacity).to_base_units().magnitude,
            prompt_cache_hit_ratio=cache_hit_ratio,
            prefill_chunks=prefill_chunks,
            prefill_chunk_time=prefill_chunk_time,
            decode_stall_bound=decode_stall_bound,
        )


class ServingCapacityModel(ForwardModel):
    """
    Sizes an LLM serving deployment from a QPS and tail-latency target.

    ``ContinuousBatchingModel`` bounds the active batch by the KV budget.
    ``ServingModel`` prices each candidate batch through prefill and decode.
    ``TailLatencyModel`` adds queue wait to find the minimum replica count.
    """

    requires = ("workload", "hardware")
    produces = ServingCapacityResult

    def solve(
        self,
        model: TransformerWorkload,
        hardware: HardwareNode,
        qps: float,
        target_p99_latency_ms: float,
        max_seq_len: int = 2048,
        mean_request_tokens: Optional[float] = None,
        output_tokens: int = 128,
        max_batch_size: int = 32,
        precision: str = "fp16",
        efficiency: float = 0.5,
        max_replicas: int = 1024,
        service_time_cv: float = 1.0,
    ) -> ServingCapacityResult:
        """Return the minimum replica count that satisfies the target P99.

        Searches the admitted batch sizes and replica counts using three
        first-order models:

        1. ``ContinuousBatchingModel`` determines how many requests fit on each
           replica using paged KV allocation over the request-length distribution.
        2. ``ServingModel`` (at each candidate batch and the mean request length) gives
           TTFT/ITL. The batch emits its first tokens at TTFT and its last after
           another ``output_tokens - 1`` intervals.
        3. ``TailLatencyModel`` (M/M/c) adds the P99 queue wait at each
           candidate replica count.

        Estimated P99 = base request latency + P99 queue wait. Per-replica
        QPS capacity = active batch size / batch completion time in seconds.

        Parameters
        ----------
        model : TransformerWorkload
            The model being served.
        hardware : HardwareNode
            The per-replica accelerator.
        qps : float
            Target aggregate arrival rate in queries per second (> 0).
        target_p99_latency_ms : float
            End-to-end P99 latency target in milliseconds.
        max_seq_len : int
            Longest request, prompt plus output, in KV tokens. One such request must
            fit on a replica, or the result is infeasible.
        mean_request_tokens : float, optional
            Mean KV tokens a request fills, prompt plus output, in
            ``[output_tokens, max_seq_len]``. ``None``
            means every request fills ``max_seq_len``. Shorter requests raise
            paged concurrency in ``ContinuousBatchingModel``.
        output_tokens : int
            Total generated tokens per request, including the token emitted at TTFT.
        max_batch_size : int
            Cap on concurrent requests per replica.
        precision : str
            Numerical precision for weights and KV cache.
        efficiency : float
            Software efficiency factor in (0, 1].
        max_replicas : int
            Largest replica count to try. When feasible is False, required_replicas
            records this search limit.
        service_time_cv : float
            Coefficient of variation of service time (1.0 = M/M/c).

        Returns
        -------
        ServingCapacityResult
            Replica count, capacity/utilization, latency decomposition, and
            the limiting ``bottleneck`` ('Memory', 'Capacity', 'Tail Latency',
            'Base Latency', or 'Feasible').

        See Also
        --------
        ContinuousBatchingModel.solve : Paged per-replica token capacity.
        ServingModel.solve : Request prefill and decode time.
        TailLatencyModel.solve : Queue-wait approximation.

        Notes
        -----
        Equation: T = TTFT + (output_tokens - 1) * ITL. A replica completes
        one active batch of requests in T seconds, giving capacity B/T.
        Candidate P99 adds the queue wait to T. The plan minimizes replicas
        across admitted batch sizes, preferring the larger batch on ties.

        Assumptions: identical replicas, capped exponential request lengths,
        Poisson arrivals, and the service-variability approximation in TailLatencyModel.
        Prefill and decode occupy the same replica in sequence. The mean length
        sets the prompt and fixed decode context used to price this batch.
        Excludes: phase overlap, routing overhead, growing contexts, admission transients,
        and runtime workspace. Feasibility is conditional on these assumptions;
        reaching max_replicas without meeting the SLA returns feasible=False.

        References
        ----------
        Derivation: a batch completes B requests in T seconds, including prefill.
        The queue uses T/B seconds of service per request. Each request in that
        batch experiences the full T seconds plus its estimated queue wait.

        Examples
        --------
        >>> from mlsysim import Hardware, Models
        >>> from mlsysim.solvers import ServingCapacityModel
        >>> r = ServingCapacityModel().solve(Models.Language.Llama3_8B, Hardware.Cloud.H100,
        ...     qps=1, target_p99_latency_ms=100000, max_replicas=2)
        >>> bool(r.feasible and r.required_replicas >= 1)
        True
        >>> one = ServingCapacityModel().solve(Models.Language.Llama3_8B, Hardware.Cloud.H100,
        ...     qps=1, target_p99_latency_ms=100000, max_batch_size=1, output_tokens=1)
        >>> one.base_request_latency == one.ttft
        True
        """
        validate_positive(qps, "qps")
        validate_positive(target_p99_latency_ms, "target_p99_latency_ms")
        for name, count in (
            ("max_seq_len", max_seq_len),
            ("output_tokens", output_tokens),
            ("max_batch_size", max_batch_size),
            ("max_replicas", max_replicas),
        ):
            if isinstance(count, bool) or not isinstance(count, Integral) or count < 1:
                raise ValueError(f"{name} must be a positive integer")
        validate_range(efficiency, 1e-9, 1.0, "efficiency")
        validate_nonnegative(service_time_cv, "service_time_cv")

        for name, length in (("max_seq_len", max_seq_len), ("mean_request_tokens", mean_request_tokens)):
            if length is not None and length < output_tokens:
                raise ValueError(
                    f"{name} ({length:g}) must be at least output_tokens ({output_tokens}): "
                    "every request holds the KV of its own output."
                )

        batching = ContinuousBatchingModel().solve(
            model=model,
            hardware=hardware,
            max_seq_len=max_seq_len,
            mean_request_tokens=mean_request_tokens,
            max_batch_size=max_batch_size,
            precision=precision,
            efficiency=efficiency,
        )
        # Flooring the mean length keeps the latency workload within the
        # admission budget, which charges at least the mean length in pages.
        seq_len = max(1, int(batching.mean_request_tokens))

        def price_batch(batch: int) -> tuple[ServingResult, Quantity]:
            serving = ServingModel().solve(
                model=model,
                hardware=hardware,
                seq_len=seq_len,
                batch_size=batch,
                precision=precision,
                efficiency=efficiency,
            )
            return serving, _request_latency(serving.ttft, serving.itl, output_tokens).to("ms")

        active_batch = max(1, batching.max_active_requests)
        serving, base_request_latency = price_batch(active_batch)
        # Unqueued time and KV usage are nondecreasing with batch width.
        # Trim a wide cap before enumerating the remaining queueing tradeoffs.
        if active_batch > 1 and (not serving.feasible or base_request_latency.magnitude > target_p99_latency_ms):
            low, high = 1, active_batch - 1
            while low < high:
                mid = (low + high + 1) // 2
                phase, latency = price_batch(mid)
                if phase.feasible and latency.magnitude <= target_p99_latency_ms:
                    low = mid
                else:
                    high = mid - 1
            active_batch = low
            serving, base_request_latency = price_batch(active_batch)

        # More replicas cannot help a request that outgrows one of them.
        longest = ServingModel().solve(
            model=model,
            hardware=hardware,
            seq_len=max_seq_len,
            batch_size=1,
            precision=precision,
            efficiency=efficiency,
        )
        if not (serving.feasible and batching.feasible and longest.feasible):
            return ServingCapacityResult(
                feasible=False,
                constraint_trace=[
                    f"Serving Capacity: infeasible before queueing. One {max_seq_len}-token request needs "
                    f"{longest.total_memory_required:~.1f} with the weights; {hardware.name} holds "
                    f"{hardware.memory.capacity.to('GB'):~.1f}."
                ],
                required_replicas=max_replicas,
                qps_target=qps,
                qps_capacity=0.0,
                per_replica_qps_capacity=0.0,
                utilization=float("inf"),
                target_p99_latency=Q_(target_p99_latency_ms, "ms"),
                estimated_p99_latency=Q_(float("inf"), "ms"),
                base_request_latency=base_request_latency,
                queue_wait_p99=Q_(float("inf"), "ms"),
                active_batch_size=0,
                ttft=serving.ttft,
                itl=serving.itl,
                bottleneck="Memory",
            )

        def size_batch(batch: int, phase: ServingResult, base: Quantity, limit: int) -> ServingCapacityResult:
            # The queue sees a request every T/B seconds of service. A request
            # in the batch experiences the full T seconds plus its queue wait.
            per_replica_qps = batch / base.m_as("s")
            service_ms = base.magnitude / batch

            def wait_ms(replicas: int) -> float:
                tail = TailLatencyModel().solve(
                    arrival_rate_qps=qps,
                    service_latency_ms=service_ms,
                    num_replicas=replicas,
                    service_time_cv=service_time_cv,
                )
                return max(0.0, tail.p99_latency.m_as("ms") - service_ms) if tail.is_stable else math.inf

            # Bracket the minimum before bisection so a large deployment limit
            # costs no extra queue evaluations when a few replicas suffice.
            low = high = limit
            if base.magnitude <= target_p99_latency_ms:
                low = high = 1
                while high < limit and base.magnitude + wait_ms(high) > target_p99_latency_ms:
                    low = high + 1
                    high = min(2 * high, limit)
                while low < high:
                    mid = (low + high) // 2
                    if base.magnitude + wait_ms(mid) <= target_p99_latency_ms:
                        high = mid
                    else:
                        low = mid + 1
            replicas = low
            wait = wait_ms(replicas)
            p99 = base.magnitude + wait
            capacity = replicas * per_replica_qps
            feasible = p99 <= target_p99_latency_ms
            if feasible:
                bottleneck = "Feasible"
            elif base.magnitude > target_p99_latency_ms:
                bottleneck = "Base Latency"
            else:
                bottleneck = "Capacity" if math.isinf(wait) else "Tail Latency"

            return ServingCapacityResult(
                feasible=feasible,
                constraint_trace=[
                    f"Serving Capacity: {replicas} replicas at batch {batch} provide {capacity:.2f} QPS "
                    f"for target {qps:.2f} QPS at utilization {qps / capacity:.2%}.",
                    f"Tail Latency: base request latency {base:~P}; estimated P99 {p99:.3f} ms "
                    f"vs target {target_p99_latency_ms:g} ms.",
                ],
                required_replicas=replicas,
                qps_target=qps,
                qps_capacity=capacity,
                per_replica_qps_capacity=per_replica_qps,
                utilization=qps / capacity,
                target_p99_latency=Q_(target_p99_latency_ms, "ms"),
                estimated_p99_latency=Q_(p99, "ms"),
                base_request_latency=base,
                queue_wait_p99=Q_(wait, "ms"),
                active_batch_size=batch,
                ttft=phase.ttft,
                itl=phase.itl,
                bottleneck=bottleneck,
            )

        best = size_batch(active_batch, serving, base_request_latency, max_replicas)
        for batch in range(active_batch - 1, 0, -1):
            if best.feasible and best.required_replicas == 1:
                break
            # Larger batches win ties. A smaller batch must use fewer replicas
            # to improve on a feasible plan.
            limit = best.required_replicas - 1 if best.feasible else max_replicas
            phase, latency = price_batch(batch)
            plan = size_batch(batch, phase, latency, limit)
            if plan.feasible or (not best.feasible and plan.estimated_p99_latency < best.estimated_p99_latency):
                best = plan
        return best


class ContinuousBatchingModel(ForwardModel):
    """
    Compares static KV reservation with PagedAttention under continuous batching.

    Decode is memory-bound, so the number of requests sharing a step is the
    throughput lever, and the KV-cache allocator decides how many fit. A static
    allocator reserves a contiguous slot of ``max_seq_len`` tokens for every
    request; PagedAttention hands out fixed-size blocks on demand. This model
    sizes both from the same KV budget and a request-length distribution, then
    compares memory-bound decode throughput at each allocator's concurrency.

    Kwon et al. (2023) profile contiguous pre-allocation (their Orca baselines)
    and find that only 20.4% to 38.2% of KV-cache memory holds actual token
    states (Fig. 2). The rest is reserved slots for future tokens, internal
    fragmentation from over-provisioning for the maximum sequence length, and
    external fragmentation from the memory allocator (Sec. 3.1, Fig. 3). vLLM
    limits each request's waste to one block (Sec. 4.2) and reaches 96.3%
    token-state usage (Fig. 2).

    Scope and assumptions:

    - The static baseline is max-length reservation, like Kwon's "Orca (Max)".
      It is modeled with no external fragmentation because every slot has the
      same size, although Kwon et al. still attribute 8.9% of Orca (Max) KV
      memory to external fragmentation and other overhead. Exact-size and
      power-of-two contiguous allocators, which trade reservation waste for
      external fragmentation, are not modeled.
    - Both allocators are sized with every admitted request at its full length
      (peak occupancy). A request mid-generation holds fewer paged blocks, so
      paged capacity is conservative, while static reserves ``max_seq_len``
      for the whole request lifetime either way.
    - Request lengths are exponential, cut off at ``max_seq_len``, with mean
      ``mean_request_tokens`` (``calc_capped_exponential_scale``).

    Literature Source:
    1. Kwon et al. (2023), "Efficient Memory Management for Large Language Model
       Serving with PagedAttention," SOSP '23.
    2. Yu et al. (2022), "ORCA: A Distributed Serving System for
       Transformer-Based Generative Models."
    """

    requires = ("workload", "hardware")
    produces = ContinuousBatchingResult

    def solve(
        self,
        model: TransformerWorkload,
        hardware: HardwareNode,
        max_seq_len: int,
        mean_request_tokens: Optional[float] = None,
        max_batch_size: int = 1,
        page_size: int = 16,
        precision: str = "fp16",
        efficiency: float = 0.5,
        causal: bool = True,
        layer_overhead_ms: float = cal.FRAMEWORK_LAYER_TAX_MS,
    ) -> ContinuousBatchingResult:
        """Compare static max-length KV reservation with paged allocation.

        With KV budget ``M_KV`` (HBM capacity minus weights) and ``k`` KV bytes
        per token:

        - **Static reservation**: every request reserves ``max_seq_len`` tokens,
          so ``N_static = floor(M_KV / (k * S_max))`` and the unused share of
          each reservation is ``1 - S_mean / S_max``.
        - **Paged allocation**: the budget is a pool of ``floor(M_KV / (k * p))``
          blocks and a request of ``S`` tokens holds ``ceil(S / p)`` of them, so
          ``N_paged = floor(pool / E[ceil(S / p)])``. The unused share is the
          expected tail of each request's last block
          (``calc_expected_paged_kv_tokens``), which grows with page size.
        - Both counts are capped by ``max_batch_size``. When the cap binds for
          both allocators, allocation policy cannot change throughput.
        - **Throughput**: each step streams weights plus filled KV tokens
          (reserved but empty slots are not read). Step latency is the larger
          of compute and memory time, plus the layer tax, using the same
          accounting as ServingModel. Tokens/s is ``N / t_step``; paging's
          throughput gain can saturate at the compute ceiling.
        - **TTFT** is the worst-case prefill of a full scheduler batch
          (``max_batch_size`` prompts of ``max_seq_len`` tokens): linear
          ``2*P_active*S`` plus causal attention ``2*L*H*d*S^2`` FLOPs (or
          ``4*L*H*d*S^2`` when ``causal=False``). Time is the larger of
          the compute time and one active-weight read, plus dispatch.

        Parameters
        ----------
        model : TransformerWorkload
            The model being served (layers, heads, hidden_dim, kv_heads).
        hardware : HardwareNode
            The accelerator (HBM capacity/bandwidth, dispatch tax).
        max_seq_len : int
            Longest context a request may reach, prompt plus generated tokens.
            Static allocation reserves this much KV for every request.
        mean_request_tokens : float, optional
            Mean KV tokens a request actually fills, in ``(0, max_seq_len]``.
            Lengths are exponential, cut off at ``max_seq_len``, with this mean
            (``calc_capped_exponential_scale``). ``None`` means every request
            fills ``max_seq_len``; with no length variance, static and paged
            allocation coincide up to page rounding.
        max_batch_size : int
            Positive scheduler cap on concurrent requests.
        page_size : int
            Positive PagedAttention block size in tokens; default 16.
        precision : str
            Numerical precision for weights and KV cache.
        efficiency : float
            Software efficiency factor in (0, 1] applied to prefill and decode FLOPS.
        causal : bool, default: True
            Apply causal triangular self-attention masking during prefill.
        layer_overhead_ms : float, default: cal.FRAMEWORK_LAYER_TAX_MS
            Nonnegative extra time per layer in milliseconds, for work that the
            compute and memory terms do not cover: host launch overhead in eager
            execution, and GPU time that compiled graphs do not remove. The 0.0
            default gives a lower bound. The solver charges this once per layer
            per decode step.

        Returns
        -------
        ContinuousBatchingResult
            Paged and static concurrency and token throughput, internal
            fragmentation of each allocator (fractions), allocated KV, TTFT/ITL,
            and speedup vs static.

        See Also
        --------
        mlsysim.physics.memory.calc_expected_paged_kv_tokens : Page rounding.
        ServingModel.solve : Shared compute/memory decode accounting.

        Notes
        -----
        Equation: static concurrency is ``floor(KV_budget/(k*S_max))``; paged
        concurrency is floor(pool_blocks/E[blocks_per_request]). Both are
        capped by max_batch_size. Throughput = active_requests/decode_step_time.

        Assumptions: capped exponential request lengths, peak resident context
        per admitted request, fixed-size pages, peak memory bandwidth, and the
        shared decode Roofline including its layer tax.
        Excludes: external fragmentation, scheduler traces, arrival transients,
        workspace, tensor parallelism, and growing-context dynamics. Feasibility
        means modeled weights plus allocated KV fit, not engine deployability.

        References
        ----------
        Kwon et al. (2023), "Efficient Memory Management for Large Language
        Model Serving with PagedAttention."
        https://arxiv.org/abs/2309.06180 (bibliography key: kwon2023).
        The capped-exponential occupancy distribution is a modeling assumption,
        not a reproduction of vLLM scheduling.

        Examples
        --------
        >>> from mlsysim import Hardware, Models
        >>> from mlsysim.solvers import ContinuousBatchingModel
        >>> r = ContinuousBatchingModel().solve(Models.Language.Llama3_8B, Hardware.Cloud.H100,
        ...     max_seq_len=2048, mean_request_tokens=512, max_batch_size=8)
        >>> bool(r.feasible and r.max_active_requests <= 8 and r.throughput_tokens_per_sec > 0)
        True
        """
        from ...physics import calc_expected_paged_kv_tokens

        validate_count(max_seq_len, "max_seq_len")
        validate_count(max_batch_size, "max_batch_size")
        validate_count(page_size, "page_size")
        validate_range(efficiency, 1e-9, 1.0, "efficiency")
        validate_nonnegative(layer_overhead_ms, "layer_overhead_ms")
        if mean_request_tokens is None:
            mean_request_tokens = max_seq_len
        if not 0 < mean_request_tokens <= max_seq_len:
            raise ValueError(f"mean_request_tokens ({mean_request_tokens}) must be in (0, max_seq_len={max_seq_len}]")
        mean_request_tokens = float(mean_request_tokens)

        precision, bpp = resolve_precision(precision)
        model_weights_bytes = model.size_in_bytes(bpp)
        # The configured largest batch and context define this prefill scenario.
        t_prefill, _ = _prefill_time(
            model,
            hardware,
            weights=model_weights_bytes,
            precision=precision,
            efficiency=efficiency,
            seq_len=max_seq_len,
            batch_size=max_batch_size,
            causal=causal,
        )

        # Subtract in bytes before dividing into pages. Subtracting GB first
        # can turn an exact whole-page remainder into a fraction of a page.
        max_memory_for_kv = Q_(_storage_bytes(hardware.memory.capacity) - _storage_bytes(model_weights_bytes), "byte")

        if max_memory_for_kv.magnitude <= 0:
            return ContinuousBatchingResult(
                feasible=False,
                constraint_trace=[
                    f"Memory Wall: FAILED. Weights ({model_weights_bytes.to('GB'):~P}) exceed available {hardware.memory.capacity.to('GB'):~P} on {hardware.name}."
                ],
                throughput_tokens_per_sec=0.0,
                max_active_requests=0,
                static_throughput_tokens_per_sec=0.0,
                static_max_active_requests=0,
                mean_request_tokens=mean_request_tokens,
                paged_internal_fragmentation=0.0,
                static_internal_fragmentation=0.0,
                paged_kv_cache_size=Q_("0 GB"),
                static_kv_cache_size=Q_("0 GB"),
                ttft=t_prefill,
                itl=Q_(math.inf, "ms"),
                speedup_vs_static=1.0,
            )

        # KV bytes one token occupies (K and V across all layers, MLA-aware), and
        # the KV budget expressed in tokens.
        kv_bytes_per_token = model.get_kv_cache_size(seq_len=1, batch_size=1, precision=bpp)
        budget_tokens = (max_memory_for_kv / kv_bytes_per_token).to_base_units().magnitude

        # Static reservation: a contiguous max_seq_len slot per request, sized for
        # the worst case whatever the request actually uses. Floors are deliberate:
        # a partially fitting request cannot be admitted.
        static_capacity = int(budget_tokens // max_seq_len)
        static_requests = min(static_capacity, max_batch_size)
        static_frag = 1.0 - mean_request_tokens / max_seq_len

        # Paged allocation: a pool of fixed-size blocks, each request holding
        # ceil(S/p) blocks, averaged over the request-length distribution.
        paged_tokens_per_request, paged_frag = calc_expected_paged_kv_tokens(
            mean_request_tokens, max_seq_len, page_size_tokens=page_size
        )
        pool_blocks = int(budget_tokens // page_size)
        paged_capacity = math.floor(pool_blocks * page_size / paged_tokens_per_request)
        active_requests = min(paged_capacity, max_batch_size)

        def decode_step(n_requests: int) -> Quantity:
            # Reserved-but-empty KV slots are not read. Both allocators use
            # the same roofline and layer tax as ServingModel.
            filled_kv = kv_bytes_per_token * (n_requests * mean_request_tokens)
            return _decode_step(
                model,
                hardware,
                batch_size=n_requests,
                context_tokens=mean_request_tokens,
                precision=precision,
                bytes_per_element=bpp,
                kv_bytes=filled_kv,
                efficiency=efficiency,
                layer_overhead_ms=layer_overhead_ms,
            ).latency

        # One step emits one token per active request, so tokens/s is the batch
        # size over the step time.
        t_decode_per_token = decode_step(active_requests) if active_requests else Q_(math.inf, "ms")
        throughput = (active_requests / t_decode_per_token).to("1/s").magnitude if active_requests > 0 else 0.0
        static_throughput = (
            (static_requests / decode_step(static_requests)).to("1/s").magnitude if static_requests > 0 else 0.0
        )
        if static_throughput > 0:
            speedup = throughput / static_throughput
        elif throughput > 0:
            # Paging admits requests that a max-length reservation cannot fit at all.
            speedup = float("inf")
        else:
            speedup = 1.0

        weights_gb = model_weights_bytes.to("GB")
        constraint_trace = []
        if active_requests > 0:
            constraint_trace.append(
                f"Memory Wall: Passed. Paged allocation fits {active_requests} concurrent requests (Weights: {weights_gb:~P}, Max KV available: {max_memory_for_kv.to('GB'):~P}) on {hardware.name}."
            )
        else:
            constraint_trace.append(
                f"Memory Wall: FAILED. Cannot fit even 1 request. Weights ({weights_gb:~P}) exceed or leave no room for KV cache in available {hardware.memory.capacity.to('GB'):~P} on {hardware.name}."
            )

        if mean_request_tokens >= max_seq_len:
            lengths = f"every request fills max_seq_len={max_seq_len}"
        else:
            lengths = f"mean {mean_request_tokens:,.0f} tokens, exponential up to max_seq_len={max_seq_len}"
        speedup_str = "unbounded (static fits no request)" if math.isinf(speedup) else f"{speedup:.2f}x"
        constraint_trace.append(
            f"Batching Wall: request lengths {lengths}. Static max-length reservation fits "
            f"{static_requests} requests ({static_frag:.1%} of each reservation unused); "
            f"{page_size}-token pages fit {active_requests} ({paged_frag:.1%} unused in last blocks); "
            f"decode throughput vs static {speedup_str} (Kwon et al., 2023)."
        )
        if 0 < active_requests == static_requests == max_batch_size:
            constraint_trace.append(
                f"Batching Wall: max_batch_size={max_batch_size} binds both allocators, "
                "so allocation policy does not change throughput."
            )

        return ContinuousBatchingResult(
            feasible=active_requests > 0,
            constraint_trace=constraint_trace,
            throughput_tokens_per_sec=throughput,
            max_active_requests=active_requests,
            static_throughput_tokens_per_sec=static_throughput,
            static_max_active_requests=static_requests,
            mean_request_tokens=mean_request_tokens,
            paged_internal_fragmentation=paged_frag,
            static_internal_fragmentation=static_frag,
            paged_kv_cache_size=(kv_bytes_per_token * (active_requests * paged_tokens_per_request)).to("GB"),
            static_kv_cache_size=(kv_bytes_per_token * (static_requests * max_seq_len)).to("GB"),
            ttft=t_prefill,
            itl=t_decode_per_token,
            speedup_vs_static=speedup,
        )


class WeightStreamingModel(ForwardModel):
    """
    Analyzes Wafer-Scale inference (e.g., Cerebras CS-3) using Weight Streaming.

    Instead of holding weights in HBM and streaming activations (the GPU Memory Wall),
    this architecture holds massive activation batches on-wafer (SRAM) and streams
    the model weights from external MemoryX nodes.

    The bottleneck shifts from Memory Bandwidth to Injection Interconnect Bandwidth.

    Literature Source:
    1. Lie et al. (2022), "Cerebras Architecture Deep Dive: First Look Inside
       the Hardware/Software Co-Design for Deep Learning."
    """

    requires = ("workload", "hardware")
    produces = WeightStreamingResult

    def solve(
        self,
        model: TransformerWorkload,
        hardware: HardwareNode,
        seq_len: int,
        batch_size: int = 1,
        precision: str = "fp16",
        efficiency: float = 0.5,
        phase: str = "decode",
        compute_precision: Optional[str] = None,
    ) -> WeightStreamingResult:
        """Estimate layer-wise weight streaming time and on-device state capacity.

        Parameters
        ----------
        model : TransformerWorkload
            Transformer with positive layer count, parameters, and head geometry.
        hardware : HardwareNode
            Device supplying compute FLOP/s, resident memory bytes, dispatch time,
            and weight-injection interconnect bytes/s. Missing/zero injection
            bandwidth uses the fallback in engine.calibration.
        seq_len : int
            Positive resident context length in tokens per request.
        batch_size : int, optional
            Positive simultaneous requests; default one.
        precision : str, optional
            Weight and KV precision; default FP16.
        efficiency : float, optional
            Compute utilization in (0, 1]; default 0.5.
        phase : str, optional
            'prefill' processes seq_len tokens; 'decode' processes one token.
        compute_precision : str, optional
            Registry rate key for the compute ceiling when it differs from the
            storage format, e.g. ``"fp16_sparse"`` for a device that publishes
            only a sparse rate. Default: ``precision`` (added 2026-12-17, SSOT
            audit, so the ceiling is chosen explicitly instead of by fallback).

        Returns
        -------
        WeightStreamingResult
            Layer compute/injection times, throughput in tokens/s, memory
            utilization, optimal linear-work batch, and feasibility. Feasibility
            checks KV state plus the declared activation allowance only.

        Notes
        -----
        Equation: T_layer = max(W_layer/BW_inject, ``F_layer/(eta*peak)+dispatch)``.
        T_step = ``layers*T_layer``. Decode F_layer = ``2P_layer*B``. Prefill adds
        ``H_query*S^2*(d_qk+d_v)*B`` to ``2P_layer*S*B`` for causal projected
        attention. Resident storage is 1.1 times the model's declared cache
        layout, including compressed MLA state. The extra tenth is an activation
        allowance. Weights stream from external storage.

        Assumptions: uniform layers and complete injection/compute overlap.
        The optimal-batch estimate equates injection and linear compute time,
        ignoring attention and dispatch. It rounds down to whole requests
        with a minimum of one, without imposing the SRAM capacity limit.
        Excludes: decode attention work, runtime workspace, detailed communication
        scheduling, and measured injection efficiency. Prefill uses the causal half-square attention convention matching ``ServingModel(causal=True)``.

        References
        ----------
        Derivation: divide each layer's weight bytes by injection bandwidth and
        its operation count by effective compute rate; the slower concurrent
        resource sets the layer time. The activation allowance is a heuristic.

        Examples
        --------
        >>> from mlsysim import Hardware, Models
        >>> from mlsysim.solvers import WeightStreamingModel
        >>> r = WeightStreamingModel().solve(Models.Language.Llama3_8B,
        ...     Hardware.Cloud.Cerebras_CS3, seq_len=128)
        >>> bool(r.feasible and r.layer_compute_time.m_as("ms") > 0)
        True
        """
        precision, bpp = resolve_precision(precision)
        if compute_precision is not None:
            # An explicit ceiling must name a rate the device registers: no proxy,
            # so a misspelled key fails instead of silently using another rate
            # (final audit 2026-12-18).
            peak_flops = hardware.peak_for_precision(compute_precision, strict=True)
            if peak_flops is None:
                raise ValueError(
                    f"compute_precision={compute_precision!r} names no rate registered for {hardware.name}"
                )
        else:
            peak_flops = hardware.peak_for_precision(precision)
        # model_copy(update=...) skips the schema check, so a hand-built
        # device can still carry a zero, negative or nonfinite rate
        # (2026-12-18, Codex re-audit N11).
        if not (math.isfinite(peak_flops.magnitude) and peak_flops.magnitude > 0):
            raise ValueError(f"{hardware.name} has no finite positive compute rate ({peak_flops:~P})")

        if phase not in ("prefill", "decode"):
            raise ValueError("phase must be 'prefill' or 'decode'")
        validate_count(seq_len, "seq_len")
        validate_count(batch_size, "batch_size")
        validate_positive(efficiency, "efficiency")
        validate_range(efficiency, 0.0, 1.0, "efficiency")

        # 1. SRAM Capacity Constraint
        # Entire batch's KV Cache must fit in the 44GB on-wafer SRAM
        # Working set (activations for the current layer) must also fit, but KV cache dominates
        total_kv_bytes = model.get_kv_cache_size(seq_len, batch_size, bpp)

        # 10% headroom for the current layer's activation working set — small next
        # to KV at these batch sizes, but not free.
        total_memory_required = (total_kv_bytes * 1.1).to("GB")

        # Compare whole byte counts (11 x KV <= 10 x capacity): rounding the
        # requirement through decimal GB rejected a batch that exactly fills a
        # binary capacity (CS-3 R1 batch 128 of 44 GiB; fixed 2026-12-18).
        kv_bytes = total_kv_bytes.to("byte").magnitude
        capacity_bytes = hardware.memory.capacity.to("byte").magnitude
        feasible = 11 * round(kv_bytes) <= 10 * round(capacity_bytes)
        # Convert to dimensionless before reading the magnitude: GB / GiB left
        # unreduced overstated utilization by 2^30 / 10^9 = 7.4% (fixed 2026-09-15).
        utilization = (
            (total_memory_required / hardware.memory.capacity).to("dimensionless").magnitude
            if hardware.memory.capacity.magnitude > 0
            else 1.0
        )

        constraint_trace = []
        if feasible:
            constraint_trace.append(
                f"SRAM Wall: Passed. Required {total_memory_required.to('GB'):~P} (KV + 10% Overhead) <= Available {hardware.memory.capacity.to('GB'):~P} on {hardware.name}."
            )
        else:
            constraint_trace.append(
                f"SRAM Wall: FAILED. Required {total_memory_required.to('GB'):~P} (KV + 10% Overhead) > Available {hardware.memory.capacity.to('GB'):~P} on {hardware.name}."
            )

        # 2. Injection Bottleneck vs Compute Bottleneck per Layer
        # Weight streaming injects all layer parameters across the wafer link,
        # while arithmetic executes only active parameters per token (for MoE).
        layer_params = model.parameters / model.layers
        layer_active_params = model.effective_compute_parameters / model.layers
        layer_weight_bytes = layer_params.to(ureg.count).magnitude * bpp.magnitude * ureg.byte

        # Injection time (MemoryX -> WSE). Fall back to a calibrated default when
        # the registry entry is missing or zero — a zero injection bandwidth would
        # otherwise make the division below blow up.
        inj_bw = (
            hardware.interconnect.bandwidth_per_direction
            if hardware.interconnect
            else Q_(cal.FALLBACK_INTERCONNECT_BANDWIDTH_GB_S, "GB/s")
        )
        if inj_bw.magnitude == 0:
            inj_bw = Q_(cal.FALLBACK_INTERCONNECT_BANDWIDTH_GB_S, "GB/s")

        layer_injection_time = (layer_weight_bytes / inj_bw).to("ms")

        # Each weight injection serves the entire prompt or one new token per request.
        tokens_per_request = seq_len if phase == "prefill" else 1
        linear_work_per_request = calc_transformer_decode_flops(layer_active_params, tokens_per_request)
        if linear_work_per_request.magnitude <= 0:
            raise ValueError(
                f"{model.name} has no linear work per layer; the weight-streaming crossover needs positive parameters"
            )
        layer_flops = linear_work_per_request * batch_size
        if phase == "prefill":
            # Causal attention counts half the full square; query heads govern
            # compute even when GQA shares a smaller set of K/V heads.
            layer_flops += model.attention_matmul_flops(seq_len, seq_len / 2, batch_size) / model.layers
        layer_compute_time = (layer_flops / (peak_flops * efficiency)).to("ms") + hardware.dispatch_tax

        # True layer time is bounded by the slowest process: weight streaming
        # overlaps injection with compute, so per-layer latency is max(), not sum.
        if layer_compute_time >= layer_injection_time:
            bottleneck = "Compute-Bound"
            layer_time = layer_compute_time
        else:
            bottleneck = "Interconnect-Bandwidth-Bound"
            layer_time = layer_injection_time

        total_token_time = layer_time * model.layers
        tokens_produced = batch_size * tokens_per_request
        tps = (tokens_produced / total_token_time).to("1/s").magnitude if total_token_time.magnitude > 0 else 0.0

        # 3. Linear-work crossover in requests per batch, before attention and dispatch.
        optimal_batch = (layer_injection_time * peak_flops * efficiency) / linear_work_per_request
        # A finite but extreme rate (1e-320 or 1e308 TFLOP/s) still overflows
        # these in float arithmetic; refuse it rather than report inf or crash
        # (2026-12-18, Codex second re-audit F11).
        derived = (layer_compute_time.m_as("ms"), optimal_batch.to_base_units().magnitude)
        if not all(math.isfinite(v) for v in derived):
            raise ValueError(
                f"{hardware.name}'s compute rate {peak_flops:~P} overflows the weight-streaming model; "
                "use a physically plausible rate"
            )
        optimal_batch_int = max(1, int(optimal_batch.to_base_units().magnitude))

        # Short-circuit: if infeasible (SRAM overflow), report zero throughput
        if not feasible:
            tps = 0.0

        return WeightStreamingResult(
            feasible=feasible,
            constraint_trace=constraint_trace,
            throughput_tokens_per_sec=tps,
            bottleneck=bottleneck,
            layer_compute_time=layer_compute_time,
            layer_injection_time=layer_injection_time,
            optimal_batch_size=optimal_batch_int,
            wafer_memory_utilization=min(utilization, 1.0) if feasible else utilization,
        )


class TailLatencyModel(ForwardModel):
    """
    Analyzes queueing delays and P99 tail latency for deployed inference models.

    Models inference servers as M/M/c queues to determine if the deployment
    can sustain the target arrival rate while meeting strict SLA latency bounds.

    Approximations (deliberate, pedagogical):
    - ``p50_latency``/``p99_latency`` add the WAIT-time quantile to the MEAN
      service time. The true quantile of sojourn time (wait + service) is
      generally larger, because service time has its own variance.
    - Kingman's ``(cv^2 + 1)/2`` factor is derived for the MEAN wait (M/G/1);
      applying it to the P50/P99 wait quantiles is a further heuristic.
    Quote these fields as model estimates, not exact M/G/c percentiles.

    Literature Source:
    1. Dean & Barroso (2013), "The Tail at Scale."
    """

    requires = ("arrival_rate_qps", "service_latency_ms")
    produces = TailLatencyResult

    def solve(
        self, arrival_rate_qps: float, service_latency_ms: float, num_replicas: int = 1, service_time_cv: float = 1.0
    ) -> TailLatencyResult:
        """Solve for P50 and P99 tail latencies under variable load.

        Parameters
        ----------
        arrival_rate_qps : float
            Request arrival rate in queries per second.
        service_latency_ms : float
            Mean service time per request in milliseconds.
        num_replicas : int
            Positive integer number of server replicas (c in M/M/c).
        service_time_cv : float
            Coefficient of variation of service time (default 1.0 = exponential).
            When CV != 1, applies Kingman's M/G/1 correction factor
            (cv^2 + 1) / 2 to queue wait times, approximating M/G/c behavior.

        Returns
        -------
        TailLatencyResult
            Estimated P50/P99 service-plus-wait times in milliseconds, utilization,
            stability, and a dimensionless ratio of P99 wait to five service times.
            Unstable queues have infinite waits; the ratio is not a probability.

        See Also
        --------
        mlsysim.physics.serving.calc_queue_latency_mmc : Erlang-C wait quantiles.

        Notes
        -----
        Equation: mu = 1000/service_latency_ms and rho = ``arrivals/(c*mu)``.
        Erlang-C wait quantiles are multiplied by (CV^2+1)/2, then the mean
        service duration is added to each quantile.

        Assumptions: nonnegative arrivals, positive mean service time, positive
        replica count, Poisson arrivals, and identical replicas. CV must be
        nonnegative; CV=1 gives the exponential-service queue approximation.
        Excludes: true convolution of service and wait distributions, bursty
        arrivals, heterogeneous servers, and scheduler dynamics. The CV correction
        is an approximation for multiple servers, not an exact M/G/c quantile.

        References
        ----------
        Derivation: compose the Erlang-C queue-wait quantile with a fixed mean
        service time. The variability multiplier extends a mean-wait correction
        to quantiles as a modeling approximation.

        Examples
        --------
        >>> from mlsysim.solvers import TailLatencyModel
        >>> r = TailLatencyModel().solve(arrival_rate_qps=1, service_latency_ms=10)
        >>> bool(r.is_stable and r.p99_latency >= r.p50_latency)
        True
        """
        from ...core._validation import validate_nonnegative

        validate_nonnegative(service_time_cv, "service_time_cv")
        from ...physics import calc_queue_latency_mmc

        # Queueing theory works in rates: mean service time (ms) -> per-server
        # service rate mu (requests/s).
        service_rate_hz = 1000.0 / service_latency_ms if service_latency_ms > 0 else 0.0

        rho, p50_w, p99_w = calc_queue_latency_mmc(arrival_rate_qps, service_rate_hz, num_replicas)

        # Kingman's formula correction for M/G/c approximation:
        # W_q(M/G/c) ≈ W_q(M/M/c) * (cv² + 1) / 2
        # When cv=1 (exponential), the factor is 1.0 (no correction).
        if service_time_cv != 1.0:
            kingman_factor = (service_time_cv**2 + 1) / 2
            p50_w = p50_w * kingman_factor
            p99_w = p99_w * kingman_factor

        is_stable = rho < 1.0

        # P99 wait time exceeding 5x service latency signifies severe SLA risk
        slo_threshold = service_latency_ms * 5

        p99_w_ms = p99_w.m_as(ureg.millisecond)
        p50_w_ms = p50_w.m_as(ureg.millisecond)

        # SLO headroom: ratio of P99 wait to SLO threshold.
        # Values > 1.0 indicate SLO violation. This is a ratio, not a probability.
        slo_headroom_ratio = p99_w_ms / slo_threshold

        return TailLatencyResult(
            p50_latency=Q_(p50_w_ms + service_latency_ms, "ms"),
            p99_latency=Q_(p99_w_ms + service_latency_ms, "ms"),
            queue_utilization=rho,
            is_stable=is_stable,
            slo_headroom_ratio=slo_headroom_ratio,
        )


class InferenceScalingModel(ForwardModel):
    """
    Models inference-time compute scaling (Wall 12: Reasoning/CoT Cost).

    This model quantifies the cost of 'System-2 thinking' — inference-time
    compute scaling via chain-of-thought (CoT) reasoning, where the model
    generates K intermediate reasoning steps before producing the final answer.
    Each step incurs the full cost of autoregressive decoding.

    Literature Source:
    1. Wei et al. (2022), "Chain-of-Thought Prompting Elicits Reasoning in
       Large Language Models."
    2. Snell et al. (2024), "Scaling LLM Test-Time Compute Optimally Can Be
       More Effective Than Scaling Model Parameters."
    3. OpenAI (2024), "Learning to Reason with LLMs." (o1 reasoning model.)
    """

    requires = ("workload", "hardware")
    produces = InferenceScalingResult

    def solve(
        self,
        model: TransformerWorkload,
        hardware: HardwareNode,
        reasoning_steps: int = 8,
        context_length: int = 2048,
        precision: str = "fp16",
        efficiency: float = 0.5,
    ) -> InferenceScalingResult:
        """Solve for inference-time reasoning cost.

        Parameters
        ----------
        model : TransformerWorkload
            The language model used for reasoning.
        hardware : HardwareNode
            The target hardware node.
        reasoning_steps : int
            Nonnegative reasoning-step count K; each uses the declared token budget.
        context_length : int
            Positive fixed input context length in tokens.
        precision : str
            Weight and KV element precision, such as fp16 or int8.
        efficiency : float
            Compute efficiency fraction in (0, 1]; default 0.5.

        Returns
        -------
        InferenceScalingResult
            Total reasoning time, TDP-based energy per query in joules, and token counts.

        See Also
        --------
        ServingModel.solve : Prefill, decode, and memory feasibility.

        Notes
        -----
        Equation: generated_tokens = ``K*N_step``; T = TTFT + ``max(0, K*N_step - 1)*ITL``;
        energy = ``TDP*T`` when TDP is available, otherwise NaN joules (unknown power, not zero energy).
        N_step is the declared TOKENS_PER_REASONING_STEP calibration default.

        Assumptions: nonnegative reasoning-step count, fixed context for every
        decode step, and the batch-one ServingModel assumptions.
        Excludes: reasoning-quality prediction, growing contexts, verification
        work, measured power, and price. Feasibility is inherited from serving;
        a computed duration for an infeasible configuration is not deployable.

        References
        ----------
        Derivation: multiply a supplied step count by an assumed token budget
        and per-token latency, then add one prefill. Energy uses a TDP-time proxy;
        neither token budget nor power is a measured workload trace.

        Examples
        --------
        >>> from mlsysim import Hardware, Models
        >>> from mlsysim.solvers import InferenceScalingModel
        >>> solver = InferenceScalingModel()
        >>> a = solver.solve(Models.Language.Llama3_8B, Hardware.Cloud.H100, reasoning_steps=1)
        >>> b = solver.solve(Models.Language.Llama3_8B, Hardware.Cloud.H100, reasoning_steps=2)
        >>> bool(b.tokens_generated == 2*a.tokens_generated and b.total_reasoning_time > a.total_reasoning_time)
        True
        """
        validate_count(reasoning_steps, "reasoning_steps", minimum=0)
        # Use ServingModel internally to get per-step latency
        serving = ServingModel()
        serving_result = serving.solve(
            model=model,
            hardware=hardware,
            seq_len=context_length,
            batch_size=1,
            precision=precision,
            efficiency=efficiency,
        )

        # Inter-token latency (ITL) is the cost per generated token
        itl = serving_result.itl

        # Average tokens per reasoning step (heuristic — see core/calibration.py)
        tokens_per_step = cal.TOKENS_PER_REASONING_STEP
        total_tokens = reasoning_steps * tokens_per_step

        # At zero reasoning steps, retain the prompt-only prefill cost.
        ttft = serving_result.ttft
        t_step = tokens_per_step * itl
        total_reasoning_time = _request_latency(ttft, itl, total_tokens)

        # Cost estimate (based on hardware TDP and time)
        if hardware.tdp is not None:
            energy_j = (hardware.tdp * total_reasoning_time.to("s")).to("J")
        else:
            # Unknown power is not zero energy. NaN matches Engine and
            # DistributedModel, and the formatters refuse to print it
            # (red-team audit, 2026-12-10: TPUv7 reported 0 J per query).
            energy_j = Q_(float("nan"), "J")

        return InferenceScalingResult(
            total_reasoning_time=total_reasoning_time.to("ms"),
            ttft=ttft,
            itl=itl,
            tokens_generated=total_tokens,
            reasoning_steps=reasoning_steps,
            time_per_step=t_step.to("ms"),
            energy_per_query=energy_j,
            feasible=serving_result.feasible,
            serving_detail=serving_result,
        )


class BatchingOptimizer(BaseOptimizer):
    """
    Finds the maximum batch size that satisfies a P99 latency SLA.

    Searches the continuous batching design space using an M/M/c queueing
    model to find the optimal balance between throughput and tail latency.
    """

    requires = ("workload", "hardware", "sla_latency_ms")
    produces = BatchingOptimizerResult

    def solve(
        self,
        model: TransformerWorkload,
        hardware: HardwareNode,
        seq_len: int,
        sla_latency_ms: float,
        arrival_rate_qps: float,
        num_replicas: int = 1,
        precision: str = "fp16",
        efficiency: float = 0.5,
        max_search_batch: int = 256,
    ) -> BatchingOptimizerResult:
        """Determine the maximum batch size that satisfies a P99 latency SLA.

        Exhaustively scans batch sizes 1..``max_search_batch``. For each
        candidate ``b``, a request takes ``T = TTFT + ITL * (seq_len - 1)`` from
        ``ServingModel`` once admitted, and a replica completes one request every
        ``T / b``, the convention of ``ServingCapacityModel``. ``b`` caps concurrent
        requests; the replica does not wait for a batch to fill.
        A candidate is feasible when the model fits in memory, the M/M/c
        queue is stable, and ``T`` plus the P99 wait meets the SLA. Among feasible
        candidates the largest batch wins by the chosen objective; this is not
        a separate optimization of saturation throughput.

        Parameters
        ----------
        model : TransformerWorkload
            The model being served.
        hardware : HardwareNode
            The serving accelerator.
        seq_len : int
            Tokens generated per request, including the first output at TTFT.
        sla_latency_ms : float
            P99 latency SLA in milliseconds.
        arrival_rate_qps : float
            Aggregate request arrival rate in queries per second.
        num_replicas : int
            Number of serving replicas (the 'c' in M/M/c).
        precision : str
            Weight and KV element precision, such as fp16 or int8.
        efficiency : float
            Software efficiency factor in (0, 1].
        max_search_batch : int
            Upper bound of the batch-size search range.

        Returns
        -------
        BatchingOptimizerResult
            Best batch size, resulting throughput (tokens/s), P99 latency,
            and SLO headroom; ``is_feasible=False`` if no batch size works.

        See Also
        --------
        ServingModel.solve : Candidate service and capacity calculation.
        TailLatencyModel.solve : Queueing estimate.
        ServingCapacityModel.solve : Replica count for the same queue.

        Notes
        -----
        Equation: T(b) = TTFT(b) + ``(seq_len - 1)*ITL(b)``; P99 = T(b) + W99, where W99
        is the M/M/c wait at arrival rate qps and service time T(b)/b. Search maximizes b among memory-feasible, stable
        candidates whose estimated P99 is within sla_latency_ms.

        Assumptions: nonnegative arrivals, positive SLA and sequence length,
        positive integer replica count and search cap, fixed context, and T priced at the full cap b. seq_len is used as
        both prompt/context length and generated token count in this scenario.
        Excludes: growing KV contexts and dynamic
        scheduling. Returned max_throughput is offered ``qps*seq_len``, not a measured
        or independently optimized saturation capacity. No feasible candidate
        returns is_feasible=False, batch zero, and an infinite P99.

        References
        ----------
        Derivation: enumerate the integer batch domain, apply modeled capacity
        and latency constraints, and choose the largest admitted batch.

        Examples
        --------
        >>> from mlsysim import Hardware, Models
        >>> from mlsysim.solvers import BatchingOptimizer
        >>> r = BatchingOptimizer().solve(Models.Language.Llama3_8B, Hardware.Cloud.H100,
        ...     seq_len=8, sla_latency_ms=10000, arrival_rate_qps=1, max_search_batch=2)
        >>> bool(r.is_feasible and 1 <= r.best_batch_size <= 2)
        True
        """
        from ...core.optimization.registry import OptimizationRegistry

        validate_positive(sla_latency_ms, "sla_latency_ms")
        validate_nonnegative(arrival_rate_qps, "arrival_rate_qps")
        for name, count in (("num_replicas", num_replicas), ("max_search_batch", max_search_batch)):
            if isinstance(count, bool) or not isinstance(count, Integral) or count < 1:
                raise ValueError(f"{name} must be a positive integer")
        serving_model = ServingModel()
        tail_model = TailLatencyModel()

        def p99_ms(b: int) -> tuple[float, float]:
            """P99 request latency and the wait's share of five request times."""
            phase = serving_model.solve(
                model, hardware, seq_len=seq_len, batch_size=b, precision=precision, efficiency=efficiency
            )
            if not phase.feasible:
                return math.inf, math.inf
            # The queue sees a request every T/b of service; the request itself takes T.
            request_ms = _request_latency(phase.ttft, phase.itl, seq_len).m_as("ms")
            tail = tail_model.solve(arrival_rate_qps, request_ms / b, num_replicas)
            if not tail.is_stable:
                return math.inf, math.inf
            wait_ms = max(0.0, tail.p99_latency.m_as("ms") - request_ms / b)
            return request_ms + wait_ms, wait_ms / (5 * request_ms)

        def objective(b_array):
            """Prefer the largest feasible batch.

            Return -b for feasible batches and a penalty for memory-infeasible,
            unstable, or SLA-violating ones.
            """
            b = int(b_array[0])
            if p99_ms(b)[0] > sla_latency_ms:
                return 1e12  # Does not fit, unstable queue, or SLA violation

            # We want to maximize batch size (which maximizes valid throughput), so minimize -b
            return -b

        backend = OptimizationRegistry.get_backend("exhaustive")
        backend.compile(objective_fn=objective, ranges=[(1, max_search_batch)], grid_size=max_search_batch)
        opt_res = backend.solve()

        if not opt_res.feasible:
            return BatchingOptimizerResult(
                objective_value=0.0,
                best_config={"max_batch_size": 0},
                best_batch_size=0,
                max_throughput=0.0,
                p99_latency=Q_(math.inf, "ms"),
                slo_headroom_ratio=None,
                is_feasible=False,
                total_searched=max_search_batch,
            )

        best_b = int(opt_res.best_configuration["optimal_variable"])
        max_tps = arrival_rate_qps * seq_len

        # Resolve final exact metrics for the optimal batch size
        best_p99, wait_ratio = p99_ms(best_b)

        return BatchingOptimizerResult(
            objective_value=max_tps,
            best_config={"max_batch_size": best_b},
            best_batch_size=best_b,
            max_throughput=max_tps,
            p99_latency=Q_(best_p99, "ms"),
            slo_headroom_ratio=wait_ratio,
            is_feasible=True,
            total_searched=max_search_batch,
        )


__all__ = [
    "ServingModel",
    "ServingCapacityModel",
    "ContinuousBatchingModel",
    "WeightStreamingModel",
    "TailLatencyModel",
    "InferenceScalingModel",
    "BatchingOptimizer",
]
