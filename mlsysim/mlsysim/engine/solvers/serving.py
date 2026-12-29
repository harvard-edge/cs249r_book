"""How fast one accelerator answers LLM requests, and how many accelerators a service needs.

Start with ``ServingModel``. It counts two large uses of device memory.
Requests share the trained weights. Each request builds a *KV cache* of keys
and values from earlier tokens in each attention layer. Attention compares a
query with the keys and uses the scores to weight the values. The cache grows
with the sequence. Each request keeps its own cache,
except for a common opening that a server may keep once (prefix caching).

A request is answered in two phases that stress different parts of the chip.

*Prefill* reads the prompt, normally in one pass. Every token brings its own
arithmetic, but all of them share one read of the weights, so a prompt of more
than a few hundred tokens keeps the arithmetic units busy. It ends with the first
output token, and the time it takes is the TTFT, time to first token.

*Decode* writes the remaining tokens one at a time. Each needs very little
arithmetic, yet the weights are too large to keep next to the arithmetic units, so
the chip reads them from memory again for every token. Llama 3 8B in FP16 (two
bytes per parameter) holds 16.06 GB of weights. An H100 reads them in 4.79 ms at
3.35 TB/s and does the arithmetic for one token in about 0.03 ms. Even instant
arithmetic would leave the weight read on the critical path. The time between
successive tokens is the ITL, or inter-token latency.

Most of LLM serving follows from that gap. Batching shares one weight read among
many requests. Quantization makes the read shorter. Speculative decoding gets
several tokens from one read. Paged KV allocation makes room for a larger batch.

Four of the models build on one another. A P99 is the time that 99 of 100
requests beat; a replica is one copy of the model on its own device.

    ServingModel              one batch on one device: TTFT, ITL, and memory
    ContinuousBatchingModel   how many requests fit in memory together
    TailLatencyModel          response time including the wait in line
    ServingCapacityModel      the three above: replicas for a rate and a P99

Three more answer related questions.

    BatchingOptimizer         the largest batch for a fixed number of replicas
    InferenceScalingModel     what hidden reasoning tokens cost
    WeightStreamingModel      a wafer-scale chip that streams its weights

Import them from ``mlsysim.solvers``.
"""

from __future__ import annotations

import math
import warnings
from numbers import Integral
from typing import Optional

import pint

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
from ...physics.memory import calc_capped_exponential_scale, _storage_bytes
from ...hardware.types import HardwareNode
from .base import BaseOptimizer, ForwardModel
from ._decode import decode_step as _decode_step
from ...core._validation import (
    validate_count,
    validate_nonnegative,
    validate_positive,
    validate_range,
)
from mlsysim.core._rounding import exceeds, floor_count


def _validate_decoder(model: TransformerWorkload) -> None:
    """Decode needs a transformer whose work is measured per token."""
    if not isinstance(model, TransformerWorkload):
        raise TypeError("model must be a TransformerWorkload for autoregressive serving")
    if model.inference_flops is not None and model.inference_flops_tokens != 1:
        raise ValueError(f"{model.name}: autoregressive serving requires per-token inference_flops")


def _request_latency(ttft: Quantity, itl: Quantity, output_tokens: int) -> Quantity:
    """Return elapsed request time at a fixed inter-token latency.

    Prefill already produces the first output token, so N tokens need N - 1
    decode steps. With zero output tokens, only prefill remains.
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
    """Return the total prefill time and the time of its longest chunk.

    A chunk costs whichever takes longer, its arithmetic or one read of the
    weights and of the KV cache already built for earlier tokens. For a short prompt the read wins, and a few more tokens add no time: on an
    H100, Llama 3 8B takes 4.8 ms for 16 tokens and the same 4.8 ms for 128.
    From a few hundred tokens on, the arithmetic wins and time grows with length.

    Splitting a prompt repeats the weight read and the dispatch for each chunk.
    It buys short pauses: requests that are already decoding wait for one chunk
    instead of for the whole prompt.
    """
    peak = hardware.peak_for_precision(precision)
    validate_positive(peak, "prefill peak FLOP/s")
    validate_positive(hardware.memory.bandwidth, "prefill memory bandwidth")
    active = model.effective_compute_parameters
    # A mixture-of-experts token reads only the experts it is routed to. Different
    # tokens may pick different experts, so one token's share is a lower bound on
    # what a chunk reads.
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
        # A causal token attends to everything before it: the finished chunks in
        # full, and on average half of its own chunk.
        keys = offset + queries / 2 if causal else seq_len
        linear = calc_transformer_decode_flops(active, queries) * batch_size
        attention = model.attention_matmul_flops(queries, keys, batch_size)
        compute = ((linear + attention) / (peak * efficiency)).to("ms")
        # New tokens attend to every earlier token, so the chunk also reads the
        # keys and values already in the cache. A first chunk finds none.
        read = weight_read
        if offset:
            earlier = model.get_kv_cache_size(seq_len=offset, batch_size=batch_size, precision=precision)
            read = read + (earlier / hardware.memory.bandwidth).to("ms")
        # Reading and computing overlap, so take the longer. Launching the work
        # does not overlap with either, so add it.
        duration = max(compute, read) + hardware.dispatch_tax
        total += duration
        longest = max(longest, duration)
        offset += queries
    return total, longest


class ServingModel(ForwardModel):
    """
    Time to first token, time per token, and memory for one batch on one device.

    **The question.** Will this model answer quickly enough on this device, and
    does it fit?

    **The limit.** Each phase waits for the slower of two things: the arithmetic,
    or moving bytes out of memory. That is the roofline model (Williams et al.,
    2009). The two phases usually wait for opposite things, so it is applied twice.

    - *Prefill* usually waits for arithmetic. TTFT, the time to first token, then
      grows with the prompt length and with the batch.
    - *Decode* usually waits for memory. ITL, the time between tokens, is close to
      (weights + KV cache) / memory bandwidth.

    **A worked case.** Llama 3 8B in FP16 on an H100, with 2,048 tokens of context:

    | Batch | KV cache | ITL     | Tokens per s |
    |:------|:---------|:--------|:-------------|
    | 1     | 0.27 GB  | 4.87 ms | 205          |
    | 64    | 17.18 GB | 9.92 ms | 6,450        |

    Sixty-four requests share one read of the 16.06 GB of weights, so throughput
    rises 31 times while each user waits only twice as long per token. The cost is
    the KV cache, which every request brings along and every step must read.

    **What it leaves out.** Queueing (see ``TailLatencyModel``), network time inside
    a multi-GPU replica, and the memory a serving engine reserves for itself. The
    model lets reads and arithmetic overlap perfectly and lets memory reach its
    datasheet bandwidth. Expect a real system to be slower.

    **When to doubt it.** If the measured ITL is far above the estimate at batch 1,
    look at launch overhead per layer (``layer_overhead_ms``). If it is far above
    only at large batches, compare the KV cache in use with ``kv_cache_size``.

    See Pope et al. (2023) for the two phases, Agrawal et al. (2024) for chunked
    prefill, and Patel et al. (2024) and Zhong et al. (2024) for running the phases
    on separate devices.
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
        """Estimate first-token time, inter-token latency, and memory for one batch.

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
            work, with one weight read, one read of the earlier KV cache and one dispatch
            per chunk. ``decode_stall_bound`` reports the slowest
            single chunk that can interfere with ongoing decode iterations, or zero when decode
            has its own device. It is not a full scheduler simulation.
        causal : bool, default: True
            Apply causal triangular self-attention masking during prefill
            (``2 * L * d_attn * B * S^2`` at zero cached prefix) rather than full
            bidirectional attention. Cached prefixes and chunks require causal masking
            because later tokens must leave earlier keys and values unchanged.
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
        + layers * layer_overhead_ms in milliseconds. F_step includes linear work and both
        attention matrix products. W counts resident weight bytes and KV covers all requests.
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
        across chunks. A chunk also reads the KV cache of the tokens before it, once.
        Activation traffic and writes of new KV entries are left out, and so is the
        draft model's own prefill, which would add to TTFT.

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

        _validate_decoder(model)
        if draft_model is not None:
            _validate_decoder(draft_model)
        if not isinstance(network_bandwidth, pint.Quantity):
            raise TypeError("network_bandwidth must be a quantity with bandwidth units such as GB/s")

        limit = getattr(model, "context_length", None)
        if limit and seq_len > limit:
            warnings.warn(
                f"seq_len ({seq_len}) exceeds the {limit}-token context of {model.name}. "
                "The time and memory are extrapolated, and the model was not trained for this length.",
                stacklevel=2,
            )
        validate_count(seq_len, f"seq_len ({seq_len})")
        validate_count(batch_size, f"batch_size ({batch_size})")
        validate_range(efficiency, 1e-9, 1.0, "efficiency")
        validate_count(cached_prefix_len, "cached_prefix_len", minimum=0)
        if not causal and (cached_prefix_len or prefill_chunk_tokens is not None):
            raise ValueError(
                "cached and chunked prefill need causal attention: with bidirectional attention, "
                "every token's state depends on the tokens after it"
            )
        if cached_prefix_len >= seq_len:
            raise ValueError(f"cached_prefix_len ({cached_prefix_len}) must be < seq_len ({seq_len})")
        validate_range(draft_acceptance_rate, 0.0, 1.0, "draft_acceptance_rate")
        if prefill_chunk_tokens is not None:
            validate_count(prefill_chunk_tokens, "prefill_chunk_tokens")
        validate_positive(network_bandwidth.to("B/s"), "network_bandwidth")
        validate_positive(hardware.memory.capacity, "prefill memory capacity")
        validate_positive((decode_hardware or hardware).memory.capacity, "decode memory capacity")
        validate_nonnegative(layer_overhead_ms, "layer_overhead_ms")

        # Phase 1: prefill, on ``hardware``.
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
            prefill_chunk_time = longest_chunk
            # On its own device, decode keeps running while a prompt is processed.
            decode_stall_bound = longest_chunk if decode_hardware is None else 0 * longest_chunk

        # A cached prefix saves arithmetic, not memory: decode still attends to it,
        # so its keys and values stay resident.
        kv_cache_bytes = model.get_kv_cache_size(seq_len=seq_len, batch_size=batch_size, precision=bpp)

        # Prefill wants arithmetic and decode wants bandwidth, so some systems give
        # each phase its own device. The price is moving the KV cache between them.
        # The model charges that move to the first token, as if the decode device
        # delivers it.
        if decode_hardware:
            t_transfer = (kv_cache_bytes / network_bandwidth).to("ms")
            t_prefill += t_transfer
            decode_hw = decode_hardware
        else:
            decode_hw = hardware

        # Phase 2: decode. One step reads the weights once for the whole batch, reads
        # every request's KV cache, and gives each request one token. The step time
        # is therefore the time between tokens.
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

        # Decode wastes arithmetic while it waits for weights. Speculation spends that
        # idle arithmetic: a small draft model guesses K tokens, and the large model
        # checks all of them during a single read of its weights. It pays when the
        # draft is much smaller than the target and guesses well.
        if draft_model:
            # The draft model keeps a KV cache of its own.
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

            # The K guesses depend on each other, so the draft makes them one at a time.
            K = cal.SPECULATIVE_GAMMA
            t_draft_phase = t_draft_token * K

            # Checking K guesses takes K + 1 positions. The extra one gives the token
            # that follows if every guess is right (Leviathan et al., Algorithm 1).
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

            # A wrong guess discards the ones after it, so divide by the number of
            # tokens expected to survive, not by K + 1.
            t_decode_per_token = (t_draft_phase + t_verify) / expected_tokens

        # Does it fit? Each device needs the weights and the KV cache of the full
        # batch. The times above are reported either way, so read ``feasible`` first.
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
    How many replicas a service needs to meet a traffic rate and a P99 latency.

    **The question.** Requests arrive at some rate, and 99 of every 100 must
    finish within a deadline. How many accelerators does that take?

    **The tension.** Sharing a weight read can raise throughput until arithmetic
    or cache traffic limits each step. Larger batches can also take longer to run,
    leaving less of the deadline for waiting in line.

    **The method.** Memory caps the batch (``ContinuousBatchingModel``). For each
    batch size under that cap, ``ServingModel`` gives the run time and
    ``TailLatencyModel`` gives the wait for a number of replicas. The answer is
    the fewest replicas that meet the deadline, and among those the largest batch.

    **A worked case.** Llama 3 8B on H100s, 20 requests per second, 2,048 tokens of
    context, 256 of them generated, and a P99 target of 5 s: three replicas at batch 32.
    The estimated run time is 3.79 s and the P99 queue wait is 0.79 s. The replicas
    are 79% busy; the idle fifth is what keeps the wait short.

    **The server it describes.** Continuous batching: a request starts as soon as
    any slot is free, and every request runs at the speed of a full batch.
    A server that admits requests only at batch boundaries can miss this
    deadline because a late arrival may wait for the entire batch.

    **What it leaves out.** Traffic that varies over the day, imperfect load
    balancing, and the pauses that new prompts cause for requests already
    decoding. Size for the peak rate, not for the daily average.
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
        2. ``ServingModel`` gives TTFT for the prompt and ITL at the mean request
           length, for each candidate batch. The batch emits its first tokens at TTFT and its last after
           another ``output_tokens - 1`` intervals.
        3. ``TailLatencyModel`` (M/M/c) adds the P99 queue wait at each
           candidate replica count.

        Estimated P99 = run time at the 99th-percentile length + P99 queue wait.
        This sum approximates the response percentile. The longest requests need
        not be the ones that wait longest. Per-replica capacity in requests per
        second is the active batch size divided by batch time in seconds.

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
        Candidate P99 adds the queue wait to the run time of a request at the
        99th percentile of length, which equals T when every request is alike. That run
        time assumes a batch in which every request is as long, so it is an upper estimate; such
        a batch need not fit in memory. The plan minimizes replicas across admitted batch
        sizes, preferring the larger batch on ties.

        Assumptions: identical replicas, continuous batching, replies of one length, prompts of
        capped exponential length,
        Poisson arrivals, and the service-variability approximation in TailLatencyModel.
        Prefill and decode run in sequence. Prefill charges at least one token
        after subtracting the reply from the request length. The tail estimate
        puts long requests together. Shorter neighbors would reduce cache traffic.
        Every step reads the final context, which can overstate early decode time
        when a long reply accounts for most of the cache.
        Excludes: phase overlap, routing overhead, growing contexts, admission transients,
        and runtime workspace. Feasibility is conditional on these assumptions;
        reaching max_replicas without meeting the SLA returns feasible=False.

        References
        ----------
        Derivation: a batch completes B requests in T seconds, including prefill.
        The queue uses T/B seconds of service per request. Each request in that
        batch experiences its own run time plus its estimated queue wait.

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
        if isinstance(target_p99_latency_ms, pint.Quantity):
            raise TypeError("target_p99_latency_ms must be a number in milliseconds without units")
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
            fixed_request_tokens=output_tokens if mean_request_tokens is not None else 0,
            max_batch_size=max_batch_size,
            precision=precision,
            efficiency=efficiency,
        )
        # Round the mean length down, so the batch priced here is one that was admitted.
        seq_len = max(1, int(batching.mean_request_tokens))
        # One request in a hundred is longer than this. With no mean given, all are max_seq_len.
        # The reply length is fixed, so only the prompt varies.
        tail_len, mean_prompt = seq_len, batching.mean_request_tokens - output_tokens
        if mean_prompt > 0:
            longest_prompt = max_seq_len - output_tokens
            scale = calc_capped_exponential_scale(mean_prompt, longest_prompt)
            tail_len = max(seq_len, output_tokens + math.ceil(min(longest_prompt, scale * math.log(100))))

        def price_batch(batch: int) -> tuple[ServingResult, Quantity, Quantity]:
            def phases(length: int) -> ServingResult:
                return ServingModel().solve(
                    model=model,
                    hardware=hardware,
                    seq_len=length,
                    batch_size=batch,
                    precision=precision,
                    efficiency=efficiency,
                )

            # Prefill reads only the prompt: the reply does not exist yet. Decode
            # and memory are priced at the full length, where both are largest.
            def run(length: int) -> tuple[ServingResult, Quantity]:
                prompt = max(1, length - output_tokens)
                serving = phases(length).model_copy(update={"ttft": phases(prompt).ttft})
                return serving, _request_latency(serving.ttft, serving.itl, output_tokens).to("ms")

            serving, base = run(seq_len)
            return serving, base, base if tail_len == seq_len else run(tail_len)[1]

        active_batch = max(1, batching.max_active_requests)
        serving, base_request_latency, tail_latency = price_batch(active_batch)
        # Run time and memory only grow with the batch, so bisection finds the
        # largest batch that could meet the deadline with no line at all.
        if active_batch > 1 and (not serving.feasible or tail_latency.magnitude > target_p99_latency_ms):
            low, high = 1, active_batch - 1
            while low < high:
                mid = (low + high + 1) // 2
                phase, _, latency = price_batch(mid)
                if phase.feasible and latency.magnitude <= target_p99_latency_ms:
                    low = mid
                else:
                    high = mid - 1
            active_batch = low
            serving, base_request_latency, tail_latency = price_batch(active_batch)

        # More replicas cannot help a request that outgrows one of them.
        longest = ServingModel().solve(
            model=model,
            hardware=hardware,
            seq_len=max_seq_len,
            batch_size=1,
            precision=precision,
            efficiency=efficiency,
        )
        # Memory is handed out in whole pages, so the request must fit after rounding up.
        longest_paged = ContinuousBatchingModel().solve(
            model=model,
            hardware=hardware,
            max_seq_len=max_seq_len,
            precision=precision,
            efficiency=efficiency,
        )
        if not (serving.feasible and batching.feasible and longest.feasible and longest_paged.feasible):
            return ServingCapacityResult(
                feasible=False,
                constraint_trace=[
                    f"Serving Capacity: infeasible before queueing. One {max_seq_len}-token request needs "
                    f"{longest.total_memory_required:~.1f} with the weights, in whole pages; {hardware.name} holds "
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
                tail_request_latency=tail_latency,
                queue_wait_p99=Q_(float("inf"), "ms"),
                active_batch_size=0,
                ttft=serving.ttft,
                itl=serving.itl,
                bottleneck="Memory",
            )

        def size_batch(
            batch: int, phase: ServingResult, base: Quantity, longest_run: Quantity, limit: int
        ) -> ServingCapacityResult:
            # The queue sees a request every T/B seconds of service, at the mean
            # length. The P99 belongs to a long request, which runs longer than T.
            per_replica_qps = batch / base.m_as("s")
            service_ms = base.magnitude / batch
            run_ms = longest_run.magnitude

            def wait_ms(replicas: int) -> float:
                tail = TailLatencyModel().solve(
                    arrival_rate_qps=qps,
                    service_latency_ms=service_ms,
                    num_replicas=replicas,
                    service_time_cv=service_time_cv,
                )
                return max(0.0, tail.p99_latency.m_as("ms") - service_ms) if tail.is_stable else math.inf

            # The wait only falls as replicas are added. Double until it is short
            # enough, then bisect.
            low = high = limit
            if run_ms <= target_p99_latency_ms:
                low = high = 1
                while high < limit and run_ms + wait_ms(high) > target_p99_latency_ms:
                    low = high + 1
                    high = min(2 * high, limit)
                while low < high:
                    mid = (low + high) // 2
                    if run_ms + wait_ms(mid) <= target_p99_latency_ms:
                        high = mid
                    else:
                        low = mid + 1
            replicas = low
            wait = wait_ms(replicas)
            p99 = run_ms + wait
            capacity = replicas * per_replica_qps
            feasible = p99 <= target_p99_latency_ms
            if feasible:
                bottleneck = "Feasible"
            elif run_ms > target_p99_latency_ms:
                bottleneck = "Base Latency"
            else:
                bottleneck = "Capacity" if math.isinf(wait) else "Tail Latency"

            return ServingCapacityResult(
                feasible=feasible,
                constraint_trace=[
                    f"Serving Capacity: {replicas} replicas at batch {batch} provide {capacity:.2f} QPS "
                    f"for target {qps:.2f} QPS at utilization {qps / capacity:.2%}.",
                    f"Tail Latency: run time {base:~P} at the mean length, {longest_run:~P} at the 99th percentile; estimated P99 {p99:.3f} ms "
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
                tail_request_latency=longest_run,
                queue_wait_p99=Q_(wait, "ms"),
                active_batch_size=batch,
                ttft=phase.ttft,
                itl=phase.itl,
                bottleneck=bottleneck,
            )

        best = size_batch(active_batch, serving, base_request_latency, tail_latency, max_replicas)
        for batch in range(active_batch - 1, 0, -1):
            if best.feasible and best.required_replicas == 1:
                break
            # Larger batches win ties. A smaller batch must use fewer replicas
            # to improve on a feasible plan.
            limit = best.required_replicas - 1 if best.feasible else max_replicas
            plan = size_batch(batch, *price_batch(batch), limit)
            if plan.feasible or (not best.feasible and plan.estimated_p99_latency < best.estimated_p99_latency):
                best = plan
        return best


class ContinuousBatchingModel(ForwardModel):
    """
    How many requests fit in memory together, and what that does to throughput.

    **The question.** How many requests can share a weight read before their
    caches fill memory? Each extra request adds arithmetic and cache reads,
    so throughput can level off before memory fills.

    **The two allocators.** A server does not know how long an answer will be. A
    *static* allocator plans for the worst and reserves ``max_seq_len`` tokens for
    every request. *Paged* allocation (Kwon et al., 2023) hands out small blocks as
    a request grows, so it wastes at most part of one block per request.

    **A worked case.** Llama 3 8B in FP16 on an H100, with requests of 1,024 tokens
    on average and at most 8,192, and ``max_batch_size`` raised to 1,024 so that
    memory sets the limit:

    | Allocator | Requests | Reserved unused | Tokens per s |
    |:----------|:---------|:----------------|:-------------|
    | Static    | 65       | 87.5%           | 8,786        |
    | Paged     | 516      | 0.8%            | 20,261       |

    Paging admits 7.9 times as many requests but yields only 2.3 times the
    throughput. By then the step spends most of its time reading KV cache, which
    requests do not share, rather than weights, which they do.

    **Measured systems** show the same gap on other workloads. Kwon et al. found that 20.4% to 38.2% of KV memory
    held actual tokens under contiguous allocators, and 96.3% under vLLM (Fig. 2).

    **What it leaves out.**

    - Fragmentation between slots. Kwon et al. attribute 8.9% of memory to it and
      other overhead in the static case ("Orca (Max)"), so the static count here is
      optimistic.
    - Growth over time. We budget the average page count at completion.
      Growing requests may use fewer pages, but long ones can exceed the budget.
    - The scheduler. Lengths follow an exponential distribution cut off at
      ``max_seq_len`` (``calc_capped_exponential_scale``), not a recorded trace.

    Continuous batching lets requests join and leave between steps (Yu et al. (2022)).
    This calculation counts slots without simulating those decisions.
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
        fixed_request_tokens: int = 0,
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
          (``calc_expected_paged_kv_tokens``). Larger pages usually waste more, but a
          page size that divides the request length wastes nothing.
        - Both counts are capped by ``max_batch_size``. When the cap binds for
          both allocators, allocation policy cannot change throughput.
        - **Throughput**: each step streams weights plus filled KV tokens
          (reserved but empty slots are not read). Step latency is the larger
          of compute and memory time, plus the layer tax, using the same
          accounting as ServingModel. Tokens/s is ``N / t_step``; paging's
          throughput gain can saturate at the compute ceiling.
        - **TTFT** prices B = ``max_batch_size`` prompts of S = ``max_seq_len`` tokens.
          Linear work is ``2*P_active*B*S`` FLOPs. For L layers and H query heads
          of width d, causal attention adds ``2*L*H*d*B*S^2`` FLOPs. With
          ``causal=False`` it adds ``4*L*H*d*B*S^2`` instead. Time is the larger
          of compute time and one active-weight read, plus dispatch.

        Parameters
        ----------
        model : TransformerWorkload
            Autoregressive model with a per-token work estimate.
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
        fixed_request_tokens : int, default: 0
            Tokens that every request holds, such as a reply of one length. Only the rest
            of the request varies in length.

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

        _validate_decoder(model)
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
        # Prefill is priced for the largest batch and the longest prompt, the worst case.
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

        # Count memory in tokens: how many tokens' keys and values fit beside the weights?
        kv_bytes_per_token = model.get_kv_cache_size(seq_len=1, batch_size=1, precision=bpp)
        budget_tokens = (max_memory_for_kv / kv_bytes_per_token).to_base_units().magnitude

        # Static: every request takes a full-length slot, used or not. Round down,
        # because part of a slot admits nobody.
        static_capacity = floor_count(budget_tokens / max_seq_len)
        static_requests = min(static_capacity, max_batch_size)
        static_frag = 1.0 - mean_request_tokens / max_seq_len

        # Paged: a request takes whole blocks for the tokens it has, so only its last
        # block is partly empty.
        paged_tokens_per_request, paged_frag = calc_expected_paged_kv_tokens(
            mean_request_tokens, max_seq_len, page_size_tokens=page_size, fixed_tokens=fixed_request_tokens
        )
        pool_blocks = floor_count(budget_tokens / page_size)
        paged_capacity = floor_count(pool_blocks * page_size / paged_tokens_per_request)
        active_requests = min(paged_capacity, max_batch_size)

        def decode_step(n_requests: int) -> Quantity:
            # An empty slot costs space, not time: only filled entries are read.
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

        # Each step gives every request one token.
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
        elif mean_request_tokens == fixed_request_tokens:
            lengths = f"every request holds {mean_request_tokens:,.0f} tokens"
        elif fixed_request_tokens:
            lengths = (
                f"mean {mean_request_tokens:,.0f} tokens, of which {fixed_request_tokens:,} in every request "
                f"and the rest exponential up to max_seq_len={max_seq_len}"
            )
        else:
            lengths = f"mean {mean_request_tokens:,.0f} tokens, exponential up to max_seq_len={max_seq_len}"
        speedup_str = "unbounded (static fits no request)" if math.isinf(speedup) else f"{speedup:.2f}x"
        constraint_trace.append(
            f"Batching Wall: request lengths {lengths}. Static max-length reservation fits "
            f"{static_requests} requests ({static_frag:.1%} of each reservation unused); "
            f"{page_size}-token pages fit {active_requests} ({paged_frag:.1%} of the space in them unused); "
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
    Inference on a wafer-scale chip that keeps activations and streams the weights.

    **The question.** A GPU keeps the weights in memory. A wafer-scale system such
    as the Cerebras CS-3 can instead keep the KV cache in on-chip SRAM and send in
    the weights, one layer at a time, from external storage. What limits it then?

    **The limit.** Each layer waits for both weight delivery and computation,
    including dispatch. The estimate assumes on-chip memory can supply activations
    and cached keys and values fast enough to keep up.

    **A worked case.** Llama 3 70B in FP16 with 2,048 tokens of context uses
    the Cerebras wafer's sparse FP16 peak for arithmetic. A layer's
    weights take 11.8 ms to arrive, and the wafer needs 0.00003 ms of arithmetic per
    request plus 0.001 ms to launch the layer.
    At batch 1 that gives 1.1 tokens per second. Four requests share the same
    stream and give 4.2. Only a batch of hundreds of thousands would keep the
    arithmetic busy (``optimal_batch_size``), and SRAM fills up long before that.

    **What it leaves out.** Decode attention arithmetic and link contention.
    If the link falls short of its rated bandwidth, weight delivery takes longer.

    See Lie et al. (2022), "Cerebras Architecture Deep Dive."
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
            only a sparse rate. Default: ``precision``.

        Returns
        -------
        WeightStreamingResult
            Layer compute/injection times, throughput in tokens/s, memory
            utilization, optimal linear-work batch, and feasibility. Feasibility
            checks KV state plus the declared activation allowance only.

        Notes
        -----
        Equation: ``T_layer = max(W_layer/BW_inject, F_layer/(eta*peak)+dispatch)``.
        T_step = ``layers*T_layer``. Divide all weight bytes by the layer count for
        W_layer, but only active parameters by the layer count for P_layer.
        Decode uses ``2P_layer*B`` FLOPs. Prefill adds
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
            # so a misspelled key fails instead of silently using another rate.
            peak_flops = hardware.peak_for_precision(compute_precision, strict=True)
            if peak_flops is None:
                raise ValueError(
                    f"compute_precision={compute_precision!r} names no rate registered for {hardware.name}"
                )
        else:
            peak_flops = hardware.peak_for_precision(precision)
        # model_copy(update=...) skips the schema check, so a hand-built
        # device can still carry a zero, negative, or nonfinite rate.
        if not (math.isfinite(peak_flops.magnitude) and peak_flops.magnitude > 0):
            raise ValueError(f"{hardware.name} has no finite positive compute rate ({peak_flops:~P})")

        if phase not in ("prefill", "decode"):
            raise ValueError("phase must be 'prefill' or 'decode'")
        validate_count(seq_len, "seq_len")
        validate_count(batch_size, "batch_size")
        validate_positive(efficiency, "efficiency")
        validate_range(efficiency, 0.0, 1.0, "efficiency")

        # The KV cache of the whole batch has to stay on the wafer.
        total_kv_bytes = model.get_kv_cache_size(seq_len, batch_size, bpp)

        # Add a tenth for the activations of the layer being computed.
        total_memory_required = (total_kv_bytes * 1.1).to("GB")

        # Compare whole bytes (11 x KV <= 10 x capacity). In decimal GB, rounding
        # rejects a batch that exactly fills a binary capacity such as 44 GiB.
        kv_bytes = total_kv_bytes.to("byte").magnitude
        capacity_bytes = hardware.memory.capacity.to("byte").magnitude
        feasible = 11 * round(kv_bytes) <= 10 * round(capacity_bytes)
        # Reduce GB / GiB before reading the magnitude; the ratio is off by 7.4% otherwise.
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

        # A mixture-of-experts layer sends in every expert but computes with only
        # the ones each token is routed to.
        layer_params = model.parameters / model.layers
        layer_active_params = model.effective_compute_parameters / model.layers
        layer_weight_bytes = layer_params.to(ureg.count).magnitude * bpp.magnitude * ureg.byte

        # Time to bring one layer onto the wafer. A device without a listed link
        # gets a default speed.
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

        # The next layer arrives while this one computes, so take the longer, not the sum.
        if layer_compute_time >= layer_injection_time:
            bottleneck = "Compute-Bound"
            layer_time = layer_compute_time
        else:
            bottleneck = "Interconnect-Bandwidth-Bound"
            layer_time = layer_injection_time

        total_token_time = layer_time * model.layers
        tokens_produced = batch_size * tokens_per_request
        tps = (tokens_produced / total_token_time).to("1/s").magnitude if total_token_time.magnitude > 0 else 0.0

        # The batch at which arithmetic takes as long as delivery. Past it, more
        # requests no longer ride along for free.
        optimal_batch = (layer_injection_time * peak_flops * efficiency) / linear_work_per_request
        # A finite but extreme rate (1e-320 or 1e308 TFLOP/s) overflows here.
        # Refuse it rather than report infinity.
        derived = (layer_compute_time.m_as("ms"), optimal_batch.to_base_units().magnitude)
        if not all(math.isfinite(v) for v in derived):
            raise ValueError(
                f"{hardware.name}'s compute rate {peak_flops:~P} overflows the weight-streaming model; "
                "use a physically plausible rate"
            )
        optimal_batch_int = max(1, floor_count(optimal_batch.to_base_units().magnitude))

        # A batch that does not fit produces nothing.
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
    Median and P99 response times for requests sharing a queue.

    **The question.** A server can handle 10 requests per second and receives 9.
    It keeps up, so why are some users waiting four seconds?

    **The limit.** Requests do not arrive evenly. When several arrive together, the
    later ones wait, and a busy server has little spare time to clear the line.
    The mean wait with one server grows as utilization / (1 - utilization), so the last few percent of
    utilization cost the most. With one server and 100 ms of service:

    | Utilization | P99     |
    |:------------|:--------|
    | 50%         | 0.88 s  |
    | 80%         | 2.29 s  |
    | 90%         | 4.60 s  |
    | 99%         | 46.05 s |

    **Pooling helps.** Ten servers sharing one line at the same 90% reach a P99 of
    0.52 s instead of 4.60 s, because a request waits only when all ten are busy.

    **How far to trust it.** This is the M/M/c queue: random (Poisson) arrivals, c
    servers, one line. Two shortcuts keep it simple, and both are approximations:

    - The P50 and P99 add a quantile of the *wait* to the *mean* service time. When
      service times vary, the true P99 is usually higher.
    - Kingman's factor (cv^2 + 1) / 2 adjusts for service times that vary more or
      less than exponential ones. It is derived for the mean wait and applied here
      to the quantiles as well.

    Bursts beyond those predicted by Poisson arrivals can lengthen waits. Dean and
    Barroso (2013), "The Tail at Scale," explain why the tail matters.
    """

    requires = ("arrival_rate_qps", "service_latency_ms")
    produces = TailLatencyResult

    def solve(
        self, arrival_rate_qps: float, service_latency_ms: float, num_replicas: int = 1, service_time_cv: float = 1.0
    ) -> TailLatencyResult:
        """Estimate median and P99 response times, including mean service time.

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

        # Queueing formulas work in rates: a 100 ms request is 10 requests per second.
        service_rate_hz = 1000.0 / service_latency_ms if service_latency_ms > 0 else 0.0

        rho, p50_w, p99_w = calc_queue_latency_mmc(arrival_rate_qps, service_rate_hz, num_replicas)

        # Regular service times shorten the line. By this estimate, identical
        # requests (cv = 0) wait half as long as exponential ones (cv = 1).
        if service_time_cv != 1.0:
            kingman_factor = (service_time_cv**2 + 1) / 2
            p50_w = p50_w * kingman_factor
            p99_w = p99_w * kingman_factor

        is_stable = exceeds(1.0, rho)

        # Rule of thumb: a P99 wait beyond five service times is a service in trouble.
        slo_threshold = service_latency_ms * 5

        p99_w_ms = p99_w.m_as(ureg.millisecond)
        p50_w_ms = p50_w.m_as(ureg.millisecond)

        # Above 1.0, the wait exceeds that rule. This is a ratio, not a probability.
        slo_headroom_ratio = p99_w_ms / slo_threshold

        return TailLatencyResult(
            p50_latency=Q_(p50_w_ms + service_latency_ms, "ms"),
            p99_latency=Q_(p99_w_ms + service_latency_ms, "ms"),
            # The offered load, which passes one when requests outrun the replicas.
            queue_utilization=arrival_rate_qps * service_latency_ms / 1000 / num_replicas,
            is_stable=is_stable,
            slo_headroom_ratio=slo_headroom_ratio,
        )


class InferenceScalingModel(ForwardModel):
    """
    The time and energy a model spends when it reasons before it answers.

    **The question.** A reasoning model writes intermediate steps that the user may
    never see. What does that thinking cost?

    **The limit.** Every hidden token is decoded one at a time, like a visible one.
    Each step after the first therefore adds the same amount, and the prompt soon
    stops mattering. For Llama 3 8B on an H100 with a 2,048-token prompt and 50
    tokens per step:

    | Steps | Time   | Energy  |
    |:------|:-------|:--------|
    | 0     | 0.07 s | 48 J    |
    | 8     | 2.01 s | 1,409 J |
    | 32    | 7.86 s | 5,504 J |

    **What it leaves out.** Whether the answer improves. Energy is the rated board
    power (TDP) times the run time, so it is an estimate and not a measurement. The
    context is held fixed, although real reasoning lengthens it with every step.

    See Wei et al. (2022) on chain-of-thought prompting and Snell et al. (2024) on
    when extra inference compute beats a larger model.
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
        """Estimate time and energy for a reasoning budget after one prompt.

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
        Derivation: Steps times tokens per step gives the reasoning budget.
        Prefill supplies the first token. Only later tokens add decode intervals.
        A zero budget still pays for prefill. Energy assumes rated power throughout.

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
        serving = ServingModel()
        serving_result = serving.solve(
            model=model,
            hardware=hardware,
            seq_len=context_length,
            batch_size=1,
            precision=precision,
            efficiency=efficiency,
        )

        itl = serving_result.itl

        # An assumed step length, set in engine/calibration.py.
        tokens_per_step = cal.TOKENS_PER_REASONING_STEP
        total_tokens = reasoning_steps * tokens_per_step

        # Without reasoning steps the model still has to read the prompt.
        ttft = serving_result.ttft
        t_step = tokens_per_step * itl
        total_reasoning_time = _request_latency(ttft, itl, total_tokens)

        if hardware.tdp is not None:
            energy_j = (hardware.tdp * total_reasoning_time.to("s")).to("J")
        else:
            # Unknown power is not zero energy. The formatters refuse to print NaN.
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
    The largest batch that still meets a P99 latency target.

    **The question.** For a fixed number of replicas and a known request rate, how
    far can the batch grow before the slowest 1% of requests miss the deadline?

    **The method.** Try every batch size. Each one gives a run time
    (``ServingModel``) and a wait (``TailLatencyModel``). Keep the largest whose sum
    meets the deadline and whose KV cache fits. For Llama 3 8B on one H100 with
    512-token prompts, 512-token replies, 5 requests per second, and a 5 s target,
    the answer is 54.

    ``seq_len`` is both the prompt and the reply length. Decode and memory are priced
    with the KV cache of the finished request, which is the most it will hold.

    Run time is that of a full batch, the slowest case. At a low request rate the
    batch is often part empty and requests finish sooner. ``max_throughput`` is the
    offered load, not the most the replicas could serve.

    Use ``ServingCapacityModel`` when the number of replicas is the unknown.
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
            Prompt tokens per request, and also the number of tokens generated.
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
            Largest feasible batch, offered output tokens per second, and estimated P99.
            ``slo_headroom_ratio`` divides P99 queue wait by five request run times.
            If no batch meets the deadline, ``is_feasible`` is false.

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

        Assumptions: positive arrival rate, SLA and sequence length,
        positive integer replica count and search cap, and T priced at the full cap b. Prefill covers seq_len tokens; decode and
        memory use the finished context of ``2*seq_len``.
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
        validate_positive(arrival_rate_qps, "arrival_rate_qps")
        for name, count in (("num_replicas", num_replicas), ("max_search_batch", max_search_batch)):
            if isinstance(count, bool) or not isinstance(count, Integral) or count < 1:
                raise ValueError(f"{name} must be a positive integer")
        serving_model = ServingModel()
        tail_model = TailLatencyModel()

        def p99_ms(b: int) -> tuple[float, float]:
            """P99 request latency and the wait's share of five request times."""
            prompt, phase = (
                serving_model.solve(
                    model, hardware, seq_len=length, batch_size=b, precision=precision, efficiency=efficiency
                )
                for length in (seq_len, 2 * seq_len)  # the prompt alone, then with its reply
            )
            if not phase.feasible:
                return math.inf, math.inf
            # The queue sees a request every T/b of service; the request itself takes T.
            request_ms = _request_latency(prompt.ttft, phase.itl, seq_len).m_as("ms")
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

            # The backend minimizes, so negate.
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
