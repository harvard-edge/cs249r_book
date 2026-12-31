"""How many requests fit in a server's attention cache and what it costs to resume them.

Each layer saves keys and values (KV) so the next token can attend to earlier tokens without
running the prompt again. Requests can share the model weights. Their saved state grows
separately once their text differs.

Start with ``KvAttentionDesignModel`` for bytes per token. Then follow the request.

- ``PagedAllocationModel`` compares reserving space up front with growing in blocks.
- ``PrefixRebuildModel`` and ``ChunkedPrefillModel`` time work on incoming prompts.
- ``PausedKvStateModel`` compares ways to handle a wait for a tool.
- ``KvBlockSharingModel`` turns available blocks into a limit on turns per second.
- ``KvResidencyArchetypeModel`` combines sharing, waiting and resuming at token granularity.

Import the models from ``mlsysim.solvers``. The memory pool is the space available for KV
after other uses, including weights.
"""

from __future__ import annotations

from typing import Sequence

from ..results import (
    ChunkedPrefillResult,
    KvAttentionDesignResult,
    KvBlockSharingResult,
    KvResidencyArchetypeResult,
    PagedAllocationResult,
    PausedKvStateResult,
    PrefixRebuildResult,
)
from ._decode import validate_decoder
from .base import ForwardModel
from ...core._validation import validate_count, validate_nonnegative, validate_positive
from ...core.types import Quantity
from ...core.units import resolve_precision
from ...physics.memory import (
    calc_expected_paged_kv_tokens,
    calc_kv_attention_design,
    calc_kv_block_count,
    calc_kv_resident_fit,
    calc_shared_prefix_fit,
    calc_sharing_gain_limit,
)
from ...physics.serving import calc_littles_law_rate, calc_residency_factor
from ...physics.transformer import (
    calc_transformer_decode_flops,
    calc_weight_only_step_time,
)


def _precision(precision):
    return resolve_precision(precision)[1] if isinstance(precision, str) else precision


def _per_token(workload, precision) -> Quantity:
    return workload.get_kv_cache_size(seq_len=1, batch_size=1, precision=_precision(precision))


def _ratio(a, b) -> float:
    return (a / b).to("").magnitude


class KvAttentionDesignModel(ForwardModel):
    """Bytes of saved attention state per token and per session.

    **The question.** Why can models with similar parameter counts need different cache sizes?

    Multi-head attention (MHA) saves a key and value for each query head. Grouped-query attention
    (GQA) lets several heads read the same pair. Multi-head latent attention (MLA) saves a
    compressed representation that the model can expand when needed.

    Read each model's cache size for a single token at the chosen precision. Multiply by session
    length for GQA and MLA. The ratios compare the supplied models, so differences in layer count
    also matter. They say nothing about the time to use the saved state.

    **A worked case.** At half precision, GPT-2 stores 4.37 times as many bytes per token
    as DeepSeek-V3. The example below checks which design each model uses.
    """
    requires = ()
    produces = KvAttentionDesignResult

    def solve(self, models: Sequence, mha, gqa, mla, precision: str,
              session_tokens: int) -> KvAttentionDesignResult:
        """Compare retained KV bytes across attention designs.

        Parameters
        ----------
        models : Sequence
            Sequence of workloads whose names identify the comparison.
        mha : object
            MHA comparison workload included in models.
        gqa : object
            GQA comparison workload included in models.
        mla : object
            MLA comparison workload included in models.
        precision : str
            KV-cache element precision name (for example, 'fp16', 'bf16', or 'fp8').
        session_tokens : int
            Nonnegative session length in tokens.

        Returns
        -------
        KvAttentionDesignResult
            Bytes per token and attention-design labels keyed by workload name,
            dimensionless comparison ratios, and session-state byte quantities.

        Notes
        -----
        Equation: session_bytes = per_token_bytes * session_tokens; ratios divide MHA or GQA
        per-token bytes by MLA bytes.

        Assumptions: Named comparison models are present in models and their KV geometry is defined.

        Excludes: Weights, activations, allocator reserve, and attention execution time.

        References
        ----------
        Derivation: Each token adds the same cache payload. Session size therefore grows
        in proportion to the number of tokens.

        Examples
        --------
        >>> from mlsysim import Models
        >>> from mlsysim.core.units import Q_
        >>> from mlsysim.solvers import KvAttentionDesignModel
        >>> models = [Models.Language.GPT2, Models.Language.Llama3_8B,
        ...           Models.Language.DeepSeek_V3]
        >>> comparison = KvAttentionDesignModel().solve(models, *models, 'fp16', 8)
        >>> [comparison.design[m.name] for m in models]
        ['MHA', 'GQA', 'MLA']

        Passing the same model in every role checks only that its ratio to itself is unity.

        >>> m = Models.Language.Llama3_8B
        >>> KvAttentionDesignModel().solve([m], m, m, m, 'fp16', 8).mha_over_mla == 1
        True
        """
        per = {m.name: _per_token(m, precision) for m in models}
        design = {m.name: calc_kv_attention_design(m.heads, m.kv_heads, m.kv_lora_rank) for m in models}
        return KvAttentionDesignResult(
            per_token=per,
            design=design,
            mha_over_mla=_ratio(per[mha.name], per[mla.name]),
            gqa_over_mla=_ratio(per[gqa.name], per[mla.name]),
            gqa_session=per[gqa.name] * session_tokens,
            mla_session=per[mla.name] * session_tokens,
        )


class PagedAllocationModel(ForwardModel):
    """How many requests fit with advance reservations or blocks allocated on demand.

    **The question.** How much memory sits empty when requests finish well short of their limit?

    A reservation holds room for the longest allowed sequence from the start. Paging adds a block
    only when the current block fills. Smaller blocks leave fewer unused slots at the end but
    require more blocks to track.

    The model assumes exponentially distributed lengths capped at the limit. It estimates the mean
    allocation for each block size and divides the pool by the smaller block policy's mean
    allocation. This describes requests at their final lengths. A live batch can still run out of
    room as its requests grow.
    """
    requires = ()
    produces = PagedAllocationResult

    def solve(self, bytes_per_token: Quantity, pool: Quantity, cap: int, mean_final: int,
              small_block: int, large_block: int) -> PagedAllocationResult:
        """Compare full-context reservation with expected block allocation.

        Parameters
        ----------
        bytes_per_token : Quantity
            Positive bytes retained per token across all layers.
        pool : Quantity
            Positive bytes available for KV state.
        cap : int
            Positive maximum request length in tokens.
        mean_final : int
            Positive mean final token count up to and including the cap.
        small_block : int
            Positive smaller allocation block size in tokens.
        large_block : int
            Positive larger allocation block size in tokens.

        Returns
        -------
        PagedAllocationResult
            Reserved bytes and request counts, mean allocated tokens, wasted fractions and
            residency gain. Tail bytes measure the most space a final block can waste, when only
            its first slot is occupied.

        Notes
        -----
        Equation: reservation = cap * bytes_per_token; fit = floor(pool / allocation_bytes);
        efficiency = mean_final / cap.

        Assumptions: Capped exponential final lengths and positive blocks; pool holds at least one
        full reservation.

        Excludes: Live scheduler admission, fragmentation between requests, and transient growth.

        References
        ----------
        Derivation: A request pays for a whole block as soon as it uses the first slot. Sum the
        probabilities of reaching each block to get the mean block count. For exponential lengths
        each successive probability falls by the same factor until the cap. Multiply by block size
        before dividing the pool by the mean allocation.

        Examples
        --------
        >>> from mlsysim import Models
        >>> from mlsysim.core.units import Q_
        >>> from mlsysim.solvers import PagedAllocationModel
        >>> PagedAllocationModel().solve(Q_('1 KB'), Q_('1 GB'), 128, 32, 8, 16).reservations > 0
        True
        """
        validate_positive(bytes_per_token, "bytes_per_token")
        validate_positive(cap, "cap")
        reservation = cap * bytes_per_token
        reservations = calc_kv_resident_fit(pool, reservation)
        if reservations < 1:
            raise ValueError("pool must hold at least one full reservation")
        small_alloc, small_waste = calc_expected_paged_kv_tokens(mean_final, cap, small_block)
        large_alloc, large_waste = calc_expected_paged_kv_tokens(mean_final, cap, large_block)
        paged_fit = calc_kv_resident_fit(pool, small_alloc * bytes_per_token)
        small_tail, large_tail = small_block - 1, large_block - 1
        return PagedAllocationResult(
            reservation=reservation,
            reservations=reservations,
            final_length_efficiency=mean_final / cap,
            small_block=small_block * bytes_per_token,
            large_block=large_block * bytes_per_token,
            small_tail_tokens=small_tail,
            large_tail_tokens=large_tail,
            small_tail=small_tail * bytes_per_token,
            large_tail=large_tail * bytes_per_token,
            large_tail_share=large_tail / cap,
            small_allocated_tokens=small_alloc,
            small_waste=small_waste,
            large_allocated_tokens=large_alloc,
            large_waste=large_waste,
            paged_fit=paged_fit,
            paged_gain=paged_fit / reservations,
        )


class PrefixRebuildModel(ForwardModel):
    """Time to rebuild a missing prefix compared with processing a suffix on a cache hit.

    **The question.** How much prompt work does a cached opening save?

    A miss runs the prefix through the active weights and computes attention over preceding
    tokens. Divide that work by the arithmetic rate the node sustains. On a hit the server still
    processes new text. A short suffix can spend longer reading the weights than doing arithmetic,
    so the slower step sets the hit time.

    The ratio compares prefix work alone with the suffix pass. It omits the weight read on the
    rebuild side and suffix attention on the hit side. Short prefixes can look cheaper to rebuild
    than to reuse. The comparison is most useful for long prefixes and short suffixes.
    """
    requires = ()
    produces = PrefixRebuildResult

    def solve(self, workload, node, precision: str, prefix_tokens: int, suffix_tokens: int,
              utilization: float) -> PrefixRebuildResult:
        """Compare rebuilding a cached prefix with a suffix-only pass.

        Parameters
        ----------
        workload : object
            Transformer workload with parameter and KV geometry.
        node : object
            System node containing accelerator count and specifications.
        precision : str
            Weight, KV-cache, and compute precision name. A byte width selects the
            generic compute peak.
        prefix_tokens : int
            Positive cached-prefix token count.
        suffix_tokens : int
            Positive suffix token count.
        utilization : float
            Compute utilization fraction above zero and at most one.

        Returns
        -------
        PrefixRebuildResult
            Prefix-state bytes, linear and attention FLOPs, sustained FLOP/s,
            rebuild/read/suffix milliseconds, and the rebuild-to-hit time ratio.

        Notes
        -----
        Equation: rebuild = (2PS + causal attention) / rate. P is the active count per
        token. Causal attention uses half the query/key pairs in projected head space.
        Hit time is the larger of the full weight read and the suffix compute time.

        Assumptions: Aggregate device bandwidth and compute add ideally; utilization is a declared
        fraction.

        Excludes: Inter-device collectives, suffix attention, scheduler overhead, and capacity
        validation.
        The rebuild time is arithmetic only. It leaves out the weight read that the hit time
        includes, so a
        prefix of a few tokens can appear cheaper to rebuild than to reuse. Compare long prefixes.

        References
        ----------
        Derivation: each active weight contributes a multiply and add per token.
        The workload supplies the projected query/key and value widths for
        the two attention products.

        Examples
        --------
        >>> from mlsysim import Models
        >>> from mlsysim.core.units import Q_
        >>> from mlsysim.solvers import PrefixRebuildModel
        >>> from mlsysim import Systems
        >>> PrefixRebuildModel().solve(
        ...     Models.Language.Llama3_8B, Systems.Nodes.DGX_H100, 'fp16', 128, 1,
        ...     0.5).rebuild_time.magnitude > 0
        True
        """
        validate_decoder(workload)
        validate_count(prefix_tokens, "prefix_tokens")
        validate_count(suffix_tokens, "suffix_tokens")
        n_params = workload.parameters.to("count").magnitude
        active = workload.effective_compute_parameters
        linear = calc_transformer_decode_flops(active, prefix_tokens)
        # A causal query sees only earlier tokens and itself, about half the prefix on average.
        attention = workload.attention_matmul_flops(prefix_tokens, prefix_tokens / 2)
        peak = node.accelerator.peak_for_precision(precision if isinstance(precision, str) else None)
        rate = node.accelerators_per_node * peak * utilization
        weights = workload.size_in_bytes(_precision(precision))
        node_bw = node.accelerators_per_node * node.accelerator.memory.bandwidth
        t_read = (weights / node_bw).to("ms")
        t_rebuild = ((linear + attention) / rate).to("ms")
        t_suffix = (calc_transformer_decode_flops(active, suffix_tokens) / rate).to("ms")
        return PrefixRebuildResult(
            n_params=n_params,
            state=prefix_tokens * _per_token(workload, precision),
            linear_ops=linear,
            attention_ops=attention,
            sustained_rate=rate,
            rebuild_time=t_rebuild,
            weight_read_time=t_read,
            suffix_ops_time=t_suffix,
            rebuild_over_hit=_ratio(t_rebuild, max(t_read, t_suffix)),
        )


class ChunkedPrefillModel(ForwardModel):
    """The pause between output tokens when a new prompt runs whole or in chunks.

    **The question.** How long will current readers wait for their next token while the server
    reads a new prompt?

    A whole prompt runs between decode steps. Its time adds to the normal gap. Splitting it lets
    each chunk share a weight read with the streams already generating text. Each step takes the
    longer of reading the weights and doing the arithmetic. Even a short final chunk needs a read.

    **A worked case.** A 10 ms decode step and a 32 ms prompt give a 42 ms gap. Split that prompt
    into 4 equal chunks that each fit alongside decoding in 10 ms. Readers keep their usual pace,
    but the prompt finishes in 40 ms.

    Once weight reads set the pace, smaller chunks can delay the new request without helping
    readers. The estimate omits attention and scheduling overhead.
    """
    requires = ()
    produces = ChunkedPrefillResult

    def solve(self, n_params: Quantity, sustained_rate: Quantity, weight_read_time: Quantity,
              decodes: int, prompt_tokens: int, chunk_tokens: int) -> ChunkedPrefillResult:
        """Compare monolithic and chunked weight-only prefill intervals.

        Parameters
        ----------
        n_params : Quantity
            Active parameters per token in param.
        sustained_rate : Quantity
            Positive declared sustained compute rate in FLOP/s.
        weight_read_time : Quantity
            Nonnegative time to read model weights once.
        decodes : int
            Nonnegative active decode tokens per iteration.
        prompt_tokens : int
            Positive prompt length in tokens.
        chunk_tokens : int
            Positive prefill chunk length in tokens.

        Returns
        -------
        ChunkedPrefillResult
            Decode and prefill times, longest iteration, chunk count, total
            chunked duration, and monolithic-to-chunked gap ratio.

        Notes
        -----
        Equation: T(n) = max(weight_read_time, ``2P*n`` / rate).
        Completion time sums T(chunk length + decodes) across the chunks.

        Assumptions: Each iteration shares weight reads across its prompt and decode tokens.

        Excludes: Attention work, dispatch overhead, and scheduling variation.

        References
        ----------
        Derivation: partition the prompt into consecutive chunks and apply the
        weight-read floor to every iteration, including a partial final chunk.

        Examples
        --------
        >>> from mlsysim import Models
        >>> from mlsysim.core.units import Q_
        >>> from mlsysim.solvers import ChunkedPrefillModel
        >>> ChunkedPrefillModel().solve(
        ...     Q_('1000 param'), Q_('1 GFLOP/s'), Q_('1 ms'), 1, 16, 4).chunks == 4
        True
        """
        validate_positive(prompt_tokens, "prompt_tokens")
        validate_positive(chunk_tokens, "chunk_tokens")
        validate_nonnegative(decodes, "decodes")

        def step(n):
            return calc_weight_only_step_time(n_params, n, sustained_rate, weight_read_time)

        t_mono = step(prompt_tokens)
        # With nobody decoding there is no decode step to pay for.
        t_decode = step(decodes) if decodes else 0 * t_mono
        gap = t_decode + t_mono
        full_chunks, remainder = divmod(prompt_tokens, chunk_tokens)
        t_iter = step(min(prompt_tokens, chunk_tokens) + decodes)
        done = full_chunks * t_iter
        if remainder:
            done += step(remainder + decodes)
        return ChunkedPrefillResult(
            decode_step=t_decode,
            monolithic_prefill=t_mono,
            monolithic_gap=gap,
            chunks=full_chunks + bool(remainder),
            chunked_iteration=t_iter,
            chunked_done=done,
            gap_ratio=_ratio(gap, t_iter),
        )


class PausedKvStateModel(ForwardModel):
    """Memory saved and time to resume when a request waits for a tool.

    **The question.** Should the server keep the state, copy it elsewhere or discard it?

    Keeping state occupies memory for the entire wait. Copying it out frees space after the
    transfer. Fetching it back before the tool returns hides the reload but shortens the time that
    space is free. A negative interval means the transfers outlast the wait.

    Divide whole blocks of bytes by link bandwidth for each copy. Rebuilding instead runs the
    actual tokens through the weights. A partially filled block costs as much to move as a full
    one, so the time ratio can change at a block boundary.

    Simultaneous returns share the link and their bytes add up. The rebuild estimate omits
    attention, which can matter for long histories.
    """
    requires = ()
    produces = PausedKvStateResult

    def solve(self, bytes_per_token: Quantity, n_params: Quantity, sustained_rate: Quantity,
              link: Quantity, context_tokens: int, block_tokens: int, wait: Quantity,
              link_fraction: float, returns: int) -> PausedKvStateResult:
        """Compare keeping, copying, and rebuilding paused KV state.

        Parameters
        ----------
        bytes_per_token : Quantity
            Positive bytes retained per token across all layers.
        n_params : Quantity
            Active parameters per token in param.
        sustained_rate : Quantity
            Positive declared sustained compute rate in FLOP/s.
        link : Quantity
            Positive aggregate copy bandwidth in byte/s.
        context_tokens : int
            Positive retained context length in tokens.
        block_tokens : int
            Positive allocation block length in tokens.
        wait : Quantity
            Nonnegative paused residence time.
        link_fraction : float
            Fraction of peak bandwidth available, positive and at most one. Only
            ``recompute_over_reload_derated`` uses it. Copy and burst times use the full link
            rate.
        returns : int
            Positive number of simultaneous returning requests.

        Returns
        -------
        PausedKvStateResult
            Block count, state bytes, copy milliseconds, recompute seconds,
            byte-time occupancy, released durations, and serialized burst costs.

        Notes
        -----
        Equation: state = ceil(context/block_tokens) * block_tokens * bytes_per_token; copy =
        state/link; recompute = ``2P*context/rate``.

        Assumptions: Whole-block state, equal inbound/outbound bandwidth, and serialized
        simultaneous returns.

        Excludes: Attention recomputation, copy overlap, contention, and feasibility clipping of
        negative released time.

        References
        ----------
        Derivation: Round the context up for the copy. Only occupied tokens need arithmetic
        when the server rebuilds the state.

        Examples
        --------
        >>> from mlsysim import Models
        >>> from mlsysim.core.units import Q_
        >>> from mlsysim.solvers import PausedKvStateModel
        >>> PausedKvStateModel().solve(
        ...     Q_('1 KB'), Q_('1000 param'), Q_('1 GFLOP/s'), Q_('1 GB/s'), 16, 4,
        ...     Q_('1 s'), 1, 2).blocks == 4
        True
        """
        blocks = calc_kv_block_count(context_tokens, block_tokens)
        state = bytes_per_token * (blocks * block_tokens)
        copy_out = (state / link).to("ms")
        copy_in = (state / link).to("ms")
        recompute = (calc_transformer_decode_flops(n_params, context_tokens) / sustained_rate).to("second")
        ratio = _ratio(recompute, copy_in)
        burst = returns * state
        burst_time = (burst / link).to("second")
        return PausedKvStateResult(
            blocks=blocks,
            state=state,
            link=link,
            copy_out=copy_out,
            copy_in=copy_in,
            round_trip=copy_out + copy_in,
            recompute=recompute,
            recompute_over_reload=ratio,
            recompute_over_reload_derated=ratio * link_fraction,
            held_occupancy=state * wait,
            released_on_demand=wait - copy_out,
            released_prefetch=wait - copy_out - copy_in,
            burst=burst,
            burst_time=burst_time,
            burst_slowdown=_ratio(burst_time, copy_in),
        )


class KvBlockSharingModel(ForwardModel):
    """How many requests and turns per second fit with a shared prefix.

    **The question.** Does sharing the opening free enough blocks for another request?

    Set aside headroom. Round the sum of input and reserved output tokens up to whole blocks so
    output can fill the last input block. Store complete blocks of common prefix once. Divide the
    remaining pool by the private blocks per request.

    **A worked case.** A pool of 30 blocks holds 5 requests of 6 blocks each. If 2 blocks are
    common, each request needs 4 private blocks and 7 requests fit. At 2 s in memory per turn,
    that allows 3.5 turns per second.

    This is Little's law applied to memory. Keeping state through a tool wait increases residence
    time and reduces the rate. The device may run out of arithmetic capacity first.
    """
    requires = ()
    produces = KvBlockSharingResult

    def solve(self, bytes_per_token: Quantity, pool: Quantity, headroom: float, context: int,
              output: int, common: int, block_tokens: int, generation: Quantity,
              wait: Quantity) -> KvBlockSharingResult:
        """Turn block-rounded KV residency into a memory-limited turn rate.

        Parameters
        ----------
        bytes_per_token : Quantity
            Positive bytes retained per token across all layers.
        pool : Quantity
            Positive bytes available for KV state.
        headroom : float
            Pool fraction withheld, between zero and one (exclusive of one).
        context : int
            Positive input-context token count.
        output : int
            Nonnegative reserved output-token allowance.
        common : int
            Common input tokens, leaving a nonempty private suffix including
            any reserved output. Only complete prefix blocks are shared.
        block_tokens : int
            Positive allocation block length in tokens.
        generation : Quantity
            Positive generation duration.
        wait : Quantity
            Nonnegative paused residence time.

        Returns
        -------
        KvBlockSharingResult
            Block-rounded byte counts and resident counts, retained duration,
            turn rates, and dimensionless residency and sharing factors.

        Notes
        -----
        Equation: fit = usable_blocks // request_blocks; shared_fit = (usable_blocks-common_blocks)
        // private_blocks; rate = fit / residence_time.

        Assumptions: Common prefix stored once, positive private state and generation time, and
        sufficient pool for one request.

        Excludes: Actual serving throughput, scheduler contention, and fragmentation beyond block
        rounding.

        References
        ----------
        Derivation: Subtract shared blocks once. Each additional request consumes only
        private blocks for the duration of its stay.

        Examples
        --------
        >>> from mlsysim import Models
        >>> from mlsysim.core.units import Q_
        >>> from mlsysim.solvers import KvBlockSharingModel
        >>> KvBlockSharingModel().solve(
        ...     Q_('1 KB'), Q_('1 GB'), 0.1, 16, 8, 4, 4, Q_('1 s'), Q_('1 s')).fit_shared >= 1
        True
        """
        validate_positive(bytes_per_token, "bytes_per_token")
        validate_positive(context, "context")
        validate_nonnegative(output, "output")
        if not 0 <= headroom < 1:
            raise ValueError("headroom must be in [0, 1)")
        if not 0 <= common <= context or common >= context + output:
            raise ValueError("common must fit the input context and leave a private suffix")

        unshared = calc_kv_block_count(context + output, block_tokens)
        # The block containing the first private token belongs to each request,
        # even when the preceding tokens in that block are identical.
        common_blocks = common // block_tokens
        private = unshared - common_blocks
        block_bytes = block_tokens * bytes_per_token
        usable_blocks = calc_kv_resident_fit((1 - headroom) * pool, block_bytes)
        fit_unshared = usable_blocks // unshared
        if fit_unshared < 1:
            raise ValueError("pool after headroom must hold at least one full request")
        fit_shared = calc_shared_prefix_fit(usable_blocks, common_blocks, private)
        retained = generation + wait
        f = common_blocks / unshared
        return KvBlockSharingResult(
            block_bytes=block_bytes,
            usable_blocks=usable_blocks,
            usable=usable_blocks * block_bytes,
            unshared_blocks=unshared,
            common_blocks=common_blocks,
            private_blocks=private,
            unshared_bytes=unshared * block_bytes,
            common_bytes=common_blocks * block_bytes,
            private_bytes=private * block_bytes,
            fit_unshared=fit_unshared,
            fit_shared=fit_shared,
            retained_time=retained,
            retained_rate=calc_littles_law_rate(fit_unshared, retained),
            released_rate=calc_littles_law_rate(fit_unshared, generation),
            shared_retained_rate=calc_littles_law_rate(fit_shared, retained),
            shared_released_rate=calc_littles_law_rate(fit_shared, generation),
            residency_factor=calc_residency_factor(generation, wait),
            shared_fraction=f,
            share_gain=fit_shared / fit_unshared,
            share_bound=calc_sharing_gain_limit(f),
        )


class KvResidencyArchetypeModel(ForwardModel):
    """How sharing and tool waits change capacity and the cost of resuming a turn.

    **The question.** Can a common opening offset the time requests spend idle in memory?

    Store the common tokens once and count how many private suffixes fit. Divide that count by
    generation time if requests release memory while waiting, or by the full turn duration if they
    stay. The ratio of those durations measures the cost of waiting.

    The resume estimates charge a reload or a rebuild of the entire context, even when the
    capacity calculation shares a prefix. Neither cost enters the turn rates. Use
    ``KvBlockSharingModel`` when partially filled blocks take appreciable space.
    """
    requires = ()
    produces = KvResidencyArchetypeResult

    def solve(self, bytes_per_token: Quantity, pool: Quantity, n_params: Quantity,
              sustained_rate: Quantity, link: Quantity, context_tokens: int, shared_prefix: int,
              generation: Quantity, wait: Quantity) -> KvResidencyArchetypeResult:
        """Compare shared-prefix residency and paused-state resume paths.

        Parameters
        ----------
        bytes_per_token : Quantity
            Positive bytes retained per token across all layers.
        pool : Quantity
            Positive bytes available for KV state.
        n_params : Quantity
            Active parameters per token in param.
        sustained_rate : Quantity
            Positive declared sustained compute rate in FLOP/s.
        link : Quantity
            Positive aggregate copy bandwidth in byte/s.
        context_tokens : int
            Positive retained context length in tokens.
        shared_prefix : int
            Nonnegative shared prefix shorter than context_tokens.
        generation : Quantity
            Positive generation duration.
        wait : Quantity
            Nonnegative paused residence time.

        Returns
        -------
        KvResidencyArchetypeResult
            Resident counts, sharing and residency factors, and turn rates. The cycle uses the
            units of generation time. Recompute time is in seconds and reload time in
            milliseconds. Convert rates to inverse seconds before reading them as turns per
            second.

        Notes
        -----
        Equation: fit_shared =
        ``floor((pool-shared_prefix*bytes_per_token)/((context-shared_prefix)*bytes_per_token))``;
        cycle = generation+wait; recompute = ``2P*context/rate``.

        Assumptions: Shared prefix shorter than context, positive rates, and enough pool for one
        request.

        Excludes: Block rounding, attention recomputation, contention, and execution-capacity
        limits.

        References
        ----------
        Derivation: Reserve the prefix once and divide remaining bytes by suffix size.
        Resuming from scratch still requires the full context.

        Examples
        --------
        >>> from mlsysim import Models
        >>> from mlsysim.core.units import Q_
        >>> from mlsysim.solvers import KvResidencyArchetypeModel
        >>> KvResidencyArchetypeModel().solve(
        ...     Q_('1 KB'), Q_('1 GB'), Q_('1000 param'), Q_('1 GFLOP/s'),
        ...     Q_('1 GB/s'), 16, 4, Q_('1 s'), Q_('1 s')).fit_shared > 0
        True
        """
        def fit(shared):
            return calc_kv_resident_fit(pool - shared * bytes_per_token,
                                        (context_tokens - shared) * bytes_per_token)

        unshared, shared = fit(0), fit(shared_prefix)
        cycle = generation + wait
        recompute = (calc_transformer_decode_flops(n_params, context_tokens) / sustained_rate).to("second")
        return KvResidencyArchetypeResult(
            shared_fraction=shared_prefix / context_tokens,
            fit_unshared=unshared,
            fit_shared=shared,
            share_gain=shared / unshared,
            residency_factor=calc_residency_factor(generation, wait),
            turn_cycle=cycle,
            recompute=recompute,
            reload=(context_tokens * bytes_per_token / link).to("ms"),
            recompute_share=_ratio(recompute, cycle),
            shared_retained_rate=calc_littles_law_rate(shared, cycle),
            shared_released_rate=calc_littles_law_rate(shared, generation),
        )
