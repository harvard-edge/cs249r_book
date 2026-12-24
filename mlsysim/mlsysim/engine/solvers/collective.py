"""How long do workers wait for each other's data during training?

Start with RingTraceModel. Each worker has a vector of gradients. AllReduce adds the
vectors element by element and gives every worker the sum. The trace shows how neighbors
can do that without sending every vector to a central machine.

- AllReduceAlgorithmModel compares ways to move the same buffer.
- HierarchicalAllReduceModel separates links inside a node from links between nodes.
- AllToAllDispatchModel follows tokens to the devices that host their experts.
- ErrorFeedbackModel tracks what rounding leaves behind.
- CompressionRunModel trades smaller transfers against extra training steps.
- OverlapBudgetModel finds the transfer time that computation cannot hide.
"""

from __future__ import annotations

import math
from decimal import ROUND_HALF_UP, Decimal
from typing import Dict, Sequence

from ..results import (AllReduceAlgorithmResult, AllToAllDispatchResult, CompressionRunResult,
                       ErrorFeedbackResult, HierarchicalAllReduceResult, OverlapBudgetResult,
                       RingTraceResult)
from ...core._validation import validate_count, validate_nonnegative, validate_positive
from ...core.types import Quantity, require_dimensionality, require_unit_family
from ...core.units import ureg
from ...physics.communication import (calc_ring_allreduce_data_factor, calc_ring_allreduce_latency_steps,
                                      calc_ring_allreduce_latency_time, calc_ring_allreduce_time,
                                      calc_ring_collective_data_factor, calc_ring_tree_crossover_size,
                                      calc_tree_allreduce_time)
from .base import ForwardModel
from mlsysim.core._rounding import ceil_count


class AllReduceAlgorithmModel(ForwardModel):
    """The time to AllReduce one message over a ring and over a tree.

    **The tension.** Every round costs a startup delay before the link carries data. A tree
    needs few rounds but sends the whole buffer in each. A ring starts more transfers but
    sends only a chunk at a time.

    **The method.** Split the buffer evenly among workers. The ring passes chunks around to
    sum them, then passes the completed sums around to share them. The tree adds buffers on
    the way up and distributes the sum on the way down. Round the tree depth up to a whole
    level. A central server offers a separate comparison. Its port must carry a buffer per
    worker in each direction. The star result counts only the bytes in one direction.

    **A worked case.** With 8 workers, 5 us of startup per round, and 25 GB/s per port, the
    ring spends 70 us on startup alone. For a 1 MB buffer it finishes in 140 us. The tree
    takes 270 us. The modeled times cross at about 235 kB. Below that size the tree saves
    more on startup than it spends moving extra bytes.

    At ``crossover_exact``, the bytes the ring saves pay for its extra startups. For large
    groups, ``crossover_estimate`` uses ``N * alpha * bandwidth / log2(N)``. It can predict a
    positive crossing even when both schedules take equally many rounds. Neither model accounts
    for shared links.

    Literature Source:

    1. Patarasuk and Yuan (2009), bandwidth-optimal ring AllReduce.
    2. Thakur, Rabenseifner, and Gropp (2005), tree and ring collectives.
    """
    requires = ("message", "group_sizes", "alpha", "bandwidth")
    produces = AllReduceAlgorithmResult

    def solve(self, message: Quantity, group_sizes: Sequence[int], alpha: Quantity,
              bandwidth: Quantity) -> AllReduceAlgorithmResult:
        """Compare ring, tree, and star transfer bounds.

        Parameters
        ----------
        message : Quantity
            Nonnegative buffer size as a byte-compatible quantity.
        group_sizes : Sequence[int]
            Integer rank counts, each at least two.
        alpha : Quantity
            Nonnegative startup latency per round as a time quantity.
        bandwidth : Quantity
            Positive per-port transfer rate in bytes per second.

        Returns
        -------
        AllReduceAlgorithmResult
            Ring and tree times, star transfer time, and crossover sizes by group size.

        Notes
        -----
        Equation: T_ring = 2(N-1) alpha + 2(N-1)M/(N bandwidth); tree uses twice the ceiling of
        log2(N) rounds.

        Assumptions: Equal chunks and serialized startup-plus-transfer costs.

        Excludes: Contention, reduction arithmetic, and protocol overhead.

        References
        ----------
        Derivation: A chunk visits every other worker to accumulate the sum and again to
        distribute it. Each ring hop moves M/N bytes. Each tree level moves the full buffer on
        the way up and again on the way down.

        Examples
        --------
        >>> from mlsysim.core.units import Q_
        >>> r = AllReduceAlgorithmModel().solve(Q_('1 MB'), [2, 4], Q_('1 us'), Q_('1 GB/s'))
        >>> r.ring_time[4] > r.ring_startup_time[4]
        True
        """
        out = {k: {} for k in ("chunk", "ring_factor", "ring_rounds", "tree_rounds", "ring_byte_time",
                               "ring_startup_time", "ring_time", "tree_byte_time", "tree_startup_time",
                               "tree_time", "star_byte_time", "star_ring_limit", "crossover_estimate",
                               "crossover_exact")}
        zero = 0 * alpha
        for n in group_sizes:
            if n < 2:
                raise ValueError(f"group size {n}: an AllReduce needs at least two ranks")
            ring_rounds = calc_ring_allreduce_latency_steps(n)
            tree_rounds = 2 * math.ceil(math.log2(n))
            factor = calc_ring_allreduce_data_factor(n)
            out["chunk"][n] = message / n
            out["ring_factor"][n] = factor
            out["ring_rounds"][n] = ring_rounds
            out["tree_rounds"][n] = tree_rounds
            out["ring_byte_time"][n] = calc_ring_allreduce_time(message, n, bandwidth, zero)
            # Startup terms stay in alpha's unit: a round trip through seconds leaves float residue.
            out["ring_startup_time"][n] = ring_rounds * alpha
            out["ring_time"][n] = calc_ring_allreduce_time(message, n, bandwidth, alpha)
            out["tree_byte_time"][n] = calc_tree_allreduce_time(message, n, bandwidth, zero)
            out["tree_startup_time"][n] = tree_rounds * alpha
            out["tree_time"][n] = calc_tree_allreduce_time(message, n, bandwidth, alpha)
            out["star_byte_time"][n] = (n * message / bandwidth).to("second")
            out["star_ring_limit"][n] = n / 2
            out["crossover_estimate"][n] = calc_ring_tree_crossover_size(n, alpha, bandwidth)
            # At the crossover the bytes saved by the ring pay for its extra startups.
            out["crossover_exact"][n] = ((ring_rounds - tree_rounds) * alpha * bandwidth
                                         / (tree_rounds - factor)).to("byte")
        return AllReduceAlgorithmResult(message=message, alpha=alpha, bandwidth=bandwidth, **out)


class HierarchicalAllReduceModel(ForwardModel):
    """What combining gradients inside each node first saves on the network.

    A flat ring moves chunks at the speed of the link between nodes. A hierarchical ring
    spends extra time on fast local links to shrink the message that crosses the slower
    link.

    First the GPUs add their local buffers and divide the sum among themselves
    (ReduceScatter). GPUs at matching positions across nodes then sum their pieces in
    parallel. Finally each GPU collects the other completed pieces from its neighbors inside
    the node (AllGather).

    Each position gets its own network port here. If the GPUs share a port, the pieces
    compete for bandwidth. Small buffers also expose local startup costs that this model
    omits. Compare with ``flat_ring_time`` for the full schedule. The flat byte bound drops
    startup and assumes a large group.

    Literature Source: Sergeev and Del Balso (2018); NCCL hierarchical rings.
    """
    requires = ("message", "n_nodes", "gpus_per_node", "intra_bandwidth", "inter_bandwidth", "inter_alpha")
    produces = HierarchicalAllReduceResult

    def solve(self, message: Quantity, n_nodes: int, gpus_per_node: int, intra_bandwidth: Quantity,
              inter_bandwidth: Quantity, inter_alpha: Quantity) -> HierarchicalAllReduceResult:
        """Compare hierarchical and flat AllReduce bounds.

        Parameters
        ----------
        message : Quantity
            Nonnegative buffer size as a byte-compatible quantity.
        n_nodes : int
            Positive integer node count. Speedup requires multiple GPUs in total and positive
            hierarchical time.
        gpus_per_node : int
            Positive integer accelerator count per node.
        intra_bandwidth : Quantity
            Positive within-node bandwidth in bytes per second.
        inter_bandwidth : Quantity
            Positive bandwidth in bytes per second. The flat comparison uses this rate even on a
            single node.
        inter_alpha : Quantity
            Nonnegative between-node startup latency as a time quantity.

        Returns
        -------
        HierarchicalAllReduceResult
            Local and remote phase times and speedups against both flat baselines.

        Notes
        -----
        Equation: T = 2 M(G-1)/(G intra_bandwidth) + T_ring(M/G, nodes, inter_bandwidth,
        inter_alpha).

        Assumptions: Independent inter-node ports per GPU position and no intra-node startup.

        Excludes: Shared-port contention and reduction arithmetic.

        References
        ----------
        Derivation: Each GPU holds M/G bytes after local reduction. Matching GPUs reduce those
        shards across nodes in parallel. Gathering the results locally moves as many bytes as
        scattering them, so the local time enters twice.

        Examples
        --------
        >>> from mlsysim.core.units import Q_
        >>> r = HierarchicalAllReduceModel().solve(Q_('1 MB'), 2, 2, Q_('10 GB/s'),
        ...     Q_('1 GB/s'), Q_('1 us'))
        >>> r.total_time > r.inter_time
        True
        """
        from ...literature.registry import Literature
        g = gpus_per_node
        if n_nodes * g < 2:
            raise ValueError("a collective needs at least two GPUs")
        intra = message * calc_ring_collective_data_factor(g)
        rs = (intra / intra_bandwidth).to("second")
        shard = message / g
        inter_bytes = calc_ring_allreduce_time(shard, n_nodes, inter_bandwidth, 0 * inter_alpha)
        inter_startup = calc_ring_allreduce_latency_time(n_nodes, inter_alpha)
        inter = (inter_bytes + inter_startup).to("second")
        # Gathering the shards moves as many bytes as scattering them.
        total = (rs + inter + rs).to("second")
        flat = calc_ring_allreduce_time(message, n_nodes * g, inter_bandwidth, inter_alpha)
        bound = (float(Literature.Communication.RingAllreduceFactor) * message / inter_bandwidth).to("second")
        return HierarchicalAllReduceResult(
            intra_bytes=intra, reduce_scatter_time=rs, shard=shard, inter_byte_time=inter_bytes,
            inter_startup_time=inter_startup, inter_time=inter, all_gather_time=rs, total_time=total,
            flat_ring_time=flat, flat_bound_time=bound,
            speedup_vs_flat_ring=(flat / total).to("").magnitude,
            speedup_vs_flat_bound=(bound / total).to("").magnitude,
        )


class AllToAllDispatchModel(ForwardModel):
    """The time to send tokens to their experts, including an uneven split.

    Each token carries a vector. Multiply its width by the bytes per value to get the
    payload. Under uniform routing every destination gets an equal share, and the local
    share stays on the device. The remote transfers start together but share the same
    outgoing port.

    A popular expert can make its receiving port the bottleneck. The model scales the
    uniform remote token count by the skew and rounds to whole tokens. Receive times count
    bytes alone. Only the send bound includes startup.

    Integer division drops leftovers at both splits. A small batch can show no traffic even
    when a router would send some tokens across the network. The model stops before expert
    computation and the return trip.
    """
    requires = ("total_tokens", "n_devices", "n_experts", "hidden_dim", "bytes_per_element", "alpha",
                "bandwidth")
    produces = AllToAllDispatchResult

    def solve(self, total_tokens: int, n_devices: int, n_experts: int, hidden_dim: int,
              bytes_per_element: Quantity, alpha: Quantity, bandwidth: Quantity,
              receive_skew: float = 1.0) -> AllToAllDispatchResult:
        """Bound uniform and skewed expert dispatch.

        Parameters
        ----------
        total_tokens : int
            Nonnegative total token count; integer division discards routing remainders.
        n_devices : int
            Positive integer device count.
        n_experts : int
            Positive integer expert count.
        hidden_dim : int
            Positive hidden-vector width in elements.
        bytes_per_element : Quantity
            Positive storage per element as a byte quantity.
        alpha : Quantity
            Nonnegative startup latency per round as a time quantity.
        bandwidth : Quantity
            Positive per-port transfer rate in bytes per second.
        receive_skew : float
            Nonnegative multiplier on uniform remote receiver load; default one.

        Returns
        -------
        AllToAllDispatchResult
            Token counts, byte volumes, and separate send and receive time bounds.

        Notes
        -----
        Equation: sent = (N-1) floor(floor(tokens/N)/N) hidden_dim bytes_per_element; injection
        time = alpha + sent/bandwidth.

        Assumptions: Uniform integer token partitions; skew changes receiver load only.

        Excludes: Routing remainders, expert compute, combine phase, and contention.

        References
        ----------
        Derivation: Divide tokens among sources and then destinations. Exclude the local share
        and charge one startup for the remote shares on the outgoing port. Expert count changes
        the reported counts but never the transfer time.

        Examples
        --------
        >>> from mlsysim.core.units import Q_
        >>> r = AllToAllDispatchModel().solve(16, 2, 4, 8, Q_('2 byte'), Q_('1 us'), Q_('1 GB/s'))
        >>> r.hot_remote_tokens == r.uniform_remote_tokens
        True
        """
        validate_count(total_tokens, "total_tokens", minimum=0)
        validate_count(n_devices, "n_devices")
        validate_count(n_experts, "n_experts")
        validate_count(hidden_dim, "hidden_dim")
        bytes_per_element = require_unit_family(bytes_per_element, ureg.byte, "bytes_per_element", "data")
        bandwidth = require_unit_family(bandwidth, ureg.byte / ureg.second, "bandwidth", "data")
        alpha = require_dimensionality(alpha, ureg.second, "alpha")
        validate_positive(bytes_per_element, "bytes_per_element")
        validate_positive(bandwidth, "bandwidth")
        validate_nonnegative(alpha, "alpha")
        validate_nonnegative(receive_skew, "receive_skew")

        per_device = total_tokens // n_devices
        per_pair = per_device // n_devices
        remote = n_devices - 1
        token_bytes = hidden_dim * bytes_per_element
        pair_bytes = per_pair * token_bytes
        sent = remote * pair_bytes
        uniform_tokens = remote * per_pair
        hot_tokens = round(receive_skew * uniform_tokens)
        uniform_rx = uniform_tokens * token_bytes
        hot_rx = hot_tokens * token_bytes
        return AllToAllDispatchResult(
            tokens_per_device=per_device, experts_per_device=n_experts // n_devices,
            tokens_per_expert=total_tokens // n_experts, tokens_per_pair=per_pair, remote_peers=remote,
            bytes_per_token=token_bytes, pair_bytes=pair_bytes, sent_bytes=sent,
            injection_bound=alpha + sent / bandwidth,
            uniform_remote_tokens=uniform_tokens, hot_remote_tokens=hot_tokens,
            uniform_receive_bytes=uniform_rx, hot_receive_bytes=hot_rx,
            uniform_receive_bound=(uniform_rx / bandwidth).to("microsecond"),
            hot_receive_bound=(hot_rx / bandwidth).to("microsecond"),
        )


class RingTraceModel(ForwardModel):
    """A step-by-step trace of a ring in which every GPU talks only to its neighbor.

    Give each GPU a row and each chunk a column. Follow a column around the ring. At each
    hop the receiver adds its own contribution and forwards the partial sum in the next
    round. Different columns start on different GPUs, so each GPU finishes a different sum.
    This phase is ReduceScatter.

    Read each trace row by destination. ReduceScatter records the chunk index and the sum after
    the receiver adds its contribution. AllGather records the completed sum as received and
    forwards it unchanged. The trace needs a square array of scalars and shows message order
    without timing the transfers.
    """
    requires = ("vectors",)
    produces = RingTraceResult

    def solve(self, vectors: Sequence[Sequence[int]]) -> RingTraceResult:
        """Trace integer reduction and gathering around a ring.

        Parameters
        ----------
        vectors : Sequence[Sequence[int]]
            Square sequence of integer vectors, one vector and one chunk per rank.

        Returns
        -------
        RingTraceResult
            Received chunks by round and destination, final owners, sums, and held indices.

        Notes
        -----
        Equation: Each of N-1 scatter steps adds the received chunk; N-1 gather steps disseminate
        completed sums.

        Assumptions: Square input vectors with one scalar chunk per rank.

        Excludes: Transfer time, floating-point reduction order, and failures.

        References
        ----------
        Derivation: Each hop adds a new worker’s contribution until the chunk holds the full
        sum. A second trip gives every other worker a copy.

        Examples
        --------
        >>> from mlsysim.core.units import Q_
        >>> r = RingTraceModel().solve([[1, 2], [3, 4]])
        >>> r.totals == [sum(x) for x in zip([1, 2], [3, 4])]
        True
        """
        n = len(vectors)
        if any(len(row) != n for row in vectors):
            raise ValueError(f"{n} workers need vectors of {n} chunks each")
        partial = [list(row) for row in vectors]
        scatter = []
        for s in range(n - 1):
            # Capture every send before any neighbor adds to its copy.
            sent = [(i, (i - s) % n, partial[i][(i - s) % n]) for i in range(n)]
            row = [None] * n
            for src, chunk, value in sent:
                dst = (src + 1) % n
                partial[dst][chunk] += value
                row[dst] = (chunk, partial[dst][chunk])
            scatter.append(row)
        owned = [((i + 1) % n, partial[i][(i + 1) % n]) for i in range(n)]
        totals = [sum(v[j] for v in vectors) for j in range(len(vectors[0]))]
        held = [{(i + 1) % n} for i in range(n)]
        gather = []
        for s in range(1, n):
            row = [None] * n
            for i in range(n):
                chunk = (i - s + 2) % n
                dst = (i + 1) % n
                held[dst].add(chunk)
                row[dst] = (chunk, totals[chunk])
            gather.append(row)
        return RingTraceResult(scatter_reduce=scatter, owned=owned, totals=totals, all_gather=gather,
                               held=held, steps=2 * (n - 1))


def _nearest(x: float) -> int:
    """Nearest whole unit, ties away from zero, after removing float noise."""
    return int(Decimal(repr(round(x, 9))).quantize(Decimal(1), rounding=ROUND_HALF_UP))


class ErrorFeedbackModel(ForwardModel):
    """How a saved rounding error lets small updates through a coarse format.

    Rounding each gradient separately can erase a stream of small updates. Instead the
    worker keeps the difference between what it meant to send and what it sent. It adds that
    residual to the next gradient before rounding. Small updates in the same direction can
    then add up to a whole unit.

    Cumulative transmission plus the residual equals cumulative input up to floating-point
    error. Check the last step with ``errors[-1]`` because ``final_error`` is rounded for
    display. The optimizer still sees updates at different times. The identity alone says
    nothing about convergence.

    Literature Source: Karimireddy et al. (2019), "Error Feedback Fixes SignSGD".
    """
    requires = ("gradients",)
    produces = ErrorFeedbackResult

    def solve(self, gradients: Sequence[float]) -> ErrorFeedbackResult:
        """Track rounding residuals across gradient transmissions.

        Parameters
        ----------
        gradients : Sequence[float]
            Scalar gradient sequence in consistent arbitrary units.

        Returns
        -------
        ErrorFeedbackResult
            Corrected gradients, transmissions, residuals, and cumulative sums.

        Notes
        -----
        Equation: v_t = _nearest(g_t + e_t); e_(t+1) = g_t + e_t - v_t.

        Assumptions: Scalar whole-unit compressor with ties rounded away from zero.

        Excludes: Optimizer convergence and vector compression costs.

        References
        ----------
        Derivation: Each step adds the old residual and subtracts the new one. Summing over
        steps cancels all intermediate residuals.

        Examples
        --------
        >>> from mlsysim.core.units import Q_
        >>> r = ErrorFeedbackModel().solve([0.25, 0.25])
        >>> r.total_sent + r.final_error == r.true_total
        True
        """
        errors, corrected, sent = [0.0], [], []
        for t, g in enumerate(gradients):
            s = g + errors[t]
            v = _nearest(s)
            corrected.append(s)
            sent.append(v)
            errors.append(s - v)
        cum_true, acc = [], 0.0
        for g in gradients:
            acc += g
            cum_true.append(acc)
        cum_sent, acc_v = [], 0
        for v in sent:
            acc_v += v
            cum_sent.append(acc_v)
        return ErrorFeedbackResult(
            errors=errors, corrected=corrected, sent=sent, cumulative_true=cum_true, cumulative_sent=cum_sent,
            total_sent=int(sum(sent)), final_error=round(errors[-1], 4), true_total=sum(gradients),
            naive_total_sent=sum(_nearest(g) for g in gradients),
        )


class CompressionRunModel(ForwardModel):
    """Whether gradient compression shortens the whole run, extra steps included.

    Smaller messages save time on every step. If training needs extra steps, each extra step
    pays for both arithmetic and communication. For each network the solver divides transfer
    time by the compression ratio, adds compute time, and multiplies by the rounded step
    count. A negative fractional change means the run finishes sooner.

    Supply the step penalty from a quality comparison. The model charges nothing for
    encoding and decoding and scales even startup time with message size. Both assumptions
    can exaggerate savings on fast links.
    """
    requires = ("steps", "compute_time", "communication_times", "ratio", "step_penalty")
    produces = CompressionRunResult

    def solve(self, steps: int, compute_time: Quantity, communication_times: Dict[str, Quantity],
              ratio: float, step_penalty: float) -> CompressionRunResult:
        """Compare time to a supplied quality target.

        Parameters
        ----------
        steps : int
            Positive baseline optimizer-step count.
        compute_time : Quantity
            Nonnegative compute duration per step.
        communication_times : Dict[str, Quantity]
            Mapping from network name to nonnegative communication duration. Each baseline step
            must take positive time to define a fractional change.
        ratio : float
            Positive communication compression ratio; one leaves traffic unchanged.
        step_penalty : float
            Fractional change in steps to reach the quality target. Choose a value above minus
            one that leaves at least one step after rounding.

        Returns
        -------
        CompressionRunResult
            Rounded step count, step and run times, and fractional changes by network.

        Notes
        -----
        Equation: T = steps (compute + communication); compressed T = round(steps(1+penalty))
        (compute + communication/ratio).

        Assumptions: Step penalty is a supplied assumption; communication does not overlap compute.

        Excludes: Compression kernels and prediction of achieved quality.

        References
        ----------
        Derivation: Compression shortens only the transfer. Each additional step still pays the
        full compute cost, so a faster step can mean a slower run.

        Examples
        --------
        >>> from mlsysim.core.units import Q_
        >>> r = CompressionRunModel().solve(10, Q_('1 ms'), {'link': Q_('1 ms')}, 1, 0)
        >>> r.totals == r.compressed_totals
        True
        """
        steps_c = round(steps * (1 + step_penalty))
        step, step_c, total, total_c, change = {}, {}, {}, {}, {}
        for k, comm in communication_times.items():
            step[k] = compute_time + comm
            step_c[k] = compute_time + comm / ratio
            total[k] = (steps * step[k]).to("second")
            total_c[k] = (steps_c * step_c[k]).to("second")
            change[k] = (total_c[k] / total[k]).to("").magnitude - 1
        return CompressionRunResult(steps_compressed=steps_c, step_times=step, compressed_step_times=step_c,
                                    totals=total, compressed_totals=total_c, changes=change)


class OverlapBudgetModel(ForwardModel):
    """How much gradient transfer time remains after overlap with backpropagation.

    As soon as a layer finishes its backward computation, its gradients can enter the
    network queue. Split them into buckets and charge a full transfer even for the last
    partly filled bucket. With equal layers, each reduction gets the next layer's compute
    time to finish. Any excess builds up in the queue. The final reduction has no
    computation left to hide it.

    Compare that schedule with waiting for all gradients before starting communication.
    Uneven layers can change the result because a large gradient may arrive just before a
    short block of computation.
    """
    requires = ("workload", "bytes_per_value", "backward_per_layer", "bucket_size", "time_per_bucket")
    produces = OverlapBudgetResult

    def solve(self, workload, bytes_per_value: Quantity, backward_per_layer: Quantity, bucket_size: Quantity,
              time_per_bucket: Quantity) -> OverlapBudgetResult:
        """Account for layerwise reduction overlap.

        Parameters
        ----------
        workload : Workload
            Layered workload with positive layer count and weight-size conversion.
        bytes_per_value : Quantity
            Gradient storage per element as a byte quantity.
        backward_per_layer : Quantity
            Nonnegative backward duration of each equal layer.
        bucket_size : Quantity
            Positive gradient bucket size as a byte quantity.
        time_per_bucket : Quantity
            Nonnegative reduction duration per bucket. The sequential schedule must take
            positive time to define the savings fraction.

        Returns
        -------
        OverlapBudgetResult
            Bucket counts, exposed communication, both schedules, and fractional savings.

        Notes
        -----
        Equation: T_overlap = L b + c + (L-1) max(0,c-b), where c is rounded-up bucket count times
        bucket duration.

        Assumptions: Equal layers and serialized communication with backward/reduction overlap.

        Excludes: Variable layer sizes and transport contention.

        References
        ----------
        Derivation: Each layer needs c to send all its buckets. The next backward pass hides up
        to b of that time, leaving max(0, c-b). The last layer has no next pass, so its full c
        remains.

        Examples
        --------
        >>> from mlsysim.core.units import Q_
        >>> from mlsysim import Models
        >>> r = OverlapBudgetModel().solve(Models.Language.Llama3_8B, Q_('2 byte'), Q_('1 ms'),
        ...     Q_('1 GB'), Q_('1 ms'))
        >>> r.overlapped_time <= r.sequential_time
        True
        """
        layers = workload.layers
        grad = (workload._training_bytes(bytes_per_value) / layers).to("MB")
        buckets = ceil_count((grad / bucket_size).to_base_units().magnitude)
        comm = buckets * time_per_bucket
        backward = layers * backward_per_layer
        sequential = backward + layers * comm
        exposed = max(0 * comm, comm - backward_per_layer)
        overlapped = backward + comm + (layers - 1) * exposed
        return OverlapBudgetResult(
            layers=layers, gradient_per_layer=grad, buckets_per_layer=buckets, communication_per_layer=comm,
            total_backward=backward, sequential_time=sequential, exposed_per_layer=exposed,
            overlapped_time=overlapped, savings_fraction=1 - (overlapped / sequential).to_base_units().magnitude,
        )
