"""How much of a training step goes into moving data between devices?

Start with ``TransferLadderModel``. It sends the same bytes over different links. Then follow the
data through a training step. Workers that split a layer must combine partial answers before the
next layer can use them. Workers that split a batch must combine gradients before updating their
copies of the weights.

- ``TensorParallelCommModel`` counts the exchanges inside the layers.
- ``GradientSyncModel`` prices the exchange after local training in time and energy.
- ``CommunicationIntensityModel`` compares the bytes sent with the arithmetic each worker does.

A link can be fast and still leave workers waiting. Read ``AlphaBetaModel`` for the delay before a
message gets through, ``BisectionModel`` for traffic between halves of a cluster, and
``IncastModel`` for a burst aimed at a single output port.
"""

from __future__ import annotations

from typing import Dict

from ..results import (AlphaBetaResult, BisectionResult,
                       CommunicationIntensityResult, GradientSyncResult, IncastResult,
                       TensorParallelCommResult, TransferLadderResult)
from ...core._validation import validate_at_least
from ...core.types import Quantity
from ...core.units import BYTES_FP16, Q_
from ...models.types import TransformerWorkload
from ...physics.communication import calc_ring_allreduce_data_factor
from ...physics.quantities import transfer_time
from .base import ForwardModel
from .distributed import TP_ALLREDUCES_PER_LAYER_TRAINING


class TransferLadderModel(ForwardModel):
    """
    The shortest transfer time for the same payload on each link.

    **The question.** How long would this exchange take on each link at full bandwidth?

    **The bound.** Divide the bytes to send by the bytes each link can carry per second. Each link
    carries the entire payload in a separate comparison. At 1 GB/s, a 1 MB message takes 1 ms on the
    wire.

    A short message may spend just as long getting started. See ``AlphaBetaModel`` before using
    these times for many small transfers.
    """
    requires = ("payload", "links")
    produces = TransferLadderResult

    def solve(self, payload: Quantity, links: Dict[str, Quantity]) -> TransferLadderResult:
        """Evaluate bandwidth-only transfer time on each named link.

        Parameters
        ----------
        payload : Quantity
            Nonnegative payload size in bytes.
        links : Dict[str, Quantity]
            Mapping of path names to positive bandwidth quantities in byte/s.

        Returns
        -------
        TransferLadderResult
            Payload bytes, bandwidths, and transfer times in milliseconds per link.

        Notes
        -----
        Equation: t_i = payload / bandwidth_i.

        Assumptions: Each link carries the same complete payload at constant bandwidth.

        Excludes: Startup, contention, protocol overhead, and overlap.

        References
        ----------
        Derivation: A link carrying bandwidth bytes per second needs payload divided by bandwidth
        seconds to transmit the entire message.

        Examples
        --------
        >>> from mlsysim import Models
        >>> from mlsysim.core.units import Q_
        >>> from mlsysim.solvers import TransferLadderModel
        >>> TransferLadderModel().solve(Q_('1 GB'),
        ...     {'link': Q_('1 GB/s')}).times['link'].to('s').magnitude == 1
        True
        """
        times = {name: transfer_time(payload, bw).to("millisecond") for name, bw in links.items()}
        return TransferLadderResult(payload=payload, bandwidths=dict(links), times=times)


class TensorParallelCommModel(ForwardModel):
    """
    Bytes sent per device and time spent combining partial results in a training step.

    **The question.** If several devices share a layer, how much time do they spend agreeing on its
    output?

    **Why the exchanges repeat.** Each device computes part of a sum. An AllReduce adds the parts
    and gives every device the result. The default counts a sum after attention and another after
    the feedforward block, with the same count on the backward pass.

    **The ring.** Split the activation into equal pieces. Each device forwards pieces around the
    ring until it holds a complete sum for its piece. A second trip distributes those sums. In each
    phase it sends all but one piece, giving ``2(N-1)/N`` payloads per device across both phases.

    **A worked case.** Split Llama 3 8B across 2 devices and train on a single sequence of 2,048
    tokens. Each exchange sends 16.78 MB per device. At 100 GB/s the 128 exchanges take 21.47 ms in
    total.

    The estimate adds all transfers to compute time. Overlap can hide some of that time, while
    startup can dominate for short sequences.

    Literature Source:

    1. Shoeybi et al. (2019), "Megatron-LM" (two AllReduces per layer per pass).
    2. Patarasuk and Yuan (2009), ring AllReduce bandwidth factor.
    """
    requires = ("workload", "tp_size", "link_bandwidth")
    produces = TensorParallelCommResult

    def solve(self, model: TransformerWorkload, tp_size: int, microbatch: int,
              link_bandwidth: Quantity, compute_time: Quantity, seq_len: int = None,
              collectives_per_layer: int = TP_ALLREDUCES_PER_LAYER_TRAINING) -> TensorParallelCommResult:
        """Account for repeated activation collectives in a tensor-parallel step.

        Parameters
        ----------
        model : TransformerWorkload
            Workload with parameter count, dimensions, and weight size.
        tp_size : int
            Positive number of tensor-parallel ranks.
        microbatch : int
            Positive sequences per microbatch.
        link_bandwidth : Quantity
            Positive link bandwidth in byte/s.
        compute_time : Quantity
            Nonnegative local compute time, convertible to seconds. If communication
            takes no time, compute time must be positive to define the step fractions.
        seq_len : int
            Positive tokens per sequence. None uses model context length.
        collectives_per_layer : int
            Nonnegative collectives per layer per modeled step. Default 4, two
            forward and two backward.

        Returns
        -------
        TensorParallelCommResult
            Payload and per-rank traffic in bytes. Per-collective, communication,
            compute, and total step times in milliseconds. Dimensionless time shares.

        Notes
        -----
        Equation: payload = microbatch × sequence × hidden_dim × FP16_bytes. Traffic = 2(N-1)/N ×
        payload. Step = compute + layers × collectives_per_layer × traffic / bandwidth.

        Assumptions: FP16 activations and serialized bandwidth-only ring collectives. The caller
        chooses collective count.

        Excludes: Startup latency, collective overlap, contention, and model residency.

        References
        ----------
        Derivation: Each token contributes a hidden vector. Multiply its byte count by the token
        count, the ring traffic factor and the number of exchanges before dividing by bandwidth.

        Examples
        --------
        >>> from mlsysim import Models
        >>> from mlsysim.core.units import Q_
        >>> from mlsysim.solvers import TensorParallelCommModel
        >>> TensorParallelCommModel().solve(Models.Language.Llama3_8B, 2, 1, Q_('100 GB/s'),
        ...     Q_('1 s'), seq_len=8).communication_time.magnitude > 0
        True
        """
        seq = seq_len if seq_len is not None else model.context_length
        payload = (microbatch * seq * model.hidden_dim * BYTES_FP16).to("byte")
        factor = calc_ring_allreduce_data_factor(tp_size)
        traffic = factor * payload
        n = collectives_per_layer * model.layers
        per = transfer_time(traffic, link_bandwidth).to("millisecond")
        comm = (n * per).to("millisecond")
        comp = compute_time.to("millisecond")
        step = comp + comm
        return TensorParallelCommResult(
            payload=payload,
            ring_factor=factor,
            traffic_per_device=traffic,
            collectives_per_step=n,
            per_collective_time=per,
            communication_time=comm,
            compute_time=comp,
            step_time=step,
            compute_fraction=(comp / step).to("").magnitude,
            communication_fraction=(comm / step).to("").magnitude,
        )


class GradientSyncModel(ForwardModel):
    """
    Step time and energy per worker for synchronizing gradients across different links.

    **The question.** How much of a faster worker's advantage survives the wait for gradients?

    **What stays the same.** Each worker trains a copy of the model on different examples. Faster
    arithmetic shortens local training but leaves the same gradient to exchange. In a large ring
    each worker sends nearly a gradient's worth of bytes to form sums and nearly as much to share
    them.

    Add the transfer time after local work. Charge each bit sent at the supplied energy rate.
    Without a rate, the reported zero means energy was left unpriced. Starting transfers as layers
    finish can hide some of the wait.
    """
    requires = ("workload", "links")
    produces = GradientSyncResult

    def solve(self, model, precision, links, compute_time, energy_per_bit=None,
              steps=1, compute_speedup=1.0) -> GradientSyncResult:
        """Compare gradient synchronization time and energy across fabrics.

        Parameters
        ----------
        model : object
            Workload with parameter count, dimensions, and weight size.
        precision : str or Quantity
            Precision name or byte quantity per gradient element.
        links : object
            Mapping of path names to positive bandwidth quantities in byte/s.
        compute_time : object
            Nonnegative local compute time, convertible to seconds.
        energy_per_bit : object
            Optional nonnegative joules per transferred bit.
        steps : object
            Nonnegative number of steps for total energy.
        compute_speedup : object
            Positive dimensionless local compute multiplier.

        Returns
        -------
        GradientSyncResult
            Synchronization bytes, transfer and step times in seconds per link,
            compute fractions, and per-step and total energy in joules.

        Notes
        -----
        Equation: sync_bytes = ring_factor × model_bytes. step_i = compute_time / speedup +
        sync_bytes / bandwidth_i. Energy = sync_bits × energy_per_bit.

        Assumptions: The registry ring factor approximates large groups. Transfers serialize after
        compute.

        Excludes: Finite-rank correction, overlap, reduction compute, and network retransmission.

        References
        ----------
        Derivation: The ring sends pieces first to add gradients and then to distribute the sums.
        Divide the resulting traffic by bandwidth and add the shortened compute interval.

        Examples
        --------
        >>> from mlsysim import Models
        >>> from mlsysim.core.units import Q_
        >>> from mlsysim.solvers import GradientSyncModel
        >>> GradientSyncModel().solve(Models.Language.Llama3_8B, 'fp16', {'link': Q_('100 GB/s')},
        ...     Q_('1 s')).transfer_times['link'].magnitude > 0
        True
        """
        from ...literature.registry import Literature
        sync = (float(Literature.Communication.RingAllreduceFactor) * model.size_in_bytes(precision)).to("byte")
        comp = (compute_time / compute_speedup).to("second")
        transfer = {k: transfer_time(sync, bw).to("second") for k, bw in links.items()}
        step = {k: (comp + t).to("second") for k, t in transfer.items()}
        frac = {k: (comp / step[k]).to("").magnitude for k in step}
        e_step = (sync.to("bit") * energy_per_bit).to("joule") if energy_per_bit is not None else Q_(0, "joule")
        return GradientSyncResult(
            sync_bytes=sync, compute_time=comp, transfer_times=transfer, step_times=step,
            compute_fractions=frac, energy_per_step=e_step, energy_total=(e_step * steps),
        )


class CommunicationIntensityModel(ForwardModel):
    """
    Network bytes per local operation and the rate the link can sustain at peak compute.

    **The question.** Could the link move a worker's gradients in the time its arithmetic takes?

    **Compare like units.** Divide bytes sent by floating-point operations to get the demand per
    operation. Divide link bandwidth by peak operations per second to get the supply. When demand
    exceeds supply, the transfer takes longer than arithmetic at peak.

    More local sequences add arithmetic while the gradient stays the same size. If the worker falls
    short of peak, it has more time to move those bytes. The comparison alone cannot tell how much
    work overlaps.
    """
    requires = ("workload", "link_bandwidth", "peak_flops")
    produces = CommunicationIntensityResult

    def solve(self, model, sequences_per_worker, link_bandwidth, peak_flops,
              precision="fp16") -> CommunicationIntensityResult:
        """Compare gradient bytes per FLOP with the fabric balance.

        Parameters
        ----------
        model : object
            Workload with parameter count, dimensions, and weight size.
        sequences_per_worker : object
            Positive sequences processed per worker per step.
        link_bandwidth : object
            Positive link bandwidth in byte/s.
        peak_flops : object
            Positive arithmetic rate in FLOP/s.
        precision : str
            Weight precision name used to size one gradient replica.

        Returns
        -------
        CommunicationIntensityResult
            Local tokens, sent bytes, training FLOPs, byte/FLOP intensity and
            balance magnitudes, and ideal compute time in seconds.

        Notes
        -----
        Equation: tokens = sequences_per_worker × context_length. Intensity = ring_factor ×
        model_bytes / training_FLOPs. Balance = bandwidth / peak_FLOPs.
        The denominator counts forward and backward work on local tokens using
        active parameters. More local tokens spread the same transfer over more work.

        Assumptions: Parameter-dominated training and the registry ring factor. Sparse workloads
        execute their active parameters and synchronize the full gradient replica.

        Excludes: Attention work, collective startup, overlap, and achieved compute efficiency.

        References
        ----------
        Derivation: Divide the time for transfer by the time for arithmetic at peak. The ratio
        equals bytes per operation divided by the link's bytes per peak operation.

        Examples
        --------
        >>> from mlsysim import Models
        >>> from mlsysim.core.units import Q_
        >>> from mlsysim.solvers import CommunicationIntensityModel
        >>> CommunicationIntensityModel().solve(Models.Language.Llama3_8B, 1, Q_('100 GB/s'),
        ...     Q_('100 TFLOP/s')).intensity > 0
        True
        """
        from ...literature.registry import Literature
        from ...physics.transformer import calc_transformer_training_flops
        tokens = sequences_per_worker * model.context_length
        sent = (float(Literature.Communication.RingAllreduceFactor) * model.size_in_bytes(precision)).to("byte")
        # Sparse routing can skip arithmetic while the worker still sends the full gradient.
        compute_params = getattr(model, "effective_compute_parameters", model.parameters)
        flops = calc_transformer_training_flops(compute_params, tokens)
        return CommunicationIntensityResult(
            local_tokens=tokens, bytes_per_step=sent, flops_per_step=flops,
            intensity=(sent.to("byte").magnitude / flops.to("flop").magnitude),
            balance=(link_bandwidth.to("byte/second").magnitude / peak_flops.to("flop/second").magnitude),
            compute_time_at_peak=(flops / peak_flops).to("second"),
        )


class AlphaBetaModel(ForwardModel):
    """
    Message time on each path and the size at which transmission takes as long as startup.

    **The question.** Would a shorter startup or a faster link help more for these messages?

    **Where time goes.** Every message pays a startup delay, alpha, even if it carries very little
    data. The bytes then take time in proportion to their size. Multiply alpha by bandwidth to find
    how many bytes could travel during startup.

    **A worked case.** At 1 GB/s a 1 MB message spends 1 ms on the wire. With 1 ms of startup the
    total is 2 ms. Larger messages still pay the same startup, but transmission accounts for more of
    the delay.

    The model assigns each path a constant startup and bandwidth. A queue at a busy switch can
    change both.

    Literature Source: Hockney (1994), "The communication challenge for MPP".
    """
    requires = ("alphas", "bandwidths", "messages")
    produces = AlphaBetaResult

    def solve(self, alphas: Dict[str, Quantity], bandwidths: Dict[str, Quantity],
              messages: Dict[str, Quantity]) -> AlphaBetaResult:
        """Evaluate startup and wire time for named messages and paths.

        Parameters
        ----------
        alphas : Dict[str, Quantity]
            Mapping of path names to nonnegative startup times.
        bandwidths : Dict[str, Quantity]
            Mapping of path names to positive bandwidths in byte/s.
        messages : Dict[str, Quantity]
            Mapping of message names to nonnegative byte quantities.

        Returns
        -------
        AlphaBetaResult
            Per-path message times and wire times in seconds, with crossover bytes.

        Notes
        -----
        Equation: time = alpha + message_bytes / bandwidth. crossover_bytes = alpha × bandwidth.

        Assumptions: Every alpha path has a bandwidth entry. Both terms are constant per path.

        Excludes: Congestion, packetization, and throughput variation.

        References
        ----------
        Derivation: Set transmission time equal to startup time and multiply both sides by bandwidth
        to obtain the crossover size.

        Examples
        --------
        >>> from mlsysim import Models
        >>> from mlsysim.core.units import Q_
        >>> from mlsysim.solvers import AlphaBetaModel
        >>> AlphaBetaModel().solve({'p': Q_('1 ms')}, {'p': Q_('1 GB/s')},
        ...     {'m': Q_('1 MB')}).times['p']['m'].to('ms').magnitude == 2
        True
        """
        from ...physics.communication import calc_alpha_beta_crossover, calc_point_to_point_time
        times, wire = {}, {}
        for path, alpha in alphas.items():
            beta = bandwidths[path]
            times[path] = {m: calc_point_to_point_time(n, alpha, beta) for m, n in messages.items()}
            wire[path] = {m: (n / beta).to("second") for m, n in messages.items()}
        cross = {path: calc_alpha_beta_crossover(alpha, bandwidths[path]) for path, alpha in alphas.items()}
        return AlphaBetaResult(alphas=dict(alphas), bandwidths=dict(bandwidths), messages=dict(messages),
                               times=times, transmission_times=wire, crossovers=cross)


class BisectionModel(ForwardModel):
    """
    How much training throughput a ring loses when links between cluster halves are scarce.

    **The question.** Can a narrow path between racks slow a step even when every device has a fast
    link?

    **A demanding placement.** Divide the cluster into equal halves and alternate ring neighbors
    between them. Every send crosses the divide. Count the devices sending in one direction and
    multiply by the bytes each sends. Compare that traffic with the combined bandwidth in the same
    direction.

    **From transfer to step.** Oversubscription means the shared links carry less than the sum of
    the device link rates. Stretch only the communication part of the step by that ratio. The
    reciprocal of the new relative step time gives relative throughput. The lost share of cluster
    cost represents equivalent idle capacity.

    A ring that visits nearby workers together crosses the divide less often. This placement can
    overstate the penalty for such a ring.
    """
    requires = ("n_devices", "link_bandwidth", "oversubscription_ratio")
    produces = BisectionResult

    def solve(self, n_devices: int, link_bandwidth: Quantity, oversubscription_ratio: float,
              payload_per_device: Quantity, communication_fraction: float,
              cluster_cost: Quantity) -> BisectionResult:
        """Bound collective traffic through a worst-case bisection placement.

        Parameters
        ----------
        n_devices : int
            Even device count at least two.
        link_bandwidth : Quantity
            Positive link bandwidth in byte/s.
        oversubscription_ratio : float
            Full-cut bandwidth divided by available bandwidth. Use one for a full
            cut and larger ratios for slower cuts. Faster cuts give negative idle costs.
        payload_per_device : Quantity
            Positive collective payload per device in bytes.
        communication_fraction : float
            Fraction of baseline step spent communicating, between zero and one.
        cluster_cost : Quantity
            Nonnegative capital cost in currency units.

        Returns
        -------
        BisectionResult
            Cut bandwidths, crossing GB, communication seconds, slowdown and
            throughput ratios, and idle-equivalent capital cost.

        Notes
        -----
        Equation: crossing = floor(N/2) × payload × ring_factor. cut_bandwidth = floor(N/2) ×
        link_bandwidth / oversubscription. Throughput = 1 / (1-f+f × r).

        Assumptions: Even device groups with alternating placement across the cut and positive
        traffic.

        Excludes: Alternative rank placement, overlap changes, and monetary accounting beyond
        idle-capacity equivalence.

        References
        ----------
        Derivation: Each sender on one side contributes its ring traffic to the cut. Divide those
        bytes by the shared rate. Only the communication share of the step slows down.

        Examples
        --------
        >>> from mlsysim import Models
        >>> from mlsysim.core.units import Q_
        >>> from mlsysim.solvers import BisectionModel
        >>> BisectionModel().solve(4, Q_('100 GB/s'), 2, Q_('1 GB'), 0.5,
        ...     Q_('100 USD')).slowdown == 2
        True
        """
        from ...physics.communication import calc_bisection_bandwidth, calc_oversubscription_effect
        validate_at_least(oversubscription_ratio, 1.0, "oversubscription_ratio")
        side = n_devices // 2
        full = calc_bisection_bandwidth(side, link_bandwidth)
        over = calc_bisection_bandwidth(side, link_bandwidth, oversubscription_ratio=oversubscription_ratio)
        factor = calc_ring_allreduce_data_factor(n_devices)
        # Count one direction because the cut bandwidth also describes one direction.
        crossing = side * payload_per_device * factor
        t_full = (crossing / full).to("second")
        t_over = (crossing / over).to("second")
        rel, loss = calc_oversubscription_effect(communication_fraction, oversubscription_ratio)
        return BisectionResult(
            devices_per_side=side, bisection_full=full, bisection_oversubscribed=over,
            ring_factor=factor, crossing_bytes=crossing.to("GB"), time_full=t_full,
            time_oversubscribed=t_over, slowdown=(t_over / t_full).to("").magnitude,
            relative_throughput=rel, throughput_loss=loss, idle_cost=loss * cluster_cost,
        )


class IncastModel(ForwardModel):
    """
    How quickly a burst fills a switch buffer and how long the buffer takes to drain.

    **The question.** Will the buffer fill before the senders can react?

    **What accumulates.** The output port keeps transmitting during the burst. Only the excess input
    fills the buffer. If the port keeps up, the fill time is infinite. Once arrivals stop, a full
    buffer drains at the output rate.

    **A worked case.** With 2 senders at 1 GB/s each and an output at 1 GB/s, the queue grows at 1
    GB/s. An empty 1 MB buffer fills in 1 ms. With a feedback round trip of 1 ms, that leaves no
    time to spare.

    The bandwidth-delay product counts bytes the output can send during that round trip. The
    estimate assumes sustained arrivals until the buffer fills. It does not predict drops or a
    sender's response.
    """
    requires = ("n_senders", "sender_bandwidth", "egress_bandwidth", "buffer")
    produces = IncastResult

    def solve(self, n_senders: int, sender_bandwidth: Quantity, egress_bandwidth: Quantity,
              buffer: Quantity, feedback_rtt: Quantity) -> IncastResult:
        """Estimate buffer fill and drain under sustained incast.

        Parameters
        ----------
        n_senders : int
            Positive number of simultaneous senders.
        sender_bandwidth : Quantity
            Positive bandwidth offered by each sender in byte/s.
        egress_bandwidth : Quantity
            Positive shared egress bandwidth in byte/s.
        buffer : Quantity
            Positive buffer capacity in bytes.
        feedback_rtt : Quantity
            Nonnegative feedback round-trip time.

        Returns
        -------
        IncastResult
            Offered and net fill bandwidths, dimensionless oversubscription,
            fill/drain microseconds, and bandwidth-delay product in KB.

        Notes
        -----
        Equation: offered = senders × sender_bandwidth. For positive net input, fill_time = buffer /
        (offered-egress). drain_time = buffer / egress. BDP = egress × RTT.

        Assumptions: The buffer starts empty. Rates stay constant and the output rate is positive.

        Excludes: Congestion control reactions, dropped packets, and finite burst termination.

        References
        ----------
        Derivation: During every second of the burst the queue gains the arriving bytes less those
        transmitted. Divide the available space by that net rate when it is positive.

        Examples
        --------
        >>> from mlsysim import Models
        >>> from mlsysim.core.units import Q_
        >>> from mlsysim.solvers import IncastModel
        >>> IncastModel().solve(2, Q_('1 GB/s'), Q_('1 GB/s'), Q_('1 MB'),
        ...     Q_('1 ms')).oversubscription == 2
        True
        """
        offered = n_senders * sender_bandwidth
        net = offered - egress_bandwidth
        overflow = (
            (buffer / net).to("microsecond")
            if net.to("byte/second").magnitude > 0
            else float("inf") * Q_("microsecond")
        )
        return IncastResult(
            offered_load=offered, oversubscription=(offered / egress_bandwidth).to("").magnitude,
            net_fill_rate=net, overflow_time=overflow,
            drain_time=(buffer / egress_bandwidth).to("microsecond"),
            bandwidth_delay_product=(egress_bandwidth * feedback_rtt).to("KB"),
        )


