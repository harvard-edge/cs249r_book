"""How data movement limits training and remote inference.

Start with ``TransferScenario`` for the time to move a payload. ``AlphaBetaScenario`` adds the wait
before the first byte moves. The network scenarios follow packets through switches, shared ports
and congested buffers.

Training scenarios compare ways to combine gradients, route tokens and hide transfers behind
computation. The last scenarios test whether a remote link can meet a deadline or carry raw video.

Public compatibility imports remain in ``mlsysim.engine.scenario_types``.
"""

from __future__ import annotations
from typing import Dict, List, Optional
from ...core.types import Quantity
from ...core.units import Q_
from ...hardware.types import HardwareNode
from ...models.types import Workload
from ...systems.types import Fleet
from .base import BaseScenario


class TransferScenario(BaseScenario):
    """A job must move the same data over a choice of links.

    Read ``result`` to compare transfer times. A faster link frees the job sooner, but the egress
    bill stays the same because the provider charges by the byte.

    Notes
    -----
    Equation: ``TransferLadderModel`` computes transfer times in milliseconds by link. Divide the
    bytes in all copies by each link's bandwidth.

    Assumptions: Payload copies are identical. Each named link sustains its rated bandwidth.
    Optional prices must be populated before cost properties are used.

    Excludes: Protocol framing, connection setup, contention, and volume discounts.

    References
    ----------
    Implementation reference: ``mlsysim.physics.transfer_time``,
    ``mlsysim.solvers.TransferLadderModel``.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.BufferTransfer10GB
    >>> str(case.total_bytes)
    '10 GB'
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    payload: Quantity
    links: Dict[str, Quantity]  # bandwidth by link
    copies: int = 1
    egress_rate: Optional[Quantity] = None  # USD per byte moved out
    compute_price: Optional[Quantity] = None  # USD per accelerator-hour
    job_time: Optional[Quantity] = None  # compute duration for comparison with the transfer

    @property
    def total_bytes(self) -> Quantity:
        """Total payload counted across every copy (the payload's byte unit).

        Equation: ``copies * payload``.
        """
        return self.copies * self.payload

    def transfer_time(self, link: str) -> Quantity:
        """Transfer time in seconds on the selected link.

        Equation: Total bytes divided by link bandwidth.
        """
        from ...physics import transfer_time

        return transfer_time(self.total_bytes, self.links[link])

    @property
    def egress_cost(self) -> Quantity:
        """Fee for moving every counted byte out of the provider (USD).

        Equation: ``total_bytes * egress_rate``.
        """
        return (self.total_bytes * self.egress_rate).to("dollar")

    @property
    def egress_compute_hours(self) -> Quantity:
        """Accelerator-hours that the transfer fee could buy.

        Equation: ``egress_cost / compute_price``.
        """
        return (self.egress_cost / self.compute_price).to("hour")

    @property
    def result(self):
        """Transfer times in milliseconds by link.

        Equation: Divide the bytes in all copies by each link's bandwidth.
        """
        from ..solvers import TransferLadderModel

        return TransferLadderModel().solve(self.total_bytes, self.links)


class TensorParallelScenario(BaseScenario):
    """Several devices split the arithmetic inside each layer.

    Workers have to combine partial answers before continuing. Read ``result`` for the time these
    exchanges add. Longer sequences enlarge every exchange even when the weights stay the same.

    Notes
    -----
    Equation: ``TensorParallelCommModel`` multiplies sequences per microbatch by tokens per
    sequence, hidden width and two bytes per value. With N devices, each sends (N - 1)/N of that
    tensor to combine chunks and the same amount to distribute them. ``traffic_per_device`` covers
    one exchange. Multiply by layers and exchanges per layer, then divide by bandwidth for
    communication time per step.

    Assumptions: Half-precision activations and equal exchanges across layers.

    Excludes: Overlap and startup delays.

    References
    ----------
    Implementation reference: ``mlsysim.solvers.TensorParallelCommModel``.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.Gpt3TensorParallelStepDgxH100
    >>> type(case.result).__name__
    'TensorParallelCommResult'
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    workload: Workload
    tp_size: int  # devices sharing a layer
    microbatch: int  # sequences per microbatch
    link_bandwidth: Quantity
    compute_time: Quantity  # stated compute per step, not derived
    # Tokens per sequence (default: the model's
    # context length) and AllReduces per layer per step (default: two forward,
    # two backward, as in Shoeybi et al. 2019).
    seq_len: Optional[int] = None
    collectives_per_layer: int = 4

    @property
    def result(self):
        """Bytes per device per exchange and communication time per step in milliseconds.

        Equation: Multiply activation bytes by the ring traffic factor and exchanges per step, then
        divide by bandwidth.
        """
        from ..solvers import TensorParallelCommModel

        return TensorParallelCommModel().solve(
            self.workload,
            self.tp_size,
            self.microbatch,
            self.link_bandwidth,
            self.compute_time,
            seq_len=self.seq_len,
            collectives_per_layer=self.collectives_per_layer,
        )


class GradientSyncScenario(BaseScenario):
    """Training workers combine gradients after each local step.

    Faster arithmetic shortens only the local part. Compare step times in ``result`` across links.
    Sending the same bits faster need not save energy when each bit costs the same.

    Notes
    -----
    Equation: ``GradientSyncModel`` adds transfer time to compute time divided by speedup.
    Multiply bits sent by ``energy_per_bit`` for joules per step and by ``steps`` again for the
    run. Without a bit cost, both energy fields contain zero as a placeholder.

    Assumptions: In a large ring each worker sends nearly the full gradient once to sum chunks and
    again to distribute them. Charging twice the gradient size overstates traffic in small groups.

    Excludes: Overlap, compute energy and idle power.

    References
    ----------
    Implementation reference: ``mlsysim.solvers.GradientSyncModel``.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.Gpt3GradientSync
    >>> type(case.result).__name__
    'GradientSyncResult'
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    workload: Workload
    precision: str = "fp16"
    links: Dict[str, Quantity]  # bandwidth by link
    compute_time: Quantity  # stated local compute per step, not derived
    energy_per_bit: Optional[Quantity] = None  # joules per transmitted bit
    steps: int = 1
    compute_speedup: float = 1.0  # a faster accelerator divides only the compute term

    @property
    def result(self):
        """Step times by link in seconds and synchronization energy in joules.

        Equation: Add gradient transfer time to local compute time after speedup.
        """
        from ..solvers import GradientSyncModel

        return GradientSyncModel().solve(
            self.workload,
            self.precision,
            self.links,
            self.compute_time,
            self.energy_per_bit,
            self.steps,
            self.compute_speedup,
        )


class DataParallelIntensityScenario(BaseScenario):
    """A worker processes local sequences before sharing gradients.

    More local tokens buy more arithmetic per byte sent. Read ``result`` for the network demand per
    operation at peak speed. A faster processor can put more pressure on the same link.

    Notes
    -----
    Equation: ``CommunicationIntensityModel`` divides twice the full half-precision gradient size
    by local training work. Each active parameter costs six floating-point operations per token
    for the forward and backward passes. If bytes per operation exceed link bandwidth divided by
    peak compute rate, transfer takes longer than arithmetic at peak.

    Assumptions: Each worker processes full context windows and sends gradients around a large
    ring.

    Excludes: Attention score and value products, startup and reductions in sustained compute
    rate.

    References
    ----------
    Implementation reference: ``mlsysim.solvers.CommunicationIntensityModel``.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.Gpt3DataParallelIntensity
    >>> type(case.result).__name__
    'CommunicationIntensityResult'
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    workload: Workload
    sequences_per_worker: int
    link_bandwidth: Quantity
    accelerator: HardwareNode

    @property
    def result(self):
        """Demand and capacity in bytes per operation.

        Equation: Compare bytes sent per training operation with link rate / peak compute rate.
        """
        from ..solvers import CommunicationIntensityModel

        return CommunicationIntensityModel().solve(
            self.workload, self.sequences_per_worker, self.link_bandwidth, self.accelerator.compute.peak_flops
        )


class AlphaBetaScenario(BaseScenario):
    """A sender chooses a path for short messages and long transfers.

    A link with a high data rate can still start slowly. Read ``result`` for the size where time on
    the wire matches startup on each path. Below it, reducing startup helps most.

    Notes
    -----
    Equation: ``AlphaBetaModel`` computes message durations in seconds and crossover sizes in bytes.
    Add startup delay to message bytes divided by path bandwidth.

    Assumptions: Each message pays one startup.

    Excludes: Queueing and concurrent sends.

    References
    ----------
    Implementation reference: ``mlsysim.solvers.AlphaBetaModel``.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.AlphaBetaNdrRoce
    >>> type(case.result).__name__
    'AlphaBetaResult'
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    alphas: Dict[str, Quantity]  # startup delay by path
    bandwidths: Dict[str, Quantity]
    messages: Dict[str, Quantity]  # payload size by message

    @property
    def result(self):
        """Message durations in seconds and crossover sizes in bytes.

        Equation: Add startup delay to message bytes divided by path bandwidth.
        """
        from ..solvers import AlphaBetaModel

        return AlphaBetaModel().solve(self.alphas, self.bandwidths, self.messages)


class LinkBuildoutScenario(BaseScenario):
    """A cluster needs link modules for every accelerator.

    More ports per device increase both the purchase bill and the power draw. Read ``total_power``
    for the ongoing load. An idle fleet still has the same installed module count.

    Notes
    -----
    Equation: Multiply links per device by fleet size, then by watts or price per link.

    Assumptions: Every counted link receives the same unit cost and module-power value;
    links-per-device already handles any shared ownership convention.

    Excludes: Switch chassis, cooling, installation, and network utilization.

    References
    ----------
    Derivation: Count installed modules across all devices before adding their individual prices and
    power ratings.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.SpineOpticsTraining10K
    >>> round(case.n_links, 4)
    20000
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    fleet: Fleet
    links_per_device: int
    cost_per_link: Quantity
    power_per_link: Quantity

    @property
    def n_links(self) -> int:
        """Total link count across the fleet (links).

        Equation: ``links_per_device * fleet.total_accelerators``.
        """
        return self.links_per_device * self.fleet.total_accelerators

    @property
    def total_cost(self) -> Quantity:
        """Purchase cost of all counted link modules (the input currency).

        Equation: ``n_links * cost_per_link``.
        """
        return self.n_links * self.cost_per_link

    @property
    def total_power(self) -> Quantity:
        """Rated power of all counted link modules (kW).

        Equation: ``n_links * power_per_link``.
        """
        return (self.n_links * self.power_per_link).to("kW")


class BandwidthDelayScenario(BaseScenario):
    """A sender keeps transmitting while it waits for feedback.

    The data already on the wire occupies part of its sending window. Read ``product`` for the bytes
    in flight. A faster link needs a larger window at the same delay.

    Notes
    -----
    Equation: Bytes in flight = link rate times delay.

    Assumptions: A link transmits continuously at the stated line rate during a constant delay.

    Excludes: Actual buffer occupancy, packet headers, and loss behavior.

    References
    ----------
    Derivation: Each second of delay keeps another second of transmitted data in flight.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.GoBackNResendNdr
    >>> str(case.product)
    '250.0 KB'
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    link_bandwidth: Quantity
    delay: Quantity  # time over which data stays in flight

    @property
    def product(self) -> Quantity:
        """Bytes transmitted at line rate during the stated delay (decimal KB).

        Equation: ``link_bandwidth * delay``.
        """
        return (self.link_bandwidth * self.delay).to("KB")


class OversubscriptionScenario(BaseScenario):
    """A cluster has fewer links between its halves than its edge ports could feed.

    The narrower cut stretches the communication part of training. Read ``result`` for the
    throughput penalty. The penalty depends on how much of the original step used the network.

    Notes
    -----
    Equation: ``BisectionModel`` computes crossing times in seconds and fractional throughput loss.
    Divide crossing bytes by cut bandwidth and stretch only the communication share of the step.

    Assumptions: Half the fleet sends across the cut at the modeled rate.

    Excludes: Traffic placement and overlap with arithmetic.

    References
    ----------
    Implementation reference: ``mlsysim.solvers.BisectionModel``.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.RingAllReduceAcross4to1Spine
    >>> type(case.result).__name__
    'BisectionResult'
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    fleet: Fleet
    link_bandwidth: Quantity
    oversubscription_ratio: float
    payload_per_device: Quantity
    communication_fraction: float  # share of original step time spent communicating
    cluster_cost: Quantity

    @property
    def result(self):
        """Crossing times in seconds and fractional throughput loss.

        Equation: Divide crossing bytes by cut bandwidth and stretch only the communication share of
        the step.
        """
        from ..solvers import BisectionModel

        return BisectionModel().solve(
            self.fleet.total_accelerators,
            self.link_bandwidth,
            self.oversubscription_ratio,
            self.payload_per_device,
            self.communication_fraction,
            self.cluster_cost,
        )


class FatTreeScenario(BaseScenario):
    """A cluster connects hosts through tiers of switches.

    Ports used to reach the next tier cannot also attach hosts. Compare ``hosts`` with ``switches``.
    Adding a tier multiplies host capacity but also requires switches far from the hosts.

    Notes
    -----
    Equation: With h equal to half the port count, host capacity is twice h raised to the tier
    count.

    Assumptions: The topology is a fully populated nonblocking fat-tree with an even radix, with
    equal numbers of uplinks and downlinks below the top tier.

    Excludes: Partial population, oversubscription, faults, and routing imbalance.

    References
    ----------
    A non-blocking fat-tree of radix-``radix`` switches (Al-Fares et al. 2008).

    Implementation reference: ``mlsysim.physics.communication.calc_fat_tree_hosts``,
    ``mlsysim.physics.communication.calc_fat_tree_switches``.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.FatTreeNdrSwitch
    >>> round(case.two_tier_hosts, 4)
    2048
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    radix: int  # ports per switch

    def hosts(self, tiers: int) -> int:
        """Host count supported by a full nonblocking fat-tree at a chosen tier count (hosts).

        Equation: With h ports per half switch and L tiers, capacity is twice h^L.
        """
        from ...physics.communication import calc_fat_tree_hosts

        return calc_fat_tree_hosts(self.radix, tiers)

    def switches(self, tiers: int) -> int:
        """Switch count for the chosen full fat-tree (switches).

        Equation: With h ports per half switch and L tiers, multiply h^L by twice L minus one,
        then divide by h.
        """
        from ...physics.communication import calc_fat_tree_switches

        return calc_fat_tree_switches(self.radix, tiers)

    @property
    def two_tier_hosts(self) -> int:
        """Host count for the two-tier specialization (hosts).

        Equation: ``hosts(2)``.
        """
        return self.hosts(2)

    @property
    def three_tier_hosts(self) -> int:
        """Host count for the three-tier specialization (hosts).

        Equation: ``hosts(3)``.
        """
        return self.hosts(3)

    @property
    def three_tier_switches(self) -> int:
        """Switch count for the three-tier specialization (switches).

        Equation: ``switches(3)``.
        """
        return self.switches(3)

    @property
    def pod_hosts(self) -> int:
        """Hosts in one standard fat-tree pod.

        Equation: ``(radix // 2) ** 2``.
        """
        return (self.radix // 2) ** 2


class TorusScenario(BaseScenario):
    """A cluster connects neighbors in a grid that wraps around at the edges.

    Compare ``torus_bisection`` with ``fat_tree_bisection`` for traffic crossing the middle. The
    torus cut grows like a face of the grid, while its population grows like the entire grid.

    Notes
    -----
    Equation: Cut bandwidth = links across the split times bandwidth per link.

    Assumptions: Endpoints form a regular cubic torus and links have equal bandwidth. Side length is
    rounded for non-perfect powers.

    Excludes: The rounded geometry need not preserve endpoint count exactly. Failures and
    adaptive-routing congestion.

    References
    ----------
    Implementation reference: ``mlsysim.physics.communication.calc_torus_bisection_links``,
    ``mlsysim.physics.communication.calc_torus_diameter``,
    ``mlsysim.physics.communication.calc_fat_tree_path_switches``.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.TorusVsFatTree4K
    >>> round(case.side, 4)
    16
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    n_endpoints: int
    link_bandwidth: Quantity
    dims: int = 3
    fat_tree_tiers: int = 3

    @property
    def side(self) -> int:
        """Integer side length used for the cubic-torus approximation (endpoints per side).

        Equation: Round the ``dims``-th root of ``n_endpoints``.
        """
        return round(self.n_endpoints ** (1 / self.dims))

    @property
    def torus_cut_links(self) -> int:
        """Links across a planar torus cut. An odd side length gives unequal groups.

        Equation: Each ring through a face crosses twice because it wraps around. Double the
        number of endpoints on that face.
        """
        from ...physics.communication import calc_torus_bisection_links

        return calc_torus_bisection_links(self.side, self.dims)

    @property
    def fat_tree_cut_links(self) -> int:
        """Links in the comparison's full-bandwidth half-fleet cut.

        Equation: ``n_endpoints // 2``.
        """
        return self.n_endpoints // 2

    @property
    def torus_bisection(self) -> Quantity:
        """Rate across the torus cut in link bandwidth units.

        Equation: ``torus_cut_links * link_bandwidth``.
        """
        return self.torus_cut_links * self.link_bandwidth

    @property
    def fat_tree_bisection(self) -> Quantity:
        """Rate across the full fat-tree cut in link bandwidth units.

        Equation: ``fat_tree_cut_links * link_bandwidth``.
        """
        return self.fat_tree_cut_links * self.link_bandwidth

    @property
    def torus_diameter(self) -> int:
        """Longest minimum-hop path in the modeled regular torus (hops).

        Equation: Multiply dimension count by half the side length rounded down.
        """
        from ...physics.communication import calc_torus_diameter

        return calc_torus_diameter(self.side, self.dims)

    @property
    def fat_tree_path_switches(self) -> int:
        """Switch traversals on the comparison's full-height fat-tree path (switches).

        Equation: Count each tier on both paths and count the shared top switch only once.
        """
        from ...physics.communication import calc_fat_tree_path_switches

        return calc_fat_tree_path_switches(self.fat_tree_tiers)


class HopPathScenario(BaseScenario):
    """Packets follow routes through different numbers of switches.

    Each extra switch adds delay even when the packet is tiny. Compare ``latencies`` for the
    switching part alone. Equal hop counts tie here even if cable lengths differ.

    Notes
    -----
    Equation: Route delay = switch count times delay per switch.

    Assumptions: Every switch traversal contributes the same supplied latency, which adds along the
    named path.

    Excludes: Serialization, propagation, and queueing delay.

    References
    ----------
    Implementation reference: ``mlsysim.physics.communication.calc_hop_latency``.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.RailVsLeafSpineHops
    >>> str(next(iter(case.latencies.values())))
    '1.8×10⁻⁶ s'
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    hop_latency: Quantity
    hops: Dict[str, int]

    @property
    def latencies(self) -> Dict[str, Quantity]:
        """Switch-delay contribution of each named path.

        Equation: Multiply each path length in hops by the delay per hop.
        """
        from ...physics.communication import calc_hop_latency

        return {k: calc_hop_latency(n, self.hop_latency) for k, n in self.hops.items()}


class IncastScenario(BaseScenario):
    """Many senders converge on a single output port.

    The switch drains data even as the burst arrives. Compare the fill time in ``result`` with the
    feedback delay. If the buffer fills first, senders cannot slow down in time.

    Notes
    -----
    Equation: ``IncastModel`` computes buffer fill and drain times in microseconds. Divide buffer
    bytes by excess input rate for filling and by output rate for draining.

    Assumptions: An initially empty buffer sees steady simultaneous sends.

    Excludes: Competing traffic and gradual rate changes.

    References
    ----------
    Implementation reference: ``mlsysim.solvers.IncastModel``.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.IncastSuperPodUnit
    >>> type(case.result).__name__
    'IncastResult'
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    n_senders: int
    sender_bandwidth: Quantity
    egress_bandwidth: Quantity
    buffer: Quantity  # available queue space in bytes
    feedback_rtt: Quantity

    @property
    def result(self):
        """Buffer fill and drain times in microseconds.

        Equation: Divide buffer bytes by excess input rate for filling and by output rate for
        draining.
        """
        from ..solvers import IncastModel

        return IncastModel().solve(
            self.n_senders, self.sender_bandwidth, self.egress_bandwidth, self.buffer, self.feedback_rtt
        )


class ComponentExposureScenario(BaseScenario):
    """A fleet contains many copies of a part that rarely fails.

    Read ``p_any`` for the chance that at least one is affected. The expected count can keep growing
    long after that probability approaches certainty.

    Notes
    -----
    Equation: Multiply the chances that each part escapes, then take the complement.

    Assumptions: The multiplicity hierarchy determines total component count. Event probability has
    one shared interpretation and interval. Probability-of-any calculations require independence.

    Excludes: Correlated events are absent, even though expected-count arithmetic itself does not
    require independence.

    References
    ----------
    Implementation reference: ``mlsysim.physics.reliability.calc_all_up_availability``.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.TransceiverDegradationRoce4K
    >>> round(case.n_components, 4)
    24576
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    counts: Dict[str, int]  # multiplicities at successive levels of the fleet
    probability: float  # event probability per part over the interval

    @property
    def n_components(self) -> int:
        """Total components in the hierarchy.

        Equation: Product of every multiplicity in ``counts``.
        """
        n = 1
        for c in self.counts.values():
            n *= c
        return n

    @property
    def expected_events(self) -> float:
        """Expected affected-component count in the input probability's interval (events).

        Equation: ``n_components * probability``.
        """
        return self.n_components * self.probability

    @property
    def p_none(self) -> float:
        """Probability that none of the components is affected.

        Equation: Raise the unaffected probability to the component count.
        """
        from ...physics.reliability import calc_all_up_availability

        return calc_all_up_availability(1 - self.probability, self.n_components)

    @property
    def p_any(self) -> float:
        """Probability that at least one component is affected.

        Equation: ``1 - p_none``.
        """
        return 1 - self.p_none


class SilentSlowdownScenario(BaseScenario):
    """A job keeps running after its network slows down.

    Read ``lost_cost`` for the rental value of lost device time. Compare with
    ``no_overlap_slowdown`` when only transfers stretch. Losing a fraction of bandwidth adds a
    larger fraction to transfer time.

    Notes
    -----
    Equation: Multiply billed device-hours by the lost fraction and hourly price.

    Assumptions: Lost fractions allocate the rental bill for the run. The no-overlap
    example keeps computation constant and stretches only communication.

    Excludes: Root-cause inference and recovery dynamics.

    References
    ----------
    Derivation: An idle accelerator still incurs its hourly rental charge for the duration of the
    stall.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.DegradedTransceiverRun1K
    >>> float(round(case.device_hours, 4))
    737280.0
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    fleet: Fleet
    run_duration: Quantity
    slowdowns: Dict[str, float]  # lost shares of billed time by case
    device_hour_rate: Quantity  # USD per device-hour
    bandwidth_loss: float  # fraction of link rate lost
    communication_fraction: float  # share of original step time spent communicating

    @property
    def device_hours(self) -> float:
        """Aggregate billed accelerator-time over the run (accelerator-hours returned as a scalar).

        Equation: Fleet accelerator count times run duration.
        """
        return (self.fleet.total_accelerators * self.run_duration).to("hour").magnitude

    @property
    def lost_device_hours(self) -> Dict[str, float]:
        """Accelerator-hours lost in each slowdown case.

        Equation: ``device_hours * fraction`` for each named case.
        """
        return {k: self.device_hours * f for k, f in self.slowdowns.items()}

    @property
    def lost_cost(self) -> Dict[str, Quantity]:
        """Rental value of each allocated device-time loss (USD per named case).

        Equation: Lost accelerator-hours times the hourly price.
        """
        rate = self.device_hour_rate.to("USD/hour").magnitude
        return {k: Q_(h * rate, "USD") for k, h in self.lost_device_hours.items()}

    @property
    def no_overlap_slowdown(self) -> float:
        """Fractional increase in step time if transfers cannot overlap arithmetic.

        Equation: Multiply the communication share by bandwidth lost / bandwidth remaining.
        """
        f = self.communication_fraction
        return (1 - f) + f / (1 - self.bandwidth_loss) - 1


class NicSharingScenario(BaseScenario):
    """Several virtual interfaces share one network card.

    Read ``slice_rate`` for a fair share under contention. The separate ``burst_time`` assumes a
    sender can use the whole card, so it can be much shorter than a capped transfer.

    Notes
    -----
    Equation: Divide card bandwidth among interfaces for the cap, or burst bytes by full bandwidth
    for the burst.

    Assumptions: Virtual functions share equal line-rate caps. The separate burst example can
    temporarily use the whole NIC.

    Excludes: Fair-queueing dynamics, protocol overhead, and burst-credit rules.

    References
    ----------
    Derivation: Equal shares sum to the card rate. An isolated burst can instead consume that entire
    rate.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.SriovNdrNic
    >>> str(case.slice_rate)
    '50.0 Gbps'
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    nic_bandwidth: Quantity
    n_virtual_functions: int
    burst_size: Quantity

    @property
    def slice_rate(self) -> Quantity:
        """Equal rate cap per virtual function (bandwidth).

        Equation: ``nic_bandwidth / n_virtual_functions``.
        """
        return self.nic_bandwidth / self.n_virtual_functions

    @property
    def burst_time(self) -> Quantity:
        """Serialization duration of a burst using the full NIC line rate (seconds).

        Equation: ``burst_size / nic_bandwidth``.
        """
        return (self.burst_size / self.nic_bandwidth).to("second")


class SlowdownDiagnosisScenario(BaseScenario):
    """Training steps take longer after a network link degrades.

    Compare ``slowdown`` with the gap between expected and observed bandwidth. A healthy link
    already delivers less payload than its port rating when protocol traffic uses part of the wire.

    Notes
    -----
    Equation: Step increase = extra step time / original time. Delivered rate = healthy payload rate
    times measured fraction.

    Assumptions: Before/after steps contain the same work, and expected and measured bandwidth
    fractions refer to the same path.

    Excludes: The arithmetic does not identify the cause of a slowdown or collect measurements.

    References
    ----------
    Derivation: Apply the healthy payload fraction first because the test reports a fraction of
    healthy throughput.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.HalfRateLinkDiagnosis
    >>> round(case.slowdown, 4)
    0.1429
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    step_before: Quantity
    step_after: Quantity
    utilization_before: float
    utilization_after: float
    days_since_launch: int
    port_bandwidth: Quantity
    delivered_efficiency: float  # payload share a healthy link test reports
    measured_fraction: float  # the degraded pair's share of the expected rate

    @property
    def slowdown(self) -> float:
        """Relative increase from the healthy step duration.

        Equation: ``step_after / step_before - 1``.
        """
        return (self.step_after / self.step_before - 1).to("").magnitude

    @property
    def expected_bandwidth(self) -> Quantity:
        """Expected delivered link rate under the stated efficiency (bandwidth).

        Equation: ``delivered_efficiency * port_bandwidth``.
        """
        return self.delivered_efficiency * self.port_bandwidth

    @property
    def measured_bandwidth(self) -> Quantity:
        """Rate represented by the stated fraction of expected delivered rate (bandwidth).

        Equation: ``expected_bandwidth * measured_fraction``.
        """
        return self.expected_bandwidth * self.measured_fraction


class RingAttentionScenario(BaseScenario):
    """Attention workers pass keys and values around a ring.

    Larger chunks give a worker more arithmetic to do while the next block arrives. Read
    ``min_chunk_tokens`` for the overlap threshold. Faster arithmetic raises that threshold because
    the transfer has less time to finish.

    Notes
    -----
    Equation: For n tokens of width d and s bytes per element, scoring queries and applying the
    scores to values takes about 4 n² d operations. Keys and values take 2 n d s bytes. Equating
    compute and transfer times cancels d and leaves n = s times sustained operations per second
    divided by twice the link bandwidth.

    Assumptions: The selected arithmetic peak is multiplied by a supplied local efficiency, and the
    next block travels while the current block is processed.

    Excludes: Softmax, link startup, kernel scheduling, imperfect overlap and contention.

    References
    ----------
    Implementation reference: ``mlsysim.physics.communication.calc_ring_attention_min_chunk``.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.H100RingAttentionChunk
    >>> round(next(iter(case.min_chunk_tokens.values())), 4)
    1098.8889
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    accelerator: HardwareNode
    precision: str = "fp16_dense"
    local_efficiency: float  # fraction of peak compute rate sustained
    element_bytes: Quantity  # storage per key or value element
    links: Dict[str, Quantity]  # bandwidth by link

    @property
    def min_chunk_tokens(self) -> Dict[str, float]:
        """Minimum tokens per chunk to hide the transfer. Round up to a whole token.

        Equation: Divide element bytes times sustained compute rate by twice the link rate.
        """
        from ...physics.communication import calc_ring_attention_min_chunk

        rate = self.accelerator.registered_rate(self.precision) * self.local_efficiency
        elem = self.element_bytes.to("byte").magnitude
        return {k: calc_ring_attention_min_chunk(elem, rate, bw) for k, bw in self.links.items()}


class SyncStrategyScenario(BaseScenario):
    """Workers train together toward the same target accuracy.

    A larger global batch can reduce iteration count, but each iteration may take longer. Compare
    ``speedup`` with ``cost``. Finishing sooner can still cost more when every worker bills for the
    whole run.

    Notes
    -----
    Equation: Divide baseline training time by actual iterations times the longer iteration
    duration.

    Assumptions: Iterations to target are supplied for each strategy. Communication stretches a
    constant base iteration duration.

    Excludes: The inverse-square-root staleness learning-rate factor is an illustrative policy, not
    a convergence theorem.

    References
    ----------
    Derivation: Both runs stop at the same target. Multiply the steps each needs by the duration of
    its own step.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.TransformerBsp8Workers
    >>> round(case.global_batch, 4)
    256
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    workers: int
    per_worker_batch: int
    iterations: int
    communication_overhead: float  # extra time relative to local computation
    base_iterations: int  # one worker, same target
    base_iteration_time: Quantity
    device_hour_rate: Quantity  # USD per device-hour
    staleness: int = 0  # SSP bound; 0 is BSP

    @property
    def global_batch(self) -> int:
        """Samples processed in one global iteration.

        Equation: ``workers * per_worker_batch``.
        """
        return self.workers * self.per_worker_batch

    @property
    def ideal_iterations(self) -> float:
        """Iteration count under perfect sample-efficiency scaling (iterations).

        Equation: ``base_iterations / workers``.
        """
        return self.base_iterations / self.workers

    @property
    def iteration_time(self) -> Quantity:
        """Time per iteration in the base iteration time unit.

        Equation: ``base_iteration_time * (1 + communication_overhead)``.
        """
        return self.base_iteration_time * (1 + self.communication_overhead)

    @property
    def speedup(self) -> float:
        """Time-to-target speedup against the single-worker baseline.

        Equation: ``base_iterations / (iterations * (1 + communication_overhead))``.
        """
        return self.base_iterations / (self.iterations * (1 + self.communication_overhead))

    @property
    def sample_efficiency(self) -> float:
        """Ideal iteration count divided by actual target-reaching iteration count.

        Equation: ``ideal_iterations / iterations``.
        """
        return self.ideal_iterations / self.iterations

    @property
    def cost(self) -> float:
        """Rental bill for the modeled run (USD returned as a scalar).

        Equation: Iterations times iteration duration times worker count times device-hour price.
        """
        hours = (self.iterations * self.iteration_time * self.workers).to("hour")
        return (hours * self.device_hour_rate).to("USD").magnitude

    @property
    def stale_lr_factor(self) -> float:
        """Illustrative learning-rate reduction for stale gradients.

        Equation: ``1 / sqrt(1 + staleness)``.
        """
        return 1 / (1 + self.staleness) ** 0.5


class AllReduceScheduleScenario(BaseScenario):
    """Workers combine the same vector over a ring or a tree.

    A ring sends small chunks but starts many rounds. Compare the times in ``result`` as the group
    grows. A small saving per step can return many device-hours across a run.

    Notes
    -----
    Equation: ``AllReduceAlgorithmModel`` charges startup plus bytes / bandwidth each round. With
    N workers the ring sends a message divided by N in each of 2(N - 1) rounds. The tree sends a
    full message each round, but needs only twice the ceiling of log₂(N) rounds.
    ``crossover_exact`` equates the times. ``crossover_estimate`` approximates that size for large
    groups.

    Assumptions: Each round pays the same startup cost. The assumed saving applies to every step.

    Excludes: Application compute overlap and measurement-based validation of the assumed savings.

    References
    ----------
    Implementation reference: ``mlsysim.solvers.AllReduceAlgorithmModel``.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.DdpBucketRingNdr
    >>> type(case.result).__name__
    'AllReduceAlgorithmResult'
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    message: Quantity
    group_sizes: List[int]  # participating workers per comparison
    alpha: Quantity  # startup delay per message
    bandwidth: Quantity
    run_steps: int = 1
    time_saved_fraction: float = 0.0  # share of ring time removed per step

    @property
    def result(self):
        """Ring and tree times in seconds and crossover sizes in bytes.

        Equation: Add startup per round to transmitted bytes divided by bandwidth.
        """
        from ..solvers import AllReduceAlgorithmModel

        return AllReduceAlgorithmModel().solve(self.message, self.group_sizes, self.alpha, self.bandwidth)

    def saved_time(self, n: int) -> Quantity:
        """Per-step ring time saved at a stated fractional improvement (seconds).

        Equation: ``result.ring_time[n] * time_saved_fraction``.
        """
        return (self.result.ring_time[n] * self.time_saved_fraction).to("second")

    def saved_device_hours(self, n: int) -> float:
        """Aggregate device-time saved across the run (scalar device-hours).

        Equation: ``saved_time(n) * run_steps * n``.
        """
        return (self.saved_time(n) * self.run_steps * n).to("hour").magnitude


class MessageFusionScenario(BaseScenario):
    """A sender bundles small messages into a single transfer.

    Fusion pays startup once but still sends every byte. Read ``speedup`` with care. The separate
    baseline counts only startups, so it understates separate time for larger messages.

    Notes
    -----
    Equation: Divide separate startup time by one startup plus transmission of the full bundle.

    Assumptions: The separate-message baseline is startup-dominated and neglects its payload
    serialization, while the fused path includes serialization once.

    Excludes: Packing overhead and queueing. The comparison becomes inaccurate when individual
    transfer time is not small relative to startup.

    References
    ----------
    Derivation: Bundling removes all but the first startup and preserves the combined payload.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.RoutingMessageFusionNdr
    >>> print(f"{case.crossover.m_as('kilobyte'):.1f} kB")
    75.0 kB
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    alpha: Quantity  # startup delay per message
    bandwidth: Quantity
    message: Quantity
    count: int

    @property
    def crossover(self) -> Quantity:
        """Payload that takes one startup delay to send, in bandwidth times time units.

        Equation: ``alpha * bandwidth``.
        """
        return self.alpha * self.bandwidth

    @property
    def fused_message(self) -> Quantity:
        """Combined payload in the same unit as ``message``.

        Equation: ``count * message``.
        """
        return self.count * self.message

    @property
    def separate_time(self) -> Quantity:
        """Combined startup delay in the startup time unit.

        Equation: ``count * alpha``.
        """
        return self.count * self.alpha

    @property
    def fused_time(self) -> Quantity:
        """Time for a single bundled send in the startup time unit.

        Equation: ``alpha + fused_message / bandwidth``.
        """
        return self.alpha + self.fused_message / self.bandwidth

    @property
    def speedup(self) -> float:
        """Startup-dominated separate-send duration relative to fused duration.

        Equation: ``separate_time / fused_time``.
        """
        return (self.separate_time / self.fused_time).to_base_units().magnitude

    @property
    def transfer_time(self) -> Quantity:
        """Serialization duration of one unfused message (nanoseconds).

        Equation: ``message / bandwidth``.
        """
        return (self.message / self.bandwidth).to("nanosecond")

    @property
    def startup_to_transfer(self) -> float:
        """Startup delay measured in one-message serialization durations.

        Equation: ``alpha / transfer_time``.
        """
        return (self.alpha / self.transfer_time).to("").magnitude


class HierarchicalAllReduceScenario(BaseScenario):
    """Devices on a node combine gradients before talking to other nodes.

    Each device then exchanges a smaller shard over the slower link. Compare the times in
    ``result``. Local splitting and reassembly must cost less than the network time saved.

    Notes
    -----
    Equation: ``HierarchicalAllReduceModel`` computes flat and hierarchical reduction times in
    seconds. Add local reduction and scatter, cross-node shard exchange and local gathering.

    Assumptions: Every node has the same GPU count and the hierarchy's bandwidth/startup values are
    constant.

    Excludes: Topology placement and dynamic routing beyond the solver's three-phase comparison.

    References
    ----------
    Implementation reference: ``mlsysim.solvers.HierarchicalAllReduceModel``.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.HierarchicalAllReduce8x8DgxH100
    >>> round(case.n_devices, 4)
    64
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    message: Quantity
    n_nodes: int
    gpus_per_node: int
    intra_bandwidth: Quantity  # per direction, inside the node
    inter_bandwidth: Quantity  # one port per GPU, across nodes
    inter_alpha: Quantity  # startup delay per cross-node round

    @property
    def n_devices(self) -> int:
        """Accelerator count across all nodes (devices).

        Equation: ``n_nodes * gpus_per_node``.
        """
        return self.n_nodes * self.gpus_per_node

    @property
    def result(self):
        """Flat and hierarchical reduction times in seconds.

        Equation: Add local reduction and scatter, cross-node shard exchange and local gathering.
        """
        from ..solvers import HierarchicalAllReduceModel

        return HierarchicalAllReduceModel().solve(
            self.message, self.n_nodes, self.gpus_per_node, self.intra_bandwidth, self.inter_bandwidth, self.inter_alpha
        )


class AllToAllDispatchScenario(BaseScenario):
    """A mixture of experts sends tokens to the devices that process them.

    Each remote token carries its hidden vector. Read ``result`` for dispatch time. Even with the
    same total bytes, an uneven split can leave everyone waiting for the busiest receiver.

    Notes
    -----
    Equation: ``AllToAllDispatchModel`` adds one startup to outgoing remote bytes / bandwidth.
    Receivers pay only bytes / bandwidth. The busy receiver gets the uniform remote token count
    times ``receive_skew``, rounded to the nearest token.

    Assumptions: Split tokens evenly first by source and then by destination. Both divisions
    discard remainders, so exact splits require a multiple of the device count squared. Experts
    per device and tokens per expert also round down.

    Excludes: Expert computation and the return trip.

    References
    ----------
    Implementation reference: ``mlsysim.solvers.AllToAllDispatchModel``.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.MoeDispatch8Gpu64Experts
    >>> type(case.result).__name__
    'AllToAllDispatchResult'
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    total_tokens: int
    n_devices: int
    n_experts: int
    hidden_dim: int  # values per token vector
    bytes_per_element: Quantity
    alpha: Quantity  # startup delay per message
    bandwidth: Quantity
    receive_skew: float = 1.0  # remote tokens at the hottest receiver over the uniform load

    @property
    def result(self):
        """Dispatch bytes and receive times in microseconds.

        Equation: Add one startup to remote bytes / bandwidth. Compare uniform and busy receivers by
        bytes / bandwidth.
        """
        from ..solvers import AllToAllDispatchModel

        return AllToAllDispatchModel().solve(
            self.total_tokens,
            self.n_devices,
            self.n_experts,
            self.hidden_dim,
            self.bytes_per_element,
            self.alpha,
            self.bandwidth,
            self.receive_skew,
        )


class RingTraceScenario(BaseScenario):
    """Each worker holds a vector and needs the sum of all vectors.

    Neighbors first add chunks as they circulate, then forward completed sums. Follow ``result``
    round by round. Each worker finishes a different chunk before any worker has the whole answer.

    Notes
    -----
    Equation: ``RingTraceModel`` computes chunk values and owners by round. Add incoming chunks
    during reduction and copy completed chunks during gathering.

    Assumptions: Each worker supplies an integer vector with one entry per worker. Each entry
    represents a chunk. Workers send one chunk per round to their next neighbor.

    Excludes: Kernel execution and network timing.

    References
    ----------
    Implementation reference: ``mlsysim.solvers.RingTraceModel``.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.RingTraceFourGpu
    >>> round(case.n_devices, 4)
    4
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    vectors: List[List[int]]  # one row per device, one column per chunk

    @property
    def n_devices(self) -> int:
        """Participants represented by the supplied vectors (devices).

        Equation: ``len(vectors)``.
        """
        return len(self.vectors)

    @property
    def result(self):
        """Chunk values and owners by round.

        Equation: Add incoming chunks during reduction and copy completed chunks during gathering.
        """
        from ..solvers import RingTraceModel

        return RingTraceModel().solve(self.vectors)


class ErrorFeedbackScenario(BaseScenario):
    """A worker rounds gradients before sending them.

    A small update can disappear when rounded alone. Follow the residual in ``result``. Saving the
    unsent part lets later updates carry it across the rounding threshold.

    Notes
    -----
    Equation: ``ErrorFeedbackModel`` adds the previous error to the gradient and rounds to the
    nearest integer, breaking ties away from zero. The corrected gradient minus the integer sent
    becomes the next error.

    Assumptions: A scalar stream starts with zero error.

    Excludes: Packet loss and optimizer dynamics.

    References
    ----------
    Implementation reference: ``mlsysim.solvers.ErrorFeedbackModel``.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.ErrorFeedbackFiveSteps
    >>> type(case.result).__name__
    'ErrorFeedbackResult'
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    gradients: List[float]  # successive scalar updates before rounding

    @property
    def result(self):
        """Sent updates and residuals in gradient units.

        Equation: Round the gradient plus prior error and save the difference from the sent value.
        """
        from ..solvers import ErrorFeedbackModel

        return ErrorFeedbackModel().solve(self.gradients)


class CompressionPaybackScenario(BaseScenario):
    """A sender compresses a message before transmission.

    The codec consumes some of the time saved on the wire. Read ``pays`` for the decision. A faster
    link leaves less time for the same codec to pay for itself.

    Notes
    -----
    Equation: Compression wins when encoding and decoding take less time than the transfer saves.

    Assumptions: Compression divides communicated bytes by a positive ratio, leaves bandwidth
    constant, and incurs a sequential codec cost.

    Excludes: Gradient-quality effects and codec/communication overlap.

    References
    ----------
    Derivation: The time saved on the wire is the entire budget available to the codec.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.CompressionPayback8x
    >>> str(case.compressed_time)
    '5.0 ms'
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    communication_time: Quantity
    compression_ratio: float  # original bytes divided by compressed bytes
    codec_time: Quantity
    fast_communication_time: Quantity

    @property
    def compressed_time(self) -> Quantity:
        """Time on the wire in the original transfer time unit.

        Equation: ``communication_time / compression_ratio``.
        """
        return self.communication_time / self.compression_ratio

    @property
    def total_time(self) -> Quantity:
        """Time for coding and transfer in the original transfer time unit.

        Equation: ``compressed_time + codec_time``.
        """
        return self.compressed_time + self.codec_time

    @property
    def speedup(self) -> float:
        """Uncompressed communication duration relative to codec-plus-transfer time.

        Equation: ``communication_time / total_time``.
        """
        return (self.communication_time / self.total_time).to_base_units().magnitude

    @property
    def saved_time(self) -> Quantity:
        """Time saved on the wire in the original transfer time unit.

        Equation: ``communication_time - compressed_time``.
        """
        return self.communication_time - self.compressed_time

    def pays(self, communication_time: Quantity) -> bool:
        """Whether codec overhead is less than transfer time saved for a proposed communication
        duration.

        Equation: The codec must finish in less than the original duration minus the compressed
        duration.
        """
        return self.codec_time < communication_time * (1 - 1 / self.compression_ratio)


class CompressionRunScenario(BaseScenario):
    """Training sends smaller gradients but may need more steps to converge.

    Compare run times in ``result`` on each link. Extra steps repeat the arithmetic too, so a faster
    transfer can still mean a longer run.

    Notes
    -----
    Equation: ``CompressionRunModel`` computes baseline and compressed run durations in seconds.
    Multiply adjusted step count by compute time plus transfer time divided by compression ratio.

    Assumptions: The extra step fraction applies across links.

    Excludes: Codec time and communication overlap.

    References
    ----------
    Implementation reference: ``mlsysim.solvers.CompressionRunModel``.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.Int8CompressionRun
    >>> type(case.result).__name__
    'CompressionRunResult'
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    steps: int
    compute_time: Quantity
    communication_times: Dict[str, Quantity]
    compression_ratio: float  # original bytes divided by compressed bytes
    step_penalty: float  # extra steps compression noise costs, as a fraction

    @property
    def result(self):
        """Baseline and compressed run durations in seconds.

        Equation: Multiply adjusted step count by compute time plus transfer time divided by
        compression ratio.
        """
        from ..solvers import CompressionRunModel

        return CompressionRunModel().solve(
            self.steps, self.compute_time, self.communication_times, self.compression_ratio, self.step_penalty
        )


class OverlapBudgetScenario(BaseScenario):
    """A worker sends gradients while computing earlier layers.

    Buckets let the network start before the backward pass ends. Read ``result`` for the time still
    exposed. Even a fast link must finish the last layer's transfer after computation ends.

    Notes
    -----
    Equation: ``OverlapBudgetModel`` divides gradient bytes per layer by bucket capacity and
    rounds up. Even a partial bucket costs the full bucket time. Add the last layer’s transfers to
    backward time. For each earlier layer add only transfer time beyond the next layer’s compute
    time.

    Assumptions: Layers take equal time and produce equal amounts of data. ``time_per_bucket``
    must account for the network and group size. Changing ``n_devices`` alone has no effect.

    Excludes: Bucket sharing across layers and variable link rates.

    References
    ----------
    Implementation reference: ``mlsysim.solvers.OverlapBudgetModel``.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.OverlapBudget7B64Gpu
    >>> type(case.result).__name__
    'OverlapBudgetResult'
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    workload: Workload
    bytes_per_value: Quantity
    backward_per_layer: Quantity  # stated, not derived
    bucket_size: Quantity  # maximum gradient data per transfer
    time_per_bucket: Quantity  # transfer time for the chosen network and group size
    n_devices: int

    @property
    def result(self):
        """Sequential and overlapped backward times in the input time unit.

        Equation: Add the final transfer and any excess transfer time per earlier overlap window to
        backward time.
        """
        from ..solvers import OverlapBudgetModel

        return OverlapBudgetModel().solve(
            self.workload, self.bytes_per_value, self.backward_per_layer, self.bucket_size, self.time_per_bucket
        )


class ResidualShareScenario(BaseScenario):
    """A job splits most of a step across devices.

    The remaining work takes just as long as before. Read ``residual_share`` as the fleet grows. A
    small serial part can dominate the shorter step and limit ``speedup``.

    Notes
    -----
    Equation: Add the serial fraction to the parallel fraction divided by device count.

    Assumptions: The residual is a constant fraction of the one-device step. All remaining work
    scales inversely with device count.

    Excludes: Communication or synchronization overhead that grows with fleet size.

    References
    ----------
    Implementation reference: ``mlsysim.physics.performance.calc_strong_scaling_speedup``.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.ResidualOnePercent512
    >>> round(case.step_fraction, 4)
    0.0119
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    residual: float  # serial share of the single-device step
    devices: int

    @property
    def step_fraction(self) -> float:
        """Scaled step duration relative to one device.

        Equation: ``(1 - residual) / devices + residual``.
        """
        return (1 - self.residual) / self.devices + self.residual

    @property
    def residual_share(self) -> float:
        """Residual's fraction of the shortened distributed step.

        Equation: ``residual / step_fraction``.
        """
        return self.residual / self.step_fraction

    @property
    def speedup(self) -> float:
        """Strong-scaling speedup with a constant serial residual.

        Equation: Take the reciprocal of the distributed step fraction.
        """
        from ...physics.performance import calc_strong_scaling_speedup

        return calc_strong_scaling_speedup(self.devices, self.residual)


class PropagationScenario(BaseScenario):
    """A request travels to a remote site and back through fiber.

    Compare ``round_trip`` with the deadline before budgeting compute time. A positive ``overrun``
    rules out the route even with instant processing.

    Notes
    -----
    Equation: Propagation time = round-trip fiber length / propagation speed.

    Assumptions: Distance is one-way fiber distance and the return path has equal length. Measured
    latency is an external optional input.

    Excludes: Routing stretch, queueing, switching, and retransmission are not part of the
    propagation floor.

    References
    ----------
    Implementation reference: ``mlsysim.physics.networking.calc_network_latency_ms``.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.RoboticArmRegionalCloud
    >>> str(case.round_trip)
    '15.0 ms'
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    distance: Quantity  # one-way route length
    budget: Optional[Quantity] = None
    measured_round_trip: Optional[Quantity] = None

    @property
    def round_trip(self) -> Quantity:
        """Fiber propagation lower bound for the stated one-way distance (milliseconds).

        Equation: Divide twice the one-way distance by the speed of light in fiber.
        """
        from ...physics.networking import calc_network_latency_ms

        return Q_(calc_network_latency_ms(self.distance), "millisecond")

    @property
    def overrun(self) -> Quantity:
        """Propagation time minus the deadline in milliseconds. Negative values leave time.

        Equation: ``round_trip - budget``.
        """
        return (self.round_trip - self.budget).to("millisecond")

    @property
    def measured_over_floor(self) -> float:
        """Observed round-trip latency relative to the modeled propagation floor.

        Equation: ``measured_round_trip / round_trip``.
        """
        return (self.measured_round_trip / self.round_trip).to("").magnitude


class SensorUplinkScenario(BaseScenario):
    """Cameras share an uplink to a remote processor.

    Read ``link_shortfall`` to see how much capacity raw video needs. Sending only local detections
    cuts traffic when events are sparse, but the receiver loses the original frames.
    ``event_reduction`` compares the rates.

    Notes
    -----
    Equation: Multiply pixels per frame by bytes per pixel, frames per second and camera count.
    Divide by bytes per event times ``event_rate``, the combined detection rate across all
    cameras.

    Assumptions: Raw video streams have equal shape and frame rate. Event payload size and rate are
    supplied separately.

    Excludes: The model does not claim that event-only data preserve all raw-video information or
    detection quality.

    References
    ----------
    Derivation: A frame contains a rectangular array of pixels. An event incurs a charge in bytes
    only when a detection occurs.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.FactoryCameras1080p
    >>> str(case.stream_rate)
    '186624000.0 B/s'
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    frame_width: int
    frame_height: int
    bytes_per_pixel: Quantity
    frame_rate: Quantity
    streams: int
    link_bandwidth: Quantity
    event_size: Quantity
    event_rate: Quantity  # events per second across all streams

    @property
    def stream_rate(self) -> Quantity:
        """Raw byte rate of one uncompressed video stream (bytes/s).

        Equation: Width times height times bytes per pixel times frame rate.
        """
        return (self.frame_width * self.frame_height * self.bytes_per_pixel * self.frame_rate).to("byte/second")

    @property
    def total_rate(self) -> Quantity:
        """Aggregate raw video uplink rate (bytes/s).

        Equation: ``streams * stream_rate``.
        """
        return (self.streams * self.stream_rate).to("byte/second")

    @property
    def link_shortfall(self) -> float:
        """Required raw-stream bandwidth relative to link capacity.

        Equation: ``total_rate / link_bandwidth``.
        """
        return (self.total_rate / self.link_bandwidth).to("").magnitude

    @property
    def event_bandwidth(self) -> Quantity:
        """Uplink rate when sending only the stated event records (bytes/s).

        Equation: ``event_size * event_rate``.
        """
        return (self.event_size * self.event_rate).to("byte/second")

    @property
    def event_reduction(self) -> float:
        """Raw video rate divided by event-record rate.

        Equation: ``total_rate / event_bandwidth``.
        """
        return (self.total_rate / self.event_bandwidth).to("").magnitude
