"""How solvers preserve time budgets and fill in missing link latencies.

Start with ``_time_fraction_seconds`` when counting whole intervals before a deadline.
For communication, choose ``_intra_node_latency`` within a machine or ``_inter_node_latency``
between machines. Each returns the startup time for a hop. The time to transfer the bytes
is a separate cost.
"""

from __future__ import annotations

from fractions import Fraction

from ...core.types import Quantity
from ...core.units import Q_
from ...systems.types import NetworkFabric, Node


def _time_fraction_seconds(duration: Quantity) -> Fraction:
    """Convert a declared decimal time to seconds for exact interval counts.

    Binary rounding in ``0.1 * 3`` must not reject a declared ``0.3 s`` deadline.
    Keeping the decimal magnitude and unit scale separate preserves smaller
    budgets as smaller without an arbitrary tolerance.
    """
    seconds_per_unit = Q_(1, duration.units).to("second").magnitude
    return Fraction(str(duration.magnitude)) * Fraction(str(seconds_per_unit))


def _intra_node_latency(node: Node):
    """Resolve the per-hop latency for intra-node (NVLink) communication.

    A short message can spend most of its time starting the transfer. Use the accelerator's
    NVLink latency when available. If the link specification or its latency is missing,
    use the NVLink default from ``Tech.Interconnect``.

    Parameters
    ----------
    node : Node
        The node whose accelerator links supply the startup time.

    Returns
    -------
    Quantity
        Per-message latency (time units, typically microseconds).
    """
    nvlink = node.accelerator.nvlink
    if nvlink and nvlink.latency is not None:
        return nvlink.latency
    from ...hardware.tech import Tech
    return Tech.Interconnect.NVLink.latency


def _inter_node_latency(fabric: NetworkFabric):
    """Resolve the per-hop latency for inter-node (fabric) communication.

    Each dependent hop pays startup before the next hop can begin. Use the fabric's latency
    when supplied. Otherwise the estimate assumes the reference InfiniBand NDR fabric, which
    can overstate or understate the time for short messages on another network.

    Parameters
    ----------
    fabric : NetworkFabric
        The fabric that connects the nodes.

    Returns
    -------
    Quantity
        Per-message latency (time units, typically microseconds).
    """
    if fabric.latency is not None:
        return fabric.latency
    from ...systems.registry import Systems
    return Systems.Fabrics.InfiniBand_NDR.latency


__all__ = ["_intra_node_latency", "_inter_node_latency", "_time_fraction_seconds"]
