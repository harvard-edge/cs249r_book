"""How much time, energy, and memory does a workload need?

Start with ``transfer_time`` for bytes in motion or ``compute_time`` for arithmetic.
Add transfer and compute times if the device finishes one before starting the other.
With full overlap, the longer time sets the duration. For partial overlap, subtract
the time spent doing both from the sum.

If the device draws a known average power over the elapsed time, pass that time
to ``energy_from_power`` and the resulting energy to ``carbon_from_energy``.

Each function takes and returns Pint quantities. Keep the units attached as you
combine steps. A weight size from ``memory_from_params``, for instance, can serve
directly as the payload of a transfer. Use ``token_throughput`` to report the work
completed over the interval.
"""

from __future__ import annotations

import pint

from mlsysim.core._validation import validate_nonnegative, validate_positive
from mlsysim.core.units import (
    byte,
    count,
    gram,
    joule,
    kilogram,
    kWh,
    second,
    ureg,
    watt,
)

from ._units import _ensure_unit
from .memory import _parameter_storage

__all__ = [
    "transfer_time",
    "compute_time",
    "energy_from_power",
    "carbon_from_energy",
    "memory_from_params",
    "token_throughput",
]


def _require_quantity(value, *, name: str, unit=None) -> pint.UnitRegistry.Quantity:
    if not isinstance(value, ureg.Quantity):
        raise TypeError(f"{name} must be a Pint Quantity.")
    return value if unit is None else _ensure_unit(value, unit, name)


def transfer_time(payload, bandwidth):
    """Calculate streaming duration from payload and bandwidth.

    A larger payload keeps the link busy longer. Use the bandwidth this transfer can sustain
    when other traffic shares the link.

    Parameters
    ----------
    payload : Quantity
        Nonnegative payload in byte-compatible units.
    bandwidth : Quantity
        Positive sustained byte rate, such as GB/s.

    Returns
    -------
    Quantity
        Streaming duration in seconds.

    Notes
    -----
    Equation: t = payload / bandwidth.

    Assumptions: The supplied bandwidth is constant and available to this transfer.

    Excludes: Per-message latency, protocol headers, queueing, and contention.

    References
    ----------
    Derivation: Sustained bandwidth is transferred bytes per unit time. Dividing payload
    bytes by this rate cancels the byte unit and leaves transfer duration.

    Examples
    --------
    >>> from mlsysim.core.units import Q_
    >>> transfer_time(Q_(4, "GB"), Q_(2, "GB/s")) == Q_(2, "s")
    True
    """
    payload = _require_quantity(payload, name="transfer_time payload", unit=byte)
    bandwidth = _require_quantity(bandwidth, name="transfer_time bandwidth", unit=byte / second)
    validate_nonnegative(payload, "payload")
    validate_positive(bandwidth, "bandwidth")
    return (payload / bandwidth).to(second)


def compute_time(work, throughput):
    """Calculate duration from operation count and sustained rate.

    Use the rate the device sustains for this kind of operation. A peak rate assumes the
    arithmetic units stay busy throughout the interval.

    Parameters
    ----------
    work : Quantity
        Nonnegative operation count, with units compatible with throughput.
    throughput : Quantity
        Positive sustained rate of those operations per unit time.

    Returns
    -------
    Quantity
        Computation duration in seconds.

    Notes
    -----
    Equation: t = work / throughput.

    Assumptions: The rate stays constant. The caller must check signs and match the
    work to the rate. Any pair of units whose ratio is a time passes the unit check.

    Excludes: Memory limits, launch overhead, and changes in utilization.

    References
    ----------
    Derivation: Sustained throughput is completed operation count per unit time. Dividing
    the required count by this rate cancels the operation unit and leaves elapsed time.

    Examples
    --------
    >>> from mlsysim.core.units import Q_
    >>> compute_time(Q_(4, "flop"), Q_(2, "flop/s")) == Q_(2, "s")
    True
    """
    work = _require_quantity(work, name="compute_time work")
    throughput = _require_quantity(throughput, name="compute_time throughput")
    return (work / throughput).to(second)


def energy_from_power(power, duration):
    """Integrate constant power over a duration.

    Parameters
    ----------
    power : Quantity
        Nonnegative constant power in watt-compatible units.
    duration : Quantity
        Nonnegative elapsed time.

    Returns
    -------
    Quantity
        Energy in joules.

    Notes
    -----
    Equation: E = P t.

    Assumptions: Supply constant or time-averaged power. The caller must check that
    power and duration are nonnegative.

    Excludes: Time-varying power integration and facility overhead not already in power.

    References
    ----------
    Derivation: Integrate constant power P over time: E = integral(P dt) = P t.

    Examples
    --------
    >>> from mlsysim.core.units import Q_
    >>> energy_from_power(Q_(2, "W"), Q_(3, "s")) == Q_(6, "J")
    True
    """
    power = _require_quantity(power, name="energy_from_power power").to(watt)
    duration = _require_quantity(duration, name="energy_from_power duration").to(second)
    return (power * duration).to(joule)


def carbon_from_energy(energy, carbon_intensity):
    """Convert energy consumption to emissions mass.

    When the grid mix varies, weight each interval's intensity by the energy consumed in that
    interval. A time average can understate emissions if the device draws more power during
    dirtier hours.

    Parameters
    ----------
    energy : Quantity
        Nonnegative energy; converted internally to kWh.
    carbon_intensity : Quantity
        Nonnegative mass per unit energy, such as g/kWh; caller specifies whether mass
        denotes CO2 or CO2e.

    Returns
    -------
    Quantity
        Emissions mass in kilograms.

    Notes
    -----
    Equation: m = E CI.

    Assumptions: One intensity applies throughout. The caller must check that energy
    and intensity are nonnegative.

    Excludes: Embodied emissions, temporal grid variation, and overhead outside the supplied
    energy.

    References
    ----------
    Derivation: Carbon intensity is emissions mass divided by energy. Multiplying consumed
    energy by the corresponding intensity cancels the energy unit and leaves emissions mass.

    Lacoste, Luccioni, Schmidt, and Dandres (2019), "Quantifying the Carbon Emissions of Machine
    Learning," https://arxiv.org/abs/1910.09700, Sections 2 and 3
    (bibliography key: lacoste2019quantifying). The paper describes the product of energy and
    regional emissions per kWh and has no numbered equation.

    Examples
    --------
    >>> from mlsysim.core.units import Q_
    >>> carbon_from_energy(Q_(2, "kWh"), Q_(500, "g/kWh")) == Q_(1, "kg")
    True
    """
    energy = _require_quantity(energy, name="carbon_from_energy energy").to(kWh)
    carbon_intensity = _require_quantity(carbon_intensity, name="carbon_from_energy carbon_intensity")
    if not carbon_intensity.check("[mass] / [energy]"):
        carbon_intensity = carbon_intensity.to(gram / kWh)
    return (energy * carbon_intensity).to(kilogram)


def memory_from_params(parameters, bytes_per_param):
    """Convert parameter count and storage width to weight bytes.

    The result covers one copy of the weights. A batch can share that copy even when each
    request needs separate working memory.

    Parameters
    ----------
    parameters : Quantity
        Nonnegative parameter count in param-compatible units.
    bytes_per_param : Quantity
        Nonnegative storage width in bytes or bytes per parameter.

    Returns
    -------
    Quantity
        Weight storage in bytes.

    Notes
    -----
    Equation: M = P b.

    Assumptions: Every parameter has the same supplied storage width.

    Excludes: Activations, gradients, optimizer state, KV cache, metadata, and alignment.

    References
    ----------
    Derivation: Each stored parameter occupies the supplied byte width. Multiplying the
    parameter count by bytes per parameter cancels the parameter unit and leaves stored
    bytes.

    Examples
    --------
    >>> from mlsysim.core.units import Q_
    >>> memory_from_params(Q_(3, "param"), Q_(2, "byte/param")) == Q_(6, "byte")
    True
    """
    parameters = _require_quantity(parameters, name="memory_from_params parameters")
    bytes_per_param = _require_quantity(bytes_per_param, name="memory_from_params bytes_per_param")
    return _parameter_storage(parameters, bytes_per_param)


def token_throughput(tokens, duration):
    """Calculate average token rate over an interval.

    Counting tokens across a batch gives the device's aggregate rate. A user sees only the
    tokens generated for their own request.

    Parameters
    ----------
    tokens : Quantity
        Nonnegative token count in count-compatible units.
    duration : Quantity
        Positive elapsed time.

    Returns
    -------
    Quantity
        Average rate in count/second.

    Notes
    -----
    Equation: r = N_tokens / t.

    Assumptions: The count and interval describe the same work; the caller defines prompt or
    output tokens.

    Excludes: Instantaneous rate, latency quantiles, and separation of prefill from decode.

    References
    ----------
    Derivation: Average throughput is the count of completed items divided by their
    observation interval. Using token count and elapsed time gives tokens per second.

    Examples
    --------
    >>> from mlsysim.core.units import Q_
    >>> token_throughput(Q_(6, "count"), Q_(2, "s")) == Q_(3, "count/s")
    True
    """
    tokens = _require_quantity(tokens, name="token_throughput tokens", unit=count)
    duration = _require_quantity(duration, name="token_throughput duration").to(second)
    validate_nonnegative(tokens, "tokens")
    validate_positive(duration, "duration")
    return (tokens / duration).to(count / second)
