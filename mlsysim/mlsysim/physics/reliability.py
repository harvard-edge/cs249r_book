"""How often a job stops, how much work it loses, and when a service stays available.

Start with ``calc_mtbf_node``. Mean time between failures (MTBF) describes a
component, a node, or an entire job. Choose the parts whose failure stops the
work before combining their failure rates.

- For a job that needs every node, use ``calc_mtbf_cluster`` and then
  ``calc_failure_probability`` to estimate the risk over the run.
- For a job that can resume, compare the cost of saving progress with the cost
  of repeating work in ``calc_checkpoint_waste``. The stride functions make the
  same trade in turns of an application.
- For a service, decide whether every component must work or any replica can
  answer. The availability functions give the fraction of time service is possible.
- For a log, group commits determine how long a record waits for acknowledgment.
  The snapshot functions count the bytes written to preserve state.
"""

from __future__ import annotations

import math

from mlsysim.core.units import ureg
from mlsysim.core._validation import (
    validate_positive,
    validate_nonnegative,
    validate_at_least,
    validate_range,
)

from ._units import _ensure_unit


def calc_young_daly_interval(checkpoint_cost_s, mtbf_s):
    """Estimate the first-order checkpoint interval that minimizes lost work.

    Saving more often cuts the work lost in a crash but takes time away from training. At the
    best interval in this approximation, writes and repeated work consume equal shares of
    time.

    Parameters
    ----------
    checkpoint_cost_s : Quantity or float
        Positive write time delta; bare numbers are seconds.
    mtbf_s : Quantity or float
        Positive system mean time between failures; bare numbers are seconds.

    Returns
    -------
    Quantity
        Interval in seconds; not rounded to a scheduling quantum.

    Notes
    -----
    Equation: tau = sqrt(2 * delta * MTBF), from minimizing delta/tau + ``tau/(2*MTBF)``.

    Assumptions: Failures arrive independently and rework averages half an interval;
    delta is small relative to MTBF.

    Excludes: Restart time, correlated failures, asynchronous checkpointing, and
    higher-order terms.

    Despite its name, this function returns Young's first-order value, not Daly's higher-order
    estimate. Against Daly's estimate, as reprinted in Eq. (3) of Arunagiri, Daly, and Teller
    (2009), the returned interval is 1.3 percent longer at delta = 60 s and MTBF = 24 h,
    7 percent longer at delta = 300 s and MTBF = 4 h, 22 percent longer at delta = 600 s and
    MTBF = 1 h, and 44 percent longer at delta = 1,800 s and MTBF = 1 h. When delta >=
    ``2*MTBF`` it warns but still returns the first-order result; the caller must not treat
    that out-of-regime value as an achievable schedule.

    References
    ----------
    Young (1974), "A first order approximation to the optimum checkpoint interval."
    https://doi.org/10.1145/361147.361115 (bibliography key: young1974).
    Daly (2006), "A higher order estimate of the optimum checkpoint interval for restart
    dumps."
    https://doi.org/10.1016/j.future.2004.11.016 (bibliography key: daly2006).

    The two papers above are named for the formula and for the comparison; this function
    implements only Young's. Restatements that give both forms: Aupy, Robert, Vivien, and
    Zaidouni (2013), "Checkpointing algorithms and fault prediction,"
    https://arxiv.org/abs/1302.3752, Section 1 (Young's formula). Arunagiri, Daly, and Teller
    (2009), "Modeling and Analysis of Checkpoint I/O Operations," UTEP TR09-09,
    https://www.cs.utep.edu/vladik/2009/tr09-09.pdf, Eq. (3) (Daly's higher-order estimate).

    Examples
    --------
    >>> baseline = calc_young_daly_interval(10, 10000)
    >>> longer = calc_young_daly_interval(40, 10000)
    >>> math.isclose(longer.m_as("s"), 2 * baseline.m_as("s"))
    True
    """
    delta = _ensure_unit(checkpoint_cost_s, ureg.second, "checkpoint_cost_s")
    mtbf = _ensure_unit(mtbf_s, ureg.second, "mtbf_s")
    validate_positive(delta, "checkpoint_cost_s")
    validate_positive(mtbf, "mtbf_s")
    if delta.m_as(ureg.second) >= 2 * mtbf.m_as(ureg.second):
        import warnings

        warnings.warn(
            "calc_young_daly_interval: checkpoint cost delta >= 2*MTBF. The "
            "Young first-order form is out of regime here (it returns tau < "
            "delta, which is physically impossible). Daly (2006) Eq. 37 "
            "prescribes tau = MTBF in this regime.",
            stacklevel=2,
        )
    seconds = math.sqrt(2 * delta.m_as(ureg.second) * mtbf.m_as(ureg.second))
    return seconds * ureg.second


def calc_mtbf_cluster(component_mtbf_hours, n_components, correlation_factor=1.0):
    """Combine component MTBFs for a homogeneous series system.

    If any component can stop the job, each adds another chance to fail in the next hour.
    Their failure rates add, so the time between interruptions shrinks as the cluster grows.

    Parameters
    ----------
    component_mtbf_hours : Quantity or float
        Positive per-component mean time between failures; bare numbers are hours.
    n_components : int
        Number of failure-critical components, at least one.
    correlation_factor : float, optional
        Positive dimensionless multiplier, default one; below one reduces effective
        MTBF.

    Returns
    -------
    Quantity
        Effective cluster MTBF in hours.

    Notes
    -----
    Equation: MTBF_cluster = correlation_factor * MTBF_component / n_components.

    Assumptions: Identical independent exponential lifetimes for the unadjusted formula;
    any component failure interrupts the cluster.

    Excludes: Repair times, redundancy, and an explicit joint model of correlated
    failures.

    A factor below one represents a shorter effective MTBF. It does not itself
    specify the structure or timing of correlated failures.

    References
    ----------
    Derivation: Independent exponential survival probabilities multiply, so their
    hazards add.
    The correlation multiplier is a declared modeling adjustment, not derived from that
    independence.

    NIST/SEMATECH e-Handbook of Statistical Methods, Section 8.1.8.2, "Series model,"
    https://www.itl.nist.gov/div898/handbook/apr/section1/apr182.htm (failure rates add in a
    series system). The correlation_factor is this package's assumption and has no published
    source. Measured hardware failures often depart from the exponential assumption: Schroeder
    and Gibson (2007), "Disk failures in the real world," FAST 2007,
    https://www.cs.cmu.edu/~bianca/fast07.pdf, abstract and Section 5.

    Examples
    --------
    >>> one = calc_mtbf_cluster(1000, 1)
    >>> two = calc_mtbf_cluster(1000, 2)
    >>> two * 2 == one
    True
    """
    validate_at_least(n_components, 1, "n_components")
    mtbf = _ensure_unit(component_mtbf_hours, ureg.hour, "component_mtbf_hours")
    validate_positive(mtbf, "component_mtbf_hours")
    validate_positive(correlation_factor, "correlation_factor")
    return (mtbf / n_components * correlation_factor).to(ureg.hour)


def calc_mtbf_node(
    gpu_mtbf_h,
    n_gpus,
    nic_mtbf_h,
    n_nics,
    psu_mtbf_h,
    n_psus,
    other_mtbf_h=None,
    n_other=0,
):
    """Combine heterogeneous component hazards into node MTBF.

    A component with a short lifetime contributes a large failure rate even if the node
    contains few of them. Add the rates across the node before taking the reciprocal.

    Parameters
    ----------
    gpu_mtbf_h : Quantity or float
        Positive GPU mean time between failures; bare numbers are hours.
    n_gpus : int
        Nonnegative count of failure-critical GPUs.
    nic_mtbf_h : Quantity or float
        Positive NIC mean time between failures; bare numbers are hours.
    n_nics : int
        Nonnegative count of failure-critical NICs.
    psu_mtbf_h : Quantity or float
        Positive PSU mean time between failures; bare numbers are hours.
    n_psus : int
        Nonnegative count of failure-critical power supplies.
    other_mtbf_h : Quantity or float, optional
        Positive MTBF in hours, required only when n_other is positive.
    n_other : int, optional
        Nonnegative count in the optional class; default zero.

    Returns
    -------
    Quantity
        Node MTBF in hours, given a positive summed hazard.

    Notes
    -----
    Equation: MTBF_node = 1 / (n_gpus/gpu_mtbf_h + n_nics/nic_mtbf_h + n_psus/psu_mtbf_h
    + n_other/other_mtbf_h).

    Assumptions: Independent exponential failures; each counted component can interrupt
    the node. The optional class contributes only when supplied and its count is
    positive.

    Excludes: Redundant-system state transitions, common-cause failures, and repair
    behavior.

    For redundant power supplies, pass the number that individually fail the
    node (for example Node.series_psus), rather than the physical supply count.

    References
    ----------
    Derivation: The minimum of independent exponential lifetimes has a hazard equal
    to the sum of the component hazards.

    NIST/SEMATECH e-Handbook of Statistical Methods, Section 8.1.8.2, "Series model,"
    https://www.itl.nist.gov/div898/handbook/apr/section1/apr182.htm (the system failure rate is
    the sum of the component failure rates).

    Examples
    --------
    >>> two = calc_mtbf_node(1000, 2, 1000, 0, 1000, 0)
    >>> one = calc_mtbf_node(1000, 1, 1000, 0, 1000, 0)
    >>> two * 2 == one
    True
    """
    gpu = _ensure_unit(gpu_mtbf_h, ureg.hour, "gpu_mtbf_h")
    nic = _ensure_unit(nic_mtbf_h, ureg.hour, "nic_mtbf_h")
    psu = _ensure_unit(psu_mtbf_h, ureg.hour, "psu_mtbf_h")
    for count, name in ((n_gpus, "n_gpus"), (n_nics, "n_nics"), (n_psus, "n_psus"), (n_other, "n_other")):
        validate_nonnegative(count, name)
    for lifetime, name in ((gpu, "gpu_mtbf_h"), (nic, "nic_mtbf_h"), (psu, "psu_mtbf_h")):
        validate_positive(lifetime, name)
    rate = n_gpus / gpu + n_nics / nic + n_psus / psu
    if n_other > 0:
        if other_mtbf_h is None:
            raise ValueError("other_mtbf_h is required when n_other is positive")
        other = _ensure_unit(other_mtbf_h, ureg.hour, "other_mtbf_h")
        validate_positive(other, "other_mtbf_h")
        rate += n_other / other
    if not rate:
        raise ValueError("at least one failure-critical component is required")
    return (1.0 / rate).to(ureg.hour)


def _at_least_one_event(probability, exposure):
    """Complement hourly or per-replica survival without rounding small events away."""
    if exposure == 0 or probability == 0:
        return 0.0
    if probability == 1:
        return 1.0
    # Direct subtraction loses rare events when survival rounds to unity.
    return -math.expm1(exposure * math.log1p(-probability))


def calc_availability_stacked(single_availability, n_replicas):
    """Calculate availability when any replica can serve.

    A request has nowhere to go only when every replica is down. Multiply the chances of being
    down and take the complement.

    Parameters
    ----------
    single_availability : float
        Per-replica steady-state availability in [0, 1].
    n_replicas : int
        Positive count of interchangeable replicas.

    Returns
    -------
    float
        Dimensionless probability that at least one replica is available.

    Notes
    -----
    Equation: A = ``1 - (1 - single_availability)**n_replicas``.

    Assumptions: Replica availability events are independent and any available replica
    suffices.

    Excludes: Common-cause outages, load capacity, failover delay, and replication lag.

    References
    ----------
    Derivation: All replicas are unavailable with probability ``(1-a)**n``; complementing
    that event gives the at-least-one-up probability.

    NIST/SEMATECH e-Handbook of Statistical Methods, Section 8.1.8.3, "Parallel or redundant
    model," https://www.itl.nist.gov/div898/handbook/apr/section1/apr183.htm. The handbook
    multiplies component failure probabilities; this function applies the same product to
    unavailability.

    Examples
    --------
    >>> calc_availability_stacked(0.9, 2) > calc_availability_stacked(0.9, 1)
    True
    """
    validate_range(single_availability, 0.0, 1.0, "single_availability")
    validate_at_least(n_replicas, 1, "n_replicas")
    return _at_least_one_event(float(single_availability), n_replicas)


def calc_failure_probability(mtbf, job_duration):
    """Calculate the chance of at least one failure during a job.

    The ratio of run time to MTBF counts expected failures and can exceed unity. The
    exponential gives the chance of surviving the entire run, which turns that count into a
    probability.

    Parameters
    ----------
    mtbf : Quantity or float
        Positive mean time between failures; supply a time quantity or a bare number.
    job_duration : Quantity or float
        Nonnegative duration; supply a time quantity if MTBF has units, otherwise use
        the same implicit time unit.

    Returns
    -------
    float
        Failure probability in [0, 1], subject to floating-point rounding.

    Notes
    -----
    Equation: P = 1 - exp(-job_duration / mtbf).

    Assumptions: Constant Poisson failure rate 1/MTBF, independent of job age. Both
    inputs are quantities or both are bare numbers.

    Excludes: Aging hazards, correlated failures, and recovery or retry costs.

    Mixing a bare number with a quantity raises TypeError because its implied
    unit would be ambiguous. For short jobs, the probability approaches T/MTBF.

    References
    ----------
    NIST/SEMATECH e-Handbook of Statistical Methods, Section 8.1.6.1 Exponential model. Formulas
    and Plots, CDF and Mean. The exponential CDF is ``F(t) = 1 - exp(-lambda*t)``. Set lambda =
    1/MTBF for a constant failure rate.
    https://www.itl.nist.gov/div898/handbook/apr/section1/apr161.htm

    Examples
    --------
    >>> calc_failure_probability(1000, 0)
    0.0
    >>> calc_failure_probability(1000, 20) > calc_failure_probability(1000, 10)
    True
    """
    validate_positive(mtbf, "mtbf")
    validate_nonnegative(job_duration, "job_duration")
    both_qty = isinstance(mtbf, ureg.Quantity) and isinstance(job_duration, ureg.Quantity)
    either_qty = isinstance(mtbf, ureg.Quantity) or isinstance(job_duration, ureg.Quantity)
    if either_qty and not both_qty:
        raise TypeError(
            "calc_failure_probability: both arguments must be Quantities or both raw numbers. "
            "Mixed types are ambiguous — attach units to the raw number first."
        )
    if both_qty:
        ratio = job_duration.to(ureg.second).magnitude / mtbf.to(ureg.second).magnitude
    else:
        ratio = job_duration / mtbf
    return -math.expm1(-ratio)


def calc_all_up_availability(availability, n_components):
    """Calculate availability when every component must be up.

    A working component cannot cover for a missing one here. Each additional dependency
    multiplies the fraction of time the whole system can run by its own availability.

    Parameters
    ----------
    availability : float
        Per-component steady-state availability in [0, 1].
    n_components : int
        Number of required components, at least one.

    Returns
    -------
    float
        Dimensionless joint availability.

    Notes
    -----
    Equation: A_all = ``availability**n_components``.

    Assumptions: Independent and identically available components; every component is
    required.

    Excludes: Redundancy, common-cause failures, and partial-service operation.

    References
    ----------
    Derivation: Independence turns the intersection of all component-up events
    into the product of their individual probabilities.

    Examples
    --------
    >>> calc_all_up_availability(0.9, 2) < calc_all_up_availability(0.9, 1)
    True
    """
    validate_at_least(n_components, 1, "n_components")
    validate_range(availability, 0.0, 1.0, "availability")
    return float(availability) ** n_components


def calc_downtime(availability, interval):
    """Calculate expected downtime over a steady-state interval.

    Parameters
    ----------
    availability : float
        Steady-state fraction of time available in [0, 1].
    interval : Quantity or float
        Nonnegative observation duration; returned time retains its units or implicit
        unit.

    Returns
    -------
    Quantity or float
        Expected downtime in the same time unit as interval.

    Notes
    -----
    Equation: downtime = (1 - availability) * interval.

    Assumptions: The availability fraction applies throughout the observation interval.

    Excludes: Outage clustering, recovery trajectories, and downtime quantiles.

    References
    ----------
    Derivation: Multiplying total observation time by its unavailable fraction
    gives expected time down.

    Examples
    --------
    >>> calc_downtime(1.0, 24 * ureg.hour).m_as("hour")
    0.0
    """
    validate_range(availability, 0.0, 1.0, "availability")
    validate_nonnegative(interval, "interval")
    return (1 - float(availability)) * interval


def calc_checkpoint_waste(write_time, interval, mtbf):
    """Estimate the wall-time fraction lost to saves and rework.

    Each write costs the same time however much work it protects. A failure typically lands
    halfway to the next save, so a longer interval increases the average work repeated after a
    failure.

    Parameters
    ----------
    write_time : Quantity or float
        Nonnegative duration of one blocking checkpoint; bare numbers are seconds.
    interval : Quantity or float
        Positive spacing between checkpoints; bare numbers are seconds.
    mtbf : Quantity or float
        Positive mean time between failures; bare numbers are seconds.

    Returns
    -------
    float
        Dimensionless first-order waste; values above one signal an unsuitable regime,
        not a capped fraction.

    Notes
    -----
    Equation: W = write_time / interval + interval / (2 * mtbf).

    Assumptions: Rare independent failures and uniformly distributed failure position
    within an interval. Saves block useful work.

    Excludes: Restart overhead, lost checkpoint writes, overlapping saves, and
    higher-order interactions.

    At the minimizing Young interval, the save and rework contributions are
    equal. This is an approximation to wasted wall time rather than a
    simulation of failure and restart events.

    References
    ----------
    Young (1974), "A first order approximation to the optimum checkpoint interval."
    https://doi.org/10.1145/361147.361115 (bibliography key: young1974).

    Aupy, Robert, Vivien, and Zaidouni (2013), "Checkpointing algorithms and fault prediction,"
    https://arxiv.org/abs/1302.3752, Section 3, Eq. (7). This function is that first-order sum
    with downtime and recovery time set to zero.

    Examples
    --------
    >>> tau = calc_young_daly_interval(10, 10000)
    >>> optimum = calc_checkpoint_waste(10, tau, 10000)
    >>> optimum < calc_checkpoint_waste(10, tau * 2, 10000)
    True
    """
    delta = _ensure_unit(write_time, ureg.second, "write_time")
    tau = _ensure_unit(interval, ureg.second, "interval")
    mtbf_q = _ensure_unit(mtbf, ureg.second, "mtbf")
    validate_nonnegative(delta, "write_time")
    validate_positive(tau, "interval")
    validate_positive(mtbf_q, "mtbf")
    return float((delta / tau + tau / (2 * mtbf_q)).to("").magnitude)


def calc_step_event_probability(rate_per_device_hour, n_devices, step_time):
    """Calculate event exposure across device-hours in one step.

    The input gives the chance of an event over an hour. Raise the chance of an
    event-free hour to the number of device-hours in the step. The complement is
    the chance that at least one device sees an event.

    Parameters
    ----------
    rate_per_device_hour : float
        Probability of an event in one device-hour, in [0, 1]; this is not a continuous
        Poisson rate.
    n_devices : int
        Nonnegative device count exposed to the event.
    step_time : Quantity or float
        Nonnegative step duration; bare numbers are seconds.

    Returns
    -------
    float
        Dimensionless probability of one or more events across the exposure.

    Notes
    -----
    Equation: p = ``1 - (1 - rate_per_device_hour)**exposure``, where
    ``exposure = n_devices * step_time_hours``.

    Assumptions: Independent devices and multiplicative hourly survival, extended to
    fractional hours by exponentiation.

    Excludes: Common-cause events, varying hazards, and event severity.

    References
    ----------
    Derivation: Raise hourly survival to total device-hours, then complement it.
    The implied constant hazard is -log(1-rate_per_device_hour), not the supplied
    probability itself.

    Examples
    --------
    >>> calc_step_event_probability(0.01, 1, 0)
    0.0
    >>> calc_step_event_probability(0.01, 2, 3600) > calc_step_event_probability(0.01, 1, 3600)
    True
    """
    validate_range(rate_per_device_hour, 0.0, 1.0, "rate_per_device_hour")
    validate_nonnegative(n_devices, "n_devices")
    step = _ensure_unit(step_time, ureg.second, "step_time")
    validate_nonnegative(step, "step_time")
    exposure = n_devices * step.m_as(ureg.hour)
    return _at_least_one_event(float(rate_per_device_hour), exposure)


def calc_probe_detection_window(interval, timeout, failure_threshold):
    """Bound crash-to-removal delay for periodic health probes.

    A crash just before a probe starts makes that probe the first miss. A crash just after a
    successful check can add a full period before the first miss. The final probe must still
    time out.

    Parameters
    ----------
    interval : Quantity or float
        Positive time between probe starts; bare numbers are seconds.
    timeout : Quantity or float
        Nonnegative delay for a failed probe to time out; bare numbers are seconds.
    failure_threshold : int
        Number of consecutive failed probes required for removal, at least one.

    Returns
    -------
    tuple of Quantity
        Earliest and latest removal delays, both in seconds.

    Notes
    -----
    Equation: earliest = ``(failure_threshold - 1)*interval + timeout``.
    The latest removal adds another interval.

    Assumptions: The replica passes probes until it crashes. Probes start at regular
    intervals and each probe after the crash times out.

    Excludes: Probe scheduler jitter, transport variation, and removal propagation
    delay.

    References
    ----------
    Derivation: A crash immediately before a probe waits for threshold-1 more
    probe periods plus one timeout; a crash just after a successful probe adds
    one full period.

    Examples
    --------
    >>> earliest, latest = calc_probe_detection_window(5, 1, 3)
    >>> latest - earliest == 5 * ureg.second
    True
    """
    period = _ensure_unit(interval, ureg.second, "interval")
    wait = _ensure_unit(timeout, ureg.second, "timeout")
    validate_at_least(failure_threshold, 1, "failure_threshold")
    earliest = (failure_threshold - 1) * period + wait
    return earliest.to(ureg.second), (earliest + period).to(ureg.second)


def calc_error_budget_spent(burn_rate, window, budget_period):
    """Calculate the share of an error budget consumed by a burn.

    At the planned rate, a window uses its share of the budget period. Faster spending
    multiplies that share and can exhaust the budget before the period ends.

    Parameters
    ----------
    burn_rate : float
        Nonnegative rate relative to the rate that exhausts the budget over
        budget_period.
    window : Quantity
        Nonnegative duration of sustained burn, with time units.
    budget_period : Quantity
        Positive duration of the complete error-budget period.

    Returns
    -------
    float
        Dimensionless budget share; may exceed one after overspending.

    Notes
    -----
    Equation: share = burn_rate * window / budget_period.

    Assumptions: Constant burn rate across the window and a fixed budget-period
    definition.

    Excludes: Traffic weighting changes, rolling-window edge effects, and alerting
    policy.

    References
    ----------
    Google, "Alerting on SLOs," The Site Reliability Workbook.
    https://sre.google/workbook/alerting-on-slos/

    Examples
    --------
    >>> calc_error_budget_spent(1, 1 * ureg.day, 1 * ureg.day)
    1.0
    """
    return float(burn_rate * (window / budget_period).to("").magnitude)


# Durable execution: logs, checkpoints, and recovery data


def calc_group_commit_waits(batch_timer, flush_time, batch_size):
    """Separate per-record flush work from group-commit wait time.

    Records share the work of flushing the log, but every record waits for the entire flush.
    The earliest arrival also waits for the batch to form.

    Parameters
    ----------
    batch_timer : Quantity or float
        Nonnegative collection window after the first arrival; bare numbers are seconds.
    flush_time : Quantity or float
        Nonnegative duration of the single batch flush; bare numbers are seconds.
    batch_size : int
        Number of records sharing the flush, at least one.

    Returns
    -------
    tuple of Quantity
        Per-record flush work, first-arrival wait, and last-arrival wait, all in
        milliseconds.

    Notes
    -----
    Equation: work = flush_time/batch_size; first_wait = batch_timer + flush_time;
    last_wait = flush_time.

    Assumptions: The first arrival starts the timer. All records share a flush.
    The last wait assumes an arrival at expiry. For a lone record, use the first
    wait because that record opened the window.

    Excludes: Prior queued batches, encoding costs, size-dependent flush cost, and
    arrival-distribution averages.

    References
    ----------
    DeWitt et al. (1984), "Implementation Techniques for Main Memory Database Systems,"
    SIGMOD 1984, read as UCB/ERL M84/5,
    https://www2.eecs.berkeley.edu/Pubs/TechRpts/1984/ERL-m-84-5.pdf, Section 5.2
    (bibliography key: dewitt1984). That paper is the source of the group commit idea, in
    which one log write commits every transaction in the group. It forms a group by filling
    a log page and has no timer. The timer and the three wait expressions below are this package's.
    Derivation: Divide one shared flush by record count for charged work; add
    timer and flush durations on each arrival's waiting path.

    Examples
    --------
    >>> work, first, last = calc_group_commit_waits(0.01, 0.002, 4)
    >>> work * 4 == last and first > last
    True
    """
    timer = _ensure_unit(batch_timer, ureg.second, "batch_timer")
    flush = _ensure_unit(flush_time, ureg.second, "flush_time")
    validate_at_least(batch_size, 1, "batch_size")
    return (flush / batch_size).to(ureg.ms), (timer + flush).to(ureg.ms), flush.to(ureg.ms)


def calc_snapshot_write_volume(state_growth, stride, checkpoints):
    """Compare accumulated bytes in full snapshots and deltas.

    Each full snapshot writes the oldest data again alongside the latest additions. A delta
    writes only the new data, so its size stays constant under steady growth.

    Parameters
    ----------
    state_growth : Quantity or float
        Nonnegative state growth per turn; bare numbers are bytes.
    stride : int
        Turns between checkpoints, at least one.
    checkpoints : int
        Number of checkpoints, at least one.

    Returns
    -------
    tuple of Quantity
        Total bytes written by full snapshots and deltas, respectively.

    Notes
    -----
    Equation: full = ``state_growth*stride*n*(n+1)/2``; delta = ``state_growth*stride*n``, with
    n = checkpoints.

    Assumptions: Zero initial state and constant append-only growth; a full snapshot
    rewrites all accumulated state.

    Excludes: Compression, deleted state, metadata, replication, and storage write
    amplification.

    This is a modeling choice of this package, not a published result.

    References
    ----------
    Derivation: Sum snapshot sizes proportional to 1+2+...+n; deltas each
    write only one stride of new state.

    Examples
    --------
    >>> full, delta = calc_snapshot_write_volume(100, 2, 3)
    >>> full > delta
    True
    >>> calc_snapshot_write_volume(100, 2, 1)[0] == calc_snapshot_write_volume(100, 2, 1)[1]
    True
    """
    growth = _ensure_unit(state_growth, ureg.byte, "state_growth")
    validate_at_least(stride, 1, "stride")
    validate_at_least(checkpoints, 1, "checkpoints")
    full = growth * stride * checkpoints * (checkpoints + 1) / 2
    delta = growth * stride * checkpoints
    return full.to(ureg.byte), delta.to(ureg.byte)


def calc_checkpoint_stride(pause, crash_rate, lost_turn_cost):
    """Find a continuous checkpoint stride balancing pause and rework.

    Longer gaps spread the pause over more turns but leave more turns to replay after
    a crash. At the minimum these costs match. Multiplying both sides by the stride
    leaves the square of the stride on the replay side.

    Parameters
    ----------
    pause : Quantity or float
        Nonnegative checkpoint pause; bare numbers are seconds.
    crash_rate : float
        Positive expected crashes per turn.
    lost_turn_cost : Quantity or float
        Positive recovery cost per lost turn; bare numbers are seconds.

    Returns
    -------
    float
        Optimal continuous stride in turns for a positive pause. A free save returns
        zero as a limit. For whole turns, save after every turn in that case.

    Notes
    -----
    Equation: k_star = ``sqrt(2*pause/(crash_rate*lost_turn_cost))``.

    Assumptions: A checkpoint every k turns costs pause/k per turn; crashes lose k/2
    turns on average.

    Excludes: Integer scheduling, restart costs independent of lost turns, and
    correlated crashes.

    References
    ----------
    Young (1974), "A first order approximation to the optimum checkpoint interval."
    https://doi.org/10.1145/361147.361115 (bibliography key: young1974).
    Derivation: Differentiate pause/k + ``crash_rate*lost_turn_cost*k/2`` with respect
    to the continuous stride k and set the derivative to zero.

    No published source states the balance in this per-turn form. Measuring time in turns is
    this package's restatement of Young's first-order balance.

    Examples
    --------
    >>> stride = calc_checkpoint_stride(1, 0.01, 1)
    >>> optimum = calc_stride_overhead(1, stride, 0.01, 1)
    >>> optimum < calc_stride_overhead(1, stride * 2, 0.01, 1)
    True
    """
    delta = _ensure_unit(pause, ureg.second, "pause")
    cost = _ensure_unit(lost_turn_cost, ureg.second, "lost_turn_cost")
    validate_positive(crash_rate, "crash_rate")
    validate_positive(cost, "lost_turn_cost")
    return math.sqrt(2 * delta.m_as(ureg.second) / (crash_rate * cost.m_as(ureg.second)))


def calc_stride_overhead(pause, stride, crash_rate, lost_turn_cost):
    """Estimate checkpoint and expected-rework overhead per turn.

    Charge each turn a share of the next save. Multiply the expected crashes per turn by
    the average cost of replaying work after a crash and add that to the charge.

    Parameters
    ----------
    pause : Quantity or float
        Nonnegative pause per checkpoint; bare numbers are seconds.
    stride : float
        Positive number of turns between checkpoints.
    crash_rate : float
        Nonnegative expected crashes per turn.
    lost_turn_cost : Quantity or float
        Nonnegative recovery cost per lost turn; bare numbers are seconds.

    Returns
    -------
    Quantity
        Expected overhead per turn in seconds.

    Notes
    -----
    Equation: overhead = pause/stride + ``crash_rate*lost_turn_cost*stride/2``.

    Assumptions: Each checkpoint blocks work and a crash loses half a checkpoint stride
    on average.

    Excludes: Recovery costs unrelated to lost work, correlated failures, and
    interactions between failures.

    References
    ----------
    Young (1974), "A first order approximation to the optimum checkpoint interval."
    https://doi.org/10.1145/361147.361115 (bibliography key: young1974).
    Derivation: Amortize one checkpoint over k turns and add the expected crash
    cost per turn.

    Examples
    --------
    >>> calc_stride_overhead(2, 4, 0, 1) * 4 == 2 * ureg.second
    True
    """
    delta = _ensure_unit(pause, ureg.second, "pause")
    cost = _ensure_unit(lost_turn_cost, ureg.second, "lost_turn_cost")
    validate_positive(stride, "stride")
    return (delta / stride + crash_rate * cost * stride / 2).to(ureg.second)
