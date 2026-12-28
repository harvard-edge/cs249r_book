"""How long a robot takes to act on an observation and how much delay its motion allows.

Start with ``calc_chunk_renewal_schedule``. A policy predicts a sequence of targets called a
chunk. The drive can follow those targets while the policy runs again. A longer chunk buys
time, but the robot can still be following a plan made before an obstacle appeared.

Follow a command from the policy to the drive.

- The streaming and ensemble functions explain how much work the targets share and how
  predictions made at different times contribute to the same command.
- The AXI and response time functions account for waits in memory and on the processor.
- The CAN FD and EtherCAT functions count the time commands occupy the wire.
- The phase functions compare delay with the loop's ability to follow a changing signal.
  The watchdog bound compares delay with the distance left to stop.

Use ``calc_cbf_qp_orthogonal_projection`` to change a command that violates a supplied
linear constraint. The projection says nothing about when the drive receives the change.
"""

from __future__ import annotations

import math
import numpy as np

from mlsysim.core.types import require_dimensionality
from mlsysim.core.units import ureg
from mlsysim.core._validation import validate_at_least, validate_count, validate_nonnegative, validate_positive, validate_range
from mlsysim.core._rounding import at_most, ceil_count, exceeds


CANFD_DATA_FIELD_SIZES = (0, 1, 2, 3, 4, 5, 6, 7, 8, 12, 16, 20, 24, 32, 48, 64)


def calc_action_chunk_streaming_amortization(
    model_weight_memory,
    memory_bandwidth,
    chunk_horizon: int,
    bus_efficiency: float = 0.70,
):
    """Calculate the weight-stream floor per chunk and per waypoint.

    The policy reads its weights once to predict a sequence of waypoints. A longer sequence spreads
    that read over more waypoints, but the first waypoint still waits for the whole read.

    Parameters
    ----------
    model_weight_memory : Quantity
        Model parameter storage footprint (e.g. GB).
    memory_bandwidth : Quantity
        Peak memory bus bandwidth (e.g. GB/s).
    chunk_horizon : int
        Number of steps predicted per chunk H (>= 1).
    bus_efficiency : float, optional
        Sustained DRAM efficiency fraction eta in (0, 1] (default 0.70).

    Returns
    -------
    dict
        Fields: t_stream, f_single, tau_step, f_waypoint_equivalent,
        f_effective (same rate), b_sustained. Times are milliseconds, rates
        are hertz, and sustained bandwidth is GB/s.

    Notes
    -----
    Equation: t = M / (BW eta); waypoint time = t / H.

    A decoder that streams the weights again for each waypoint needs more bandwidth.
    Here the entire chunk shares a single read::

        t_stream = M_weights / (BW_peak * eta_bus)
        f_single = 1 / t_stream
        tau_step = t_stream / H
        f_waypoint_equivalent = 1 / tau_step = H * f_single

    The waypoint-equivalent rate is an accounting ratio, not the rate at which
    the model observes the world or generates a fresh action chunk. Decoder
    work and other inference costs are excluded. ``f_effective`` equals
    ``f_waypoint_equivalent``.

    Assumptions: One weight read per chunk and a positive caller-supplied sustained-bandwidth
    fraction. The default fraction of 0.70 is this package's assumption and has no published
    source.

    Excludes: Decoder compute, KV traffic, transport, and fresh-observation frequency.

    This is a modeling choice of this package, not a published result. The cited paper describes
    action chunking only; it says nothing about memory bandwidth.

    References
    ----------
    Derivation: Divide bytes by sustained bytes per second, then allocate that time over H
    waypoints. The action-chunk paper motivates chunking, not the assumed efficiency.

    Zhao et al., "Learning Fine-Grained Bimanual Manipulation with Low-Cost Hardware",
    arXiv:2304.13705, Sec. IV-A (action chunking only); Volume IV Chapter 3.
    https://arxiv.org/abs/2304.13705

    Examples
    --------
    >>> result = calc_action_chunk_streaming_amortization(ureg.Quantity("1 GB"),
    ...     ureg.Quantity("10 GB/s"), 4, bus_efficiency=1.0)
    >>> bool(result["tau_step"] * 4 == result["t_stream"])
    True
    """
    validate_count(chunk_horizon, "chunk_horizon")
    validate_positive(model_weight_memory, "model_weight_memory")
    validate_positive(memory_bandwidth, "memory_bandwidth")

    validate_positive(bus_efficiency, "bus_efficiency")
    validate_range(bus_efficiency, 0, 1, "bus_efficiency")
    b_sustained = memory_bandwidth * bus_efficiency
    t_stream = (model_weight_memory / b_sustained).to(ureg.second)
    f_single = (1.0 / t_stream).to(ureg.hertz)

    tau_step = (t_stream / chunk_horizon).to(ureg.second)
    f_waypoint_equivalent = (1.0 / tau_step).to(ureg.hertz)

    return {
        "t_stream": t_stream.to(ureg.millisecond),
        "f_single": f_single,
        "tau_step": tau_step.to(ureg.millisecond),
        "f_waypoint_equivalent": f_waypoint_equivalent,
        "f_effective": f_waypoint_equivalent,
        "b_sustained": b_sustained.to(ureg.GB / ureg.second),
    }


def calc_chunk_renewal_schedule(
    chunk_rate,
    chunk_step,
    chunk_horizon: int,
    inference_latency,
):
    """Calculate renewal timing on an aligned setpoint grid.

    An obstacle that appears just after a capture waits nearly a full period for the next capture.
    The robot follows the old targets while the policy processes that image, so the chunk must cover
    both waits.

    Parameters
    ----------
    chunk_rate : Quantity
        Renewal rate f_r of the chunk policy (Hz).
    chunk_step : Quantity
        Setpoint spacing Delta t within a chunk (s).
    chunk_horizon : int
        Setpoints per chunk H (>= 1).
    inference_latency : Quantity
        Time from capture to an available chunk t_infer (s), for example a P99 target.

    Returns
    -------
    dict
        Fields: renewal_period, setpoints_per_renewal (int), open_loop_span,
        min_supply_setpoints (int), chunk_span, overlapping_chunks (int),
        renewal_slack (T_r - t_infer). All time values are milliseconds.

    Raises
    ------
    ValueError
        If the renewal period is not a whole number of setpoint steps, if the
        inference does not finish within one renewal period, or if one chunk
        cannot bridge a renewal (H < h_min).

    Notes
    -----
    Equation: n = T_r / dt; open age = T_r + t_infer; H_min = ceil(open age / dt).

    The policy starts an evaluation every T_r = 1/f_r and predicts H targets spaced
    Delta t apart. Each capture falls on a target boundary so predictions from different
    chunks refer to the same grid. Inference can finish between boundaries. The calculation
    does not round completion up to the next control tick.

        n          = T_r / Delta t                  (setpoints per renewal, integer)
        T_open     = T_r + t_infer                  (maximum age before the next result)
        h_min      = ceil(T_open / Delta t)         (setpoints that bridge one renewal)
        T_span     = H * Delta t                    (motion one chunk supplies)
        n_overlap  = floor(H / n)                   (minimum scheduled coverage)

    T_open is the worst sampling-phase wait plus inference, before transport
    and admission delays. n_overlap = floor(H / n) is the minimum steady-state
    count of scheduled chunks at every grid step (when H is not a multiple of
    n, up to ceil(H / n) chunks overlap on the first H mod n steps of each renewal).
    This counts coverage from capture. A chunk still in inference cannot yet contribute
    to a command.

    Assumptions: Periodic renewal aligned with the setpoint grid and inference finishing before the
    next renewal.

    Excludes: Transport delays, missed renewals, scheduling jitter, and closed-loop stability.

    This is a modeling choice of this package, not a published result. The cited paper covers
    only renewal every H steps and renewal every step.

    References
    ----------
    Derivation: Each renewal shifts the chunk by n steps. Only complete groups of n
    steps in H contribute to the minimum coverage.

    action chunking and temporal ensembling from Zhao et al., "Learning
    Fine-Grained Bimanual Manipulation with Low-Cost Hardware" (ACT), RSS 2023,
    arXiv:2304.13705, Sec. IV-A, which queries its policy every step (n = 1). The
    renewal-on-the-grid requirement, the worst-case age, and the overlap count
    are arithmetic of this package for n > 1 (Volume IV, Brain chapter, section on action chunking).
    https://arxiv.org/abs/2304.13705

    Examples
    --------
    >>> result = calc_chunk_renewal_schedule(10 * ureg.hertz, 10 * ureg.millisecond, 20,
    ...     20 * ureg.millisecond)
    >>> bool(result["open_loop_span"] == result["renewal_period"] + 20 * ureg.millisecond)
    True
    """
    validate_positive(chunk_rate, "chunk_rate")
    validate_positive(chunk_step, "chunk_step")
    validate_count(chunk_horizon, "chunk_horizon")
    validate_positive(inference_latency, "inference_latency")

    period = (1.0 / chunk_rate).to(ureg.millisecond)
    step = chunk_step.to(ureg.millisecond)
    ratio = (period / step).to("dimensionless").magnitude
    n_per_renewal = round(ratio)
    if n_per_renewal < 1 or abs(ratio - n_per_renewal) > 1e-9:
        raise ValueError(
            f"renewal period {period:~P} is not a whole number of {step:~P} setpoint steps (ratio {ratio:.4g})"
        )
    t_infer = inference_latency.to(ureg.millisecond)
    if t_infer >= period:
        raise ValueError(f"inference latency {t_infer:~P} does not finish within the {period:~P} renewal period")

    open_loop = (period + t_infer).to(ureg.millisecond)
    h_min = ceil_count((open_loop / step).to("dimensionless").magnitude)
    if chunk_horizon < h_min:
        raise ValueError(f"chunk horizon {chunk_horizon} is shorter than the {h_min} setpoints one renewal needs")
    span = (chunk_horizon * step).to(ureg.millisecond)

    return {
        "renewal_period": period,
        "setpoints_per_renewal": int(n_per_renewal),
        "open_loop_span": open_loop,
        "min_supply_setpoints": int(h_min),
        "chunk_span": span,
        "overlapping_chunks": int(chunk_horizon // n_per_renewal),
        "renewal_slack": (period - t_infer).to(ureg.millisecond),
    }


def calc_temporal_ensemble_weights(decay: float, predictions: int):
    """Normalize exponential weights over overlapping chunk predictions.

    The index counts forward from the oldest plan. Increasing decay therefore favors the plan the
    robot has already been following and gives less weight to a fresh observation.

    Parameters
    ----------
    decay : float
        Decay constant k per prediction index (>= 0).
    predictions : int
        Number of overlapping predictions n (>= 1).

    Returns
    -------
    dict
        Fields: weights (numpy array, sums to 1), oldest_over_newest (w_0 / w_{n-1}),
        newest_share (w_{n-1}).

    Notes
    -----
    Equation: w_i = exp(-decay i) / sum_j exp(-decay j), oldest first.

    A chunk policy queried every step holds ``predictions`` overlapping
    predictions for the current step, index 0 the oldest. ACT blends them with
    exponentially decaying weights

        w_i = exp(-k i) / sum_j exp(-k j),   i = 0 .. n - 1,

    so the oldest prediction weighs most for k > 0.

    Assumptions: The oldest prediction has index zero; decay is nonnegative and the count is
    positive.

    Excludes: Prediction quality, correlations, and whether blending preserves constraints.

    References
    ----------
    Derivation: Normalize nonnegative exponential weights by their sum. A positive decay weights
    older entries more heavily.

    Zhao et al., "Learning Fine-Grained Bimanual Manipulation with
    Low-Cost Hardware" (ACT), RSS 2023, arXiv:2304.13705, and its reference
    code (imitate_episodes.py, temporal-ensembling branch).

    Examples
    --------
    >>> result = calc_temporal_ensemble_weights(0.0, 4)
    >>> bool(np.allclose(result["weights"], np.ones(4) / 4))
    True
    """
    validate_count(predictions, "predictions")
    validate_nonnegative(decay, "decay")
    raw = np.exp(-decay * np.arange(predictions))
    w = raw / raw.sum()
    return {
        "weights": w,
        "oldest_over_newest": float(w[0] / w[-1]),
        "newest_share": float(w[-1]),
    }


def calc_watchdog_lease_bound(
    clearance_distance,
    initial_velocity,
    max_deceleration,
):
    """Calculate the ideal total delay budget before braking.

    The vehicle needs room to stop even if the brakes engage immediately. Only the distance left
    over can pay for motion while the watchdog waits for a missing command.

    Parameters
    ----------
    clearance_distance : Quantity
        Defended physical clearance / sensory safety field ahead of obstacle (e.g. m).
    initial_velocity : Quantity
        Cruise velocity of the vehicle / mobile base v0 (e.g. m/s).
    max_deceleration : Quantity
        Positive emergency-braking deceleration supplied by the caller (e.g. m/s^2);
        the function does not certify its achievability.

    Returns
    -------
    dict
        Fields: t_total_delay_max, t_lease_max (same budget), d_brake,
        d_drift_allowable. Delay values are milliseconds and distances are meters.

    Notes
    -----
    Equation: d_brake = v^2/(2a); delay = (clearance - d_brake)/v.

    Under constant velocity v0 during uncommanded drift, followed by emergency braking
    at constant deceleration a_max:
        d_brake = (v0^2) / (2 * a_max)
        d_drift = d_clear - d_brake
        T_lease + T_detection + T_brake_onset <= d_drift / v0

    The returned ceiling includes every pre-brake delay. A chosen watchdog
    lease must be shorter after reserving detection, command delivery, and
    brake-onset time. ``t_lease_max`` equals ``t_total_delay_max``.

    Assumptions: Constant positive speed during the delay followed by constant positive
    deceleration. The caller supplies the achievable deceleration.

    Excludes: Detection, transport, and brake-onset reservations; this ceiling alone is not a safe
    watchdog setting or certification.

    References
    ----------
    Derivation: Integrate constant acceleration to obtain stopping distance, subtract it from
    clearance, then divide the remaining drift distance by speed. This function combines the
    constant-acceleration stopping distance (Eq. 3.14 with final speed zero) with
    constant-speed travel (Eq. 3.10); the combination is this package's.

    OpenStax (2016), "University Physics Volume 1," Sec. 3.4 "Motion with Constant
    Acceleration," Eqs. 3.10 and 3.14.
    https://openstax.org/books/university-physics-volume-1/pages/3-4-motion-with-constant-acceleration

    Examples
    --------
    >>> result = calc_watchdog_lease_bound(2 * ureg.meter, 1 * ureg.meter / ureg.second,
    ...     1 * ureg.meter / ureg.second**2)
    >>> bool(result["d_brake"] + result["d_drift_allowable"] == 2 * ureg.meter)
    True
    """
    validate_positive(clearance_distance, "clearance_distance")
    validate_positive(initial_velocity, "initial_velocity")
    validate_positive(max_deceleration, "max_deceleration")

    v0 = initial_velocity.to(ureg.meter / ureg.second)
    a = max_deceleration.to(ureg.meter / (ureg.second**2))
    d_clear = clearance_distance.to(ureg.meter)

    d_brake = ((v0**2) / (2.0 * a)).to(ureg.meter)
    if exceeds(d_brake, d_clear):
        raise ValueError(
            f"Clearance {d_clear} is insufficient to stop even with zero lease timeout "
            f"(braking distance requires {d_brake})."
        )

    d_drift = max(d_clear - d_brake, 0 * d_clear)
    t_total_delay = (d_drift / v0).to(ureg.millisecond)

    return {
        "t_total_delay_max": t_total_delay,
        "t_lease_max": t_total_delay,
        "d_brake": d_brake.to(ureg.meter),
        "d_drift_allowable": d_drift.to(ureg.meter),
    }


def calc_phase_lag_total(
    crossover_frequency,
    sample_period,
    compute_delay=None,
    transport_delay=None,
    phase_allowance=None,
):
    """Calculate phase consumed by sampling, compute, and transport.

    A drive holds each command until the next sample. On average the held value is half a sample
    period old, even if computation and delivery take no time.

    Parameters
    ----------
    crossover_frequency : Quantity
        Loop crossover frequency f_c (Hz).
    sample_period : Quantity
        Controller sample period T_s.
    compute_delay : Quantity, optional
        Sample-to-output compute delay tau_comp (default 0).
    transport_delay : Quantity, optional
        Command transport delay to the actuator tau_bus (default 0).
    phase_allowance : Quantity, optional
        Phase erosion the design allows at crossover (angle). When given, the
        allowed delay, the delay margin, and the crossover at the phase limit
        are also returned.

    Returns
    -------
    dict
        Fields: tau_zoh, tau_total (ms); phase_zoh, phase_compute, phase_transport,
        phase_total (degrees); and, with phase_allowance, tau_allowed,
        tau_margin (negative when the budget fails), f_crossover_max,
        within_allowance.

    Notes
    -----
    Equation: tau = T_s/2 + tau_compute + tau_bus; phase = 2 pi f_c tau.

    A zero-order hold keeps the command constant between samples. In the baseband
    its phase lag equals that of a half-period delay. We ignore the loss of gain
    at higher frequencies. A controller that computes a command after it
    samples adds that compute delay, and a command that reaches the actuator
    one bus cycle later adds the transport delay. A pure delay tau removes
    phase omega * tau at every frequency, so near crossover:

        tau_total   = T_s / 2 + tau_comp + tau_bus
        dphi_total  = 2 * pi * f_c * tau_total              (radians)

    The phase allowance alone gives these limits. Check the sampling rate and
    plant response separately before choosing a crossover.

        tau_allow   = dphi_allow / (2 * pi * f_c)
        f_c,max     = dphi_allow / (2 * pi * tau_total)

    Assumptions: The zero-order-hold half-period approximation applies well below the sampling
    frequency.

    Excludes: Plant/model uncertainty and a proof of closed-loop stability.

    References
    ----------
    Derivation: Add serial delay contributions and apply the phase of exp(-s tau) at the crossover
    frequency.

    Franklin, G. F., Powell, J. D. and Workman, M. L., Digital Control
    of Dynamic Systems, 3rd ed., Addison-Wesley, 1998 (zero-order hold as a
    T/2 delay; phase of a pure delay). The half-sample approximation holds
    only well below the sampling frequency; it is a budget, not a stability
    proof.

    How and Frazzoli (2010), "MIT 16.30/31 Feedback Control Systems," Topic 20 "Digital
    Control Basics," slides 20-4 and 20-8 (sample and hold as a delay of half a sample).
    https://ocw.mit.edu/courses/16-30-feedback-control-systems-fall-2010/25129dabd19249e15c1df8034335aafa_MIT16_30F10_lec20.pdf

    Examples
    --------
    >>> result = calc_phase_lag_total(10 * ureg.hertz, 2 * ureg.millisecond)
    >>> bool(result["tau_total"] == result["tau_zoh"])
    True
    """
    # Pint treats radians as dimensionless. Keep Hz distinct from rad/s
    # because the cycles-to-radians conversion below already supplies 2 pi.
    require_dimensionality(crossover_frequency, ureg.hertz, "crossover_frequency", match_root_units=True)
    validate_positive(crossover_frequency, "crossover_frequency")
    validate_positive(sample_period, "sample_period")

    f_c = crossover_frequency.to(ureg.hertz)
    t_s = sample_period.to(ureg.millisecond)
    t_comp = (0.0 * ureg.millisecond) if compute_delay is None else compute_delay.to(ureg.millisecond)
    t_bus = (0.0 * ureg.millisecond) if transport_delay is None else transport_delay.to(ureg.millisecond)
    validate_nonnegative(t_comp, "compute_delay")
    validate_nonnegative(t_bus, "transport_delay")

    omega = 2.0 * math.pi * f_c.magnitude  # rad/s

    def _deg(tau):
        return (omega * tau.to(ureg.second).magnitude * ureg.radian).to(ureg.degree)

    tau_zoh = (t_s / 2.0).to(ureg.millisecond)
    tau_total = (tau_zoh + t_comp + t_bus).to(ureg.millisecond)

    result = {
        "tau_zoh": tau_zoh,
        "tau_total": tau_total,
        "phase_zoh": _deg(tau_zoh),
        "phase_compute": _deg(t_comp),
        "phase_transport": _deg(t_bus),
        "phase_total": _deg(tau_total),
    }

    if phase_allowance is not None:
        validate_positive(phase_allowance, "phase_allowance")
        allow_rad = phase_allowance.to(ureg.radian).magnitude
        tau_allowed = (allow_rad / omega * ureg.second).to(ureg.millisecond)
        f_max = (allow_rad / (2.0 * math.pi * tau_total.to(ureg.second).magnitude)) * ureg.hertz
        result.update(
            {
                "tau_allowed": tau_allowed,
                "tau_margin": (tau_allowed - tau_total).to(ureg.millisecond),
                "f_crossover_max": f_max,
                "within_allowance": at_most(tau_total, tau_allowed),
            }
        )

    return result


def calc_canfd_frame_bits(
    payload_bytes: int = 8,
    extended_id: bool = False,
    worst_case_stuffing: bool = True,
):
    """Count nominal-rate and data-rate bits in one CAN FD frame.

    The bus runs slowly while senders compete for access and can speed up for the payload. Keep the
    counts separate because a bit sent during arbitration costs more time at the slower rate.

    Parameters
    ----------
    payload_bytes : int
        Application bytes to carry (0 to 64). Padded up to the next data-field
        size a DLC can encode.
    extended_id : bool
        29-bit identifier (extended format) instead of 11-bit.
    worst_case_stuffing : bool
        Include the worst-case dynamic stuff bits (the bound a response-time
        analysis needs). False omits dynamic stuffing only.
        The CRC still includes its mandatory stuff bits.

    Returns
    -------
    dict
        Fields: data_field_bytes, crc_bits, fixed_stuff_bits, stuff_bits_nominal,
        stuff_bits_data, bits_nominal, bits_data (all int).

    Notes
    -----
    Equation: bits = fixed fields + padded payload bits + selected stuffing bound.

    Frame layout (ISO 11898-1:2015 FD base format; extended format adds the
    SRR bit and the 18-bit identifier extension):

        nominal rate, before the switch:  SOF 1, ID 11, RRS 1, IDE 1, FDF 1,
                                          res 1, BRS 1          (17 bits; 36 extended)
        data rate, after BRS:             ESI 1, DLC 4, data 8n,
                                          stuff count 4, CRC 17 (n <= 16) or 21,
                                          fixed stuff bits 6 (CRC-17) or 7 (CRC-21),
                                          CRC delimiter 1
        nominal rate, after the switch:   ACK slot 1, ACK delimiter 1, EOF 7,
                                          intermission 3        (12 bits)

    Dynamic stuff bits (one after five equal bits) apply from SOF through the
    end of the data field. The worst case over a stuffed run of L bits is
    floor((L - 1) / 4); those sent before BRS, floor((L_nom - 2) / 4), run at
    the nominal rate and the rest, including one that follows BRS, at the data
    rate. The CRC field uses the fixed stuff bits above instead. The rate
    switches at the sample point of BRS and back at the sample point of the CRC
    delimiter. With the same sample-point fraction in each of those two bits per
    rate, they take one nominal plus one data bit time together, which is how
    they are counted: BRS nominal, CRC delimiter data.

    Assumptions: The stated base/extended frame layout, legal DLC padding, and the selected
    worst-case or no-dynamic-stuffing mode.

    Excludes: Error frames, retransmissions, arbitration waits, and measurement of an actual bus.
    The count also excludes the second ACK slot bit that a CAN FD receiver tolerates. Ikumapayi
    et al. (2024), Eq. (15), count 13 bits after the CRC field where this function counts 12, so
    the "worst case" here is one nominal-rate bit below their bound for every frame (32 against
    33 base, 56 against 57 extended). For extended frames this function is one data-rate bit
    above their bound, because it allows a dynamic stuff bit after the last data bit. Base-frame
    data-phase counts are identical.

    References
    ----------
    Derivation: Sum the documented frame fields; bound dynamic stuffing by floor((L-1)/4), with
    fixed CRC stuffing counted separately.

    ISO 11898-1:2015, Road vehicles -- Controller area network (CAN)
    -- Part 1: Data link layer and physical signalling (FD frame format, stuff
    count, fixed stuff bits); Robert Bosch GmbH, CAN with Flexible Data-Rate,
    Specification Version 1.0, 2012 (dual bit rate, CRC-17/21, fixed CRC stuff
    bits).

    Ikumapayi, Olufowobi, Daily, Hu, Cibrario Bertolotti and Bloom (2024), "Work in Progress:
    Schedulability Analysis of CAN and CAN FD Authentication," Sec. IV, Eqs. (10)-(15)
    (worst-case frame time by format and payload size).
    https://par.nsf.gov/servlets/purl/10498715

    Hartwich (2012), "CAN with Flexible Data-Rate," Proc. 13th international CAN Conference
    (frame format and Sec. 5 "CAN Bit Time Switching": CRC-17 up to 16 bytes, CRC-21 above,
    fixed stuff bits, rate switch at the sample points of BRS and the CRC delimiter).
    https://www.can-cia.org/fileadmin/resources/documents/proceedings/2012_hartwich.pdf

    Examples
    --------
    >>> result = calc_canfd_frame_bits(payload_bytes=9)
    >>> result["data_field_bytes"] == min(size for size in CANFD_DATA_FIELD_SIZES if size >= 9)
    True
    """
    validate_at_least(payload_bytes, 0, "payload_bytes")
    if payload_bytes > 64:
        raise ValueError(f"CAN FD carries at most 64 data bytes per frame, got {payload_bytes}.")

    data_field = next(s for s in CANFD_DATA_FIELD_SIZES if s >= payload_bytes)
    crc_bits = 17 if data_field <= 16 else 21
    fixed_stuff = 6 if crc_bits == 17 else 7

    arb_bits = 36 if extended_id else 17
    ctrl_data_bits = 1 + 4 + 8 * data_field  # ESI, DLC, data field
    crc_delimiter = 1  # pairs with BRS across the two rate switches
    trailer_nominal = 1 + 1 + 7 + 3  # ACK, ACK delimiter, EOF, intermission

    if worst_case_stuffing:
        stuffed_run = arb_bits + ctrl_data_bits
        # A stuff bit can start the next run, so later runs need fewer payload bits.
        stuff_total = (stuffed_run - 1) // 4
        stuff_nominal = (arb_bits - 2) // 4  # a stuff bit that follows BRS is at the data rate
        stuff_data = stuff_total - stuff_nominal
    else:
        stuff_nominal = 0
        stuff_data = 0

    bits_nominal = arb_bits + trailer_nominal + stuff_nominal
    bits_data = ctrl_data_bits + 4 + crc_bits + fixed_stuff + crc_delimiter + stuff_data

    return {
        "data_field_bytes": data_field,
        "crc_bits": crc_bits,
        "fixed_stuff_bits": fixed_stuff,
        "stuff_bits_nominal": stuff_nominal,
        "stuff_bits_data": stuff_data,
        "bits_nominal": bits_nominal,
        "bits_data": bits_data,
    }


def calc_canfd_bus_utilization(
    num_axes: int,
    payload_bytes: int = 8,
    baud_arbitration=None,
    baud_data=None,
    cycle_time=None,
    frames_per_axis: int = 2,
    extended_id: bool = False,
    worst_case_stuffing: bool = True,
):
    """Calculate serial CAN FD occupancy for a cyclic axis exchange.

    Each drive takes its own turn on the wire. Even a short feedback message pays for arbitration
    and error checking again.

    Parameters
    ----------
    num_axes : int
        Axes served on this bus (>= 1). Model one bus per call; parallel buses
        (for example one per limb) are separate calls.
    payload_bytes : int, optional
        Application bytes per frame (default 8: a position-mode setpoint or
        feedback record). Padded to a valid CAN FD data-field size.
    baud_arbitration : Quantity, optional
        Nominal (arbitration-phase) bit rate (default 1.0 Mbps).
    baud_data : Quantity, optional
        Data-phase bit rate (default 5.0 Mbps).
    cycle_time : Quantity, optional
        Cycle the exchange must fit (default 1.0 ms).
    frames_per_axis : int, optional
        Frames per axis per cycle (default 2, command plus feedback).
    extended_id : bool, optional
        29-bit identifiers (default False).
    worst_case_stuffing : bool, optional
        Charge worst-case dynamic stuff bits (default True).

    Returns
    -------
    dict
        Fields: t_tx (per frame), t_nominal and t_data (its parts), t_total_tx, n_frames,
        utilization, is_schedulable,
        plus the per-frame bit breakdown of ``calc_canfd_frame_bits``.
        Times are microseconds, utilization is dimensionless, and counts
        are integers. is_schedulable checks occupancy only.

    Notes
    -----
    Equation: t_frame = b_nom/R_nom + b_data/R_data; occupancy = axes frames_per_axis t_frame /
    cycle.

    Each axis exchanges ``frames_per_axis`` frames per cycle (default 2: one
    command frame from the controller and one feedback frame from the drive;
    CAN carries them separately, unlike a summation-frame bus such as
    EtherCAT). Frame bits come from ``calc_canfd_frame_bits``:

        t_frame   = bits_nominal / R_nom + bits_data / R_data
        n_frames  = num_axes * frames_per_axis
        t_total   = n_frames * t_frame
        rho       = t_total / cycle_time

    When rho exceeds one, the chosen frame budget exceeds the cycle. Actual frames
    may still fit if they need fewer stuffing bits. Even when the budget fits, check
    blocking, competing frames, and retransmissions in a response-time analysis.

    Assumptions: One serial bus, identical frame lengths, positive rates/cycle, and the chosen
    frame-stuffing policy.

    Excludes: Non-preemptive blocking, other traffic, errors, and sufficient schedulability or
    safety certification. The ``is_schedulable`` key reports only that occupancy is at most one,
    which is a necessary condition. Frame times inherit the one-bit differences from Ikumapayi
    et al. (2024) described in ``calc_canfd_frame_bits``: an 8-byte base frame at 1 and 5 Mbit/s
    takes 55.0 microseconds here against 56.0 by their Eq. (15).

    References
    ----------
    Derivation: Convert each bit-rate phase to time, sum frames, and divide by the available cycle.
    This function combines the published two-rate frame time (Eq. (14) below) with a per-axis
    frame count and a utilization ratio; the combination is this package's.

    frame format per ISO 11898-1:2015 and Bosch CAN FD Specification
    1.0 (2012), via ``calc_canfd_frame_bits``.

    Ikumapayi, Olufowobi, Daily, Hu, Cibrario Bertolotti and Bloom (2024), "Work in Progress:
    Schedulability Analysis of CAN and CAN FD Authentication," Sec. IV, Eq. (14).
    https://par.nsf.gov/servlets/purl/10498715

    Examples
    --------
    >>> one = calc_canfd_bus_utilization(1)
    >>> two = calc_canfd_bus_utilization(2)
    >>> bool(two["t_total_tx"] == 2 * one["t_total_tx"])
    True
    """
    validate_count(num_axes, "num_axes")
    validate_at_least(frames_per_axis, 1, "frames_per_axis")

    baud_arb = (1.0 * (ureg.megabit / ureg.second)) if baud_arbitration is None else baud_arbitration
    baud_dat = (5.0 * (ureg.megabit / ureg.second)) if baud_data is None else baud_data
    t_cycle = (1.0 * ureg.millisecond) if cycle_time is None else cycle_time

    frame = calc_canfd_frame_bits(
        payload_bytes=payload_bytes,
        extended_id=extended_id,
        worst_case_stuffing=worst_case_stuffing,
    )

    t_nom = ((frame["bits_nominal"] * ureg.bit) / baud_arb).to(ureg.microsecond)
    t_dat = ((frame["bits_data"] * ureg.bit) / baud_dat).to(ureg.microsecond)
    t_tx = (t_nom + t_dat).to(ureg.microsecond)
    n_frames = num_axes * frames_per_axis
    t_total_tx = (n_frames * t_tx).to(ureg.microsecond)

    rho = (t_total_tx / t_cycle).to(ureg.dimensionless).magnitude

    return {
        "t_tx": t_tx,
        "t_nominal": t_nom,
        "t_data": t_dat,
        "t_total_tx": t_total_tx,
        "n_frames": n_frames,
        "utilization": float(rho),
        "is_schedulable": at_most(rho, 1.0),
        **frame,
    }


def calc_ethercat_cycle_time(
    num_axes: int,
    bytes_per_axis: int = 32,
    baud_rate=None,
    header_bytes: int = 64,
    hop_delay=None,
    cycle_time=None,
):
    """Calculate serialization and forwarding time for an EtherCAT chain.

    Each drive reads and updates its part of the frame as the bits pass through. The controller
    sends the header once, but each drive adds a forwarding delay.

    Parameters
    ----------
    num_axes : int
        Number of slave joint nodes in the ring (>= 1).
    bytes_per_axis : int, optional
        Process data object (PDO) payload bytes per axis (default 32 bytes).
    baud_rate : Quantity, optional
        Fast Ethernet line rate (default 100.0 Mbps).
    header_bytes : int, optional
        Combined framing and protocol overhead. The default assumes 64 bytes.
    hop_delay : Quantity, optional
        Per-node ASIC hardware processing forwarding delay (default 0.6 us).
    cycle_time : Quantity, optional
        Total control cycle loop deadline (default 1.0 ms).

    Returns
    -------
    dict
        Fields: t_tx, t_forward, t_cycle_total, t_margin (microseconds),
        utilization (dimensionless), and is_schedulable (occupancy test only).

    Notes
    -----
    In an EtherCAT daisy-chain ring, a single standard Ethernet frame passes through all
    slave ESCs (EtherCAT SubDevice Controllers). Each node processes and injects PDO data
    as the frame passes. Use the hardware forwarding delay for ``hop_delay``.

    Equation:
        total_frame_bytes = header_bytes + (num_axes * bytes_per_axis)
        t_tx = (total_frame_bytes * 8) / baud_rate
        t_forward = num_axes * hop_delay
        t_cycle_total = t_tx + t_forward
        rho = t_cycle_total / cycle_time
        t_margin = cycle_time - t_cycle_total

    Assumptions: Each node adds the same delay. Check that all process data fit in one
    permitted frame. Each additional frame incurs its own overhead and forwarding time.
    Supply positive rates and cycle time and nonnegative overheads.

    Excludes: Extra frames, synchronization jitter, competing traffic, and a sufficient
    schedulability or safety guarantee. The ``is_schedulable`` key reports only that the
    frame fits in the cycle, which is a necessary condition.

    This is a modeling choice of this package, not a published result. The default hop
    delay, header size, and bytes per axis are this package's assumptions and have no
    published source.

    References
    ----------
    Derivation: Bytes become wire bits, bits divided by bit rate give serialization time, and serial
    node delays add.

    The per-node forwarding delay, and only that, has a published measure: Beckhoff, "ET1100
    Hardware Data Sheet," v2.1, Table 91 "Forwarding delays."
    https://download.beckhoff.com/download/document/io/ethercat-development-products/ethercat_et1100_datasheet_v2i1.pdf

    Examples
    --------
    >>> result = calc_ethercat_cycle_time(2)
    >>> bool(result["t_cycle_total"] == result["t_tx"] + result["t_forward"])
    True
    """
    validate_count(num_axes, "num_axes")
    validate_at_least(bytes_per_axis, 1, "bytes_per_axis")
    validate_nonnegative(header_bytes, "header_bytes")

    baud = (100.0 * (ureg.megabit / ureg.second)) if baud_rate is None else baud_rate
    t_hop = (0.6 * ureg.microsecond) if hop_delay is None else hop_delay
    t_loop = (1.0 * ureg.millisecond) if cycle_time is None else cycle_time

    total_bytes = header_bytes + (num_axes * bytes_per_axis)
    bits = (total_bytes * 8) * ureg.bit

    t_tx = (bits / baud).to(ureg.microsecond)
    t_forward = (num_axes * t_hop).to(ureg.microsecond)
    t_total = t_tx + t_forward
    t_margin = (t_loop.to(ureg.microsecond) - t_total).to(ureg.microsecond)

    rho = (t_total / t_loop).to(ureg.dimensionless).magnitude

    return {
        "t_tx": t_tx.to(ureg.microsecond),
        "t_forward": t_forward.to(ureg.microsecond),
        "t_cycle_total": t_total.to(ureg.microsecond),
        "t_margin": t_margin.to(ureg.microsecond),
        "utilization": float(rho),
        "is_schedulable": at_most(rho, 1.0),
    }


def calc_fixed_priority_response_time(wcet, higher_priority, blocking=0, deadline=None):
    """Find a task's worst-case response time under fixed-priority preemption.

    Each extra release can extend the response window far enough to admit
    another release. Count jobs again until the window stops growing.

    Parameters
    ----------
    wcet : Quantity
        Nonnegative worst-case execution time of the task.
    higher_priority : iterable of tuple of Quantity
        Each pair gives a higher-priority task's positive period (or minimum
        interarrival time) and nonnegative worst-case execution time.
    blocking : Quantity or zero, optional
        Nonnegative bound on lower-priority blocking. Defaults to zero.
    deadline : Quantity, optional
        Positive relative deadline. Stop at the first estimate above it.

    Returns
    -------
    dict
        Fields: response in microseconds and converged. With a deadline,
        meets_deadline is true if the fixed point is at or below the deadline.
        On an early deadline miss, response is the first excessive estimate,
        a lower bound on the fixed point, and converged is false.
        If higher-priority utilization sums to at least one, positive C + B
        gives an infinite response and converged is false. Zero C + B
        converges immediately to zero.

    Notes
    -----
    Equation: R_0 = C + B; R_next = C + B + sum(ceil(R / T_j) * C_j).
    A release exactly at completion adds no interference.

    Assumptions: One processor, synchronous first releases, fixed priorities,
    no release jitter, and a single job of the task under analysis.

    Excludes: Carry-in work, self-interference and unbudgeted preemption costs.

    References
    ----------
    Joseph and Pandya (1986), Finding Response Times in a Real-Time System.
    https://doi.org/10.1093/comjnl/29.5.390

    Audsley et al. (1993), Applying New Scheduling Theory to Static Priority
    Pre-emptive Scheduling, Sec. 3, Eqs. (1)-(3). Starting at C + B skips
    the first step from zero.
    https://igm.univ-mlv.fr/~masson/pdfANDps/audsley93applying.pdf

    Examples
    --------
    >>> us = ureg.microsecond
    >>> result = calc_fixed_priority_response_time(5 * us, [(9 * us, 2 * us)])
    >>> result["response"].magnitude
    7.0
    """
    us = ureg.microsecond
    validate_nonnegative(wcet, "wcet")
    validate_nonnegative(blocking, "blocking")
    base = wcet.to(us).magnitude
    if blocking != 0:
        base += blocking.to(us).magnitude
    if deadline is not None:
        validate_positive(deadline, "deadline")
        deadline = deadline.to(us).magnitude

    tasks = []
    for period, execution in higher_priority:
        validate_positive(period, "period")
        validate_nonnegative(execution, "execution")
        tasks.append((period.to(us).magnitude, execution.to(us).magnitude))

    response = base
    converged = False
    if base > 0 and math.fsum(c / t for t, c in tasks) >= 1:
        response = math.inf
    while math.isfinite(response):
        if deadline is not None and exceeds(response, deadline):
            break
        interference = math.fsum(ceil_count(response / t) * c for t, c in tasks)
        next_response = base + interference
        if next_response == response:
            converged = True
            break
        response = next_response

    out = {"response": response * us, "converged": converged}
    if deadline is not None:
        out["meets_deadline"] = converged
    return out


def calc_response_time_bound(wcet, blocking, interference, deadline=None):
    """Sum declared execution, blocking, and interference bounds.

    A task can wait for a resource another task holds or lose processor time to higher priority
    work. Supply bounds on both waits over the entire response interval.

    Parameters
    ----------
    wcet : Quantity
        Nonnegative worst-case execution-time bound in time units.
    blocking : Quantity
        Nonnegative lower-priority blocking bound in time units.
    interference : Quantity
        Nonnegative higher-priority interference bound over the response window.
    deadline : Quantity, optional
        Positive deadline in time units; omit to return only the response bound.

    Returns
    -------
    dict
        Fields: response; with deadline, margin, meets_deadline, blocking_limit
        (all times in microseconds).

    Notes
    -----
    Equation: R = C + B + I; margin = D - R.

    ``wcet`` (C) bounds the task's own execution time. A measurement can disprove this
    bound but cannot establish it. ``blocking`` (B) covers all delays from lower-priority
    work. The longest such delay suffices only if the task can block at most once.
    ``interference`` (I) covers higher-priority work that delays the start or interrupts
    execution. A negative blocking budget ``D - C - I`` means the supplied bounds exceed
    the deadline even without blocking.

    Assumptions: The three supplied terms are valid bounds for the same response window.

    Excludes: Deriving interference through scheduling fixed points, empirical certification of
    WCET, and safety certification.

    References
    ----------
    Derivation: Partition response time into own execution, blocking, and higher-priority
    interference, then add these disjoint contributions.

    Buttazzo, G., Hard Real-Time Computing Systems, 3rd ed., Springer,
    2011 (response-time analysis with blocking); Sha, Rajkumar, and Lehoczky,
    "Priority Inheritance Protocols," IEEE Trans. Computers 39(9), 1990.

    Audsley, Burns, Richardson, Tindell and Wellings (1993), "Applying New Scheduling Theory
    to Static Priority Pre-emptive Scheduling," Software Engineering Journal 8(5):284-292,
    Sec. 3, Eq. (1).
    https://www.math.unipd.it/~tullio/RTS/2009/ABRTW-1993.pdf (bibliography key: audsley1993applying).

    Examples
    --------
    >>> result = calc_response_time_bound(2 * ureg.microsecond, 3 * ureg.microsecond,
    ...     4 * ureg.microsecond, 12 * ureg.microsecond)
    >>> bool(result["response"] + result["margin"] == 12 * ureg.microsecond)
    True
    """
    us = ureg.microsecond
    for q, name in ((wcet, "wcet"), (blocking, "blocking"), (interference, "interference")):
        validate_nonnegative(q, name)
    r = (wcet + blocking + interference).to(us)
    out = {"response": r}
    if deadline is not None:
        validate_positive(deadline, "deadline")
        out.update(
            margin=(deadline - r).to(us),
            meets_deadline=at_most(r, deadline),
            blocking_limit=(deadline - wcet - interference).to(us),
        )
    return out


def calc_cbf_qp_orthogonal_projection(u_nom, a_vec, b_scalar):
    """Project a nominal control vector onto one supplied half-space.

    If the command violates the constraint, the shortest correction points straight toward the
    boundary. Moving along the boundary would change the command without reducing the violation.

    Parameters
    ----------
    u_nom : array_like
        Finite nominal vector in consistent Euclidean control coordinates.
    a_vec : array_like
        Half-space normal with the same length as u_nom; nonzero when correction is needed.
    b_scalar : float
        Finite half-space bound in the units of the dot product a_vec dot u_nom.

    Returns
    -------
    dict
        Projected vector, correction norm, multiplier lambda_star, and was_modified flag. Units
        follow the supplied control coordinates.

    Notes
    -----
    Equation: u* = u_nom - max(0, (a dot u_nom - b)/(a dot a)) a for nonzero a.

    Solves the quadratic program:
        min  1/2 ||u - u_nom||^2
        s.t. a^T u <= b

    The caller must derive ``a`` and ``b`` from its plant and barrier. This
    arithmetic alone proves neither forward invariance nor a physical stop.

    Assumptions: One Euclidean half-space with compatible vector dimensions and a nonzero normal for
    an active constraint.

    Excludes: Plant dynamics, deriving the barrier, forward-invariance proofs, and physical safety
    certification.

    References
    ----------
    Derivation: The active half-space boundary requires a dot u*=b; minimizing correction length
    makes the correction parallel to a.

    Boyd and Vandenberghe (2004), "Convex Optimization," Sec. 8.1.1 "Euclidean projection on a
    polyhedron," pp. 398-399 (projection on a halfspace).
    https://web.stanford.edu/~boyd/cvxbook/bv_cvxbook.pdf

    Ames et al. (2019), "Control Barrier Functions: Theory and Applications," Sec. II-C
    "Optimization Based Control," problem (CBF-QP). That paper writes the constraint as
    L_f h + L_g h u >= -alpha(h), so the caller sets a = -L_g h and b = L_f h + alpha(h).
    https://arxiv.org/abs/1903.11199 (bibliography key: ames2019control).

    Examples
    --------
    >>> result = calc_cbf_qp_orthogonal_projection([2.0, 0.0], [1.0, 0.0], 1.0)
    >>> result["u_projected"] == [1.0, 0.0]
    True
    """
    if hasattr(u_nom, "units") or hasattr(a_vec, "units") or hasattr(b_scalar, "units"):
        raise TypeError(
            "calc_cbf_qp_orthogonal_projection requires dimensionless numeric values; "
            "convert Pint Quantity inputs explicitly."
        )

    u_n = np.asarray(u_nom, dtype=float)
    a = np.asarray(a_vec, dtype=float)
    b = float(b_scalar)

    if u_n.ndim != 1 or a.ndim != 1 or u_n.size == 0 or u_n.shape != a.shape:
        raise ValueError(
            f"u_nom and a_vec must be nonempty 1-D vectors of equal length; got shapes {u_n.shape} and {a.shape}."
        )
    if not (np.all(np.isfinite(u_n)) and np.all(np.isfinite(a)) and math.isfinite(b)):
        raise ValueError("u_nom, a_vec, and b_scalar must be finite.")

    breach = float(np.dot(a, u_n) - b)
    if breach <= 0.0:
        return {
            "u_projected": u_n.tolist(),
            "correction_norm": 0.0,
            "lambda_star": 0.0,
            "was_modified": False,
        }

    norm_sq = float(np.dot(a, a))
    if norm_sq == 0.0:
        raise ValueError(
            "Active barrier constraint has zero normal vector (a_vec == 0); half-space projection is infeasible."
        )
    # Moving by -lam * a reduces the dot product by lam * (a dot a).
    lam = breach / norm_sq
    u_star = u_n - lam * a
    correction = float(np.linalg.norm(u_star - u_n))

    return {
        "u_projected": u_star.tolist(),
        "correction_norm": correction,
        "lambda_star": lam,
        "was_modified": True,
    }


def calc_axi_fifo_contention(
    *,
    tile_bytes: int,
    camera_bytes: int,
    telemetry_bytes: int,
    safety_read_bytes: int,
    transaction_bytes: int,
    bandwidth,
    bank_switches: int,
    bank_switch_time,
    compute_time,
):
    """Compare a finite FIFO backlog with priority bypass.

    A safety read at the back of the queue waits for every byte ahead of it. Priority lets it pass
    queued transfers, but the bus must finish the transaction already in progress.

    Parameters
    ----------
    tile_bytes : int
        Positive tile-transfer bytes, aligned to transaction_bytes.
    camera_bytes : int
        Positive camera-transfer bytes, aligned to transaction_bytes.
    telemetry_bytes : int
        Positive telemetry-transfer bytes, aligned to transaction_bytes.
    safety_read_bytes : int
        Positive defended-read bytes, aligned to transaction_bytes.
    transaction_bytes : int
        Positive bytes per indivisible transaction.
    bandwidth : Quantity
        Positive transfer bandwidth in bytes per second.
    bank_switches : int
        Nonnegative bank switches charged to FIFO backlog.
    bank_switch_time : Quantity
        Nonnegative time per bank switch.
    compute_time : Quantity
        Nonnegative compute time added after memory service.

    Returns
    -------
    dict
        Transaction counts and times for both policies. Queue, read, and total times are
        in microseconds.

    Notes
    -----
    Equation: FIFO wait = (tile + camera + telemetry)/BW + switches switch_time; bypass wait =
    transaction/BW.

    All transfers are aligned multiples of ``transaction_bytes``. The FIFO
    scenario admits the entire tile, camera transfer, and telemetry transfer
    ahead of the safety read, then allows no new arrivals. The priority-bypass
    scenario waits only for one already in-flight transaction. These are
    controller-policy assumptions, not AXI timing guarantees. Peak bandwidth
    ignores arbitration, refresh, and protocol overhead, so times are floors.

    Assumptions: Aligned transfers, no arrivals after the initial FIFO backlog, and priority bypass
    blocked only by the current transaction.

    Excludes: Refresh, arbitration, protocol overhead, and any AXI latency or safety guarantee.

    This is a modeling choice of this package, not a published result.

    References
    ----------
    Derivation: A constructed policy scenario sums service times of bytes ahead of a read; priority
    bypass retains only one non-preemptible transaction.

    Examples
    --------
    >>> result = calc_axi_fifo_contention(tile_bytes=64, camera_bytes=32, telemetry_bytes=16,
    ...     safety_read_bytes=16, transaction_bytes=16, bandwidth=ureg.Quantity("1 GB/s"),
    ...     bank_switches=0, bank_switch_time=0 * ureg.nanosecond, compute_time=0 * ureg.nanosecond)
    >>> bool(result["total_fifo"] >= result["total_priority_bypass"])
    True
    """
    for name, count in (
        ("tile_bytes", tile_bytes),
        ("camera_bytes", camera_bytes),
        ("telemetry_bytes", telemetry_bytes),
        ("safety_read_bytes", safety_read_bytes),
        ("transaction_bytes", transaction_bytes),
    ):
        if not isinstance(count, int) or count <= 0:
            raise ValueError(f"{name} must be a positive integer")
    if any(count % transaction_bytes for count in (tile_bytes, camera_bytes, telemetry_bytes, safety_read_bytes)):
        raise ValueError("all transfers must align to transaction_bytes")
    if not isinstance(bank_switches, int) or bank_switches < 0:
        raise ValueError("bank_switches must be a nonnegative integer")
    validate_positive(bandwidth, "bandwidth")
    validate_nonnegative(bank_switch_time, "bank_switch_time")
    validate_nonnegative(compute_time, "compute_time")

    byte_rate = bandwidth.to(ureg.byte / ureg.second)
    switch_time = bank_switch_time.to(ureg.second)
    compute = compute_time.to(ureg.second)
    fifo_bytes = tile_bytes + camera_bytes + telemetry_bytes
    queue_fifo = fifo_bytes * ureg.byte / byte_rate + bank_switches * switch_time
    queue_bypass = transaction_bytes * ureg.byte / byte_rate
    own_read = safety_read_bytes * ureg.byte / byte_rate
    return {
        "queued_transactions": fifo_bytes // transaction_bytes,
        "tile_transactions": tile_bytes // transaction_bytes,
        "queue_fifo": queue_fifo.to(ureg.microsecond),
        "queue_priority_bypass": queue_bypass.to(ureg.microsecond),
        "own_read": own_read.to(ureg.microsecond),
        "total_fifo": (compute + queue_fifo + own_read).to(ureg.microsecond),
        "total_priority_bypass": (compute + queue_bypass + own_read).to(ureg.microsecond),
    }


def calc_delay_phase_margin_ceiling(phase_margin, crossover):
    """Convert nominal phase margin into an ideal pure-delay ceiling.

    At the frequency where the loop gain has unit magnitude, the phase margin tells how much further
    the feedback signal can lag. A faster oscillation uses up the same angle in less time.

    Parameters
    ----------
    phase_margin : Quantity
        Positive phase margin in angle units, converted to radians.
    crossover : Quantity
        Positive angular gain-crossover frequency in radians per second.

    Returns
    -------
    Quantity
        Delay ceiling in milliseconds.

    Notes
    -----
    Equation:
        phase lost = omega_c tau  =>  tau_max = PM / omega_c

    A pure delay leaves the gain unchanged and removes phase in proportion to
    frequency, so at the gain crossover omega_c it spends the nominal margin
    PM (radians) at tau_max.

    Check each gain crossover. Another may exhaust its margin at a shorter delay.

    Assumptions: A pure delay preserves gain. The crossover and margin describe the nominal loop.

    Excludes: Robustness to plant uncertainty and certification of closed-loop safety.

    References
    ----------
    Derivation: At crossover, exp(-s tau) consumes angular_crossover times tau radians of phase.

    Franklin, Powell, and Emami-Naeini, Feedback Control of Dynamic
    Systems, 8th ed. (2019), Sec. 6.4 (time delay); the delay margin.

    Examples
    --------
    >>> delay = calc_delay_phase_margin_ceiling(1 * ureg.radian, 2 * ureg.radian / ureg.second)
    >>> bool(delay * 2 == 1 * ureg.second)
    True
    """
    require_dimensionality(crossover, ureg.radian / ureg.second, "crossover", match_root_units=True)
    validate_positive(crossover, "crossover")
    pm = phase_margin.to(ureg.radian).magnitude
    if pm <= 0:
        raise ValueError("phase_margin must be positive")
    wc = crossover.to(ureg.radian / ureg.second).magnitude
    return (pm / wc * ureg.second).to(ureg.millisecond)
