"""How long a machine waits to detect a person or reach a remote assistant.

Start with DetectionShortfallModel to see how a delay uses up braking distance.
SupervisorQueueModel estimates a different delay, the time a request spends behind other
machines. The queue ends when help begins. Neither solver assumes that the machine waits
for an assistant before braking.
"""

from __future__ import annotations

from typing import Optional, Sequence

from ..results import DetectionShortfallResult, DetectionShortfallRow, SupervisorQueueResult
from ...core._validation import validate_nonnegative, validate_positive
from ...core.types import Quantity
from ...physics.serving import calc_mg1_wait_ratio, calc_queue_latency_mmc
from ...physics.statistics import calc_consecutive_detection_frames
from .base import ForwardModel


class DetectionShortfallModel(ForwardModel):
    """Braking distance lost and impact energy when detection takes more frames.

    **The question.** A machine stops exactly at the person at the reference detection rate.
    How much speed does it still have at that point for a group it detects less often?

    **The method.** Multiply the chance of a miss across independent frames until the chance
    of missing every frame falls to the target or below. Each extra frame costs a frame
    period at full speed. Over that distance the brakes would have removed energy equal to
    braking force times distance. That energy remains at impact, up to the energy the
    machine started with.

    **A worked case.** With a 1% limit on missing every frame, 90% detection per frame takes
    2 frames and 50% takes 7. At 100 ms per frame and 2 m/s, the machine loses 1 m of
    braking distance. With a mass of 10 kg and deceleration of 1 m/s², it reaches the person
    with 10 J.

    **When to doubt it.** An obstruction can hide the person across successive frames.
    Independent trials then give too much credit for each new frame. The frame count sets a
    probability bound, not a predicted time of first detection.
    """
    requires = ("speed", "frame_period", "deceleration", "mass")
    produces = DetectionShortfallResult

    def solve(self, speed: Quantity, frame_period: Quantity, deceleration: Quantity, mass: Quantity,
              all_miss_probability: float, reference: float, groups: Sequence[float],
              delay: Optional[Quantity] = None) -> DetectionShortfallResult:
        """Translate a detection-probability gap into braking distance and energy.

        Parameters
        ----------
        speed : Quantity
            Positive initial approach speed, in meters per second.
        frame_period : Quantity
            Positive interval between detector frames, in seconds.
        deceleration : Quantity
            Positive constant braking-deceleration magnitude, in meters per second squared.
        mass : Quantity
            Positive moving mass, in kilograms.
        all_miss_probability : float
            Desired probability of missing every frame, between zero and one.
        reference : float
            Reference per-frame detection probability, between zero and one.
        groups : sequence of float
            Per-frame detection probabilities in the open interval (0, 1) and no
            greater than reference. Higher-than-reference detection is outside
            the late-stop model.
        delay : Quantity, optional
            Nonnegative extra reaction delay, in seconds. If omitted, reference
            brake-onset and absolute stopping distances are not calculated.

        Returns
        -------
        DetectionShortfallResult
            Per-group frame counts, extra time in ms, lost distance in meters,
            impact speed in m/s, and impact energy in joules. within_braking flags
            whether all lost distances are below the reference braking travel.

        See Also
        --------
        mlsysim.physics.statistics.calc_consecutive_detection_frames : Independent miss-trial count.

        Notes
        -----
        Equation: N = ceil(log(all_miss_probability) / log(1 - p));
            lost_distance = speed * frame_period * (N - N_reference).
            While lost_distance < ``speed**2`` / (2 * deceleration), the residual
            impact speed is sqrt(2 * deceleration * lost_distance) and energy is
            mass * deceleration * lost_distance. At or beyond that limit the
            model has no time to brake, so impact speed equals approach speed.
        Assumptions: independent equal-probability frame trials, a stop sized to
            reach the target at zero speed for the reference group, and constant
            deceleration after detection. Counts bound all misses, not consecutive
            successful detections.
        Excludes: correlated frames, obstacle motion, actuator saturation, collision
            mechanics, and validation of a detector's group-specific probabilities.

        References
        ----------
        Derivation: multiply independent miss probabilities to solve for frame
            count; delayed braking preserves kinetic energy ``m*a*lost_distance``
            relative to the reference trajectory under constant deceleration.

        Examples
        --------
        A constructed group identical to the reference has no extra lost distance.

        >>> from mlsysim import Q_
        >>> result = DetectionShortfallModel().solve(
        ...     Q_(1, 'm/s'), Q_(0.01, 's'), Q_(1, 'm/s^2'), Q_(10, 'kg'),
        ...     0.01, 0.9, [0.9])
        >>> result.rows[0].distance_lost == Q_(0, 'm')
        True
        """
        validate_positive(speed, "speed")
        validate_positive(frame_period, "frame_period")
        validate_positive(deceleration, "deceleration")
        validate_positive(mass, "mass")
        if delay is not None:
            validate_nonnegative(delay, "delay")
        n_ref = calc_consecutive_detection_frames(reference, all_miss_probability)
        braking = (speed**2 / (2 * deceleration)).to("m")
        rows = []
        for p in groups:
            if p > reference:
                raise ValueError("Group detection probability cannot exceed the reference.")
            n = calc_consecutive_detection_frames(p, all_miss_probability)
            dn = n - n_ref
            lost = (speed * frame_period * dn).to("m")
            # Once the entire braking distance is lost, impact occurs at approach speed.
            unbraked = min(lost, braking)
            rows.append(DetectionShortfallRow(
                per_frame_detection=p, frames=n, extra_frames=dn,
                extra_time=(frame_period * dn).to("ms"), distance_lost=lost,
                impact_speed=((2 * deceleration * unbraked) ** 0.5).to("m/s"),
                impact_energy=(mass * deceleration * unbraked).to("J")))
        onset = stop = None
        if delay is not None:
            onset = (speed * (n_ref * frame_period + delay)).to("m")
            stop = (onset + braking).to("m")
        return DetectionShortfallResult(
            frame_period=frame_period.to("ms"), reference_frames=n_ref, braking_travel=braking,
            reference_brake_onset=onset, reference_stop=stop, rows=rows,
            within_braking=all(r.distance_lost < braking for r in rows))


class SupervisorQueueModel(ForwardModel):
    """How long machines wait for a shared assistant to start helping.

    **The question.** How long does a request wait before the assistant picks it up?

    **The tension.** A larger fleet keeps the assistant busy. It also leaves less time to
    clear the line after requests arrive together. Multiply the fleet request rate by the
    mean handling time to get the busy fraction. The mean wait is the handling time times
    the ratio of busy time to idle time.

    **A worked case.** Each of 48 machines asks for help once per hour on average. With a
    mean handling time of 1 minute, the assistant is 80% busy. The mean wait is 4 minutes,
    but the 99th percentile is 21.9 minutes. Both waits end before handling begins.

    The model assumes independent arrivals and exponentially distributed handling times. A
    site outage can bring requests from many machines at once and make the line much longer.
    """
    requires = ("request_rate", "service_time", "machines")
    produces = SupervisorQueueResult

    def solve(self, request_rate: Quantity, service_time: Quantity, machines: int) -> SupervisorQueueResult:
        """Estimate a remote assistant's stationary request queue.

        Parameters
        ----------
        request_rate : Quantity
            Positive mean requests per machine per unit time, convertible to 1/hour.
        service_time : Quantity
            Positive mean time the assistant holds one request, in seconds.
        machines : int
            Positive number of independently requesting machines.

        Returns
        -------
        SupervisorQueueResult
            Fleet arrival rate in 1/hour, utilization as a fraction, mean and
            99th-percentile queue waits in seconds, and busy minutes per hour.

        Raises
        ------
        ValueError
            If fleet utilization is not between zero and one.

        See Also
        --------
        mlsysim.physics.serving.calc_mg1_wait_ratio : Mean queue-wait ratio.
        mlsysim.physics.serving.calc_queue_latency_mmc : Erlang-C queue tail.

        Notes
        -----
        Equation: lambda = machines * request_rate; rho = lambda * service_time;
            mean_wait = rho * service_time / (1 - rho). Only the fraction rho waits. Among those
            requests, the wait is exponential with mean service_time / (1 - rho). For percentile
            fraction p at or below the idle fraction, the wait is zero. Otherwise the wait is
            that conditional mean times ``ln(rho / (1 - p))``.
        Assumptions: independent Poisson arrivals, exponentially distributed service,
            one always-available assistant, and stationary utilization below one.
        Excludes: shifts, priority queues, correlated incidents, abandonment,
            travel time, and any guarantee on an individual intervention deadline.

        References
        ----------
        Derivation: superpose independent Poisson request streams, then apply the
            single-server M/M/1 specialization of the linked queueing functions.

        Examples
        --------
        A constructed low-load fleet yields positive finite waiting times.

        >>> from mlsysim import Q_
        >>> result = SupervisorQueueModel().solve(Q_(1, '1/hour'), Q_(1, 'minute'), 10)
        >>> 0 < result.utilization < 1 and result.mean_wait > Q_(0, 's')
        True
        """
        lam = (machines * request_rate).to("1/hour")
        rho = (lam * service_time).to("").magnitude
        if not 0.0 < rho < 1.0:
            raise ValueError(f"utilization must be in (0, 1), got {rho}")
        wait = (calc_mg1_wait_ratio(rho, 1.0) * service_time).to("s")
        _, _, p99 = calc_queue_latency_mmc(lam.to("1/s").magnitude, (1 / service_time).to("1/s").magnitude, 1)
        return SupervisorQueueResult(
            machines=machines, arrival_rate=lam, utilization=rho, mean_wait=wait, p99_wait=p99.to("s"),
            busy_per_hour=(lam * service_time).to("minute/hour"))
