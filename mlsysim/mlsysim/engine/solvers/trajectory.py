"""How much time and space a robot needs to change plans or stop.

A controller follows a short sequence of commands while the planner prepares the next one. The
old commands keep moving the machine during that wait. Even after the controller decides to
stop, the brakes take time to build force.

Start with JerkLimitedStopModel. It separates the distance traveled while waiting from the
distance traveled while braking. TrajectoryDeadlinesModel puts that stop on the same clock as
the next plan.

- ChunkReplacementModel and HandoffExposureModel connect the cost of one replacement to
  overlapping requests and missed deadlines across a mission.
- StaleAnchorModel and SeamBridgeModel describe what happens when the plans disagree about
  position or velocity.
- TwoLinkJointRateModel and ShoulderSwingModel check what the arm asks of its motors.
- DynamicWindowModel gives a simple braking test. SpillLimitedStopModel and BrakingBlendModel
  explore limits from the payload and the controller.
"""

from __future__ import annotations

import math
from typing import Optional

import numpy as np

from ..results import (
    BrakingBlendResult,
    ChunkReplacementResult,
    DynamicWindowResult,
    HandoffExposureResult,
    JerkLimitedStopResult,
    SeamBridgeResult,
    ShoulderSwingResult,
    SpillLimitedStopResult,
    StaleAnchorResult,
    TrajectoryDeadlinesResult,
    TwoLinkJointRateResult,
)
from ...core.types import Quantity
from ...core.units import ureg
from ...physics.agents import calc_unchecked_success
from ...physics.robotics.actuation import calc_quasistatic_spill_acceleration, calc_seam_acceleration_torque_jump
from ...physics.robotics.actuation import calc_smoothstep_blend_window
from ...physics.robotics.kinematics import _two_link_spectrum, calc_dls_joint_rate
from ...physics.robotics.stopping import (
    calc_c2_stop_suffix,
    calc_scurve_max_permitted_velocity,
    calc_scurve_rest_to_rest_time,
    calc_scurve_stop_distance,
    calc_scurve_stop_time,
    calc_blend_reserve_use,
    calc_smoothstep_braking_blend,
)
from .base import ForwardModel
from mlsysim.core._rounding import at_most, ceil_count

_MS = ureg.millisecond
_MM = ureg.millimeter
_RAD_S = ureg.radian / ureg.second
_RAD_S2 = ureg.radian / ureg.second ** 2
_RAD_S3 = ureg.radian / ureg.second ** 3
_NM = ureg.newton * ureg.meter
_KGM2 = ureg.kilogram * ureg.meter ** 2


def _ratio(a, b) -> float:
    return float((a / b).to("").magnitude)


class TwoLinkJointRateModel(ForwardModel):
    """Joint speeds needed to move a two-link arm in its weakest direction.

    **The question.** Can the tool keep its requested speed as the elbow straightens?

    **The tension.** Near full extension, turning either joint mostly sweeps the tool sideways. A
    small outward speed can require very fast joints. Damping limits that demand by giving up some
    tool speed.

    **The method.** The Jacobian maps joint rates to tool velocity. Its smallest singular value
    tells how much speed a unit of joint motion buys in the weakest direction. Divide the
    requested speed by that value to get the combined joint rate. The limit applies to each motor,
    so the solver checks the larger component for both the exact and damped motions.

    This is an instantaneous calculation at a bent elbow. At full extension the exact outward
    motion is impossible. Even away from that pose the motors may lack torque to reach the
    requested rates.
    """

    requires = ("upper_arm", "forearm", "elbow_angle", "tool_speed", "joint_speed_limit", "damping")
    produces = TwoLinkJointRateResult

    def solve(self, upper_arm: Quantity, forearm: Quantity, elbow_angle: Quantity, tool_speed: Quantity,
              joint_speed_limit: Quantity, damping: Quantity) -> TwoLinkJointRateResult:
        """Compare exact and damped joint rates in the weakest tool direction.

        Parameters
        ----------
        upper_arm : Quantity
            Positive upper-link length, convertible to meters.
        forearm : Quantity
            Positive lower-link length, convertible to meters.
        elbow_angle : Quantity
            Elbow configuration, convertible to radians; avoid a singular pose when
            calculating the exact rate.
        tool_speed : Quantity
            Nonnegative tool-speed magnitude in meters per second along the weakest singular
            direction.
        joint_speed_limit : Quantity
            Positive allowed joint rate in radians per second.
        damping : Quantity
            Positive damped-least-squares coefficient, in meters under the Jacobian convention.

        Returns
        -------
        TwoLinkJointRateResult
            Jacobian singular values in meters, joint rates in rad/s, realized motion fraction,
            and rate-limit flags comparing the largest joint component with the
            common per-joint limit. The reported norm/sqrt(2) remains a lower
            bound on that component. These flags do not certify reachability of an
            arbitrary trajectory.

        See Also
        --------
        mlsysim.physics.robotics.kinematics.calc_two_link_singular_values : Compute the two-link
            Jacobian singular values.
        mlsysim.physics.robotics.kinematics.calc_dls_joint_rate : Apply the scalar damped
            inverse along a singular direction.

        Notes
        -----
        Equation: For the smaller Jacobian singular value sigma, the exact joint-rate norm is
        v/sigma; at least one of two components is at least that norm/sqrt(2). The damped rate
        is ``v*sigma/(sigma**2 + damping**2)``.

        Assumptions: A rigid planar two-link arm; motion lies in its weakest singular direction.
        Damping stays constant and positive.

        Excludes: Joint acceleration, torque, obstacles, tracking dynamics, and other
        tool-motion directions.

        References
        ----------
        Derivation: The singular-value decomposition reduces inverse kinematics along one
        direction to scalar division. Adding a squared-rate penalty replaces 1/sigma with
        ``sigma/(sigma**2 + damping**2)``.

        Examples
        --------
        >>> from mlsysim.solvers import TwoLinkJointRateModel
        >>> from mlsysim import Q_
        >>> result = TwoLinkJointRateModel().solve(
        ...     upper_arm=Q_('0.5 m'),
        ...     forearm=Q_('0.5 m'),
        ...     elbow_angle=Q_('90 deg'),
        ...     tool_speed=Q_('0.1 m/s'),
        ...     joint_speed_limit=Q_('2 rad/s'),
        ...     damping=Q_('0.05 m'),
        ... )
        >>> 0 < result.realized_fraction < 1
        True
        """
        s_max, s_min, component = _two_link_spectrum(upper_arm, forearm, elbow_angle)
        norm = (tool_speed / s_min).to(1 / ureg.second).magnitude * _RAD_S
        # Equal rates give the smallest possible maximum. Test the actual split below.
        one = norm / math.sqrt(2)
        damped, realized = calc_dls_joint_rate(tool_speed, s_min, damping)
        # The damped rate peaks when the singular value equals the damping.
        ceiling = (tool_speed / (2 * damping)).to(1 / ureg.second).magnitude * _RAD_S
        return TwoLinkJointRateResult(
            reach=(upper_arm + forearm).to(ureg.meter), sigma_max=s_max, sigma_min=s_min,
            joint_rate_norm=norm, joint_rate_one_joint=one, exceeds_joint_limit=not at_most(component * norm, joint_speed_limit),
            damped_joint_rate=damped.to(_RAD_S), realized_fraction=realized, damped_ceiling=ceiling,
            damped_exceeds_joint_limit=not at_most(component * damped, joint_speed_limit),
        )


class HandoffExposureModel(ForwardModel):
    """The chance of an on-time mission and the deadline budget for each handoff.

    **The question.** How rarely can a replacement plan arrive late if the whole mission must stay
    on schedule?

    Multiply mission duration by the replanning rate and round to the nearest handoff. For
    independent arrivals, multiply the chances of being on time across all handoffs. To budget for
    misses even when they cluster, use the union bound. The chance of any miss cannot exceed the
    sum of the individual miss probabilities.

    **A worked case.** At 2 Hz for 10 s there are 20 handoffs. With independent misses at
    probability 0.01 each, the chance that all arrive on time is 0.818. To keep the chance of any
    miss at or below 0.1, equal shares allow 0.005 per handoff. That calls for the 0.995 quantile
    of latency.

    A shared overload can make deadlines fail together. The budget still applies, but the product
    estimate then loses its justification.
    """

    requires = ("mission_time", "replan_rate", "late_probability", "mission_budget")
    produces = HandoffExposureResult

    def solve(self, mission_time: Quantity, replan_rate: Quantity, late_probability: float,
              mission_budget: float) -> HandoffExposureResult:
        """Translate repeated deadline misses into a mission exposure budget.

        Parameters
        ----------
        mission_time : Quantity
            Positive mission duration, convertible to seconds.
        replan_rate : Quantity
            Positive handoff frequency in hertz; duration times rate must round to at least one
            handoff.
        late_probability : float
            Per-handoff miss probability in (0, 1]; positive because reciprocal and logarithm
            are reported.
        mission_budget : float
            Positive mission-level miss-probability budget, normally at most one.

        Returns
        -------
        HandoffExposureResult
            Handoff count, expected misses, dimensionless independent all-on-time probability,
            and the union-bound per-handoff budget and quantile.

        See Also
        --------
        mlsysim.physics.agents.calc_unchecked_success : Multiply independent per-event success
            probabilities.

        Notes
        -----
        Equation: K = round(mission_time * replan_rate), expected_late = ``K*p``, all_on_time =
        ``(1-p)**K``, and per_handoff_budget = mission_budget/K.

        Assumptions: The all-on-time expression assumes independent identical miss
        probabilities. The budget allocation uses a union bound and does not require
        independence.

        Excludes: Correlated-tail estimation, empirical deadline distributions, recovery, and a
        mission safety guarantee.

        References
        ----------
        Derivation: Linearity of expectation gives ``K*p``. Multiplying independent on-time
        probabilities gives ``(1-p)**K``; summing event probabilities bounds any miss by ``K*p``.

        Examples
        --------
        >>> from mlsysim.solvers import HandoffExposureModel
        >>> from mlsysim import Q_
        >>> result = HandoffExposureModel().solve(Q_('10 s'), Q_('2 Hz'), 0.01, 0.1)
        >>> result.handoffs == 20 and result.design_quantile > 0.9
        True
        """
        k = round((mission_time * replan_rate).to("").magnitude)
        budget = mission_budget / k
        depth = late_probability / budget
        return HandoffExposureResult(
            handoffs=k, expected_late=k * late_probability,
            all_on_time=calc_unchecked_success(1 - late_probability, k),
            per_handoff_budget=budget, design_quantile=1 - budget, depth_ratio=depth,
            orders_deeper=math.log10(depth), handoffs_per_expected_late=1 / late_probability,
        )


class ChunkReplacementModel(ForwardModel):
    """Time to replace a plan, requests in flight, and time beyond the old plan's lease.

    **The question.** Can the controller accept a new plan before its authority to use the old one
    expires?

    Start the clock at observation, then add the time from dispatch to acceptance. Inference and
    validation already occupy part of that second interval. Subtract them to see what remains for
    other work. The interference delay is compared with inference separately.

    A new request can start before the last one finishes. Divide total latency by the renewal
    period and round up to count overlapping requests. This assumes regular starts and enough
    capacity to sustain them. A growing queue breaks that assumption.
    """

    requires = ("observation_age", "dispatch_to_admission", "renewal_period")
    produces = ChunkReplacementResult

    def solve(self, observation_age: Quantity, dispatch_to_admission: Quantity, inference: Quantity,
              validation: Quantity, renewal_period: Quantity, lease: Quantity,
              interference_tail: Quantity) -> ChunkReplacementResult:
        """Account for replacement latency and concurrent renewal requests.

        Parameters
        ----------
        observation_age : Quantity
            Nonnegative age of evidence at dispatch, in time units.
        dispatch_to_admission : Quantity
            Nonnegative total allocation from dispatch to admission, in time units.
        inference : Quantity
            Positive inference duration within the dispatch allocation; used as a comparison
            denominator.
        validation : Quantity
            Nonnegative validation duration within the dispatch allocation.
        renewal_period : Quantity
            Positive interval between replacement requests.
        lease : Quantity
            Nonnegative duration for which an admitted chunk remains authorized.
        interference_tail : Quantity
            Nonnegative interference-tail duration to compare with inference.

        Returns
        -------
        ChunkReplacementResult
            Times in milliseconds, latency ratios and concurrent requests rounded up. Negative
            ``other_stages`` means inference and validation exceed the dispatch allocation.
            Negative ``latency_beyond_lease`` means time remains on the lease if both clocks start
            together.

        Notes
        -----
        Equation: L = observation_age + dispatch_to_admission; requests_in_flight =
        ceil(L/renewal_period). Other stages equal the allocation minus inference and
        validation.

        Assumptions: Requests arrive periodically and experience the stated constant
        capture-to-admission latency.

        Excludes: Queue dynamics, probabilistic interference, admission rejection, and
        validation of the supplied timing allocation.

        References
        ----------
        Derivation: Add serial stage durations; during a latency interval L, a periodic
        requester can have ceil(L/T) requests outstanding.

        Examples
        --------
        >>> from mlsysim.solvers import ChunkReplacementModel
        >>> from mlsysim import Q_
        >>> result = ChunkReplacementModel().solve(
        ...     observation_age=Q_('5 ms'),
        ...     dispatch_to_admission=Q_('15 ms'),
        ...     inference=Q_('10 ms'),
        ...     validation=Q_('2 ms'),
        ...     renewal_period=Q_('10 ms'),
        ...     lease=Q_('30 ms'),
        ...     interference_tail=Q_('3 ms'),
        ... )
        >>> result.requests_in_flight
        2
        """
        latency = (observation_age + dispatch_to_admission).to(_MS)
        over = _ratio(latency, renewal_period)
        return ChunkReplacementResult(
            latency=latency, other_stages=(dispatch_to_admission - inference - validation).to(_MS),
            latency_over_renewal=over, requests_in_flight=ceil_count(over),
            latency_beyond_lease=(latency - lease).to(_MS),
            tail_over_inference=_ratio(interference_tail, inference),
        )


class JerkLimitedStopModel(ForwardModel):
    """Stopping distance after a delay and the fastest entry speed that fits the available space.

    **The question.** How much farther does the robot travel when the brakes cannot reach full
    force immediately?

    **The method.** The robot coasts during the delay. Jerk limits how fast acceleration can
    change, so braking ramps up and then down. At high speed the robot holds peak deceleration
    between ramps. At low speed it must start easing off before it reaches that peak. The solver
    compares this S-curve with immediate full braking and a smooth polynomial stop.

    **A worked case.** At 1 m/s a delay of 100 ms costs 100 mm. Immediate braking at 2 m/s² would
    take 250 mm after the delay. A jerk limit of 10 m/s³ stretches the braking distance to 350 mm.
    The robot needs 450 mm before adding any clearance margins.

    **Changing speed.** Without a jerk input the solver uses the peak jerk of the polynomial stop
    at the reference speed, which defaults to entry speed. It keeps that jerk limit while finding
    the speed ceiling. If traction falls along the path, the assumed deceleration may be
    unavailable.
    """

    requires = ("speed", "deceleration")
    produces = JerkLimitedStopResult

    def solve(self, speed: Quantity, deceleration: Quantity, jerk: Optional[Quantity] = None,
              jerk_reference_speed: Optional[Quantity] = None, delay: Optional[Quantity] = None,
              clear_distance: Optional[Quantity] = None, loc_margin: Optional[Quantity] = None,
              physical_margin: Optional[Quantity] = None) -> JerkLimitedStopResult:
        """Compare a delayed S-curve stop with constant and polynomial braking.

        Parameters
        ----------
        speed : Quantity
            Positive initial speed, in meters per second.
        deceleration : Quantity
            Positive magnitude of maximum braking acceleration, in meters per second squared.
        jerk : Quantity, optional
            Positive jerk bound in meters per second cubed; None derives it from the C2
            polynomial reference stop.
        jerk_reference_speed : Quantity, optional
            Positive speed used only to derive omitted jerk; None uses speed.
        delay : Quantity, optional
            Nonnegative pre-brake duration; None means zero.
        clear_distance : Quantity, optional
            Available travel distance; None omits fit and speed-ceiling calculations.
        loc_margin : Quantity, optional
            Nonnegative localization-distance allowance; None means zero.
        physical_margin : Quantity, optional
            Nonnegative protective distance; None means zero.

        Returns
        -------
        JerkLimitedStopResult
            Braking distances in millimeters, times in milliseconds, jerk and acceleration
            bounds, and optional spare distance, fit flag and speed ceiling. Fit refers only to
            the supplied deterministic budget.

        See Also
        --------
        mlsysim.physics.robotics.stopping.calc_scurve_stop_distance : Integrate the bounded-jerk
            stopping profile.
        mlsysim.physics.robotics.stopping.calc_c2_stop_suffix : Construct the reference
            polynomial stopping profile.

        Notes
        -----
        Equation: Required distance is ``speed*delay`` + S_curve_distance(speed, deceleration, jerk)
        + margins. A constant braking interval appears only above ``deceleration**2/jerk``.

        Assumptions: One-dimensional braking with a constant positive deceleration and jerk limit,
        zero initial acceleration, and constant speed during delay.

        Excludes: Slope, slip, changing traction, sensing distributions, actuator faults, and
        safety certification.

        References
        ----------
        Derivation: At jerk j each ramp takes a/j to reach or leave the deceleration limit a. The
        combined area of the triangular ramps removes speed ``a**2/j``. Below that speed the ramps
        shorten. Above it the brakes hold the limit between ramps. Symmetry makes the mean braking
        speed half the entry speed. Multiply by braking time and add delay travel and margins.

        Examples
        --------
        >>> from mlsysim.solvers import JerkLimitedStopModel
        >>> from mlsysim import Q_
        >>> result = JerkLimitedStopModel().solve(
        ...     speed=Q_('1 m/s'),
        ...     deceleration=Q_('2 m/s^2'),
        ...     jerk=Q_('4 m/s^3'),
        ...     clear_distance=Q_('2 m'),
        ... )
        >>> result.fits and result.scurve_travel > result.braking_travel
        True
        """
        m = ureg.meter
        v_ref = speed if jerk_reference_speed is None else jerk_reference_speed
        j = calc_c2_stop_suffix(v_ref, deceleration)["peak_jerk"] if jerk is None else jerk
        j = j.to(m / ureg.second ** 3)
        a = deceleration.to(m / ureg.second ** 2)
        tau = 0 * _MS if delay is None else delay.to(_MS)
        plateau = (a ** 2 / j).to(m / ureg.second)
        braking = (speed ** 2 / (2 * a)).to(_MM)
        stop = calc_scurve_stop_distance(speed, a, j).to(_MM)
        t_stop = calc_scurve_stop_time(speed, a, j).to(_MS)
        poly = calc_c2_stop_suffix(speed, a)
        delay_travel = (speed * tau).to(_MM)
        loc = 0 * m if loc_margin is None else loc_margin
        margin = 0 * m if physical_margin is None else physical_margin
        overhead = (loc + margin).to(_MM)
        required = (delay_travel + stop + overhead).to(_MM)
        # Above the plateau speed, the ramps add v*a/(2*j) to v**2/(2*a).
        increment = (stop - braking).to(_MM)
        out = dict(
            speed=speed, deceleration=a, jerk=j, jerk_plateau_speed=plateau,
            reaches_deceleration_bound=at_most(plateau, speed),
            braking_travel=braking, braking_time=(speed / a).to(_MS),
            jerk_ramp_travel=increment, ramp_time=min((a / j).to(_MS), t_stop / 2),
            ramp_delay=(increment / speed).to(_MS),
            scurve_travel=stop, stop_time=t_stop,
            polynomial_distance=poly["distance"].to(_MM), polynomial_time=poly["duration"].to(_MS),
            delay=tau, delay_travel=delay_travel, stop_distance=(delay_travel + stop).to(_MM), overhead=overhead,
            constant_required=(delay_travel + braking + overhead).to(_MM), required_distance=required,
            polynomial_required=(delay_travel + poly["distance"] + overhead).to(_MM),
            rest_time=(tau + t_stop).to(_MS), delay_share_of_stop=_ratio(delay_travel, stop),
        )
        if clear_distance is not None:
            spare = (clear_distance - required).to(_MM)
            out.update(clear_distance=clear_distance, spare=spare, spare_time=(spare / speed).to(_MS),
                       fits=at_most(required, clear_distance),
                       speed_ceiling=calc_scurve_max_permitted_velocity(
                           clear_distance, tau, a, j, loc, margin).to(m / ureg.second))
        return JerkLimitedStopResult(**out)


class SpillLimitedStopModel(ForwardModel):
    """The braking limit and stopping distance for an open container of liquid.

    **The question.** How fast can a robot carry a cup if it must stop without spilling?

    Braking tilts the surface. The rise at the wall grows with cup radius and deceleration. Set
    that rise equal to the space below the rim to find the spill limit. Gentler braking leaves the
    liquid below the rim but takes more room.

    The solver uses the spill limit directly and derives a new jerk limit from the polynomial
    stop. It uses the supplied free jerk only for a comparison. Check the brakes separately if
    they cannot provide the spill limit. A sudden change of acceleration can also send a wave over
    the rim before the surface settles.
    """

    requires = ("speed", "free_deceleration", "free_jerk", "delay", "clear_distance", "inner_radius", "freeboard")
    produces = SpillLimitedStopResult

    def solve(self, speed: Quantity, free_deceleration: Quantity, free_jerk: Quantity, delay: Quantity,
              clear_distance: Quantity, inner_radius: Quantity, freeboard: Quantity) -> SpillLimitedStopResult:
        """Compute a stopping budget under a quasistatic spill constraint.

        Parameters
        ----------
        speed : Quantity
            Positive carrying speed in meters per second.
        free_deceleration : Quantity
            Positive unconstrained braking deceleration in meters per second squared.
        free_jerk : Quantity
            Positive reference jerk bound in meters per second cubed, used for the reused-jerk
            comparison.
        delay : Quantity
            Nonnegative pre-brake delay.
        clear_distance : Quantity
            Positive available travel distance.
        inner_radius : Quantity
            Positive horizontal radius of the open container.
        freeboard : Quantity
            Positive vertical liquid-to-rim clearance.

        Returns
        -------
        SpillLimitedStopResult
            Spill-limited deceleration, predicted liquid rise in millimeters, nested
            jerk-limited stop, distance overrun and admissible carrying speed. The spill flag is a
            quasistatic comparison.

        See Also
        --------
        mlsysim.physics.robotics.actuation.calc_quasistatic_spill_acceleration : Convert
            container freeboard into an acceleration bound.
        JerkLimitedStopModel.solve : Compose delay, braking travel, and explicit distance
            allowances.

        Notes
        -----
        Equation: Allowed deceleration is ``g*freeboard/inner_radius``; rise under unconstrained
        braking is ``inner_radius*free_deceleration/g``. The constrained stop derives jerk from
        the spill limit and the supplied speed. It holds that jerk constant while searching for
        the speed ceiling, so changing the entry speed can change the ceiling.

        Assumptions: A level open container, quasistatic free surface, constant geometry and
        one-dimensional stopping.

        Excludes: Transient sloshing, surface tension, container tilt, active stabilization, and
        a guarantee against spilling.

        References
        ----------
        Derivation: In the accelerating frame the free-surface slope is acceleration/g.
        Multiplying the slope by radius gives rim rise and solving the freeboard inequality
        gives the acceleration ceiling.

        Examples
        --------
        >>> from mlsysim.solvers import SpillLimitedStopModel
        >>> from mlsysim import Q_
        >>> result = SpillLimitedStopModel().solve(
        ...     speed=Q_('1 m/s'),
        ...     free_deceleration=Q_('2 m/s^2'),
        ...     free_jerk=Q_('4 m/s^3'),
        ...     delay=Q_('10 ms'),
        ...     clear_distance=Q_('2 m'),
        ...     inner_radius=Q_('0.1 m'),
        ...     freeboard=Q_('0.01 m'),
        ... )
        >>> result.spill_deceleration < Q_('2 m/s^2')
        True
        """
        a_spill = calc_quasistatic_spill_acceleration(inner_radius, freeboard)
        rise = (inner_radius * free_deceleration / (1 * ureg.standard_gravity)).to(_MM)
        model = JerkLimitedStopModel()
        stop = model.solve(speed, a_spill, delay=delay, clear_distance=clear_distance)
        reused = calc_scurve_stop_distance(speed, a_spill, free_jerk).to(_MM)
        return SpillLimitedStopResult(
            spill_deceleration=a_spill, rise_at_free_deceleration=rise,
            spills_at_free_deceleration=not at_most(rise, freeboard), stop=stop,
            reused_jerk_stop_distance=reused, overrun=(-stop.spare).to(_MM),
            carry_speed=stop.speed_ceiling,
        )


class TrajectoryDeadlinesModel(ForwardModel):
    """When a replacement must arrive and how much clearance remains after stopping.

    **The question.** How long can the controller wait for a new plan and still start braking on
    time?

    Work forward from the request to find the preferred admission time. Add the latency target and
    scheduling slack. Then work backward from commitment, the instant braking must begin. Subtract
    the time the machine needs to respond to find the last moment to accept a plan.

    **The cost of waiting.** From the blend deadline to commitment the robot cruises. Subtract
    that travel and the supplied stopping distance from the clear path. An extra wait consumes the
    remaining margin at cruise speed. The solver reports a possible breach without rescheduling
    the stop or checking for moving obstacles.
    """

    requires = (
        "setpoint_period", "horizon", "renewal_period", "request_delay",
        "latency_target", "schedule_slack", "response", "blend", "commit",
        "stop_time", "stop_distance", "speed", "clear_distance", "late_wait",
    )
    produces = TrajectoryDeadlinesResult

    def solve(self, setpoint_period: Quantity, horizon: int, renewal_period: Quantity, request_delay: Quantity,
              latency_target: Quantity, schedule_slack: Quantity, response: Quantity, blend: Quantity,
              commit: Quantity, stop_time: Quantity, stop_distance: Quantity, speed: Quantity,
              clear_distance: Quantity, late_wait: Quantity) -> TrajectoryDeadlinesResult:
        """Place admission, commitment, and rest on a common trajectory timeline.

        Parameters
        ----------
        setpoint_period : Quantity
            Positive duration between successive setpoints.
        horizon : int
            Positive count of setpoints in the nominal chunk.
        renewal_period : Quantity
            Positive replacement-request cadence.
        request_delay : Quantity
            Nonnegative request instant relative to the schedule origin.
        latency_target : Quantity
            Nonnegative request-to-admission design-tail latency allocation.
        schedule_slack : Quantity
            Nonnegative scheduling reserve.
        response : Quantity
            Nonnegative decision-to-brake-onset response duration.
        blend : Quantity
            Blend-completion instant relative to the same schedule origin.
        commit : Quantity
            Stop-commitment instant, normally no earlier than blend.
        stop_time : Quantity
            Nonnegative duration from brake onset to rest.
        stop_distance : Quantity
            Nonnegative travel during the matched stop.
        speed : Quantity
            Nonnegative cruise speed before stop commitment.
        clear_distance : Quantity
            Available travel distance measured at the blend deadline.
        late_wait : Quantity
            Nonnegative extra wait after a missed admission deadline.

        Returns
        -------
        TrajectoryDeadlinesResult
            Deadlines, timing reserves and rest instant in milliseconds; cruise travel, consumed
            distance, remaining margin and late breach in millimeters. Negative margins identify
            budget overruns.

        Notes
        -----
        Equation: Preferred admission = request_delay + latency_target + schedule_slack; cutoff
        = commit-response. Used distance = ``speed*(commit-blend)`` + stop_distance.

        Assumptions: All instants share one origin, cruise speed is constant until commitment,
        and stop_time and stop_distance describe the same stop.

        Excludes: Trajectory generation, stochastic latency estimation, obstacle motion, and
        enforcement of deadline ordering.

        References
        ----------
        Derivation: Subtract the onset response from the commitment instant to obtain the last
        admission instant. Integrate constant cruise speed over commit-blend, then add the
        supplied stop distance.

        Examples
        --------
        >>> from mlsysim.solvers import TrajectoryDeadlinesModel
        >>> from mlsysim import Q_
        >>> result = TrajectoryDeadlinesModel().solve(
        ...     setpoint_period=Q_('1 ms'),
        ...     horizon=100,
        ...     renewal_period=Q_('10 ms'),
        ...     request_delay=Q_('10 ms'),
        ...     latency_target=Q_('20 ms'),
        ...     schedule_slack=Q_('5 ms'),
        ...     response=Q_('5 ms'),
        ...     blend=Q_('10 ms'),
        ...     commit=Q_('50 ms'),
        ...     stop_time=Q_('100 ms'),
        ...     stop_distance=Q_('100 mm'),
        ...     speed=Q_('1 m/s'),
        ...     clear_distance=Q_('200 mm'),
        ...     late_wait=Q_('10 ms'),
        ... )
        >>> result.margin > Q_('0 mm')
        True
        """
        preferred = (request_delay + latency_target + schedule_slack).to(_MS)
        reserve = (schedule_slack + response).to(_MS)
        rest = (commit + stop_time).to(_MS)
        cruise = (speed * (commit - blend)).to(_MM)
        used = (cruise + stop_distance).to(_MM)
        margin = (clear_distance - used).to(_MM)
        late = (speed * late_wait).to(_MM)
        return TrajectoryDeadlinesResult(
            nominal_end=(horizon * setpoint_period).to(_MS), setpoint_rate=(1 / setpoint_period).to(ureg.hertz),
            executed_setpoints=_ratio(renewal_period, setpoint_period),
            request_slack=(request_delay - renewal_period).to(_MS), preferred_admission=preferred,
            reserve=reserve, minimum_onset=(request_delay + latency_target + reserve).to(_MS),
            admission_cutoff=(commit - response).to(_MS), commit_slack=(commit - preferred).to(_MS),
            rest=rest, window_periods=_ratio(rest, setpoint_period), blend_cruise=cruise, used=used,
            margin=margin, late_cruise=late, late_breach=(late - margin).to(_MM),
        )


class SeamBridgeModel(ForwardModel):
    """Motor torque and torque rate for joining plans that disagree on joint velocity.

    **The question.** Can the motor close a velocity gap in a servo tick, or must the controller
    spread the change over a longer bridge?

    A quick correction requires high acceleration. The gears make the rotor appear heavier at the
    joint because they multiply both rotor speed and the torque seen at the output. Multiply that
    reflected inertia by the acceleration to find the torque.

    **The bridge.** A polynomial correction starts at rest relative to the old plan and ends at
    the requested velocity difference. Acceleration vanishes at both ends. Stretching the bridge
    reduces peak torque in inverse proportion to duration and peak torque rate in inverse
    proportion to duration squared.

    The endpoint displacement assumes the average correction speed is half the gap. With zero
    acceleration at both ends, this cancels the fifth-degree term. Position is quartic and
    acceleration follows a parabola. A different position mismatch changes the boundary
    conditions. Optional loaded inertia affects only the separate single-tick comparison.
    """

    requires = (
        "gear_ratio", "rotor_inertia", "rated_torque", "peak_torque",
        "torque_rate_limit", "velocity_gap", "tick", "bridge_duration",
    )
    produces = SeamBridgeResult

    def solve(self, gear_ratio: float, rotor_inertia: Quantity, rated_torque: Quantity, peak_torque: Quantity,
              torque_rate_limit: Quantity, velocity_gap: Quantity, tick: Quantity, bridge_duration: Quantity,
              loaded_inertia: Optional[Quantity] = None) -> SeamBridgeResult:
        """Compare a one-tick velocity correction with a smooth polynomial bridge.

        Parameters
        ----------
        gear_ratio : float
            Rotor speed divided by joint speed. The ratio must be at least one.
        rotor_inertia : Quantity
            Positive rotor inertia in kilogram meters squared.
        rated_torque : Quantity
            Positive continuous torque rating in newton meters.
        peak_torque : Quantity
            Positive peak torque rating used for the one-tick velocity ceiling.
        torque_rate_limit : Quantity
            Positive permitted torque slew in newton meters per second.
        velocity_gap : Quantity
            Positive joint-rate gap in radians per second.
        tick : Quantity
            Positive servo period.
        bridge_duration : Quantity
            Positive duration of the correction.
        loaded_inertia : Quantity, optional
            Optional positive total load-side inertia for an additional one-tick comparison;
            None omits it.

        Returns
        -------
        SeamBridgeResult
            Reflected inertia, torques, torque rates and polynomial coefficients. Both flags
            require values strictly below their limits. ``shortest_bridge`` meets the torque rate
            bound at equality. Check peak torque separately.

        See Also
        --------
        mlsysim.physics.robotics.actuation.calc_seam_acceleration_torque_jump : Convert a joint
            acceleration jump into reflected-inertia torque.

        Notes
        -----
        Equation: J = ``gear_ratio**2*rotor_inertia``; step torque = ``J*velocity_gap/tick``. The
        bridge has ``1.5*J*velocity_gap/T`` in torque and ``6*J*velocity_gap/T**2`` in torque rate.

        Assumptions: Zero correction acceleration at both endpoints, constant reflected inertia and
        a mean correction speed equal to half the velocity gap.

        Excludes: Gravity, friction, elasticity, actuator bandwidth, saturation response, and
        loaded bridge dynamics. Only the step comparison uses loaded_inertia.

        References
        ----------
        Derivation: Solve the three endpoint equations for the cubic, quartic and quintic
        coefficients, differentiate to acceleration and jerk, then multiply by reflected
        inertia.

        Examples
        --------
        >>> from mlsysim.solvers import SeamBridgeModel
        >>> from mlsysim import Q_
        >>> result = SeamBridgeModel().solve(
        ...     gear_ratio=10,
        ...     rotor_inertia=Q_('0.001 kg*m^2'),
        ...     rated_torque=Q_('10 N*m'),
        ...     peak_torque=Q_('20 N*m'),
        ...     torque_rate_limit=Q_('1000 N*m/s'),
        ...     velocity_gap=Q_('0.1 rad/s'),
        ...     tick=Q_('1 ms'),
        ...     bridge_duration=Q_('20 ms'),
        ... )
        >>> result.peak_torque < result.step_torque
        True
        """
        j_refl = (gear_ratio ** 2 * rotor_inertia).to(_KGM2)
        step = calc_seam_acceleration_torque_jump(gear_ratio, rotor_inertia, (velocity_gap / tick).to(_RAD_S2))
        step = step.to(_NM)
        step_rate = (step / tick).to(_NM / ureg.second)
        mean = calc_seam_acceleration_torque_jump(gear_ratio, rotor_inertia,
                                                 (velocity_gap / bridge_duration).to(_RAD_S2)).to(_NM)
        t = bridge_duration.to(ureg.second).magnitude
        dw = velocity_gap.to(_RAD_S).magnitude
        # Rows set final position, velocity and acceleration of the correction.
        # The mean correction speed is half the velocity gap.
        a_mat = np.array([[t ** 3, t ** 4, t ** 5], [3 * t ** 2, 4 * t ** 3, 5 * t ** 4], [6 * t, 12 * t ** 2, 20 * t ** 3]])
        a3, a4, a5 = (float(c) for c in np.linalg.solve(a_mat, np.array([dw * t / 2, dw, 0.0])))
        jm2 = j_refl.magnitude
        # The endpoint jerk is the third derivative at zero, 6 * a3.
        peak_jerk = abs(6 * a3) * _RAD_S3
        rate = (jm2 * abs(6 * a3)) * _NM / ureg.second
        # The parabolic acceleration peaks at 1.5 times its mean.
        peak = 1.5 * mean
        loaded = None
        if loaded_inertia is not None:
            loaded = (loaded_inertia.to(_KGM2).magnitude * dw / tick.to(ureg.second).magnitude) * _NM
        return SeamBridgeResult(
            reflected_inertia=j_refl, step_torque=step, step_torque_rate=step_rate,
            step_over_rate_limit=_ratio(step_rate, torque_rate_limit), step_within_rating=not at_most(rated_torque, step),
            loaded_step_torque=loaded, mean_torque=mean, peak_acceleration=(1.5 * dw / t) * _RAD_S2,
            peak_torque=peak, peak_reduction=_ratio(step, peak), peak_jerk=peak_jerk, torque_rate=rate,
            torque_rate_share=_ratio(rate, torque_rate_limit), within_rate_limit=not at_most(torque_rate_limit, rate),
            coefficients=(a3, a4, a5), position_residual=(dw * t / 2) * ureg.radian,
            shortest_bridge=(math.sqrt(6 * dw * jm2 / torque_rate_limit.to(_NM / ureg.second).magnitude)
                             * ureg.second).to(_MS),
            velocity_ceiling=((peak_torque * tick).to(_NM * ureg.second).magnitude / jm2) * _RAD_S,
        )


class ShoulderSwingModel(ForwardModel):
    """Holding torque and swing time for a shoulder lifting a payload from rest to rest.

    **The question.** How quickly can the shoulder lift a load and bring it back to rest?

    A longer reach increases the torque needed just to hold the load. It also increases the
    inertia the motor must turn. Gravity opposes lifting and helps braking. The solver uses the
    smaller acceleration available in both directions, subject to the joint limit.

    **The cost of reversing torque.** The fastest symmetric profile switches straight from
    acceleration to braking halfway through the swing. A motor with a finite torque rate needs
    time to make that change. Dividing torque rate by inertia gives the jerk limit for a smoother
    swing.

    Both profiles assume horizontal gravity torque and omit link mass. The solver checks both peak
    speeds afterward. If either reaches the speed limit, the reported times do not include a
    cruise segment at that limit.
    """

    requires = (
        "payload", "reach", "torque_limit", "reflected_inertia",
        "swing", "acceleration_limit", "velocity_limit", "torque_rate_limit",
    )
    produces = ShoulderSwingResult

    def solve(self, payload: Quantity, reach: Quantity, torque_limit: Quantity, reflected_inertia: Quantity,
              swing: Quantity, acceleration_limit: Quantity, velocity_limit: Quantity,
              torque_rate_limit: Quantity) -> ShoulderSwingResult:
        """Bound a loaded shoulder swing using torque and torque-rate limits.

        Parameters
        ----------
        payload : Quantity
            Nonnegative point-payload mass, convertible to kilograms.
        reach : Quantity
            Positive payload lever arm, convertible to meters.
        torque_limit : Quantity
            Positive torque ceiling that must exceed horizontal gravity torque for lifting.
        reflected_inertia : Quantity
            Positive reflected rotor inertia, in kilogram meters squared.
        swing : Quantity
            Positive rest-to-rest angular displacement in radians.
        acceleration_limit : Quantity
            Positive kinematic joint acceleration ceiling in rad/s squared.
        velocity_limit : Quantity
            Positive joint speed rating; checked after computing the unconstrained profile.
        torque_rate_limit : Quantity
            Positive torque slew bound, in newton meters per second.

        Returns
        -------
        ShoulderSwingResult
            Holding torque, effective inertia, lift/brake acceleration, bang-bang and
            jerk-limited durations in milliseconds, peak rates and a velocity-rating flag. The
            velocity limit is checked, not used to replan the profile.

        See Also
        --------
        mlsysim.physics.robotics.stopping.calc_scurve_rest_to_rest_time : Integrate a symmetric
            bounded-jerk move without cruise.

        Notes
        -----
        Equation: J = ``payload*reach**2`` + reflected_inertia and gravity torque =
        ``payload*g*reach``.
        Acceleration is the minimum of lifting, braking and kinematic limits; jerk =
        torque_rate_limit/J.

        Assumptions: A point payload, horizontal gravity torque held constant through the swing,
        and rest-to-rest symmetric acceleration profiles.

        Excludes: Link inertia, changing gravity geometry, friction, velocity-capped replanning,
        flexibility, and motor electrical limits.

        References
        ----------
        Derivation: Torque balance gives angular acceleration after subtracting gravity.
        Integrating symmetric acceleration gives the bang-bang time; integrating a bounded-jerk
        acceleration profile gives the S-curve comparison.

        Examples
        --------
        >>> from mlsysim.solvers import ShoulderSwingModel
        >>> from mlsysim import Q_
        >>> result = ShoulderSwingModel().solve(
        ...     payload=Q_('1 kg'),
        ...     reach=Q_('0.5 m'),
        ...     torque_limit=Q_('20 N*m'),
        ...     reflected_inertia=Q_('0.1 kg*m^2'),
        ...     swing=Q_('0.5 rad'),
        ...     acceleration_limit=Q_('2 rad/s^2'),
        ...     velocity_limit=Q_('10 rad/s'),
        ...     torque_rate_limit=Q_('100 N*m/s'),
        ... )
        >>> result.jerk_limited_time >= result.bang_bang_time
        True
        """
        g0 = 1 * ureg.standard_gravity
        tau_g = (payload * g0 * reach).to(_NM)
        j_eff = (payload * reach ** 2 + reflected_inertia).to(_KGM2)
        a_up = ((torque_limit - tau_g) / j_eff).to(ureg.second ** -2).magnitude * _RAD_S2
        # Gravity adds to motor torque when slowing an upward swing.
        a_dn = ((torque_limit + tau_g) / j_eff).to(ureg.second ** -2).magnitude * _RAD_S2
        a = min(a_up, a_dn, acceleration_limit.to(_RAD_S2))
        d, am = swing.to(ureg.radian).magnitude, a.magnitude
        if am <= 0:
            raise ValueError(
                f"torque_limit ({torque_limit}) does not exceed holding torque ({tau_g}) "
                f"or acceleration_limit is nonpositive; binding acceleration is {a}."
            )
        t_opt = (2 * math.sqrt(d / am)) * ureg.second
        v_peak = math.sqrt(am * d) * _RAD_S
        step = (2 * j_eff * a / ureg.radian).to(_NM)
        j = (torque_rate_limit / j_eff).to(ureg.second ** -3).magnitude * _RAD_S3
        move = calc_scurve_rest_to_rest_time(swing.to(ureg.radian), a, j)
        t_jerk = move["duration"].to(ureg.second)
        v_jerk = move["peak_velocity"].to(_RAD_S)
        # Each half has two ramps bracketing a constant-acceleration hold.
        # A short swing never reaches the acceleration limit and has only four ramps.
        reaches_plateau = bool(move["reaches_max_acceleration"])
        ramp = a / j if reaches_plateau else t_jerk / 4
        hold = t_jerk / 2 - 2 * ramp
        return ShoulderSwingResult(
            holding_torque=tau_g, holding_share=_ratio(tau_g, torque_limit), effective_inertia=j_eff,
            accel_up=a_up, accel_down=a_dn, binding_acceleration=a, bang_bang_time=t_opt.to(_MS),
            peak_speed=v_peak, switch_torque_step=step, switch_step_time=(step / torque_rate_limit).to(_MS),
            jerk_bound=j, jerk_limited_time=t_jerk.to(_MS), jerk_limited_peak_speed=v_jerk,
            reaches_plateau=reaches_plateau, penalty=(t_jerk - t_opt).to(_MS),
            penalty_share=_ratio(t_jerk - t_opt, t_opt), ramp_time=ramp.to(_MS),
            hold_time=hold.to(_MS),
            within_velocity_limit=not at_most(velocity_limit, max(v_peak, v_jerk)),
        )


class DynamicWindowModel(ForwardModel):
    """Reachable speed change over a planning window and the speed that leaves room to stop.

    **The question.** Does the drive's top speed leave enough clear path for braking?

    Acceleration times the window gives the change in speed available in either direction.
    Separately, solve the constant-deceleration stopping distance for speed (Fox, Burgard, and
    Thrun 1997, eq. 14). The drive-limit check uses only this braking ceiling. The current speed
    does not enter the model. Add the returned half-width to your current speed to see whether
    you can reach the drive limit in time.

    The test assumes braking starts at once. Use JerkLimitedStopModel when delay or the buildup of
    brake force takes appreciable space.
    """

    requires = ("max_acceleration", "window", "clear_distance", "deceleration")
    produces = DynamicWindowResult

    def solve(self, max_acceleration: Quantity, window: Quantity, clear_distance: Quantity,
              deceleration: Quantity, drive_limit: Quantity) -> DynamicWindowResult:
        """Compare reachable speed change with a constant-deceleration stop ceiling.

        Parameters
        ----------
        max_acceleration : Quantity
            Nonnegative acceleration magnitude, in meters per second squared.
        window : Quantity
            Nonnegative duration over which reachable speed change is evaluated.
        clear_distance : Quantity
            Nonnegative distance to the obstacle along the candidate arc.
        deceleration : Quantity
            Positive braking-acceleration magnitude, in meters per second squared.
        drive_limit : Quantity
            Nonnegative drive speed rating, in meters per second.

        Returns
        -------
        DynamicWindowResult
            Reachable speed-window half-width and admissible speed in meters per second, plus
            whether the admissible speed reaches or exceeds the drive rating.

        Notes
        -----
        Equation: Half-width = ``max_acceleration*window``; admissible_speed =
        ``sqrt(2*clear_distance*deceleration)``.

        Assumptions: Constant acceleration over the renewal window and immediate
        constant-deceleration braking along an already selected arc.

        Excludes: Pre-brake latency, jerk limits, margins, moving obstacles, and trajectory
        search.

        References
        ----------
        Derivation: Integrate constant acceleration to obtain the reachable speed increment.
        Rearranging stopping distance ``v**2/(2*a)`` <= distance gives the admissibility ceiling.

        Examples
        --------
        >>> from mlsysim.solvers import DynamicWindowModel
        >>> from mlsysim import Q_
        >>> result = DynamicWindowModel().solve(
        ...     max_acceleration=Q_('1 m/s^2'),
        ...     window=Q_('0.1 s'),
        ...     clear_distance=Q_('1 m'),
        ...     deceleration=Q_('2 m/s^2'),
        ...     drive_limit=Q_('1 m/s'),
        ... )
        >>> result.admits_drive_limit
        True
        """
        v_ok = ((2 * clear_distance * deceleration) ** 0.5).to(ureg.meter / ureg.second)
        return DynamicWindowResult(
            half_width=(max_acceleration * window).to(ureg.meter / ureg.second),
            admissible_speed=v_ok, admits_drive_limit=at_most(drive_limit, v_ok),
        )


class StaleAnchorModel(ForwardModel):
    """The joint angle and tool travel lost by starting a new plan at an old pose.

    **The question.** How far back would the tool jump if the new plan began where the arm was
    when planning started?

    The joint keeps turning while the planner works. Multiply its angular speed by the delay to
    get the missed angle in radians. Multiply that angle by reach to get the arc traveled. This
    describes a command mismatch at constant speed. The actual tool response depends on the
    controller.
    """

    requires = ("joint_speed", "delay", "lever_arm")
    produces = StaleAnchorResult

    def solve(self, joint_speed: Quantity, delay: Quantity, lever_arm: Quantity) -> StaleAnchorResult:
        """Calculate angular drift and arc-length displacement of a stale pose.

        Parameters
        ----------
        joint_speed : Quantity
            Constant joint angular rate, convertible to radians per second; signed rates
            preserve displacement direction.
        delay : Quantity
            Nonnegative elapsed duration since the pose was sampled.
        lever_arm : Quantity
            Nonnegative distance from the joint axis to the tool.

        Returns
        -------
        StaleAnchorResult
            Signed joint displacement in radians and degrees and signed tool arc-length
            displacement in millimeters. Arc length bounds chord length for the same rotation
            magnitude.

        Notes
        -----
        Equation: Angular gap = ``joint_speed*delay``; tool arc displacement =
        ``gap_in_radians*lever_arm``.

        Assumptions: Constant angular rate about a stationary axis and a rigid lever arm.

        Excludes: Other joints, translation, changing speed, full pose composition, and a
        measured tracking-error estimate.

        References
        ----------
        Derivation: Integrating constant angular rate gives angle; multiplying that angle in
        radians by radius gives arc length.

        Examples
        --------
        >>> from mlsysim.solvers import StaleAnchorModel
        >>> from mlsysim import Q_
        >>> result = StaleAnchorModel().solve(Q_('1 rad/s'), Q_('10 ms'), Q_('0.5 m'))
        >>> result.tool_displacement == Q_('5 mm')
        True
        """
        gap = (joint_speed * delay).to(ureg.radian)
        return StaleAnchorResult(gap=gap, gap_degrees=gap.to(ureg.degree),
                                 tool_displacement=(gap.magnitude * lever_arm).to(_MM))


class BrakingBlendModel(ForwardModel):
    """Time and distance needed to ease from cruise into braking under a jerk limit.

    **The question.** How much stopping room does the controller spend by smoothing the brake
    command?

    A step asks for the entire change in acceleration in a single tick. A smooth transition starts
    and ends with zero slope. Its middle must therefore be steeper than the average. The peak
    slope sets the shortest window that respects the jerk limit. The scheduler reserves whole
    ticks, but the travel calculation uses the unrounded window.

    **The reserve.** The planned stop holds full deceleration after the blend. At each tick the
    fallback instead starts a fresh jerk-limited stop at the remaining speed with zero initial
    acceleration. Add its distance to the travel so far. Reserve the largest excess over the
    original jerk-limited stop. Neither path includes further actuator lag.
    """

    requires = ("speed", "deceleration", "jerk", "tick")
    produces = BrakingBlendResult

    def solve(self, speed: Quantity, deceleration: Quantity, jerk: Quantity, tick: Quantity,
              torque_change: Optional[Quantity] = None,
              torque_rate_limit: Optional[Quantity] = None) -> BrakingBlendResult:
        """Account for travel and reserve consumed while blending into braking.

        Parameters
        ----------
        speed : Quantity
            Positive initial cruise speed, in meters per second; sufficient to remain
            nonnegative over the blend.
        deceleration : Quantity
            Positive final braking-acceleration magnitude, in meters per second squared.
        jerk : Quantity
            Positive permitted jerk magnitude, in meters per second cubed.
        tick : Quantity
            Positive permission/control tick used to round budgets and sample reserve use.
        torque_change : Quantity, optional
            Optional positive arm torque change; used only together with torque_rate_limit.
        torque_rate_limit : Quantity, optional
            Optional positive arm torque slew limit; used only together with torque_change.

        Returns
        -------
        BrakingBlendResult
            Blend window and rounded budget, travel distances and reserve use in length units,
            and optional arm blend timing. The actual blend uses the unrounded window; tick
            rounding supplies its budget.

        See Also
        --------
        mlsysim.physics.robotics.actuation.calc_smoothstep_blend_window : Scale the smoothstep
            derivative to a rate ceiling.
        mlsysim.physics.robotics.stopping.calc_smoothstep_braking_blend : Integrate speed and
            travel while acceleration is blended.

        Notes
        -----
        Equation: T = ``1.875*deceleration/jerk``, exit speed = ``speed-deceleration*T/2``, and
        blend travel = ``speed*T-deceleration*T**2/7``. Constant braking follows the blend.

        Assumptions: A quintic smoothstep with prescribed endpoints reaches the requested
        deceleration without reversal. Reserve use is sampled at permission ticks.

        Excludes: Actuator lag, changing traction, obstacles, continuous-time reserve
        maximization, and a safety guarantee.

        References
        ----------
        Derivation: The quintic smoothstep has maximum normalized slope 1.875. Scaling its slope
        by acceleration change and dividing by the jerk ceiling gives the shortest modeled
        window; integrating gives speed and travel.

        Examples
        --------
        >>> from mlsysim.solvers import BrakingBlendModel
        >>> from mlsysim import Q_
        >>> result = BrakingBlendModel().solve(
        ...     speed=Q_('2 m/s'),
        ...     deceleration=Q_('1 m/s^2'),
        ...     jerk=Q_('10 m/s^3'),
        ...     tick=Q_('1 ms'),
        ... )
        >>> result.blended_stop > result.step_stop
        True
        """
        m, s = ureg.meter, ureg.second
        window = calc_smoothstep_blend_window(deceleration, jerk).to(s)
        n = ceil_count((window / tick).to("").magnitude)
        # Round only the reservation. The brakes follow the continuous profile.
        # Integrating the blend gives exit speed v - a*T/2 and travel v*T - a*T**2/7.
        blend = calc_smoothstep_braking_blend(speed, deceleration, window)
        v1 = blend["exit_speed"]
        after = (v1 ** 2 / (2 * deceleration)).to(m)
        total = (blend["travel"] + after).to(m)
        step = (speed ** 2 / (2 * deceleration)).to(m)
        resident = calc_scurve_stop_distance(speed, deceleration, jerk).to(m)
        out = dict(
            speed=speed, deceleration=deceleration, jerk=jerk, tick=tick, window=window,
            window_ticks=n, window_budget=(n * tick).to(_MS),
            step_jerk=(deceleration / tick).to(m / s ** 3), ramp_time=(deceleration / jerk).to(_MS),
            exit_speed=v1, blend_travel=blend["travel"], after_travel=after, blended_stop=total,
            step_stop=step, scurve_travel=resident, penalty_over_step=(total - step).to(m),
            excess_over_scurve=(total - resident).to(m),
            reserve_use=calc_blend_reserve_use(speed, deceleration, jerk, window, tick),
        )
        if torque_change is not None and torque_rate_limit is not None:
            arm = calc_smoothstep_blend_window(torque_change, torque_rate_limit).to(_MS)
            k = ceil_count((arm / tick).to("").magnitude)
            out.update(torque_change=torque_change, torque_rate_limit=torque_rate_limit,
                       arm_window=arm, arm_window_ticks=k, arm_window_budget=(k * tick).to(_MS))
        return BrakingBlendResult(**out)
