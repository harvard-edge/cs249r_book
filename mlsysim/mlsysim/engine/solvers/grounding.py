"""How long a robot can act on a target inferred from an earlier observation.

Start with IntentCadenceModel. A camera records a position at capture time. By the time the
model names the target, the object may already have moved. The evidence horizon is the time
from capture until position error reaches the allowed tolerance.

DynamicReachModel compares that time with a move. ForwardOccupancyModel estimates how far a
person could approach meanwhile. IntentLeaseExpiryModel adds time limits for host silence and
stopping.

Two checks address uncertainty at capture. ReferentSetModel asks whether the scores single out
an object. ConfidenceRegionModel asks how precisely its position is known.
"""

from __future__ import annotations

import math
from typing import Sequence

from ..results import (
    ConfidenceRegionResult,
    DynamicReachResult,
    ForwardOccupancyResult,
    IntentCadenceResult,
    IntentLeaseExpiryResult,
    ReferentSetResult,
)
from ...core.types import Quantity
from ...core.units import ureg
from ...physics.robotics import calc_linear_invalidation_horizon, calc_tracked_evidence_horizon
from ...physics.robotics.stopping import calc_safe_stopping_distance
from ...physics.statistics import calc_chi_square_quantile, calc_split_conformal_rank
from .base import ForwardModel
from mlsysim.core._rounding import at_most, ceil_count, rounding_error

_MM, _MS = ureg.millimeter, ureg.millisecond


def _ratio(a, b) -> float:
    return float((a / b).to("").magnitude)


class IntentCadenceModel(ForwardModel):
    """How long a target stays within tolerance and how often to refresh it.

    **The question.** Will the next prediction arrive before the old position becomes unreliable?

    Subtract the initial error from the tolerance. A stationary estimate loses that margin at the
    target speed. A tracker projects the target forward at its estimated velocity. An unmodeled
    acceleration then makes the error grow quadratically, so tracking need not buy more time.

    **A worked case.** In the example below, the remaining margin is 9 mm. Constant motion uses it
    in 9000 ms. The assumed tracking error reaches it in 4242.64 ms. Both windows cover the 1010
    ms from capture through inference and one renewal period.

    **During a stall.** Error grows over the full age of the observation. After expiry, a
    control tick, bus transfer, and brake response delay the start of braking. The arm still moves
    while slowing down.
    """
    requires = (
        "tolerance", "initial_error", "target_speed", "slip_acceleration",
        "intent_rate", "inference_latency", "stall", "tick", "bus", "brake_onset",
    )
    produces = IntentCadenceResult

    def solve(self, tolerance: Quantity, initial_error: Quantity, target_speed: Quantity,
              slip_acceleration: Quantity, intent_rate: Quantity, inference_latency: Quantity,
              stall: Quantity, tick: Quantity, bus: Quantity, brake_onset: Quantity) -> IntentCadenceResult:
        """A moving target's evidence horizons against a slow proposer's cadence.

        Parameters
        ----------
        tolerance : Quantity
            Positive allowed spatial error, length.
        initial_error : Quantity
            Nonnegative initial spatial error, length.
        target_speed : Quantity
            Positive untracked target drift speed, length/time.
        slip_acceleration : Quantity
            Positive residual acceleration under tracking, length/time**2.
        intent_rate : Quantity
            Positive proposal frequency, inverse time.
        inference_latency : Quantity
            Nonnegative proposal computation time.
        stall : Quantity
            Nonnegative time since capture, including the frame’s age when the outage began.
        tick : Quantity
            Nonnegative stop-dispatch tick delay, time.
        bus : Quantity
            Nonnegative bus-cycle delay, time.
        brake_onset : Quantity
            Nonnegative actuator onset delay, time.

        Returns
        -------
        IntentCadenceResult
            Spatial margins and errors in millimeters, horizons and delays in
            milliseconds, renewal speed in millimeters per second, and
            dimensionless horizon and speed ratios.

        See Also
        --------
        calc_linear_invalidation_horizon : Find when constant motion consumes the margin.
        calc_tracked_evidence_horizon : Find when residual acceleration consumes the margin.

        Notes
        -----
        Equation: Untracked, the target leaves its tolerance after ``(r_tol - e_0) / v``;
        tracked, only residual slip remains, ``sqrt(2 (r_tol - e_0) / a_slip)``.
        A proposer that renews the target from its own inference computes it from
        a frame captured one inference earlier and holds it one period, so the
        oldest evidence behind a model-only target is ``period + inference``, and
        the drift it can follow is the margin over that age. An observation age of ``T``
        leaves the target ``e_0 + v T`` (untracked) or ``e_0 + a_slip T^2 / 2``
        (tracked) off; a stop begins one tick, one bus cycle, and one brake onset
        after expiry.

        Assumptions: Positive tolerance margin; untracked motion uses constant target
        speed and tracked residual motion uses constant slip acceleration.

        Excludes: Tracking resets within the interval, time-varying slip, and
        physical stop-distance verification.

        References
        ----------
        Derivation: Solve ``margin = v*t`` without tracking. With tracking, velocity error
        starts at zero and grows at constant acceleration, so solve ``margin = a*t*t/2``.
        Renewal age adds the proposal period and inference latency. A control tick, bus transfer
        and brake response delay braking.

        Examples
        --------
        >>> from mlsysim.core.units import Q_
        >>> from mlsysim.engine.solvers.grounding import IntentCadenceModel
        >>> result = IntentCadenceModel().solve(
        ...     tolerance=Q_('10 mm'), initial_error=Q_('1 mm'), target_speed=Q_('1 mm/s'),
        ...     slip_acceleration=Q_('1 mm/s**2'), intent_rate=Q_('1 Hz'),
        ...     inference_latency=Q_('10 ms'), stall=Q_('1 s'), tick=Q_('1 ms'), bus=Q_('1 ms'),
        ...     brake_onset=Q_('1 ms'))
        >>> bool(result.untracked_horizon > result.stop_onset)
        True
        """
        margin = (tolerance - initial_error).to(_MM)
        untracked = calc_linear_invalidation_horizon(initial_error, target_speed, tolerance).to(_MS)
        tracked = calc_tracked_evidence_horizon(tolerance, initial_error, slip_acceleration).to(_MS)
        period = (1 / intent_rate).to(_MS)
        err_period = (initial_error + target_speed * period).to(_MM)
        age = (period + inference_latency).to(_MS)
        ceiling = (margin / age).to(_MM / ureg.second)
        onset = (tick + bus + brake_onset).to(_MS)
        return IntentCadenceResult(
            margin=margin,
            untracked_horizon=untracked,
            tracked_horizon=tracked,
            intent_period=period,
            error_at_period=err_period,
            excess_at_period=(err_period - tolerance).to(_MM),
            inference_overrun=(inference_latency - untracked).to(_MS),
            inference_over_horizon=_ratio(inference_latency, untracked),
            renewal_age=age,
            renewal_speed_ceiling=ceiling,
            renewal_share=_ratio(ceiling, target_speed),
            stall=stall.to(_MS),
            stall_error_untracked=(initial_error + target_speed * stall).to(_MM),
            stall_error_tracked=(initial_error + 0.5 * slip_acceleration * stall ** 2).to(_MM),
            stop_onset=onset,
            untracked_expiry_to_onset=(untracked + onset).to(_MS),
            tracked_expiry_to_onset=(tracked + onset).to(_MS),
        )


class DynamicReachModel(ForwardModel):
    """The shortest possible travel time and the number of fresh observations a reach needs.

    **The question.** Can the arm reach the target before the tracked position expires?

    Divide distance by the speed ceiling. If even that time exceeds the tracked window, divide it
    by the window length and round up. A fraction of a window still requires a fresh capture. The
    solver also reports the distance available without tracking for comparison.

    A negative shortfall means time remains. Acceleration, braking, or a wait for a new frame can
    consume that spare time.
    """
    requires = ("speed_ceiling", "target_distance", "tracked_horizon", "untracked_horizon")
    produces = DynamicReachResult

    def solve(self, speed_ceiling: Quantity, target_distance: Quantity, tracked_horizon: Quantity,
              untracked_horizon: Quantity) -> DynamicReachResult:
        """The transit lower bound: no trajectory covers ``d`` faster than ``d / v_max``.

        Parameters
        ----------
        speed_ceiling : Quantity
            Positive admitted speed limit, length/time.
        target_distance : Quantity
            Nonnegative target travel distance, length.
        tracked_horizon : Quantity
            Positive remaining evidence window with tracking, time.
        untracked_horizon : Quantity
            Positive remaining evidence window without tracking, time.

        Returns
        -------
        DynamicReachResult
            Transit floor and shortfall in milliseconds, reach distances in
            millimeters, a fits boolean, and integer fresh-capture count.

        Notes
        -----
        Equation: The transit floor is distance / speed_ceiling. It must fit the tracked window,
        or the reach is staged on at least ``ceil(floor / window)`` fresh
        captures. The reach inside a window at the speed ceiling is ``v_max T``.

        Assumptions: The speed ceiling can be sustained and each positive evidence
        window can be renewed when a staged reach needs another capture.

        Excludes: Acceleration and braking ramps, capture latency, obstacles, and
        proof that a staged trajectory is executable.

        References
        ----------
        Derivation: Distance divided by maximum speed bounds transit from below;
        ceiling the ratio of transit time to evidence window counts the
        minimum windows needed under this ideal staging convention.

        Examples
        --------
        >>> from mlsysim.core.units import Q_
        >>> from mlsysim.engine.solvers.grounding import DynamicReachModel
        >>> result = DynamicReachModel().solve(
        ...     speed_ceiling=Q_('1 m/s'), target_distance=Q_('1 m'), tracked_horizon=Q_('2 s'),
        ...     untracked_horizon=Q_('1 s'))
        >>> bool(result.fits)
        True
        """
        floor = (target_distance / speed_ceiling).to(_MS)
        return DynamicReachResult(
            transit_floor=floor,
            reach_tracked=(speed_ceiling * tracked_horizon).to(_MM),
            reach_untracked=(speed_ceiling * untracked_horizon).to(_MM),
            shortfall=(floor - tracked_horizon).to(_MS),
            fits=at_most(floor, tracked_horizon),
            fresh_captures=ceil_count(_ratio(floor, tracked_horizon)),
        )


class ForwardOccupancyModel(ForwardModel):
    """How far a person could approach during each observation window.

    **The question.** How long until motion alone could cover the width of the aisle?

    A longer forecast gives the controller more time to plan but leaves more possible positions to
    check. Multiply approach speed by each time window and compare the forecast distance with the
    aisle width. Dividing width by speed gives the time to span it.

    This distance starts at the last measured position. Body size and uncertainty in that position
    take up additional space, so a smaller distance cannot establish clearance.
    """
    requires = ("approach_speed", "aisle_width", "untracked_horizon", "tracked_horizon", "forecast_horizon")
    produces = ForwardOccupancyResult

    def solve(self, approach_speed: Quantity, aisle_width: Quantity, untracked_horizon: Quantity,
              tracked_horizon: Quantity, forecast_horizon: Quantity) -> ForwardOccupancyResult:
        """Growth term of a person's forward occupancy set, ``v_h dt``, against an aisle.

        Parameters
        ----------
        approach_speed : Quantity
            Positive constant approach speed, length/time.
        aisle_width : Quantity
            Positive aisle width, length.
        untracked_horizon : Quantity
            Positive remaining evidence window without tracking, time.
        tracked_horizon : Quantity
            Positive remaining evidence window with tracking, time.
        forecast_horizon : Quantity
            Nonnegative forecast duration, time.

        Returns
        -------
        ForwardOccupancyResult
            Growth distances in millimeters (forecast growth in meters),
            aisle-span horizon in milliseconds, and forecast-to-aisle ratio.

        Notes
        -----
        Equation: Over a screening horizon ``dt`` the set centered on the last measurement
        grows by ``v_h dt`` (before the body envelope and tracking error); past
        ``w / v_h`` one person's growth term alone spans an aisle of width ``w``.

        Assumptions: A constant positive approach speed expands the forward set
        linearly from the last measurement.

        Excludes: Body envelope, tracking error, lateral approach geometry, and
        acceleration; growth alone is not a complete occupancy set.

        References
        ----------
        Derivation: Integrate constant speed over each horizon; solve ``speed*time``
        equals aisle width for the time when growth alone spans it.

        Examples
        --------
        >>> from mlsysim.core.units import Q_
        >>> from mlsysim.engine.solvers.grounding import ForwardOccupancyModel
        >>> result = ForwardOccupancyModel().solve(
        ...     approach_speed=Q_('1 m/s'), aisle_width=Q_('1 m'), untracked_horizon=Q_('1 s'),
        ...     tracked_horizon=Q_('2 s'), forecast_horizon=Q_('3 s'))
        >>> bool(result.growth_tracked > result.growth_untracked)
        True
        """
        forecast = (approach_speed * forecast_horizon).to(ureg.meter)
        return ForwardOccupancyResult(
            growth_untracked=(approach_speed * untracked_horizon).to(_MM),
            growth_tracked=(approach_speed * tracked_horizon).to(_MM),
            growth_forecast=forecast,
            forecast_over_aisle=_ratio(forecast, aisle_width),
            aisle_span_horizon=(aisle_width / approach_speed).to(_MS),
        )


class IntentLeaseExpiryModel(ForwardModel):
    """When permission to keep moving expires and which limit sets that time.

    **The question.** How long can the arm continue at the admitted speed and still have room to
    stop?

    **Reserve the stopping distance first.** The arm coasts until braking starts. Estimate
    deceleration from the velocity limit and the braking duration, then add the distance traveled
    while slowing down. Divide the remaining clearance by travel speed. A negative deadline means
    even an immediate stop request comes too late under these assumptions.

    **A worked case.** The example below reserves 501 mm for stopping. Clearance allows another
    9499 ms of travel, but permission from the host expires after 500 ms. Better tracking cannot
    extend that limit.

    The earliest of the evidence deadline, host timeout, and stopping deadline wins. All clocks
    start together here. If the host renews permission after capture, first put the deadlines on a
    common clock.
    """
    requires = (
        "untracked_horizon", "tracked_horizon", "administrative_lease",
        "stop_onset", "speed_ceiling", "velocity_limit", "worst_stop_time", "clearance",
    )
    produces = IntentLeaseExpiryResult

    def solve(self, untracked_horizon: Quantity, tracked_horizon: Quantity, administrative_lease: Quantity,
              stop_onset: Quantity, speed_ceiling: Quantity, velocity_limit: Quantity,
              worst_stop_time: Quantity, clearance: Quantity) -> IntentLeaseExpiryResult:
        """Find the latest time to request a stop.

        Parameters
        ----------
        untracked_horizon : Quantity
            Positive remaining evidence window without tracking, time.
        tracked_horizon : Quantity
            Positive remaining evidence window with tracking, time.
        administrative_lease : Quantity
            Nonnegative host-silence lease, time.
        stop_onset : Quantity
            Nonnegative combined delay before braking, time.
        speed_ceiling : Quantity
            Positive admitted speed limit, length/time.
        velocity_limit : Quantity
            Positive speed at which the stop-time bound was obtained, length/time.
        worst_stop_time : Quantity
            Positive time from brake onset to rest at the velocity limit. Exclude the onset
            delay.
        clearance : Quantity
            Nonnegative available separation, length.

        Returns
        -------
        IntentLeaseExpiryResult
            Credible deceleration in meters per second squared, stop distance
            in millimeters, signed deadlines and expiries in milliseconds,
            and the name of each binding constraint.

        See Also
        --------
        calc_safe_stopping_distance : Add travel during brake delay and braking.

        Notes
        -----
        Equation: Divide the velocity limit by the braking duration to estimate deceleration.
        At the admitted speed ceiling the arm travels
        ``v t_onset + v^2 / (2 a)``, and the stopping deadline is the time the
        remaining clearance allows at that speed. With all three countdowns started
        together, the lease expires at the minimum.

        Assumptions: Countdowns share an origin; braking deceleration stays constant
        from brake onset to rest. Negative deadlines remain visible.

        Excludes: Stop variability beyond the supplied bound, jerk-dependent
        transients, and certification of the resulting lease as safe.

        References
        ----------
        Derivation: Infer a=velocity_limit/worst_stop_time and compute stopping
        distance ``v*onset+v*v/(2*a)``. Divide remaining clearance by v,
        then take the earliest of that deadline and the other leases.

        Examples
        --------
        >>> from mlsysim.core.units import Q_
        >>> from mlsysim.engine.solvers.grounding import IntentLeaseExpiryModel
        >>> result = IntentLeaseExpiryModel().solve(
        ...     untracked_horizon=Q_('1 s'), tracked_horizon=Q_('2 s'),
        ...     administrative_lease=Q_('0.5 s'), stop_onset=Q_('1 ms'), speed_ceiling=Q_('1 m/s'),
        ...     velocity_limit=Q_('1 m/s'), worst_stop_time=Q_('1 s'), clearance=Q_('10 m'))
        >>> bool(result.binding_tracked == "administrative")
        True
        """
        a = (velocity_limit / worst_stop_time).to(ureg.meter / ureg.second ** 2)
        d_stop = calc_safe_stopping_distance(speed_ceiling, stop_onset, a).to(_MM)
        # Keep the sign so an already exhausted clearance remains visible.
        deadline = ((clearance - d_stop) / speed_ceiling).to(_MS)

        def bound(evidence):
            terms = (("evidence", evidence.to(_MS)), ("administrative", administrative_lease.to(_MS)),
                     ("stopping", deadline))
            return min(terms, key=lambda t: t[1].magnitude)

        bu, bt = bound(untracked_horizon), bound(tracked_horizon)
        return IntentLeaseExpiryResult(
            credible_deceleration=a,
            stop_distance=d_stop,
            stopping_deadline=deadline,
            expiry_untracked=bu[1],
            expiry_tracked=bt[1],
            binding_untracked=bu[0],
            binding_tracked=bt[0],
        )


class ReferentSetModel(ForwardModel):
    """How many objects match an instruction and whether to refuse the selection.

    **The question.** Does exactly one candidate pass the calibrated cutoff?

    Divide each score by the total over retained boxes. The complement of that share measures
    disagreement with the proposed match. Keep every box at or below the disagreement threshold,
    including ties. Both an empty set and an ambiguous set lead to refusal.

    The solver reports a rank but selects boxes using only the cutoff you supply. If the rank
    exceeds the sample count, no observed score supplies it. Use the maximum possible
    nonconformity score to admit every box. Dropping boxes changes the denominator and can
    invalidate calibration.
    """
    requires = ("scores", "calibration_count", "alpha", "threshold_score")
    produces = ReferentSetResult

    def solve(self, scores: Sequence[float], calibration_count: int, alpha: float,
              threshold_score: float) -> ReferentSetResult:
        """Open-vocabulary candidates normalized and screened by a split-conformal threshold.

        Parameters
        ----------
        scores : sequence of float
            Nonnegative candidate scores with positive total; not assumed calibrated probabilities.
        calibration_count : int
            Positive exchangeable calibration-set size.
        alpha : float
            Miscoverage probability in the open interval (0, 1).
        threshold_score : float
            Supplied calibrated nonconformity threshold in [0, 1].

        Returns
        -------
        ReferentSetResult
            Normalized scores, entropy in natural-log units, conformal rank,
            threshold, integer admitted-set size, and a refusal boolean.

        See Also
        --------
        calc_split_conformal_rank : Locate the calibration score in sorted order.

        Notes
        -----
        Equation: Raw per-box scores are normalized over the retained candidates; the set
        keeps every candidate whose normalized score is at least ``1 - qhat``,
        where you supply ``qhat`` for rank ``ceil((n + 1)(1 - alpha))``.
        A set of any size other than one is refused.

        Assumptions: Nonnegative retained scores have positive total; the supplied
        threshold was calibrated for these scores under exchangeability.

        Excludes: Calibration fitting, proof of exchangeability, and interpreting
        normalized detector scores as calibrated correctness probabilities.

        References
        ----------
        Derivation: Normalize each score by their sum and count those at least
        1-threshold_score; refuse every count except one. The rank
        ``ceil((n+1)*(1-alpha))`` identifies the intended calibration order statistic.

        Examples
        --------
        >>> from mlsysim.core.units import Q_
        >>> from mlsysim.engine.solvers.grounding import ReferentSetModel
        >>> result = ReferentSetModel().solve(
        ...     scores=[0.9, 0.1], calibration_count=100, alpha=0.1, threshold_score=0.2)
        >>> bool(not result.refuse)
        True
        """
        total = sum(scores)
        p = [s / total for s in scores]
        threshold = 1 - threshold_score
        # A calibration score is itself a candidate threshold, so exact ties occur.
        size = sum(1 - x <= threshold_score + rounding_error(1.0) for x in p)
        return ReferentSetResult(
            normalized=p,
            entropy=0.0 - sum(x * math.log(x) for x in p if x > 0),
            max_entropy=math.log(len(p)),
            rank=calc_split_conformal_rank(calibration_count, alpha),
            threshold=threshold,
            set_size=size,
            refuse=size != 1,
        )


class ConfidenceRegionModel(ForwardModel):
    """The extent of a Gaussian position estimate along each principal axis.

    **The question.** Does the requested probability region fit within the tolerance on every
    axis?

    Measure displacement along each principal axis in units of its standard deviation. The sum of
    squared displacements in those units follows a chi-square distribution. Take the square root
    of its quantile to get a common radius, then multiply by each standard deviation to recover
    lengths.

    Higher coverage enlarges every axis. A precise estimate in one direction cannot compensate for
    a wide axis in another. Heavy-tailed errors can put more observations outside the region than
    this Gaussian calculation suggests.
    """
    requires = ("sigmas", "coverage", "tolerance")
    produces = ConfidenceRegionResult

    def solve(self, sigmas: Sequence[Quantity], coverage: float, tolerance: Quantity) -> ConfidenceRegionResult:
        """A Gaussian estimate's confidence region compared with a tolerance, axis by axis.

        Parameters
        ----------
        sigmas : sequence of Quantity
            Positive principal-axis standard deviations, length.
        coverage : float
            Gaussian-region probability in the open interval (0, 1).
        tolerance : Quantity
            Positive allowed spatial error, length.

        Returns
        -------
        ConfidenceRegionResult
            Dimensionless chi-square quantile and radius multiplier, principal
            semi-axes in millimeters, count inside tolerance, and worst
            axis-to-tolerance ratio.

        See Also
        --------
        calc_chi_square_quantile : Find the squared radius for joint coverage.

        Notes
        -----
        Equation: The region holding probability ``coverage`` has principal semi-axes
        ``r sigma_i``, where ``r^2`` is the chi-square quantile for one degree of
        freedom per axis.

        Assumptions: A jointly Gaussian estimate is expressed in principal axes with
        the supplied standard deviations and dimension equal to their count.

        Excludes: Non-Gaussian tails, uncertain covariance estimates, and obstacle
        geometry beyond the scalar per-axis tolerance comparison.

        References
        ----------
        Derivation: Whiten the Gaussian error so squared radius follows chi-square
        with one degree of freedom per axis; multiply each standard
        deviation by the square root of its coverage quantile.

        Examples
        --------
        >>> from mlsysim.core.units import Q_
        >>> from mlsysim.engine.solvers.grounding import ConfidenceRegionModel
        >>> result = ConfidenceRegionModel().solve(
        ...     sigmas=[Q_('1 mm'), Q_('1 mm')], coverage=0.95, tolerance=Q_('10 mm'))
        >>> bool(result.axes_within == 2)
        True
        """
        q = calc_chi_square_quantile(len(sigmas), coverage)
        r = math.sqrt(q)
        axes = [(r * s).to(_MM) for s in sigmas]
        return ConfidenceRegionResult(
            quantile=q,
            radius=r,
            semi_axes=axes,
            axes_within=sum(ax <= tolerance for ax in axes),
            worst_over_tolerance=max(_ratio(ax, tolerance) for ax in axes),
        )
