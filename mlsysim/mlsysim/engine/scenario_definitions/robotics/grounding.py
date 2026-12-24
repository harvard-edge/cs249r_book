"""Start with ``IntentCadenceScenario`` to see how long a moving part stays near its predicted
position. Compare that window with arm travel, human approach and permission expiry. Then check
which object an instruction names and whether the estimated or final position fits the grasp.
"""

from __future__ import annotations
from typing import Any, List, Optional
from ....core.types import Quantity
from ..base import BaseScenario


class IntentCadenceScenario(BaseScenario):
    """A robot updates its estimate of a part moving along a conveyor.

    Tracking cancels the expected belt motion but cannot cancel unexpected slip. A fresh
    estimate may already be too old when inference finishes. ``result.tracked_horizon`` gives
    the time available when belt velocity is known.

    Notes
    -----
    Equation: allowable drift equals grasp tolerance less initial error, spent by steady motion
    or by half the slip acceleration times elapsed time squared.

    Assumptions: The target follows the supplied speed/slip bounds and the intent producer has
    constant cadence and latency.

    Excludes: Data-dependent model latency, geometric planning, and verified command safety.

    References
    ----------
    Derivation: ``IntentCadenceModel`` computes tracked and untracked validity times in ms.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.ConveyorMugIntentCadence
    >>> value = case.result
    >>> print(f"{value.tracked_horizon:.3f~P}")
    219.089 ms
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    site: Any  # EmbodiedSiteScenario (tolerance, error, belt, slip, tick, bus, onset)
    machine: Any  # EmbodiedMobileManipulator (intent rate and latency)
    stall: Quantity  # host delay (ms)
    target_speed: Optional[Quantity] = None  # conveyor speed override (m/s)

    @property
    def speed(self) -> Quantity:
        """Target speed in the units supplied by the caller or site.

        Equation: use the target override or the site's conveyor speed.
        """
        return self.site.v_conveyor if self.target_speed is None else self.target_speed

    @property
    def result(self):
        """Tracked and untracked validity times in ms.

        Equation: allowable drift equals grasp tolerance less initial error, spent by steady
        motion or by half the slip acceleration times elapsed time squared.
        """
        from ...solvers import IntentCadenceModel

        s, rm = self.site, self.machine
        return IntentCadenceModel().solve(
            s.grasp_tolerance,
            s.grasp_initial_error,
            self.speed,
            s.a_conveyor_slip,
            rm.intent_rate,
            rm.intent_inference_latency,
            self.stall,
            s.t_tick,
            s.t_bus,
            s.t_brake_onset,
        )


class DynamicReachScenario(BaseScenario):
    """A gripper must reach a part before its position estimate expires.

    Even at top speed the arm may need another observation during the reach. Acceleration and
    obstacles can only lengthen this ideal transit. Compare ``result.transit_floor`` with the
    time the observation remains useful.

    Notes
    -----
    Equation: divide target distance by the tool speed limit.

    Assumptions: The caller supplies the travel distance to a chosen interception point. The
    model holds that distance fixed even if the part moves.

    Excludes: Acceleration ramps, path obstacles, and reachability certification.

    References
    ----------
    Derivation: ``DynamicReachModel`` computes minimum travel time in ms and observation windows
    needed.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.ConveyorMugDynamicReach
    >>> value = case.result
    >>> print(f"{value.transit_floor:.3f~P}")
    300.000 ms
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    cadence: IntentCadenceScenario  # observation windows and machine limits
    target_distance: Quantity  # tool travel to the chosen interception point (m)

    @property
    def speed_ceiling(self) -> Quantity:
        """Maximum tool speed in m/s.

        Equation: use the tool speed limit on the machine that supplies the observation cadence.
        """
        return self.cadence.machine.tcp_speed_limit

    @property
    def result(self):
        """Minimum travel time in ms and observation windows needed.

        Equation: divide target distance by the tool speed limit.
        """
        from ...solvers import DynamicReachModel

        c = self.cadence.result
        return DynamicReachModel().solve(
            self.speed_ceiling, self.target_distance, c.tracked_horizon, c.untracked_horizon
        )


class ForwardOccupancyScenario(BaseScenario):
    """A coworker can step into the aisle while a robot waits for an update.

    A longer prediction window covers more time but also admits more possible human positions.
    Better tracking of the part does nothing to slow the person. ``result.growth_forecast``
    gives the extra distance to allow for the person.

    Notes
    -----
    Equation: multiply the approach speed by each time horizon.

    Assumptions: A person can expand the forward occupancy set at the supplied approach speed.

    Excludes: Human acceleration, directional intent probabilities, and a spatial motion
    planner.

    References
    ----------
    Derivation: ``ForwardOccupancyModel`` computes approach distances in mm for tracking and
    meters for the forecast.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.AisleCoworkerForwardOccupancy
    >>> value = case.result
    >>> print(f"{value.growth_forecast:.3f~P}")
    3.200 m
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    cadence: IntentCadenceScenario  # observation windows and machine limits
    forecast: Quantity  # prediction duration (s)

    @property
    def result(self):
        """Approach distances in mm for tracking and meters for the forecast.

        Equation: multiply the approach speed by each time horizon.
        """
        from ...solvers import ForwardOccupancyModel

        s, c = self.cadence.site, self.cadence.result
        return ForwardOccupancyModel().solve(
            s.v_human_approach, s.aisle_width, c.untracked_horizon, c.tracked_horizon, self.forecast
        )


class IntentLeaseExpiryScenario(BaseScenario):
    """A robot has permission to move toward a part for a limited time.

    Permission ends when the timer runs out, the observation expires or the robot must start
    stopping, whichever comes first. With tracking, read ``result.expiry_tracked``. A negative
    stopping deadline means even an immediate stop needs more room.

    Notes
    -----
    Equation: divide clearance left after onset and braking travel by the speed ceiling. Take
    the earliest of this stopping deadline, the observation deadline and the lease end.

    Assumptions: All timers start together. The robot holds its speed until brake onset,
    then slows at a constant rate equal to the velocity limit divided by worst-case stop time.

    Excludes: Actuator identification, changing braking capability, and safety certification.

    References
    ----------
    Derivation: ``IntentLeaseExpiryModel`` computes permission expiry in ms for each tracking
    case.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.ConveyorMugIntentLeaseExpiry
    >>> value = case.result
    >>> print(f"{value.expiry_tracked:.3f~P}")
    100.000 ms
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    cadence: IntentCadenceScenario  # observation windows and machine limits
    administrative_lease: Quantity  # policy limit on command lifetime (ms)
    clearance: Quantity  # available stopping distance (mm)

    @property
    def result(self):
        """Permission expiry in ms for each tracking case.

        Equation: take the earliest of the lease end, evidence limit and stopping deadline.
        """
        from ...solvers import IntentLeaseExpiryModel

        c, rm = self.cadence.result, self.cadence.machine
        return IntentLeaseExpiryModel().solve(
            c.untracked_horizon,
            c.tracked_horizon,
            self.administrative_lease,
            c.stop_onset,
            rm.tcp_speed_limit,
            rm.arm.cartesian_velocity_limit,
            rm.arm.emergency_stop_time,
            self.clearance,
        )


class ReferentSetScenario(BaseScenario):
    """A robot must decide which object a spoken instruction names.

    The robot divides each score by the sum of all scores. Removing a candidate changes every
    remaining share. The robot refuses when no box or several boxes qualify. ``result.set_size``
    counts the candidates that survive.

    Notes
    -----
    Equation: for a normalized share p, keep the box if 1 − p ≤ ``threshold_score``. The minimum
    share ``result.threshold`` is one minus that cutoff.

    Assumptions: Scores are nonnegative and sum to a positive total. The sample size and allowed
    miss probability determine the rank. The caller supplies the cutoff.

    Excludes: Calibration fitting, exchangeability validation, and semantic correctness of
    retained labels.

    References
    ----------
    Derivation: ``ReferentSetModel`` computes number of matching boxes and refusal decision.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.MugJarReferentSet
    >>> value = case.result
    >>> value.set_size
    2
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    labels: List[str]  # object names in score order
    scores: List[float]  # raw candidate weights before normalization
    calibration_count: int  # observations used to set the cutoff
    alpha: float  # allowed miss probability
    threshold_score: float  # largest allowed share assigned to other boxes

    @property
    def result(self):
        """Number of matching boxes and refusal decision.

        Equation: count shares at least as large as one minus the supplied cutoff. Refuse unless
        exactly one qualifies.
        """
        from ...solvers import ReferentSetModel

        return ReferentSetModel().solve(self.scores, self.calibration_count, self.alpha, self.threshold_score)


class ConfidenceRegionScenario(BaseScenario):
    """A gripper aims at an object whose position is uncertain.

    Asking for higher coverage enlarges the region around the estimate. Even a well-localized
    center can leave one axis extending beyond the grasp tolerance. ``result.axes_within``
    counts the axes that fit.

    Notes
    -----
    Equation: multiply each standard deviation by the square root of the chi-square quantile for
    the requested coverage and dimension.

    Assumptions: Errors along the principal axes are independent and Gaussian with zero mean.
    Divide each error by its standard deviation. The sum of the squares of these standardized
    errors follows a chi-square distribution.

    Excludes: Non-Gaussian tails, covariance estimation, and grasp-success prediction.

    References
    ----------
    Derivation: ``ConfidenceRegionModel`` computes principal radii in mm and their fit against
    tolerance.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.DistantHandleConfidenceRegion
    >>> value = case.result
    >>> round(value.worst_over_tolerance, 3)
    2.236
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    site: Any  # EmbodiedSiteScenario (grasp tolerance)
    sigmas: List[Quantity]  # position standard deviations along principal axes (mm)
    coverage: float  # probability mass inside the region

    @property
    def result(self):
        """Principal radii in mm and their fit against tolerance.

        Equation: multiply each standard deviation by the square root of the chi-square quantile
        for the requested coverage and dimension.
        """
        from ...solvers import ConfidenceRegionModel

        return ConfidenceRegionModel().solve(self.sigmas, self.coverage, self.site.grasp_tolerance)


class GoalSetMembershipScenario(BaseScenario):
    """A gripper stops at different distances from its goal along one axis.

    The same offset can fit a loose grasp and miss a tight one. A point exactly on the boundary
    counts as a hit, while a negative distance raises an error. Inspect ``inside`` for the
    decision for each distance.

    Notes
    -----
    Equation: a nonnegative distance fits when it is no greater than the grasp tolerance.

    Assumptions: Offsets are nonnegative distances along one axis and tolerance is positive.

    Excludes: Multiaxis ellipsoid membership. Negative signed offsets are not absolutized by
    this implementation.

    References
    ----------
    Derivation: ``inside`` follows from an axial slice through the goal region.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.ConveyorMugGoalSetOffsets
    >>> value = case.norms
    >>> [round(item, 3) for item in value]
    [0.667, 1.333]
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    site: Any  # EmbodiedSiteScenario (grasp tolerance)
    offsets: List[Quantity]  # nonnegative axial distances from the goal (mm)

    @property
    def norms(self) -> List[float]:
        """Nonnegative axial offsets divided by grasp tolerance, as dimensionless ratios.

        Equation: divide each distance by the site's grasp tolerance.
        """
        out: List[float] = []
        for d in self.offsets:
            ratio = (d / self.site.grasp_tolerance).to("").magnitude
            if ratio < 0:
                raise ValueError(
                    f"GoalSetMembershipScenario requires nonnegative axial offsets; got {d}"
                )
            out.append(ratio)
        return out

    @property
    def inside(self) -> List[bool]:
        """Boolean decisions in offset order, including points on the boundary.

        Equation: accept each normalized distance at or below unity.
        """
        return [n <= 1.0 for n in self.norms]
