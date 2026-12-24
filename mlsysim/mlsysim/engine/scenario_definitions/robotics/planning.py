"""How a robot keeps moving while a new plan arrives.

Start with ``StaleAnchorScenario``. The arm keeps moving after the planner samples its pose.
The joint, shoulder and bridge cases ask whether the motors can execute the requested motion.
The handoff and replacement cases track time until the controller accepts the next plan.
The deadline, braking and mobile base cases translate time spent waiting into distance
the robot still needs to stop.
"""

from __future__ import annotations
from typing import Any, Optional
from ....core.types import Quantity
from ..base import BaseScenario


class TwoLinkJointRateScenario(BaseScenario):
    """A robot arm tries to move its tool in the direction that takes the most joint motion.

    Near full extension the joints can turn quickly yet barely move the tool outward. Compare the
    exact and damped rates in ``result``. Damping lowers joint rates at the cost of tool speed.

    Notes
    -----
    Equation: combined joint rate = requested tool speed / smallest singular value of the arm
    Jacobian.

    Assumptions: The bent arm moves in its weakest planar direction.

    Excludes: Torque limits and acceleration to the requested speed.

    References
    ----------
    Derivation: ``TwoLinkJointRateModel`` computes exact and damped joint rates in radians per
    second. The Jacobian maps joint rates to tool velocity. ``exceeds_joint_limit`` tests the
    faster joint. The equal split behind ``joint_rate_one_joint`` gives only a lower bound on its
    speed.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.WarehouseArmRightAngleElbow
    >>> value = case.result.joint_rate_norm
    >>> print(f"{value:.3g~}")
    4.9 rad / s
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    machine: Any  # MobileManipulator
    elbow_angle: Quantity  # angle between links in radians
    damping: Quantity  # length scale for damped joint motion in meters

    @property
    def result(self):
        """Exact and damped joint rates in radians per second.

        Equation: combined joint rate = requested tool speed / smallest singular value of the arm
        Jacobian.
        """
        from ...solvers import TwoLinkJointRateModel

        arm = self.machine.arm
        return TwoLinkJointRateModel().solve(
            arm.upper_arm_length,
            arm.forearm_length,
            self.elbow_angle,
            self.machine.tcp_speed_limit,
            arm.joint_velocity_limits[1],
            self.damping,
        )


class HandoffExposureScenario(BaseScenario):
    """A robot repeatedly hands control to a new plan during a mission.

    More frequent updates leave less room for each handoff to arrive late. The mission probability
    in ``result`` assumes independent misses. The per-handoff budget still applies when misses
    cluster.

    Notes
    -----
    Equation: per-handoff allowance = mission miss budget / handoff count.

    Assumptions: Mission duration times update rate must round to a positive handoff count.
    The ratio and logarithm in the diagnostics require positive miss probability and budget.

    Excludes: A prediction of how misses cluster.

    References
    ----------
    Derivation: ``HandoffExposureModel`` computes probability of an on-time mission and allowed miss
    probability per handoff. The sum of individual miss probabilities bounds the chance of any miss.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.GenericReplannerMissionExposure
    >>> value = case.result.all_on_time
    >>> print(f"{value:.3g}")
    8.05e-14
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    mission_time: Quantity  # duration of exposure to handoff misses
    replan_rate: Quantity  # handoffs per second
    late_probability: float  # chance of a miss at each handoff
    mission_budget: float  # allowed probability of any miss

    @property
    def result(self):
        """Probability of an on-time mission and allowed miss probability per handoff.

        Equation: per-handoff allowance = mission miss budget / handoff count.
        """
        from ...solvers import HandoffExposureModel

        return HandoffExposureModel().solve(
            self.mission_time, self.replan_rate, self.late_probability, self.mission_budget
        )


class ChunkReplacementScenario(BaseScenario):
    """A controller must replace a short sequence of actions before permission to use it expires.

    More frequent requests can leave several plans in flight. Compare the delay in ``result``
    against both ``renewal_period`` and the lifetime of the old plan. Missing a renewal need not
    exhaust that lifetime.

    Notes
    -----
    Equation: replacement time = observation age + time from dispatch to admission.

    Assumptions: Dispatch already includes inference and validation. The interference delay is
    compared separately with inference.

    Excludes: Feedback from queue growth into inference time.

    References
    ----------
    Derivation: ``ChunkReplacementModel`` computes replacement latency in milliseconds. Subtract
    the lease to get ``latency_beyond_lease``. A negative value means time remains. Round latency
    divided by the renewal period up to count requests in flight.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.WarehouseArmChunkReplacement
    >>> value = case.renewal_period
    >>> print(f"{value:.3g~}")
    50 ms
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    machine: Any  # MobileManipulator
    site: Any  # EmbodiedSiteScenario
    interference_tail: Quantity  # delay compared with inference time

    @property
    def renewal_period(self) -> Quantity:
        """Chunk renewal interval in ms, the reciprocal of the machine's chunk rate.

        Equation: reciprocal of the chunk update frequency.
        """
        return (1 / self.machine.chunk_rate).to("ms")

    @property
    def result(self):
        """Replacement latency and its signed difference from the lease in milliseconds.

        Equation: replacement time = observation age + time from dispatch to admission.
        """
        from ...solvers import ChunkReplacementModel

        s = self.site
        return ChunkReplacementModel().solve(
            s.perception_age,
            s.t_dispatch_to_admission,
            self.machine.chunk_inference_latency,
            s.t_plan_validate,
            self.renewal_period,
            s.t_lease,
            self.interference_tail,
        )


class JerkLimitedStopScenario(BaseScenario):
    """A robot brakes gradually after a delay.

    Jerk limits how quickly deceleration can rise. The stopping distance in ``result`` includes
    travel before braking starts. A short stop may end before the brakes ever reach full force. In
    WarehouseArmStallStop the arm travels 82 mm during the 82 ms delay and another 137.5 mm under
    braking, for 219.5 mm in all.

    Notes
    -----
    Equation: distance = speed × delay + area under the braking speed curve.

    Assumptions: The robot coasts during the delay and ramps braking symmetrically. Without an
    explicit jerk limit, the reference polynomial stop sets the peak jerk at the reference speed or,
    by default, the entry speed. Site margins add to the required clearance.

    Excludes: Changing traction and steering during braking.

    References
    ----------
    Derivation: ``JerkLimitedStopModel`` computes stopping distance in millimeters and optional
    admissible entry speed in meters per second. Integrate the speed while deceleration rises, holds
    if possible, and falls.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.WarehouseArmStallStop
    >>> value = case.result.required_distance
    >>> print(f"{value:.3g~}")
    220 mm
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    speed: Quantity  # entry speed in m/s
    deceleration: Quantity  # positive braking limit in m/s²
    delay: Optional[Quantity] = None  # time before braking begins
    jerk: Optional[Quantity] = None  # maximum change in acceleration per second in m/s³
    jerk_reference_speed: Optional[Quantity] = None  # speed used to infer the jerk bound
    clear_distance: Optional[Quantity] = None  # override for the site's clear path length
    site: Optional[Any] = None  # EmbodiedSiteScenario

    @property
    def d_clear(self) -> Optional[Quantity]:
        """Clear path length in the supplied distance units, if known.

        Equation: use explicit clearance first, then site clearance, otherwise None.
        """
        if self.clear_distance is not None or self.site is None:
            return self.clear_distance
        return self.site.d_clear

    @property
    def result(self):
        """Stopping distance in mm and optional entry speed limit in m/s.

        Equation: distance = speed × delay + area under the braking speed curve.
        """
        from ...solvers import JerkLimitedStopModel

        loc = None if self.site is None else self.site.delta_loc
        margin = None if self.site is None else self.site.delta_margin
        return JerkLimitedStopModel().solve(
            self.speed, self.deceleration, self.jerk, self.jerk_reference_speed, self.delay, self.d_clear, loc, margin
        )


class SpillLimitedStopScenario(BaseScenario):
    """A robot carries an open cup and must stop without spilling.

    Braking raises the liquid along one wall. A wider cup needs gentler braking for the same gap
    below the rim. The stop in ``result`` uses the liquid limit directly. If it exceeds the
    mechanical limit in ``free_stop``, the brakes cannot deliver that deceleration.

    Notes
    -----
    Equation: spill limit on deceleration = gravity × gap below rim / inner radius.

    Assumptions: The surface follows steady acceleration. Supply a clear path through
    ``free_stop``. The main stop derives its jerk limit from entry speed and spill deceleration.

    Excludes: Waves, transient sloshing and the site's localization and physical margins.

    References
    ----------
    Derivation: ``SpillLimitedStopModel`` computes spill limit in meters per second squared and
    stopping distance in millimeters. Only ``reused_jerk_stop_distance`` keeps the original
    jerk limit. It counts braking travel alone, without the initial delay.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.WarehouseArmOpenMugStop
    >>> value = case.result.spill_deceleration
    >>> print(f"{value:.3g~}")
    2.45 m / s ** 2
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    free_stop: JerkLimitedStopScenario  # braking profile without a spill constraint
    inner_radius: Quantity  # distance from cup center to wall
    freeboard: Quantity  # vertical gap from liquid surface to rim

    @property
    def result(self):
        """Spill limit in meters per second squared and stopping distance in millimeters.

        Equation: spill limit on deceleration = gravity × gap below rim / inner radius.
        """
        from ...solvers import SpillLimitedStopModel

        f = self.free_stop
        return SpillLimitedStopModel().solve(
            f.speed, f.deceleration, f.result.jerk, f.delay, f.d_clear, self.inner_radius, self.freeboard
        )


class TrajectoryDeadlinesScenario(BaseScenario):
    """A controller waits for a replacement trajectory as the robot approaches a stopping point.

    It must leave time for a brake command to take effect. Compare the preferred and latest
    admission times in ``result``. Even a brief extra wait consumes clear path at cruise speed.

    Notes
    -----
    Equation: last admission = braking commitment time − controller response time.

    Assumptions: From the blend deadline the robot cruises until braking begins, then
    travels the supplied braking distance. The admission deadline allows for controller response.

    Excludes: Moving obstacles, the stop's separate initial delay and both site margins.

    References
    ----------
    Derivation: ``TrajectoryDeadlinesModel`` computes admission deadlines in milliseconds and
    remaining clearance in millimeters. Subtract the control tick, bus delay and brake onset time
    from commitment.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.WarehouseArmCommitmentSchedule
    >>> value = case.response
    >>> print(f"{value:.3g~}")
    22 ms
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    machine: Any  # MobileManipulator
    site: Any  # EmbodiedSiteScenario
    stop: JerkLimitedStopScenario
    request_delay: Quantity  # time until the replacement request
    latency_target: Quantity  # desired request-to-admission time
    schedule_slack: Quantity  # extra time allowed for scheduling
    blend: Quantity  # deadline for joining trajectories
    commit: Quantity  # instant braking must begin
    late_wait: Quantity  # additional time spent waiting

    @property
    def response(self) -> Quantity:
        """Decision-to-brake-onset delay in ms, summing tick, bus, and brake-onset delays.

        Equation: control tick + bus delay + brake onset delay.
        """
        s = self.site
        return (s.t_tick + s.t_bus + s.t_brake_onset).to("ms")

    @property
    def result(self):
        """Admission deadlines in milliseconds and remaining clearance in millimeters.

        Equation: last admission = braking commitment time − controller response time.
        """
        from ...solvers import TrajectoryDeadlinesModel

        rm, st = self.machine, self.stop.result
        return TrajectoryDeadlinesModel().solve(
            rm.chunk_step,
            rm.chunk_horizon,
            (1 / rm.chunk_rate).to("ms"),
            self.request_delay,
            self.latency_target,
            self.schedule_slack,
            self.response,
            self.blend,
            self.commit,
            st.stop_time,
            st.scurve_travel,
            self.stop.speed,
            self.stop.d_clear,
            self.late_wait,
        )


class SeamBridgeScenario(BaseScenario):
    """Successive plans disagree about how fast a joint should be turning.

    Closing the gap in a servo tick demands a sharp change in torque. Compare that correction with
    the smoother bridge in ``result``. A motor can have enough torque yet fail to change it quickly
    enough.

    Notes
    -----
    Equation: mean acceleration = velocity gap / correction duration.

    Assumptions: The bridge follows a fifth-degree polynomial. Its torque, torque rate and limit
    checks use only reflected rotor inertia. Loaded inertia affects only ``loaded_step_torque``.

    Excludes: Flexibility and tracking errors.

    References
    ----------
    Derivation: ``SeamBridgeModel`` computes torque in newton-meters and torque rate in
    newton-meters per second. Multiply acceleration by inertia for torque and its time derivative by
    inertia for torque rate.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.PandaClassJointSeamBridge
    >>> value = case.result.torque_rate
    >>> print(f"{value:.3g~}")
    88.1 m * N / s
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    joint: Any  # an Actuators.PandaClassJoint entry
    machine: Any  # MobileManipulator
    velocity_gap: Quantity  # joint speed mismatch in rad/s
    tick: Quantity  # duration of a servo update
    bridge_duration: Quantity  # time to smooth the speed change
    loaded_inertia: Optional[Quantity] = None  # inertia at the joint in kg m²

    @property
    def result(self):
        """Torque in newton-meters and torque rate in newton-meters per second.

        Equation: mean acceleration = velocity gap / correction duration.
        """
        from ...solvers import SeamBridgeModel

        j = self.joint
        return SeamBridgeModel().solve(
            j.gear_ratio,
            j.rotor_inertia,
            j.rated_torque,
            j.peak_torque,
            self.machine.arm.joint_torque_rate_limit,
            self.velocity_gap,
            self.tick,
            self.bridge_duration,
            self.loaded_inertia,
        )


class ShoulderSwingScenario(BaseScenario):
    """A shoulder joint swings a load from rest to rest at full reach.

    Gravity consumes part of the torque before the arm starts moving. Read ``result`` for the swing
    time. A longer arm increases both the holding torque and the inertia of the payload.

    Notes
    -----
    Equation: holding torque = payload mass × gravity × reach.

    Assumptions: The payload acts at full horizontal reach. The speed check follows the timing
    calculation.

    Excludes: Link mass, changes in leverage and a cruise phase at the speed limit.

    References
    ----------
    Derivation: ``ShoulderSwingModel`` computes holding torque in newton-meters and swing duration
    in milliseconds. Add payload mass times reach squared to reflected motor inertia. Divide
    torque left after supporting the load by this inertia to find lifting acceleration. Gravity
    helps braking. The smallest of the lifting, braking and joint limits sets acceleration.
    Torque rate divided by inertia limits jerk, so acceleration takes time to rise and fall.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.WarehouseArmShoulderSwing
    >>> value = case.result.jerk_limited_time
    >>> print(f"{value:.3g~}")
    529 ms
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    machine: Any  # MobileManipulator
    joint: Any  # an Actuators.PandaClassJoint entry
    swing: Quantity  # angular travel in radians

    @property
    def reach(self) -> Quantity:
        """Full planar arm reach in m, adding upper-arm and forearm lengths.

        Equation: upper arm length + forearm length.
        """
        arm = self.machine.arm
        return (arm.upper_arm_length + arm.forearm_length).to("m")

    @property
    def result(self):
        """Holding torque in newton-meters and swing duration in milliseconds.

        Equation: holding torque = payload mass × gravity × reach.
        """
        from ...solvers import ShoulderSwingModel

        arm = self.machine.arm
        return ShoulderSwingModel().solve(
            arm.payload_capacity,
            self.reach,
            arm.max_torque,
            self.joint.reflected_inertia,
            self.swing,
            arm.joint_acceleration_limits[1],
            arm.joint_velocity_limits[1],
            arm.joint_torque_rate_limit,
        )


class DynamicWindowScenario(BaseScenario):
    """A mobile robot chooses its next speed on a path with limited clearance.

    In ``result``, ``half_width`` limits the change from the current speed, which you supply
    separately. A reachable speed must also stay at or below ``admissible_speed`` to leave room
    to stop.

    Notes
    -----
    Equation: reachable speed change = maximum acceleration × renewal period.

    Assumptions: Braking starts immediately at constant deceleration.

    Excludes: Reaction delay and gradual brake buildup.

    References
    ----------
    Derivation: ``DynamicWindowModel`` computes reachable speed change and braking speed limit in
    meters per second. Set speed squared divided by twice the braking deceleration equal to clear
    distance.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.WarehouseBaseDynamicWindow
    >>> value = case.result.half_width
    >>> print(f"{value:.3g~}")
    0.1 m / s
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    machine: Any  # MobileManipulator
    site: Any  # EmbodiedSiteScenario

    @property
    def result(self):
        """Reachable speed change and braking speed limit in meters per second.

        Equation: reachable speed change = maximum acceleration × renewal period.
        """
        from ...solvers import DynamicWindowModel

        b = self.machine.base
        return DynamicWindowModel().solve(
            b.max_acceleration,
            (1 / self.machine.chunk_rate).to("ms"),
            self.site.d_clear,
            self.site.a_brake,
            b.max_velocity,
        )


class StaleAnchorScenario(BaseScenario):
    """A moving arm receives a plan that starts at an old joint angle.

    The joint kept turning while the planner worked. Read ``result`` for the missing angle and tool
    travel. A longer arm magnifies the same angular error at the tool.

    Notes
    -----
    Equation: missed arc length = arm reach × angular speed × delay.

    Assumptions: The joint turns at constant speed with both links extended.

    Excludes: Controller response and actual backward motion.

    References
    ----------
    Derivation: ``StaleAnchorModel`` computes pose mismatch in radians and tool arc length in
    millimeters. Convert the missed rotation to radians before multiplying by reach.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.WarehouseArmStaleAnchor
    >>> value = case.result.gap
    >>> print(f"{value:.3g~}")
    0.04 rad
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    machine: Any  # MobileManipulator
    joint_speed: Quantity  # angular velocity in rad/s
    delay: Quantity  # time from sampling to replacement

    @property
    def result(self):
        """Pose mismatch in radians and tool arc length in millimeters.

        Equation: missed arc length = arm reach × angular speed × delay.
        """
        from ...solvers import StaleAnchorModel

        arm = self.machine.arm
        return StaleAnchorModel().solve(self.joint_speed, self.delay, arm.upper_arm_length + arm.forearm_length)
