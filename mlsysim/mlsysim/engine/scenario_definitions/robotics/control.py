"""Start with ``GravityBiasedJointStopScenario`` to see how gravity changes the distance a tool
travels under braking. The torque projection limits a proposed command. The last cases count the
time spent checking a command and the motion possible between checks.
"""

from __future__ import annotations
from typing import Any, List, Optional, Tuple
from ....core.types import Quantity
from ..base import BaseScenario


class GravityBiasedJointStopScenario(BaseScenario):
    """A loaded arm joint brakes while lifting or lowering a tool.

    Gravity helps the brake on the way up and fights it on the way down. As gravity takes more
    of the motor's torque, the descending stop grows much longer than the estimate without
    gravity. Check ``tool_stop_descending`` for the longer stopping arc.

    Notes
    -----
    Equation: tool travel equals lever length times angular speed squared divided by twice the
    net angular deceleration.

    Assumptions: Single-joint inertia, lever arm, gravity bias, and available braking torque
    stay constant.

    Excludes: Multibody dynamics, torque slew, brake onset variation, and safety certification.

    References
    ----------
    Derivation: ``tool_stop_descending`` follows from constant angular deceleration and circular
    motion.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.LoadedArmJointGravityStop
    >>> value = case.tool_stop_descending
    >>> print(f"{value:.3f~P}")
    79.448 mm
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    machine: Any  # EmbodiedMachine: arm peak torque and TCP limit
    inertia: Quantity  # joint inertia with payload (kg m^2)
    lever: Quantity  # joint axis to tool point (m)
    joint_speed: Quantity  # approach speed of the joint (rad/s, as 1/s)
    bias_fraction: float  # share of peak torque gravity holds
    barrier_gain: Optional[Quantity] = None  # gamma (1/s)
    barrier_clearances: List[Quantity] = []  # clearances for braking torque estimates
    site: Optional[Any] = None  # EmbodiedSiteScenario: approach speed and pre-brake delay

    @property
    def torque_limit(self) -> Quantity:
        """Configured joint peak torque in N m.

        Equation: use the arm's maximum torque.
        """
        return self.machine.arm.max_torque.to("N*m")

    @property
    def bias(self) -> Quantity:
        """Constant gravitational bias torque in N m, specified fraction of peak torque.

        Equation: peak torque × gravity fraction.
        """
        return (self.torque_limit * self.bias_fraction).to("N*m")

    @property
    def torque_descending(self) -> Quantity:
        """Net descending braking torque in N m after subtracting gravity bias.

        Equation: peak torque minus bias.
        """
        return (self.torque_limit - self.bias).to("N*m")

    @property
    def torque_ascending(self) -> Quantity:
        """Net ascending braking torque in N m after adding gravity assistance.

        Equation: peak torque plus bias.
        """
        return (self.torque_limit + self.bias).to("N*m")

    def _alpha(self, torque) -> Quantity:
        if torque.to("N*m").magnitude <= 0:
            raise ValueError(f"Net braking torque must be positive; got {torque}")
        return (torque / self.inertia).to("1/s**2")

    @property
    def alpha_free(self) -> Quantity:
        """Unbiased constant angular deceleration in inverse seconds squared.

        Equation: peak torque / inertia.
        """
        return self._alpha(self.torque_limit)

    @property
    def alpha_descending(self) -> Quantity:
        """Descending constant angular deceleration in inverse seconds squared.

        Equation: descending net torque / inertia.
        """
        return self._alpha(self.torque_descending)

    @property
    def alpha_ascending(self) -> Quantity:
        """Ascending constant angular deceleration in inverse seconds squared.

        Equation: ascending net torque / inertia.
        """
        return self._alpha(self.torque_ascending)

    def stop_angle(self, alpha) -> float:
        """Joint stopping angle in radians at supplied positive angular deceleration.

        Equation: angular speed squared / (twice the deceleration).
        """
        return (self.joint_speed**2 / (2 * alpha)).to("").magnitude

    def tool_stop(self, alpha) -> Quantity:
        """Tool stopping arc length in mm at supplied angular deceleration.

        Equation: lever length × stop angle.
        """
        return (self.lever * self.stop_angle(alpha)).to("mm")

    @property
    def tool_stop_free(self) -> Quantity:
        """Tool stopping arc length in mm without gravity bias.

        Equation: lever length × unbiased stopping angle.
        """
        return self.tool_stop(self.alpha_free)

    @property
    def tool_stop_descending(self) -> Quantity:
        """Tool stopping arc length in mm when gravity opposes braking.

        Equation: lever length × descending stopping angle.
        """
        return self.tool_stop(self.alpha_descending)

    @property
    def tool_stop_ascending(self) -> Quantity:
        """Tool stopping arc length in mm when gravity assists braking.

        Equation: lever length × ascending stopping angle.
        """
        return self.tool_stop(self.alpha_ascending)

    @property
    def overrun(self) -> Quantity:
        """Extra descending stop travel in mm compared with the unbiased stop.

        Equation: descending travel minus unbiased travel.
        """
        return (self.tool_stop_descending - self.tool_stop_free).to("mm")

    @property
    def stop_time_descending(self) -> Quantity:
        """Descending joint stopping duration in ms.

        Equation: angular speed / descending deceleration.
        """
        return (self.joint_speed / self.alpha_descending).to("ms")

    @property
    def tcp_speed(self) -> Quantity:
        """Tool tangential speed in m/s at the specified lever arm.

        Equation: lever length × angular speed.
        """
        return (self.lever * self.joint_speed).to("m/s")

    def barrier_margin(self, clearance) -> float:
        """Kinetic barrier margin in radians at the supplied tool clearance.

        Equation: clearance / lever length minus descending stop angle.
        """
        return (clearance / self.lever).to("").magnitude - self.stop_angle(self.alpha_descending)

    def barrier_torque_demand(self, clearance) -> Quantity:
        """Signed lower bound on braking torque in N m for positive descending speed.

        Equation: subtract net descending torque × barrier gain × angular margin / joint speed
        from peak torque. Supply a barrier gain. A negative bound permits zero braking. A bound
        above peak exceeds the motor’s capacity.
        """
        h = self.barrier_margin(clearance)
        bound = (-self.bias + self.inertia * self.alpha_descending * (self.barrier_gain * h / self.joint_speed - 1)).to(
            "N*m"
        )
        return (-bound).to("N*m")

    @property
    def barrier_demands(self) -> List[Quantity]:
        """Signed braking torque bounds in N m, one per clearance.

        Equation: evaluate the braking demand in clearance order.
        """
        return [self.barrier_torque_demand(c) for c in self.barrier_clearances]

    @property
    def separation_person(self) -> Quantity:
        """Human approach travel in mm during reaction and descending joint stopping.

        Equation: approach speed × (reaction delay + stopping time).
        """
        return (self.site.v_human_approach * (self.site.tau_delay + self.stop_time_descending)).to("mm")

    @property
    def separation_reaction(self) -> Quantity:
        """Tool reaction travel in mm before braking begins.

        Equation: tool speed × reaction delay.
        """
        return (self.tcp_speed * self.site.tau_delay).to("mm")

    @property
    def separation_total(self) -> Quantity:
        """Total human, reaction, and stopping travel in mm before additional margins.

        Equation: person travel plus tool travel during reaction and braking.
        """
        return (self.separation_person + self.separation_reaction + self.tool_stop_descending).to("mm")

    @property
    def separation_person_share(self) -> float:
        """Dimensionless human-travel share of the separation total.

        Equation: person travel / total separation.
        """
        return (self.separation_person / self.separation_total).to("").magnitude


class TorqueHalfSpaceProjectionScenario(BaseScenario):
    """A controller must change a proposed torque to respect a joint constraint.

    The constraint limits a weighted sum of torques. Clipping each motor separately can still
    violate it. The nearest feasible command changes torque along the constraint normal. Inspect
    ``projection`` for the corrected command.

    Notes
    -----
    Equation: remove any positive excess along the normal by subtracting the normal times excess
    divided by its squared length.

    Assumptions: One linear half-space constrains Euclidean torque correction. Scalars represent
    N m.

    Excludes: Jointly enforcing actuator limits. Actuator_limit is descriptive and the
    projection is unconstrained otherwise.

    References
    ----------
    Derivation: ``projection`` follows from removing only the outward component with
    ``calc_cbf_qp_orthogonal_projection``.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.TwoJointTorqueProjection
    >>> value = case.projection
    >>> [round(item, 3) for item in value["u_projected"]]
    [1.5, 2.0]
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    proposal: List[float]  # proposed joint torques (N m)
    normal: List[float]  # weights in the torque inequality
    bound: float  # limit on weighted torque (N m)
    clamp: List[float]  # independently clipped torques (N m)
    actuator_limit: float  # descriptive motor limit (N m)

    @property
    def projection(self) -> dict:
        """Nearest feasible torque vector in N m and details of the correction.

        Equation: subtract the positive part of the breach times the normal divided by its
        squared length.
        """
        from ....physics.robotics import calc_cbf_qp_orthogonal_projection

        return calc_cbf_qp_orthogonal_projection(self.proposal, self.normal, self.bound)

    @staticmethod
    def _dot(a, b) -> float:
        return sum(x * y for x, y in zip(a, b))

    @property
    def proposal_value(self) -> float:
        """Proposed torque dot barrier normal, in N m.

        Equation: dot the normal with the proposal.
        """
        return self._dot(self.normal, self.proposal)

    @property
    def breach(self) -> float:
        """Proposal excess in N m, positive outside the allowed region.

        Equation: proposal value minus bound.
        """
        return self.proposal_value - self.bound

    @property
    def clamp_value(self) -> float:
        """Clamped torque dot barrier normal, in N m.

        Equation: dot the normal with the clamped torque.
        """
        return self._dot(self.normal, self.clamp)

    @property
    def clamp_penetration(self) -> float:
        """Excess after clipping in N m, positive if the constraint still fails.

        Equation: clamped value minus bound.
        """
        return self.clamp_value - self.bound

    @property
    def projected_value(self) -> float:
        """Projected torque dot barrier normal for checking the half-space inequality.

        Equation: dot the normal with the projected torque.
        """
        return self._dot(self.normal, self.projection["u_projected"])

    @staticmethod
    def angle_deg(u) -> float:
        """Planar angle in degrees from the first two torque components.

        Equation: take the quadrant-aware arctangent of the second component against the first.
        """
        import math

        return math.degrees(math.atan2(u[1], u[0]))


class CycleBudgetScenario(BaseScenario):
    """A robot must finish its permission check before a deadline.

    Every stage spends part of the same time allowance. A slow stage can consume the spare time
    of all the others even when each stage looks short in isolation. ``headroom`` gives the
    unused time.

    Notes
    -----
    Equation: subtract the sum of stage times from the deadline.

    Assumptions: The named stage budgets add sequentially and the stage list is nonempty.

    Excludes: Execution-time measurement, parallel overlap, and additional
    blocking/interference.

    References
    ----------
    Derivation: ``headroom`` follows from serial execution of the listed stages.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.WarehouseEnforcerCycleBudget
    >>> value = case.total
    >>> print(f"{value.m_as('microsecond'):.3f} microsecond")
    250.000 microsecond
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    site: Any  # EmbodiedSiteScenario: WCET, deadline, unloaded cycle
    stages: List[Tuple[str, Quantity]]  # stage names and time allocations (microseconds)

    @property
    def total(self) -> Quantity:
        """Sum of named stage time budgets in microseconds.

        Equation: add all listed durations.
        """
        return sum((q for _, q in self.stages), 0 * self.stages[0][1]).to("us")

    def stage(self, name: str) -> Quantity:
        """Named stage duration in microseconds.

        Equation: look up the named duration, taking the last entry for a repeated name.
        """
        return dict(self.stages)[name].to("us")

    @property
    def headroom(self) -> Quantity:
        """Microseconds left between the deadline and summed stage budgets.

        Equation: deadline minus total duration.
        """
        return (self.site.enforcer_deadline - self.total).to("us")

    def share(self, name: str) -> float:
        """Dimensionless named-stage share of total stage time.

        Equation: stage duration / total duration.
        """
        return (self.stage(name) / self.total).to("").magnitude


class HoldIntervalDriftScenario(BaseScenario):
    """A drive holds its last command until the next update.

    Motion continues between checks. A longer hold increases travel from the initial speed
    linearly, but the extra travel from acceleration grows quadratically. Use ``drift`` to
    estimate the travel bound.

    Notes
    -----
    Equation: add speed times hold time to half the acceleration times hold time squared.

    Assumptions: Speed and acceleration provide constant upper-bound terms throughout one
    held-command interval.

    Excludes: Jerk, direction reversal, and a proof that the supplied bounds hold.

    References
    ----------
    Derivation: ``drift`` follows from integrating the velocity bound over a hold.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.WarehouseBaseHoldDrift
    >>> value = case.drift
    >>> print(f"{value:.3f~P}")
    1.501 mm
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    speed: Quantity  # approach speed in m/s
    acceleration: Quantity  # acceleration bound (m/s²)
    period: Quantity  # command hold time (s)

    @property
    def drift(self) -> Quantity:
        """Millimeters traveled during a hold, constant-speed travel plus bounded-acceleration
        travel.

        Equation: speed × period plus half the acceleration times period squared.
        """
        return (self.speed * self.period + 0.5 * self.acceleration * self.period**2).to("mm")
