"""How a robot’s motors, battery and moving parts constrain a command.

Start with ``FreshnessProfileScenario`` to follow a grasp from camera exposure to motion. The
braking and drive cases connect current to wheel force and bus voltage. The joint cases trade gear
reduction against inertia and heat. The last cases ask what a run of successful stops establishes
and how much farther a robot moves when vision slows down.
"""

from __future__ import annotations
from typing import Any, List, Optional, Tuple
from ....core.types import Quantity
from ..base import BaseScenario


class FreshnessProfileScenario(BaseScenario):
    """A gripper reaches for an object moving on a conveyor.

    The belt keeps moving while the camera exposes the image and the controller issues a command.
    Compare the deadline in ``result`` with the whole pipeline’s tail latency because adding stage
    percentiles does not give the percentile of the total. The example allows 60.0 ms, but the
    end-to-end latency supplied in ``system_p999`` is 68.4 ms.

    Notes
    -----
    Equation: ``FreshnessProfileModel`` computes grasp deadline in ms and travel in mm. Deadline =
    (grasp tolerance − initial error) / conveyor speed.

    Assumptions: Motion continues at belt speed until the gripper starts moving.

    Excludes: Prediction and a joint distribution of stage delays.

    References
    ----------
    Implementation reference: ``mlsysim.solvers.FreshnessProfileModel``.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.WristCameraGraspAgeProfile
    >>> type(case.result).__name__
    'FreshnessProfileResult'
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    site: Any  # EmbodiedSiteScenario (conveyor speed, tolerance, initial error)
    stages: List[Tuple[str, Quantity, Quantity, Quantity]]  # (stage, P50, P99, max)
    focus_stage: str  # the stage a benchmark reports
    system_p99: Quantity  # ms, for comparison only
    system_p999: Quantity  # end-to-end tail used for travel, ms

    @property
    def result(self):
        """Grasp deadline in ms and travel in mm.

        Equation: deadline = (grasp tolerance − initial error) / conveyor speed.
        """
        from ...solvers import FreshnessProfileModel

        return FreshnessProfileModel().solve(
            self.site.v_conveyor,
            self.site.grasp_tolerance,
            self.site.grasp_initial_error,
            self.stages,
            self.focus_stage,
            self.system_p999,
        )


class BrakingCeilingsScenario(BaseScenario):
    """A loaded robot must stop on a warehouse floor.

    Stronger motors help only while the tires grip and the base stays upright. In the example, peak
    torque and dry grip suffice. Without the center-of-gravity height and tipping arm,
    ``result.a_tip`` is unknown and ``passes`` is false. The inspected floor is a separate
    comparison.

    Notes
    -----
    Equation: ``BrakingCeilingsModel`` computes braking limits in meters per second squared.
    Torque-limited deceleration = wheel force / effective mass including rotating parts.

    Assumptions: Dry traction uses the driven wheels’ share of the weight. The inspected-floor
    estimate puts all the weight on those wheels.

    Excludes: Changing grip along the stopping path.

    References
    ----------
    Implementation reference: ``mlsysim.solvers.BrakingCeilingsModel``.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.WarehouseBaseBrakingCeilings
    >>> type(case.result).__name__
    'BrakingCeilingsResult'
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    site: Any  # EmbodiedSiteScenario

    @property
    def result(self):
        """Braking limits in meters per second squared.

        Equation: torque-limited deceleration = wheel force / effective mass including rotating
        parts.
        """
        from ...solvers import BrakingCeilingsModel

        rm = self.site.machine
        return BrakingCeilingsModel().solve(
            rm.loaded_mass,
            self.site.a_brake,
            rm.base.max_velocity,
            rm.drive_unit,
            rm.drive_wheel_count,
            rm.drive_current_limit,
            rm.drive_wheel_load_share_max,
            self.site.mu_dry,
            self.site.mu_inspected_floor,
            rm.drive_bus_battery_low,
            rm.cg_height,
            rm.tip_arm_stowed,
        )


class HubDriveElectricalScenario(BaseScenario):
    """A hub motor must build braking current on a low battery.

    Inductance slows the rise even before the wheel moves. The ramp estimate in ``result`` assumes
    current keeps rising at its initial rate, bus voltage divided by inductance. This
    understates the time because resistance slows the rise as current approaches bus voltage
    divided by resistance.

    Notes
    -----
    Equation: ``HubDriveElectricalModel`` computes initial ramp estimate in ms and short-circuit
    peak speed in rpm. Initial ramp time = inductance × requested current / bus voltage.

    Assumptions: The initial slope applies at rest.

    Excludes: Current controller delay and saturation.

    References
    ----------
    Implementation reference: ``mlsysim.solvers.HubDriveElectricalModel``.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.WarehouseBaseHubDriveElectrical
    >>> type(case.result).__name__
    'HubDriveElectricalResult'
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    site: Any  # EmbodiedSiteScenario

    @property
    def result(self):
        """Initial ramp estimate in ms and short-circuit peak speed in rpm.

        Equation: initial ramp time = inductance × requested current / bus voltage.
        """
        from ...solvers import HubDriveElectricalModel

        rm = self.site.machine
        return HubDriveElectricalModel().solve(
            rm.drive_unit, rm.drive_current_limit, rm.drive_bus_battery_low, self.site.t_brake_onset
        )


class GearedRotorScenario(BaseScenario):
    """A small motor rotor spins much faster than the link it drives.

    More reduction multiplies torque but also makes the rotor harder to accelerate from the link
    side. The matched ratio in ``result`` marks where further reduction starts to hurt acceleration.

    Notes
    -----
    Equation: ``GearedRotorModel`` computes reflected inertia in kg m² and matching gear ratio.
    Reflected inertia = rotor inertia × ratio squared.

    Assumptions: The transmission is rigid and lossless. Motor torque stays constant across ratios.
    Acceleration peaks when reflected rotor inertia equals load inertia.

    Excludes: Gear inertia and friction.

    References
    ----------
    Implementation reference: ``mlsysim.solvers.GearedRotorModel``.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.GearedRotorFlywheel
    >>> type(case.result).__name__
    'GearedRotorResult'
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    gear_ratio: float  # motor turns per output turn
    rotor_mass: Quantity  # g
    rotor_inertia: Quantity  # kg m²
    flywheel_radius: Quantity  # radius of the comparison solid flywheel
    load_inertia: Quantity  # kg m²

    @property
    def result(self):
        """Reflected inertia in kg m² and matching gear ratio.

        Equation: reflected inertia = rotor inertia × ratio squared.
        """
        from ...solvers import GearedRotorModel

        return GearedRotorModel().solve(
            self.gear_ratio, self.rotor_mass, self.rotor_inertia, self.flywheel_radius, self.load_inertia
        )


class GearRatioCostScenario(BaseScenario):
    """A joint holds the same load through several gear ratios.

    More reduction lowers motor current but raises the inertia seen at the output. In ``result``,
    the copper loss falls as fast as reflected inertia rises, leaving their product unchanged.

    Notes
    -----
    Equation: ``GearRatioCostModel`` computes winding loss in watts and reflected inertia in kg m².
    Motor torque = output torque / (ratio × efficiency), and loss scales with torque squared.

    Assumptions: Efficiency and winding resistance stay constant.

    Excludes: Gear losses that vary with speed.

    References
    ----------
    Implementation reference: ``mlsysim.solvers.GearRatioCostModel``.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.PandaClassJointGearRatios
    >>> type(case.result).__name__
    'GearRatioCostResult'
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    joint: Any  # ActuatorJoint (loss resistance, input inertia, gear ratio)
    motor: Any  # FramelessMotor
    output_torque: Quantity  # m N
    gear_efficiency: float  # fraction of input power transmitted
    ratios: List[int]  # candidate reductions

    @property
    def result(self):
        """Winding loss in watts and reflected inertia in kg m².

        Equation: motor torque = output torque / (ratio × efficiency), and loss scales with torque
        squared.
        """
        from ...solvers import GearRatioCostModel

        return GearRatioCostModel().solve(
            self.motor,
            self.joint.internal_resistance,
            self.joint.rotor_inertia,
            self.output_torque,
            self.gear_efficiency,
            self.ratios,
        )


class ThermalBurstScenario(BaseScenario):
    """A motor briefly draws more than its rated current.

    A warm winding reaches its limit sooner than a cold one. Check the periodic peak in ``result``
    because resting long enough to meet the average heat budget can still leave the peak above the
    working ceiling.

    Notes
    -----
    Equation: ``ThermalBurstModel`` computes heating times in seconds and peak winding temperature
    in kelvin. Burst heat input = current squared × resistance, and the thermal time constant equals
    thermal resistance × heat capacity.

    Assumptions: The winding has a uniform temperature and constant resistance. During rest it
    cools toward ambient with no current. For the periodic peak, the solver rounds the rest time
    from the average heat budget up to the next tenth of a second.

    Excludes: Hot copper’s increase in resistance.

    References
    ----------
    Implementation reference: ``mlsysim.solvers.ThermalBurstModel``. Implementation reference:
    ``mlsysim.physics.motors.calc_first_order_temperature``.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.PandaClassJointBurst
    >>> type(case.result).__name__
    'ThermalBurstResult'
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    joint: Any  # ActuatorJoint (loss resistance)
    motor: Any  # FramelessMotor (rated current)
    thermal_capacitance: Quantity  # J/K
    thermal_resistance: Quantity  # K/W
    ambient: Quantity  # °C
    limit: Quantity  # insulation rating
    ceiling: Quantity  # working ceiling below the rating
    burst_factor: float  # multiple of rated current
    burst_on: Quantity  # s

    def temperature(self, elapsed: Quantity, start: Quantity) -> Quantity:
        """Winding temperature in kelvin.

        Equation: temperature = equilibrium + (start − equilibrium) × exp(−elapsed time / time
        constant).
        """
        from ....physics.motors import calc_first_order_temperature

        r = self.result
        return calc_first_order_temperature(elapsed, start, r.asymptote, r.time_constant)

    @property
    def result(self):
        """Heating times in seconds and peak winding temperature in kelvin.

        Equation: burst heat input = current squared × resistance, and the thermal time constant
        equals thermal resistance × heat capacity.
        """
        from ...solvers import ThermalBurstModel

        return ThermalBurstModel().solve(
            self.motor.rated_current,
            self.joint.internal_resistance,
            self.thermal_capacitance,
            self.thermal_resistance,
            self.ambient,
            self.limit,
            self.ceiling,
            self.burst_factor,
            self.burst_on,
        )


class StallDeratingScenario(BaseScenario):
    """A robot holds a load with its joint at a standstill.

    Current still heats the winding, and hotter copper produces more heat at the same current. The
    sustainable hold in ``result`` uses the resistance at the temperature limit, so cold resistance
    can overstate capacity.

    Notes
    -----
    Equation: ``StallDeratingModel`` computes sustainable holding torque in N m and current in
    amperes. Allowable current = square root of (allowable heat loss / hot resistance).

    Assumptions: Temperature settles through a constant thermal resistance.

    Excludes: Short overloads and active cooling changes.

    References
    ----------
    Implementation reference: ``mlsysim.solvers.StallDeratingModel``.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.PandaClassElbowStall
    >>> type(case.result).__name__
    'StallDeratingResult'
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    joint: Any  # ActuatorJoint (gear ratio, loss resistance)
    motor: Any  # FramelessMotor (torque constant)
    hold_torque: Quantity  # m N
    gear_efficiency: float  # fraction of input power transmitted
    thermal_resistance: Quantity  # K/W
    ambient: Quantity  # °C
    limit: Quantity  # °C

    @property
    def result(self):
        """Sustainable holding torque in N m and current in amperes.

        Equation: allowable current = square root of (allowable heat loss / hot resistance).
        """
        from ...solvers import StallDeratingModel

        return StallDeratingModel().solve(
            self.hold_torque,
            self.joint.gear_ratio,
            self.gear_efficiency,
            self.motor.torque_constant,
            self.joint.internal_resistance,
            self.thermal_resistance,
            self.ambient,
            self.limit,
        )


class ContinuousDeratingScenario(BaseScenario):
    """A motor moves from a test bench into a hotter enclosure.

    Warmer air leaves less room for temperature rise, and a poorer heat path makes each watt more
    costly. The combined share in ``result`` falls with the square root of the remaining heat budget
    because current heats copper quadratically.

    Notes
    -----
    Equation: ``ContinuousDeratingModel`` computes fraction of continuous rating available after
    installation. Combined share = square root of (installed temperature margin / catalog margin /
    thermal resistance factor).

    Assumptions: Torque tracks current and winding resistance stays constant.

    Excludes: Transient overload and speed-dependent losses.

    References
    ----------
    Implementation reference: ``mlsysim.solvers.ContinuousDeratingModel``.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.SealedJointCatalogDerating
    >>> type(case.result).__name__
    'ContinuousDeratingResult'
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    ceiling: Quantity  # °C
    catalog_ambient: Quantity  # °C
    installed_ambient: Quantity  # °C
    thermal_resistance_factor: float  # installed theta relative to the catalog's

    @property
    def result(self):
        """Fraction of continuous rating available after installation.

        Equation: combined share = square root of (installed temperature margin / catalog margin /
        thermal resistance factor).
        """
        from ...solvers import ContinuousDeratingModel

        return ContinuousDeratingModel().solve(
            self.ceiling, self.catalog_ambient, self.installed_ambient, self.thermal_resistance_factor
        )


class DriveBusScenario(BaseScenario):
    """A robot’s drives and computer share a battery bus.

    A sudden current demand pulls voltage down, while braking returns energy and pushes voltage up.
    Check both extremes in ``result`` because a full battery helps with sag but leaves less room for
    returned energy.

    Notes
    -----
    Equation: ``DriveBusModel`` computes bus voltages in volts and braking energy in joules. Voltage
    sag = current step × bus resistance, and returned energy = kinetic energy × regenerated
    fraction.

    Assumptions: The capacitor-only case stores all returned energy in the link.

    Excludes: Battery charge acceptance and switching transients.

    References
    ----------
    Implementation reference: ``mlsysim.solvers.DriveBusModel``.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.WarehouseDriveBusStop
    >>> type(case.result).__name__
    'DriveBusResult'
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    site: Any  # EmbodiedSiteScenario (load step, deceleration)
    link_capacitance: Quantity  # μF
    regen_fraction: float  # share of kinetic energy returned to the bus
    candidate_resistor: Quantity  # Ω, for comparison only
    candidate_power: Quantity  # kW, for comparison only

    @property
    def result(self):
        """Bus voltages in volts and braking energy in joules.

        Equation: voltage sag = current step × bus resistance, and returned energy = kinetic energy
        × regenerated fraction.
        """
        from ...solvers import DriveBusModel

        rm = self.site.machine
        return DriveBusModel().solve(
            rm.loaded_mass,
            rm.base.max_velocity,
            self.site.a_brake,
            self.site.i_rail_transient,
            rm.drive_bus_resistance,
            rm.drive_bus_full_charge,
            rm.drive_bus_nominal,
            rm.drive_bus_battery_low,
            rm.drive_bus_uvlo,
            rm.brain_soc.tdp,
            rm.drive_bus_converter_efficiency,
            self.link_capacitance,
            rm.drive_bus_clamp,
            self.regen_fraction,
        )


class ZeroFailureScenario(BaseScenario):
    """A robot completes a test campaign without a failure.

    A rare failure can easily escape a short test. The exact upper bound in
    ``result.rate_upper_exact`` remains positive even with a perfect record, and higher confidence
    raises it. The simpler ``rate_upper`` approximates this bound for long runs.

    Notes
    -----
    Equation: ``ZeroFailureModel`` computes upper failure probability per trial and a trial count
    when given ``target_rate``. At the exact upper bound, the probability of success raised to the
    trial count equals the complement of the confidence level.

    Assumptions: Trials are independent with a common failure probability.

    Excludes: Shared faults and changes in operating conditions.

    References
    ----------
    Implementation reference: ``mlsysim.solvers.ZeroFailureModel``.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.CleanLoadedStopCampaign
    >>> type(case.result).__name__
    'ZeroFailureResult'
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    trials: int
    confidence: float  # confidence level as a fraction
    target_rate: Optional[float] = None  # a per-trial rate the campaign is meant to support

    @property
    def result(self):
        """Failure probability bounds per trial and, for a supplied target, trials needed.

        Equation: at the exact upper bound, the probability of success raised to the trial count
        equals the complement of the confidence level.
        """
        from ...solvers import ZeroFailureModel

        return ZeroFailureModel().solve(self.trials, self.confidence, self.target_rate)


class ThrottledStageScenario(BaseScenario):
    """A vision processor slows its clock while the robot keeps moving.

    A slower stage delays every observation it handles. The extra travel in ``result`` grows faster
    than the fractional clock cut because execution time varies inversely with frequency.

    Notes
    -----
    Equation: ``ThrottledStageModel`` computes added latency in ms and travel in mm. Added travel =
    speed × (full-speed time / clock fraction − full-speed time).

    Assumptions: The entire stage scales with clock frequency.

    Excludes: Memory stalls and queued frames.

    References
    ----------
    Implementation reference: ``mlsysim.solvers.ThrottledStageModel``.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.ThrottledNavigationBackbone
    >>> type(case.result).__name__
    'ThrottledStageResult'
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    site: Any  # EmbodiedSiteScenario (backbone time)
    clock_ratio: float  # throttled frequency divided by full frequency
    speed: Quantity  # m/s

    @property
    def result(self):
        """Added latency in ms and travel in mm.

        Equation: added travel = speed × (full-speed time / clock fraction − full-speed time).
        """
        from ...solvers import ThrottledStageModel

        return ThrottledStageModel().solve(self.site.t_backbone, self.clock_ratio, self.speed)
