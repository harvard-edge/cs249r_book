"""Start with ``PackagingCellScenario`` to divide the space before a stop line between reaction,
braking and reserve. The other cases size a fleet trial, choose a spring for latch contact and
count the time lost to an aisle speed restriction.
"""

from __future__ import annotations
from typing import Any, Optional
from ....core.types import Quantity
from ....core.units import Q_
from ..base import BaseScenario


class PackagingCellScenario(BaseScenario):
    """A packaging carriage must brake before a stop line.

    The carriage keeps moving while the camera, processor, bus and brake respond. The speed
    ceiling reserves clearance beyond the stop, so a positive ``remaining`` alone does not prove
    the reserve fits. Check ``result.spare`` after all allowances.

    Notes
    -----
    Equation: speed times delay plus speed squared divided by twice the deceleration must fit
    within clearance less reserve.

    Assumptions: Delay components add serially and braking deceleration is constant and
    positive.

    Excludes: Measured actuator dynamics, traction variation, threshold validation, and a safety
    certification.

    References
    ----------
    Derivation: ``StoppingBudgetModel`` computes stopping distance in meters and speed ceiling
    in m/s.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> scenario = Scenarios.PackagingCellTransit
    >>> value = scenario.delay
    >>> str(value.units)
    'ms'
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    mass: Quantity  # total moving mass, including the load
    speed: Quantity  # approach speed in m/s
    clearance: Quantity  # distance to the stop line
    reserve: Quantity  # allocated uncertainty and clearance reserve
    deceleration: Quantity  # braking lower bound after the delay
    exposure: Quantity  # event to usable frame
    processing: Quantity  # transfer, inference, scheduling, and admission
    bus: Quantity  # admitted command to brake-driver delivery
    onset: Quantity  # delivery to full assumed deceleration
    check_rate: Optional[Quantity] = None  # checks per second
    force_limit: Optional[Quantity] = None  # force threshold (N)
    temperature_trip: Optional[Quantity] = None  # temperature cutoff (degrees Celsius)
    stall_timeout: Optional[Quantity] = None  # allowed stall duration (ms)
    bus_trip: Optional[Quantity] = None  # overvoltage threshold (V)

    @property
    def delay(self) -> Quantity:
        """Total allocated pre-brake latency in milliseconds, summing exposure, processing, bus,
        and onset.

        Equation: exposure plus processing, bus and brake onset times.
        """
        return (self.exposure + self.processing + self.bus + self.onset).to("ms")

    @property
    def stop_budget(self) -> Quantity:
        """Usable stopping clearance after physical reserve, in millimeters.

        Equation: clearance minus reserve.
        """
        return (self.clearance - self.reserve).to("mm")

    @property
    def result(self):
        """Stopping distance in meters and speed ceiling in m/s.

        Equation: speed times delay plus speed squared divided by twice the deceleration must
        fit within clearance less reserve.
        """
        from ...solvers import StoppingBudgetModel

        return StoppingBudgetModel().solve(
            self.speed, self.delay, self.deceleration, self.clearance, physical_margin=self.reserve
        )

    @property
    def remaining(self) -> Quantity:
        """Distance to the line in mm before deducting the reserve.

        Equation: clearance minus delay and braking travel.
        """
        return (self.clearance - self.result.stop_distance).to("mm")

    @property
    def deficit(self) -> Quantity:
        """Travel beyond the line in mm, negative for a stop short of the line.

        Equation: delay and braking travel minus clearance.
        """
        return (self.result.stop_distance - self.clearance).to("mm")

    @property
    def kinetic_energy(self) -> Quantity:
        """Kinetic energy of the loaded carriage in joules.

        Equation: half the moving mass times speed squared.
        """
        from ....physics.robotics.actuation import calc_kinetic_energy

        return calc_kinetic_energy(self.mass, self.speed).to("J")

    @property
    def root_terms(self):
        """Speed ceiling terms in m/s, m²/s² and m/s, respectively.

        Equation: for deceleration a, delay t and usable distance d, return a t, twice a d and
        the square root of their sum after squaring a t.
        """
        a_tau = (self.deceleration * self.delay).to("m/s")
        two_a_d = (2 * self.deceleration * self.stop_budget).to("m**2/s**2")
        return a_tau, two_a_d, ((a_tau**2 + two_a_d) ** 0.5).to("m/s")


class ShieldCoverageBillScenario(BaseScenario):
    """A fleet logs no hazardous proposals during a trial.

    More hours without a hazardous proposal lower the upper bound on the proposal rate.
    ``result.required_coverage`` gives the fraction the shield must catch at that exposure. For
    the supplied coverage, ``result.coverage_trials`` counts independent tests with no misses
    and ``result.exposure_needed`` gives the fleet hours needed. The target must exceed the rate
    of faults that bypass the shield.

    Notes
    -----
    Equation: residual rate equals proposal rate times missed fraction plus common-cause rate.

    Assumptions: Hazardous proposals arrive at a constant Poisson rate. Common failures
    bypass the shield.

    Excludes: Trials with hazardous proposals. The solver ignores ``hazardous_proposals``.

    References
    ----------
    Derivation: ``ShieldCoverageBillModel`` computes fleet exposure in hours and required shield
    trials.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> scenario = Scenarios.ShieldCoverageBill
    >>> value = scenario.result
    >>> type(value).__name__
    'ShieldCoverageBillResult'
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    fleet_units: int  # machines under observation
    cycle_days: Quantity  # observation period in days
    hours_per_day: Quantity  # operating hours per unit per calendar day
    coverage: float  # class-specific interception coverage
    common_cause_rate: Quantity  # hardware and common-cause residual, per hour
    target_rate: Quantity  # system hazard target, per hour
    confidence: float  # confidence level as a fraction
    hazardous_proposals: int = 0  # metadata only, the calculation assumes no events

    @property
    def result(self):
        """Fleet exposure in hours and required shield trials.

        Equation: residual rate equals proposal rate times missed fraction plus common-cause
        rate.
        """
        from ...solvers import ShieldCoverageBillModel

        return ShieldCoverageBillModel().solve(
            self.fleet_units,
            self.cycle_days,
            self.hours_per_day,
            self.coverage,
            self.common_cause_rate,
            self.target_rate,
            self.confidence,
        )


class LatchSeriesSpringScenario(BaseScenario):
    """An arm presses a latch through a spring.

    A softer spring lets the arm travel farther before force reaches the limit. The spring needs
    room to compress, and a driven arm can keep adding energy after a coasting arm would have
    stopped. Read ``spring_stiffness_max`` for the stiffest added spring that fits the force
    budget.

    Notes
    -----
    Equation: the reciprocal of combined stiffness is the sum of the reciprocal latch and spring
    stiffnesses.

    Assumptions: The declared latch force budget, tripwire force, response delay, and effective
    arm mass describe one contact model.

    Excludes: Nonlinear material response, damping uncertainty, contact geometry variation, and
    certified human-contact safety.

    References
    ----------
    Derivation: ``spring_stiffness_max`` follows from adding spring deflections under a common
    force.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> scenario = Scenarios.WarehouseLatchSeriesSpring
    >>> value = scenario.arm_deceleration
    >>> str(value.units)
    'm/s²'
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    site: Any  # EmbodiedSiteScenario (latch stiffness, floor, tripwire, speeds)
    machine: Any  # EmbodiedMobileManipulator (arm effective contact mass)
    preload: Quantity = Q_(0.0, "N")  # initial spring force (N)

    def _profile(self, speed: Quantity, stiffness: Optional[Quantity] = None):
        from ....physics.robotics.stopping import calc_latch_contact_stopping_profile

        return calc_latch_contact_stopping_profile(
            approach_velocity=speed, latch_stiffness=stiffness, scenario=self.site
        )

    @property
    def arm_deceleration(self) -> Quantity:
        """Required arm deceleration in m/s² for the guarded rigid-plate latch approach.

        Equation: guarded speed squared divided by twice the stroke left after response.
        """
        return self._profile(self.site.v_latch_approach)["a_arm_needed"].to("m/s**2")

    @property
    def arm_deceleration_rigid_fast(self) -> Quantity:
        """Required arm deceleration in m/s² for the faster rigid-plate approach.

        Equation: fast speed squared divided by twice the stroke left after response.
        """
        return self._profile(self.site.v_latch_high)["a_arm_needed"].to("m/s**2")

    def _bound(self):
        from ....physics.robotics.actuation import calc_passive_compliance_stiffness_bound

        s = self.site
        return calc_passive_compliance_stiffness_bound(
            s.f_latch_limit, s.f_latch_tripwire, s.v_latch_high, s.t_contact_response, self.arm_deceleration
        )

    @property
    def driven_stroke(self) -> Quantity:
        """Post-tripwire driven stroke in millimeters from the passive-compliance bound.

        Equation: fast speed times response delay plus fast speed squared divided by twice the
        guarded deceleration.
        """
        return self._bound()[1].to("mm")

    @property
    def series_stiffness_max(self) -> Quantity:
        """Maximum effective series stiffness in N/m under the declared force budget.

        Equation: force limit minus trip force, divided by driven stroke.
        """
        return self._bound()[0].to("N/m")

    @property
    def spring_stiffness_max(self) -> Quantity:
        """Maximum added spring stiffness in N/m that realizes the effective series bound with the
        latch plate.

        Equation: the stiffness ceiling sets a minimum combined compliance. Subtract latch
        compliance from that minimum and invert the remainder.
        """
        from ....physics.robotics.learning import calc_complementary_series_stiffness

        return calc_complementary_series_stiffness(self.series_stiffness_max, self.site.k_latch).to("N/m")

    @property
    def spring_stroke(self) -> Quantity:
        """Spring deflection in millimeters at the declared force ceiling after subtracting
        preload.

        Equation: force limit minus preload, divided by spring stiffness.
        """
        return ((self.site.f_latch_limit - self.preload) / self.spring_stiffness_max).to("mm")

    def coasting_peak(self, stiffness: Quantity, speed: Quantity) -> Quantity:
        """Peak coasting contact force in newtons from speed, effective arm mass, stiffness, and
        tripwire force.

        Equation: take the square root of trip force squared plus effective mass times stiffness
        times speed squared.
        """
        from ....physics.robotics.actuation import calc_coasting_contact_peak_force

        return calc_coasting_contact_peak_force(
            speed, self.machine.arm_effective_contact_mass, stiffness, self.site.f_latch_tripwire
        ).to("N")

    @property
    def coasting_rigid_guarded(self) -> Quantity:
        """Peak coasting force in newtons for the guarded approach against the rigid plate.

        Equation: use guarded speed and latch stiffness in the coasting force relation.
        """
        return self.coasting_peak(self.site.k_latch, self.site.v_latch_approach)

    @property
    def coasting_rigid_fast(self) -> Quantity:
        """Peak coasting force in newtons for the fast approach against the rigid plate.

        Equation: use fast speed and latch stiffness in the coasting force relation.
        """
        return self.coasting_peak(self.site.k_latch, self.site.v_latch_high)

    @property
    def coasting_spring_fast(self) -> Quantity:
        """Peak coasting force in newtons for the fast approach with the bounded effective
        stiffness.

        Equation: use fast speed and the combined stiffness limit in the coasting force
        relation.
        """
        return self.coasting_peak(self.series_stiffness_max, self.site.v_latch_high)

    @property
    def spring_fast_profile(self):
        """Fast approach with the spring, including required deceleration in m/s².

        Equation: compute the fast stop with the combined stiffness limit in place of latch
        stiffness.
        """
        return self._profile(self.site.v_latch_high, self.series_stiffness_max)


class RestrictedTransitScenario(BaseScenario):
    """A robot crosses the same aisle under a lower speed limit.

    The time cost depends on the reciprocal of speed. The fractional increase in travel time
    therefore exceeds the fractional speed cut. ``leg_time_added`` gives the extra time per
    trip.

    Notes
    -----
    Equation: multiply aisle length by the difference between the reciprocals of the restricted
    and normal speeds.

    Assumptions: Both speeds are positive and the same aisle length is used for both cases.

    Excludes: Acceleration, braking, turns, obstacles, and queuing along the aisle.

    References
    ----------
    Derivation: ``leg_time_added`` follows from constant-speed travel over equal distances.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> scenario = Scenarios.WarehouseRestrictedTransit
    >>> value = scenario.speed_cut
    >>> round(float(value), 3)
    0.231
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    site: Any  # EmbodiedSiteScenario (aisle speed, aisle length)
    restricted_speed: Quantity  # reduced travel speed (m/s)

    @property
    def speed_cut(self) -> float:
        """Fractional speed reduction relative to normal aisle speed.

        Equation: speed reduction / normal speed.
        """
        return float((1 - self.restricted_speed / self.site.v_aisle).to("").magnitude)

    @property
    def leg_time_nominal(self) -> Quantity:
        """Constant-speed aisle traversal duration in seconds at the normal speed.

        Equation: aisle length / normal speed.
        """
        return (self.site.aisle_length / self.site.v_aisle).to("s")

    @property
    def leg_time_restricted(self) -> Quantity:
        """Constant-speed aisle traversal duration in seconds at the restricted speed.

        Equation: aisle length / restricted speed.
        """
        return (self.site.aisle_length / self.restricted_speed).to("s")

    @property
    def leg_time_added(self) -> Quantity:
        """Restricted minus normal traversal duration, in seconds.

        Equation: restricted time minus normal time.
        """
        return (self.leg_time_restricted - self.leg_time_nominal).to("s")

    @property
    def time_increase(self) -> float:
        """Additional traversal duration divided by nominal duration, dimensionless.

        Equation: added time / normal time.
        """
        return float((self.leg_time_added / self.leg_time_nominal).to("").magnitude)
