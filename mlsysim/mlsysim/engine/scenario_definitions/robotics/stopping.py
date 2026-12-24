"""How much room a moving machine needs to stop.

Start with TravelDuringLatencyScenario for the distance covered before braking begins.
StoppingBudgetScenario adds the stop itself and the space reserved for uncertainty.
TractionLossScenario checks whether the wheels can deliver the planned deceleration.
SpeedStepScenario isolates the extra braking travel at a higher speed.
"""

from __future__ import annotations
from typing import Any, Optional
from ....core.types import Quantity
from ..base import BaseScenario


class StoppingBudgetScenario(BaseScenario):
    """A moving robot must stop before it runs out of clear space.

    The robot keeps moving while the controller reacts. Read ``result`` for the distance needed
    after adding braking travel and any site allowances. A second speed reading changes travel
    during the delay, while braking still starts at the original speed in this calculation.

    Notes
    -----
    Equation: StoppingBudgetModel adds delay travel to braking distance and compares the required
    space with available clearance. Braking travel includes the extra distance the robot
    covers while deceleration ramps up and down under a jerk limit.

    Assumptions: Supply a site or an explicit deceleration. Delay travel uses the mean of the
    endpoint speeds if both are given. Braking uses the initial speed. Site margins allow for
    localization error and protection.

    Excludes: Loss of grip, control failures and safety certification.

    References
    ----------
    Derivation: During the delay the robot travels at its average speed. Under uniform braking it
    then travels at half its initial speed on average. A jerk limit adds ramp travel, and tracking
    error and a closing pedestrian consume more clearance. See
    ``mlsysim.solvers.StoppingBudgetModel``.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.WarehouseAisleStopAtDriveLimit
    >>> str(case.a_brake)
    '2.0 m/s²'
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    speed: Quantity  # travel speed in m/s
    delay: Quantity  # time before braking
    deceleration: Optional[Quantity] = None  # default: the site's credible deceleration
    clear_distance: Optional[Quantity] = None  # default: the site's clear distance
    speed_at_delay_end: Optional[Quantity] = None  # second speed for delay travel only
    site: Optional[Any] = None  # EmbodiedSiteScenario
    added_delay: Optional[Quantity] = None  # extra time for a separate travel estimate
    jerk: Optional[Quantity] = None  # limit on the rate of change of acceleration (m/s³)
    tracking_bound: Optional[Quantity] = None  # tracking inset
    approach_speed: Optional[Quantity] = None  # approaching person

    @property
    def a_brake(self) -> Quantity:
        """Braking deceleration in the supplied units.

        Equation: use the explicit value if supplied, otherwise the site limit.
        """
        return self.site.a_brake if self.deceleration is None else self.deceleration

    @property
    def d_clear(self) -> Optional[Quantity]:
        """Available clearance in the supplied units, or None if unknown.

        Equation: use explicit clearance first, then site clearance if available.
        """
        if self.clear_distance is not None or self.site is None:
            return self.clear_distance
        return self.site.d_clear

    @property
    def result(self):
        """Stopping distances and clearance margins in meters.

        Equation: required space = reaction travel + constant-deceleration braking travel
        + jerk ramp travel (if limited) + site margins + tracking allowance + pedestrian travel
        during reaction and braking. The solver reports speed × ``added_delay`` separately.
        Increase ``delay`` to test whether a slower response still fits.
        """
        from ...solvers import StoppingBudgetModel

        loc = None if self.site is None else self.site.delta_loc
        margin = None if self.site is None else self.site.delta_margin
        return StoppingBudgetModel().solve(
            self.speed,
            self.delay,
            self.a_brake,
            self.d_clear,
            self.speed_at_delay_end,
            loc,
            margin,
            self.added_delay,
            self.jerk,
            self.tracking_bound,
            self.approach_speed,
        )


class TractionLossScenario(BaseScenario):
    """A robot rolls onto a floor with less grip.

    Only the weight on driven wheels supports the modeled braking force. Check ``result`` to see
    whether the planned deceleration still fits. A gentler stop may remain possible even when
    grip-limited braking distance changes.

    Notes
    -----
    Equation: TractionLossModel computes available deceleration as friction coefficient × gravity ×
    driven load fraction.

    Assumptions: The driven wheels carry the same fraction of the load on both level surfaces.

    Excludes: Slopes, transient wheel slip and active redistribution of load.

    References
    ----------
    Derivation: Friction limits braking force to the wheel load times the friction coefficient.
    Dividing by mass leaves acceleration. At equal speeds the braking distance varies inversely with
    this limit. See ``mlsysim.solvers.TractionLossModel``.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.HydraulicFluidSlickTraction
    >>> type(case.result).__name__
    'TractionLossResult'
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    mu_before: float  # original friction coefficient
    mu_after: float  # new friction coefficient
    deceleration: Quantity  # planned braking magnitude in m/s²
    drive_load_share: float = 1.0  # weight fraction on driven wheels

    @property
    def result(self):
        """Available deceleration in m/s² and the ratio of grip-limited stopping distances.

        Equation: grip-limited distance ratio = original friction coefficient / new coefficient.
        """
        from ...solvers import TractionLossModel

        return TractionLossModel().solve(self.mu_before, self.mu_after, self.deceleration, self.drive_load_share)


class TravelDuringLatencyScenario(BaseScenario):
    """A vehicle keeps moving while a command is in transit.

    Each extra moment of delay consumes more space at higher speed. Read ``distance`` for the travel
    before the command arrives. The optional remote delay bounds describe alternatives and leave
    this distance unchanged.

    Notes
    -----
    Equation: Travel = speed × latency.

    Assumptions: Speed is constant over the supplied delay interval.

    Excludes: Acceleration, stopping dynamics, and trajectory uncertainty.

    References
    ----------
    Derivation: Integrating a constant velocity over the delay gives the distance traveled.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.EmergencyBraking100kmh
    >>> str(case.distance)
    '2.7777777777777777 m'
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    speed: Quantity  # travel speed in m/s
    latency: Quantity  # time in transit
    remote_delay_low: Optional[Quantity] = None
    remote_delay_high: Optional[Quantity] = None

    @property
    def distance(self) -> Quantity:
        """Distance traveled in meters before the command arrives.

        Equation: speed × latency.
        """
        return (self.speed * self.latency).to("meter")


class SpeedStepScenario(BaseScenario):
    """A robot operator raises the speed setting without changing the brakes.

    The robot moves faster and takes longer to slow down. Read ``result`` for the added braking
    distance expressed as an equivalent delay at the old speed. The comparison uses the original
    braking limit for both speeds.

    Notes
    -----
    Equation: SpeedStepModel divides the difference of squared speeds by twice the original
    deceleration to find extra braking travel.

    Assumptions: Both stops use the base deceleration throughout braking.

    Excludes: Reaction travel, site margins and any separate deceleration in the raised case.

    References
    ----------
    Derivation: Uniform braking gives distance proportional to speed squared at equal deceleration.
    Divide the extra distance by the original speed to express it as delay. See
    ``mlsysim.solvers.SpeedStepModel``.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.WarehouseBaseSpeedStep
    >>> type(case.result).__name__
    'SpeedStepResult'
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    base: StoppingBudgetScenario
    raised: StoppingBudgetScenario

    @property
    def result(self):
        """Extra braking travel in mm and equivalent delay in ms.

        Equation: equivalent delay = extra braking distance / original speed.
        """
        from ...solvers import SpeedStepModel

        return SpeedStepModel().solve(self.base.speed, self.raised.speed, self.base.a_brake)
