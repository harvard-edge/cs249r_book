"""How a robot drifts across an aisle and how hard it presses on a latch.

Start with ``HeadingDriftScenario`` to see how a steering error turns into a
deadline for correcting course. For contact, ``StiffContactScenario`` relates
position error to force. ``ForceTailScenario`` looks across repeated attempts
to see whether unusually hard pushes exceed the latch limit.
"""

from __future__ import annotations
import math as _math
from typing import Any
from ....core.types import Quantity
from ....core.units import Q_
from ..base import BaseScenario


class HeadingDriftScenario(BaseScenario):
    """A robot heads slightly toward the wall as it drives down a straight aisle.

    The squared angle error stays small even as the robot drifts closer to the wall.
    ``time_to_clearance`` gives the time available to steer back. In the example,
    a 1-degree error uses up the side clearance in 5.73 s after 8.59 m of travel.
    Slowing down buys time, but the robot travels the same distance before it
    reaches the wall.

    Notes
    -----
    Equation: At speed v and heading error θ, the robot drifts sideways by
    ``v t sin(θ)`` in time t. Set this drift equal to the side clearance.

    Assumptions: The robot holds its maximum speed and a constant heading.
    The angle gives a positive sideways speed toward the wall in question.

    Excludes: Steering corrections, acceleration, and changes in aisle width.

    References
    ----------
    Derivation: The path forms the hypotenuse of a right triangle. The side
    opposite the heading angle is the sideways drift.

    Examples
    --------

    >>> from mlsysim import Scenarios
    >>> scenario = Scenarios.AisleHeadingDrift
    >>> round(float(scenario.speed.magnitude), 4)
    1.5
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    machine: Any  # Drive base with a maximum speed in m/s.
    site: Any  # Side clearance and aisle length (m).
    heading_offset: Quantity  # Angle from the aisle axis toward the wall.

    @property
    def speed(self) -> Quantity:
        """The drive base sets the travel speed in meters per second.

        Equation: Travel speed = maximum base speed.
        """
        return self.machine.base.max_velocity

    @property
    def heading(self) -> float:
        """The heading error in radians sets the direction of travel.

        Equation: Convert the supplied angle from degrees to radians.
        """
        return _math.radians(self.heading_offset.to("degree").magnitude)

    @property
    def angular_mse(self) -> Quantity:
        """Mean squared heading error over the drive, in radians squared.

        Equation: The error stays constant, so its mean square is the angle squared.
        """
        return (Q_(self.heading, "radian") ** 2).to("radian**2")

    @property
    def time_to_clearance(self) -> Quantity:
        """Time in seconds until the robot uses up its side clearance.

        Equation: Time = side clearance / (speed × sin(heading error)).
        """
        return (self.site.side_clearance / (self.speed * _math.sin(self.heading))).to("s")

    @property
    def distance_to_clearance(self) -> Quantity:
        """Distance in meters along the slanted path when the robot reaches the wall.

        Equation: Path length = speed × time to clearance.
        """
        return (self.speed * self.time_to_clearance).to("m")

    @property
    def aisle_fraction(self) -> float:
        """Path length to the wall as a unitless fraction of the aisle length.

        Equation: Fraction = path length to the wall / aisle length.
        """
        return (self.distance_to_clearance / self.site.aisle_length).to("").magnitude


class StiffContactScenario(BaseScenario):
    """A robot tries to push a latch farther than the surface allows.

    Treat the contact like a spring. The stiffer the spring, the less position
    error the robot can tolerate. In the example, a 2 mm error commands 1000 N
    of force (``residual_force``). The latch reaches its force limit at just
    0.2 mm of compression (``limit_penetration``).

    Notes
    -----
    Equation: Hooke's law gives ``F = k x`` for stiffness k and compression x.

    Assumptions: Stiffness stays positive and constant. The entire position
    error compresses the spring.

    Excludes: Impact, damping, and limits on the force the motor can deliver.

    References
    ----------
    Derivation: Divide the force threshold by the spring stiffness to find
    how far the robot can press before it reaches that threshold.

    Examples
    --------

    >>> from mlsysim import Scenarios
    >>> scenario = Scenarios.StiffSurfaceResidual
    >>> round(float(scenario.residual_force.magnitude), 4)
    1000.0
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    site: Any  # Latch tripwire and structural force limit (N).
    stiffness: Quantity  # Contact force per unit of compression (N/m).
    residual: Quantity  # Position error into the surface (mm).

    @property
    def residual_force(self) -> Quantity:
        """Force in newtons that the position error commands.

        Equation: Force = stiffness × residual compression.
        """
        return (self.stiffness * self.residual).to("N")

    def penetration_at(self, force: Quantity) -> Quantity:
        """Compression in millimeters needed to produce the given force.

        Equation: Compression = force / stiffness.
        """
        return (force / self.stiffness).to("mm")

    @property
    def tripwire_penetration(self) -> Quantity:
        """Compression in millimeters that triggers the latch warning.

        Equation: Compression = tripwire force / stiffness.
        """
        return self.penetration_at(self.site.f_latch_tripwire)

    @property
    def limit_penetration(self) -> Quantity:
        """Compression in millimeters that brings the latch to its force limit.

        Equation: Compression = latch force limit / stiffness.
        """
        return self.penetration_at(self.site.f_latch_limit)


class ForceTailScenario(BaseScenario):
    """A robot presses the same latch repeatedly, sometimes much harder than usual.

    The mean tells us how hard the robot pushes on average. To check a
    hard push, ``tail_over_limit`` compares the supplied p99 force with the latch
    limit. Few pushes exceed p99. In the example, the mean is only 12 N, yet
    the p99 force of 115 N exceeds the 100 N limit by 15 N.

    Notes
    -----
    Equation: The signed excess is the p99 force minus the latch limit.
    The ratio of p99 force to mean force shows how large a hard push is
    relative to the average.

    Assumptions: Both forces summarize the same trials. The ratio assumes
    a positive mean.

    Excludes: Estimating the percentile from samples, counting overloads,
    and comparing forces with the warning tripwire.

    References
    ----------
    Derivation: Subtracting forces preserves the units of the latch rating.
    Dividing them cancels the units, so the ratio alone cannot tell whether
    the latch exceeds its rating.

    Examples
    --------

    >>> from mlsysim import Scenarios
    >>> scenario = Scenarios.LatchForceTail
    >>> round(float(scenario.tail_over_limit.magnitude), 4)
    15.0
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    site: Any  # Structural force limit of the latch (N).
    trials: int  # Number of attempts summarized by both forces.
    mean_force: Quantity  # Average push across attempts (N).
    p99_force: Quantity  # Upper percentile of push force (N).

    @property
    def tail_over_limit(self) -> Quantity:
        """Excess force in newtons. A negative value means the force stays below the limit.

        Equation: Excess = p99 force − latch force limit.
        """
        return (self.p99_force - self.site.f_latch_limit).to("N")

    @property
    def tail_over_mean(self) -> float:
        """The p99 force as a unitless multiple of the average force.

        Equation: Multiple = p99 force / mean force.
        """
        return (self.p99_force / self.mean_force).to("").magnitude
