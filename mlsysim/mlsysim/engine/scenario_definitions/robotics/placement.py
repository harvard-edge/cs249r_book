"""Start with ``SharedDramReadScenario`` to follow a control task waiting for memory on a busy
processor. Compare delays from contention, supply voltage loss and heat. The trace case
separates time spent observing the processor from time spent executing each check.
"""

from __future__ import annotations
from typing import Any, Dict, Optional
from ....core.types import Quantity
from ..base import BaseScenario


class SharedDramReadScenario(BaseScenario):
    """A control task waits behind camera and model reads in shared memory.

    The sensor snapshot may be small, yet it must wait for bytes already queued. Restricting the
    read to a channel stretches transfer time even if the snapshot stays the same size. Compare
    ``result.loaded_read`` with the time reserved for sensing.

    Notes
    -----
    Equation: divide queued camera, model and telemetry bytes by bandwidth and add row-switch
    delays. The snapshot then takes its own bytes divided by bandwidth. The sensing check
    compares the loaded read alone with the sensing allowance. The execution checks add it to
    sensing and computation.

    Assumptions: The selected channel bandwidth and row-switch penalty apply to known competing
    backlogs.

    Excludes: Controller scheduling details, cache hits and worst-case timing guarantees.

    References
    ----------
    Derivation: ``SharedDramReadModel`` computes loaded read time in microseconds and deadline
    comparison.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.WarehouseSharedDieLoadedRead
    >>> value = case.result
    >>> print(f"{value.loaded_read.m_as('microsecond'):.3f} microsecond")
    1.899 microsecond
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    site: Any  # EmbodiedSiteScenario: WCET, deadline, blocking, interference
    memory_tech: Any  # MemoryTier: t_rp, t_rcd, channel_width
    sense: Quantity  # the tick's sense allowance (the snapshot read happens here)
    compute_after_sense: Quantity  # constraint check and drive-frame staging
    tile_bytes: int  # model data queued ahead of the snapshot
    camera_bytes: int
    telemetry_bytes: int
    snapshot_bytes: int
    transaction_bytes: int
    bank_switches: int  # row changes charged to memory traffic
    one_channel: bool = False  # restrict bandwidth to a single channel

    @property
    def memory(self):
        """Memory configuration of the application processor, including bandwidth in bytes/s.

        Equation: use the memory attached to the machine's application processor.
        """
        return self.site.machine.brain_soc.memory

    @property
    def channels(self) -> int:
        """Rounded channel count from memory bus width divided by channel width.

        Equation: round bus width / channel width to the nearest integer.
        """
        return int(round((self.memory.bus_width / self.memory_tech.channel_width).to("").magnitude))

    @property
    def bank_switch_time(self) -> Quantity:
        """Row-switch penalty in ns, precharge plus activation time.

        Equation: precharge time plus row activation time.
        """
        return (self.memory_tech.t_rp + self.memory_tech.t_rcd).to("ns")

    @property
    def bandwidth(self) -> Quantity:
        """Available transfer rate in the hardware specification’s bandwidth units.

        Equation: use total bandwidth or divide it by channel count for a single channel.
        """
        bw = self.memory.bandwidth
        return bw / self.channels if self.one_channel else bw

    @property
    def result(self):
        """Loaded read time in microseconds and deadline comparison.

        Equation: loaded read = backlog transfer time + backlog row-switch delays + snapshot
        transfer time.
        """
        from ...solvers import SharedDramReadModel

        s = self.site
        return SharedDramReadModel().solve(
            tile_bytes=self.tile_bytes,
            camera_bytes=self.camera_bytes,
            telemetry_bytes=self.telemetry_bytes,
            snapshot_bytes=self.snapshot_bytes,
            transaction_bytes=self.transaction_bytes,
            bandwidth=self.bandwidth,
            bank_switches=self.bank_switches,
            bank_switch_time=self.bank_switch_time,
            sense=self.sense,
            compute_after_sense=self.compute_after_sense,
            wcet=s.enforcer_wcet,
            execution_ceiling=s.enforcer_deadline - s.enforcer_blocking - s.enforcer_interference,
        )


class StallShareScenario(BaseScenario):
    """Part of a control check slows down under contention.

    The rest of the check still runs at its usual speed. A large slowdown can fit the deadline
    if it affects a sufficiently short part of the original run. Use ``breakeven_share`` to find
    the largest fraction that can slow down.

    Notes
    -----
    Equation: divide the allowed fractional time increase by the slow path's fractional increase
    and cap the answer at the whole task.

    Assumptions: Only the affected part of the check stretches. Its duration multiplier is at
    least one.

    Excludes: Interactions between stalls, deadline interference, and measuring the slow-path
    fraction.

    References
    ----------
    Derivation: ``breakeven_share`` follows from splitting execution into slow and unaffected
    portions in ``calc_stall_share_breakeven``.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.WarehouseTickMshrStallShare
    >>> value = case.breakeven_share
    >>> round(value, 3)
    0.043
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    site: Any  # EmbodiedSiteScenario
    slowdown: float  # duration multiplier on the affected path
    bound: Optional[Quantity] = None  # execution allowance (microseconds)

    @property
    def budget(self) -> Quantity:
        """Time allowed for a check in microseconds.

        Equation: use the supplied bound or the site's worst-case execution time.
        """
        return (self.site.enforcer_wcet if self.bound is None else self.bound).to("us")

    @property
    def allowed_stretch(self) -> float:
        """Dimensionless allowed duration divided by unloaded execution time.

        Equation: budget / unloaded duration.
        """
        return float((self.budget / self.site.enforcer_unloaded).to("").magnitude)

    @property
    def breakeven_share(self) -> float:
        """Largest fraction of unloaded execution that can slow down and still fit.

        Equation: divide the allowed fractional increase by the fractional slowdown.
        The whole task fits if the slowdown is zero or the ratio reaches unity.
        """
        from ....physics import calc_stall_share_breakeven

        return calc_stall_share_breakeven(self.allowed_stretch, self.slowdown)

    @property
    def breakeven_stall(self) -> Quantity:
        """Microseconds of unloaded execution that can incur the specified slowdown.

        Equation: unloaded time × allowable affected fraction.
        """
        return (self.breakeven_share * self.site.enforcer_unloaded).to("us")


class RailDroopScenario(BaseScenario):
    """A processor draws a sudden surge of current.

    Resistance costs voltage throughout the step. Inductance adds a loss during the rise, so the
    same current change can slow the gates more if it arrives faster. Check
    ``delay_expansion_percent`` for the relative timing penalty.

    Notes
    -----
    Equation: voltage loss equals resistance times current change plus inductance times current
    change divided by rise time.

    Assumptions: Current slew is linear and lumped package resistance/inductance determine the
    voltage loss.

    Excludes: Regulator dynamics, decoupling-network resonance, and transistor-level timing
    simulation.

    References
    ----------
    Derivation: ``delay_expansion_percent`` follows from comparing gate delays at both voltages
    in ``calc_alpha_power_gate_delay_stretch``.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.PackageRailDroop
    >>> value = case.droop
    >>> print(f"{value:.3f~P}")
    138.000 mV
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    rail_voltage: Quantity  # nominal supply (V)
    inductance: Quantity  # package inductance (H)
    resistance: Quantity  # series resistance (ohms)
    delta_i: Quantity  # current increase (A)
    rise_time: Quantity  # duration of current ramp (s)
    threshold_voltage: Quantity  # transistor threshold (V)
    alpha: float  # gate delay exponent

    @property
    def inductive_droop(self) -> Quantity:
        """Inductive voltage loss in mV from inductance times current slew.

        Equation: inductance × current change / rise time.
        """
        from ....physics.robotics import calc_inductive_voltage_droop

        return calc_inductive_voltage_droop(self.inductance, self.delta_i / self.rise_time).to("mV")

    @property
    def resistive_droop(self) -> Quantity:
        """Resistive voltage loss in mV from current step times resistance.

        Equation: resistance × current change.
        """
        from ....physics.robotics import calc_voltage_droop

        return calc_voltage_droop(self.delta_i, self.resistance).to("mV")

    @property
    def droop(self) -> Quantity:
        """Combined inductive and resistive voltage loss in mV.

        Equation: inductive loss plus resistive loss.
        """
        return (self.inductive_droop + self.resistive_droop).to("mV")

    @property
    def drooped_voltage(self) -> Quantity:
        """Supply voltage after the modeled drop, in V.

        Equation: nominal supply minus total loss.
        """
        return (self.rail_voltage - self.droop).to("V")

    @property
    def delay_expansion_percent(self) -> float:
        """Increase in gate delay as a percentage of nominal delay.

        Equation: compare delay before and after the drop using delay proportional to voltage
        divided by (voltage minus threshold) raised to alpha.
        """
        from ....physics.robotics import calc_alpha_power_gate_delay_stretch

        return calc_alpha_power_gate_delay_stretch(
            nominal_voltage=self.rail_voltage,
            drooped_voltage=self.drooped_voltage,
            threshold_voltage=self.threshold_voltage,
            alpha=self.alpha,
        )["delay_expansion_percent"]


class ThermalThrottleScenario(BaseScenario):
    """A hot processor slows its clock during a control check.

    The same work takes longer at the lower frequency. Blocking time stays unchanged, and
    cooling to the restart threshold can take longer than the task itself. Check
    ``result.response_throttled`` against the deadline.

    Notes
    -----
    Equation: divide nominal execution cycles by the throttled frequency and add blocking and
    interference.

    Assumptions: The thermal solver uses a first-order temperature response and supplied
    clock/governor thresholds.

    Excludes: Measured governor scheduling, spatial temperature gradients, and universal
    real-time guarantees.

    References
    ----------
    Derivation: ``ThermalThrottleModel`` computes throttled response in microseconds and thermal
    recovery time.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.WarehouseSharedDieThermalThrottle
    >>> value = case.result
    >>> print(f"{value.response_throttled.m_as('microsecond'):.3f} microsecond")
    590.000 microsecond
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    site: Any  # EmbodiedSiteScenario: WCET, deadline, B + I, tick
    nominal_clock: Quantity  # cycles per second before throttling
    throttled_clock: Quantity  # cycles per second while hot
    time_constant: Quantity  # thermal response time (s)
    ambient: Quantity  # degC
    theta: Quantity  # junction-to-ambient, K/W
    quiet_power: Quantity  # low-load dissipation (W)
    loaded_power: Quantity  # active dissipation (W)
    trip: Quantity  # degC
    clear: Quantity  # degC

    @property
    def result(self):
        """Throttled response in microseconds and thermal recovery time.

        Equation: divide nominal execution cycles by the throttled frequency and add blocking
        and interference.
        """
        from ...solvers import ThermalThrottleModel

        s = self.site
        return ThermalThrottleModel().solve(
            wcet=s.enforcer_wcet,
            blocking_and_interference=s.enforcer_blocking + s.enforcer_interference,
            deadline=s.enforcer_deadline,
            tick=s.t_tick,
            nominal_clock=self.nominal_clock,
            throttled_clock=self.throttled_clock,
            time_constant=self.time_constant,
            ambient=self.ambient,
            theta=self.theta,
            quiet_power=self.quiet_power,
            loaded_power=self.loaded_power,
            trip=self.trip,
            clear=self.clear,
        )


class TickTraceScenario(BaseScenario):
    """A robot records control times before and after the processor warms up.

    A longer trace gives more chances to see a slow check. The cold and warm percentiles are
    supplied observations, so trace duration alone cannot establish a worst case. ``duration``
    gives the observation span.

    Notes
    -----
    Equation: multiply the tick count by the scheduled period.

    Assumptions: Every counted trace tick has the configured period. Percentile maps are
    supplied observations.

    Excludes: Estimating unseen tail probabilities or proving that observed maxima are worst-case
    bounds.

    References
    ----------
    Derivation: ``duration`` follows from counting scheduled periods.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.WarehouseRejectedPlacementTrace
    >>> value = case.duration
    >>> print(f"{value:.3f~P}")
    10000.000 s
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    site: Any  # EmbodiedSiteScenario
    ticks: int  # observed control periods
    cold: Dict[str, Quantity]  # percentile label -> execution time
    warm: Dict[str, Quantity]  # percentile label to execution time after warming

    @property
    def duration(self) -> Quantity:
        """Trace duration in seconds, tick count times configured tick period.

        Equation: tick count × tick period.
        """
        return (self.ticks * self.site.t_tick).to("s")

    @property
    def hours_minutes_seconds(self):
        """Rounded total duration split into integer hours, minutes, and seconds.

        Equation: round to whole seconds, extract whole hours, then whole minutes and leftover
        seconds.
        """
        total = int(round(self.duration.to("s").magnitude))
        h, rem = divmod(total, 3600)
        m, sec = divmod(rem, 60)
        return h, m, sec
