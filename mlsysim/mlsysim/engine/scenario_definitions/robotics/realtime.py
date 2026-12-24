"""How a robot spends the time between sensing motion and acting on it.

Start with ``ResponseTimeScenario`` for the deadline on a single permission check.
``PhaseLagBudgetScenario`` translates delays into lost phase at the control loop's crossover
frequency. The bus scenarios count the time to reach the drives over CAN FD or EtherCAT.
``LeaseBudgetScenario`` connects the wait for a new command to the distance left for stopping.
"""

from __future__ import annotations
from typing import Any, Optional
from ....core.types import Quantity
from ..base import BaseScenario


class PhaseLagBudgetScenario(BaseScenario):
    """A controller samples a moving joint and holds each command until the next update.

    Sampling alone consumes part of the phase allowance, even with instant computation. Read
    ``result`` for the lag at crossover, the frequency where loop gain reaches unity.

    Notes
    -----
    Equation: ``PhaseLagBudgetModel`` computes delays in milliseconds and phase lag in degrees.
    Multiply crossover frequency by half a sample period plus compute and transport delays, then
    convert cycles to degrees.

    Assumptions: A hold contributes half a period of delay.

    Excludes: Timing jitter and other sources of phase lag.

    References
    ----------
    Implementation reference: ``mlsysim.solvers.PhaseLagBudgetModel.solve`` documents the composed
    equation and its sources.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> scenario = Scenarios.WarehouseJointLoopThroughTick
    >>> round((scenario.result.hold_delay).to('ms').magnitude, 6)
    0.5
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    crossover: Quantity  # loop crossover frequency in hertz
    sample_period: Quantity
    compute_delay: Optional[Quantity] = None
    transport_delay: Optional[Quantity] = None
    phase_allowance: Optional[Quantity] = None  # phase erosion the design allows at crossover

    @property
    def result(self):
        """Delays in milliseconds and phase lag in degrees.

        Equation: Multiply crossover frequency by half a sample period plus compute and transport
        delays, then convert cycles to degrees.
        """
        from ...solvers import PhaseLagBudgetModel

        return PhaseLagBudgetModel().solve(
            self.crossover, self.sample_period, self.compute_delay, self.transport_delay, self.phase_allowance
        )


class ResponseTimeScenario(BaseScenario):
    """A robot must finish a permission check before its deadline.

    An unloaded check can finish quickly yet miss the deadline under contention. Compare the bound
    in ``result`` with the deadline. Each override replaces only the corresponding site value.

    Notes
    -----
    Equation: ``ResponseTimeModel`` computes worst-case response and deadline slack in microseconds.
    Add worst-case execution, blocking and interference times.

    Assumptions: The supplied bounds can occur together.

    Excludes: Deriving interference from a task schedule.

    References
    ----------
    Implementation reference: ``mlsysim.solvers.ResponseTimeModel.solve`` documents the composed
    equation and its sources.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> scenario = Scenarios.WarehousePermissionTickResponse
    >>> round((scenario.result.wcet).to('μs').magnitude, 6)
    250.0
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    site: Any  # EmbodiedSiteScenario
    wcet: Optional[Quantity] = None
    blocking: Optional[Quantity] = None
    interference: Optional[Quantity] = None
    deadline: Optional[Quantity] = None

    @property
    def result(self):
        """Worst-case response and deadline slack in microseconds.

        Equation: Add worst-case execution, blocking and interference times.
        """
        from ...solvers import ResponseTimeModel

        s = self.site
        return ResponseTimeModel().solve(
            s.enforcer_wcet if self.wcet is None else self.wcet,
            s.enforcer_blocking if self.blocking is None else self.blocking,
            s.enforcer_interference if self.interference is None else self.interference,
            s.enforcer_deadline if self.deadline is None else self.deadline,
            unloaded=s.enforcer_unloaded,
        )


class CanFdBusScenario(BaseScenario):
    """Several motor axes share a CAN FD bus.

    Each frame spends time winning access before sending its payload. Read ``result`` for the number
    of axes that fit. Faster data transmission leaves the arbitration time untouched.

    Notes
    -----
    Equation: ``CanFdBusModel`` computes frame time in microseconds, bus utilization and axis
    capacity. Divide cycle duration by frames per axis times frame duration and round down.

    Assumptions: Axes send identical frame sets each cycle.

    Excludes: Retransmissions and unrelated bus traffic.

    References
    ----------
    Implementation reference: ``mlsysim.solvers.CanFdBusModel.solve`` documents the composed
    equation and its sources.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> scenario = Scenarios.WarehouseServoCanFdOneBus
    >>> round((scenario.result.frame_time).to('μs').magnitude, 6)
    55.0
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    num_axes: int
    payload_bytes: int
    frames_per_axis: int
    baud_arbitration: Quantity  # arbitration bits per second
    baud_data: Quantity  # payload bits per second
    cycle: Quantity

    @property
    def result(self):
        """Frame time in microseconds, bus utilization and axis capacity.

        Equation: Divide cycle duration by frames per axis times frame duration and round down.
        """
        from ...solvers import CanFdBusModel

        return CanFdBusModel().solve(
            self.num_axes, self.payload_bytes, self.frames_per_axis, self.baud_arbitration, self.baud_data, self.cycle
        )


class EtherCatCycleScenario(BaseScenario):
    """An EtherCAT frame visits every drive in a control cycle.

    Drives share the frame header, but each adds data and forwarding delay. Read ``result`` for the
    remaining cycle time. Increasing the line rate cannot remove the delay at each drive.

    Notes
    -----
    Equation: ``EtherCatCycleModel`` computes frame travel time and cycle slack in microseconds. Add
    serialization time for the header and all axis data to the accumulated hop delay.

    Assumptions: Each drive adds equal payload and delay.

    Excludes: Retries and unrelated frames.

    References
    ----------
    Implementation reference: ``mlsysim.solvers.EtherCatCycleModel.solve`` documents the composed
    equation and its sources.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> scenario = Scenarios.WarehouseServoEtherCat
    >>> round((scenario.result.frame_time).to('μs').magnitude, 6)
    16.64
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    num_axes: int
    bytes_per_axis: int
    baud_rate: Quantity
    header_bytes: int
    hop_delay: Quantity  # forwarding delay per drive
    cycle: Quantity

    @property
    def result(self):
        """Frame travel time and cycle slack in microseconds.

        Equation: Add serialization time for the header and all axis data to the accumulated hop
        delay.
        """
        from ...solvers import EtherCatCycleModel

        return EtherCatCycleModel().solve(
            self.num_axes, self.bytes_per_axis, self.baud_rate, self.header_bytes, self.hop_delay, self.cycle
        )


class LeaseBudgetScenario(BaseScenario):
    """A moving robot must stop if fresh commands stop arriving.

    A longer lease tolerates late renewals but lets the robot travel farther before braking. Read
    ``result`` for the feasible lease range. Renewal and stopping can demand incompatible lifetimes.

    Notes
    -----
    Equation: ``LeaseBudgetModel`` computes lease bounds in milliseconds and travel distances in
    millimeters. Compare the renewal gap with the delay left after reserving braking distance and
    control delays.

    Assumptions: Speed stays constant until braking begins and deceleration is uniform.

    Excludes: Changing traction and moving obstacles.

    References
    ----------
    Implementation reference: ``mlsysim.solvers.LeaseBudgetModel.solve`` documents the composed
    equation and its sources.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> scenario = Scenarios.WarehouseChunkLease
    >>> round((scenario.result.lease).to('ms').magnitude, 6)
    60.0
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    site: Any  # EmbodiedSiteScenario
    speed: Quantity  # travel speed before braking
    renewal_jitter: Quantity  # extra time before a renewal arrives
    lease: Optional[Quantity] = None

    @property
    def result(self):
        """Lease bounds in milliseconds and travel distances in millimeters.

        Equation: Compare the renewal gap with the delay left after reserving braking distance and
        control delays.
        """
        from ...solvers import LeaseBudgetModel

        s, rm = self.site, self.site.machine
        return LeaseBudgetModel().solve(
            self.speed,
            s.a_brake,
            s.d_clear,
            s.delta_loc,
            s.delta_margin,
            s.t_brake_onset,
            s.t_lease if self.lease is None else self.lease,
            s.t_tick,
            s.t_bus,
            s.perception_age,
            s.t_capture_to_admission,
            rm.chunk_period,
            self.renewal_jitter,
            rm.chunk_inference_latency,
        )
