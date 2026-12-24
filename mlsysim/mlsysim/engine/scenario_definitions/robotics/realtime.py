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
    Equation: ``PhaseLagBudgetModel`` adds half a sample period to compute and transport delays.
    Multiply the total in seconds by crossover frequency in hertz to get cycles, then convert
    cycles to degrees and compare with the phase allowance.

    Assumptions: The controller holds each command for a full sample period, so its average age
    over that period is half a period.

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

        Equation: Multiply total delay in seconds by crossover frequency in hertz, then
        convert cycles to degrees.
        """
        from ...solvers import PhaseLagBudgetModel

        return PhaseLagBudgetModel().solve(
            self.crossover, self.sample_period, self.compute_delay, self.transport_delay, self.phase_allowance
        )


class ResponseTimeScenario(BaseScenario):
    """A robot must finish a permission check by its deadline.

    An unloaded check can finish quickly yet miss the deadline under contention. Compare the bound
    in ``result`` with the deadline. Each override replaces only the corresponding site value.

    Notes
    -----
    Equation: ``ResponseTimeModel`` computes worst-case response and deadline slack in microseconds.
    Add worst-case execution, blocking and interference times. Equality meets the deadline
    with no time to spare.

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
    wcet: Optional[Quantity] = None  # worst-case time executing the check itself
    blocking: Optional[Quantity] = None  # time waiting for a shared resource
    interference: Optional[Quantity] = None  # time taken by competing tasks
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

    Each frame sends arbitration bits before its payload. Read ``result`` for the number
    of axes that fit. Faster data transmission leaves the arbitration time untouched.

    Notes
    -----
    Equation: ``CanFdBusModel`` divides arbitration and end bits by the nominal rate and payload
    and associated control bits by the data rate. Both counts include framing overhead and allow
    for worst-case bit stuffing. Add the phase times and multiply by frames per axis. Divide the
    cycle by this time per axis and round down for capacity.

    Assumptions: Axes send identical frame sets each cycle.

    Excludes: Retransmissions and waiting behind competing frames.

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
    cycle: Quantity  # time available for one control update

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
    Equation: ``EtherCatCycleModel`` divides header and axis bits by line rate for ``frame_time``,
    the transmission time shown below. Add the drives’ combined delay, ``forward_time``, to get
    ``occupancy``. The cycle minus occupancy gives ``unallocated``.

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
    baud_rate: Quantity  # link bits per second
    header_bytes: int
    hop_delay: Quantity  # forwarding delay per drive
    cycle: Quantity  # time available for one control update

    @property
    def result(self):
        """Transmission time, forwarding delay, total occupancy and slack in microseconds.

        Equation: Add serialization time for the header and all axis data to the accumulated hop
        delay.
        """
        from ...solvers import EtherCatCycleModel

        return EtherCatCycleModel().solve(
            self.num_axes, self.bytes_per_axis, self.baud_rate, self.header_bytes, self.hop_delay, self.cycle
        )


class LeaseBudgetScenario(BaseScenario):
    """A robot has permission to move only until its command expires.

    The lease sets how long the command lasts. A longer lease tolerates late renewals but lets
    the robot travel farther before braking. The bounds in ``result`` can leave no safe lease.

    Notes
    -----
    Equation: ``LeaseBudgetModel`` subtracts localization and physical margins and braking
    distance from clear distance. Divide the remaining distance by speed, then subtract the
    control tick, bus delay and brake onset delay for ``lease_ceiling``. Subtract
    capture-to-admission time for ``lease_ceiling_at_admission``. The lease must stay at or below
    this limit and strictly exceed ``lease_floor``, the renewal period plus jitter.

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
    lease: Optional[Quantity] = None  # override the site’s command lifetime

    @property
    def result(self):
        """Lease bounds in milliseconds and travel distances in millimeters.

        Equation: ``fits`` requires a lease longer than the renewal gap including jitter and short
        enough to stop within the clear distance, counting time since capture.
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
