"""How much training survives when any worker can stop the job?

Start with ReliabilityModel for a fleet. A checkpoint saves the state needed to resume
training. After a failure the workers reload that state and repeat any steps they took
since the save.

Follow the calculation in smaller pieces with these solvers.

- FailureIntervalModel counts interruptions among identical parts.
- SeriesFailureModel combines parts with different lifetimes.
- CheckpointIntervalModel balances time spent saving against time spent repeating steps.
- RecoveryBudgetModel counts the time all devices wait for a restart.
"""

from __future__ import annotations

import warnings

from ..results import (
    CheckpointIntervalResult,
    FailureIntervalResult,
    RecoveryBudgetResult,
    ReliabilityResult,
    SeriesFailureResult,
)
from ...physics import (
    calc_mtbf_cluster,
    calc_mtbf_node,
    calc_young_daly_interval,
    calc_failure_probability,
)
from ...core._validation import validate_nonnegative, validate_positive
from ...core.units import ureg, Q_
from ...core.types import Quantity
from ...systems.reliability import Reliability
from ...systems.types import Fleet
from .base import ForwardModel
from mlsysim.core._rounding import ceil_count

class ReliabilityModel(ForwardModel):
    """How often a fleet should save its work, and how much training time it keeps.

    **The tension.** Synchronous workers wait for each other. Adding nodes gives the job
    more ways to stop. Saving more often protects recent steps, but every save pauses all
    the workers.

    **The method.** Add the failure rates of the parts that can stop a node, then add the
    rates across nodes. The reciprocal gives the mean time between failures (MTBF). A fleet
    can supply its own MTBF instead. The run length determines the chance of an
    interruption. The Young-Daly interval balances writes against repeated work. Each failure
    also costs a restart, so the time share spent restarting is the mean restart delay divided
    by MTBF.

    **A worked case.** On ``Systems.Clusters.Research_256`` the MTBF is 146.5 hours. A
    24-hour run has a 15.1% chance of at least one interruption. With the default write and
    recovery times, saving every 132.6 minutes leaves 98.4% of wall time for useful training
    in the long run.

    **How to read it.** A job can resume after an interruption. The probability says how
    often a run needs that protection. Goodput averages losses over many saves and can
    mislead for a job shorter than the save interval.

    Literature Source:

    1. Young (1974), "A First-Order Approximation to the Optimum Checkpoint
       Interval."
    2. Daly (2006), "A Higher Order Estimate of the Optimum Checkpoint
       Interval for Restart-Dump Strategy."
    """
    requires = ("fleet",)
    produces = ReliabilityResult

    def solve(self, fleet: Fleet, job_duration_hours: float, checkpoint_time_s: float = 60.0,
              avg_recovery_time_s: float = 300.0) -> ReliabilityResult:
        """Estimate fleet failure exposure and a checkpoint interval.

        Parameters
        ----------
        fleet : Fleet
            Cluster configuration with positive node count and per-node device counts.
        job_duration_hours : float
            Nonnegative planned job duration in hours.
        checkpoint_time_s : float, optional
            Positive write pause per checkpoint in seconds; default 60.
        avg_recovery_time_s : float, optional
            Nonnegative recovery duration per failure in seconds; default 300, including reload,
            restart, and warmup.

        Returns
        -------
        ReliabilityResult
            Fleet MTBF and checkpoint interval with time units, failure probability, expected
            failure count, and dimensionless goodput estimate.

        See Also
        --------
        mlsysim.physics.reliability.calc_mtbf_node : Sum independent component failure rates.
        mlsysim.physics.reliability.calc_young_daly_interval : Balance saves and rework.

        Notes
        -----
        Equation: lambda_node = n_gpu / MTBF_gpu + n_nic / MTBF_nic + n_psu / MTBF_psu; M = 1 /
        (fleet.count * lambda_node), or ``fleet.mtbf_hours`` when the fleet declares it;
        P(failure) = 1 - exp(-job_duration / M). A job of duration T expects T/M failures.
        At a constant failure rate, exp(-T/M) is the chance of surviving the entire run.
        Subtract it from one to get the chance of at least one failure.
        ``tau = sqrt(2 * checkpoint_time * M)``. Steady-state Young-Daly goodput is
        ``max(0, 1 - checkpoint_time / tau - tau / (2 * M) - recovery_time / M)``.

        Assumptions: Independent exponential component failures and a synchronous series system.
        Nonredundant PSU counts come from the node; component lifetimes come from the
        Reliability registry. At the optimal Young-Daly interval ``tau = sqrt(2 * C * M)``,
        expected rework loss ``tau / (2 * M)`` equals checkpoint write overhead ``C / tau``.

        Excludes: Correlated failures, repair contention, asynchronous background checkpointing,
        and higher-order ``O((C / M))`` Daly correction terms.

        References
        ----------
        Young (1974), "A First Order Approximation to the Optimum Checkpoint Interval."
        https://doi.org/10.1145/361147.361115 (bibliography key: young1974).
        Daly (2006), "A Higher Order Estimate of the Optimum Checkpoint Interval for Restart
        Dumps." https://doi.org/10.1016/j.future.2004.11.016 (bibliography key: daly2006).

        Examples
        --------
        >>> from mlsysim import Systems
        >>> r = ReliabilityModel().solve(Systems.Clusters.Research_256, 24)
        >>> 0 <= r.failure_probability <= 1 and r.fleet_mtbf.m_as("hour") > 0
        True
        """
        validate_nonnegative(avg_recovery_time_s, "avg_recovery_time_s")
        # A redundant supply can fail without stopping the node. Count only series PSUs.
        node_mtbf = calc_mtbf_node(
            gpu_mtbf_h=Reliability.Gpu.mttf_hours, n_gpus=fleet.node.accelerators_per_node,
            nic_mtbf_h=Reliability.Nic.mttf_hours, n_nics=fleet.node.nics_per_node,
            psu_mtbf_h=Reliability.Psu.mttf_hours, n_psus=fleet.node.series_psus,
        )
        # A measured fleet MTBF on the Fleet replaces the component estimate.
        fleet_mtbf = (
            fleet.mtbf_hours.to("hour") if fleet.mtbf_hours is not None
            else calc_mtbf_cluster(node_mtbf, fleet.count)
        )

        job_dur_q = Q_(job_duration_hours, "hour")
        prob_fail = calc_failure_probability(fleet_mtbf, job_dur_q)

        ckpt_time_q = Q_(checkpoint_time_s, "second")
        optimal_interval = calc_young_daly_interval(ckpt_time_q, fleet_mtbf.to("second"))

        # A failure falls halfway through a save interval on average. Restart adds
        # a separate delay even if the job had just finished saving.
        interval_s = optimal_interval.m_as(ureg.second)
        cluster_mtbf_s = fleet_mtbf.m_as(ureg.second)
        if interval_s > 0 and cluster_mtbf_s > 0:
            checkpoint_overhead = ckpt_time_q.m_as(ureg.second) / interval_s
            rework_overhead = interval_s / (2.0 * cluster_mtbf_s)
            recovery_overhead = avg_recovery_time_s / cluster_mtbf_s
            goodput_ratio = max(0.0, 1.0 - checkpoint_overhead - rework_overhead - recovery_overhead)
        else:
            goodput_ratio = 0.0

        return ReliabilityResult(
            fleet_mtbf=fleet_mtbf,
            failure_probability=prob_fail,
            optimal_checkpoint_interval=optimal_interval,
            expected_failures=(job_dur_q / fleet_mtbf).to_base_units().magnitude,
            goodput_ratio=goodput_ratio,
        )


class FailureIntervalModel(ForwardModel):
    """How long until any member of a group of identical parts fails.

    Each component has the same chance of failing in the next short interval. Independent
    failure rates add, so doubling the population halves the mean wait. Divide the run
    length by that wait to estimate the number of failures. This assumes the population
    stays in service. A shared power outage can take many parts down together.
    """
    requires = ("component_mtbf", "n_components")
    produces = FailureIntervalResult

    def solve(self, component_mtbf: Quantity, n_components: int, run_duration: Quantity) -> FailureIntervalResult:
        """Calculate the failure interval of independent identical components.

        Parameters
        ----------
        component_mtbf : Quantity
            Positive per-component MTBF in hours or compatible units.
        n_components : int
            Positive number of independent components.
        run_duration : Quantity
            Nonnegative observation duration in time units. A zero-duration run
            has zero expected failures and the same per-day rate.

        Returns
        -------
        FailureIntervalResult
            System interval in hours, dimensionless expected failure count over the run, and
            failures per day.

        See Also
        --------
        mlsysim.physics.reliability.calc_mtbf_cluster : Aggregate identical node failure rates.

        Notes
        -----
        Equation: interval = component_mtbf / n_components; expected_failures = run_duration /
        interval; failures_per_day = one_day / interval.

        Assumptions: Independent, identical exponential failures and an unchanged population
        over the run.

        Excludes: Common-cause faults, repair downtime, and redundancy masking component failures.

        References
        ----------
        Derivation: The minimum of independent exponential lifetimes has the sum of their rates;
        count expectation is rate times duration.

        Examples
        --------
        >>> r = FailureIntervalModel().solve(Q_(100, "hour"), 10, Q_(20, "hour"))
        >>> r.interval == Q_(10, "hour") and r.expected_failures == 2
        True
        """
        from ..results import FailureIntervalResult
        validate_nonnegative(run_duration, "run_duration")
        interval = calc_mtbf_cluster(component_mtbf, n_components)
        run = run_duration.to("hour")
        expected = (run / interval).to("").magnitude
        return FailureIntervalResult(
            interval=interval,
            expected_failures=expected,
            failures_per_day=(Q_(1, "day") / interval).to("").magnitude,
        )


class SeriesFailureModel(ForwardModel):
    """How often a synchronous job stops, and which parts stop it.

    Divide each part count by its mean time to failure to get failures per node per hour.
    Split that rate among the devices on the node, then scale by the job's device count. A
    network adapter shared by the whole node thus contributes only once on a full node.

    Count only parts whose loss alone stops training. A spare power supply can mask a
    failure. On a partly occupied node the job still depends on the entire adapter, so
    dividing its rate among all devices can overstate the time between interruptions.
    """
    requires = ("n_devices", "devices_per_node", "component_mttf", "per_node")
    produces = SeriesFailureResult

    def solve(self, n_devices: int, devices_per_node: int, component_mttf: dict, per_node: dict) -> SeriesFailureResult:
        """Aggregate heterogeneous component hazards for a synchronous job.

        Parameters
        ----------
        n_devices : int
            Positive accelerator count in the job. Use a whole number of nodes. A job on
            part of a node is charged only that part of the node's NIC and other shared
            components, which understates its risk. The solver warns when the missing part
            of the last node exceeds a tenth of the job.
        devices_per_node : int
            Positive accelerator count per node.
        component_mttf : dict of str to Quantity
            Positive component MTTFs in hours or compatible units.
        per_node : dict of str to int
            Nonnegative component counts per node, with the same keys as component_mttf. Use
            zero for parts whose single failure cannot stop the node.

        Returns
        -------
        SeriesFailureResult
            Per-device component rates, total device and system rates in inverse hours, MTBF in
            hours, and failures per day.

        Notes
        -----
        Equation: component_rate[k] = per_node[k] / (devices_per_node * MTTF[k]); system_rate =
        n_devices * sum(component_rate); MTBF = 1/system_rate.

        Assumptions: Independent exponential component failures; any included component failure
        stops the entire job. At least one component rate must be positive.

        Excludes: Fault correlation, shared infrastructure, and explicit redundant failure
        combinations.

        References
        ----------
        Derivation: Summing independent exponential hazards gives the series-system rate.
        Per-node rates are divided by devices per node and multiplied by the job's device count.

        Examples
        --------
        >>> r = SeriesFailureModel().solve(8, 4, {"gpu": Q_(100, "hour")}, {"gpu": 4})
        >>> r.mtbf == Q_(12.5, "hour")
        True
        """
        from ..results import SeriesFailureResult
        validate_positive(n_devices, "n_devices")
        validate_positive(devices_per_node, "devices_per_node")
        nodes = n_devices / devices_per_node
        if ceil_count(nodes) > 1.1 * nodes:
            warnings.warn(
                f"n_devices ({n_devices}) does not fill whole nodes of {devices_per_node}. Components shared by a "
                "node are charged by the fraction of the node in use, so the MTBF is an upper estimate.",
                stacklevel=2,
            )
        if component_mttf.keys() != per_node.keys():
            raise ValueError("component_mttf and per_node must specify the same component classes")
        rates = {}
        for name, mttf in component_mttf.items():
            validate_positive(mttf, f"component_mttf[{name!r}]")
            validate_nonnegative(per_node[name], f"per_node[{name!r}]")
            rates[name] = per_node[name] / devices_per_node / mttf.m_as(ureg.hour)
        device_rate = sum(rates.values())
        if not device_rate:
            raise ValueError("at least one failure-critical component is required")
        system_rate = n_devices * device_rate
        return SeriesFailureResult(
            component_rates=rates,
            device_rate=device_rate,
            system_rate=system_rate,
            mtbf=Q_(1 / system_rate, "hour"),
            failures_per_day=system_rate * Q_(1, "day").m_as(ureg.hour),
        )


class CheckpointIntervalModel(ForwardModel):
    """The best time between checkpoints, and the share of time it still costs.

    Short intervals cost more writes per hour. Long intervals cost more repeated steps
    because a failure erases half an interval of work on average. At the Young-Daly minimum
    the time shares for writing and repeating work match. A restart delay that costs the
    same at every failure cannot shift that balance. This approximation assumes writes are short
    compared with the MTBF. If the proposed interval is shorter than a write, the schedule
    cannot work.

    Use the pause visible to training as the write cost. Charging the entire transfer
    overstates the loss when storage writes continue alongside training.

    Literature: Young (1974); Daly (2006).
    """
    requires = ("write_time", "mtbf")
    produces = CheckpointIntervalResult

    def solve(self, write_time: Quantity, mtbf: Quantity) -> CheckpointIntervalResult:
        """Balance checkpoint write time against expected rework.

        Parameters
        ----------
        write_time : Quantity
            Positive checkpoint write pause in time units.
        mtbf : Quantity
            Positive job mean time between failures in time units.

        Returns
        -------
        CheckpointIntervalResult
            Write duration in seconds, MTBF in hours, optimal interval, and dimensionless write,
            rework, and total waste shares.

        See Also
        --------
        mlsysim.physics.reliability.calc_young_daly_interval : Balance saves and rework.
        mlsysim.physics.reliability.calc_checkpoint_waste : Sum write and rework overhead fractions.

        Notes
        -----
        Equation: tau = sqrt(2 write_time MTBF); write_share = write_time/tau; rework_share =
        tau/(2 MTBF); waste = write_share + rework_share.

        Assumptions: First-order periodic checkpointing, failures uniformly placed within an
        interval, and checkpoint cost small enough for the approximation to be useful.

        Excludes: Checkpoint overlap, recovery time, correlated failures, and higher-order
        scheduling corrections.

        References
        ----------
        Derivation: Differentiating write_time/tau + tau/(2 MTBF) and setting its derivative to
        zero yields tau; the two contributions are equal at that point.

        Examples
        --------
        >>> r = CheckpointIntervalModel().solve(Q_(10, "s"), Q_(1000, "s"))
        >>> abs(r.write_share - r.rework_share) < 1e-12
        True
        """
        from ..results import CheckpointIntervalResult
        from ...physics.reliability import calc_checkpoint_waste
        tau = calc_young_daly_interval(write_time, mtbf)
        write_share = (write_time / tau).to("").magnitude
        rework_share = (tau / (2 * mtbf)).to("").magnitude
        return CheckpointIntervalResult(
            write_time=write_time.to(ureg.second), mtbf=mtbf.to(ureg.hour), interval=tau,
            write_share=write_share, rework_share=rework_share,
            waste=calc_checkpoint_waste(write_time, tau, mtbf),
        )


class RecoveryBudgetModel(ForwardModel):
    """The GPU-hours a job loses each day while its workers restart.

    The job must detect the failure, restart workers, reload the checkpoint, and warm up.
    Multiply that delay by the expected daily failures to get wall time lost. Every GPU
    waits, so the cost in GPU-hours grows with the allocation.

    The model uses write bandwidth for reloads. Slower reads stretch the outage. The clock
    stops when training resumes, even if the next steps repeat work lost since the save.
    """
    requires = ("checkpoint_bytes", "recovery", "failure_interval", "n_devices")
    produces = RecoveryBudgetResult

    def solve(self, checkpoint_bytes: Quantity, recovery, failure_interval: Quantity, n_devices: int) -> RecoveryBudgetResult:
        """Price serial cold-restart phases at a given failure frequency.

        Parameters
        ----------
        checkpoint_bytes : Quantity
            Nonnegative checkpoint size in bytes.
        recovery : RecoveryProfile
            Detection, restart, warmup, and positive checkpoint bandwidth profile.
        failure_interval : Quantity
            Positive interval between job failures in time units.
        n_devices : int
            Nonnegative number of reserved job devices.

        Returns
        -------
        RecoveryBudgetResult
            Phase and total restart times, failures/day, lost minutes/day, dimensionless day
            share, and device-hours lost per day. A day share above one means the estimated
            restart periods cannot fit into the day.

        Notes
        -----
        Equation: reload = checkpoint_bytes / bandwidth; total = detect + restart + reload +
        warmup; failures_per_day = one_day / failure_interval; daily_loss = total *
        failures_per_day.

        Assumptions: All phases execute serially, their durations stay constant, and the whole job
        waits for recovery.

        Excludes: Rework since the checkpoint, concurrent recovery, retry failures, and
        overlapping incidents.

        References
        ----------
        Derivation: Adding serial phase durations gives one recovery budget; multiplying by
        event frequency and device count gives expected device-time loss.

        Examples
        --------
        >>> r = RecoveryBudgetModel().solve(Q_(1, "GB"), Reliability.Recovery, Q_(1, "day"), 4)
        >>> r.failures_per_day == 1 and r.lost_per_day == r.total
        True
        """
        from ..results import RecoveryBudgetResult
        validate_positive(failure_interval, "failure_interval")
        validate_nonnegative(n_devices, "n_devices")
        total = recovery.cold_restart_time(checkpoint_bytes)
        bw = float(recovery.checkpoint_write_bw_gbs) * ureg.GB / ureg.second
        reload = (checkpoint_bytes / bw).to(ureg.second)
        per_day = (Q_(1, "day") / failure_interval).to("").magnitude
        loss = (per_day * total).to(ureg.minute)
        return RecoveryBudgetResult(
            detect=float(recovery.detection_time_s) * ureg.second,
            restart=float(recovery.restart_time_s) * ureg.second,
            reload=reload,
            warmup=float(recovery.warmup_time_s) * ureg.second,
            total=total,
            failure_interval=failure_interval.to(ureg.hour),
            failures_per_day=per_day,
            lost_per_day=loss,
            day_share=(loss / Q_(1, "day")).to("").magnitude,
            gpu_hours_per_day=loss.m_as(ureg.hour) * n_devices,
        )


__all__ = [
    "ReliabilityModel",
    "FailureIntervalModel",
    "SeriesFailureModel",
    "CheckpointIntervalModel",
    "RecoveryBudgetModel",
]
