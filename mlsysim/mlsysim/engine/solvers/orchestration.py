"""How long a job waits for a cluster and how much time it loses if interrupted.

Start with OrchestrationModel for jobs that take turns using the entire fleet.
PreemptionTaxModel prices a forced stop once a job is running. It takes the frequency of
stops as input. The queue does not predict it.
"""

from __future__ import annotations



from ..results import (
    OrchestrationResult,
    PreemptionTaxResult,
)
from ...core.units import ureg, Q_
from ...systems.types import Fleet
from .base import ForwardModel
from mlsysim.core._rounding import at_most

class OrchestrationModel(ForwardModel):
    """Mean wait and number of jobs in line for exclusive use of a cluster.

    **The question.** How long does a submitted job wait before it can start?

    **The tension.** Keeping the cluster busy leaves little room to absorb a burst of
    submissions. Every job holds the fleet for the same time. A job arriving during a run
    waits for the rest of that run and for every job ahead of it.

    **The method.** Multiply the submission rate by the run time to get the offered load.
    Poisson arrivals find a running job half finished on average when the fleet is busy. Jobs
    already waiting add a full run each. By Little's law the mean number waiting equals the
    arrival rate times the mean wait. Solving for that wait gives half a run times the ratio of
    busy time to idle time.

    **A worked case.** At 0.8 jobs per day with 1 day per run, the fleet is 80% busy. A job
    waits 2 days on average before its run begins. The line averages 1.6 jobs, excluding the
    running job.

    **What it leaves out.** Long jobs can hold up many short ones. Using a common duration
    hides that delay. Jobs that fit side by side also need a different queue model.

    Literature Source:

    1. Little (1961), "A Proof for the Queuing Formula: L = λW."
    2. Barroso et al. (2018), "The Datacenter as a Computer" (Cluster Mgmt).
    3. Jeon et al. (2019), "Analysis of Large-Scale Multi-Tenant GPU Clusters."
    """
    requires = ("fleet",)
    produces = OrchestrationResult

    def solve(self, fleet: Fleet, arrival_rate_jobs_per_day: float, avg_job_duration_days: float) -> OrchestrationResult:
        """Estimate waiting time for a whole-fleet M/D/1 queue.

        Parameters
        ----------
        fleet : Fleet
            Fleet context for the query; its device count does not enter this single-server
            queue equation.
        arrival_rate_jobs_per_day : float
            Nonnegative Poisson arrival rate in jobs/day.
        avg_job_duration_days : float
            Positive deterministic service duration in days; one job occupies the whole fleet.

        Returns
        -------
        OrchestrationResult
            Offered load (arrival rate divided by service rate), mean wait in days, mean number
            waiting and a stability flag. Load can exceed one. At or above one the mean wait and
            queue length are infinite.

        Notes
        -----
        Equation: mu = 1 / service_days; rho = arrival_rate / mu; Wq = rho / (2 mu (1-rho)); Lq
        = rho^2 / (2(1-rho)) for rho < 1.

        Assumptions: Poisson arrivals, deterministic service, one logical server, and steady
        state for rho < 1.

        Excludes: Multi-tenant packing, job-size variation, scheduling priorities, and preemption.

        References
        ----------
        Derivation: The M/G/1 mean-wait identity Wq = lambda E[S^2] / (2(1-rho)) becomes the
        stated M/D/1 expression when S is constant. Little's identity Lq = lambda Wq gives queue
        length.

        Examples
        --------
        >>> from mlsysim import Systems
        >>> r = OrchestrationModel().solve(Systems.Clusters.Research_256, 0.5, 1.0)
        >>> r.is_stable and r.avg_wait_time_days.m_as("day") == 0.5
        True
        """

        lambda_rate = arrival_rate_jobs_per_day
        mu_rate = 1.0 / avg_job_duration_days

        utilization = lambda_rate / mu_rate

        # An arrival during a job sees half its duration left on average.
        # The factor 1 / (1 - utilization) accounts for jobs already waiting.
        if utilization < 1.0:
            wait_time_days = utilization / (2 * mu_rate * (1 - utilization))
        else:
            # Even at equality there is no spare capacity to clear a backlog.
            wait_time_days = float('inf')

        return OrchestrationResult(
            cluster_utilization=utilization,
            avg_wait_time_days=Q_(wait_time_days, ureg.day),
            avg_queue_length=utilization**2 / (2 * (1 - utilization)) if utilization < 1.0 else float('inf'),
            is_stable=not at_most(1.0, utilization),
        )



class PreemptionTaxModel(ForwardModel):
    """Time and device cost lost when the scheduler stops a running job.

    **The question.** How much paid work does a job lose each time it gives up its devices?

    **The method.** The job repeats the work since its last checkpoint. It also restarts its
    processes, reads the saved state, and warms up. The scheduler knows when it stopped the
    job, so there is no wait to detect a failure. Charge every device for the sum of these
    times.

    **A worked case.** With the Reliability.Recovery profile, a 1 GB checkpoint and 1 minute
    of discarded work cost 6.00 minutes per stop. For 4 devices at $2 per device-hour that
    comes to $0.80. At 1 stop per day this is also the daily cost.

    A job that must wait for a new allocation can finish much later. The estimate leaves out
    that wait and uses checkpoint write bandwidth to estimate reload time.
    """
    requires = ("recovery", "checkpoint_bytes")
    produces = PreemptionTaxResult

    def solve(self, n_devices: int, checkpoint_bytes, lost_work, preemption_rate, recovery,
              device_hour_rate) -> PreemptionTaxResult:
        """Calculate discarded work and relaunch cost from forced preemption.

        Parameters
        ----------
        n_devices : int
            Nonnegative number of devices reserved by the preempted job.
        checkpoint_bytes : Quantity
            Nonnegative checkpoint size in bytes.
        lost_work : Quantity
            Nonnegative time discarded since the last checkpoint.
        preemption_rate : Quantity
            Nonnegative preemption frequency in inverse time.
        recovery : RecoveryProfile
            Restart, checkpoint bandwidth, and warmup profile; bandwidth must be positive.
        device_hour_rate : Quantity
            Nonnegative device-hour cost in USD/hour.

        Returns
        -------
        PreemptionTaxResult
            Per-event loss and relaunch components, USD cost per event, events/day, lost
            time/day, and device-hours/day.

        Notes
        -----
        Equation: relaunch = restart + checkpoint_bytes / bandwidth + warmup; per_event =
        lost_work + relaunch; daily_loss = preemption_rate * one_day * per_event.

        Assumptions: Each forced stop incurs the same lost-work and restart budget; all reserved
        devices remain charged.

        Excludes: Failure detection time because the scheduler initiates the stop; overlapping
        recovery, migration, and time-varying prices.

        References
        ----------
        Derivation: Serial restart phases add in time. Multiplying event loss by the expected
        event count gives daily loss, and multiplying device-hours by the rate gives cost.

        Examples
        --------
        >>> from mlsysim import Q_
        >>> from mlsysim.systems.reliability import Reliability
        >>> r = PreemptionTaxModel().solve(4, Q_(1, "GB"), Q_(1, "min"),
        ...     Q_(1, "1/day"), Reliability.Recovery, Q_(2, "USD/hour"))
        >>> r.lost_per_day == r.per_event
        True
        """
        restart = Q_(float(recovery.restart_time_s), ureg.second)
        # The recovery profile uses checkpoint write bandwidth for reads too.
        reload = (checkpoint_bytes / Q_(float(recovery.checkpoint_write_bw_gbs), "GB/s")).to(ureg.second)
        warmup = Q_(float(recovery.warmup_time_s), ureg.second)
        relaunch = recovery.cold_restart_time(checkpoint_bytes, include_detection=False)
        per_event = (lost_work + relaunch).to(ureg.minute)
        rate = device_hour_rate.to("USD/hour").magnitude
        cost = n_devices * per_event.to(ureg.hour).magnitude * rate
        events = (preemption_rate * Q_(1, ureg.day)).to("").magnitude
        lost_day = events * per_event
        return PreemptionTaxResult(lost_work=lost_work, restart=restart, reload=reload, warmup=warmup,
                                   relaunch=relaunch, per_event=per_event, cost_per_event=cost,
                                   events_per_day=events, lost_per_day=lost_day,
                                   gpu_hours_per_day=n_devices * lost_day.to(ureg.hour).magnitude)


__all__ = [
    "OrchestrationModel",
    "PreemptionTaxModel",
]
