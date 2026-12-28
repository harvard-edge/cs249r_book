"""How failures interrupt training and how services limit the damage.

Start with ``FailureIntervalScenario``. More workers shorten the wait for a failure. The checkpoint,
restart and spare scenarios put a price on the interruption. Health checks and replication cover
service availability, while the protection scenarios count exposed data and the cost of controls.

For tasks that span many turns, follow the log from durable writes through replay, repair and
retries. The deployment scenarios cover model copies, automation, input skew and accuracy decay.

Public compatibility imports remain in ``mlsysim.engine.scenario_types``.
"""

from __future__ import annotations
import math as _math
from typing import Any, Dict, List, Optional
from ...core.types import Quantity
from ...core.units import Q_
from ...hardware.types import HardwareNode
from ...models.types import Workload
from ...systems.types import Fleet
from .base import BaseScenario


class FailureIntervalScenario(BaseScenario):
    """A training run stops when any worker fails.

    Adding workers gives the job more ways to stop. Read the mean interval in ``result`` alongside
    the run duration. A part that usually outlasts the run can still interrupt it often across the
    fleet.

    Notes
    -----
    Equation: ``FailureIntervalModel`` computes the mean interval in hours and expected
    interruptions per run. Divide component life by worker count, then divide run time by that
    interval.

    Assumptions: Independent workers fail at a constant rate.

    Excludes: Shared outages and repair delays.

    References
    ----------
    Implementation reference: ``mlsysim.solvers.FailureIntervalModel``.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.GpuFailuresTraining10K
    >>> type(case.result).__name__
    'FailureIntervalResult'
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    component_mtbf: Quantity  # mean time between failures of one part
    n_components: int
    run_duration: Quantity

    @property
    def result(self):
        """Mean interval in hours and expected interruptions per run.

        Equation: Divide component life by worker count, then divide run time by that interval.
        """
        from ..solvers import FailureIntervalModel

        return FailureIntervalModel().solve(self.component_mtbf, self.n_components, self.run_duration)


class FailureIntervalSweepScenario(BaseScenario):
    """A job grows from a small group of workers to a fleet.

    Read ``intervals`` to see how long the job runs between failures. The interval shrinks even
    though no part becomes less reliable. In ``failures_per_day`` the same effect appears as a
    straight line.

    Notes
    -----
    Equation: Mean interval = component mean time between failures / component count.

    Assumptions: Components have identical independent stationary failure hazards. Their hazards add
    with fleet size.

    Excludes: Correlated failures, repairs, and time-varying failure rates.

    References
    ----------
    Implementation reference: ``mlsysim.physics.reliability.calc_mtbf_cluster``.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.GpuFailureLadder
    >>> str(next(iter(case.intervals.values())))
    '6250.0 h'
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    component_mtbf: Quantity  # mean time between failures of one part
    sizes: List[int]  # component counts to compare

    @property
    def intervals(self) -> Dict[int, Quantity]:
        """Mean failure intervals indexed by component count.

        Equation: Divide component lifetime by the number of components at each size.
        """
        from ...physics.reliability import calc_mtbf_cluster

        return {n: calc_mtbf_cluster(self.component_mtbf, n) for n in self.sizes}

    @property
    def failures_per_day(self) -> Dict[int, float]:
        """Expected failures per day by job size.

        Equation: One day divided by each mean interval.
        """
        return {n: (Q_(1, "day") / t).to("").magnitude for n, t in self.intervals.items()}


class SeriesFailureScenario(BaseScenario):
    """A training job depends on several kinds of parts in each node.

    A reliable part can cause most stops if the node contains enough of them. Compare the
    contributions in ``result`` before deciding which part to improve.

    Notes
    -----
    Equation: For each part type, ``SeriesFailureModel`` divides its count per node by its mean
    life in hours and by devices per node. These per-device rates form ``component_rates``. Their
    sum times the device count gives ``system_rate``. Its reciprocal gives hours between stops.

    Assumptions: Parts fail independently at constant rates. Any failure stops the job. A partial
    node contributes only its share of the node rate.

    Excludes: Redundant paths and failures with a common cause.

    References
    ----------
    Implementation reference: ``mlsysim.solvers.SeriesFailureModel``.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.FullSystemFailures10K
    >>> type(case.result).__name__
    'SeriesFailureResult'
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    n_devices: int
    devices_per_node: int
    component_mttf: Dict[str, Quantity]  # mean lifetime by part type
    per_node: Dict[str, int]  # counts of parts that can each stop a node on their own

    @property
    def result(self):
        """Failure rates per hour and mean time to failure in hours.

        Equation: Multiply the sum of per-device contributions by the device count.
        """
        from ..solvers import SeriesFailureModel

        return SeriesFailureModel().solve(self.n_devices, self.devices_per_node, self.component_mttf, self.per_node)


class CheckpointIntervalScenario(BaseScenario):
    """A training job pauses to save its progress.

    Frequent saves waste time writing, while long gaps leave more work to repeat. At the interval in
    ``result``, those costs balance. Moving a little to either side changes total waste very little.

    Notes
    -----
    Equation: ``CheckpointIntervalModel`` minimizes write time / interval + half the interval /
    mean time between failures. A failure can strike anywhere between saves, so on average the job
    repeats half an interval.

    Assumptions: Failures are rare and uniform within an interval. Writes take a small share of
    the interval. The estimate can exceed unity if a write takes longer than the interval.

    Excludes: Restart time and writes hidden behind computation.

    References
    ----------
    Implementation reference: ``mlsysim.physics.quantities.memory_from_params``,
    ``mlsysim.solvers.CheckpointIntervalModel``,
    ``mlsysim.physics.reliability.calc_checkpoint_waste``.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.Gpt3CheckpointInterval10K
    >>> str(case.checkpoint_bytes)
    '2450000000000.0 B'
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    mtbf: Quantity  # mean time between job interruptions
    workload: Optional[Workload] = None
    bytes_per_param: Optional[Quantity] = None
    write_bandwidth: Optional[Quantity] = None  # sustained checkpoint bytes per second
    write_time: Optional[Quantity] = None  # overrides size and bandwidth for the interval
    # Scale the optimum interval to compare the cost of saving earlier or later.
    miss_factors: Optional[List[float]] = None

    @property
    def checkpoint_bytes(self) -> Quantity:
        """Checkpoint size in bytes. This requires both ``workload`` and ``bytes_per_param``.

        Equation: Parameters times checkpoint bytes per parameter.
        """
        from ...physics.quantities import memory_from_params

        return memory_from_params(self.workload.parameters, self.bytes_per_param).to("byte")

    @property
    def t_write(self) -> Quantity:
        """Time to save in seconds. Supply ``write_time`` or size inputs and bandwidth.

        Equation: Use the supplied duration if present. Otherwise divide checkpoint bytes by write
        bandwidth.
        """
        if self.write_time is not None:
            return self.write_time.to("second")
        return (self.checkpoint_bytes / self.write_bandwidth).to("second")

    @property
    def result(self):
        """Best interval in seconds and estimated shares spent writing and repeating work.

        Equation: Minimize write time / interval + half the interval / mean time between failures.
        """
        from ..solvers import CheckpointIntervalModel

        return CheckpointIntervalModel().solve(self.t_write, self.mtbf)

    def waste_at(self, interval: Quantity) -> float:
        """Estimated write and rework overhead per unit of training time, without a cap.

        Equation: Add write time / interval to half the interval / mean time between failures.
        """
        from ...physics.reliability import calc_checkpoint_waste

        return calc_checkpoint_waste(self.t_write, interval, self.mtbf)

    def miss_penalty(self, factor: float) -> float:
        """Fractional increase in waste relative to the best schedule.

        Equation: Divide waste at the scaled interval by minimum waste and subtract unity.
        """
        r = self.result
        return self.waste_at(factor * r.interval) / r.waste - 1


class RecoveryBudgetScenario(BaseScenario):
    """A failed worker forces the whole job to reload a checkpoint.

    Faster storage shortens the read, but workers still wait for detection and restart. Read
    ``result`` for the daily loss across all devices, including those that never failed.

    Notes
    -----
    Equation: ``RecoveryBudgetModel`` computes restart time in seconds and device-hours lost per
    day. Daily loss = failures per day times restart duration times device count.

    Assumptions: State size uses the specified bytes-per-parameter convention and independent
    component hazards determine failure cadence.

    Excludes: Unlisted restart stages, correlated faults, and runtime measurement.

    References
    ----------
    Implementation reference: ``mlsysim.physics.quantities.memory_from_params``,
    ``mlsysim.physics.reliability.calc_mtbf_cluster``, ``mlsysim.solvers.RecoveryBudgetModel``.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.Gpt3RecoveryBudget1K
    >>> str(case.checkpoint_bytes)
    '2450000000000.0 B'
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    workload: Workload
    bytes_per_param: Quantity
    recovery: Any  # restart phases and storage bandwidth
    component_mtbf: Quantity  # mean time between failures of one part
    n_devices: int

    @property
    def checkpoint_bytes(self) -> Quantity:
        """State bytes that must be restored after failure.

        Equation: Parameters times checkpoint bytes per parameter.
        """
        from ...physics.quantities import memory_from_params

        return memory_from_params(self.workload.parameters, self.bytes_per_param).to("byte")

    @property
    def result(self):
        """Restart time in seconds and device-hours lost per day.

        Equation: Daily loss = failures per day times restart duration times device count.
        """
        from ...physics.reliability import calc_mtbf_cluster
        from ..solvers import RecoveryBudgetModel

        return RecoveryBudgetModel().solve(
            self.checkpoint_bytes, self.recovery, calc_mtbf_cluster(self.component_mtbf, self.n_devices), self.n_devices
        )


class HotSpareScenario(BaseScenario):
    """A training job keeps spare devices powered and ready.

    The spares cost money even on quiet days. Read ``breakeven`` for the recovery time they must
    save per failure. The hourly price cancels when active and spare devices cost the same.

    Notes
    -----
    Equation: Required minutes saved = daily spare bill / daily value of saving a minute per stop.

    Assumptions: Daily spare rental is compared with saved billed device-time on every modeled
    failure. All affected devices benefit from the same recovery reduction.

    Excludes: Placement constraints, failure overlap, and service-value pricing beyond rental cost.

    References
    ----------
    Derivation: Each minute saved releases the entire job. Multiply that credit by daily failures
    before comparing it with a day of spare rental.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.HotSpareNode10K
    >>> print(f"{case.spare_cost_per_day.m_as('USD'):.1f} USD")
    384.0 USD
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    failures: Any  # SeriesFailureScenario
    spare_devices: int
    device_hour_rate: Quantity  # USD per device-hour

    @property
    def spare_cost_per_day(self) -> Quantity:
        """Rental cost of keeping every spare idle for a day (USD per stated day).

        Equation: ``spare_devices * device_hour_rate * one_day``.
        """
        return (self.spare_devices * self.device_hour_rate * Q_(1, "day")).to("USD")

    @property
    def value_per_minute(self) -> Quantity:
        """Daily rental value of removing one minute from each recovery (USD per stated day).

        Equation: Expected daily failures times affected devices times hourly price times one
        minute.
        """
        r = self.failures.result
        return (r.failures_per_day * self.failures.n_devices * self.device_hour_rate * Q_(1, "minute")).to("USD")

    @property
    def breakeven(self) -> Quantity:
        """Recovery time that each spare intervention must save to cover daily spare cost (seconds).

        Equation: ``spare_cost_per_day / value_per_minute * one_minute``.
        """
        return (self.spare_cost_per_day / self.value_per_minute * Q_(1, "minute")).to("second")


class StragglerCostScenario(BaseScenario):
    """A slow worker holds up every training step.

    Faster peers finish early and wait at the barrier. Read ``throughput`` for the fraction of
    normal progress and ``idle_cost`` for the price of that lost work across the fleet.

    Notes
    -----
    Equation: Step duration = healthy duration / slow worker's fraction of normal speed.

    Assumptions: One slower worker stalls every synchronous step. Worker counts, task work, and
    hourly prices remain constant.

    Excludes: Asynchronous execution and selective worker replacement.

    References
    ----------
    Derivation: The barrier releases at the last arrival, so every worker completes the same number
    of steps as the slowest worker.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.HalfSpeedStraggler1K
    >>> str(case.slow_step)
    '2.0 s'
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    n_devices: int
    step_time: Quantity
    slow_speed: float  # fraction of normal processing speed
    device_hour_rate: Quantity  # USD per device-hour

    @property
    def slow_step(self) -> Quantity:
        """Synchronous step duration imposed by the slower worker (seconds).

        Equation: ``step_time / slow_speed``.
        """
        return (self.step_time / self.slow_speed).to("second")

    @property
    def throughput(self) -> float:
        """Throughput retained relative to the healthy step.

        Equation: ``step_time / slow_step``.
        """
        return (self.step_time / self.slow_step).to("").magnitude

    @property
    def idle_cost(self) -> Quantity:
        """One-hour fleet rental attributed to the lost throughput fraction (USD).

        Equation: ``n_devices * device_hour_rate * (1 - throughput) * one_hour``.
        """
        return (self.n_devices * self.device_hour_rate * (1 - self.throughput) * Q_(1, "hour")).to("USD")


class HealthProbeScenario(BaseScenario):
    """A server stops answering between health checks.

    Waiting for repeated misses delays removal but avoids acting on an isolated timeout. The ends of
    ``detection_window`` differ by a probe period because the crash can just miss a check.

    Notes
    -----
    Equation: The first probe can start as soon as the server fails. For N misses, the earliest
    removal takes N minus one probe intervals plus the final timeout. A failure just after a probe
    adds another interval. The success threshold affects only reinstatement.

    Assumptions: A constant-interval probe requires the stated number of misses and uses a constant
    timeout.

    Excludes: Probe jitter, recovery oscillation, and correlated probe failures.

    References
    ----------
    Implementation reference: ``mlsysim.physics.reliability.calc_probe_detection_window``.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.InferenceReadinessProbe
    >>> type(case.detection_window).__name__
    'tuple'
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    interval: Quantity
    timeout: Quantity
    failure_threshold: int  # consecutive misses before removal
    success_threshold: int  # successes for reinstatement, unused in removal timing

    @property
    def detection_window(self):
        """Earliest and latest removal times in seconds.

        Equation: Count probe gaps before the final timeout. A just-missed probe adds another
        period.
        """
        from ...physics.reliability import calc_probe_detection_window

        return calc_probe_detection_window(self.interval, self.timeout, self.failure_threshold)


class SdcExposureScenario(BaseScenario):
    """A training step can finish with a silently corrupted value.

    Longer steps and more devices both increase exposure. Read ``p_step`` for the chance of any
    corruption. Several events in the same step count only once in ``run_events``.

    Notes
    -----
    Equation: Raise the event-free probability per device-hour to the exposure and take the
    complement.

    Assumptions: Independent event-bearing steps repeat under a stationary per-device event
    probability.

    Excludes: Multiple corruptions inside one step are not separately counted by the step
    probability conversion.

    References
    ----------
    Implementation reference: ``mlsysim.physics.reliability.calc_step_event_probability``.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.SdcExposure10K
    >>> round(case.exposure, 4)
    5.5556
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    n_devices: int
    event_rate: float  # probability per device-hour
    step_time: Quantity
    run_duration: Optional[Quantity] = None

    @property
    def exposure(self) -> float:
        """Device-hours at risk in a step.

        Equation: Multiply device count by step duration in hours.
        """
        return self.n_devices * self.step_time.to("hour").magnitude

    @property
    def p_step(self) -> float:
        """Probability that a step contains at least one corruption.

        Equation: Raise the event-free probability per device-hour to the exposure and take the
        complement.
        """
        from ...physics.reliability import calc_step_event_probability

        return calc_step_event_probability(self.event_rate, self.n_devices, self.step_time)

    @property
    def steps_between(self) -> float:
        """Mean wait in steps until corruption, infinite if corruption is impossible.

        Equation: Take the reciprocal of the step probability. A zero probability gives infinite
        wait.
        """
        probability = self.p_step
        return 1 / probability if probability else _math.inf

    @property
    def interval(self) -> Quantity:
        """Mean duration until an event-bearing step (hours).

        Equation: ``steps_between * step_time``.
        """
        from ...core._validation import validate_positive

        validate_positive(self.step_time, "step_time")
        return (self.steps_between * self.step_time).to("hour")

    @property
    def run_events(self) -> Optional[float]:
        """Expected count of affected steps, or None without a run duration.

        Equation: ``run_duration / interval``.
        """
        from ...core._validation import validate_nonnegative

        if self.run_duration is None:
            return None
        validate_nonnegative(self.run_duration, "run_duration")
        return (self.run_duration / self.interval).to("").magnitude


class AvailabilityScenario(BaseScenario):
    """A service can require every component or survive on any replica.

    Compare ``all_up`` with ``any_up``. Adding a required part lowers uptime, while adding an
    independent copy lowers the chance of a complete outage.

    Notes
    -----
    Equation: Raise uptime to the component count for all up, or downtime fraction to the replica
    count for all down.

    Assumptions: Components or replicas have identical stationary independent uptime probabilities.
    The job needs every component while the replicated service needs any replica.

    Excludes: Shared failure domains and failover delay.

    References
    ----------
    Implementation reference: ``mlsysim.physics.reliability.calc_all_up_availability``,
    ``mlsysim.physics.reliability.calc_downtime``,
    ``mlsysim.physics.reliability.calc_availability_stacked``.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.NodeAvailability1K
    >>> round(case.all_up, 4)
    0.3677
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    availability: float  # single-component uptime fraction
    n_components: int

    @property
    def all_up(self) -> float:
        """Probability that every required component is simultaneously up.

        Equation: Raise component availability to the number of required parts.
        """
        from ...physics.reliability import calc_all_up_availability

        return calc_all_up_availability(self.availability, self.n_components)

    def required_availability(self, all_up_target: float) -> float:
        """Uptime fraction each component needs to meet the job target.

        Equation: Take the component-count root of the target probability.
        """
        return all_up_target ** (1 / self.n_components)

    def downtime(self, interval: Quantity) -> Quantity:
        """Expected single-component downtime over the supplied duration.

        Equation: Multiply interval length by the unavailable fraction.
        """
        from ...physics.reliability import calc_downtime

        return calc_downtime(self.availability, interval)

    @property
    def downtime_per_year(self) -> Quantity:
        """Expected single-component downtime over the package's year convention (minutes).

        Equation: Multiply the length of a year by the single-component outage fraction.
        """
        from ...core.units import DAYS_PER_YEAR, Q_

        return self.downtime(Q_(DAYS_PER_YEAR, "day")).to("minute")

    # A single surviving replica can serve requests.
    replicas: int = 1

    @property
    def any_up(self) -> float:
        """Availability of independent replicas when one surviving replica is sufficient.

        Equation: Take the complement of the single-copy outage fraction raised to the replica
        count.
        """
        from ...physics.reliability import calc_availability_stacked

        return calc_availability_stacked(self.availability, self.replicas)

    @property
    def replicated_downtime_per_year(self) -> Quantity:
        """Expected outage of the any-replica-up service over the modeled year (minutes).

        Equation: Multiply the length of a year by the probability that all copies are down.
        """
        from ...physics.reliability import calc_all_up_availability
        from ...core.units import DAYS_PER_YEAR, Q_

        all_down = calc_all_up_availability(1 - self.availability, self.replicas)
        return (all_down * Q_(DAYS_PER_YEAR, "day")).to("minute")


class QueryExtractionBudgetScenario(BaseScenario):
    """A customer collects model answers to train a copy.

    A subscription trades a daily quota for a lower bill when its effective price beats the
    per-query price. Read ``full_set_lifetime`` for the cost under a lifetime cap. Only answers
    beyond that cap incur overage charges.

    Notes
    -----
    Equation: Bill = prorated fees within the allowance + excess answers times unit price.

    Assumptions: Answers fill the daily quota continuously and prorated tier charges are permitted.

    Excludes: Calendar rounding, failed queries, and a prediction that the supplied answer budget
    reaches target fidelity.

    References
    ----------
    Derivation: A full quota day buys the daily allowance. Divide its fee by that allowance to price
    each eligible answer.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> scenario = Scenarios.ResNet50ApiExtractionBudget
    >>> round(float(scenario.collection_days), 4)
    500.0
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    training_cost: Quantity  # USD to train the victim model
    extraction_queries: float  # answers for the target fidelity
    target_fidelity: float  # agreement with the victim the extractor aims for
    price_per_query: Quantity  # USD, pay-as-you-go
    tier_price: Quantity  # USD per billing period
    tier_daily_quota: float  # queries per day on the paid tier
    billing_period: Quantity  # days per tier billing period
    lifetime_allowance: float  # queries per principal before overage billing

    def _tier_fee_per_day(self) -> Quantity:
        return (self.tier_price / self.billing_period.to("day").magnitude).to("USD")

    def tier_days(self, queries) -> float:
        """Collection days for ``queries`` answers when the daily tier quota is fully used;
        fractional days are allowed.

        Equation: ``queries / tier_daily_quota``.
        """
        return queries / self.tier_daily_quota

    def pay_per_query_cost(self, queries) -> Quantity:
        """USD billed for ``queries`` answers at the supplied per-query price.

        Equation: Queries times price per answer.
        """
        return (queries * self.price_per_query).to("USD")

    def tier_cost(self, queries) -> Quantity:
        """USD in prorated tier fees for the days needed to collect ``queries`` answers.

        Equation: Collection days times daily fee.
        """
        return (self.tier_days(queries) * self._tier_fee_per_day()).to("USD")

    def lifetime_cost(self, queries) -> Quantity:
        """Total bill in USD under the lifetime cap.

        Equation: Add prorated fees up to the cap and per-query charges for any excess.
        """
        within = min(queries, self.lifetime_allowance)
        overage = max(queries - self.lifetime_allowance, 0)
        return (self.tier_cost(within) + self.pay_per_query_cost(overage)).to("USD")

    @property
    def collection_days(self) -> float:
        """Days required to collect the full target answer set at the daily tier quota.

        Equation: Target answer count divided by daily quota.
        """
        return self.tier_days(self.extraction_queries)

    @property
    def full_set_pay_per_query(self) -> Quantity:
        """USD for all target answers under pure per-query billing.

        Equation: Target answer count times price per answer.
        """
        return self.pay_per_query_cost(self.extraction_queries)

    @property
    def full_set_tier(self) -> Quantity:
        """USD for all target answers under the daily-quota tier model.

        Equation: Collection days times daily subscription fee.
        """
        return self.tier_cost(self.extraction_queries)

    @property
    def allowance_fees(self) -> Quantity:
        """USD in tier fees needed to exhaust the lifetime allowance.

        Equation: Allowance divided by daily quota times daily fee.
        """
        return self.tier_cost(self.lifetime_allowance)

    @property
    def overage_cost(self) -> Quantity:
        """Total overage charge in USD for the target set.

        Equation: Multiply queries beyond the allowance by the per-query price.
        """
        return self.pay_per_query_cost(max(self.extraction_queries - self.lifetime_allowance, 0))

    @property
    def full_set_lifetime(self) -> Quantity:
        """USD for the full target answer set under the lifetime-allowance policy.

        Equation: Tier fees on eligible answers plus the charge for excess answers.
        """
        return self.lifetime_cost(self.extraction_queries)

    @property
    def tier_share_of_training(self) -> float:
        """Dimensionless tier-extraction bill divided by the victim model's stated training cost.

        Equation: Tier bill / training bill.
        """
        return (self.full_set_tier / self.training_cost).to("").magnitude


class OutputShapingScenario(BaseScenario):
    """A prediction service returns fewer scores and rounds those it keeps.

    Filtering removes entire entries, while rounding merges nearby values. Compare
    ``entries_removed`` with ``retained_bits``. Including both endpoints adds a possible score
    level.

    Notes
    -----
    Equation: Retained entry fraction = returned classes / total classes. Bits = base-two logarithm
    of distinct levels.

    Assumptions: Positive top-k count and decimal rounding of scores in [0,1].

    Excludes: An attack-success model or information-theoretic privacy guarantee.

    References
    ----------
    Derivation: Each decimal place subdivides a score interval into ten bins. The upper endpoint
    contributes a separate level.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> scenario = Scenarios.ImageNetTop5RoundedScores
    >>> round(float(scenario.scores_reduction), 4)
    200.0
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    class_count: int
    top_k: int
    from_decimals: int
    to_decimals: int

    @property
    def scores_reduction(self) -> float:
        """Dimensionless full-score count divided by returned top-k score count.

        Equation: ``class_count / top_k``.
        """
        return self.class_count / self.top_k

    @property
    def entries_removed(self) -> float:
        """Fraction of score entries suppressed by returning only the top-k entries.

        Equation: ``1 - top_k / class_count``.
        """
        return 1 - self.top_k / self.class_count

    @property
    def decimal_digits_removed(self) -> int:
        """Number of decimal places removed from each returned score.

        Equation: ``from_decimals - to_decimals``.
        """
        return self.from_decimals - self.to_decimals

    @property
    def bits_removed(self) -> float:
        """Reduction in decimal precision expressed in bits.

        Equation: Decimal places removed times the base-two logarithm of ten.
        """
        from ...physics.privacy import calc_level_bits

        return calc_level_bits(10**self.decimal_digits_removed)

    @property
    def retained_bits(self) -> float:
        """Bits per rounded score based on the number of distinct levels.

        Equation: Take the base-two logarithm of the level count including both endpoints.
        """
        from ...physics.privacy import calc_level_bits

        return calc_level_bits(10**self.to_decimals + 1)


class DataParallelAttackSurfaceScenario(BaseScenario):
    """Training replicas exchange gradients across a fleet.

    Gathering individual gradients preserves each contribution but moves more copies as the group
    grows. Read ``gather_traffic_ratio`` to compare that traffic with a ring that combines
    contributions in transit.

    Notes
    -----
    Equation: Divide the number of other replicas by the ring traffic per gradient vector.

    Assumptions: Equal data-parallel replicas and the supplied parameter widths. Ratio comparisons
    require multiple replicas.

    Excludes: Cryptographic protocol work, optimizer state beyond the declared checkpoint width, and
    communication overlap.

    References
    ----------
    Derivation: Each peer contributes a whole gradient to a gather. A ring sends chunks during both
    reduction and redistribution.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> scenario = Scenarios.ReferenceJobAttackSurface
    >>> round(float(scenario.accelerators), 4)
    1024.0
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    workload: Workload
    fleet: Fleet
    dp_degree: int  # number of data-parallel replicas
    gradient_bytes_per_param: Quantity
    checkpoint_bytes_per_param: Quantity
    weight_bytes_per_param: Optional[Quantity] = None  # serving weights, when quoted

    @property
    def accelerators(self) -> int:
        """Total number of accelerators in the fleet.

        Equation: ``fleet.total_accelerators``.
        """
        return self.fleet.total_accelerators

    @property
    def nodes(self) -> int:
        """Number of nodes in the fleet.

        Equation: ``fleet.count``.
        """
        return self.fleet.count

    @property
    def accelerators_per_node(self) -> int:
        """Accelerators installed on each node.

        Equation: ``fleet.node.accelerators_per_node``.
        """
        return self.fleet.node.accelerators_per_node

    @property
    def accelerators_per_replica(self) -> float:
        """Mean accelerator count allocated to each data-parallel replica.

        Equation: ``accelerators / dp_degree``.
        """
        return self.accelerators / self.dp_degree

    @property
    def gradient_bytes(self) -> Quantity:
        """Bytes in one replica's parameter gradients, using the declared gradient width.

        Equation: Parameters times bytes per gradient.
        """
        from ...physics.quantities import memory_from_params

        return memory_from_params(self.workload.parameters, self.gradient_bytes_per_param).to("byte")

    @property
    def checkpoint_bytes(self) -> Quantity:
        """Bytes in one parameter checkpoint, using the declared checkpoint width.

        Equation: Parameters times checkpoint bytes per parameter.
        """
        from ...physics.quantities import memory_from_params

        return memory_from_params(self.workload.parameters, self.checkpoint_bytes_per_param).to("byte")

    @property
    def weight_bytes(self) -> Quantity:
        """Bytes in the optional serving checkpoint. Requires ``weight_bytes_per_param``.

        Equation: Parameters times bytes per weight.
        """
        from ...physics.quantities import memory_from_params

        return memory_from_params(self.workload.parameters, self.weight_bytes_per_param).to("byte")

    @property
    def allreduce_factor(self) -> float:
        """Bytes sent by each worker per gradient byte.

        Equation: Twice the fraction of chunks owned by other replicas.
        """
        from ...physics.communication import calc_ring_allreduce_data_factor

        return calc_ring_allreduce_data_factor(self.dp_degree)

    @property
    def gather_factor(self) -> float:
        """Per-worker gathered gradient copies from the other data-parallel replicas.

        Equation: ``dp_degree - 1``.
        """
        return self.dp_degree - 1

    @property
    def gather_traffic_ratio(self) -> float:
        """Gather bytes per ring byte for a group with multiple replicas.

        Equation: ``gather_factor / allreduce_factor``.
        """
        return self.gather_factor / self.allreduce_factor


class ThroughputCostScenario(BaseScenario):
    """A service enables a safeguard and handles fewer requests per second.

    Read ``overhead`` to compare the loss with the original capacity. The same absolute drop
    consumes a larger share on a slower system.

    Notes
    -----
    Equation: Lost fraction = drop in rate / baseline rate.

    Assumptions: The two rates describe the same workload and resource allocation.

    Excludes: Causal attribution of observed rate changes or a latency model.

    References
    ----------
    Derivation: Subtract the protected rate from the baseline to count missing completions in the
    same time window.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> scenario = Scenarios.SecureMultiTenantServing
    >>> round(float(scenario.rate_lost.magnitude), 4)
    150.0
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    baseline_rate: Quantity
    controlled_rate: Quantity

    @property
    def rate_lost(self) -> Quantity:
        """Throughput removed by controls, expressed in the baseline rate's units.

        Equation: Baseline rate minus controlled rate.
        """
        return (self.baseline_rate - self.controlled_rate).to(self.baseline_rate.units)

    @property
    def overhead(self) -> float:
        """Fraction of baseline throughput lost under the controls, for the same workload and
        resource budget.

        Equation: Lost rate / baseline rate.
        """
        return (1 - self.controlled_rate / self.baseline_rate).to("").magnitude


class ProtectedMemoryFitScenario(BaseScenario):
    """A model must fit its weights in protected memory.

    Narrower weights leave more room for other data. Even when ``capacity_share`` falls below unity,
    intermediate results can still exhaust memory.

    Notes
    -----
    Equation: Weight share = parameter count times bytes per weight / usable capacity.

    Assumptions: Weight-only residency in the declared protected-memory capacity.

    Excludes: Activations, allocator reserve, enclave metadata, and execution speed.

    References
    ----------
    Derivation: Each parameter occupies its own weight slot. The device must hold all slots
    simultaneously.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> scenario = Scenarios.ResNet18Fp32InSgxEnclave
    >>> round(float(scenario.weight_bytes.magnitude), 4)
    46800000.0
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    workload: Workload
    hardware: HardwareNode
    bytes_per_weight: Quantity

    @property
    def weight_bytes(self) -> Quantity:
        """Parameter-weight storage in bytes at the declared precision. Activations and workspace
        are excluded.

        Equation: Parameters times bytes per weight.
        """
        from ...physics.quantities import memory_from_params

        return memory_from_params(self.workload.parameters, self.bytes_per_weight / Q_(1, "param")).to("byte")

    @property
    def capacity(self) -> Quantity:
        """Registered memory reservation, including any unavailable portion.

        Equation: ``hardware.memory.capacity``.
        """
        return self.hardware.memory.capacity

    @property
    def fit_capacity(self) -> Quantity:
        """Memory available for weights before activations and workspace.

        Equation: Use the reported usable capacity when present, otherwise the
        registered reservation.
        """
        memory = self.hardware.memory
        return memory.usable_capacity if memory.usable_capacity is not None else self.capacity

    @property
    def capacity_share(self) -> float:
        """Dimensionless weight-storage demand divided by protected-memory capacity. Values above
        one do not fit.

        Equation: Weight bytes / fit capacity.
        """
        return (self.weight_bytes / self.fit_capacity).to("").magnitude


class EncryptedInferenceLatencyScenario(BaseScenario):
    """A service can encrypt messages or compute on encrypted values.

    Transport adds a delay to each request. In ``fhe_latency``, fully homomorphic encryption
    stretches the entire computation, so slower baseline inference also increases the penalty.

    Notes
    -----
    Equation: Add transport overhead to plaintext time or multiply plaintext time by the encrypted
    compute factor.

    Assumptions: The encryption cost and homomorphic multiplier are supplied scenario inputs.

    Excludes: Cipher-specific implementation, accuracy effects, and independently predicted
    cryptographic cost.

    References
    ----------
    Derivation: The transport delay occurs outside inference. The homomorphic factor applies to the
    entire plaintext execution.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> scenario = Scenarios.HealthMonitoringEncryptedInference
    >>> round(float(scenario.encrypted_transport_latency.magnitude), 4)
    20.5
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    plaintext_latency: Quantity
    encryption_overhead: Quantity
    fhe_multiplier: float  # encrypted runtime divided by plaintext runtime

    @property
    def encrypted_transport_latency(self) -> Quantity:
        """Milliseconds for plaintext inference plus the supplied symmetric-encryption overhead.

        Equation: Plaintext time plus transport overhead.
        """
        return (self.plaintext_latency + self.encryption_overhead).to("ms")

    @property
    def fhe_latency(self) -> Quantity:
        """Seconds for plaintext inference scaled by the assumed homomorphic-encryption multiplier.

        Equation: Plaintext time times the homomorphic slowdown factor.
        """
        return (self.plaintext_latency * self.fhe_multiplier).to("second")


class GroupCommitScenario(BaseScenario):
    """A log batches records before writing them to durable storage.

    Sharing the flush cuts work per record. Compare the waits in ``result``. The first arrival also
    waits for the batch timer, even when the average work is small.

    Notes
    -----
    Equation: ``GroupCommitModel`` computes flush work per record and first and last waits in the
    input time unit. Divide flush duration by batch size for work. Add the timer to the first
    record's wait.

    Assumptions: The last record arrives as the timer expires.

    Excludes: Queueing behind earlier batches.

    References
    ----------
    Implementation reference: ``mlsysim.solvers.GroupCommitModel.solve``.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> scenario = Scenarios.IntentQuorumGroupCommit
    >>> round(float(scenario.result.work_per_record.magnitude), 4)
    0.25
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    batch_timer: Quantity
    flush_time: Quantity
    batch_size: int

    @property
    def result(self):
        """Flush work per record and first and last waits in the input time unit.

        Equation: Divide flush duration by batch size for work. Add the timer to the first record's
        wait.
        """
        from ..solvers import GroupCommitModel

        return GroupCommitModel().solve(self.batch_timer, self.flush_time, self.batch_size)


class SnapshotVolumeScenario(BaseScenario):
    """A task saves its growing state every few turns.

    A full snapshot writes old turns again each time. Compare byte totals in ``result``. Saving only
    changes keeps the volume proportional to progress even as full snapshots grow.

    Notes
    -----
    Equation: ``SnapshotVolumeModel`` computes bytes written as full snapshots and as increments.
    Sum accumulated state at each stride boundary for full writes, or only new state for increments.

    Assumptions: Each turn adds equal state.

    Excludes: Compression and a partial trailing stride.

    References
    ----------
    Implementation reference: ``mlsysim.solvers.SnapshotVolumeModel.solve``.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> scenario = Scenarios.GrowingTrajectorySnapshots
    >>> round(float(scenario.result.checkpoints), 4)
    100.0
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    turns: int
    stride: int  # turns between saves
    state_growth: Quantity  # bytes added per turn

    @property
    def result(self):
        """Bytes written as full snapshots and as increments.

        Equation: Sum accumulated state at each stride boundary for full writes, or only new state
        for increments.
        """
        from ..solvers import SnapshotVolumeModel

        return SnapshotVolumeModel().solve(self.turns, self.stride, self.state_growth)


class CheckpointTraceScenario(BaseScenario):
    """A task saves its state periodically and crashes at known turns.

    Short gaps cost more pauses but leave fewer turns to recover. Read ``result`` for the cheapest
    tested gap. Replaying a log can make a longer gap worthwhile than rerunning tools.

    Notes
    -----
    Equation: ``CheckpointTraceModel`` charges a pause at each stride boundary and at the final
    turn, counting each save once. Each crash costs a restore plus the time to rebuild turns since
    the last save. A crash on a save loses no turns.

    Assumptions: The same crash positions apply to each schedule.

    Excludes: Crashes during recovery.

    References
    ----------
    Implementation reference: ``mlsysim.solvers.CheckpointTraceModel.solve``.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> scenario = Scenarios.TwoCrashCheckpointTrace
    >>> round(float(scenario.result.checkpoints[10]), 4)
    10.0
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    turns: int
    crashes: List[int]  # turns where the task fails
    strides: List[int]  # candidate gaps in turns
    pause: Quantity  # per checkpoint, including durable publication
    restore: Quantity  # per crash
    rebuild_per_turn: Quantity  # read, validate, and fold one logged turn
    reexecute_per_turn: Quantity  # re-run one unlogged turn's model call and tools

    @property
    def result(self):
        """Overhead in seconds by stride and the best stride in turns.

        Equation: Add checkpoint pauses, restores and the cost of recovering turns since the last
        save.
        """
        from ..solvers import CheckpointTraceModel

        return CheckpointTraceModel().solve(
            self.turns,
            self.crashes,
            self.strides,
            self.pause,
            self.restore,
            self.rebuild_per_turn,
            self.reexecute_per_turn,
        )

    def stride_overhead(self, stride: float, lost_turn_cost: Quantity) -> Quantity:
        """Average pause and lost work per turn in seconds, assuming uniformly timed crashes.

        Equation: Add pause / stride to crashes per turn times half a stride times cost per lost
        turn. Only the crash count matters. Restore time drops out of stride comparisons
        because every stride pays it equally.
        """
        from ...physics.reliability import calc_stride_overhead

        return calc_stride_overhead(self.pause, stride, len(self.crashes) / self.turns, lost_turn_cost)


class RetentionCostScenario(BaseScenario):
    """A service keeps a task log and a copy of its workspace.

    Each turn adds to the log, while the workspace incurs a single storage charge for the period.
    Compare the bill in ``result`` with the cost of another attempt. A short log can still leave a
    large workspace bill.

    Notes
    -----
    Equation: ``RetentionCostModel`` computes retained bytes and storage charges in USD. Multiply
    workspace plus all log bytes by storage rate and retention time.

    Assumptions: All bytes stay for the full period.

    Excludes: Retrieval fees and deduplication.

    References
    ----------
    Implementation reference: ``mlsysim.solvers.RetentionCostModel.solve``.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> scenario = Scenarios.RepairTrajectoryRetention
    >>> round(float(scenario.result.log_bytes.magnitude), 4)
    3960000.0
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    turns: int
    envelope: Quantity  # event envelopes per turn
    payload: Quantity  # delivered inputs and result bodies per turn
    workspace: Quantity  # one immutable workspace snapshot
    rate: Quantity  # object storage, USD per byte-time
    period: Quantity
    attempt_cost: Quantity  # USD of one attempt

    @property
    def result(self):
        """Retained bytes and storage charges in USD.

        Equation: Multiply workspace plus all log bytes by storage rate and retention time.
        """
        from ..solvers import RetentionCostModel

        return RetentionCostModel().solve(
            self.turns, self.envelope, self.payload, self.workspace, self.rate, self.period, self.attempt_cost
        )


class RepairBreakEvenScenario(BaseScenario):
    """A failed task can try a local repair before starting over.

    A failed repair costs time and tokens before the full rebuild. Read ``result`` for the success
    rates needed to save time and money. Validation takes time even when it adds no token charges.

    Notes
    -----
    Equation: ``RepairBreakEvenModel`` computes break-even success fractions for time and USD.
    Divide repair cost by fallback cost separately for time and money.

    Assumptions: A successful repair avoids the entire fallback.

    Excludes: Repeated repair attempts.

    References
    ----------
    Implementation reference: ``mlsysim.solvers.RepairBreakEvenModel.solve``.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> scenario = Scenarios.TestConfigRepairVsRebuild
    >>> round(float(scenario.result.fallback_time.magnitude), 4)
    86.6
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    unwind_time: Quantity  # compensation
    rebuild_time: Quantity  # rebuild to the same readiness endpoint
    rebuild_input: int  # rebuild model tokens
    rebuild_output: int  # generated tokens
    repair_input: int  # the whole isolated repair request
    repair_output: int  # generated tokens
    startup_time: Quantity  # pre-output processing, not a measured time to first token
    output_rate: Quantity  # tokens per second
    validation_time: Quantity  # local validation, charged on success and failure
    input_price: Quantity  # USD per token
    output_price: Quantity  # USD per output token
    assumed_success: float  # a policy comparison, not a measurement

    @property
    def result(self):
        """Break-even success fractions for time and USD.

        Equation: Divide repair cost by fallback cost separately for time and money.
        """
        from ..solvers import RepairBreakEvenModel

        return RepairBreakEvenModel().solve(
            self.unwind_time,
            self.rebuild_time,
            self.rebuild_input,
            self.rebuild_output,
            self.repair_input,
            self.repair_output,
            self.startup_time,
            self.output_rate,
            self.validation_time,
            self.input_price,
            self.output_price,
            self.assumed_success,
        )


class IrreversibleLossScenario(BaseScenario):
    """A small rollout catches some harmful changes before wider release.

    Even caught changes can leave damage behind. Read ``result`` for the loss avoided by improving
    detection. If rollback restores nothing, better detection alone saves nothing here.

    Notes
    -----
    Equation: ``IrreversibleLossModel`` computes expected loss and savings per attempt in USD.
    Multiply defect probability by impact and the fraction left after detection and recovery.

    Assumptions: Caught changes recover the same share of damage.

    Excludes: Changes in defect frequency.

    References
    ----------
    Implementation reference: ``mlsysim.solvers.IrreversibleLossModel.solve``.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> scenario = Scenarios.RemediationCanaryPivotLoss
    >>> round(float(scenario.attempt_cost.magnitude), 4)
    20.45
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    workload: Any  # a RemediationWorkload (Agents.*)
    catch_step: float  # catch-rate increment for the sensitivity

    @property
    def attempt_cost(self) -> Quantity:
        """USD cost per attempt copied from the remediation workload profile.

        Equation: ``workload.attempt_cost``.
        """
        return self.workload.attempt_cost

    @property
    def result(self):
        """Expected loss and savings per attempt in USD.

        Equation: Multiply defect probability by impact and the fraction left after detection and
        recovery.
        """
        from ..solvers import IrreversibleLossModel

        w = self.workload
        return IrreversibleLossModel().solve(
            w.wrong_change_probability,
            w.wrong_change_impact,
            w.canary_catch_rate,
            w.canary_recovery_fraction,
            self.attempt_cost,
            self.catch_step,
        )


class UndetectedLoopScenario(BaseScenario):
    """An agent keeps repeating a failed action.

    Each turn adds its answer and the next observation to the following prompt. Compare the stopping
    points in ``result``. Elapsed time grows steadily, but the model rereads an ever longer history.

    Notes
    -----
    Equation: ``UndetectedLoopModel`` computes elapsed seconds, token counts and charges in USD. Sum
    successive prompt lengths and charge output tokens separately.

    Assumptions: Each turn appends equal amounts of text.

    Excludes: Prompt caching and history truncation.

    References
    ----------
    Implementation reference: ``mlsysim.solvers.UndetectedLoopModel.solve``.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> scenario = Scenarios.RepairLoopToTurnCeiling
    >>> round(float(scenario.result.appended_per_turn), 4)
    1100.0
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    first_input: int  # tokens
    output_per_turn: int  # generated tokens
    observation_per_turn: int  # appended error observation
    turn_time: Quantity  # complete serial turn
    ceiling: int  # turns, counted from the loop's start
    stop_after: int  # intervention after this completed turn
    context_window: int  # combined input and output capacity, tokens
    input_price: Quantity  # USD per token
    output_price: Quantity  # USD per output token

    @property
    def result(self):
        """Elapsed seconds, token counts and charges in USD.

        Equation: Sum successive prompt lengths and charge output tokens separately.
        """
        from ..solvers import UndetectedLoopModel

        return UndetectedLoopModel().solve(
            self.first_input,
            self.output_per_turn,
            self.observation_per_turn,
            self.turn_time,
            self.ceiling,
            self.stop_after,
            self.context_window,
            self.input_price,
            self.output_price,
        )


class RetryAmplificationScenario(BaseScenario):
    """Several layers retry the same failing request.

    Each new attempt starts another set of downstream attempts. Read ``result`` for the calls
    reaching the dependency. Adding a retry layer multiplies the load.

    Notes
    -----
    Equation: ``RetryAmplificationModel`` computes worst-case call count at the dependency. Raise
    attempts per layer to the number of layers.

    Assumptions: Every layer exhausts the same attempt budget.

    Excludes: Early success and cancellation.

    References
    ----------
    Implementation reference: ``mlsysim.solvers.RetryAmplificationModel.solve``.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> scenario = Scenarios.ThreeLayerRetryAmplification
    >>> round(float(scenario.result.by_layer[0]), 4)
    1.0
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    layer_names: List[str]  # from the caller down to the dependency
    attempts_per_layer: int  # one try plus retries

    @property
    def result(self):
        """Worst-case call count at the dependency.

        Equation: Raise attempts per layer to the number of layers.
        """
        from ..solvers import RetryAmplificationModel

        return RetryAmplificationModel().solve(self.attempts_per_layer, len(self.layer_names))


class BulkheadAdmissionScenario(BaseScenario):
    """A stalled dependency ties up a shared worker pool.

    Limiting its workers preserves capacity for other requests at the price of queueing or
    rejection. Read ``result`` for the free workers. Increasing the waiting room alone cannot start
    more calls.

    Notes
    -----
    Equation: ``BulkheadAdmissionModel`` computes counts of active, waiting and rejected calls and
    free workers. Fill permitted workers first, then queue up to the limit and reject the remainder.

    Assumptions: Waiting calls hold no worker.

    Excludes: Completions during the burst.

    References
    ----------
    Implementation reference: ``mlsysim.solvers.BulkheadAdmissionModel.solve``.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> scenario = Scenarios.BlockingCallBulkhead
    >>> round(float(scenario.result.uncapped_occupied), 4)
    256.0
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    arrivals: int  # blocking calls in the burst
    workers: int  # shared pool
    worker_cap: int  # occupied workers the dependency may hold
    queue_cap: int  # waiting requests, which hold no worker

    @property
    def result(self):
        """Counts of active, waiting and rejected calls and free workers.

        Equation: Fill permitted workers first, then queue up to the limit and reject the remainder.
        """
        from ..solvers import BulkheadAdmissionModel

        return BulkheadAdmissionModel().solve(self.arrivals, self.workers, self.worker_cap, self.queue_cap)


class RetryJitterScenario(BaseScenario):
    """A group of clients retries after the same outage.

    Random delays spread the calls over a wider window. Compare rates in ``result``. A lower mean
    rate still permits short bursts.

    Notes
    -----
    Equation: ``RetryJitterModel`` computes synchronized and spread arrival rates in calls per
    second. Divide retry count by each arrival window.

    Assumptions: Retry times are uniform over the jitter span.

    Excludes: Peak guarantees and further retry rounds.

    References
    ----------
    Implementation reference: ``mlsysim.solvers.RetryJitterModel.solve``.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> scenario = Scenarios.RetryCohortJitter
    >>> round(float(scenario.result.synchronized_rate.magnitude), 4)
    64000.0
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    retries: int
    burst_window: Quantity  # stipulated window if all arrive together
    jitter_span: Quantity  # each retry's arrival drawn uniformly over this span

    @property
    def result(self):
        """Synchronized and spread arrival rates in calls per second.

        Equation: Divide retry count by each arrival window.
        """
        from ..solvers import RetryJitterModel

        return RetryJitterModel().solve(self.retries, self.burst_window, self.jitter_span)


class ReleaseFootprintScenario(BaseScenario):
    """A node keeps serving while a replacement model trains or rolls out.

    Read ``free_during_retrain`` for training headroom and ``free_after`` for the rollout. Even a
    small canary traffic share can require a complete copy.

    Notes
    -----
    Equation: Round devices per copy up before multiplying by the number of copies.

    Assumptions: A model copy can be partitioned across the counted devices. Optional retraining
    fields are supplied before using retraining properties.

    Excludes: Communication, KV cache, allocator reserve, packing efficiencies, and proof that a
    distributed serving layout executes.

    References
    ----------
    Derivation: Each copy reserves whole devices, so unused space on its last device cannot serve
    another copy.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> scenario = Scenarios.DlrmReleaseFootprintH100
    >>> value = scenario.copy_bytes
    >>> str(value.units)
    'GB'
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    model: Any
    device: HardwareNode
    bytes_per_param: Optional[Quantity] = None
    node_accelerators: Optional[int] = None
    retrain_accelerators: Optional[int] = None
    retrain_time: Optional[Quantity] = None
    canary_share: Optional[float] = None
    ramp: Optional[List[float]] = None

    @property
    def copy_bytes(self) -> Quantity:
        """Storage for one model copy. Use ``.to("byte")`` before reading a byte count.

        Equation: Keep the registered size and unit unless a width is supplied. With a width,
        multiply parameter count by bytes per parameter.
        """
        if self.bytes_per_param is None:
            return self.model.model_size
        return self.model.size_in_bytes(self.bytes_per_param)

    @property
    def copy_fraction(self) -> float:
        """One model copy divided by one device's capacity, a dimensionless memory share.

        Equation: Copy bytes / device capacity.
        """
        return (self.copy_bytes / self.device.memory.capacity).to("").magnitude

    @property
    def accelerators_per_copy(self) -> int:
        """Ceiling of copy size over device capacity, ignoring partitioning and runtime overhead.

        Equation: Round the ratio of model bytes to device capacity up to a whole device.
        """
        return _math.ceil(self.copy_fraction)

    def accelerators_for(self, copies: int) -> int:
        """Device count for independently resident model copies, without cross-copy packing.

        Equation: ``copies * accelerators_per_copy``.
        """
        return copies * self.accelerators_per_copy

    @property
    def retrain_accelerator_hours(self) -> Quantity:
        """Device-hours consumed by the declared retraining allocation and duration.

        Equation: Training devices times training hours.
        """
        return (self.retrain_accelerators * self.retrain_time).to("hour")

    @property
    def free_during_retrain(self) -> int:
        """Device count left after reserving one serving copy and the retraining allocation.

        Equation: ``node_accelerators - accelerators_per_copy - retrain_accelerators``.
        """
        return self.node_accelerators - self.accelerators_per_copy - self.retrain_accelerators

    def free_after(self, copies: int) -> int:
        """Device count remaining after the specified serving copies, with retraining absent.

        Equation: ``node_accelerators - accelerators_for(copies)``.
        """
        return self.node_accelerators - self.accelerators_for(copies)


class DualBankUpdateScenario(BaseScenario):
    """A device keeps the old model in flash while installing an update.

    A second bank lets it switch back if the update fails. Check ``flash_share`` before deployment.
    A model that fits by itself may leave too little space for its replacement.

    Notes
    -----
    Equation: Divide the combined bytes of both banks by flash capacity.

    Assumptions: Two full model banks coexist during an update and the device exposes flash
    capacity.

    Excludes: Firmware, filesystem, bootloader, rollback metadata, and flash alignment reserves.

    References
    ----------
    Derivation: Rollback requires the original bytes to survive until the replacement is ready.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> scenario = Scenarios.KeywordSpotterDualBankEsp32S3
    >>> value = scenario.bank_bytes
    >>> str(value.units)
    'B'
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    model: Any
    device: HardwareNode
    bytes_per_param: Quantity

    @property
    def bank_bytes(self) -> Quantity:
        """Model bytes in one update bank at the selected parameter precision.

        Equation: Parameter count times bytes per parameter.
        """
        return self.model.size_in_bytes(self.bytes_per_param)

    @property
    def banks_bytes(self) -> Quantity:
        """Storage for two simultaneous model banks, in bytes.

        Equation: ``2 * bank_bytes``.
        """
        return 2 * self.bank_bytes

    @property
    def flash(self) -> Quantity:
        """Flash capacity in the device specification’s storage unit.

        Equation: ``device.memory.flash_capacity``.
        """
        return self.device.memory.flash_capacity

    @property
    def flash_share(self) -> float:
        """Two-bank footprint divided by registered flash capacity, dimensionless.

        Equation: Combined bank bytes / flash bytes.
        """
        return (self.banks_bytes / self.flash).to("").magnitude


class AutomationBreakevenScenario(BaseScenario):
    """An engineer automates a recurring manual task.

    Building the tool costs time up front and maintaining it consumes part of each week's savings.
    Read ``breakeven`` for the payback period. As upkeep approaches manual effort, the wait grows
    sharply.

    Notes
    -----
    Equation: Payback = build effort / weekly effort saved after upkeep.

    Assumptions: Manual and upkeep effort rates remain constant. Omitted upkeep is zero.

    Excludes: Discounting, changing maintenance effort, and non-labor benefits of automation.

    References
    ----------
    Implementation reference: ``mlsysim.physics.economics.calc_rent_crossover``.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> scenario = Scenarios.RetrainingPipelineAutomation
    >>> value = scenario.breakeven
    >>> str(value.units)
    'week'
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    build_time: Quantity
    manual_rate: Quantity  # hours per week
    upkeep_rate: Optional[Quantity] = None

    @property
    def breakeven(self) -> Quantity:
        """Weeks until net labor savings repay the build effort.

        Equation: Build hours / (manual hours per week minus weekly upkeep hours).
        """
        from ...physics.economics import calc_rent_crossover

        upkeep = self.upkeep_rate if self.upkeep_rate is not None else 0 * self.manual_rate
        return calc_rent_crossover(self.build_time, upkeep, self.manual_rate).to("week")


class SkewCostScenario(BaseScenario):
    """A mismatch between training and serving inputs causes wrong predictions.

    A small affected share can become costly on a busy service. Read ``cost_rate`` for daily losses
    and ``cost_over`` for the price of waiting to intervene.

    Notes
    -----
    Equation: Daily loss = queries per day times affected fraction times cost per error.

    Assumptions: Skew share, query rate, and per-error cost remain constant over the period.

    Excludes: Measuring skew, attributing causality, heterogeneous error severity, and recovery
    effects.

    References
    ----------
    Implementation reference: ``mlsysim.physics.economics.calc_skew_cost``.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> scenario = Scenarios.RankingSkewOnePercent
    >>> value = scenario.errors_per_day
    >>> round(float(value), 3)
    10000.0
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    skew_rate: float  # fraction of requests affected
    query_rate: Quantity  # queries per day
    cost_per_error: Quantity

    @property
    def errors_per_day(self) -> float:
        """Expected daily wrong predictions from query volume times the assumed skew error share.

        Equation: Daily queries times error fraction.
        """
        return (self.skew_rate * self.query_rate * Q_(1, "day")).to("").magnitude

    @property
    def cost_rate(self) -> Quantity:
        """Expected cost of wrong predictions in USD per day.

        Equation: Daily errors times cost per error.
        """
        from ...physics.economics import calc_skew_cost

        return calc_skew_cost(self.skew_rate, self.query_rate, self.cost_per_error).to("USD/day")

    def cost_over(self, period: Quantity) -> Quantity:
        """Accumulated USD over ``period`` at the constant modeled error-cost rate.

        Equation: Daily loss times elapsed days.
        """
        return (self.cost_rate * period).to("USD")


class AccuracyDecayScenario(BaseScenario):
    """A deployed model loses accuracy between evaluations.

    Waiting for the minimum acceptable accuracy leaves no time to replace it. Read
    ``trigger_for_floor`` for the earlier threshold. A longer rollout can push that threshold above
    the starting accuracy.

    Notes
    -----
    Equation: Fit the decay rate as log(initial accuracy / later accuracy) divided by elapsed time.

    Assumptions: Accuracies are positive, elapsed time is positive, and the selected exponential
    form remains applicable when extrapolated.

    Excludes: Causal drift diagnosis, confidence intervals, and an empirical guarantee of future
    accuracy. Solving for age requires a nonzero decay rate.

    References
    ----------
    Implementation reference: ``mlsysim.physics.statistics.calc_exponential_decay_rate``.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> scenario = Scenarios.RankingServiceAccuracyDrift
    >>> value = scenario.decay_rate
    >>> str(value.units)
    '1/d'
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    initial_accuracy: float
    later_accuracy: float
    elapsed: Quantity
    noticed: Optional[Quantity] = None

    @property
    def decay_rate(self) -> Quantity:
        """Fractional exponential decay rate per unit of elapsed time.

        Equation: Natural logarithm of initial over later accuracy divided by elapsed time.
        """
        from ...physics.statistics import calc_exponential_decay_rate

        return calc_exponential_decay_rate(self.initial_accuracy, self.later_accuracy, self.elapsed)

    @property
    def drop(self) -> float:
        """Initial minus later accuracy, in fractional accuracy units rather than relative percent.

        Equation: ``initial_accuracy - later_accuracy``.
        """
        return self.initial_accuracy - self.later_accuracy

    def accuracy_at(self, age: Quantity) -> float:
        """Dimensionless accuracy at ``age`` from the fitted exponential curve.

        Equation: Initial accuracy times exp(-decay rate times age).
        """
        return self.initial_accuracy * _math.exp(-(self.decay_rate * age).to("").magnitude)

    def time_to(self, accuracy: float) -> Quantity:
        """Days to reach the target accuracy at a nonzero decay rate.

        Equation: Natural logarithm of initial over target accuracy divided by decay rate.
        """
        return (_math.log(self.initial_accuracy / accuracy) / self.decay_rate).to("day")

    def trigger_for_floor(self, floor: float, delay: Quantity) -> float:
        """Accuracy threshold that decays to ``floor`` during the declared reset delay.

        Equation: Floor times exp(decay rate times delay).
        """
        return floor * _math.exp((self.decay_rate * delay).to("").magnitude)
