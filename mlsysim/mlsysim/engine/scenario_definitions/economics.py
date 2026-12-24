"""What it costs to run a model and what a change in the system can save.

Start with IdleCapacityCostScenario. A reserved GPU costs money even while it waits.
The fleet and serving cases compare ways to buy capacity, share it and keep it busy.
The rollout cases count requests exposed to a regression and the losses before detection.

For agents, start with CohortAttemptCostScenario. Rejected work still appears on the bill.
The other agent cases follow prompts, retries, queues and human handoffs. The lifecycle
and staffing cases extend the accounting to years of service and hours of human review.
"""

from __future__ import annotations
from typing import Any, Dict, List, Optional
from ...core.types import Quantity
from ...core.units import Q_
from ...models.types import Workload
from ...systems.types import Fleet
from .agents import TrajectoryResendScenario
from .base import BaseScenario, _usd_per_hour
from .robotics import SupervisorQueueScenario
from .serving import BatchingKneeScenario
from mlsysim.core._rounding import ceil_count


class IdleCapacityCostScenario(BaseScenario):
    """A job holds GPUs while it waits to start.

    A job that needs all its GPUs together can leave the reserved ones idle while it waits for the
    rest. The meter keeps running. See ``cost`` for the bill and ``missing_gpus`` for the shortfall
    when the job size is known.

    Notes
    -----
    Equation: device-hours = devices * idle hours. Charge = device-hours * hourly price.

    Assumptions: All held devices incur the same constant price. Gang shortfall requires a supplied
    gang size.

    Excludes: Opportunity cost, energy, and changes in price during the reservation.

    References
    ----------
    Derivation: The provider charges for the whole reservation. Each waiting GPU adds another copy
    of the idle interval to the bill.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.ReservedGpusIdleThreeWeeks
    >>> round(float(case.gpu_hours), 3)
    252000.0
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    gpus: int
    duration: Quantity  # time held idle
    device_hour_rate: Quantity  # USD per GPU-hour
    gang_gpus: Optional[int] = None  # GPUs required to start together

    @property
    def gpu_hours(self) -> float:
        """Held device-hours: multiply the accelerator count by the idle duration in hours.

        Equation: GPUs × idle hours.
        """
        return self.gpus * self.duration.to("hour").magnitude

    @property
    def cost(self) -> float:
        """Idle-capacity charge in USD, using the same hourly rate for every held device.

        Equation: GPU-hours × hourly rate.
        """
        return self.gpu_hours * _usd_per_hour(self.device_hour_rate)

    @property
    def missing_gpus(self) -> int:
        """Missing devices in the gang, as gang size minus held size. Requires ``gang_gpus``.

        Equation: GPUs needed together minus GPUs held.
        """
        return self.gang_gpus - self.gpus


class UtilizationGainScenario(BaseScenario):
    """A scheduler keeps more of the same fleet busy.

    An allocated GPU can still sit idle. The pool calculation counts only the share of allocated
    time spent working. Compare ``productive_gain`` with ``raw_gpu_equivalent`` to see how many GPUs
    the old scheduler would need to buy the same gain.

    Notes
    -----
    Equation: productive gain = fleet size * utilization change. Raw equivalent = productive gain /
    old utilization.

    Assumptions: Utilization fractions refer to the same useful-work definition, and old utilization
    is positive.

    Excludes: A measured causal effect of a policy, workload-mix changes, and procurement overhead.

    References
    ----------
    Derivation: Multiply the extra productive fraction by fleet size to get fully busy GPUs. Each
    GPU under the old policy supplies only its original busy fraction of that work.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.MixedFleetPolicyFix1K
    >>> case.utilization_before < case.utilization_after <= 1
    True
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    fleet_gpus: int
    utilization_before: float
    utilization_after: float
    device_hour_rate: Quantity  # USD per GPU-hour
    pools: Dict[str, int] = {}  # GPUs per pool
    pool_metrics: Dict[str, Dict[str, float]] = {}  # per pool: allocated/active, before/after
    pending_jobs: Optional[int] = None  # queue depth under the original policy
    job_memory_need: Optional[Quantity] = None  # peak memory of the jobs queued on the largest pool

    @classmethod
    def from_pool_allocations(cls, *, pools, pool_metrics, **inputs):
        """Derive fleet utilization from each pool's allocation and conditional activity.

        Equation: sum of GPUs × allocated share × active share within each allocation, divided by
        fleet size.
        """
        size = sum(pools.values())
        if not pools or pools.keys() != pool_metrics.keys() or min(pools.values()) <= 0:
            raise ValueError("Each nonempty GPU pool needs a matching allocation and activity record.")

        def active_share(period):
            total = 0.0
            for pool, count in pools.items():
                metrics = pool_metrics[pool]
                allocated = metrics[f"allocated_{period}"]
                active = metrics[f"active_{period}"]
                if not (0 <= allocated <= 1 and 0 <= active <= 1):
                    raise ValueError("Allocation and activity must be fractions in [0, 1].")
                total += count * allocated * active
            return total / size

        return cls(
            fleet_gpus=size,
            pools=pools,
            pool_metrics=pool_metrics,
            utilization_before=active_share("before"),
            utilization_after=active_share("after"),
            **inputs,
        )

    @property
    def improvement(self) -> float:
        """Increase in productive utilization as a dimensionless fraction, after minus before.

        Equation: new busy fraction minus old busy fraction.
        """
        return self.utilization_after - self.utilization_before

    @property
    def productive_gain(self) -> float:
        """Additional fully busy GPU-equivalents, counting the utilization gain across the fleet.

        Equation: fleet size × improvement.
        """
        return self.fleet_gpus * self.improvement

    @property
    def raw_gpu_equivalent(self) -> float:
        """Raw devices needed to supply that gain under the old utilization. The old share must be
        positive.

        Equation: productive gain / original busy fraction.
        """
        return self.productive_gain / self.utilization_before

    @property
    def annual_value(self) -> float:
        """Annual USD value of the equivalent devices, assuming the same hourly rate all year.

        Equation: equivalent GPUs × hourly price × hours per year.
        """
        from ...core.units import HOURS_PER_YEAR

        return self.raw_gpu_equivalent * _usd_per_hour(self.device_hour_rate) * HOURS_PER_YEAR


class SpotEffectiveCostScenario(BaseScenario):
    """A provider offers cheaper GPUs but can take them back mid-run.

    Checkpoints save progress and restarts recover it. Both consume billed time. Read
    ``effective_rate`` for the price of an hour of work that survives, which can exceed the
    on-demand rate.

    Notes
    -----
    Equation: effective price = spot price * (retained time + checkpoint time + restart time) /
    retained time.

    Assumptions: The same interruption overhead accompanies every positive retained- progress
    interval.

    Excludes: Interruption distributions, unavailable replacement capacity, and nonlinear recovery
    work.

    References
    ----------
    Derivation: The bill covers every interval, including recovery. Divide it by the hours of
    progress left after recovery to price useful work.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.SpotInterruptionEffectiveCost
    >>> round(float(case.nominal_discount), 3)
    0.65
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    on_demand_rate: Quantity  # USD per GPU-hour
    spot_rate: Quantity  # USD per GPU-hour
    checkpoint_overhead: Quantity
    restart_overhead: Quantity
    retained_interval: Quantity  # useful time between interruptions

    @property
    def nominal_discount(self) -> float:
        """Fractional price reduction before interruption overhead, relative to on-demand price.

        Equation: one minus spot price / on-demand price.
        """
        return 1 - _usd_per_hour(self.spot_rate) / _usd_per_hour(self.on_demand_rate)

    @property
    def lost_per_interruption(self) -> Quantity:
        """Minutes billed for checkpoint and restart without retaining additional progress.

        Equation: checkpoint time + restart time.
        """
        return (self.checkpoint_overhead + self.restart_overhead).to("minute")

    @property
    def billed_over_retained(self) -> float:
        """Billed time per unit of useful progress, a dimensionless multiplier. Retained time must
        be positive.

        Equation: (retained time + lost time) / retained time.
        """
        interval = self.retained_interval.to("minute").magnitude
        return (interval + self.lost_per_interruption.to("minute").magnitude) / interval

    @property
    def effective_rate(self) -> float:
        """USD per device-hour of retained progress, including the interruption time multiplier.

        Equation: spot price × billed time / retained time.
        """
        return _usd_per_hour(self.spot_rate) * self.billed_over_retained

    @property
    def effective_cost_ratio(self) -> float:
        """Effective spot price divided by on-demand price, a dimensionless cost ratio.

        Equation: effective rate / on-demand rate.
        """
        return self.effective_rate / _usd_per_hour(self.on_demand_rate)

    @property
    def effective_savings(self) -> float:
        """Fraction of on-demand cost saved after overhead. Negative values mean spot costs more.

        Equation: one minus effective cost ratio.
        """
        return 1 - self.effective_cost_ratio


class SpotRunScenario(BaseScenario):
    """A training job can run on interruptible GPUs or pay for uninterrupted service.

    Checkpointing and restarts extend the rental. Compare ``savings`` with ``longer_share`` to see
    what the lower bill costs in time. Only complete days of the original run incur interruptions.

    Notes
    -----
    Equation: spot bill = device count * (useful hours + checkpoint hours + restart hours) * spot
    price.

    Assumptions: The run keeps a fixed fleet. Interruption counts use complete baseline days.
    Restart overhead does not generate more interruptions.

    Excludes: Partial-day interruptions, fluctuating spot prices, queue delay, and availability
    risk.

    References
    ----------
    Derivation: Each restart keeps the whole fleet on the clock. Add restart and checkpoint time
    before multiplying by the hourly fleet price.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.Llama2_70BSpotRun512
    >>> round(float(case.gpus), 3)
    512.0
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    fleet: Fleet
    workload: Optional[Workload] = None
    run_duration: Quantity
    on_demand_rate: Quantity  # USD per GPU-hour
    spot_rate: Quantity  # USD per GPU-hour
    checkpoint_overhead_fraction: float
    interruptions_per_day: int
    restart_per_interruption: Quantity

    @property
    def gpus(self) -> int:
        """Device count supplied by the scenario's fleet registry entry.

        Equation: accelerators across all fleet nodes.
        """
        return self.fleet.total_accelerators

    @property
    def run_hours(self) -> float:
        """Baseline useful run duration as a scalar number of hours.

        Equation: run duration in hours.
        """
        return self.run_duration.to("hour").magnitude

    @property
    def run_days(self) -> float:
        """Baseline useful run duration as a scalar number of days.

        Equation: run duration in days.
        """
        return self.run_duration.to("day").magnitude

    @property
    def on_demand_cost(self) -> float:
        """Baseline USD charge: device count times useful hours times on-demand hourly price.

        Equation: GPUs × baseline hours × on-demand price.
        """
        return self.gpus * self.run_hours * _usd_per_hour(self.on_demand_rate)

    @property
    def spot_base_cost(self) -> float:
        """USD charge for useful work alone at the spot hourly price, before overhead.

        Equation: GPUs × baseline hours × spot price.
        """
        return self.gpus * self.run_hours * _usd_per_hour(self.spot_rate)

    @property
    def checkpoint_extra_hours(self) -> float:
        """Additional wall-clock hours from the declared checkpoint fraction of useful run time.

        Equation: baseline hours × checkpoint fraction.
        """
        return self.checkpoint_overhead_fraction * self.run_hours

    @property
    def interruptions(self) -> float:
        """Expected interruption count for complete baseline days only. Partial days are discarded
        by floor division.

        Equation: interruptions per day × whole baseline days.
        """
        return self.interruptions_per_day * (self.run_hours // 24)

    @property
    def restart_total_hours(self) -> float:
        """Additional hours from interruption count times restart duration per interruption.

        Equation: interruptions × hours per restart.
        """
        return self.interruptions * self.restart_per_interruption.to("hour").magnitude

    @property
    def spot_total_hours(self) -> float:
        """Billed spot wall-clock hours, adding useful work, checkpoint, and restart time.

        Equation: baseline hours + checkpoint hours + restart hours.
        """
        return self.run_hours + self.checkpoint_extra_hours + self.restart_total_hours

    @property
    def spot_total_cost(self) -> float:
        """USD charge for all billed spot device-hours at the spot rate.

        Equation: GPUs × billed hours × spot price.
        """
        return self.gpus * self.spot_total_hours * _usd_per_hour(self.spot_rate)

    @property
    def savings(self) -> float:
        """USD saved by spot relative to on-demand. Negative means a cost increase.

        Equation: on-demand bill minus final spot bill.
        """
        return self.on_demand_cost - self.spot_total_cost

    @property
    def savings_share(self) -> float:
        """Fraction of baseline on-demand cost saved. Requires nonzero baseline cost.

        Equation: savings / on-demand bill.
        """
        return self.savings / self.on_demand_cost

    @property
    def longer_share(self) -> float:
        """Fractional run-time increase caused by spot checkpoint and restart overhead.

        Equation: extra hours / baseline hours.
        """
        return self.spot_total_hours / self.run_hours - 1


class CloudEdgeCostScenario(BaseScenario):
    """Sites can upload images to the cloud or buy a device for each site.

    Local processing trades an initial purchase for lower running costs when traffic warrants it.
    Read ``payback`` for the years needed to recover that purchase. The upload time affects
    responsiveness but never enters the bill.

    Notes
    -----
    Equation: annual cost = annual images * per-image price + fixed cost. Payback = edge capital /
    annual savings.

    Assumptions: Volumes and prices remain constant and costs are undiscounted. Optional upload
    comparison requires image size and uplink.

    Excludes: Hardware replacement, discounting, fleet outages, and inference-quality differences.

    References
    ----------
    Derivation: Both options process the same images. Subtract their annual bills to find how much
    of the device purchase the sites recover each year.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.RetinopathyScreeningCloudVersusEdge
    >>> round(float(case.annual_images), 3)
    9125000.0
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    sites: int
    cases_per_site_day: int
    images_per_case: int
    days_per_year: int
    cloud_cost_per_image: Quantity
    cloud_fixed_annual: Quantity  # USD per year across all sites
    edge_device_cost: Quantity  # USD per site
    edge_maintenance_annual: Quantity  # USD per year across all sites
    edge_cost_per_image: Quantity
    image_size: Optional[Quantity] = None
    uplink: Optional[Quantity] = None  # sustained image transfer rate
    cloud_latency: Optional[Quantity] = None
    edge_latency: Optional[Quantity] = None

    @property
    def annual_images(self) -> int:
        """Images processed in one modeled year, multiplying sites, daily cases, images per case,
        and operating days.

        Equation: sites × daily cases per site × images per case × days per year.
        """
        return self.sites * self.cases_per_site_day * self.images_per_case * self.days_per_year

    @property
    def cloud_inference_annual(self) -> Quantity:
        """Cloud variable cost rate in currency per year for the annual image count.

        Equation: annual images × cloud price per image.
        """
        return self.annual_images * self.cloud_cost_per_image / Q_(1, "year")

    @property
    def cloud_annual(self) -> Quantity:
        """Total annual cloud cost rate, variable inference plus fixed annual charges.

        Equation: cloud inference + annual cloud charges.
        """
        return self.cloud_inference_annual + self.cloud_fixed_annual

    @property
    def edge_capex(self) -> Quantity:
        """Up-front currency cost of one edge device per site.

        Equation: sites × device price.
        """
        return self.sites * self.edge_device_cost

    @property
    def edge_inference_annual(self) -> Quantity:
        """Annual edge variable cost rate for the same image volume.

        Equation: annual images × local price per image.
        """
        return self.annual_images * self.edge_cost_per_image / Q_(1, "year")

    @property
    def edge_annual(self) -> Quantity:
        """Annual edge cost rate, adding maintenance and variable inference.

        Equation: maintenance + local inference.
        """
        return self.edge_maintenance_annual + self.edge_inference_annual

    @property
    def edge_first_year(self) -> Quantity:
        """First-year edge currency spend, up-front capital plus one year of operating costs.

        Equation: device purchases + a year of local operation.
        """
        return self.edge_capex + self.edge_annual * Q_(1, "year")

    @property
    def annual_savings(self) -> Quantity:
        """Cloud minus edge operating cost rate in currency per year.

        Equation: cloud annual cost minus local annual cost.
        """
        return self.cloud_annual - self.edge_annual

    @property
    def payback(self) -> Quantity:
        """Years of positive savings needed to repay the devices.

        Equation: device purchases / annual savings.
        """
        from ...physics.economics import calc_payback_period

        return calc_payback_period(self.edge_capex, self.annual_savings)

    @property
    def cloud_upload_time(self) -> Quantity:
        """Seconds to upload one image at sustained link speed.

        Equation: image size / uplink bandwidth.
        """
        from ...physics.quantities import transfer_time

        return transfer_time(self.image_size, self.uplink)


class ServingCostScenario(BaseScenario):
    """A team trains a model once and pays for each request it answers.

    A small charge recurs every time a user calls the model. At ``crossover_months`` the accumulated
    serving bill matches training. An efficiency gain saves money on every future request.

    Notes
    -----
    Equation: annual serving bill = users * daily requests per user * days * price per request.

    Assumptions: User demand and unit price remain constant. The efficiency gain is a stipulated
    cost reduction.

    Excludes: Discounted cash flow, traffic growth, retraining, and proving that efficiency can
    improve by the specified share.

    References
    ----------
    Derivation: Training sets a spending target. At a steady request rate, dividing that target by
    the monthly bill gives the time to reach it.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.LlmServingFirstYear
    >>> round(float(case.daily_requests), 3)
    50000000.0
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    training_cost: float  # USD, one-time
    daily_users: int
    requests_per_user_per_day: int
    cost_per_request: float  # USD per served request
    efficiency_gain: float  # fractional cut in cost per request
    days_per_year: int

    @property
    def daily_requests(self) -> float:
        """Requests per day from user count times requests per user.

        Equation: daily users × requests per user per day.
        """
        return self.daily_users * self.requests_per_user_per_day

    @property
    def annual_requests(self) -> float:
        """Requests per modeled year using the scenario's declared number of days.

        Equation: daily requests × days per year.
        """
        return self.daily_requests * self.days_per_year

    @property
    def annual_serving_cost(self) -> float:
        """First-year serving bill in USD at constant cost per request.

        Equation: annual requests × cost per request.
        """
        return self.annual_requests * self.cost_per_request

    @property
    def serving_to_training(self) -> float:
        """Annual serving spend divided by one-time training spend, a dimensionless ratio.

        Equation: annual serving bill / training bill.
        """
        return self.annual_serving_cost / self.training_cost

    @property
    def efficiency_savings(self) -> float:
        """Annual USD saved by the stipulated fractional cut in serving cost.

        Equation: annual serving bill × fractional cut.
        """
        return self.annual_serving_cost * self.efficiency_gain

    @property
    def monthly_serving_cost(self) -> float:
        """Average serving bill in USD per month, annual bill divided into twelve equal periods.

        Equation: annual bill / months per year.
        """
        return self.annual_serving_cost / 12

    @property
    def crossover_months(self) -> float:
        """Months of average serving spend equal to the one-time training bill.

        Equation: training bill / monthly serving bill.
        """
        return self.training_cost / self.monthly_serving_cost

    @property
    def crossover_weeks(self) -> float:
        """Equivalent serving-spend crossover in weeks, using the scenario's days per year.

        Equation: crossover months × average weeks per month in the chosen year.
        """
        return self.crossover_months * self.days_per_year / 12 / 7


class OperationalLoadScenario(BaseScenario):
    """One team operates a growing collection of models.

    Each new model adds alerts and can conflict with models already running. The conflict term grows
    faster than the alert count. Read ``crossing_models`` for the first workload that reaches
    capacity, after checking that the range reaches it.

    Notes
    -----
    Equation: For n models, work = alerts per model × n + n ln(n) + conflict coefficient × n².

    Assumptions: Work and capacity use the same units. If no count through ``max_models``
    reaches capacity, the search raises ValueError.

    Excludes: Staffing forecasts.

    References
    ----------
    Derivation: The linear alert term, ``n*ln(n)`` deployment term, and quadratic conflict term are
    deliberately constructed workload shapes, not fitted laws. Adding them is meaningful only
    because the caller places them in common work units. The integer grid then locates a crossing of
    the supplied team capacity.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> s = Scenarios.OperationalLoadSketch
    >>> len(s.model_counts()) == s.max_models
    True
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    alerts_per_model: float
    conflict_coefficient: float  # N models form about N^2/2 pairs
    team_capacity: float  # work units per team
    max_models: int

    def model_counts(self):
        """Integer model-count grid from one through max_models.

        Equation: all positive integers through max_models.
        """
        import numpy as _np

        return _np.arange(1, self.max_models + 1)

    def alerts(self, n):
        """Alert work in team capacity units.

        Equation: models × alerts per model.
        """
        return self.alerts_per_model * n

    def deployments(self, n):
        """Deployment work in team capacity units.

        Equation: n ln(n) for n models.
        """
        import numpy as _np

        return n * _np.log(n)

    def conflicts(self, n):
        """Coordination work in team capacity units.

        Equation: conflict coefficient × model count squared.
        """
        return self.conflict_coefficient * n**2

    def total(self, n):
        """Sum of alert, deployment, and conflict work in the scenario's common capacity units.

        Equation: alerts + deployments + conflicts.
        """
        return self.alerts(n) + self.deployments(n) + self.conflicts(n)

    @property
    def crossing_models(self) -> int:
        """First model count whose work reaches the team's capacity.

        Equation: smallest n with total work at least team capacity. Raises if no count reaches it.
        """
        import numpy as _np

        n = self.model_counts()
        full = self.total(n) >= self.team_capacity
        if not _np.any(full):
            raise ValueError("no model count in the scenario reaches the team's capacity")
        return int(n[int(_np.argmax(full))])


class FeatureHistoryScenario(BaseScenario):
    """A feature store keeps a full copy of each update.

    Longer retention and more frequent updates both raise ``total_bytes``. Each value carries its
    own key and timestamps, so ``metadata_share`` can stay high even when the value itself takes
    very few bytes.

    Notes
    -----
    Equation: Stored versions are retention/update_interval. Row bytes add value, key, and repeated
    timestamps.

    Assumptions: Full snapshots at regular intervals and equal row widths for every entity-feature
    pair.

    Excludes: Compression, delta storage, indexing, replication, and partial interval rounding.

    References
    ----------
    Derivation: Regular full snapshots retain retention/update_interval versions of every
    entity-feature pair. Every version stores its value plus a repeated key and timestamps, so
    multiplying version count by complete row width includes metadata explicitly.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> s = Scenarios.RecommendationFeatureHistory
    >>> s.total_bytes.to("byte").magnitude > 0
    True
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    entities: float
    features: int  # features considered for each explanation
    retention: Quantity  # time snapshots remain available
    update_interval: Quantity
    value_bytes: Quantity
    key_bytes: Quantity
    timestamp_bytes: Quantity
    timestamps: int = 2  # event time and availability time

    @property
    def versions_per_feature(self) -> float:
        """Dimensionless retained snapshot count from retention duration over update interval.

        Equation: retention time / time between snapshots.
        """
        return (self.retention / self.update_interval).to("").magnitude

    @property
    def values(self) -> float:
        """Total stored feature-version count across entities and features.

        Equation: entities × features × versions per feature.
        """
        return self.entities * self.features * self.versions_per_feature

    @property
    def row_bytes(self) -> Quantity:
        """Bytes per retained value including its key and timestamp metadata.

        Equation: value bytes + key bytes + timestamp count × bytes per timestamp.
        """
        return (self.value_bytes + self.key_bytes + self.timestamps * self.timestamp_bytes).to("byte")

    @property
    def total_bytes(self) -> Quantity:
        """Full snapshot-history footprint in bytes, including repeated metadata.

        Equation: stored values × bytes per row.
        """
        return self.values * self.row_bytes

    @property
    def metadata_share(self) -> float:
        """Dimensionless fraction of each history row occupied by keys and timestamps.

        Equation: key and timestamp bytes / row bytes.
        """
        return float(((self.row_bytes - self.value_bytes) / self.row_bytes).to("").magnitude)


class RevenueRegressionScenario(BaseScenario):
    """A model gets worse and revenue falls until the team intervenes.

    Compare ``alerted_loss`` with ``undetected_loss`` to value earlier detection. The revenue drop
    is an input. Changing the observed metric alone changes ``metric_change`` but leaves both losses
    unchanged.

    Notes
    -----
    Equation: Loss is ``relative_drop*weekly_revenue*(duration/one_week)``. Shorter windows reduce
    it proportionally.

    Assumptions: Weekly revenue and the loss fraction stay constant. Neither metric sets the loss.

    Excludes: Demand elasticity, recovery lag, and causal identification of the metric-revenue
    relation.

    References
    ----------
    Derivation: Divide the exposure time by a week to count the weeks affected. Multiply by the
    dollars earned in a normal week and the fraction lost. An earlier alert shortens only the
    exposure window.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> s = Scenarios.AggregationWindowRevenueIncident
    >>> s.undetected_loss.to("USD").magnitude >= s.alerted_loss.to("USD").magnitude
    True
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    weekly_revenue: Quantity  # USD earned in a normal week
    relative_drop: float  # fraction of revenue lost while the regression lasts
    metric_before: float  # baseline score
    metric_after: float  # score during regression
    undetected: Quantity  # duration without intervention
    alerted: Quantity  # duration with detection and containment
    feature_mean_before: Optional[float] = None
    feature_mean_after: Optional[float] = None
    freshness_slo: Optional[Quantity] = None
    shift_threshold: Optional[float] = None

    def loss(self, duration: Quantity) -> Quantity:
        """Revenue lost in USD over the supplied duration at the assumed proportional drop.

        Equation: weekly revenue × weeks affected × fractional loss.
        """
        return (self.relative_drop * self.weekly_revenue * (duration / Q_(1, "week")).to("").magnitude).to("USD")

    @property
    def undetected_loss(self) -> Quantity:
        """Revenue loss in USD over the uncontained incident window.

        Equation: weekly loss × weeks without detection.
        """
        return self.loss(self.undetected)

    @property
    def alerted_loss(self) -> Quantity:
        """Revenue loss in USD over the alert-and-containment window.

        Equation: weekly loss × weeks until containment.
        """
        return self.loss(self.alerted)

    @property
    def window_ratio(self) -> float:
        """Dimensionless uncontained duration divided by the contained duration.

        Equation: uncontained duration / contained duration.
        """
        return (self.undetected / self.alerted).to("").magnitude

    @property
    def impact_reduction(self) -> float:
        """Dimensionless fraction of proportional loss avoided by the shorter detection window.

        Equation: one minus contained duration / uncontained duration.
        """
        return 1 - (self.alerted / self.undetected).to("").magnitude

    @property
    def metric_change(self) -> float:
        """Signed relative change of the monitored metric from its initial value.

        Equation: metric change / initial metric.
        """
        return self.metric_after / self.metric_before - 1

    @property
    def feature_shift(self) -> float:
        """Signed relative shift of the feature mean from its initial value.

        Equation: change in mean / initial mean.
        """
        return (self.feature_mean_after - self.feature_mean_before) / self.feature_mean_before


class ClickLossScenario(BaseScenario):
    """A ranking change costs clicks until someone notices.

    The same drop in click probability loses more clicks on a busy site. Read ``loss`` for the
    revenue at risk. Each exposed request loses the difference between the old and new click
    probabilities in expected clicks.

    Notes
    -----
    Equation: Exposed requests are ``rate*time``. Lost clicks are
    ``exposed_requests*(ctr_before-ctr_after)``.

    Assumptions: Constant request rate, click-through rates, and value per click during the delay.

    Excludes: Seasonality, click dependence, recovery effects, and causal revenue validation.

    References
    ----------
    Derivation: At constant request rate, the observation window contains ``rate*time`` requests.
    Multiplying by the absolute click-through decrease yields expected lost clicks, and multiplying
    by value_per_click yields the assumed monetary loss.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> s = Scenarios.DelayedAlertClickLoss
    >>> s.loss.to("USD").magnitude >= 0
    True
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    request_rate: Quantity
    detection_time: Quantity
    ctr_before: float  # initial click probability
    ctr_after: float  # new click probability
    value_per_click: Quantity

    @property
    def requests(self) -> float:
        """Request count exposed during the configured detection delay.

        Equation: request rate × detection time.
        """
        return (self.request_rate * self.detection_time).to("").magnitude

    @property
    def ctr_drop(self) -> float:
        """Absolute click-through probability decrease, measured in probability points.

        Equation: initial click probability minus new probability.
        """
        return self.ctr_before - self.ctr_after

    @property
    def lost_clicks(self) -> float:
        """Expected lost-click count under constant request rate and click-through decrease.

        Equation: exposed requests × drop in click probability.
        """
        return self.requests * self.ctr_drop

    @property
    def loss(self) -> Quantity:
        """Expected lost revenue in USD at the supplied value per click.

        Equation: lost clicks × value per click.
        """
        return (self.lost_clicks * self.value_per_click).to("USD")

    @property
    def loss_rate(self) -> Quantity:
        """Expected revenue loss rate in USD/hour during the regression.

        Equation: lost revenue / hours until detection.
        """
        return (self.loss / self.detection_time).to("USD/hour")


class RolloutExposureScenario(BaseScenario):
    """A bad release reaches all traffic or just a small test group.

    The test group is the canary. With the same rollback delay, ``exposure_ratio`` depends only on
    the traffic shares. Waiting longer hurts both groups in the same proportion.

    Notes
    -----
    Equation: Exposure scales with traffic share, so equal-window exposure ratio is
    full_share/canary_share.

    Assumptions: Positive canary share, identical request rate, harm per request, and rollback
    duration.

    Excludes: Detection-time differences between rollout policies and heterogeneous user harm.

    References
    ----------
    Derivation: With identical rate, harm per exposed request, and rollback time, both exposure
    totals contain the same factors. Canceling them leaves the full-traffic share divided by the
    canary share.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> s = Scenarios.CanaryVersusCutoverExposure
    >>> s.exposure_ratio > 0
    True
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    full_share: float
    canary_share: float
    time_to_rollback: Optional[Quantity] = None

    @property
    def exposure_ratio(self) -> float:
        """Dimensionless cutover-to-canary traffic exposure ratio for identical rollback windows.

        Equation: full rollout share / canary share.
        """
        return self.full_share / self.canary_share


class CanaryScheduleScenario(BaseScenario):
    """A new model takes a growing share of traffic as it passes checks.

    Each stage needs enough requests to judge the model. A long first stage can collect enough
    requests yet end before their outcomes arrive. Supply ``label_delay`` and compare
    ``labeled_by_completion`` with ``admitted_by_completion``.

    Notes
    -----
    Equation: Each stage adds rate × share × duration. For labels, count only time before rollout
    end minus label delay.

    Assumptions: Constant request rate within every stage and one deterministic label delay. Set
    label_delay before requesting labeled_by_completion.

    Excludes: Label failures, stochastic traffic, and power calculations beyond the supplied sample
    target.

    References
    ----------
    Derivation: Each stage contributes ``traffic_share*request_rate*duration`` admissions. Only
    admissions before completion-label_delay have available labels at completion, so the labeled
    count integrates each stage only up to that cutoff. Collection time comes from
    mlsysim.physics.statistics.calc_sample_collection_time.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> s = Scenarios.CanaryGuardrailSchedule
    >>> s = s.variant(label_delay=s.total / 2)
    >>> s.labeled_by_completion <= s.admitted_by_completion
    True
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    samples_per_variant: float
    request_rate: Quantity  # requests per hour
    stages: List[Any]  # [(share, Quantity duration), ...]
    label_delay: Optional[Quantity] = None  # time from admission to verdict

    def stage_minimum(self, share: float) -> Quantity:
        """Hours needed to collect the sample target at the supplied traffic share.

        Equation: target samples / (hourly requests × traffic share).
        """
        from ...physics.statistics import calc_sample_collection_time

        return calc_sample_collection_time(self.samples_per_variant, self.request_rate, share).to("hour")

    @property
    def total(self) -> Quantity:
        """Total rollout duration in hours, summing staged durations without overlap.

        Equation: sum of all stage durations.
        """
        return sum((d for _, d in self.stages), Q_(0, "hour")).to("hour")

    @property
    def first_stage_buffer(self) -> float:
        """Dimensionless first-stage duration divided by its minimum collection time.

        Equation: first stage duration / time to collect its samples.
        """
        share, duration = self.stages[0]
        return (duration / self.stage_minimum(share)).to("").magnitude

    @property
    def admitted_by_completion(self) -> float:
        """Candidate tasks admitted over the whole ladder.

        Equation: sum of hourly requests × share × hours across stages.
        """
        return sum((share * self.request_rate * d).to("").magnitude for share, d in self.stages)

    @property
    def labeled_by_completion(self) -> float:
        """Candidate tasks whose verdicts have arrived when the last stage ends.

        Equation: sum of stage rates × stage time before the label cutoff.
        """
        cutoff = self.total - self.label_delay
        labeled, t = 0.0, Q_(0, "hour")
        for share, d in self.stages:
            end = t + d
            overlap = max(Q_(0, "hour"), min(end, cutoff) - t)
            labeled += (share * self.request_rate * overlap).to("").magnitude
            t = end
        return labeled


class OwnVsRentScenario(BaseScenario):
    """A team can buy a cluster or rent GPUs as work arrives.

    Rent stops when the job ends. Owners still pay staff and may keep paying for power. Read
    ``breakeven_utilization`` for the busy fraction that makes lifetime costs equal and
    ``crossover_months`` for the time to recover the purchase at the chosen utilization.

    Notes
    -----
    Equation: Ownership is upfront + ``years*annual_operation``. Rental is
    ``gpus*rate*annual_hours*utilization*years``.

    Assumptions: Constant prices, annual duration convention, divisible node sizing, and the
    declared utilization/power policy.

    Excludes: Discounting, financing, residual resale value, price escalation, and utilization
    uncertainty.

    References
    ----------
    Derivation: Initial purchases are paid once, whereas operating and rental charges repeat over
    the ownership horizon. Separating fixed annual costs from utilization-dependent electricity
    makes the break-even utilization algebra explicit.
    Mlsysim.physics.economics.calc_ownership_breakeven_utilization and calc_rent_crossover perform
    the corresponding inversions.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> s = Scenarios.OwnVsRentH100Cluster1K
    >>> s.owned_total.to("USD").magnitude > 0
    True
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    gpus: int
    gpus_per_node: int
    node_price: Quantity  # USD per server
    rent_rate: Quantity  # USD per GPU-hour
    utilization: float  # fraction of hours in use
    years: int
    network_capex: Quantity = Q_(0, "USD")
    facility_capex: Quantity = Q_(0, "USD")
    opex_per_year: Quantity = Q_(0, "USD")
    staffing_per_year: Quantity = Q_(0, "USD")
    power: Optional[Quantity] = None  # fleet IT power at full use
    pue: float = 1.0  # facility power divided by IT power
    electricity_price: Optional[Quantity] = None  # USD per kWh
    energy_scales_with_use: bool = False

    @property
    def hours_per_year(self) -> Quantity:
        """Annual hours from the package's explicit year-duration convention.

        Equation: hours in the package year (HOURS_PER_YEAR).
        """
        from ...core.units import HOURS_PER_YEAR

        return Q_(HOURS_PER_YEAR, "hour")

    @property
    def nodes(self) -> int:
        """Whole nodes in an inventory of complete servers.

        Equation: GPUs / GPUs per node, with no remainder.
        """
        if self.gpus <= 0 or self.gpus_per_node <= 0 or self.gpus % self.gpus_per_node:
            raise ValueError("gpus must be a positive multiple of the positive gpus_per_node.")
        return self.gpus // self.gpus_per_node

    @property
    def hardware_capex(self) -> Quantity:
        """Accelerator-node purchase cost in USD, excluding network and facility capital.

        Equation: nodes × price per node.
        """
        return (self.nodes * self.node_price).to("USD")

    @property
    def upfront(self) -> Quantity:
        """Total initial node, network, and facility capital outlay in USD.

        Equation: nodes and equipment cost + network cost + facility cost.
        """
        return (self.hardware_capex + self.network_capex + self.facility_capex).to("USD")

    @property
    def electricity_per_year_full(self) -> Quantity:
        """Electricity bill in USD for a fully busy year.

        Equation: fleet power × hours per year × facility power multiplier × price per kWh.
        """
        if self.power is None:
            return Q_(0, "USD")
        energy = (self.power * self.hours_per_year * self.pue).to("kWh")
        return (energy * self.electricity_price).to("USD")

    @property
    def fixed_cost_per_year(self) -> Quantity:
        """Annual USD cost independent of utilization, including always-on electricity when
        configured.

        Equation: operations + staff + electricity if power stays on regardless of use.
        """
        fixed = self.opex_per_year + self.staffing_per_year
        if not self.energy_scales_with_use:
            fixed = fixed + self.electricity_per_year_full
        return fixed.to("USD")

    @property
    def use_cost_per_year_full(self) -> Quantity:
        """Annual USD electricity component that scales with utilization, or zero for always-on
        power.

        Equation: full electricity bill if power follows use, otherwise zero.
        """
        return self.electricity_per_year_full if self.energy_scales_with_use else Q_(0, "USD")

    @property
    def owned_cost_per_year(self) -> Quantity:
        """Annual running cost in USD at the chosen utilization.

        Equation: annual overhead + busy fraction × variable bill at full use.
        """
        return (self.fixed_cost_per_year + self.utilization * self.use_cost_per_year_full).to("USD")

    @property
    def owned_cost_per_year_amortized(self) -> Quantity:
        """Annual cost in USD including a share of the purchase.

        Equation: upfront cost / years + annual running cost.
        """
        return (self.upfront / self.years + self.owned_cost_per_year).to("USD")

    @property
    def rent_per_year_full(self) -> Quantity:
        """Annual USD rental cost if all configured GPUs are rented for every annual hour.

        Equation: GPUs × hours per year × hourly rent.
        """
        return (self.gpus * self.rent_rate * self.hours_per_year).to("USD")

    @property
    def rent_per_year(self) -> Quantity:
        """Annual USD rental cost at the supplied utilization.

        Equation: full annual rent × busy fraction.
        """
        return (self.rent_per_year_full * self.utilization).to("USD")

    @property
    def rent_per_month(self) -> Quantity:
        """Monthly rental budget in USD, one twelfth of the annual total.

        Equation: annual rent / months per year.
        """
        return self.rent_per_year / 12

    @property
    def owned_cost_per_month(self) -> Quantity:
        """Monthly operating budget in USD, one twelfth of the annual total. Capital excluded.

        Equation: annual running cost / months per year.
        """
        return self.owned_cost_per_year / 12

    @property
    def crossover_months(self) -> Optional[float]:
        """Months until rent catches up with ownership, or None if it never does.

        Equation: upfront cost / (monthly rent minus monthly running cost) when rent is higher.
        """
        from ...physics.economics import calc_rent_crossover

        t = calc_rent_crossover(self.upfront, self.owned_cost_per_month, self.rent_per_month)
        return None if t is None else t.to("").magnitude

    @property
    def owned_total(self) -> Quantity:
        """Lifetime USD ownership cost: initial capital plus annual operation for the horizon.

        Equation: upfront cost + years × annual running cost.
        """
        return (self.upfront + self.years * self.owned_cost_per_year).to("USD")

    @property
    def rented_total(self) -> Quantity:
        """Lifetime USD rental cost over the same horizon and utilization.

        Equation: years × annual rent.
        """
        return (self.years * self.rent_per_year).to("USD")

    @property
    def savings(self) -> Quantity:
        """Lifetime USD rent minus ownership cost. Negative means renting costs less.

        Equation: lifetime rent minus lifetime ownership cost.
        """
        return (self.rented_total - self.owned_total).to("USD")

    @property
    def rent_lifetime_full(self) -> Quantity:
        """Lifetime rent in USD at full use.

        Equation: years × full annual rent.
        """
        return (self.years * self.rent_per_year_full).to("USD")

    @property
    def lifetime_hours(self) -> Quantity:
        """Total hours in the ownership horizon.

        Equation: years × hours per year.
        """
        return (self.years * self.hours_per_year).to("hour")

    @property
    def breakeven_utilization(self) -> float:
        """Busy fraction where lifetime costs agree. Above full use, ownership cannot break even.

        Equation: (upfront cost / years + annual overhead) / (full rent minus variable cost at full
        use).
        """
        from ...physics.economics import calc_ownership_breakeven_utilization

        return float(
            calc_ownership_breakeven_utilization(
                self.upfront, self.fixed_cost_per_year, self.rent_per_year_full, self.years, self.use_cost_per_year_full
            )
            .to("")
            .magnitude
        )


class TrainingCampaignCostScenario(BaseScenario):
    """A lab plans a series of training runs on one cluster.

    More runs spread the purchase over more experiments. Compare ``owned_cost_per_run`` with
    ``rented_cost_per_run`` for a short and a long run. Only the rental calculation uses the length
    you pass in.

    Notes
    -----
    Equation: Ownership cost per run allocates the lifetime owned total over
    ``runs_per_year*years``. Rental prices each run duration.

    Assumptions: The same cluster serves every run and idle ownership cost remains in the
    allocation.

    Excludes: Concurrent sharing, rental availability, and run-duration distributions.

    References
    ----------
    Derivation: Allocating total lifetime ownership cost evenly across scheduled runs includes the
    cost of idle capacity between runs. Renting instead multiplies GPU count, rental rate, and each
    run duration, so no idle rental time is charged in that comparison.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> s = Scenarios.BurstyTrainingOn1KCluster
    >>> s.owned_cost_per_run.to("USD").magnitude > 0
    True
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    ownership: OwnVsRentScenario
    runs_per_year: int
    run_low: Quantity  # short run duration
    run_high: Quantity  # long run duration

    @property
    def runs(self) -> int:
        """Total scheduled training-run count across the ownership horizon.

        Equation: runs per year × years.
        """
        return self.runs_per_year * self.ownership.years

    @property
    def owned_cost_per_run(self) -> Quantity:
        """Lifetime ownership USD allocated equally across scheduled runs.

        Equation: lifetime ownership cost / total runs.
        """
        return (self.ownership.owned_total / self.runs).to("USD")

    def rented_cost_per_run(self, length: Quantity) -> Quantity:
        """USD rental cost of all GPUs for the supplied run duration.

        Equation: GPUs × run hours × hourly rent per GPU.
        """
        o = self.ownership
        return (o.gpus * length * o.rent_rate).to("USD")


class LifecycleTcoScenario(BaseScenario):
    """A service splits its monthly bill among the activities that keep it running.

    Read ``dominant`` to find the largest expense and ``shares`` to see how far cutting it could
    move the ``total``. A category can shrink as a share while its dollar cost grows. Use
    ``ratios_to`` to compare dollar amounts across budgets.

    Notes
    -----
    Equation: Total monthly cost sums the supplied category amounts. Shares divide each category by
    the total.

    Assumptions: Categories are mutually exclusive, exhaustive for the chosen accounting boundary,
    and total cost is positive.

    Excludes: Capital discounting and unlisted lifecycle activities.

    References
    ----------
    Derivation: Each monthly category is an explicitly supplied, nonoverlapping cost component.
    Adding those components gives total cost, division by total gives category shares, and
    comparison in a common currency/time unit identifies the largest component.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> s = Scenarios.StartupOneModelTco
    >>> abs(sum(s.shares.values()) - 1) < 1e-12
    True
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    monthly: Dict[str, Quantity]  # term -> USD per month

    @property
    def total(self) -> Quantity:
        """Monthly USD cost summed across the declared lifecycle categories.

        Equation: sum of monthly charges.
        """
        return sum(self.monthly.values(), Q_(0, "USD/month")).to("USD/month")

    @property
    def shares(self) -> Dict[str, float]:
        """Dimensionless category fractions of the total monthly cost.

        Equation: category cost / total cost.
        """
        t = self.total
        return {k: (v / t).to("").magnitude for k, v in self.monthly.items()}

    @property
    def dominant(self) -> str:
        """Name of the category with the largest monthly USD contribution.

        Equation: category with the highest monthly charge.
        """
        return max(self.monthly, key=lambda k: self.monthly[k].to("USD/month").magnitude)

    def ratios_to(self, other: "LifecycleTcoScenario") -> Dict[str, float]:
        """Cost ratios by category and for the entire budget.

        Equation: divide each amount by its counterpart in the other budget.
        """
        out = {k: (v / other.monthly[k]).to("").magnitude for k, v in self.monthly.items()}
        out["total"] = (self.total / other.total).to("").magnitude
        return out


class OptimizationPaybackScenario(BaseScenario):
    """An engineering team can spend money now to trim a recurring bill.

    Each month returns the same fraction of the original bill. Compare ``payback`` with the time the
    service will keep running. A large percentage cut on a small bill can take a long time to repay.

    Notes
    -----
    Equation: Monthly saving is ``bill*reduction``. Payback is implementation_cost/monthly_saving.

    Assumptions: A sustained positive saving and constant monthly bill.

    Excludes: Discount rates, deployment delay, maintenance cost, and performance-regression risk.

    References
    ----------
    Derivation: A fractional reduction of a constant monthly bill saves ``bill*reduction`` each
    month. Dividing the one-time implementation cost by that monthly saving gives the undiscounted
    number of months needed to recover the cost.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> s = Scenarios.Int8InferencePayback
    >>> s.payback.to("month").magnitude > 0
    True
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    implementation_cost: Quantity  # one-time USD
    monthly_bill: Quantity  # USD per month
    reduction: float  # fraction of monthly bill saved

    @property
    def monthly_savings(self) -> Quantity:
        """Monthly USD savings from applying the assumed fractional bill reduction.

        Equation: monthly bill × fractional reduction.
        """
        return (self.monthly_bill * self.reduction).to("USD/month")

    @property
    def payback(self) -> Quantity:
        """Continuous months needed for accumulated savings to repay implementation cost.

        Equation: implementation cost / monthly savings.
        """
        return (self.implementation_cost / self.monthly_savings).to("month")


class PlatformBenefitScenario(BaseScenario):
    """Several model teams share a platform that saves engineering time.

    Each team saves hours while the platform charges once per month. Read ``net_benefit`` for the
    value left after that bill. The value counts time freed even when payroll stays the same.

    Notes
    -----
    Equation: Gross monthly value is ``models*hours_saved*engineer_rate``. Net benefit subtracts
    platform_cost.

    Assumptions: Saved engineer time is valued at the supplied hourly rate for every model team.

    Excludes: Adoption ramp, opportunity-cost uncertainty, and non-time platform benefits.

    References
    ----------
    Derivation: Saved hours per model team multiply by model count and the assumed hourly value of
    engineering labor. Subtracting the monthly platform charge gives net benefit. Dividing gross
    benefit by that charge gives a benefit-cost ratio.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> s = Scenarios.SharedPlatformBenefit50
    >>> s.gross_benefit.to("USD/month").magnitude > 0
    True
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    models: int
    hours_saved: Quantity  # hours per model per month
    engineer_rate: Quantity  # USD per hour
    platform_cost: Quantity  # USD per month

    @property
    def gross_benefit(self) -> Quantity:
        """Monthly USD value of engineering time saved across model teams.

        Equation: models × monthly hours saved per model × hourly wage.
        """
        return (self.models * self.hours_saved * self.engineer_rate).to("USD/month")

    @property
    def net_benefit(self) -> Quantity:
        """Monthly USD benefit after subtracting the shared platform budget.

        Equation: gross benefit minus platform cost.
        """
        return (self.gross_benefit - self.platform_cost).to("USD/month")

    @property
    def benefit_cost_ratio(self) -> float:
        """Dimensionless saved-time value divided by platform cost.

        Equation: gross benefit / platform cost.
        """
        return (self.gross_benefit / self.platform_cost).to("").magnitude


class BatchServingCostScenario(BaseScenario):
    """A rented accelerator answers requests in batches.

    A larger batch can occupy the device longer yet finish more requests per hour. Compare
    ``cost_ratio`` with ``added_time`` for the first and last sizes. A user can also wait for a
    batch to fill before that service time begins.

    Notes
    -----
    Equation: Cost per request = hourly rent / requests per busy hour.

    Assumptions: The accelerator is rented continuously and runs batches back to back at the
    supplied service curve.

    Excludes: Formation delay, idle utilization, queueing, and autoscaling costs.

    References
    ----------
    Derivation: An hour of rent buys an hour of throughput. Divide the bill by the requests
    completed in that hour.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.ResNet50BatchOneVersusEightCostH100
    >>> value = case.cost_ratio
    >>> print(f"{value:.3g}")
    7.51
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    service: BatchingKneeScenario
    price: Quantity  # USD per accelerator-hour
    batch_sizes: List[int]

    def cost_per_million(self, batch_size) -> Quantity:
        """USD per million requests at the chosen batch size.

        Equation: hourly rent / millions of requests per busy hour.
        """
        return (self.price / self.service.throughput(batch_size) * 1e6).to("dollar")

    @property
    def cost_ratio(self) -> float:
        """Dimensionless first-to-last batch-size cost-per-request ratio.

        Equation: cost per request at first size / cost per request at last size.
        """
        first, last = self.batch_sizes[0], self.batch_sizes[-1]
        return (self.cost_per_million(first) / self.cost_per_million(last)).to("").magnitude

    @property
    def added_time(self) -> Quantity:
        """Last-batch service time minus first-batch service time in ms.

        Equation: last service time minus first service time.
        """
        first, last = self.batch_sizes[0], self.batch_sizes[-1]
        return (self.service.service_time(last) - self.service.service_time(first)).to("ms")


class ServingInstanceCostScenario(BaseScenario):
    """A service can rent one large instance or several small ones.

    Read ``breakeven_rate`` for the throughput that the same money buys in small instances if
    fractions are allowed. A buyer needs whole machines. The fleet behind ``small_fleet_rate`` also
    has to cost strictly less, so even an exact price tie drops a machine.

    Notes
    -----
    Equation: Equal cost per request requires large throughput = small throughput × large price /
    small price.

    Assumptions: Instance rates are saturated throughput. The small fleet adds capacities linearly.

    Excludes: Queueing targets, idle periods, and economies of scale beyond supplied prices.

    References
    ----------
    Derivation: An hour of rent buys an hour of throughput. Divide the bill by the requests
    completed in that hour.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.ResNet50CloudInstanceCost
    >>> value = case.breakeven_rate
    >>> print(f"{value:.3g~}")
    3.02e+03 / s
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    prices: Dict[str, Quantity]  # USD per instance-hour
    rates: Dict[str, Quantity]  # requests per second, fully busy
    small: str
    large: str

    def cost_per_million(self, name) -> Quantity:
        """USD per million requests for the named instance at its saturated request rate.

        Equation: hourly price / millions of requests per busy hour.
        """
        return (self.prices[name] / self.rates[name] * 1e6).to("dollar")

    def requests_per_hour(self, name) -> float:
        """Requests served in one hour at the named instance's saturated rate.

        Equation: requests per second × seconds per hour.
        """
        return (self.rates[name] * Q_(1, "hour")).to("").magnitude

    @property
    def price_ratio(self) -> float:
        """Large-to-small hourly price ratio, dimensionless.

        Equation: large hourly price / small hourly price.
        """
        return (self.prices[self.large] / self.prices[self.small]).to("").magnitude

    @property
    def breakeven_rate(self) -> Quantity:
        """Requests per second at equal cost, allowing fractional small instances.

        Equation: price ratio × small instance rate.
        """
        return (self.price_ratio * self.rates[self.small]).to("1/second")

    @property
    def small_within_large_price(self) -> int:
        """Largest integer small fleet costing less than one large instance.

        Equation: largest whole count strictly below the price ratio.
        """
        return ceil_count(self.price_ratio) - 1

    @property
    def small_fleet_rate(self) -> Quantity:
        """Saturated requests per second from the integer small fleet below the large-instance
        price.

        Equation: affordable whole instances × rate per small instance.
        """
        return (self.small_within_large_price * self.rates[self.small]).to("1/second")


class SupervisionLaborScenario(BaseScenario):
    """A person watches a robot fleet and handles calls for help.

    Quieter robots free time for watching but the shift still needs coverage. Read ``total`` for the
    daily labor including corridor sweeps. Only the split between ``request_time`` and
    ``watch_time`` changes with demand.

    Notes
    -----
    Equation: Busy hours are ``utilization*operating_day``. Staffed labor is the whole operating day
    plus sweep duration. Shifts divide by shift length.

    Assumptions: Watch time remains staffed even without requests, and sweeps add labor rather than
    overlapping watch coverage.

    Excludes: Breaks, peak staffing reserve, and a stability check. An overloaded queue can make
    residual watch time negative.

    References
    ----------
    Derivation: Busy hours are ``utilization*operating_day``. Staffed labor is the whole operating
    day plus sweep duration. Shifts divide by shift length.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> scenario = Scenarios.WarehouseRemoteAssistantLabor
    >>> value = scenario.request_time
    >>> str(value.units)
    'h'
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    queue: SupervisorQueueScenario
    operating_day: Quantity
    sweeps: int
    sweep_time: Quantity
    shift: Quantity  # one full-time shift

    @property
    def request_time(self) -> Quantity:
        """Expected request-handling hours within the operating day, using the queue's utilization.

        Equation: busy fraction × operating hours.
        """
        return (self.queue.result.utilization * self.operating_day).to("hour")

    @property
    def watch_time(self) -> Quantity:
        """Non-request watch hours left in the staffed operating day. Unstable demand can make this
        negative.

        Equation: operating hours minus request hours.
        """
        return (self.operating_day - self.request_time).to("hour")

    @property
    def sweep_total(self) -> Quantity:
        """Additional labor hours allocated to corridor sweeps.

        Equation: sweeps × hours per sweep.
        """
        return (self.sweeps * self.sweep_time).to("hour")

    @property
    def total(self) -> Quantity:
        """Staffed hours plus sweep hours, without subtracting idle watch time.

        Equation: operating hours + sweep hours.
        """
        return (self.operating_day + self.sweep_total).to("hour")

    @property
    def shifts(self) -> float:
        """Total labor hours divided by hours per shift, a fractional staffing equivalent.

        Equation: total hours / shift length in hours.
        """
        return (self.total / self.shift).to("").magnitude


class DisclosurePenaltyScenario(BaseScenario):
    """An organization pays a daily charge while it withholds information.

    Each extra day increases the bill even if the other charges stay the same. Read ``total`` for
    the combined amount. Despite its name, ``per_day_penalty`` already covers every withheld day.

    Notes
    -----
    Equation: The illustrative charge is ``days_withheld*daily_maximum`` plus the sum of supplied
    other charges.

    Assumptions: Monetary values are plain USD scalars supplied by the caller.

    Excludes: A statement of current law, legally applicable penalties, or adjudication of a
    particular event.

    References
    ----------
    Derivation: The illustrative charge is ``days_withheld*daily_maximum`` plus the sum of supplied
    other charges.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> scenario = Scenarios.CruiseDisclosurePenalties
    >>> value = scenario.per_day_penalty
    >>> round(float(value), 3)
    112500.0
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    days_withheld: float
    daily_maximum: float  # USD per day
    others: Dict[str, float]  # USD by charge

    @property
    def per_day_penalty(self) -> float:
        """Accumulated time-based charge in USD.

        Equation: days withheld × maximum daily charge.
        """
        return self.days_withheld * self.daily_maximum

    @property
    def total(self) -> float:
        """USD sum of the day-based charge and separately supplied other charges.

        Equation: time-based charge + sum of other charges.
        """
        return self.per_day_penalty + sum(self.others.values())


class CohortAttemptCostScenario(BaseScenario):
    """A team pays for every task it attempts, including the ones it rejects.

    A failed attempt can use tools and require human triage. Read ``result`` for the cost of each
    accepted task. A low token bill can hide a large cost for investigating failures.

    Notes
    -----
    Equation: CohortAttemptCostModel divides all settled charges by accepted tasks.

    Assumptions: Each task gets one bounded attempt. Settle all bills before comparing cohorts.
    At least one task must pass. With no successes, ``result`` raises ZeroDivisionError before
    returning even the total bill.

    Excludes: Repeated retries beyond turns, outstanding charges, and observed acceptance inference.

    References
    ----------
    Derivation: Divide the whole bill by the number that passed. Rejected tasks contribute charges
    to the numerator but nothing to the denominator. See ``mlsysim.solvers.CohortAttemptCostModel``.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> scenario = Scenarios.FrontierModelRepairCohort
    >>> value = scenario.result
    >>> type(value).__name__
    'CohortAttemptCostResult'
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    tasks: int
    accepted: int
    input_price: Quantity  # USD per Mtoken
    output_price: Quantity  # USD per million output tokens
    turns: int  # per attempt
    input_tokens_per_turn: int
    output_tokens_per_turn: int
    environment_per_turn: Quantity  # USD: tools, sandbox holding, cleanup
    assessment_per_attempt: Quantity  # USD: checks not billed as sandbox time
    triage_per_rejected: Quantity  # USD: engineer triage of each rejected attempt

    @property
    def result(self):
        """Cohort bill and cost per accepted task in USD.

        Equation: divide the cohort bill by accepted tasks. The bill includes model calls,
        tools and checks for all tasks, with a separate total that adds triage for failures.
        """
        from ..solvers import CohortAttemptCostModel

        return CohortAttemptCostModel().solve(
            self.tasks,
            self.accepted,
            self.input_price,
            self.output_price,
            self.turns,
            self.input_tokens_per_turn,
            self.output_tokens_per_turn,
            self.environment_per_turn,
            self.assessment_per_attempt,
            self.triage_per_rejected,
        )


class TokenPriceComparisonScenario(BaseScenario):
    """Two models charge different prices to do the same jobs.

    A cheaper model can take more turns or fail more often. Either can erase the price advantage.
    Compare the cost per accepted task in ``result``.

    Notes
    -----
    Equation: CohortAttemptCostModel compares total spend per acceptance across the cohorts.

    Assumptions: Both nested cohorts use a comparable acceptance contract and include all billed
    attempts.

    Excludes: A causal claim that token price alone determines acceptance or cost.

    References
    ----------
    Derivation: Divide each cohort bill by its own accepted count before comparing costs. This lets
    cohorts of different sizes use the same unit. See ``mlsysim.solvers.CohortAttemptCostModel``.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> scenario = Scenarios.RepairCohortTokenPriceComparison
    >>> value = scenario.result
    >>> type(value).__name__
    'TokenPriceComparisonResult'
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    baseline: CohortAttemptCostScenario
    alternative: CohortAttemptCostScenario

    @property
    def result(self):
        """Comparison of costs in USD per accepted task.

        Equation: compare each configuration's bill divided by its own accepted count.
        """
        from ..solvers import CohortAttemptCostModel

        return CohortAttemptCostModel.compare(
            self.baseline.result, self.alternative.result, self.baseline.accepted, self.alternative.accepted
        )


class ResendCacheBillScenario(BaseScenario):
    """An agent sends its growing conversation back with each call.

    Old text appears on the bill repeatedly. A cache can make those reads cheaper while new text
    still costs full price. Here ``cached_fraction`` sets the share of the normal price paid on
    a hit. Read ``result`` to see how much of the saving survives cache misses.

    Notes
    -----
    Equation: PrefixCacheBillModel prices fresh tokens, repeated input and output separately.

    Assumptions: The prompt grows append-only and the supplied tariff and miss fraction apply to
    every turn.

    Excludes: Provider-specific cache eligibility rules, expiration, and tokenization differences.

    References
    ----------
    Derivation: The first appearance of a token costs full price. A later appearance gets the
    discount only if the cache supplies it. See ``mlsysim.solvers.PrefixCacheBillModel``.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> scenario = Scenarios.RepairResendCacheBill
    >>> value = scenario.result
    >>> type(value).__name__
    'PrefixCacheBillResult'
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    trajectory: TrajectoryResendScenario
    input_price: Quantity  # USD per Mtoken, fresh input
    cached_fraction: float  # cached input billed at this share of the input price
    output_price: Quantity  # USD per million output tokens
    miss_fraction: float  # share of the eligible prefix that misses, for sensitivity

    @property
    def result(self):
        """Token bills in USD with and without prefix reuse.

        Equation: fresh input charge + discounted reads + output charge, with misses priced as
        fresh.
        """
        from ..solvers import PrefixCacheBillModel

        t = self.trajectory
        return PrefixCacheBillModel().solve(
            t.turns,
            t.first_prompt,
            t.appended,
            t.output_per_turn,
            self.input_price,
            self.cached_fraction,
            self.output_price,
            self.miss_fraction,
        )


class CompactionPaybackScenario(BaseScenario):
    """An agent summarizes a long conversation to shorten later prompts.

    The summary costs output tokens and the next read starts fresh. Later calls save only the
    discounted price of the removed history. Check ``result`` before summarizing near the end of a
    job.

    Notes
    -----
    Equation: CompactionPaybackModel compares the summary and fresh read with avoided cached reads.

    Assumptions: One summary replaces the prefix at the supplied turn and the declared summary
    output cost is charged. All avoided reads count as cache hits, regardless of the miss
    fraction in the nested bill.

    Excludes: Quality loss from compaction, repeated compactions, and provider cache implementation
    details.

    References
    ----------
    Derivation: Each later prompt omits the same block of tokens. Sum those avoided reads before
    subtracting the cost of writing and loading the summary. See
    ``mlsysim.solvers.CompactionPaybackModel``.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> scenario = Scenarios.RepairCompactionPayback
    >>> value = scenario.result
    >>> type(value).__name__
    'CompactionPaybackResult'
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    bill: ResendCacheBillScenario
    compact_turn: int  # the call that compacts
    compact_to: int  # tokens of the compacted context
    summary_tokens: int  # output tokens the summary costs

    @property
    def result(self):
        """Compaction charges and savings in USD across calls.

        Equation: net saving = avoided reads minus summary generation and fresh input charges.
        """
        from ..solvers import CompactionPaybackModel

        b, t = self.bill, self.bill.trajectory
        return CompactionPaybackModel().solve(
            t.turns,
            t.first_prompt,
            t.appended,
            b.input_price,
            b.cached_fraction,
            b.output_price,
            self.compact_turn,
            self.compact_to,
            self.summary_tokens,
        )


class RetryPolicyScenario(BaseScenario):
    """A task can get several cheap tries or one stronger attempt.

    Stopping at the first success leaves some attempts unused. Launching all tries together buys the
    same chance of success but pays for every try. Read ``result`` to compare the cost per success.

    Notes
    -----
    Equation: RetryPolicyModel weights each serial attempt by the chance that all earlier tries
    failed.

    Assumptions: Attempt successes are independent with fixed probability and fixed per-attempt
    charges.

    Excludes: Correlated failure causes, changing retry quality, and latency scheduling.

    References
    ----------
    Derivation: A serial retry incurs a charge only after a failure. Add those expected charges and
    divide by the chance of at least one success. See ``mlsysim.solvers.RetryPolicyModel``.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> scenario = Scenarios.CheapRetryAgainstStrongCall
    >>> value = scenario.result
    >>> type(value).__name__
    'RetryPolicyResult'
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    pass_probability: float
    attempt_cost: Quantity  # USD, all-in
    max_attempts: int
    strong_pass_probability: float
    strong_attempt_cost: Quantity  # USD per stronger attempt

    @property
    def result(self):
        """Success probabilities and USD costs by retry policy.

        Equation: expected serial cost = attempt price × sum of the probabilities of reaching each
        attempt.
        """
        from ..solvers import RetryPolicyModel

        return RetryPolicyModel().solve(
            self.pass_probability,
            self.attempt_cost,
            self.max_attempts,
            self.strong_pass_probability,
            self.strong_attempt_cost,
        )


class SerialEpisodeScenario(BaseScenario):
    """An agent alternates between model calls, tests and setup.

    Faster generation shortens only the calls. Read ``result`` for the time saved across the whole
    job. Even instantaneous calls leave all the test and setup time.

    Notes
    -----
    Equation: SerialEpisodeModel adds unchanged time to model time divided by the speedup.

    Assumptions: Model, test, lifecycle, and runtime intervals are disjoint serial time
    contributions.

    Excludes: Overlap, asynchronous work, and changes to non-model intervals under the speedup.

    References
    ----------
    Derivation: The intervals never overlap, so cutting time from a call cuts the same time from the
    episode. The other intervals set a lower bound. See ``mlsysim.solvers.SerialEpisodeModel``.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> scenario = Scenarios.SerialRepairEpisode
    >>> value = scenario.result
    >>> type(value).__name__
    'SerialEpisodeResult'
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    model_intervals: List[Quantity]
    tests: Quantity
    lifecycle_intervals: List[Quantity]  # sandbox creation and snapshot export
    runtime_intervals: List[Quantity]  # runtime setup and status
    model_speedup: float

    @property
    def result(self):
        """Elapsed seconds and speedup for the whole job.

        Equation: tests + setup + runtime + original model seconds / model speedup.
        """
        from ..solvers import SerialEpisodeModel

        def secs(xs):
            return tuple(float(x.to("second").magnitude) for x in xs)

        return SerialEpisodeModel().solve(
            secs(self.model_intervals),
            float(self.tests.to("second").magnitude),
            secs(self.lifecycle_intervals),
            secs(self.runtime_intervals),
            self.model_speedup,
        )


class SpeculativeEpisodeScenario(BaseScenario):
    """A small model drafts tokens for a larger model to check.

    The draft costs time even when the larger model rejects it. Compare the acceptance cases in
    ``result``. Tests and setup dilute any speedup that survives verification.

    Notes
    -----
    Equation: SpeculativeEpisodeModel compares tokens advanced per round with draft and verification
    work, then scales only model time.

    Assumptions: The nested serial episode supplies model fraction. Draft length, cost ratio, and
    acceptance are fixed.

    Excludes: A prediction of acceptance quality, variable sequence length, and non-model speedup.

    References
    ----------
    Derivation: Each round advances the accepted drafts plus one token from the target model.
    In units of one target step, verification costs one step and drafting costs draft length
    times the draft cost ratio. Divide tokens advanced by this total cost to get speedup. See
    ``mlsysim.solvers.SpeculativeEpisodeModel``.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> scenario = Scenarios.SerialRepairEpisodeSpeculation
    >>> value = scenario.result
    >>> type(value).__name__
    'SpeculativeEpisodeResult'
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    episode: SerialEpisodeScenario
    draft_length: int  # gamma, tokens drafted per round
    draft_cost_ratio: float  # r, a draft token's cost as a share of a target step
    accepted_high: float  # m, drafted tokens kept per round when drafts align
    accepted_low: float  # draft tokens kept per round with poorer agreement

    @property
    def result(self):
        """Decoding speedups and episode times in seconds for both cases.

        Only the high-acceptance case also reports the whole-job speedup.

        Equation: episode time = unchanged time + original model time / decoding speedup.
        """
        from ..solvers import SpeculativeEpisodeModel

        e = self.episode.result
        return SpeculativeEpisodeModel().solve(
            float(e.total_time.to("second").magnitude),
            e.model_fraction,
            self.draft_length,
            self.draft_cost_ratio,
            self.accepted_high,
            self.accepted_low,
        )


class ModelCascadeScenario(BaseScenario):
    """A service tries cheaper models before escalating difficult tasks.

    Early exits save expensive calls, but every tier reached needs a check. Read ``result`` to
    compare the cascade with going straight to the top tier. A mistaken early acceptance can consume
    the savings.

    Notes
    -----
    Equation: ModelCascadeModel charges calls and checks only for tasks that reach each tier.

    Assumptions: Tier exits use one acceptance gate and supplied cohort counts. Each reached tier
    incurs its call and gate work.

    Excludes: Predicting acceptance counts or harm probability from the model architecture.

    References
    ----------
    Derivation: Subtract exits at each tier from the number entering it. Multiply the remaining
    count by the next call and check prices. See ``mlsysim.solvers.ModelCascadeModel``.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> scenario = Scenarios.CodeEditThreeTierCascade
    >>> value = scenario.result
    >>> type(value).__name__
    'ModelCascadeResult'
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    tasks: int
    call_costs: List[Quantity]  # USD per reached tier, gate excluded
    gate_cost: Quantity  # USD per check
    call_times: List[Quantity]  # time per call at each tier
    gate_time: Quantity  # time per check
    accepted_by_tier: List[int]  # tasks that exit successfully at each tier
    direct_accepted: int  # the top tier alone over the whole cohort
    false_accept_rate: Optional[float] = None  # at the first tier, for the harm case
    harm_per_false_accept: Optional[Quantity] = None  # USD per incorrect acceptance

    @property
    def result(self):
        """Cohort costs in USD and elapsed work in seconds by policy.

        Equation: sum the number reaching each tier × its combined call and check cost.
        """
        from ..solvers import ModelCascadeModel

        harm = None if self.harm_per_false_accept is None else float(self.harm_per_false_accept.to("USD").magnitude)
        return ModelCascadeModel().solve(
            self.tasks,
            [float(c.to("USD").magnitude) for c in self.call_costs],
            float(self.gate_cost.to("USD").magnitude),
            [float(t.to("second").magnitude) for t in self.call_times],
            float(self.gate_time.to("second").magnitude),
            self.accepted_by_tier,
            self.direct_accepted,
            self.false_accept_rate,
            harm,
        )


class TrajectoryAdmissionScenario(BaseScenario):
    """Many agents share a token quota while they work on separate tasks.

    A long task stays in the system between calls. Read ``result`` for the number present and the
    token rate they need. Longer residence can raise concurrency without changing tokens per minute
    at a steady admission rate.

    Notes
    -----
    Equation: TrajectoryAdmissionModel multiplies admissions per minute by calls per task and tokens
    per call to find demand.

    Assumptions: Arrivals and residence are stationary. Each trajectory carries fixed call and token
    counts.

    Excludes: Burst admission, heterogeneous trajectories, and quota enforcement implementation.

    References
    ----------
    Derivation: Each admission commits a whole sequence of calls. Multiplying the admission rate by
    mean residence time also gives the average number present. See
    ``mlsysim.solvers.TrajectoryAdmissionModel``.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> scenario = Scenarios.RepairTrajectoryQuotaAdmission
    >>> value = scenario.result
    >>> type(value).__name__
    'TrajectoryAdmissionResult'
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    arrival: Quantity  # admissions per unit time
    residence: Quantity  # time a trajectory is present
    calls: int  # model calls per trajectory
    tokens_per_call: int  # quota-counted tokens per call
    quota: Quantity  # tokens per unit time
    acceptance_drop: Optional[float] = None  # relative acceptance drop at fixed goodput

    @property
    def result(self):
        """Concurrent tasks and token demand per minute.

        Equation: concurrent tasks = admission rate × residence time. Token rate = admissions per
        minute × tokens per task.
        """
        from ..solvers import TrajectoryAdmissionModel

        return TrajectoryAdmissionModel().solve(
            self.arrival, self.residence, self.calls, self.tokens_per_call, self.quota, self.acceptance_drop
        )


class KingmanQueueScenario(BaseScenario):
    """Requests arrive unevenly at a single busy server.

    A burst takes longer to clear when little capacity is free. Read ``result`` for the wait and the
    price of holding resources in line. The same increase in utilization hurts more near saturation.

    Notes
    -----
    Equation: KingmanQueueModel estimates mean wait as mean service time × busy fraction / idle
    fraction × the average squared coefficient of variation of arrival gaps and service times.

    Assumptions: The queue has one server with stable utilization and supplied arrival/service
    squared coefficients of variation.

    Excludes: Tail guarantees, transient overload, and exact waiting-time distributions.

    References
    ----------
    Derivation: The busy fraction measures incoming work. The idle fraction measures how fast the
    server can catch up after a burst. Their ratio multiplies the variability penalty. See
    ``mlsysim.physics.serving.calc_kingman_wait_ratio``, ``mlsysim.solvers.KingmanQueueModel``.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> scenario = Scenarios.BurstyModelServerQueuePrice
    >>> value = scenario.result
    >>> type(value).__name__
    'KingmanQueueResult'
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    service: Quantity  # mean service time
    arrival_scv: float  # c_a^2
    service_scv: float  # c_s^2
    low_utilization: float
    high_utilization: float
    holding_rate: Quantity  # USD per second of held resources

    def wait_at(self, utilization: float) -> Quantity:
        """Mean time in line in the same units as service time.

        Equation: mean service time × mean of the two squared coefficients of variation × busy
        fraction / idle fraction.
        """
        from ...physics.serving import calc_kingman_wait_ratio

        return calc_kingman_wait_ratio(utilization, self.arrival_scv, self.service_scv) * self.service

    @property
    def result(self):
        """Mean waits in service-time units and holding costs in USD per call.

        Equation: holding cost per call = mean wait in seconds × holding price per second.
        """
        from ..solvers import KingmanQueueModel

        return KingmanQueueModel().solve(
            self.service,
            self.arrival_scv,
            self.service_scv,
            self.low_utilization,
            self.high_utilization,
            float(self.holding_rate.to("USD / second").magnitude),
        )


class DedicatedBreakEvenScenario(BaseScenario):
    """A service can pay an API by the token or reserve its own machines.

    The API bills for input as well as output. Cached prompts lower the API bill and can push the
    crossover to a higher load. Check ``result`` for the load fraction needed to cover the hourly
    reservation. Here ``cached_fraction`` is the share of input tokens that hit the cache.

    Notes
    -----
    Equation: DedicatedBreakEvenModel equates the hourly reservation to output per hour × savings
    per output token.

    Assumptions: Owned and API service have matched capability, fixed tariffs, and declared
    throughput/load.

    Excludes: Quality differences, capacity ramps, capital discounting, and outage reserve.

    References
    ----------
    Derivation: Every token served locally avoids the API price but costs the local variable price.
    The difference must cover the reservation over an hour. See
    ``mlsysim.solvers.DedicatedBreakEvenModel``.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> scenario = Scenarios.DedicatedCapacityBreakEven
    >>> value = scenario.result
    >>> type(value).__name__
    'DedicatedBreakEvenResult'
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    input_per_output: float  # input tokens per output token
    cached_fraction: float  # share of input billed at the cached price
    input_price: Quantity  # USD per Mtoken
    cached_price: Quantity  # USD per million cached tokens
    output_price: Quantity  # USD per million output tokens
    fixed_per_hour: Quantity  # USD per hour, owned capacity
    variable_price: Quantity  # USD per Mtoken output, owned capacity
    reference_rate: Quantity  # output tokens per second at full load
    load: float  # operating load, a fraction of the reference rate

    def _p(self, q):
        return float(q.to("USD / Mtoken").magnitude)

    def hourly_costs(self, load: float):
        """API and dedicated costs in USD per hour at this load.

        Equation: multiply each unit price by delivered output per hour and add the reservation for
        dedicated service.
        """
        from ..solvers import DedicatedBreakEvenModel

        r = self.result
        return DedicatedBreakEvenModel.hourly_costs(
            load,
            self.reference_rate,
            r.api_price,
            float(self.fixed_per_hour.to("USD / hour").magnitude),
            self._p(self.variable_price),
        )

    @property
    def result(self):
        """Break-even load fraction and hourly costs in USD.

        Equation: break-even load = reservation per hour / savings at full throughput before rent.
        A negative crossing means local usage alone costs more than the API. A crossing above
        full load requires more throughput than the machines can deliver. Equal unit costs
        leave no savings to pay rent and raise ZeroDivisionError.
        """
        from ..solvers import DedicatedBreakEvenModel

        return DedicatedBreakEvenModel().solve(
            self.input_per_output,
            self.cached_fraction,
            self._p(self.input_price),
            self._p(self.cached_price),
            self._p(self.output_price),
            float(self.fixed_per_hour.to("USD / hour").magnitude),
            self._p(self.variable_price),
            self.reference_rate,
            self.load,
        )


class ConservedBudgetScenario(BaseScenario):
    """A parent job stops a child while a remote bill is outstanding.

    Reusing the entire unused grant could spend the same money twice. Read ``result`` to see what
    stays reserved until the charge arrives. Another copy of the same bill leaves the balance
    unchanged.

    Notes
    -----
    Equation: ConservedBudgetModel keeps settled, reserved and available funds equal in sum to the
    original grant.

    Assumptions: Money is converted to integer milli-USD. Parent and child accounts follow the
    solver settlement convention.

    Excludes: Currency exchange, sub-milli-USD precision, and guarantees about an external billing
    service.

    References
    ----------
    Derivation: A pending charge stays in reserve when a child stops. Settlement moves the bill out
    of reserve and releases only the unused balance. See ``mlsysim.solvers.ConservedBudgetModel``.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> scenario = Scenarios.RepairBudgetLateBill
    >>> value = scenario.result
    >>> type(value).__name__
    'ConservedBudgetResult'
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    budget: Quantity  # USD
    planning: Quantity  # settled before delegation
    allocations: List[Quantity]  # granted to the first and second child
    settled_children: List[Quantity]  # each child's settled charge at its close or stop
    pending: Quantity  # enforceable bound on the stopped child's remote job
    late_charge: Quantity  # its final bill, received after the local stop
    deliveries: int = 2  # times the final bill is delivered (settled once)

    @property
    def result(self):
        """Budget balances in thousandths of a dollar through settlement.

        Equation: available balance = grant minus settled charges and outstanding reservations.
        """
        from ..solvers import ConservedBudgetModel

        def m(q):
            return int(round(float(q.to("USD").magnitude) * 1000))

        return ConservedBudgetModel().solve(
            m(self.budget),
            m(self.planning),
            [m(x) for x in self.allocations],
            [m(x) for x in self.settled_children],
            m(self.pending),
            m(self.late_charge),
            self.deliveries,
        )


class ArchitectureChoiceScenario(BaseScenario):
    """A help desk can call a model once or let it try again before human review.

    Another turn costs a call and a check but can avoid a handoff. Compare monthly spend and
    resolution in ``result``. A person can resolve a ticket that automation rejected, so those rates
    differ.

    Notes
    -----
    Equation: ArchitectureChoiceModel weights each turn by the probability of reaching it and adds
    fallback cost for remaining tickets.

    Assumptions: Acceptance and human fallback resolution probabilities are supplied and costs use
    one acceptance contract.

    Excludes: An empirical quality estimate or automatic enforcement of the stored resolution_floor
    field.

    References
    ----------
    Derivation: Each failed check sends the ticket to the next turn or to a person. Multiply each
    charge by its chance of being incurred before summing. See
    ``mlsysim.solvers.ArchitectureChoiceModel``.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> scenario = Scenarios.DependencyUpgradeArchitectures
    >>> value = scenario.result
    >>> type(value).__name__
    'ArchitectureChoiceResult'
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    tickets: int  # per month
    single_costs: Dict[str, Quantity]  # automated charge per ticket, check excluded
    single_acceptance: Dict[str, float]  # acceptance probability by design
    loop_name: str
    turn_cost: Quantity  # per loop turn, check excluded
    turn_acceptance: List[float]  # conditional acceptance of each turn reached
    check_cost: Quantity  # the same acceptance check for every candidate
    human_cost: Quantity  # one fallback, its final check included
    human_resolution: float  # conditional on entering fallback
    resolution_floor: float  # declared combined-policy requirement
    point: float = 0.01  # one point of automated acceptance

    @property
    def result(self):
        """Monthly USD bills and resolution fractions by design.

        Equation: monthly bill = tickets × (expected automated cost + chance of handoff × human
        cost).
        """
        from ..solvers import ArchitectureChoiceModel

        return ArchitectureChoiceModel().solve(
            self.tickets,
            self.single_costs,
            self.single_acceptance,
            self.loop_name,
            self.turn_cost,
            self.turn_acceptance,
            self.check_cost,
            self.human_cost,
            self.human_resolution,
            self.point,
        )


class AdaptationPaybackScenario(BaseScenario):
    """A team can train a specialized model to spend less on each task.

    Preparing data and evaluating the new model add to the training bill. Read ``result`` for the
    task count that repays all of it. Lower traffic stretches the calendar even when each task saves
    just as much.

    Notes
    -----
    Equation: AdaptationPaybackModel divides the initial investment by savings per task.

    Assumptions: Base/adapted usage, one-time adaptation costs, and monthly task volumes are
    supplied.

    Excludes: Forecasting quality changes, demand growth, and ongoing adaptation maintenance.

    References
    ----------
    Derivation: Each task retires the difference between the old and new bills. Divide the required
    task count by monthly traffic to get elapsed months. See
    ``mlsysim.solvers.AdaptationPaybackModel``.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> scenario = Scenarios.CodeReviewAdaptationPayback
    >>> value = scenario.result
    >>> type(value).__name__
    'AdaptationPaybackResult'
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    base: Dict[str, Any]  # input_tokens, output_tokens, steps, input_price, output_price
    adapted: Dict[str, Any]  # same usage and price fields as base after adaptation
    data_cost: Quantity
    training_cost: Quantity
    evaluation_cost: Quantity
    monthly_volume: int  # tasks per month
    low_volume: int  # sensitivity case

    @property
    def result(self):
        """Break-even task count and payback in months at each volume.

        Equation: months to recover the investment = break-even tasks / tasks per month.
        """
        from ..solvers import AdaptationPaybackModel

        return AdaptationPaybackModel().solve(
            self.base,
            self.adapted,
            self.data_cost,
            self.training_cost,
            self.evaluation_cost,
            self.monthly_volume,
            self.low_volume,
        )


class WorkloadLeverScenario(BaseScenario):
    """Different workloads spend their money on tokens, tools or human help.

    Cutting token prices saves little when tools dominate the bill. Raising acceptance can both
    reduce handoffs and spread the remaining bill over more successes. Compare these changes in
    ``result``.

    Notes
    -----
    Equation: WorkloadLeverModel divides expected attempt cost by acceptance probability after each
    change.

    Assumptions: Each workload supplies its acceptance probability and costs in USD. Only chat
    multiples use this scenario's prices. A nested bill uses its own prices, and an explicit
    model charge enters the sum directly.

    Excludes: Interactions between workload levers or empirical prediction of acceptance
    improvement.

    References
    ----------
    Derivation: A lower price reduces the numerator of cost per success. A higher success rate
    raises the denominator and can also reduce handoff charges. See
    ``mlsysim.solvers.WorkloadLeverModel``.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> scenario = Scenarios.LighthouseWorkloadLevers
    >>> value = scenario.result
    >>> type(value).__name__
    'WorkloadLeverResult'
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    workloads: Dict[str, Dict[str, Any]]
    input_price: Quantity  # USD per Mtoken, for workloads priced in chats
    output_price: Quantity  # USD per million output tokens
    acceptance_gain: float  # absolute gain for the acceptance lever

    def terms(self) -> Dict[str, Dict[str, float]]:
        """Cost components in USD per attempt and acceptance fractions by workload.

        Equation: use the cached bill or chat cost × chat equivalents for model usage and turns ×
        tool cost per turn for the environment when supplied.
        """
        p_in = self.input_price.to("USD / Mtoken").magnitude * _usd_unit()
        p_out = self.output_price.to("USD / Mtoken").magnitude * _usd_unit()
        out = {}
        for name, w in self.workloads.items():
            t = dict(w)
            if "bill" in t:
                t["model"] = float(t.pop("bill").result.total_cached.to("USD").magnitude)
            elif "token_multiple" in t:
                chat = ((t.pop("chat_input") * p_in + t.pop("chat_output") * p_out) / 1_000_000).to("USD").magnitude
                t["model"] = t.pop("token_multiple") * chat
            if "environment_per_turn" in t:
                t["environment"] = t.pop("turns") * t.pop("environment_per_turn")
            out[name] = t
        return out

    @property
    def result(self):
        """Baseline USD per accepted task and fractional savings for each workload.

        Equation: fraction saved = one minus new cost per acceptance / original cost per acceptance.
        """
        from ..solvers import WorkloadLeverModel

        return WorkloadLeverModel().solve(self.terms(), self.acceptance_gain)


def _usd_unit():
    from ...core.units import USD

    return USD


class ServiceLifecycleCostScenario(BaseScenario):
    """A service keeps answering requests between rounds of retraining.

    Training repeats by cycle while inference repeats by day. Read ``shares`` to see which activity
    drives ``total_cost``. The cost and carbon ratios can disagree because the hourly prices differ
    even when each GPU-hour carries the same emissions.

    Notes
    -----
    Equation: Lifecycle cost adds repeated preparation/search/training cycles, dedicated inference
    device-hours, and recurring operations. Carbon multiplies device-hours by a supplied
    coefficient.

    Assumptions: Requests use serial unbatched dedicated service time. Tariffs, volumes, annual
    operations, and carbon coefficients stay fixed.

    Excludes: Discounting, hardware purchase accounting, dynamic batching, shared capacity, and a
    measured power/emissions trace.

    References
    ----------
    Derivation: Lifecycle cost adds repeated preparation/search/training cycles, dedicated inference
    device-hours, and recurring operations. Carbon multiplies device-hours by a supplied
    coefficient.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> scenario = Scenarios.RankingServiceLifecycleCost
    >>> value = scenario.inferences_per_day
    >>> round(float(value), 3)
    200000000.0
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    daily_users: float
    items_per_user: float
    service_time: Quantity  # GPU time per item
    inference_rate: Quantity  # USD per GPU-hour
    training_rate: Quantity  # USD per GPU-hour
    data_prep_time: Quantity  # GPU-hours per cycle
    search_experiments: int
    search_cost_per_experiment: Quantity
    final_run_time: Quantity  # GPU-hours per cycle
    cycles: int
    years: int
    operations_annual: Dict[str, Quantity]  # USD spent on each item in one year
    carbon_per_gpu_hour: Quantity  # mass in kg emitted during one GPU-hour
    serving_cut: float = 0.0  # fraction of inference work saved
    training_cut: float = 0.0  # fraction of training work saved

    @property
    def inferences_per_day(self) -> float:
        """Daily request count from users times items requested per user.

        Equation: daily users × items per user.
        """
        return self.daily_users * self.items_per_user

    @property
    def gpu_hours_per_day(self) -> Quantity:
        """Dedicated accelerator hours per day, request count times serial service duration.

        Equation: daily requests × GPU time per item.
        """
        return (self.inferences_per_day * self.service_time).to("hour")

    @property
    def gpus_busy(self) -> float:
        """Average concurrently busy accelerators over a full day, not a peak-capacity requirement.

        Equation: daily GPU-hours / hours per day.
        """
        from ...core.units import HOURS_PER_DAY

        return self.gpu_hours_per_day.to("hour").magnitude / HOURS_PER_DAY

    @property
    def inference_cost_per_day(self) -> Quantity:
        """USD billed per day for dedicated inference device-hours.

        Equation: daily GPU-hours × inference rate.
        """
        return (self.gpu_hours_per_day * self.inference_rate).to("dollar")

    @property
    def inference_cost_per_year(self) -> Quantity:
        """USD inference cost over the registered number of days per year.

        Equation: daily bill × days per year.
        """
        from ...core.units import DAYS_PER_YEAR

        return (self.inference_cost_per_day * DAYS_PER_YEAR).to("dollar")

    @property
    def data_prep_cost(self) -> Quantity:
        """USD for one cycle's preparation device-hours at the training tariff.

        Equation: preparation hours × training rate.
        """
        return (self.data_prep_time * self.training_rate).to("dollar")

    @property
    def search_cost(self) -> Quantity:
        """USD for all candidate search experiments within one training cycle.

        Equation: experiments × cost per experiment.
        """
        return (self.search_experiments * self.search_cost_per_experiment).to("dollar")

    @property
    def search_time(self) -> Quantity:
        """Device-hours purchased by the search budget at the training tariff.

        Equation: search bill / training rate.
        """
        return (self.search_cost / self.training_rate).to("hour")

    @property
    def final_run_cost(self) -> Quantity:
        """USD for one final training run at the training tariff.

        Equation: final run hours × training rate.
        """
        return (self.final_run_time * self.training_rate).to("dollar")

    @property
    def cycle_cost(self) -> Quantity:
        """USD per training cycle, summing preparation, search, and final training.

        Equation: preparation + search + final run costs.
        """
        return (self.data_prep_cost + self.search_cost + self.final_run_cost).to("dollar")

    @property
    def cycle_gpu_hours(self) -> Quantity:
        """Device-hours per training cycle across preparation, search, and final training.

        Equation: preparation hours + search hours + final run hours.
        """
        return (self.data_prep_time + self.search_time + self.final_run_time).to("hour")

    @property
    def training_cost(self) -> Quantity:
        """USD for every declared training cycle over the service lifetime.

        Equation: cycles × cost per cycle.
        """
        return (self.cycle_cost * self.cycles).to("dollar")

    @property
    def service_days(self) -> int:
        """Service lifetime in days, using the registered days-per-year convention.

        Equation: years × days per year.
        """
        from ...core.units import DAYS_PER_YEAR

        return DAYS_PER_YEAR * self.years

    @property
    def inference_gpu_hours(self) -> Quantity:
        """Dedicated inference device-hours over the entire service lifetime.

        Equation: daily GPU-hours × service days.
        """
        return (self.gpu_hours_per_day * self.service_days).to("hour")

    @property
    def inference_cost(self) -> Quantity:
        """USD inference cost over the entire service lifetime.

        Equation: daily inference bill × service days.
        """
        return (self.inference_cost_per_day * self.service_days).to("dollar")

    @property
    def operations_per_year(self) -> Quantity:
        """USD sum of all declared annual operations charges.

        Equation: sum of annual operating expenses.
        """
        return sum(self.operations_annual.values(), Q_(0, "dollar")).to("dollar")

    @property
    def operations_cost(self) -> Quantity:
        """USD operations cost across the declared service years, without discounting.

        Equation: annual operating expenses × years.
        """
        return (self.operations_per_year * self.years).to("dollar")

    @property
    def total_cost(self) -> Quantity:
        """USD lifetime sum of training, inference, and operations.

        Equation: training + inference + operations costs.
        """
        return (self.training_cost + self.inference_cost + self.operations_cost).to("dollar")

    @property
    def shares(self) -> Dict[str, float]:
        """Dimensionless shares of lifetime USD cost assigned to training, inference, and
        operations.

        Equation: each lifetime expense / total cost.
        """
        t = self.total_cost
        return {
            "training": (self.training_cost / t).to("").magnitude,
            "inference": (self.inference_cost / t).to("").magnitude,
            "operations": (self.operations_cost / t).to("").magnitude,
        }

    @property
    def cost_ratio(self) -> float:
        """Inference USD divided by nonzero training USD over the lifetime.

        Equation: inference cost / training cost.
        """
        return (self.inference_cost / self.training_cost).to("").magnitude

    @property
    def training_carbon(self) -> Quantity:
        """Training emissions in kg.

        Equation: count of GPU-hours per cycle × cycles × mass emitted in one GPU-hour.
        """
        return (self.cycle_gpu_hours.to("hour").magnitude * self.cycles * self.carbon_per_gpu_hour).to("kg")

    @property
    def inference_carbon(self) -> Quantity:
        """Serving emissions in kg.

        Equation: count of lifetime inference GPU-hours × mass emitted in one GPU-hour.
        """
        return (self.inference_gpu_hours.to("hour").magnitude * self.carbon_per_gpu_hour).to("kg")

    @property
    def carbon_ratio(self) -> float:
        """Inference kilograms divided by nonzero training kilograms, dimensionless.

        Equation: inference emissions / training emissions.
        """
        return (self.inference_carbon / self.training_carbon).to("").magnitude

    @property
    def serving_saving(self) -> Quantity:
        """USD saved by the declared fractional inference-cost reduction.

        Equation: inference bill × serving cut.
        """
        return (self.inference_cost * self.serving_cut).to("dollar")

    @property
    def serving_saving_carbon(self) -> Quantity:
        """Kilograms avoided under the same fractional inference-work reduction.

        Equation: inference emissions × serving cut.
        """
        return (self.inference_carbon * self.serving_cut).to("kg")

    @property
    def training_saving(self) -> Quantity:
        """USD saved by the declared fractional training-cost reduction.

        Equation: training bill × training cut.
        """
        return (self.training_cost * self.training_cut).to("dollar")

    @property
    def training_saving_carbon(self) -> Quantity:
        """Kilograms avoided under the same fractional training-work reduction.

        Equation: training emissions × training cut.
        """
        return (self.training_carbon * self.training_cut).to("kg")


class ExplanationLoadScenario(BaseScenario):
    """A decision service must explain every denial.

    Sampling caps the work per explanation. Checking every subset of features doubles the work for
    each added feature. Compare ``sampled_evaluations`` with ``exact_evaluations`` to see how a
    minority of decisions can dominate daily traffic.

    Notes
    -----
    Equation: Sampling work is ``denials*samples``. Exhaustive subset work is
    ``denials*2**features``.

    Assumptions: Every denial gets one explanation. Exact work counts one model evaluation per
    feature subset.

    Excludes: Memoization, specialized Shapley algorithms, explanation quality, and non-model
    processing cost.

    References
    ----------
    Derivation: Sampling work is ``denials*samples``. Exhaustive subset work is
    ``denials*2**features``.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> scenario = Scenarios.CreditDenialExplanationLoad
    >>> value = scenario.notices_per_day
    >>> round(float(value), 3)
    475000.0
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    decisions_per_day: float
    denial_share: float
    samples: int  # model evaluations per explanation
    features: int  # features considered for each explanation

    @property
    def notices_per_day(self) -> float:
        """Expected daily denials requiring an explanation.

        Equation: daily decisions × denial fraction.
        """
        return self.decisions_per_day * self.denial_share

    @property
    def sampled_evaluations(self) -> float:
        """Daily model-evaluation count for fixed samples per explained denial.

        Equation: daily denials × samples per explanation.
        """
        return self.notices_per_day * self.samples

    @property
    def sampled_over_decisions(self) -> float:
        """Attribution model evaluations per original decision, dimensionless.

        Equation: sampled evaluations / daily decisions.
        """
        return self.sampled_evaluations / self.decisions_per_day

    @property
    def exact_per_explanation(self) -> int:
        """Feature subsets evaluated per exhaustive explanation.

        Equation: each feature can be present or absent, doubling the count for each added feature.
        """
        return 2**self.features

    @property
    def exact_evaluations(self) -> float:
        """Daily exhaustive coalition-evaluation count across explained denials.

        Equation: daily denials × subsets per explanation.
        """
        return self.notices_per_day * self.exact_per_explanation


class ReviewStaffingScenario(BaseScenario):
    """People review appeals from an automated decision service.

    A longer review gives each case more attention but lowers ``cases_per_hour``. Read ``reviewers``
    for the daily work expressed in shifts. A fractional shift still needs coverage when the appeals
    arrive.

    Notes
    -----
    Equation: Review labor is ``decisions_per_day*appeal_rate*time_per_case``. Fractional shift
    equivalents divide by shift duration.

    Assumptions: Review duration is constant and every appealed case requires one review.

    Excludes: Integer staffing, breaks, peak demand, supervision overhead, and evidence that the
    declared time permits substantive review.

    References
    ----------
    Derivation: Review labor is ``decisions_per_day*appeal_rate*time_per_case``. Fractional shift
    equivalents divide by shift duration.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> scenario = Scenarios.CreditAppealReview
    >>> value = scenario.appeals_per_day
    >>> round(float(value), 3)
    1000.0
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    decisions_per_day: float
    appeal_rate: float
    time_per_case: Quantity
    shift: Quantity  # review time available per shift
    compare_cases: Optional[float] = None
    compare_time_per_case: Optional[Quantity] = None

    @property
    def appeals_per_day(self) -> float:
        """Expected daily appealed decisions from decision count times appeal fraction.

        Equation: daily decisions × appeal fraction.
        """
        return self.decisions_per_day * self.appeal_rate

    @property
    def reviewer_hours_per_day(self) -> Quantity:
        """Daily review labor in hours from appealed-case count times review duration.

        Equation: appeals per day × hours per case.
        """
        return (self.appeals_per_day * self.time_per_case).to("hour")

    @property
    def reviewers(self) -> float:
        """Fractional staffed-shift equivalents, without integer rounding or peak-load reserve.

        Equation: daily reviewer-hours / hours per shift.
        """
        return (self.reviewer_hours_per_day / self.shift).to("").magnitude

    @property
    def cases_per_hour(self) -> float:
        """Cases one reviewer processes in an hour at constant review duration.

        Equation: one hour / time per case.
        """
        return (Q_(1, "hour") / self.time_per_case).to("").magnitude

    @property
    def compare_hours(self) -> Quantity:
        """Total comparison-cohort labor hours from its count and supplied per-case duration.

        Equation: comparison cases × hours per comparison case.
        """
        return (self.compare_cases * self.compare_time_per_case).to("hour")

    @property
    def compare_cases_per_hour(self) -> float:
        """Comparison-cohort cases per reviewer-hour at its supplied duration.

        Equation: one hour / time per comparison case.
        """
        return (Q_(1, "hour") / self.compare_time_per_case).to("").magnitude
