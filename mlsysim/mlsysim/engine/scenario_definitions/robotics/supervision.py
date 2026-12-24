"""Start with ``TakeoverBudgetScenario`` to see how much time a robot can give an operator. Compare
response times, braking and command checks before adding a queue of requests. The remaining
cases follow the evidence behind a decision, from missed detections and unequal exposure to the
records kept after an event.
"""

from __future__ import annotations
import math as _math
from typing import Any, Dict, Optional, Tuple
from ....core.types import Quantity
from ..base import BaseScenario

from mlsysim.core._optional import import_scipy
from mlsysim.core._rounding import floor_count

class TakeoverBudgetScenario(BaseScenario):
    """A moving robot asks a person to take control.

    The robot keeps moving while the operator responds. Braking and position uncertainty consume
    part of the clearance. Compare response plus console transport with ``result.deadline``. If
    the robot must check the command before braking, use ``result.deadline_after_admission``
    instead. A negative ``result.time_left_after_admission`` means the command arrives too late.

    Notes
    -----
    Equation: divide spare stopping distance by approach speed. Subtract the time to admit
    the command if the robot must check it before braking.

    Assumptions: Speed holds until the stop starts.

    Excludes: A distribution of human response times.

    References
    ----------
    Derivation: ``TakeoverBudgetModel`` computes the takeover deadline in ms.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.WarehouseInLoopTakeoverAtAisleSpeed
    >>> value = case.result.deadline
    >>> print(f"{value:.3g~}")
    101 ms
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    site: Any  # EmbodiedSiteScenario
    speed: Quantity  # approach speed in m/s
    takeover: Quantity  # T_Sigma: human response + console transport
    configured_timeout: Optional[Quantity] = None  # protocol limit on operator wait (ms)
    manual_lease: Optional[Quantity] = None  # duration of manual command authority (ms)

    @property
    def result(self):
        """Time available for takeover in ms, with and without command checks.

        Equation: the takeover deadline equals spare distance after the machine stop divided by
        speed.
        """
        from ...solvers import TakeoverBudgetModel

        s = self.site
        return TakeoverBudgetModel().solve(
            self.speed,
            s.tau_delay,
            s.a_brake,
            s.d_clear,
            self.takeover,
            loc_margin=s.delta_loc,
            physical_margin=s.delta_margin,
            jerk=s.j_brake,
            tracking_bound=s.eps_track,
            dispatch_to_admission=s.t_dispatch_to_admission,
            configured_timeout=self.configured_timeout,
            tick=s.t_tick,
            manual_lease=self.manual_lease,
            chunk_lease=s.t_lease,
        )


class TakeoverCeilingLadderScenario(BaseScenario):
    """Operators respond at different speeds over the same console link.

    A slower operator needs more room even if the link is fast. Changing the operator leaves the
    machine's stopping budget intact. Each entry in ``result.rows`` shows how much time remains
    for that response.

    Notes
    -----
    Equation: each wait equals human response time plus transport time.

    Assumptions: The same machine budget is recomputed for each supplied human-response time
    plus the same transport delay.

    Excludes: A human-response distribution or a safety certification.

    References
    ----------
    Derivation: ``TakeoverBudgetModel`` computes takeover budgets by response label, with
    deadlines in ms.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.WarehouseTakeoverCeilingLadder
    >>> value = case.result.rows['mhp'].deadline
    >>> print(f"{value:.3g~}")
    101 ms
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    base: TakeoverBudgetScenario  # machine stop shared by all response cases
    transport: Quantity  # console transport delay (ms)
    responses: Dict[str, Quantity]  # key -> human response, in ladder order

    @property
    def result(self):
        """Takeover budgets by response label, with deadlines in ms.

        Equation: each wait equals human response time plus transport time.
        """
        from ...results import TakeoverLadderResult

        rows = {k: self.base.variant(takeover=(t + self.transport).to("ms")).result for k, t in self.responses.items()}
        return TakeoverLadderResult(transport=self.transport, human=dict(self.responses), rows=rows)


class BrakingBlendScenario(BaseScenario):
    """A robot eases into braking to limit how fast acceleration changes.

    A gentler ramp spends more time near cruising speed. The arm faces a related limit on how
    fast its motor can change torque. Compare ``result.blended_stop`` with the distance for
    immediate braking.

    Notes
    -----
    Equation: multiply the peak slope of the normalized quintic smoothstep by full deceleration
    and divide by the jerk limit. Integrate the ramp to get travel and exit speed, then add the
    distance needed to stop at full deceleration from that speed.

    Assumptions: The smooth ramp reaches full braking before the machine stops.

    Excludes: Motor heating and tire slip.

    References
    ----------
    Derivation: ``BrakingBlendModel`` computes the blended stopping distance in meters.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.WarehouseTakeoverBrakingBlend
    >>> value = case.result.blended_stop
    >>> print(f"{value:.3g~}")
    0.328 m
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    site: Any  # EmbodiedSiteScenario
    speed: Quantity  # approach speed in m/s
    torque_change: Optional[Quantity] = None  # joint torque step (N m)
    torque_rate_limit: Optional[Quantity] = None  # allowed torque change per second (N m/s)

    @property
    def result(self):
        """The blended stopping distance in meters.

        Equation: add travel during the smooth ramp to braking travel at full deceleration. Only
        the reserved time rounds up to whole ticks.
        """
        from ...solvers import BrakingBlendModel

        s = self.site
        return BrakingBlendModel().solve(
            self.speed,
            s.a_brake,
            s.j_brake,
            s.t_tick,
            torque_change=self.torque_change,
            torque_rate_limit=self.torque_rate_limit,
        )


class CommandAuthenticationScenario(BaseScenario):
    """A robot checks a remote command before acting on it.

    The processor spends part of the takeover window checking authenticity. A command can pass
    that check and still be too old to use. ``result.verify_time`` measures the delay for a
    signature check.

    Notes
    -----
    Equation: verification time equals verification cycles divided by clock frequency.

    Assumptions: Each check runs at the stated clock rate.

    Excludes: Interrupts and network retries.

    References
    ----------
    Derivation: ``CommandAuthenticationModel`` computes verification time in ms and travel
    during the check.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.WarehouseRemoteCommandAuthentication
    >>> value = case.result.verify_time
    >>> print(f"{value:.3g~}")
    1.8 ms
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    budget: TakeoverBudgetScenario  # stop and response limits for this command
    clock: Quantity  # verifier cycles per second
    verify_cycles: float  # cycles per signature
    mac_block_cycles: float  # cycles per message authentication code block
    mac_blocks: int  # blocks per command
    freshness_window: Quantity  # oldest accepted command age (ms)

    @property
    def result(self):
        """Verification time in ms and travel during the check.

        Equation: verification time equals verification cycles divided by clock frequency.
        """
        from ...solvers import CommandAuthenticationModel

        b = self.budget.result
        return CommandAuthenticationModel().solve(
            self.clock,
            self.verify_cycles,
            self.mac_block_cycles,
            self.mac_blocks,
            b.speed,
            b.machine.spare,
            b.deadline,
            b.deadline_after_admission,
            self.freshness_window,
        )


class DecisionChainScenario(BaseScenario):
    """An investigator needs every record behind a robot action.

    A missing record breaks the chain. Even reliable storage gives fewer complete histories as
    the chain grows. ``completeness_by_link`` gives the probability of a complete history at
    each reliability level.

    Notes
    -----
    Equation: the chance of recovering every record is the per-record probability raised to the
    number of links.

    Assumptions: Every required record must resolve, with independent identically likely
    retrieval outcomes.

    Excludes: Correlated record loss, redundancy, and time-dependent retrieval availability.

    References
    ----------
    Derivation: ``completeness_by_link`` follows from multiplication of independent
    probabilities.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> scenario = Scenarios.AdmittedCommandDecisionChain
    >>> value = scenario.completeness_by_link
    >>> type(value).__name__
    'dict'
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    links: int  # required records per decision
    link_probabilities: Tuple[float, ...]  # candidate retrieval probabilities per record

    def completeness(self, p: float) -> float:
        """Probability that all ``links`` are retrievable when each independently resolves with
        probability ``p``.

        Equation: per-link probability raised to the link count.
        """
        from ....physics.statistics import calc_conjunctive_confidence

        return calc_conjunctive_confidence([p] * self.links)

    @property
    def completeness_by_link(self) -> Dict[float, float]:
        """Map each declared per-link probability to its complete-chain probability.

        Equation: evaluate the chain probability at each supplied probability.
        """
        return {p: self.completeness(p) for p in self.link_probabilities}


class OversightTimeScenario(BaseScenario):
    """A person must intervene before a moving robot reaches a hazard.

    The robot travels while the person decides. Even a response within the travel window can
    leave too little room to brake. Use ``takeover_over_window`` to find the fraction of the
    window spent waiting.

    Notes
    -----
    Equation: divide takeover time by clear distance divided by speed.

    Assumptions: Speed is constant while the hazard window is counted, and the nested budget
    supplies its own reaction and braking assumptions.

    Excludes: A certification of human response performance, obstacle motion, and uncertainty in
    the declared clearance.

    References
    ----------
    Derivation: ``takeover_over_window`` follows from constant-speed travel through the
    available clearance.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> scenario = Scenarios.WarehouseRackEndOversightTime
    >>> value = scenario.hazard_window
    >>> str(value.units)
    's'
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    budget: Any  # TakeoverBudgetScenario

    @property
    def hazard_window(self) -> Quantity:
        """Seconds until the machine traverses the clear distance at its current constant speed.

        Equation: clear distance / speed.
        """
        return (self.budget.site.d_clear / self.budget.speed).to("s")

    @property
    def takeover_travel(self) -> Quantity:
        """Distance in meters traveled while waiting for the operator.

        Equation: speed × takeover duration.
        """
        return self.budget.result.takeover_travel.to("m")

    @property
    def takeover_over_window(self) -> float:
        """Takeover duration divided by the available hazard window, dimensionless.

        Equation: takeover duration / hazard window.
        """
        return (self.budget.takeover / self.hazard_window).to("").magnitude


class SupervisorQueueScenario(BaseScenario):
    """A fleet shares a remote assistant.

    Requests can overlap even when the assistant has time to handle the average load. Waiting
    grows rapidly as the busy fraction approaches capacity. Use ``max_machines`` to impose a
    utilization cap. The wait times in ``result`` separate queueing from service.

    Notes
    -----
    Equation: utilization ρ equals the fleet request rate times mean service time. Mean wait
    equals mean service time times ρ / (1 − ρ). A burst takes longer to clear as spare capacity
    shrinks.

    Assumptions: Machines send independent Poisson requests to one assistant. Service times are
    independent and exponentially distributed. Utilization must be positive and below capacity.

    Excludes: Shift scheduling, vacations, correlated fleet incidents, and guaranteed tail
    response times.

    References
    ----------
    Derivation: ``SupervisorQueueModel`` computes assistant utilization and wait times in
    seconds.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> scenario = Scenarios.WarehouseRemoteAssistantQueue
    >>> value = scenario.result
    >>> type(value).__name__
    'SupervisorQueueResult'
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    request_rate: Quantity  # requests per machine per operating hour
    service_time: Quantity  # mean time occupied per request (s)
    machines: int  # robots sharing the operator
    utilization_cap: Optional[float] = None  # maximum busy fraction

    @property
    def result(self):
        """Assistant utilization and wait times in seconds.

        Equation: multiply requests per machine per second by machine count and mean service
        seconds to get ρ. Mean queue wait is ρ / (1 − ρ) times mean service time.
        """
        from ...solvers import SupervisorQueueModel

        return SupervisorQueueModel().solve(self.request_rate, self.service_time, self.machines)

    @property
    def max_machines(self) -> int:
        """Largest whole fleet within the utilization cap, in machines.

        Equation: round down the utilization cap divided by the load per machine. Choose a cap
        below full utilization so the assistant can clear a backlog.
        """
        if self.utilization_cap is None:
            raise ValueError("utilization_cap is required to compute max_machines.")
        return floor_count(self.utilization_cap / (self.request_rate * self.service_time).to("").magnitude)


class DetectionShortfallScenario(BaseScenario):
    """A camera misses some people more often than others.

    To reach the same chance of detection the robot may need extra frames. Each extra frame
    costs braking distance even though the brakes work equally well. Compare each group's impact
    energy in ``result`` at the reference stopping point.

    Notes
    -----
    Equation: speed times extra frames divided by frame rate gives lost braking distance. Each
    lost meter leaves more kinetic energy at the reference stop. Multiply mass by deceleration
    and lost distance, capping that distance at the original braking travel.

    Assumptions: Each frame is an independent trial with a constant detection probability for
    each group. No group may exceed the reference probability. Braking deceleration is constant.

    Excludes: Correlated detection failures, fitted group error rates, and a physical safety
    guarantee.

    References
    ----------
    Derivation: ``DetectionShortfallModel`` computes lost distance in meters and impact energy
    in joules.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> scenario = Scenarios.WarehouseGroupDetectionShortfall
    >>> value = scenario.frame_period
    >>> str(value.units)
    'ms'
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    site: Any  # EmbodiedSiteScenario
    speed: Quantity  # approach speed in m/s
    all_miss_probability: float  # allowed probability of missing every frame
    reference: float  # reference detection probability per frame
    groups: Tuple[float, ...]  # per-frame detection probabilities by group

    @property
    def frame_period(self) -> Quantity:
        """Camera frame interval in milliseconds, reciprocal of its registered frame rate.

        Equation: reciprocal of the camera frame rate.
        """
        return (1 / self.site.machine.nav_camera.frame_rate).to("ms")

    @property
    def result(self):
        """Lost braking distance in meters and residual impact energy in joules.

        Equation: impact energy equals mass times deceleration times the smaller of lost
        distance and full braking distance.
        """
        from ...solvers import DetectionShortfallModel

        s = self.site
        return DetectionShortfallModel().solve(
            self.speed,
            self.frame_period,
            s.a_brake,
            s.machine.loaded_mass,
            self.all_miss_probability,
            self.reference,
            self.groups,
            delay=s.tau_delay,
        )


class SubgroupSampleScenario(BaseScenario):
    """A detector has the same recall in groups of unequal size.

    The smaller sample leaves more uncertainty about recall. Detecting a difference between
    rates is a separate calculation in ``per_group_needed``. Compare groups using
    ``width_ratio``, the relative uncertainty.

    Notes
    -----
    Equation: divide the smaller group's interval width by the larger group's width.

    Assumptions: People are independent Bernoulli observations. Assumed recall is converted to
    an integer success count by rounding.

    Excludes: A study-design correction for correlated people, repeated measurements, or
    multiple subgroup comparisons.

    References
    ----------
    Derivation: ``width_ratio`` follows from Clopper-Pearson binomial intervals.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> scenario = Scenarios.PedestrianGroupEvaluationSample
    >>> value = scenario.small
    >>> round(float(value), 3)
    200.0
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    total: int  # people in the evaluation
    small_share: float  # fraction in the smaller group
    recall: float  # assumed detection probability in both groups
    rate_a: float  # first recall for sample planning
    rate_b: float  # second recall for sample planning
    significance: float  # two-sided false positive probability
    power: float  # probability of detecting the planned gap
    confidence: float = 0.95  # confidence level as a fraction

    @property
    def small(self) -> int:
        """Rounded people count in the smaller subgroup, from total count times subgroup share.

        Equation: round the product of population and small-group fraction.
        """
        return round(self.total * self.small_share)

    @property
    def large(self) -> int:
        """Remaining people after subtracting the rounded smaller subgroup count.

        Equation: population minus smaller group.
        """
        return self.total - self.small

    def interval(self, n: int):
        """Clopper-Pearson recall interval for ``n`` observations and a rounded assumed success
        count.

        Equation: use Clopper-Pearson limits with successes rounded from recall times sample
        size.
        """
        from ....physics.statistics import calc_clopper_pearson_interval

        return calc_clopper_pearson_interval(round(self.recall * n), n, self.confidence)

    @property
    def small_interval(self):
        """Dimensionless exact binomial recall interval for the smaller group.

        Equation: use the smaller count as the binomial trial count.
        """
        return self.interval(self.small)

    @property
    def large_interval(self):
        """Dimensionless exact binomial recall interval for the larger group.

        Equation: use the larger count as the binomial trial count.
        """
        return self.interval(self.large)

    @property
    def width_ratio(self) -> float:
        """Small-group interval width divided by large-group width, dimensionless.

        Equation: small-group interval width / large-group interval width.
        """
        (a, b), (c, d) = self.small_interval, self.large_interval
        return (b - a) / (d - c)

    @property
    def per_group_needed(self) -> int:
        """People needed in each group to detect the proposed recall difference.

        Equation: round up the pooled two-proportion sample size for the absolute rate gap at
        the requested power and two-sided significance.
        """
        norm = import_scipy("stats").norm
        from ....physics.statistics import calc_two_proportion_sample_size

        lo, hi = sorted((self.rate_a, self.rate_b))
        return _math.ceil(
            calc_two_proportion_sample_size(
                lo, hi - lo, float(norm.ppf(1 - self.significance / 2)), float(norm.ppf(self.power)), pooled=True
            )
        )

    @property
    def share_needed(self) -> float:
        """Required per-group sample count as a fraction of the current total evaluation count.

        Equation: people needed per group / current population.
        """
        return self.per_group_needed / self.total


class ExposureConcentrationScenario(BaseScenario):
    """Some workers meet the robot more often than their coworkers.

    A site average hides how often each person encounters the machine. The group with the most
    encounters need not have the highest exposure per person. ``concentration`` expresses the
    group average relative to the site average.

    Notes
    -----
    Equation: relative exposure equals the group's share of encounters divided by its share of
    people.

    Assumptions: Population and encounter shares describe the same exposure period, with
    user_share between zero and one.

    Excludes: Severity differences among encounters and causal interpretation of group
    membership.

    References
    ----------
    Derivation: ``concentration`` follows from encounters per person in each population.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> scenario = Scenarios.WarehouseCrossingExposure
    >>> value = scenario.concentration
    >>> round(float(value), 3)
    8.0
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    encounter_share: float  # fraction of encounters involving the group
    user_share: float  # fraction of people in the group

    @property
    def concentration(self) -> float:
        """Encounter exposure per member of the selected group relative to the population mean.

        Equation: group encounter fraction / group population fraction.
        """
        return self.encounter_share / self.user_share

    @property
    def rest_ratio(self) -> float:
        """Encounter exposure per person outside the group relative to the population mean.

        Equation: remaining encounter fraction / remaining population fraction.
        """
        return (1 - self.encounter_share) / (1 - self.user_share)


class EventRetentionScenario(BaseScenario):
    """A recorder keeps clips around events instead of the whole shift.

    Longer clips preserve context at the cost of storage. Each clip counts its full duration, so
    overlapping clips can make ``kept_share`` exceed one even when the recorder misses parts of
    the shift.

    Notes
    -----
    Equation: divide event count times clip length by shift duration.

    Assumptions: Every event creates a distinct counted retention window of the same length.

    Excludes: Merging overlapping windows, encoding overhead, and daily retention capped to the
    operating day.

    References
    ----------
    Derivation: ``kept_share`` follows from the sum of the individual clip lengths.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> scenario = Scenarios.WarehouseEventTriggeredRetention
    >>> value = scenario.window
    >>> str(value.units)
    's'
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    pre_trigger: Quantity  # seconds kept before each event
    post_trigger: Quantity  # seconds kept after each event
    events_per_day: int
    operating_day: Quantity  # duration of a shift (hours)

    @property
    def window(self) -> Quantity:
        """Seconds retained around each event, adding pre-trigger and post-trigger duration.

        Equation: time before trigger plus time after trigger.
        """
        return (self.pre_trigger + self.post_trigger).to("s")

    @property
    def kept_per_day(self) -> Quantity:
        """Daily retained minutes, counting each event window independently even if windows
        overlap.

        Equation: events per day × window length.
        """
        return (self.events_per_day * self.window).to("minute")

    @property
    def kept_share(self) -> float:
        """Retained event-window time divided by operating-day duration, dimensionless.

        Equation: retained time / operating time.
        """
        return (self.kept_per_day / self.operating_day).to("").magnitude

    @property
    def reduction(self) -> float:
        """Continuous-retention duration divided by event-retention duration, requiring nonzero
        retained time.

        Equation: operating time / retained time.
        """
        return 1 / self.kept_share
