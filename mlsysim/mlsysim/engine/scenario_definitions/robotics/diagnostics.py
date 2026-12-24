"""Start with ``OnsetTrialScenario`` to compare a brake trace with its time and distance limits.
The backup supply case follows the stop through power loss. The statistical cases ask how often
a delay exceeds the spare time and how many fault injections support a coverage claim.
"""

from __future__ import annotations
from typing import Any, Dict, Optional
from ....core.types import Quantity
from ..base import BaseScenario
from .stopping import StoppingBudgetScenario


class OnsetTrialScenario(BaseScenario):
    """A braking trial starts slowing down after a recorded delay.

    Each moment before braking costs distance at the approach speed. The reference budget
    includes reserved clearance, so a late onset can still leave a positive
    ``result.distance_margin``. To find the gap to the stop line, subtract trial travel from
    actual site clearance.

    Notes
    -----
    Equation: trial travel equals approach speed times observed delay plus braking travel,
    including the jerk ramp. Subtract trial travel from the reference stop’s required distance.

    Assumptions: Braking travel stays the same as onset varies.

    Excludes: Changes to approach speed during the delay.

    References
    ----------
    Derivation: ``OnsetTrialModel`` computes onset margin in ms and distance margin in mm.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.WarehouseRenewalStopLateOnsetTrial
    >>> value = case.result.distance_margin
    >>> print(f"{value:.3g~}")
    1 mm
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    oracle: StoppingBudgetScenario  # reference stopping budget
    onset: Quantity  # observed brake delay (ms)
    lease: Optional[Quantity] = None  # the lease the trial lets expire
    probe_after_expiry: Optional[Quantity] = None  # replay delay from expiry (ms)

    @property
    def probe_at(self) -> Optional[Quantity]:
        """Replay time in ms from lease start, or None if either timing input is missing.

        Equation: lease duration plus replay offset when both are available.
        """
        if self.lease is None or self.probe_after_expiry is None:
            return None
        return (self.lease + self.probe_after_expiry).to("ms")

    @property
    def result(self):
        """Onset margin in ms and distance margin in mm.

        Equation: subtract observed onset from allowed onset and trial travel from the reference
        distance including reserves.
        """
        from ...solvers import OnsetTrialModel

        o = self.oracle.result
        return OnsetTrialModel().solve(
            self.oracle.delay,
            self.onset,
            self.oracle.speed,
            (o.braking_travel + o.jerk_ramp_travel).to("mm"),
            o.required_distance,
            o.stop_time,
        )


class RailHoldUpScenario(BaseScenario):
    """A backup supply keeps the controller alive after power fails.

    The supply must last through the controlled stop and the engagement of the holding brake.
    Reaching zero speed alone can leave the machine unprotected. ``result.flag_to_set`` gives
    the full interval the supply must cover.

    Notes
    -----
    Equation: subtract onset delay, braking time and engagement time from rail hold-up time.

    Assumptions: The stop begins at the permitted speed ceiling.

    Excludes: Changes in electrical load during braking.

    References
    ----------
    Derivation: ``RailHoldUpModel`` computes time from fault indication to brake engagement and
    spare supply time in ms.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.WarehousePermissionRailHoldUp
    >>> value = case.result.flag_to_set
    >>> print(f"{value:.3g~}")
    1.31e+03 ms
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    site: Any  # EmbodiedSiteScenario
    stop: StoppingBudgetScenario  # source of the admitted speed and braking limits

    @property
    def flag_path(self) -> Quantity:
        """Fault-to-brake-onset path in ms, tick plus bus plus brake onset.

        Equation: tick period plus bus delay and brake onset delay.
        """
        s = self.site
        return (s.t_tick + s.t_bus + s.t_brake_onset).to("ms")

    @property
    def result(self):
        """Time from fault indication to brake engagement and spare supply time in ms.

        Equation: subtract onset delay, braking time and engagement time from rail hold-up time.
        """
        from ...solvers import RailHoldUpModel

        rm = self.site.machine
        return RailHoldUpModel().solve(
            self.flag_path,
            self.stop.result.speed_ceiling,
            self.stop.a_brake,
            self.stop.jerk,
            rm.spring_brake_engage_max,
            rm.permission_rail_holdup,
        )


class ExponentialRareEventScenario(BaseScenario):
    """A random delay sometimes consumes all the spare stopping time.

    A higher threshold makes failure less likely but harder to observe by ordinary sampling.
    Changing the assumed mean can change the tail probability sharply.
    ``result.failure_probability`` gives the chance of exceeding the limit.

    Notes
    -----
    Equation: for threshold t and mean delay m, the failure probability is exp(−t/m).
    Importance sampling draws long delays more often and weights them to recover the original
    probability. Divide the weighted estimate’s relative variance per draw by the squared
    relative error target to estimate the number of draws.

    Assumptions: Delays follow an exponential distribution.

    Excludes: Correlated stalls and heavier tails.

    References
    ----------
    Derivation: ``ExponentialRareEventModel`` computes failure probability and sampling
    requirements in trials.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.WarehouseQueueDelaySpareExhaustion
    >>> value = case.result.failure_probability
    >>> print(f"{value:.3g}")
    1.77e-09
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    mean: Quantity  # mean excess delay (ms)
    elite_share: float  # upper tail fraction used to adjust sampling
    relative_error: float  # requested error relative to failure probability
    confidence: float  # confidence level as a fraction
    budget: Optional[StoppingBudgetScenario] = None  # threshold = its delay_spare
    threshold: Optional[Quantity] = None  # failure delay overriding the budget (ms)

    @property
    def failure_threshold(self) -> Quantity:
        """Delay beyond which the stop fails, in the supplied time units or ms by default.

        Equation: use the explicit threshold or the stopping budget's unused delay.
        """
        if self.threshold is not None:
            return self.threshold
        return self.budget.result.delay_spare.to("ms")

    @property
    def result(self):
        """Failure probability and sampling requirements in trials.

        Equation: for threshold t and mean delay m, the failure probability is exp(−t/m).
        """
        from ...solvers import ExponentialRareEventModel

        return ExponentialRareEventModel().solve(
            self.failure_threshold, self.mean, self.elite_share, self.relative_error, self.confidence
        )


class DiagnosticCoverageScenario(BaseScenario):
    """A diagnostic must catch enough faults to meet a failure-rate target.

    Higher incoming fault rates leave less room for misses. A pooled test can meet the target
    while providing little evidence about rare fault types. ``result.coverage`` gives the
    fraction of faults the diagnostic must catch.

    Notes
    -----
    Equation: divide the target rate by the sum of fault rates to get the allowed missed
    fraction. Its complement is required coverage c. At that coverage the probability of
    catching all n faults is c raised to n. Choose the smallest n that makes this probability at
    most one minus the requested confidence.

    Assumptions: Independent trials detect every injected fault in the demonstration.

    Excludes: Separate guarantees for each fault type.

    References
    ----------
    Derivation: ``DiagnosticCoverageModel`` computes required detection fraction and fault
    injection counts.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.WarehouseDiagnosticCoverageHundredFit
    >>> value = case.result.coverage
    >>> print(f"{value:.3g}")
    0.99
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    strata: Dict[str, float]  # fault rates by source in FIT
    target: float  # maximum residual rate in FIT
    confidence: float  # confidence level as a fraction

    @property
    def result(self):
        """Required detection fraction and fault injection counts.

        Equation: round up log(1 − confidence) / log(required coverage) for the injection count.
        """
        from ...solvers import DiagnosticCoverageModel

        return DiagnosticCoverageModel().solve(self.strata, self.target, self.confidence)
