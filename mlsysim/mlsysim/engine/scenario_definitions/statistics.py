"""How much evidence a system needs and what it costs to collect.

Start with ``FalseAlarmBudgetScenario.rejection_needed``. Each listening window gives the detector
another chance to wake up by mistake. Then use ``ZeroEventExposureScenario.exposure_needed`` to
find how much quiet recording supports the hourly target. For a detector that sleeps part of each
day, set the budget horizon to the time it actually listens.

The evaluation cases compare labelers, estimate pass rates and test competing models.
The robot and road cases turn reliability targets into runs, operator hours and miles.
Privacy and fault cases bound what a release reveals or how much an input can change.

The deployment cases compare speed, energy and accuracy across devices and model versions.
Group comparisons show whose errors an average can hide. The monitoring cases follow those
errors through detection, review and retraining, including the cost of waiting for labels.
"""

from __future__ import annotations
import math as _math
from typing import Any, Dict, List, Optional
from ...core.types import Quantity
from ...core.units import Q_
from ...hardware.types import HardwareNode
from ...models.types import Workload
from .base import BaseScenario
from .reliability import AccuracyDecayScenario
from mlsysim.core._rounding import at_most, ceil_count, exceeds


class ConfidenceRegimesScenario(BaseScenario):
    """A model reports how likely it is to succeed in different settings.

    Compare its confidence with the fraction of tasks it solves in that setting. A positive
    ``gap`` means the model sounds more certain than its results warrant. Pooling settings can
    hide gaps of opposite signs.

    Notes
    -----
    Equation: confidence gap = supplied confidence - supplied success for the named regime.

    Assumptions: Each tuple contains a regime name and compatible probability-scale values.

    Excludes: Estimating calibration from samples or interpreting confidence as a safety
    guarantee.

    References
    ----------
    Derivation: Compare the two fractions within a setting before averaging across settings.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.ProposerConfidenceRegimes
    >>> round(float(case.gap('In distribution')), 3)
    0.02
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    regimes: List[Any]  # (regime, confidence, success)

    def gap(self, regime: str) -> float:
        """Excess confidence as a fraction, with KeyError for an unknown setting.

        Equation: confidence - success fraction in the first matching row.
        """
        for name, conf, success in self.regimes:
            if name == regime:
                return conf - success
        raise KeyError(regime)

    def row(self, regime: str):
        """Setting name, confidence and success fraction in the stored order.

        Equation: Choose the first row with this name or raise KeyError.
        """
        for r in self.regimes:
            if r[0] == regime:
                return r
        raise KeyError(regime)


class FalseAlarmBudgetScenario(BaseScenario):
    """A keyword detector listens for a wake word throughout the day.

    Every quiet window gives the detector another chance to wake the device. Shorter windows
    give it more chances in the same listening time. Read ``rejection_needed`` for the fraction
    of quiet windows it must ignore to stay within budget.

    Notes
    -----
    Equation: expected alarms = listening windows × false-positive probability and allowable
    probability = budget / windows.

    Assumptions: Listening windows tile the active listening duration. The calculation controls
    expected counts, not a probability of no alarms.

    Excludes: Temporal dependence in alarm episodes, deduplication, and uncertainty in the
    supplied rejection rate.

    References
    ----------
    Derivation: Add the chance of a false wake over all quiet windows, then solve for the
    allowable chance per window.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.KeywordSpotterFalseWakes
    >>> round(float(case.listening_time.to('h').magnitude), 3)
    720.0
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    window: Quantity  # duration of a detection window
    listening_per_day: Quantity  # active duration on each day
    horizon: Quantity  # time covered by the event budget
    budget: float  # allowed expected events per horizon
    rejection_levels: List[float] = []  # fractions of quiet windows rejected

    @property
    def listening_time(self) -> Quantity:
        """Hours the detector spends listening over the whole period.

        Equation: days in the horizon × hours of listening per day.
        """
        return (self.horizon.to("day").magnitude * self.listening_per_day).to("hour")

    @property
    def windows(self) -> float:
        """Number of listening windows, including any fractional window.

        Equation: listening time / window length, including partial windows.
        """
        return (self.listening_time / self.window).to("").magnitude

    @property
    def target_false_positive_rate(self) -> float:
        """Largest probability of a false wake per quiet window within budget.

        Equation: allowed alarms / windows.
        """
        return self.budget / self.windows

    @property
    def rejection_needed(self) -> float:
        """Fraction of quiet windows the detector must ignore.

        Equation: 1 - allowed false alarm probability.
        """
        return 1 - self.target_false_positive_rate

    def false_alarms(self, rejection: float) -> float:
        """Expected false wakes over the listening period at this rejection rate.

        Equation: windows × (1 - rejection fraction).
        """
        return self.windows * (1 - rejection)

    def false_alarms_at_rate(self, rate: Quantity) -> float:
        """Expected false wakes at a given rate per unit of listening time.

        Equation: alarms per hour × listening hours.
        """
        return (rate * self.listening_time).to("").magnitude


class ZeroEventExposureScenario(BaseScenario):
    """A recorder runs for a long time without catching a single false alarm.

    A quiet recording still leaves room for rare alarms. The tighter the allowed rate, the
    longer ``exposure_needed`` becomes. Recording at higher resolution raises storage costs
    without adding evidence about the rate.

    Notes
    -----
    Equation: zero-event bound = -log(1-confidence) and required exposure = bound / target event
    rate.

    Assumptions: Events follow a constant-rate Poisson process and confidence lies between zero
    and one.

    Excludes: Nonstationary hazards, correlated events, and a guarantee of zero failures after
    testing.

    References
    ----------
    Derivation: Set the Poisson probability of an empty recording equal to the remaining tail
    probability.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.KeywordSpotterFalseWakeEvidence
    >>> round(float(case.target_rate.to('1/h').magnitude), 3)
    0.001
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    budget: float  # allowed expected events per horizon
    horizon: Quantity  # time covered by the event budget
    confidence: float
    sample_rate: Quantity  # samples per second
    sample_width: Quantity  # data stored per sample

    @property
    def target_rate(self) -> Quantity:
        """Allowed event rate in inverse hours, budget divided by horizon.

        Equation: event budget / hours in the horizon.
        """
        return (self.budget / self.horizon).to("1/hour")

    @property
    def events_bound(self) -> float:
        """Upper bound on the expected event count after observing no events.

        Equation: -ln(1 - confidence).
        """
        import math

        return -math.log(1 - self.confidence)

    @property
    def exposure_needed(self) -> Quantity:
        """Hours of observation without events needed to support the rate limit.

        Equation: expected count bound / target rate.
        """
        from ...physics import calc_empirical_testing_exposure

        return calc_empirical_testing_exposure(self.target_rate, self.confidence).to("hour")

    @property
    def horizons_needed(self) -> float:
        """Number of budget periods the recording must span.

        Equation: required hours / hours per horizon.
        """
        return (self.exposure_needed / self.horizon).to("").magnitude

    @property
    def recording_size(self) -> Quantity:
        """Raw recorded bytes during the required exposure, at the supplied sample rate and width.

        Equation: required seconds × samples per second × bytes per sample.
        """
        return (self.exposure_needed * self.sample_rate * self.sample_width).to("byte")


class AnnotatorAgreementScenario(BaseScenario):
    """Two people label the same items, and one label may dominate.

    Even people who ignore the item often agree when they favor the same label. Cohen's
    ``kappa`` removes that chance agreement. Independent guesses can yield high agreement and
    zero kappa.

    Notes
    -----
    Equation: chance agreement = sum(class share squared) and kappa = (agreement - chance) / (1
    - chance).

    Assumptions: For each label, the two raters use it on the same fraction of items. Observed
    agreement is supplied unless the independent-raters case is selected.

    Excludes: Estimating reliability intervals, annotator-specific marginals, and task
    correctness.

    References
    ----------
    Derivation: For each label, multiply the raters' chances of choosing it independently. Sum
    over labels and scale excess agreement by the room left above chance.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.BinaryLabelChanceAgreement
    >>> round(float(case.chance_agreement), 3)
    0.82
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    class_shares: List[float]
    observed_agreement: Optional[float] = None
    # Optional: raters who label independently of the item,
    # so their observed agreement is the chance agreement and kappa is zero.
    independent_raters: bool = False

    @property
    def chance_agreement(self) -> float:
        """Probability that independent guesses give the same label.

        Equation: sum of squared class shares.
        """
        from ...physics import calc_chance_agreement

        return calc_chance_agreement(self.class_shares)

    @property
    def agreement(self) -> float:
        """Fraction of items on which the raters agree.

        Equation: Use chance agreement for independent guesses and observed agreement otherwise.
        """
        return self.chance_agreement if self.independent_raters else self.observed_agreement

    @property
    def kappa(self) -> float:
        """Fraction of possible agreement above chance that the raters achieve.

        Equation: (agreement - chance) / (1 - chance).
        """
        from ...physics import calc_cohens_kappa

        return calc_cohens_kappa(self.agreement, self.chance_agreement)


class AgreementDriftScenario(BaseScenario):
    """A labeling team repeats an agreement check after some time.

    The team compares chance-corrected agreement on the two occasions. A positive ``drop`` means
    agreement fell. The elapsed time does not change the difference.

    Notes
    -----
    Equation: kappa drop = baseline kappa - later kappa.

    Assumptions: The two kappa values concern comparable tasks and label definitions.

    Excludes: A fitted temporal decay rate or attribution of the change to a particular cause.

    References
    ----------
    Derivation: Subtract the later score on the same scale so that deterioration has a positive
    sign.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.WakeWordLabelQualityDrift
    >>> round(float(case.drop), 3)
    0.13
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    baseline_kappa: float
    later_kappa: float
    elapsed: Quantity  # time between agreement checks

    @property
    def drop(self) -> float:
        """Decrease in chance-corrected agreement, in kappa units.

        Equation: baseline kappa - later kappa.
        """
        return self.baseline_kappa - self.later_kappa


class KsDriftScenario(BaseScenario):
    """A monitor compares a new batch of readings with a reference batch.

    The Kolmogorov-Smirnov statistic measures the widest gap between cumulative fractions.
    Larger batches shrink the gap needed for ``flags`` to signal a change. A release policy can
    still require a larger gap before anyone acts.

    Notes
    -----
    Equation: critical statistic = coefficient × sqrt((n_reference + n_current) / (n_reference ×
    n_current)).

    Assumptions: The supplied coefficient matches the intended test level and the standard
    two-sample K-S assumptions. Policy gate is distinct from significance.

    Excludes: A p-value, repeated-testing correction, and proof that distribution drift reduces
    model quality.

    References
    ----------
    Derivation: Independent samples contribute reciprocal sample sizes to the squared scale of
    the threshold.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.LoudnessDriftKs1000
    >>> round(float(case.scale), 3)
    0.045
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    coefficient: float  # Ops.Monitoring.KsTestCoefficient at the 0.05 level
    n_reference: int  # reference observations
    n_current: int  # recent observations
    observed_statistic: Optional[float] = None  # largest cumulative probability gap
    # Optional: the significance level the coefficient is
    # for, when it is not the registry's 0.05 (calc_ks_coefficient(level)).
    significance: Optional[float] = None
    # Optional: the K-S statistic above which a release
    # policy acts, compared with the critical value at this sample size.
    alert_gate: Optional[float] = None

    @property
    def gate_over_critical(self) -> float:
        """Policy threshold as a multiple of the statistical threshold.

        Equation: policy threshold / critical value.
        """
        return self.alert_gate / self.critical_value

    @property
    def scale(self) -> float:
        """Two-sample size factor in the K-S threshold, excluding the confidence coefficient.

        Equation: sqrt(1/reference count + 1/current count).
        """
        return self.critical_value / self.coefficient

    @property
    def critical_value(self) -> float:
        """Largest cumulative probability gap the test lets pass.

        Equation: coefficient × sample size scale.
        """
        from ...physics import calc_ks_critical_value

        return calc_ks_critical_value(self.coefficient, self.n_reference, self.n_current)

    @property
    def flags(self) -> bool:
        """Whether the observed gap crosses the statistical threshold.

        Equation: Flag when the observed gap exceeds the critical value beyond rounding
        tolerance.
        """
        return exceeds(self.observed_statistic, self.critical_value)

    def flags_statistic(self, statistic: float) -> bool:
        """Whether a proposed gap crosses the statistical threshold.

        Equation: Apply the same strict threshold to the proposed gap.
        """
        return exceeds(statistic, self.critical_value)


class BinShareShiftScenario(BaseScenario):
    """Traffic moves between bins of a feature histogram.

    A shift of the same size matters more in a sparsely populated bin. The population stability
    index ``psi`` adds contributions from all bins. Gains and losses both increase the index, so
    they cannot cancel.

    Notes
    -----
    Equation: Sum (current share - baseline share) × ln(current share / baseline share) across
    bins after flooring tiny shares.

    Assumptions: Bins line up across samples. Individual terms need positive shares. Only the
    total applies a positive floor.

    Excludes: Causal drift diagnosis, uncertainty intervals, and a universal PSI alert
    threshold.

    References
    ----------
    Derivation: The difference and log ratio change sign together when the two shares trade
    places.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.FraudCountryPsi
    >>> round(float(case.psi), 3)
    0.065
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    baseline_shares: List[float]
    current_shares: List[float]
    bins: Optional[List[str]] = None  # bin names, aligned with the shares

    def term(self, name: str) -> float:
        """Dimensionless PSI contribution for the named bin, selected from ``terms``.

        Equation: Compute all bin contributions and select the named one. Every share in both
        histograms must be positive, even outside the selected bin.
        """
        return self.terms[self.bins.index(name)]

    def shares(self, name: str):
        """Pair of baseline and current fractions for the named bin.

        Equation: Look up both shares at the same bin position.
        """
        i = self.bins.index(name)
        return self.baseline_shares[i], self.current_shares[i]

    @property
    def terms(self) -> List[float]:
        """Per-bin PSI contributions, each current-minus-baseline share times log of their ratio.

        Equation: For each bin with old share b and new share c, use (c - b) ln(c/b).
        """
        import math

        return [(c - b) * math.log(c / b) for b, c in zip(self.baseline_shares, self.current_shares)]

    @property
    def psi(self) -> float:
        """Total population stability index across bins, dimensionless.

        Equation: Sum the bin contributions after flooring tiny shares to keep the logarithm
        finite.
        """
        from ...physics import calc_population_stability_index

        return calc_population_stability_index(self.baseline_shares, self.current_shares)

    def ratio(self, i: int) -> float:
        """Current share divided by baseline share for indexed bin ``i``.

        Equation: current share / baseline share in the selected bin.
        """
        return self.current_shares[i] / self.baseline_shares[i]


class TwoProportionTestScenario(BaseScenario):
    """An experiment splits traffic evenly between two versions of a service.

    A small improvement is hard to distinguish from random variation in the success rate. Read
    ``per_variant`` for the users each version needs. The required count grows with the inverse
    square of the improvement.

    Notes
    -----
    Equation: For baseline rate p, users per arm = 2p(1 - p) × (z_alpha + z_beta)² / lift².

    Assumptions: Each user supplies one independent binary outcome. Supply a nonzero absolute
    change in probability as ``lift`` and the normal quantiles as ``z_alpha`` and ``z_beta``.
    Changing ``confidence``, ``power`` or ``relative_lift`` alone leaves the count unchanged.

    Excludes: Sequential peeking, correlated samples, and multiplicity correction.
    ``familywise_error`` assumes independent tests.

    References
    ----------
    Derivation: Independent arms contribute equal variance under the baseline approximation.
    Solve for the count that separates the rates by the required standard errors.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> s = Scenarios.CtrLiftExperiment
    >>> s.total == 2*s.per_variant
    True
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    baseline_rate: float
    lift: float  # absolute change in success probability
    z_alpha: float
    z_beta: float
    daily_requests: Optional[Quantity] = None  # eligible requests per unit time
    significance: float = 0.05
    family_size: int = 20  # number of simultaneous tests
    # Optional: the confidence and power the quantiles come
    # from, the lift as a share of the baseline, and the users per arm that
    # traffic actually allows (for the detectable lift).
    confidence: Optional[float] = None
    power: Optional[float] = None
    relative_lift: Optional[float] = None
    available_per_variant: Optional[float] = None

    @property
    def z_sum_squared(self) -> float:
        """Squared sum of the supplied normal quantiles for significance and power.

        Equation: (z_alpha + z_beta)².
        """
        return (self.z_alpha + self.z_beta) ** 2

    @property
    def two_variance(self) -> float:
        """Sum of two Bernoulli variances at the common planning baseline.

        Equation: 2p(1 - p) for baseline rate p.
        """
        return 2 * self.baseline_rate * (1 - self.baseline_rate)

    @property
    def lift_squared(self) -> float:
        """Squared absolute probability difference used for sample planning.

        Equation: absolute rate difference squared.
        """
        return self.lift**2

    @property
    def per_variant(self) -> float:
        """Users needed per version before rounding.

        Equation: twice the baseline variance × squared quantile sum / squared lift.
        """
        from ...physics.statistics import calc_two_proportion_sample_size

        return calc_two_proportion_sample_size(self.baseline_rate, self.lift, self.z_alpha, self.z_beta)

    @property
    def total(self) -> float:
        """Users needed across both versions before rounding.

        Equation: twice the per-arm count.
        """
        return 2 * self.per_variant

    @property
    def target_rate(self) -> float:
        """Alternative response probability formed by adding absolute lift to baseline.

        Equation: baseline rate + absolute lift.
        """
        return self.baseline_rate + self.lift

    def detectable_lift(self, n_per_variant=None) -> float:
        """Smallest absolute rate increase detectable with the available users per arm.

        Equation: For n users per arm, multiply the quantile sum by sqrt(2p(1 - p)/n).
        """
        from ...physics.statistics import calc_two_proportion_detectable_lift

        n = self.available_per_variant if n_per_variant is None else n_per_variant
        return calc_two_proportion_detectable_lift(self.baseline_rate, n, self.z_alpha, self.z_beta)

    @property
    def collection_time(self) -> Quantity:
        """Hours to collect enough traffic for both versions.

        Equation: total users / arrival rate of distinct eligible users. Counting repeat requests
        as new users understates the wait.
        """
        return (self.total / self.daily_requests).to("hour")

    @property
    def familywise_error(self) -> float:
        """Chance of a false rejection when every null hypothesis holds.

        Equation: 1 - (1 - significance)^number of independent tests.
        """
        from ...physics.agents import calc_independent_success

        return calc_independent_success(self.significance, self.family_size)


class MonitorFleetAlertScenario(BaseScenario):
    """A team checks many metrics on every deployed model.

    Each check can raise a false alarm even when the service is healthy. The expected count in
    ``daily_false_alerts`` grows with both fleet size and check frequency. Combining duplicate
    alerts reduces pages without changing the tests.

    Notes
    -----
    Equation: Expected false alarms per day = models × metrics per model × checks per day ×
    error probability.

    Assumptions: Per-check error probability is stable. Set dedup_share explicitly before
    requesting remaining_after_dedup. It is an assumed reduction fraction.

    Excludes: Temporal dependence for the any-alert calculation, incident precision, and learned
    deduplication behavior.

    References
    ----------
    Derivation: Add each check's alarm probability for the mean count. For independent checks,
    multiply the chances of silence to find the chance of no alarms.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> s = Scenarios.ThreeSigmaModelFleetAlerts
    >>> s = s.variant(dedup_share=0.5)
    >>> s.remaining_after_dedup <= s.daily_false_alerts
    True
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    models: int
    metrics_per_model: int
    check_interval: Quantity  # time between consecutive checks
    false_positive_rate: float  # probability per check
    dedup_share: Optional[float] = None  # fraction of alerts merged away

    @property
    def monitors(self) -> int:
        """Count of monitored model-metric pairs.

        Equation: models × metrics per model.
        """
        return self.models * self.metrics_per_model

    @property
    def checks_per_day(self) -> float:
        """Dimensionless number of checks per monitor in one day.

        Equation: one day / check interval.
        """
        return (Q_(1, "day") / self.check_interval).to("").magnitude

    @property
    def daily_false_alerts(self) -> float:
        """Expected false alarms per day before combining duplicates.

        Equation: monitors × checks per day × false alarm probability.
        """
        return self.monitors * self.checks_per_day * self.false_positive_rate

    @property
    def remaining_after_dedup(self) -> float:
        """Expected false alarms per day after combining duplicates.

        Equation: daily false alarms × (1 - fraction removed).
        """
        return self.daily_false_alerts * (1 - self.dedup_share)

    def any_false_alert(self, checks: int) -> float:
        """Probability of at least one false alarm across independent checks.

        Equation: 1 - (1 - false alarm probability)^checks.
        """
        from ...physics.agents import calc_independent_success

        return calc_independent_success(self.false_positive_rate, checks)


class LaplaceMeanReleaseScenario(BaseScenario):
    """A team publishes a group average while protecting each person's contribution.

    The release adds Laplace noise to the sum and then divides by the group size. A smaller
    privacy budget adds more noise. The same noise produces a larger ``mean_error`` for a small
    group.

    Notes
    -----
    Equation: Expected absolute error of the mean = value range / (epsilon × group size).

    Assumptions: A public fixed-size roster, bounded values, replace-one adjacency, and positive
    epsilon.

    Excludes: Membership privacy of the roster and composition across repeated releases.

    References
    ----------
    Derivation: Replacing a minimum value by a maximum moves the sum by the full range.
    Averaging divides that change by roster size.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> scenario = Scenarios.SalaryMeanLaplaceRelease
    >>> round(float(scenario.sensitivity.magnitude), 4)
    200000.0
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    value_range: Quantity  # maximum minus minimum allowed contribution
    epsilon: float  # privacy budget for one release
    group_size: int
    small_group_size: Optional[int] = None

    @property
    def sensitivity(self) -> Quantity:
        """Replace-one sensitivity of the sum, in the same units as the permitted value range.

        Equation: largest allowed value - smallest allowed value.
        """
        return self.value_range

    @property
    def noise_scale(self) -> Quantity:
        """Scale of the noise added to the sum, in the original value units.

        Equation: sensitivity / epsilon.
        """
        from ...physics.privacy import calc_laplace_scale

        return calc_laplace_scale(self.sensitivity, self.epsilon)

    def mean_error(self, group_size=None) -> Quantity:
        """Expected absolute error in the group mean, in original value units.

        Equation: noise scale / chosen group size.
        """
        n = self.group_size if group_size is None else group_size
        return self.noise_scale / n

    @property
    def small_group_error(self) -> Quantity:
        """Expected absolute error in the comparison mean, in the original units.

        Equation: Divide the noise scale by ``small_group_size``. If omitted, the main group size
        applies.
        """
        return self.mean_error(self.small_group_size)


class MembershipAuditScenario(BaseScenario):
    """An attacker guesses whether a record belongs to a private data set.

    Catching more members usually means more false alarms on nonmembers. At each false alarm
    rate, ``ceiling`` bounds the fraction of members a test can catch under pure differential
    privacy. The bound also constrains how often the test can miss members.

    Notes
    -----
    Equation: For false alarm rate f, take the smaller of exp(epsilon) f and 1 - exp(-epsilon)
    (1 - f).

    Assumptions: False-positive rates lie in [0,1] and the audit curve is constructed by the
    supplied shape parameter.

    Excludes: Empirical attack calibration and approximate-DP delta accounting.

    References
    ----------
    Derivation: Apply the privacy inequality to positive decisions and its reverse to negative
    decisions. Both limits must hold.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> scenario = Scenarios.MembershipAuditAtEpsilonOne
    >>> round(scenario.ceiling(0.1), 4)
    0.2718
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    epsilon: float  # privacy budget for one release
    audit_shape: float  # coefficient of the illustrative attack curve

    def ceiling(self, fpr) -> float:
        """Largest true positive rate that pure differential privacy permits.

        Equation: For false alarm rate f, use min(exp(epsilon) f, 1 - exp(-epsilon) (1 - f)).
        """
        from ...physics.privacy import calc_membership_tpr_ceiling

        return calc_membership_tpr_ceiling(fpr, self.epsilon)

    def audit(self, fpr) -> float:
        """Illustrative true positive rate at the chosen false positive rate.

        Equation: For false alarm rate f and shape a, use f + a f(1 - f).
        """
        return fpr + self.audit_shape * fpr * (1 - fpr)


class MeanShiftTestScenario(BaseScenario):
    """A monitor sees a change in the average value of a feature.

    The same shift is easier to detect in a larger batch because its average varies less. The
    ``p_value`` tells how often a shift at least this large in either direction would occur if
    the reference mean still held.

    Notes
    -----
    Equation: The standardized mean shift is the mean difference divided by the standard error.

    Assumptions: Samples are independent, and the reference mean and positive standard deviation
    are known. The test treats the batch mean as normal under the reference distribution. For rare
    binary events, small batches can give misleading tail probabilities.

    Excludes: Uncertainty in the reference mean and multiple-testing correction.

    References
    ----------
    Derivation: Averaging independent samples divides the variance by the sample count. Taking
    its square root gives the scale of ordinary variation.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> scenario = Scenarios.FeatureMeanShiftTest
    >>> round(float(scenario.mean_shift), 4)
    0.05
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    reference_mean: float
    observed_mean: float
    feature_sd: float  # standard deviation in feature units
    n_samples: int
    significance_bound: Optional[float] = None  # the bound prose compares the p-value with

    @property
    def mean_shift(self) -> float:
        """Observed-minus-reference feature mean, in the feature's numerical units.

        Equation: observed mean - reference mean.
        """
        return self.observed_mean - self.reference_mean

    @property
    def standard_error(self) -> float:
        """Typical sampling variation of the average, in feature units.

        Equation: feature standard deviation / sqrt(sample count).
        """
        from ...physics import calc_standard_error

        return calc_standard_error(self.feature_sd, self.n_samples)

    @property
    def z_score(self) -> float:
        """Signed distance from the reference mean in standard errors.

        Equation: mean shift / standard error.
        """
        return self.mean_shift / self.standard_error

    @property
    def p_value(self) -> float:
        """Two-sided standard-normal tail probability at the absolute observed z-score.

        Equation: Double the standard normal upper tail beyond the absolute z score.
        """
        return _math.erfc(abs(self.z_score) / _math.sqrt(2))


class GaussianDriftScenario(BaseScenario):
    """A feature changes its average, its spread, or both.

    Fit a bell curve to each batch and read ``kl`` for the discrepancy in nats. A narrower
    current curve penalizes values away from its center more heavily. Swapping the batches can
    change the answer.

    Notes
    -----
    Equation: For reference spread s and current spread t, KL = ln(t/s) + (s² + mean
    shift²)/(2t²) - 1/2.

    Assumptions: Both feature distributions are Gaussian fits with positive standard deviations.

    Excludes: Proof of concept drift, non-Gaussian tails, and calibration of the supplied
    trigger.

    References
    ----------
    Derivation: Average the log density ratio under the reference curve. Squared distance from
    the current mean averages to reference variance plus squared mean shift.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> scenario = Scenarios.FraudAmountDrift
    >>> round(float(scenario.kl_terms[0]), 4)
    0.1671
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    reference_mean: float
    reference_sd: float
    current_mean: float
    current_sd: float
    kl_trigger: Optional[float] = None  # the service's investigate threshold on KL

    @property
    def triggers(self) -> bool:
        """Whether the reference-to-current Gaussian KL divergence reaches the supplied trigger.

        Equation: Investigate when KL reaches or exceeds the threshold within rounding
        tolerance.
        """
        return at_most(self.kl_trigger, self.kl)

    @property
    def kl_terms(self):
        """Log ratio in nats and the two terms of the ratio in squared feature units.

        Equation: For reference and current spreads s and t, return ln(t/s), s² + (mean shift)²
        and 2t².
        """
        from ...physics import calc_gaussian_kl_terms

        return calc_gaussian_kl_terms(self.reference_mean, self.reference_sd, self.current_mean, self.current_sd)

    @property
    def kl_log_term(self) -> float:
        """Dimensionless log-scale-ratio contribution to the Gaussian KL decomposition.

        Equation: ln(current standard deviation / reference standard deviation).
        """
        return self.kl_terms[0]

    @property
    def kl_ratio_term(self) -> float:
        """Mean squared distance from the current mean in units of twice the current variance.

        Equation: (reference variance + squared mean shift) / (2 × current variance).
        """
        _, num, den = self.kl_terms
        return num / den

    @property
    def kl(self) -> float:
        """Divergence from the reference distribution to the current one, in nats.

        Equation: log term + ratio term - 1/2.
        """
        from ...physics import calc_gaussian_kl

        return calc_gaussian_kl(self.reference_mean, self.reference_sd, self.current_mean, self.current_sd)


class CertifiedRadiusScenario(BaseScenario):
    """An image classifier must tolerate a small change in every pixel channel.

    Gaussian smoothing certifies changes within a ball around the image. A separate limit on
    each channel describes a box. Read ``covers_box`` to see whether even the farthest corner
    fits, since small changes across many channels add up.

    Notes
    -----
    Equation: The ball covers the box when noise spread times the normal quantile is at least
    the channel limit times the square root of the coordinate count.

    Assumptions: Under independent Gaussian noise, the lower bound on the winning class
    probability must exceed half and be less than one. The other classes combined then have less
    than half the probability. The normal quantile gives the shift in standard deviations that
    would erase this majority in the worst case.

    Excludes: Estimating that probability from samples or certifying a different noise
    distribution.

    References
    ----------
    Derivation: Sum the squared channel limits and take the square root to get the greatest
    distance allowed by the box.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> scenario = Scenarios.SmoothingRadiusCifar10
    >>> round(float(scenario.radius), 4)
    1.5451
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    noise_sd: float  # Gaussian spread in normalized input units
    top_class_probability: float
    linf_levels: int  # per-channel change in pixel levels
    pixel_levels: int  # pixel values an 8-bit channel takes
    coordinates: int  # width * height * channels

    @property
    def radius(self) -> float:
        """Certified distance from the image in normalized input units.

        Equation: noise standard deviation × normal quantile of the top class probability.
        """
        from ...physics import calc_smoothing_radius

        return calc_smoothing_radius(self.noise_sd, self.top_class_probability)

    @property
    def quantile(self) -> float:
        """Distance to the top class probability quantile in standard deviations.

        Equation: radius / noise standard deviation.
        """
        return self.radius / self.noise_sd

    @property
    def linf_budget(self) -> float:
        """Per-coordinate normalized perturbation budget from integer intensity levels.

        Equation: allowed level change / (pixel levels - 1).
        """
        return self.linf_levels / (self.pixel_levels - 1)

    @property
    def box_corner_l2(self) -> float:
        """Distance to the farthest allowed corner in normalized input units.

        Equation: per-coordinate limit × sqrt(coordinate count).
        """
        from ...physics import calc_linf_corner_l2

        return calc_linf_corner_l2(self.linf_budget, self.coordinates)

    @property
    def covers_box(self) -> bool:
        """Whether the smoothing radius contains the entire L-infinity perturbation box.

        Equation: The corner distance must be at most the radius within rounding tolerance.
        """
        return at_most(self.box_corner_l2, self.radius)


class FloatBitFlipScenario(BaseScenario):
    """One bit changes in a stored floating-point number.

    A change near the end of the fraction may barely move the value. A change in the exponent
    can move it by many powers of two. Compare ``corrupted`` with ``stored`` to see which
    happened.

    Notes
    -----
    Equation: Exclusive OR with a mask that selects one bit changes only that bit. Decode both
    words as binary32.

    Assumptions: The stored representation is IEEE binary32. The ratio summary requires positive
    finite values.

    Excludes: Fault likelihood, ECC behavior, and propagation through a network.

    References
    ----------
    Derivation: Round before flipping so the comparison isolates the effect of changing the
    stored bit.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> scenario = Scenarios.Fp32WeightExponentFlip
    >>> round(float(scenario.stored), 4)
    0.042
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    value: float
    flipped_bit: int  # bit position in the stored word
    exponent_bits: int  # core.units.FLOAT_FORMAT_BITS["fp32"]
    fraction_bits: int

    @property
    def _pair(self):
        from ...physics import calc_float32_bit_flip

        return calc_float32_bit_flip(self.value, self.flipped_bit)

    @property
    def stored(self) -> float:
        """Original value rounded to IEEE binary32 before the selected bit is flipped.

        Equation: Round the input to the nearest representable binary32 value.
        """
        return self._pair[0]

    @property
    def corrupted(self) -> float:
        """Value decoded from the binary32 word after the selected bit flip.

        Equation: Toggle the selected bit and decode the resulting binary32 word.
        """
        return self._pair[1]

    @property
    def scale_log2(self) -> int:
        """Rounded change in powers of two for a positive finite ratio.

        Equation: Round log₂(corrupted value / stored value) to the nearest integer.
        """
        import math

        return round(math.log2(self.corrupted / self.stored))

    @property
    def word_bits(self) -> int:
        """Total sign, exponent, and fraction bit count of the representation.

        Equation: one sign bit + exponent bits + fraction bits.
        """
        return 1 + self.exponent_bits + self.fraction_bits


class ClosedLoopCampaignScenario(BaseScenario):
    """A robot repeats a task while operators reset the equipment between runs.

    A perfect run record still leaves uncertainty about rare failures. Use ``target_runs`` for
    the evidence needed in one setting and ``joint_runs`` when the claim must hold across
    settings. Resets consume operator time without adding trials.

    Notes
    -----
    Equation: After n successes in n trials, the one-sided lower success bound is (1 -
    confidence) raised to the power 1/n.

    Assumptions: Independent identically distributed trials of a frozen policy in a fixed
    evaluation cell. Planned confidence is one-sided.

    Excludes: Distribution shift, adaptive test reuse, dependence between trials, and safety
    certification.

    References
    ----------
    Derivation: Set the probability of a perfect record at the proposed success rate equal to
    the confidence tail.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> scenario = Scenarios.LatchEvaluationCampaign
    >>> round(float(scenario.alpha), 4)
    0.05
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    site: Any  # EmbodiedSiteScenario (latch limits and approach speed)
    table: Any  # ScenarioTableCoverageScenario (the cells the campaign samples)
    standoff: Quantity  # distance from the target
    run: Quantity  # active duration of one attempt
    reset: Quantity  # time to prepare the next attempt
    jam_reset: Quantity  # time to reset after a jam
    operators: int
    shift: Quantity  # working time per operator shift
    clean_runs: int  # trial count before accounting for any recorded failures
    confidence: float
    target_rate: float  # failure rate the campaign argues toward
    estimate_target_rate: float  # failure rate of the trial-budget estimate
    weak_policy_one_in: int
    recorded_failures: int
    joint_cells: int  # settings covered by the simultaneous claim
    looks: int  # independent checks for a false positive
    omissions: int  # unclosed departures in the policy manifest's omission log
    fallacy_runs: int

    @property
    def alpha(self) -> float:
        """One-sided confidence tail probability, equal to one minus confidence.

        Equation: 1 - confidence.
        """
        return 1.0 - self.confidence

    @property
    def ln_inv_alpha(self) -> float:
        """Dimensionless negative logarithm of the confidence tail probability.

        Equation: -ln(alpha).
        """
        return -_math.log(self.alpha)

    def lower_bound_at(self, trials: int, confidence: Optional[float] = None) -> float:
        """Lower confidence limit on success probability after a perfect run record.

        Equation: Raise the chosen tail probability to the power 1/trials.
        """
        from ...physics.robotics.assurance import calc_clopper_pearson_zero_failure_bound

        return calc_clopper_pearson_zero_failure_bound(trials, self.confidence if confidence is None else confidence)

    def runs_for(self, target: float, confidence: Optional[float] = None) -> int:
        """Number of consecutive successes needed to support the target probability.

        Equation: Round ln(1 - confidence) / ln(target success probability) up.
        """
        from ...physics.robotics.assurance import calc_zero_failure_sample_size

        return calc_zero_failure_sample_size(target, self.confidence if confidence is None else confidence)

    @property
    def lower_bound(self) -> float:
        """Exact success-probability lower bound after the failure-free run count.

        Equation: alpha raised to the reciprocal of the number of successful runs.
        """
        return self.lower_bound_at(self.clean_runs)

    @property
    def failure_upper(self) -> float:
        """Upper confidence limit on the probability of failure per trial.

        Equation: 1 - lower success bound.
        """
        return 1.0 - self.lower_bound

    @property
    def rule_of_three(self) -> float:
        """Approximate one-sided 95% upper limit on failure probability after no failures.

        Equation: 3 / successful runs. For many runs, the exact limit approaches -ln(1 -
        confidence) divided by the run count. At 95% confidence the numerator rounds to 3. Use
        ``failure_upper`` for the configured confidence.
        """
        from ...physics.robotics.assurance import calc_rule_of_three_bound

        return calc_rule_of_three_bound(self.clean_runs)

    @property
    def target(self) -> float:
        """Success-probability target complementary to the specified target failure rate.

        Equation: 1 - target failure probability.
        """
        return 1.0 - self.target_rate

    @property
    def nine_targets(self) -> List[float]:
        """Success probabilities with successive decimal nines up to the target rate's order.

        Equation: Use success targets 1 - 10^(-k) for positive integers k through rounded
        -log₁₀(target failure rate).
        """
        nines = round(-_math.log10(self.target_rate))
        return [1.0 - 10.0**-k for k in range(1, nines + 1)]

    @property
    def target_runs(self) -> int:
        """Failure-free trials required to demonstrate the success target.

        Equation: Round ln(alpha) / ln(target) up.
        """
        return self.runs_for(self.target)

    @property
    def joint_runs(self) -> int:
        """Successful trials needed per setting for a simultaneous confidence claim.

        Equation: Replace alpha by alpha / number of cells before rounding the trial count up.
        """
        return self.runs_for(self.target, 1.0 - self.alpha / self.joint_cells)

    @property
    def estimate_target(self) -> float:
        """Success probability complementary to the separate estimation target failure rate.

        Equation: 1 - failure rate used for the estimate.
        """
        return 1.0 - self.estimate_target_rate

    @property
    def estimate_runs(self) -> int:
        """Trials without failure needed to support the alternative success target.

        Equation: Round ln(alpha) / ln(estimate target) up.
        """
        return self.runs_for(self.estimate_target)

    @property
    def estimate_rule_of_three_runs(self) -> float:
        """Approximate trial requirement for the estimation target from the rule of three.

        Equation: 3 / estimated target failure probability.
        """
        from ...physics.robotics.assurance import calc_rule_of_three_trials

        return calc_rule_of_three_trials(self.estimate_target)

    def clean_probability(self, success: float) -> float:
        """Chance that every trial in the campaign succeeds.

        Equation: per-run success probability raised to the number of runs.
        """
        return success**self.clean_runs

    @property
    def weak_policy_success(self) -> float:
        """Chance the weaker policy succeeds on one trial.

        Equation: 1 - reciprocal of the mean runs per failure.
        """
        return 1.0 - 1.0 / self.weak_policy_one_in

    @property
    def weak_policy_clean_probability(self) -> float:
        """Probability the weaker policy passes the full campaign without a failure.

        Equation: Raise the weaker policy's success probability to the campaign run count.
        """
        return self.clean_probability(self.weak_policy_success)

    @property
    def lower_bound_with_failures(self) -> float:
        """Exact success lower bound after subtracting recorded failures from the total runs.

        Equation: For s successes and f failures, take the alpha quantile of Beta(s, f + 1), or
        zero if s is zero.
        """
        from ...physics.robotics.assurance import calc_clopper_pearson_lower_bound

        return calc_clopper_pearson_lower_bound(
            self.clean_runs - self.recorded_failures, self.clean_runs, self.confidence
        )

    @property
    def observed_rate_with_failures(self) -> float:
        """Observed success fraction after recorded failures, without a confidence adjustment.

        Equation: (total runs - recorded failures) / total runs.
        """
        return (self.clean_runs - self.recorded_failures) / self.clean_runs

    @property
    def fallacy_lower_bound(self) -> float:
        """Success lower bound from the smaller illustrative ``fallacy_runs`` campaign.

        Equation: alpha raised to the reciprocal of the shorter run count.
        """
        return self.lower_bound_at(self.fallacy_runs)

    @property
    def any_false_positive(self) -> float:
        """Chance of at least one false alarm over independent checks.

        Equation: 1 - (1 - alpha)^looks.
        """
        from ...physics.agents import calc_independent_success

        return calc_independent_success(self.alpha, self.looks)

    @property
    def cycle(self) -> Quantity:
        """Seconds per trial including the normal reset time.

        Equation: run time + reset time.
        """
        return (self.run + self.reset).to("s")

    def campaign_time(self, trials: Optional[int] = None) -> Quantity:
        """Total seconds for ``trials`` independent serial cycles, defaulting to the campaign
        count.

        Equation: number of trials × cycle time.
        """
        return ((self.clean_runs if trials is None else trials) * self.cycle).to("s")

    def operator_time(self, trials: int) -> Quantity:
        """Operator-hours for the serial campaign with the concurrent staffing count.

        Equation: staff per cycle × campaign hours.
        """
        return (self.operators * self.campaign_time(trials)).to("hour")

    def shifts(self, trials: int) -> float:
        """Operator shifts needed, including partial shifts.

        Equation: operator-hours / hours per shift.
        """
        return (self.operator_time(trials) / self.shift).to("").magnitude

    @property
    def jam_reset_share(self) -> float:
        """Fraction of a jammed trial cycle spent resetting rather than running.

        Equation: jam reset time / (run time + jam reset time).
        """
        return (self.jam_reset / (self.run + self.jam_reset)).to("").magnitude

    @property
    def jam_cycle(self) -> Quantity:
        """Seconds per trial when the longer jam-reset time replaces the normal reset.

        Equation: run time + jam reset time.
        """
        return (self.run + self.jam_reset).to("s")


class SequentialTestScenario(BaseScenario):
    """A robot test can stop as soon as the evidence favors either failure rate.

    Each success moves the score toward acceptance and each failure pushes it back. Read
    ``runs_to_accept`` for the shortest path with no failures. A single failure can erase the
    evidence from many successes.

    Notes
    -----
    Equation: Add the log of each outcome's probability under the acceptable rate divided by its
    probability under the unacceptable rate. Stop at either boundary.

    Assumptions: Trials are independent and each hypothesis sets a constant failure rate. A score
    can jump past a stopping boundary. Wald’s boundaries target approximate error rates. For
    conservative limits, use ``false_accept_bound`` and ``false_reject_bound``.

    Excludes: Changing hypotheses, dependent outcomes, and a guaranteed stopping-time
    distribution.

    References
    ----------
    Derivation: Independent trial likelihoods multiply, so their logarithms add to the running
    score.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> scenario = Scenarios.LatchSequentialTest
    >>> round(float(scenario.success_increment), 4)
    0.0953
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    p_unacceptable: float
    p_acceptable: float
    alpha: float  # probability budget for accepting an unacceptable policy
    beta: float  # probability budget for rejecting an acceptable policy
    trace_clean_runs: int

    @property
    def success_increment(self) -> float:
        """Evidence added by one success, in natural log units.

        Equation: ln((1 - acceptable failure rate) / (1 - unacceptable failure rate)).
        """
        from ...physics.statistics import calc_sprt_increments

        return calc_sprt_increments(self.p_unacceptable, self.p_acceptable)[0]

    @property
    def failure_increment(self) -> float:
        """Evidence added by one failure, in natural log units.

        Equation: ln(acceptable failure rate / unacceptable failure rate).
        """
        from ...physics.statistics import calc_sprt_increments

        return calc_sprt_increments(self.p_unacceptable, self.p_acceptable)[1]

    @property
    def accept(self) -> float:
        """Upper log-likelihood boundary for accepting the lower-failure hypothesis.

        Equation: ln((1 - beta) / alpha).
        """
        from ...physics.statistics import calc_sprt_boundaries

        return calc_sprt_boundaries(self.alpha, self.beta)[0]

    @property
    def reject(self) -> float:
        """Lower log-likelihood boundary for rejecting the lower-failure hypothesis.

        Equation: ln(beta / (1 - alpha)).
        """
        from ...physics.statistics import calc_sprt_boundaries

        return calc_sprt_boundaries(self.alpha, self.beta)[1]

    @property
    def runs_to_accept(self) -> int:
        """Consecutive successes needed to accept the lower failure rate from a zero score.

        Equation: Round the upper boundary divided by the success increment up.
        """
        return ceil_count(self.accept / self.success_increment)

    @property
    def false_accept_bound(self) -> float:
        """Nominal exponential false-accept bound implied by the upper boundary.

        Equation: exp(-upper boundary).
        """
        return _math.exp(-self.accept)

    @property
    def false_reject_bound(self) -> float:
        """Nominal exponential false-reject bound implied by the lower boundary.

        Equation: exp(lower boundary).
        """
        return _math.exp(self.reject)

    @property
    def trace_score(self) -> float:
        """Evidence after the example successes and one failure, in natural log units.

        Equation: successful runs × success increment + one failure increment.
        """
        return self.trace_clean_runs * self.success_increment + self.failure_increment

    @property
    def fixed_runs(self) -> int:
        """Trials needed for a test that rejects the policy on the first failure.

        Equation: Round ln(alpha) / ln(1 - unacceptable failure rate) up.
        """
        from ...physics.robotics.assurance import calc_zero_failure_sample_size

        return calc_zero_failure_sample_size(1.0 - self.p_unacceptable, 1.0 - self.alpha)

    @property
    def fixed_rejects_acceptable(self) -> float:
        """Chance the zero-failure rule rejects a policy at the acceptable failure rate.

        Equation: 1 - (1 - acceptable failure rate)^planned runs.
        """
        return 1.0 - (1.0 - self.p_acceptable) ** self.fixed_runs


class ArmComparisonScenario(BaseScenario):
    """Two robot policies run the same number of independent trials.

    The split of failures between policies matters as much as the total. Fisher's exact test
    gives ``fisher_p`` for the observed split. Planning the next comparison with
    ``runs_per_arm`` requires a proposed gap between success rates.

    Notes
    -----
    Equation: Fisher's test adds the probabilities of allocations no more likely than the
    observed one. For planning, the count per arm varies inversely with squared effect size.

    Assumptions: Independent equal-sized arms and fixed planned rates for sample-size
    calculations.

    Excludes: Paired-outcome analysis, sequential peeking, and a causal conclusion from a
    p-value alone.

    References
    ----------
    Derivation: Condition on the failure total and count allocations to the two arms. For
    planning, the arcsine transform stabilizes the rate variance.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> scenario = Scenarios.LatchCheckpointComparison
    >>> round(float(scenario.fisher_p), 4)
    0.106
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    arm_runs: int
    successes_a: int
    successes_b: int
    alpha: float  # two-sided significance level
    power: float
    p_high: float  # higher planned success probability
    p_low: float  # lower planned success probability

    @property
    def fisher_p(self) -> float:
        """Two-sided Fisher exact p-value for the two equal-size policy arms' success/failure
        table.

        Equation: Sum probabilities of tables no more likely than the observed table given the
        margins.
        """
        from ...physics.statistics import calc_fisher_exact_two_sided

        n = self.arm_runs
        return calc_fisher_exact_two_sided(
            self.successes_a, n - self.successes_a, self.successes_b, n - self.successes_b
        )

    @property
    def total_runs(self) -> int:
        """Total trial count across the two equal-size arms.

        Equation: twice the trials per arm.
        """
        return 2 * self.arm_runs

    @property
    def failures(self) -> int:
        """Combined observed failure count across both arms.

        Equation: total trials - successes in both arms combined.
        """
        return self.total_runs - self.successes_a - self.successes_b

    @property
    def all_in_one_arm(self) -> float:
        """Chance of all failures landing in one specified arm given the total.

        Equation: Divide the ways to place all failures in one specified arm by the ways to
        place them anywhere.
        """
        return _math.comb(self.arm_runs, self.failures) / _math.comb(2 * self.arm_runs, self.failures)

    @property
    def z_alpha(self) -> float:
        """Standard-normal quantile for the two-sided significance level.

        Equation: standard normal quantile at 1 - alpha/2.
        """
        from statistics import NormalDist

        return NormalDist().inv_cdf(1 - self.alpha / 2)

    @property
    def z_power(self) -> float:
        """Standard-normal quantile for the target detection power.

        Equation: standard normal quantile at the desired power.
        """
        from statistics import NormalDist

        return NormalDist().inv_cdf(self.power)

    @property
    def cohens_h(self) -> float:
        """Signed difference between transformed success rates, in radians.

        Equation: twice the difference between arcsines of the square roots of the high and low
        rates.
        """
        from ...physics.statistics import calc_cohens_h

        return calc_cohens_h(self.p_high, self.p_low)

    def runs_per_arm_for(self, effect_h: float) -> int:
        """Approximate equal-arm sample size for ``effect_h`` under the stated significance and
        power.

        Equation: Round 2 × ((z_alpha + z_power) / effect size)² up.
        """
        from ...physics.statistics import calc_arcsine_two_arm_sample_size

        return calc_arcsine_two_arm_sample_size(effect_h, self.alpha, self.power)

    @property
    def runs_per_arm(self) -> int:
        """Approximate sample size per arm for the planned effect.

        Equation: Use Cohen's h as the effect size in the equal-arm count.
        """
        return self.runs_per_arm_for(self.cohens_h)


class HazardExposureScenario(BaseScenario):
    """Several test rigs run in parallel without a failure.

    A lower target hazard requires more operating hours. The rigs share that work, so
    ``fleet_time`` falls as rigs join the test. Shorter workdays stretch the calendar without
    changing the evidence needed.

    Notes
    -----
    Equation: The probability of no events is exp(-rate × exposure). Set it equal to 1 -
    confidence and solve for exposure.

    Assumptions: A constant hazard, independent exposure, and no observed failures. Rig exposure
    pools linearly.

    Excludes: Changing operating conditions, reset downtime beyond the supplied duty schedule,
    and field-safety certification.

    References
    ----------
    Derivation: Multiply the no-event probabilities on independent rigs. Their exponents add, so
    operating hours pool.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> scenario = Scenarios.HazardExposureWall
    >>> round(float(scenario.ln_inv_alpha), 4)
    2.9957
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    rates: List[Quantity]  # target hazards per unit time
    confidence: float
    rigs: int
    rig_time: Optional[Quantity] = None  # optional: needed only for rig_rate
    # Optional: operating hours each rig runs per calendar day,
    # so a fleet's failure-free exposure converts to the days a stage must run.
    hours_per_day: Optional[Quantity] = None  # operating rate per rig in hour/day

    @property
    def ln_inv_alpha(self) -> float:
        """Dimensionless negative logarithm of the one-sided confidence tail.

        Equation: -ln(1 - confidence).
        """
        return -_math.log(1.0 - self.confidence)

    def exposure(self, rate: Quantity) -> Quantity:
        """Failure-free operating hours needed to bound the supplied constant hazard ``rate``.

        Equation: negative log tail probability / target hazard.
        """
        from ...physics.robotics.assurance import calc_empirical_testing_exposure

        return calc_empirical_testing_exposure(rate, confidence=self.confidence).to("hour")

    def fleet_time(self, rate: Quantity) -> Quantity:
        """Hours per rig when the required exposure is shared evenly across the independent rigs.

        Equation: total operating hours / rigs.
        """
        return (self.exposure(rate) / self.rigs).to("hour")

    @property
    def rig_rate(self) -> Quantity:
        """Upper confidence limit on failures per hour for one rig.

        Equation: negative log tail probability / operating hours on one rig.
        """
        return (self.ln_inv_alpha / self.rig_time).to("1/hour")

    def shortfall(self, rate: Quantity) -> float:
        """Dimensionless ratio of the one-rig demonstrated rate to the target ``rate``.

        Equation: one-rig rate bound / target hazard.
        """
        return (self.rig_rate / rate).to("").magnitude

    def calendar_days(self, rate: Quantity) -> Quantity:
        """Calendar days needed at the supplied per-rig operating hours per day.

        Equation: Divide operating hours per rig by ``hours_per_day``, a rate in hour/day. A
        duration in hours would cancel the time units.
        """
        return (self.fleet_time(rate) / self.hours_per_day).to("day")


class MissionExposureScenario(BaseScenario):
    """A mobile robot runs a short route and resets before starting again.

    Only time on the route counts toward the hazard test. The robot must finish a whole number
    of missions, so ``calendar_time`` includes both resets and any extra driving in the last
    mission.

    Notes
    -----
    Equation: Round required active hours divided by hours per mission up, then multiply by
    mission time plus reset time.

    Assumptions: Constant hazard, repeated equal missions, and travel at the registered drive
    limit.

    Excludes: Hazard variation, acceleration transients, and wear-dependent failure rates.

    References
    ----------
    Derivation: Divide active exposure by mission duration and round up before adding a reset to
    every cycle.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> scenario = Scenarios.WarehouseMissionExposure
    >>> round(float(scenario.mission_distance.magnitude), 4)
    540.0
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    machine: Any  # MobileManipulator (drive limit, wheel diameter)
    hazard_rate: Quantity  # expected failures per unit of active time
    mission: Quantity  # active time per route
    reset: Quantity  # time to prepare the next attempt
    confidence: float
    relaxed_mtbf: Quantity  # alternative mean time between failures

    @property
    def mission_distance(self) -> Quantity:
        """Meters traveled at the machine's maximum drive speed during one mission.

        Equation: maximum speed × mission duration.
        """
        return (self.machine.base.max_velocity * self.mission).to("m")

    @property
    def cycle(self) -> Quantity:
        """Seconds per mission including the reset interval.

        Equation: mission time + reset time.
        """
        return (self.mission + self.reset).to("s")

    @property
    def continuous_exposure(self) -> Quantity:
        """Failure-free active hours needed for the constant-hazard target, excluding reset time.

        Equation: -ln(1 - confidence) / hazard rate.
        """
        from ...physics.robotics.assurance import calc_empirical_testing_exposure

        return calc_empirical_testing_exposure(self.hazard_rate, confidence=self.confidence).to("hour")

    @property
    def mission_failure_probability(self) -> float:
        """Approximate chance of a failure during one short mission.

        Equation: For rare events, approximate the probability by hazard rate × mission
        duration.
        """
        return (self.hazard_rate * self.mission).to("").magnitude

    @property
    def missions_needed(self) -> int:
        """Fewest complete missions that supply the required active exposure.

        Equation: Round required exposure divided by mission duration up.
        """
        from ...core._validation import validate_positive

        validate_positive(self.mission, "mission")
        return ceil_count((self.continuous_exposure / self.mission).m_as(""))

    @property
    def calendar_time(self) -> Quantity:
        """Campaign hours with one reset per mission, including the last.

        Equation: whole missions × cycle time.
        """
        return (self.missions_needed * self.cycle).to("hour")

    @property
    def wheel_revolutions(self) -> float:
        """Total driven wheel revolutions at the stated diameter over the required mission
        distance.

        Equation: total mission distance / wheel circumference.
        """
        return (
            (self.missions_needed * self.mission_distance / (_math.pi * self.machine.drive_unit.wheel_diameter))
            .to("")
            .magnitude
        )

    @property
    def relaxed_exposure(self) -> Quantity:
        """Operating hours without failure needed for the alternative reliability target.

        Equation: -ln(1 - confidence) × relaxed mean time between failures.
        """
        from ...physics.robotics.assurance import calc_empirical_testing_exposure

        return calc_empirical_testing_exposure(1 / self.relaxed_mtbf, confidence=self.confidence).to("hour")


class InterventionCampaignScenario(BaseScenario):
    """Operators step in when a robot needs help on a route.

    A longer campaign can have more interventions even if the robot needs less help per hour.
    Use ``rate_interval`` to see how precisely active hours pin down that rate. Reset time would
    dilute the rate if counted.

    Notes
    -----
    Equation: Count divided by exposure gives the rate and exact Poisson count limits are
    divided by the same exposure.

    Assumptions: Event counts follow a homogeneous Poisson model over the supplied active
    exposure.

    Excludes: Dependence among interventions, severity differences, and zero-count MTBI
    division.

    References
    ----------
    Derivation: With a constant intervention rate, the expected count equals rate times active
    hours. Divide both count limits by those hours.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> scenario = Scenarios.WarehouseSupervisedMissions
    >>> round(float(scenario.active_time.magnitude), 4)
    10.0
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    mission: MissionExposureScenario
    missions: int
    interventions: int
    alpha: float  # tail probability outside the confidence limits

    @property
    def active_time(self) -> Quantity:
        """Total mission hours excluding resets for the supervised campaign.

        Equation: missions × active time per mission.
        """
        return (self.missions * self.mission.mission).to("hour")

    @property
    def distance(self) -> Quantity:
        """Total kilometers traveled at the mission's modeled speed.

        Equation: missions × distance per mission.
        """
        return (self.missions * self.mission.mission_distance).to("km")

    @property
    def mtbi(self) -> Quantity:
        """Mean active minutes between interventions when at least one occurred.

        Equation: active minutes / interventions.
        """
        return (self.active_time / self.interventions).to("minute")

    @property
    def density(self) -> Quantity:
        """Observed intervention count per kilometer traveled.

        Equation: interventions / kilometers traveled.
        """
        return (self.interventions / self.distance).to("1/km")

    @property
    def rate(self) -> Quantity:
        """Observed intervention count per active operating hour.

        Equation: interventions / active hours.
        """
        return (self.interventions / self.active_time).to("1/hour")

    @property
    def count_interval(self):
        """Exact two-sided limits on the expected number of interventions.

        Equation: Invert the Poisson tails with alpha/2 in each tail and a zero lower limit for
        no events.
        """
        from ...physics.statistics import calc_poisson_exact_interval

        return calc_poisson_exact_interval(self.interventions, self.alpha)

    @property
    def rate_interval(self):
        """Lower and upper confidence limits in interventions per active hour.

        Equation: Divide each count limit by active hours.
        """
        lo, hi = self.count_interval
        return (lo / self.active_time).to("1/hour"), (hi / self.active_time).to("1/hour")


class RoadExposureScenario(BaseScenario):
    """A vehicle fleet accumulates miles to support a safety claim.

    Seeing no crashes, estimating a crash rate precisely, and showing improvement require
    different distances. Compare ``requirements`` with the fleet mileage. Clearing the first
    target need not clear the others.

    Notes
    -----
    Equation: Failure-free miles = -ln(1 - confidence) / events per mile.

    Assumptions: Events follow a Poisson process at a constant rate per 100 million miles. All
    distances are in millions of miles. Only ``recomputed_zero_failure`` uses ``confidence``. The
    other methods read the supplied tables unchanged.

    Excludes: Re-estimation of precision/improvement tables, fleet-domain comparability, and an
    autonomous-driving safety claim.

    References
    ----------
    Derivation: Convert benchmark rates to events per million miles before inverting the
    probability of zero events.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> scenario = Scenarios.RoadMilesToDemonstrate
    >>> round(float(scenario.cleared[0]), 4)
    3.9
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    rates: Dict[str, float]  # events per 100 million miles
    zero_failure: Dict[str, float]  # millions of miles by event
    precision: Dict[str, float]  # millions of miles by event
    improvement: Dict[str, float]  # millions of miles by event
    fleet_miles: float  # millions of miles
    confidence: float

    def recomputed_zero_failure(self, event: str) -> float:
        """Distance needed without an event, in millions of miles.

        Equation: -ln(1 - confidence) / (event rate per 100 million miles / 100).
        """
        return -_math.log(1.0 - self.confidence) / (self.rates[event] / 100.0)

    def requirements(self, event: str):
        """Distances for no failures, precision and improvement, in millions of miles.

        Equation: Read the event's entry from each table in zero-failure, precision and
        improvement order.
        """
        return tuple(float(t[event]) for t in (self.zero_failure, self.precision, self.improvement))

    def shortfall(self, event: str) -> float:
        """Dimensionless zero-failure exposure requirement divided by the reported fleet exposure
        for ``event``.

        Equation: tabulated zero-failure miles / fleet miles.
        """
        return self.zero_failure[event] / self.fleet_miles

    def precision_over_fleet(self, event: str) -> float:
        """Dimensionless precision exposure requirement divided by fleet exposure for ``event``.

        Equation: tabulated precision miles / fleet miles.
        """
        return self.precision[event] / self.fleet_miles

    @property
    def cleared(self) -> List[float]:
        """Supplied exposure requirements in millions of miles that are below the fleet's reported
        total.

        Equation: Keep each table entry strictly below the fleet mileage.
        """
        rows = list(self.zero_failure.values()) + list(self.precision.values()) + list(self.improvement.values())
        return [m for m in rows if m < self.fleet_miles]


class CrashRateDenominatorScenario(BaseScenario):
    """A crash report compares rates before and after a change in the fleet.

    The reported mileage and the mileage for a comparable cohort can tell different stories.
    Compare ``cohort_change`` with ``reported_change``. Each uses its own starting rate, so even
    the direction can differ.

    Notes
    -----
    Equation: For each mileage definition, fractional change = later rate / earlier rate - 1.

    Assumptions: Before/after rates are comparable within each supplied denominator definition.

    Excludes: Causal treatment effects and correction for missing exposure beyond the supplied
    cohort rates.

    References
    ----------
    Derivation: Dividing each change by its own starting rate makes the result a fraction of
    that starting rate.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> scenario = Scenarios.AutosteerCrashRateDenominator
    >>> round(float(scenario.reported_change), 4)
    -0.3846
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    reported_before: float
    reported_after: float
    cohort_before: float
    cohort_after: float
    exact_exposure_share: float  # fraction of vehicles with exact exposure

    @property
    def reported_change(self) -> float:
        """Fractional after/before change in the reported crash rate.

        Equation: reported rate after / reported rate before - 1.
        """
        return self.reported_after / self.reported_before - 1.0

    @property
    def cohort_change(self) -> float:
        """Fractional after/before change in the complete-exposure cohort's crash rate.

        Equation: cohort rate after / cohort rate before - 1.
        """
        return self.cohort_after / self.cohort_before - 1.0


class GroupConfusionScenario(BaseScenario):
    """A classifier makes yes or no decisions for several groups.

    An approval rate counts everyone, while a true positive rate counts only people who qualify.
    Use ``gap`` to compare groups on the same denominator definition. A large group can dominate
    overall accuracy even when another group fares poorly.

    Notes
    -----
    Equation: The selection rate divides all positive decisions by group size. The true positive
    rate divides correct positive decisions by actual positives.

    Assumptions: Supplied confusion counts share the same outcome definition and every requested
    rate has a nonzero denominator.

    Excludes: Sampling uncertainty, causal fairness claims, and metrics for unspecified groups.

    References
    ----------
    Derivation: Partition each group by actual outcome and decision. For a conditional rate,
    count only the cases that satisfy its condition.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> scenario = Scenarios.CreditServiceTwoGroups
    >>> round(float(scenario.pooled_positive_rate), 4)
    0.525
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    groups: Dict[str, Dict[str, float]]  # counts by group and outcome (tp, fp, fn, tn)

    def _c(self, group: str) -> Dict[str, float]:
        return self.groups[group]

    @property
    def first(self) -> str:
        """First group label in insertion order, used as the signed-gap reference group.

        Equation: Choose the first group in insertion order.
        """
        return list(self.groups)[0]

    @property
    def second(self) -> str:
        """Second group label in insertion order, used as the signed-gap comparison group.

        Equation: Choose the next group in insertion order.
        """
        return list(self.groups)[1]

    def size(self, group: str) -> float:
        """Total decisions in the named group, summing all confusion-table cells.

        Equation: Add true positives, false positives, false negatives and true negatives.
        """
        c = self._c(group)
        return c["tp"] + c["fp"] + c["fn"] + c["tn"]

    def positives(self, group: str) -> float:
        """Predicted-positive count in the group, summing true and false positives.

        Equation: true positives + false positives.
        """
        c = self._c(group)
        return c["tp"] + c["fp"]

    def positive_rate(self, group: str) -> float:
        """Predicted-positive fraction among all decisions in the group.

        Equation: positive decisions / group size.
        """
        return self.positives(group) / self.size(group)

    def tpr(self, group: str) -> float:
        """True-positive fraction among actual positives in the group.

        Equation: true positives / actual positives.
        """
        c = self._c(group)
        return c["tp"] / (c["tp"] + c["fn"])

    def fpr(self, group: str) -> float:
        """False-positive fraction among actual negatives in the group.

        Equation: false positives / actual negatives.
        """
        c = self._c(group)
        return c["fp"] / (c["fp"] + c["tn"])

    def ppv(self, group: str) -> float:
        """True-positive fraction among predicted positives in the group.

        Equation: true positives / positive decisions.
        """
        c = self._c(group)
        return c["tp"] / (c["tp"] + c["fp"])

    def base_rate(self, group: str) -> float:
        """Actual-positive fraction among all decisions in the group.

        Equation: actual positives / group size.
        """
        c = self._c(group)
        return (c["tp"] + c["fn"]) / self.size(group)

    def fnr(self, group: str) -> float:
        """False-negative fraction among actual positives in the group.

        Equation: false negatives / actual positives.
        """
        c = self._c(group)
        return c["fn"] / (c["tp"] + c["fn"])

    @property
    def pooled_positive_rate(self) -> float:
        """Predicted-positive fraction pooled by decision count across all groups.

        Equation: total positive decisions / total decisions.
        """
        return sum(self.positives(g) for g in self.groups) / sum(self.size(g) for g in self.groups)

    def accuracy(self, group: str) -> float:
        """Fraction of decisions the classifier gets right in this group.

        Equation: (true positives + true negatives) / group size.
        """
        c = self._c(group)
        return (c["tp"] + c["tn"]) / self.size(group)

    @property
    def overall_accuracy(self) -> float:
        """Fraction of decisions correct across all groups.

        Equation: correct decisions across groups / total decisions.
        """
        right = sum(c["tp"] + c["tn"] for c in self.groups.values())
        return right / sum(self.size(g) for g in self.groups)

    def share(self, group: str) -> float:
        """Named group's fraction of the combined decision population.

        Equation: group size / total decisions.
        """
        return self.size(group) / sum(self.size(g) for g in self.groups)

    def gap(self, metric: str) -> float:
        """Signed first-minus-second group difference for the named rate ``metric``.

        Equation: first group's rate - second group's rate.
        """
        f = getattr(self, metric)
        return f(self.first) - f(self.second)

    @property
    def disparate_impact(self) -> float:
        """Smaller divided by larger group positive rate, a dimensionless selection-rate ratio.

        Equation: smaller selection rate / larger selection rate.
        """
        a, b = self.positive_rate(self.first), self.positive_rate(self.second)
        return min(a, b) / max(a, b)

    @property
    def average_odds_difference(self) -> float:
        """Average size of the two error-rate gaps, as a fraction.

        Equation: Average the absolute gaps in true positive and false positive rates.
        """
        return 0.5 * (abs(self.gap("tpr")) + abs(self.gap("fpr")))


class ProportionGapTestScenario(BaseScenario):
    """Two groups show different success rates in equal samples.

    A wider gap or a larger sample makes random variation a less likely explanation. Read
    ``interval`` for plausible differences. The test pools rates under equality, while the
    interval allows the rates to differ.

    Notes
    -----
    Equation: The test divides the gap by its pooled standard error. The interval extends a
    critical number of unpooled standard errors on either side of the gap.

    Assumptions: Independent groups of equal size and sufficient counts for a normal
    approximation.

    Excludes: Paired observations, multiplicity corrections, and small-sample exact inference.

    References
    ----------
    Derivation: Under equal rates the two samples estimate one shared variance. Without
    equality, add their separate sampling variances.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> scenario = Scenarios.LoanApprovalGapTest
    >>> round(float(scenario.gap), 4)
    0.3
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    rate_a: float
    rate_b: float
    n_per_group: int
    significance: float = 0.05
    small_n_per_group: Optional[int] = None  # a second, smaller sample for comparison

    @property
    def gap(self) -> float:
        """Signed group-A minus group-B probability difference.

        Equation: rate A - rate B.
        """
        return self.rate_a - self.rate_b

    @property
    def pooled_rate(self) -> float:
        """Mean of the two group rates under equal group sizes.

        Equation: average of the two rates.
        """
        return (self.rate_a + self.rate_b) / 2

    @property
    def z_critical(self) -> float:
        """Standard-normal critical value for the supplied two-sided significance level.

        Equation: standard normal quantile at 1 - significance/2.
        """
        from statistics import NormalDist

        return NormalDist().inv_cdf(1 - self.significance / 2)

    def z_at(self, n: float) -> float:
        """Pooled two-proportion z statistic using ``n`` independent decisions per group.

        Equation: For pooled rate p, divide the gap by sqrt(2p(1 - p)/n).
        """
        from ...physics import calc_two_proportion_z

        return calc_two_proportion_z(self.rate_a, self.rate_b, n, n)

    def interval_at(self, n: float):
        """Normal-approximation probability-gap interval at ``n`` independent decisions per group.

        Equation: For rates a and b, use gap ± critical z × sqrt((a(1 - a) + b(1 - b))/n).
        """
        from ...physics import calc_proportion_gap_interval

        return calc_proportion_gap_interval(self.rate_a, self.rate_b, n, n, self.z_critical)

    @property
    def z(self) -> float:
        """Pooled two-proportion z statistic at the equal group size.

        Equation: Divide the gap by the pooled standard error at the configured group size.
        """
        return self.z_at(self.n_per_group)

    @property
    def interval(self):
        """Normal-approximation probability-gap interval at the group size.

        Equation: Use the configured group size in the unpooled interval.
        """
        return self.interval_at(self.n_per_group)

    @property
    def n_at_critical(self) -> float:
        """Equal per-group count at which the observed gap reaches the critical z value.

        Equation: For pooled rate p, use 2p(1 - p) × (critical z / gap)².
        """
        from ...physics import calc_equal_n_for_z

        return calc_equal_n_for_z(self.rate_a, self.rate_b, self.z_critical)


class ConstraintAccuracyCostScenario(BaseScenario):
    """A classifier must meet a fairness constraint as well as predict correctly.

    Compare its accuracy with the unconstrained score on the same scale. The ``accuracy_cost``
    gives the point loss. The same loss takes a larger share of a lower starting score.

    Notes
    -----
    Equation: Subtract constrained accuracy from baseline and normalize by baseline for relative
    cost.

    Assumptions: Input accuracies use the same scale. Percent inputs produce percentage-point
    differences.

    Excludes: A causal price of fairness or a prediction outside the supplied comparison.

    References
    ----------
    Derivation: Subtract the constrained score first, then express the difference as a share of
    the starting score.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> scenario = Scenarios.CreditParityAccuracyCost
    >>> round(float(scenario.accuracy_cost), 4)
    4.0
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    baseline_accuracy: float  # percent
    constrained_accuracy: float  # percent
    context: Dict[str, float] = {}

    @property
    def accuracy_cost(self) -> float:
        """Accuracy loss on the input scale, in percentage points for percent inputs.

        Equation: baseline accuracy - constrained accuracy.
        """
        return self.baseline_accuracy - self.constrained_accuracy

    @property
    def relative_cost(self) -> float:
        """Fraction of baseline accuracy lost under the supplied fairness constraint.

        Equation: accuracy loss / baseline accuracy.
        """
        return self.accuracy_cost / self.baseline_accuracy


class SampledDecisionMonitorScenario(BaseScenario):
    """A service records a sample of decisions and checks each group for problems.

    Sampling fewer decisions shrinks ``log_per_day``. It leaves the number of tests unchanged.
    Adding groups raises the expected false alarm count unless each test gets a smaller error
    budget.

    Notes
    -----
    Equation: Daily bytes = decisions per day × sample share × record size. Expected false
    alarms = tests × error probability.

    Assumptions: Constant request rate, fixed sampling share, and fixed record size.

    Excludes: Bursty logging, storage replication, and a proof that all metric tests are
    calibrated.

    References
    ----------
    Derivation: Count stored records only on sampled requests. Count tests separately across all
    group and metric combinations.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> scenario = Scenarios.FairnessMonitor10K
    >>> round(float(scenario.decisions_per_day), 4)
    864000000.0
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    request_rate: Quantity  # requests per second
    sample_share: float
    record_size: Quantity  # storage per sampled decision
    groups: int
    metrics_per_group: int
    false_alarm_rate: float  # error probability per test before adjustment

    @property
    def decisions_per_day(self) -> float:
        """Decision count in one day at the constant request rate.

        Equation: requests per second × seconds per day.
        """
        return (self.request_rate * Q_(1, "day")).to("").magnitude

    @property
    def records_per_day(self) -> float:
        """Daily logged record count after applying the supplied sample fraction.

        Equation: daily decisions × sampled fraction.
        """
        return self.decisions_per_day * self.sample_share

    @property
    def log_per_day(self) -> Quantity:
        """Decimal GB of daily logs at the record size.

        Equation: records per day × bytes per record.
        """
        return (self.records_per_day * self.record_size).to("GB")

    @property
    def metrics(self) -> int:
        """Total monitored metric count across groups.

        Equation: groups × metrics per group.
        """
        return self.groups * self.metrics_per_group

    @property
    def false_alerts_per_interval(self) -> float:
        """Expected false-alert count per interval without multiplicity correction.

        Equation: metric count × false alarm probability.
        """
        return self.metrics * self.false_alarm_rate

    @property
    def bonferroni_level(self) -> float:
        """Per-metric false-alarm probability after dividing the familywise budget by metric count.

        Equation: false alarm budget / metric count.
        """
        return self.false_alarm_rate / self.metrics

    @property
    def false_alerts_bonferroni(self) -> float:
        """Expected false-alert count summed over metrics at the corrected per-metric level.

        Equation: metric count × adjusted level per test.
        """
        return self.metrics * self.bonferroni_level


class InlineOverheadScenario(BaseScenario):
    """A service checks each prediction before it returns the answer.

    The check holds up every request. Read ``latency_high`` for the slower case. The capacity
    ratios describe how much longer a worker stays busy, so a larger ratio means less throughput
    per worker.

    Notes
    -----
    Equation: Multiply baseline latency by each overhead fraction, then add it back to form the
    latency stretch.

    Assumptions: Inline overhead scales baseline latency by the supplied low/high fractions.

    Excludes: Queueing, overlap, batching, and an independent provisioning calculation.

    References
    ----------
    Derivation: If requests occupy a worker for longer, maintaining throughput requires worker
    time in the same proportion.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> scenario = Scenarios.InlineShapRetrofit
    >>> round(float(scenario.added_low.magnitude), 4)
    50.0
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    base_latency: Quantity  # time per request before checks
    overhead_low: float  # fraction of baseline latency
    overhead_high: float  # fraction of baseline latency
    request_rate: Optional[Quantity] = None  # requests per second

    @property
    def added_low(self) -> Quantity:
        """Milliseconds of added inline work at the lower assumed overhead fraction.

        Equation: baseline latency × lower overhead fraction.
        """
        return (self.base_latency * self.overhead_low).to("ms")

    @property
    def added_high(self) -> Quantity:
        """Milliseconds of added inline work at the upper assumed overhead fraction.

        Equation: baseline latency × upper overhead fraction.
        """
        return (self.base_latency * self.overhead_high).to("ms")

    @property
    def latency_low(self) -> Quantity:
        """Total milliseconds after adding the lower inline overhead.

        Equation: baseline latency + lower added time.
        """
        return (self.base_latency + self.added_low).to("ms")

    @property
    def latency_high(self) -> Quantity:
        """Total milliseconds after adding the upper inline overhead.

        Equation: baseline latency + upper added time.
        """
        return (self.base_latency + self.added_high).to("ms")

    @property
    def capacity_low(self) -> float:
        """Worker time per request as a multiple of baseline at the lower overhead.

        Equation: lower total latency / baseline latency.
        """
        return (self.latency_low / self.base_latency).to("").magnitude

    @property
    def capacity_high(self) -> float:
        """Worker time per request as a multiple of baseline at the higher overhead.

        Equation: upper total latency / baseline latency.
        """
        return (self.latency_high / self.base_latency).to("").magnitude


class ExplanationLogScenario(BaseScenario):
    """A service saves an explanation map for every prediction.

    The space per map depends on how much detail the service keeps. Compare ``monthly_high``
    with ``monthly_low`` to see how that choice scales across a month. Every extra byte recurs
    on every prediction.

    Notes
    -----
    Equation: Prediction count times days gives monthly count and multiplying by map bytes gives
    stored volume.

    Assumptions: Fixed daily prediction count, month length, and explanation sizes.

    Excludes: Compression, replication, retention beyond one month, and explanation-generation
    compute.

    References
    ----------
    Derivation: Each prediction contributes one map, so the sum of map sizes scales with the
    monthly prediction count.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> scenario = Scenarios.ImageExplanationLog
    >>> round(float(scenario.predictions_per_month), 4)
    30000000.0
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    predictions_per_day: float
    days_per_month: float
    map_size_low: Quantity  # storage per explanation
    map_size_high: Quantity  # storage per explanation
    attribution_bytes_low: Quantity
    attribution_bytes_high: Quantity

    @property
    def predictions_per_month(self) -> float:
        """Prediction count during the supplied number of billing days.

        Equation: predictions per day × days in the month.
        """
        return self.predictions_per_day * self.days_per_month

    @property
    def monthly_low(self) -> Quantity:
        """Decimal TB of monthly explanations at the lower per-explanation size.

        Equation: monthly predictions × smaller map size.
        """
        return (self.predictions_per_month * self.map_size_low).to("TB")

    @property
    def monthly_high(self) -> Quantity:
        """Decimal TB of monthly explanations at the upper per-explanation size.

        Equation: monthly predictions × larger map size.
        """
        return (self.predictions_per_month * self.map_size_high).to("TB")


class ShardedUnlearningScenario(BaseScenario):
    """A team splits training data into shards so it can honor deletion requests.

    Smaller shards make each retraining job cheaper. Several requests can hit the same shard, so
    ``daily_batch_cost`` charges for each affected shard only once. As requests pile up, the
    bill approaches the cost of retraining everything.

    Notes
    -----
    Equation: With s shards and r requests, expected daily cost = full cost × (1 - (1 - 1/s)^r).

    Assumptions: Equal-sized shards, linear retraining cost, uniform independent
    deletion-to-shard assignment, and fixed MFU.

    Excludes: SISA slice mechanics, imbalance, optimizer startup, and exact unlearning
    verification.

    References
    ----------
    Implementation references: ``mlsysim.physics.agents.calc_independent_miss``,
    ``mlsysim.physics.agents.calc_independent_success``.
    Derivation: A shard escapes a batch only if every request misses it. Sum the complementary
    probabilities to count distinct shards in expectation.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> scenario = Scenarios.Gpt3ShardedUnlearning
    >>> round(float(scenario.full_retrain_time.magnitude), 4)
    35.5477
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    workload: Workload
    accelerator: HardwareNode
    n_accelerators: int
    mfu: float  # fraction of peak arithmetic throughput used
    full_cost: Quantity  # USD per complete retraining run
    shards: int
    requests_per_day: int
    accuracy_drop_low: Optional[float] = None  # fraction
    accuracy_drop_high: Optional[float] = None  # fraction

    @property
    def full_retrain_time(self) -> Quantity:
        """Days to retrain the entire model at the assumed utilization.

        Equation: training operations / (devices × peak operations per second per device ×
        utilization), converted to days.
        """
        rate = self.n_accelerators * self.accelerator.compute.peak_flops * self.mfu
        return (self.workload.training_ops / rate).to("day")

    @property
    def planning_days(self) -> int:
        """Full-retrain time rounded to integer days for the scenario's planning convention.

        Equation: Round full retraining time to the nearest day.
        """
        return round(self.full_retrain_time.to("day").magnitude)

    @property
    def shard_share(self) -> float:
        """Fraction of equal-sized training work assigned to one shard.

        Equation: reciprocal of the shard count.
        """
        return 1 / self.shards

    @property
    def shard_cost(self) -> Quantity:
        """USD for one shard retrain under linear equal-shard cost scaling.

        Equation: full retraining cost / shards.
        """
        return (self.full_cost * self.shard_share).to("USD")

    @property
    def shard_time(self) -> Quantity:
        """Hours to retrain one shard using the rounded schedule.

        Equation: rounded planning days / shards, converted to hours.
        """
        return (Q_(self.planning_days, "day") * self.shard_share).to("hour")

    @property
    def p_shard_untouched(self) -> float:
        """Probability a particular shard receives no requests today.

        Equation: (1 - shard share)^daily requests.
        """
        from ...physics.agents import calc_independent_miss

        return calc_independent_miss(self.shard_share, self.requests_per_day)

    @property
    def shards_touched_per_day(self) -> float:
        """Expected daily count of distinct shards hit by deletion requests.

        Equation: shards × (1 - probability a shard escapes all requests).
        """
        from ...physics.agents import calc_independent_success

        return self.shards * calc_independent_success(self.shard_share, self.requests_per_day)

    @property
    def daily_batch_cost(self) -> Quantity:
        """Expected USD to retrain each touched shard once in a daily deletion batch.

        Equation: expected shards touched × cost per shard.
        """
        return (self.shards_touched_per_day * self.shard_cost).to("USD")


class PreferenceLabelBudgetScenario(BaseScenario):
    """A team pays reviewers to choose between pairs of answers.

    Both the number of pairs and the price per judgment can rise. The budget ratio ``spread``
    combines those increases. Looking at the price alone misses the extra work.

    Notes
    -----
    Equation: Multiply comparisons by price for each endpoint and compare the resulting budgets.

    Assumptions: The stated comparison-count and price endpoints define two planning cases.

    Excludes: Annotator-quality variation, overhead, and a learning-performance guarantee.

    References
    ----------
    Derivation: Pair the low price with the low count and the high price with the high count
    before dividing budgets.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> scenario = Scenarios.RewardModelLabelBudget
    >>> round(float(scenario.budget_low.magnitude), 4)
    25000.0
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    comparisons_low: float
    comparisons_high: float
    price_low: Quantity  # USD per comparison
    price_high: Quantity  # USD per comparison

    @property
    def budget_low(self) -> Quantity:
        """USD for the lower comparison-count and per-comparison price assumptions.

        Equation: lower pair count × lower price per pair.
        """
        return (self.comparisons_low * self.price_low).to("USD")

    @property
    def budget_high(self) -> Quantity:
        """USD for the upper comparison-count and per-comparison price assumptions.

        Equation: upper pair count × upper price per pair.
        """
        return (self.comparisons_high * self.price_high).to("USD")

    @property
    def spread(self) -> float:
        """Dimensionless upper-to-lower labeling-budget ratio.

        Equation: upper budget / lower budget.
        """
        return (self.budget_high / self.budget_low).to("").magnitude


class AutomationBiasScenario(BaseScenario):
    """A person reviews a detector's decisions and sometimes accepts its mistakes.

    The reviewer can recover only the misses they challenge. The optimistic
    ``team_sensitivity_bound`` credits every such challenge as a correction. The reviewer's
    standalone score cannot tell how often they defer to the detector.

    Notes
    -----
    Equation: Remaining misses equal AI miss rate times human acceptance of those misses and
    sensitivity is the complement.

    Assumptions: Every rejected AI miss is corrected and the reviewer introduces no additional
    misses.

    Excludes: Correlated human errors, false positives, and an empirically validated team model.

    References
    ----------
    Derivation: Condition on an actual positive. A miss survives review only if the detector
    misses it and the reviewer accepts that miss.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> scenario = Scenarios.RadiologyAutomationBias
    >>> round(float(scenario.ai_miss_rate), 4)
    0.05
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    human_sensitivity: float
    ai_sensitivity: float
    miss_acceptance: float  # fraction of misses the reviewer accepts
    acceptance_low: float
    acceptance_high: float

    @property
    def ai_miss_rate(self) -> float:
        """Probability an actual positive is missed by the AI, complementary to its sensitivity.

        Equation: 1 - detector sensitivity.
        """
        return 1 - self.ai_sensitivity

    def accepted_misses(self, acceptance: Optional[float] = None) -> float:
        """Fraction of actual positives missed by the detector and accepted by the reviewer.

        Equation: detector miss rate × fraction of misses accepted.
        """
        a = self.miss_acceptance if acceptance is None else acceptance
        return self.ai_miss_rate * a

    @property
    def team_sensitivity_bound(self) -> float:
        """Best possible fraction of positives caught together under the review rule.

        Equation: 1 - fraction of positives still missed.
        """
        return 1 - self.accepted_misses()

    @property
    def gain_over_ai(self) -> float:
        """Absolute sensitivity gain of that optimistic team bound over the AI alone.

        Equation: team sensitivity bound - detector sensitivity.
        """
        return self.team_sensitivity_bound - self.ai_sensitivity


class BinomialIntervalsScenario(BaseScenario):
    """A benchmark reports how many tasks a system passed.

    Compare the intervals in ``result`` when no tasks pass. Wald estimates the variance from the
    observed rate, so its interval shrinks to a point. Wilson still allows positive pass rates
    because a short run can miss every success by chance.

    Notes
    -----
    Equation: BinomialIntervalsModel.solve computes Wald and Wilson confidence intervals for
    each success count.

    Assumptions: Tasks are independent and share a pass probability.

    Excludes: Dependence between tasks and exact coverage guarantees.

    References
    ----------
    Derivation: The observed fraction uses successes as the numerator and all attempts as the
    denominator. Wilson allows the variance to change with the proposed rate.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> scenario = Scenarios.FiftyTaskIntervals
    >>> round(float(scenario.result.z_critical), 4)
    1.96
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    trials: int
    successes: List[int]  # alternative counts for the same trial total
    confidence: float = 0.95

    @property
    def result(self):
        """Wald and Wilson limits on the pass fraction for each count.

        Equation: Pass rate = successes / trials. Wald uses the observed rate for its variance,
        while Wilson inverts the score test.
        """
        from ..solvers import BinomialIntervalsModel

        return BinomialIntervalsModel().solve(self.trials, self.successes, self.confidence)


class ProportionPlanningScenario(BaseScenario):
    """A team chooses how many tasks to put in an evaluation.

    Estimating one pass rate and detecting a difference between systems need different budgets.
    Read ``result`` for both counts. A smaller target gap increases the work in each arm even
    when the desired precision for one rate stays the same.

    Notes
    -----
    Equation: ProportionPlanningModel.solve estimates interval widths and task counts for
    precision and comparison targets.

    Assumptions: Tasks are independent and comparison arms have equal size. The single-rate
    intervals use ``confidence``. For the comparison, supply the normal quantiles ``z_alpha`` and
    ``z_beta`` directly. Changing ``significance`` or ``power`` alone has no effect.

    Excludes: Paired tasks and uncertainty in the planning rate.

    References
    ----------
    Derivation: Solve the margin formula for the sample count. For a difference, add variance
    from each independent arm before solving.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> scenario = Scenarios.AcceptanceRatePlanning
    >>> round(float(scenario.result.z_critical), 4)
    1.96
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    rate: float  # planning acceptance probability (0.5 is the worst case)
    planning_tasks: int  # task count whose half-width is quoted
    target_half_width: float  # absolute margin on a fraction
    differences: List[float]  # detectable differences between two arms
    significance: float  # two-sided alpha the detection quantile stands for
    power: float  # power the second quantile stands for
    z_alpha: float  # rounded quantile used in the planning formula
    z_beta: float
    confidence: float = 0.95

    @property
    def result(self):
        """Margins as fractions and task counts for precision and power.

        Equation: For pass probability p, the normal half-width is z times sqrt(p(1 - p)/n). The
        comparison needs 2p(1 - p)(z_alpha + z_beta)² / gap² tasks per arm before rounding.
        """
        from ..solvers import ProportionPlanningModel

        return ProportionPlanningModel().solve(
            self.rate,
            self.planning_tasks,
            self.target_half_width,
            self.differences,
            self.z_alpha,
            self.z_beta,
            self.confidence,
        )


class PairedComparisonScenario(BaseScenario):
    """A replacement model and the baseline try the very same tasks.

    Turning a shared failure into a shared win raises both rates equally. Adding new shared wins
    dilutes a lead because the task count grows. Read ``result`` to see whether the candidate
    rules out an unacceptable loss even if it cannot show an improvement.

    Notes
    -----
    Equation: PairedComparisonModel.solve uses Newcombe’s interval for the difference in pass
    rates. It combines Wilson limits for the two rates, accounting for their correlation. The
    lower limit must exceed negative tolerance for noninferiority and zero for superiority. The
    exact McNemar test separately asks whether either model is more likely to win when they
    disagree.

    Assumptions: Task pairs are independent across tasks and outcomes match within a pair by
    task identity.

    Excludes: Unpaired samples and changes in the task mix.

    References
    ----------
    Derivation: Tasks won or lost by both systems cancel in the difference but still count
    toward the number of pairs.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> scenario = Scenarios.RepairCandidatePairedComparison
    >>> round(float(scenario.result.pairs), 4)
    150.0
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    both: int  # tasks both configurations accepted
    candidate_only: int
    baseline_only: int
    neither: int
    tolerance: float  # noninferiority tolerance, as a fraction
    confidence: float = 0.95

    @property
    def result(self):
        """Paired rate difference, confidence limits and test probabilities.

        Equation: Candidate gain = (candidate-only wins - baseline-only wins) / all pairs.
        """
        from ..solvers import PairedComparisonModel

        return PairedComparisonModel().solve(
            self.both, self.candidate_only, self.baseline_only, self.neither, self.tolerance, self.confidence
        )


class TaskMixConsistencyScenario(BaseScenario):
    """A system retries one task or draws a fresh task each time.

    An easy task stays easy on the next attempt. Compare the chances of passing every attempt in
    ``result``. Repeating a single draw can look more reliable even when the average pass rate
    is identical.

    Notes
    -----
    Equation: TaskMixConsistencyModel.solve compares all-pass probabilities for repeated and
    newly drawn tasks.

    Assumptions: Each listed task is equally likely and attempts are independent given the task.

    Excludes: Learning from retries and changes in task difficulty.

    References
    ----------
    Derivation: Condition on the first task draw before multiplying repeated pass probabilities.
    With fresh draws, average before multiplying.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> scenario = Scenarios.TwoTaskTypeConsistency
    >>> round(float(scenario.result.mean_rate), 4)
    0.7
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    task_pass_rates: List[float]
    repetitions: int

    @property
    def result(self):
        """Single-pass and all-pass probabilities under both sampling plans.

        Equation: For r attempts, average p^r for the same task and raise the average p to r for
        fresh draws.
        """
        from ..solvers import TaskMixConsistencyModel

        return TaskMixConsistencyModel().solve(self.task_pass_rates, self.repetitions)


class CappedSelectionCostScenario(BaseScenario):
    """A generator can try several answers before it gives up.

    A batch pays for every answer, while a sequential search stops at the first pass. Compare
    costs per accepted answer in ``result``. Both strategies have the same chance of finding an
    answer within the cap.

    Notes
    -----
    Equation: CappedSelectionCostModel.solve computes success probability and generation plus
    checking costs in USD.

    Assumptions: Candidates pass independently at the same rate and cost the same to check.

    Excludes: Latency and changes in quality across attempts.

    References
    ----------
    Derivation: A sequential attempt occurs only if every earlier attempt failed. Summing those
    probabilities gives a truncated geometric series.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> scenario = Scenarios.CappedCandidateSelection
    >>> round(float(scenario.result.availability), 4)
    0.784
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    pass_rate: float
    cap: int  # maximum candidates per request
    generation_cost: Quantity  # USD per candidate
    check_cost: Quantity  # USD per candidate

    @property
    def result(self):
        """Acceptance probability, expected attempts and costs in USD.

        Equation: Success probability = 1 - (1 - pass rate)^cap. Expected sequential attempts
        equal this probability divided by the pass rate.
        """
        from ..solvers import CappedSelectionCostModel

        return CappedSelectionCostModel().solve(self.pass_rate, self.cap, self.generation_cost, self.check_cost)


class EfficiencyClaimGapScenario(BaseScenario):
    """A chip runs below its advertised throughput and draws more power.

    Both changes reduce the work done per joule. The ``gap`` multiplies their effects, so a
    comparison of throughput alone understates the efficiency loss.

    Notes
    -----
    Equation: Efficiency = operations per second / watts. The gap divides advertised efficiency
    by sustained efficiency.

    Assumptions: Each supplied rate is paired with the power at that operating point.

    Excludes: A prediction of sustained efficiency from datasheet peaks.

    References
    ----------
    Derivation: Dividing two throughput-to-power ratios reverses the order of the power terms.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.DatasheetVersusSustainedEdgeChip
    >>> value = case.gap
    >>> print(f"{value:.3g}")
    13.3
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    claimed_rate: Quantity  # operations per second
    claimed_power: Quantity  # watts during inference
    sustained_rate: Quantity  # operations per second
    sustained_power: Quantity  # watts during inference

    @property
    def claimed_efficiency(self) -> Quantity:
        """Claimed operation rate per watt, expressed as TOPS/W.

        Equation: advertised throughput / advertised power.
        """
        return (self.claimed_rate / self.claimed_power).to("TOPS/W")

    @property
    def sustained_efficiency(self) -> Quantity:
        """Sustained operation rate per watt, expressed as TOPS/W.

        Equation: sustained throughput / sustained power.
        """
        return (self.sustained_rate / self.sustained_power).to("TOPS/W")

    @property
    def gap(self) -> float:
        """Dimensionless claimed-to-sustained efficiency ratio.

        Equation: advertised efficiency / sustained efficiency.
        """
        return (self.claimed_efficiency / self.sustained_efficiency).to("").magnitude

    @property
    def rate_fall(self) -> float:
        """Claimed rate divided by sustained rate, a dimensionless throughput gap.

        Equation: advertised throughput / sustained throughput.
        """
        return (self.claimed_rate / self.sustained_rate).to("").magnitude

    @property
    def power_rise(self) -> float:
        """Sustained power divided by claimed power, a dimensionless power multiplier.

        Equation: sustained power / advertised power.
        """
        return (self.sustained_power / self.claimed_power).to("").magnitude


class HostAcceleratorBoardScenario(BaseScenario):
    """A camera board can run a model on its host or on an accelerator.

    The accelerator may draw more power but finish soon enough to save energy. Compare
    ``energy_ratio`` for inference with ``end_to_end_speedup`` for the whole path. Work outside
    the model can absorb much of the speedup.

    Notes
    -----
    Equation: Active energy = power × inference time. End-to-end speedup = host path time /
    accelerated path time.

    Assumptions: Active energy is power times model-only latency. End-to-end times are supplied
    separately.

    Excludes: Idle energy, host/accelerator overlap, and energy of the surrounding response
    path.

    References
    ----------
    Derivation: A watt is a joule per second. Multiplying watts by milliseconds therefore gives
    millijoules per inference.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.MobileNetV2CameraTrapBoard
    >>> value = case.end_to_end_speedup
    >>> print(f"{value:.3g}")
    3
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    host_fp32_latency: Quantity
    host_int8_latency: Quantity
    accelerator_latency: Quantity
    host_end_to_end: Quantity
    accelerator_end_to_end: Quantity
    host_power: Quantity  # watts during inference
    accelerator_power: Quantity  # watts during inference
    frame_rate: Optional[Quantity] = None  # frames per second the camera delivers

    @property
    def frame_budget(self) -> Quantity:
        """Per-frame latency allowance in ms, reciprocal of frame rate.

        Equation: one second divided by the number of frames in that second.
        """
        return (1 / self.frame_rate).to("ms")

    @property
    def int8_speedup(self) -> float:
        """Dimensionless host FP32-to-INT8 latency ratio.

        Equation: host floating-point time / host integer time.
        """
        return (self.host_fp32_latency / self.host_int8_latency).to("").magnitude

    @property
    def isolated_speedup(self) -> float:
        """Dimensionless host INT8-to-accelerator model-only latency ratio.

        Equation: host integer time / accelerator time.
        """
        return (self.host_int8_latency / self.accelerator_latency).to("").magnitude

    @property
    def end_to_end_speedup(self) -> float:
        """Dimensionless host-to-accelerator full-path latency ratio.

        Equation: host path time / accelerated path time.
        """
        return (self.host_end_to_end / self.accelerator_end_to_end).to("").magnitude

    @property
    def power_ratio(self) -> float:
        """Accelerator active power divided by host active power, dimensionless.

        Equation: accelerator power / host power.
        """
        return (self.accelerator_power / self.host_power).to("").magnitude

    @property
    def host_energy(self) -> Quantity:
        """Host active energy per inference in mJ, power times INT8 model latency.

        Equation: host power × host integer inference time.
        """
        return (self.host_power * self.host_int8_latency).to("mJ")

    @property
    def accelerator_energy(self) -> Quantity:
        """Accelerator active energy per inference in mJ, power times model latency.

        Equation: accelerator power × accelerator inference time.
        """
        return (self.accelerator_power * self.accelerator_latency).to("mJ")

    @property
    def energy_ratio(self) -> float:
        """Host-to-accelerator modeled active energy ratio, dimensionless.

        Equation: host energy / accelerator energy.
        """
        return (self.host_energy / self.accelerator_energy).to("").magnitude


class MeanVersusTailScenario(BaseScenario):
    """A service reports a short average wait but some requests take much longer.

    Compare the slow requests with the mean using ``gap_high`` and ``gap_low``. The same mean
    can accompany very different delays at the tail.

    Notes
    -----
    Equation: Each gap divides a supplied tail latency by mean latency.

    Assumptions: Mean and tail endpoints are supplied latency quantities with positive mean.

    Excludes: Inferring a tail distribution or equating benchmark and production workloads.

    References
    ----------
    Derivation: Use the same mean for both endpoints so their ratios reflect only the change in
    tail time.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.ModelOnlyMeanVersusProductionP99
    >>> value = case.gap_low
    >>> print(f"{value:.3g}")
    10
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    mean: Quantity  # average latency
    tail_low: Quantity  # latency at the slow end of the distribution
    tail_high: Quantity  # latency at the slow end of the distribution

    @property
    def gap_low(self) -> float:
        """Lower production-tail latency divided by benchmark mean, dimensionless.

        Equation: lower tail time / mean time.
        """
        return (self.tail_low / self.mean).to("").magnitude

    @property
    def gap_high(self) -> float:
        """Upper production-tail latency divided by benchmark mean, dimensionless.

        Equation: upper tail time / mean time.
        """
        return (self.tail_high / self.mean).to("").magnitude


class StrongScalingPairScenario(BaseScenario):
    """A team runs the same job on more devices.

    Perfect scaling would divide the elapsed time by the increase in device count. The
    ``efficiency`` compares actual speedup with that ideal. A job can finish sooner while
    consuming more device time.

    Notes
    -----
    Equation: Efficiency = (original time / new time) / (new devices / original devices).

    Assumptions: Both durations describe the same fixed job. Ideal scaling divides time by
    device-count growth.

    Excludes: Weak scaling, changed accuracy targets, and attribution of overhead to specific
    mechanisms.

    References
    ----------
    Derivation: Holding work constant makes ideal time inversely proportional to device count.
    Compare that time with the actual duration.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.ImageClassifierEightGpuScaling
    >>> value = case.efficiency
    >>> print(f"{value:.3g}")
    0.75
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    base_devices: int
    base_time: Quantity  # elapsed time for the same job
    scaled_devices: int
    scaled_time: Quantity  # elapsed time for the same job

    @property
    def device_ratio(self) -> float:
        """Scaled device count divided by baseline count, dimensionless.

        Equation: new device count / original count.
        """
        return self.scaled_devices / self.base_devices

    @property
    def speedup(self) -> float:
        """Baseline elapsed time divided by scaled elapsed time for the fixed job.

        Equation: original time / new time.
        """
        return (self.base_time / self.scaled_time).to("").magnitude

    @property
    def ideal_time(self) -> Quantity:
        """Ideal scaled duration in baseline-time units, assuming linear speedup.

        Equation: original time / device ratio.
        """
        return (self.base_time / self.device_ratio).to(self.base_time.units)

    @property
    def efficiency(self) -> float:
        """Observed speedup divided by device-count growth, dimensionless.

        Equation: speedup / device ratio.
        """
        return self.speedup / self.device_ratio


def _z_two_sided(confidence: float) -> float:
    from statistics import NormalDist

    return NormalDist().inv_cdf(0.5 + confidence / 2)


class ProportionSampleSizeScenario(BaseScenario):
    """A test suite needs enough examples to estimate a pass rate.

    Tighter error limits call for a larger suite. Read ``samples_needed`` for the whole count.
    The requirement peaks when success and failure are equally likely.

    Notes
    -----
    Equation: For rate p and half-width m, round z² p(1 - p)/m² up to a whole sample.

    Assumptions: Independent Bernoulli observations support the normal-approximation precision
    calculation.

    Excludes: Exact coverage for rare events and uncertainty in the planning rate.

    References
    ----------
    Derivation: Set the desired margin equal to the normal critical value times the standard
    error and solve for sample size.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.AccuracyWithinOnePointSampleSize
    >>> value = case.samples_needed
    >>> print(value)
    1825
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    rate: float
    half_width: float  # absolute margin on a fraction
    confidence: float
    published_minimum: Optional[int] = None  # sample count specified by the suite

    @property
    def z(self) -> float:
        """Two-sided standard-normal critical value for the requested confidence.

        Equation: standard normal quantile at (1 + confidence)/2.
        """
        return _z_two_sided(self.confidence)

    @property
    def samples(self) -> float:
        """Sample count before rounding to whole observations.

        Equation: z² p(1 - p) / half-width² for pass rate p.
        """
        return self.z**2 * self.rate * (1 - self.rate) / self.half_width**2

    @property
    def samples_needed(self) -> int:
        """Whole observations needed for the target margin of error.

        Equation: Round the unrounded sample count up.
        """
        from ...physics.statistics import calc_samples_for_half_width

        return calc_samples_for_half_width(self.rate, self.half_width, self.z)


class SameTestSetAccuracyComparisonScenario(BaseScenario):
    """Two models report accuracy on the same test set without saying where they disagree.

    A small lead can hide many wins in both directions. Read ``max_discordant`` for the test
    threshold in items. If it falls below the absolute lead, no possible pattern of disagreements
    reaches significance.

    Notes
    -----
    Equation: The uncorrected McNemar statistic divides the squared net lead in items by the
    number of disagreements.

    Assumptions: Scores use the same items. The independent interval shows what would happen
    with separate samples. The threshold ignores which counts are possible. Disagreements start at
    the absolute lead and increase in pairs, since each extra win needs an offsetting loss. Their
    count cannot exceed either the combined errors or the combined correct answers.

    Excludes: Recovering actual discordant counts from aggregate accuracies alone.

    References
    ----------
    Derivation: Only disagreements change the score difference. Rearrange the test threshold to
    bound their total for a given net difference.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.NinetyFiveAgainstNinetyFourOnSameImages
    >>> value = case.max_discordant
    >>> print(value)
    26
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    n_samples: int
    baseline_accuracy: float
    candidate_accuracy: float
    confidence: float

    @property
    def z(self) -> float:
        """Two-sided standard-normal critical value for the requested confidence.

        Equation: standard normal quantile at (1 + confidence)/2.
        """
        return _z_two_sided(self.confidence)

    @property
    def baseline_errors(self) -> float:
        """Number of errors implied by baseline accuracy before rounding.

        Equation: test size × (1 - baseline accuracy).
        """
        return self.n_samples * (1 - self.baseline_accuracy)

    @property
    def candidate_errors(self) -> float:
        """Number of errors implied by candidate accuracy before rounding.

        Equation: test size × (1 - candidate accuracy).
        """
        return self.n_samples * (1 - self.candidate_accuracy)

    @property
    def baseline_error_sd(self) -> float:
        """Binomial standard deviation of baseline error count, assuming independent items.

        Equation: sqrt(n p(1 - p)) for n items and baseline accuracy p.
        """
        p = self.baseline_accuracy
        return _math.sqrt(self.n_samples * p * (1 - p))

    @property
    def accuracy_difference(self) -> float:
        """Baseline-minus-candidate accuracy difference as a fraction, not percentage points.

        Equation: baseline accuracy - candidate accuracy.
        """
        return self.baseline_accuracy - self.candidate_accuracy

    @property
    def independent_interval(self):
        """Interval for the accuracy gap if the models had used independent test sets.

        Equation: For accuracies a and b, use difference ± z × sqrt((a(1 - a) + b(1 - b))/test
        size).
        """
        from ...physics.statistics import calc_proportion_gap_interval

        return calc_proportion_gap_interval(
            self.baseline_accuracy, self.candidate_accuracy, self.n_samples, self.n_samples, self.z
        )

    @property
    def net_gap(self) -> int:
        """Rounded net number of items correct only for baseline minus only for candidate.

        Equation: Round test size × accuracy difference to the nearest integer.
        """
        return round(self.n_samples * self.accuracy_difference)

    @property
    def chi2_critical(self) -> float:
        """One-degree-of-freedom chi-square threshold formed by squaring the normal critical value.

        Equation: square of the two-sided normal critical value.
        """
        return self.z**2

    @property
    def max_discordant(self) -> int:
        """Algebraic upper bound on disagreements for significance, in items.

        Equation: Round the squared net lead divided by the critical value down.
        """
        from ...physics.statistics import calc_mcnemar_max_discordant

        return calc_mcnemar_max_discordant(self.net_gap, self.chi2_critical)

    @property
    def max_discordant_share(self) -> float:
        """Disagreement threshold as a fraction of the test set.

        Equation: maximum disagreements / test size.
        """
        return self.max_discordant / self.n_samples


class ProxyMetricLatencyScenario(BaseScenario):
    """A translation system keeps more candidate sequences at each decoding step.

    Wider beam search improves the offline score in this example but takes longer. A
    ``budget_ratio`` above one means the search misses the serving deadline.

    Notes
    -----
    Equation: Budget ratio = optimized latency / allowed latency.

    Assumptions: Metric values, widths, and latencies are supplied for the same comparison.

    Excludes: Treating offline score improvement as improved online task outcomes.

    References
    ----------
    Derivation: Divide the new time by the original latency for slowdown, or compare the new
    time directly with the deadline.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.WiderBeamSearchTranslation
    >>> value = case.budget_ratio
    >>> print(f"{value:.3g}")
    2
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    original_metric: float
    optimized_metric: float
    original_width: int  # search width
    optimized_width: int  # search width
    original_latency: Quantity
    optimized_latency: Quantity
    latency_budget: Quantity

    @property
    def metric_gain(self) -> float:
        """Optimized-minus-original offline score in the supplied score units.

        Equation: optimized score - original score.
        """
        return self.optimized_metric - self.original_metric

    @property
    def width_ratio(self) -> float:
        """Optimized search width divided by original width, dimensionless.

        Equation: optimized width / original width.
        """
        return self.optimized_width / self.original_width

    @property
    def slowdown(self) -> float:
        """Optimized latency divided by original latency, dimensionless.

        Equation: optimized latency / original latency.
        """
        return (self.optimized_latency / self.original_latency).to("").magnitude

    @property
    def budget_ratio(self) -> float:
        """Fraction of the latency budget used by the optimized model.

        Equation: optimized latency / time budget.
        """
        return (self.optimized_latency / self.latency_budget).to("").magnitude


class QuantizedAcceptanceGatesScenario(BaseScenario):
    """A team checks an image classifier after switching to integer arithmetic.

    Average accuracy can hold steady while accuracy on difficult images falls. Compare
    ``edge_drop`` with the uncertainty in the floating-point score. The ``edge_half_width`` uses
    only the difficult images and does not bound the paired drop.

    Notes
    -----
    Equation: Point loss = floating-point accuracy - integer accuracy. The subgroup sample size
    is the rounded product of test size and subgroup share.

    Assumptions: Accuracy inputs use percentage points. Subgroup precision uses an
    independent-binomial normal approximation.

    Excludes: Multiple-testing correction, paired disagreement, and certification from point
    estimates.

    References
    ----------
    Derivation: Count the difficult images before estimating uncertainty. Convert their
    percentage score to a fraction for the variance calculation.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.MobileNetV2Int8CameraTrapGates
    >>> value = case.edge_half_width
    >>> print(f"{value:.3g}")
    12.9
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    workload: Workload
    float_top1: float  # accuracy in percent
    int_top1: float  # accuracy in percent
    float_top5: float  # accuracy in percent
    int_top5: float  # accuracy in percent
    float_ece: float  # expected calibration error
    int_ece: float  # expected calibration error
    float_edge: float  # accuracy in percent
    int_edge: float  # accuracy in percent
    accuracy_loss_limit: float  # percentage points
    edge_share: float
    edge_occlusion: float  # fraction of the object hidden
    edge_illuminance: Quantity  # light level in lux
    edge_rotation_deg: float
    confidence_threshold: float  # the deployment acts above this confidence
    test_images: int
    confidence: float

    @property
    def top1_loss(self) -> float:
        """Drop in first-choice accuracy in percentage points.

        Equation: floating-point top-1 score - integer top-1 score.
        """
        return self.float_top1 - self.int_top1

    @property
    def top5_loss(self) -> float:
        """Drop in top-five accuracy in percentage points.

        Equation: floating-point top-5 score - integer top-5 score.
        """
        return self.float_top5 - self.int_top5

    @property
    def edge_drop(self) -> float:
        """Accuracy lost on difficult images, in percentage points.

        Equation: floating-point subgroup score - integer subgroup score.
        """
        return self.float_edge - self.int_edge

    @property
    def ece_ratio(self) -> float:
        """Quantized calibration error divided by float calibration error, dimensionless.

        Equation: integer calibration error / floating-point calibration error.
        """
        return self.int_ece / self.float_ece

    @property
    def edge_images(self) -> int:
        """Rounded count of edge-subgroup test images from subgroup share times test count.

        Equation: Round subgroup share × test size to the nearest image.
        """
        return round(self.edge_share * self.test_images)

    @property
    def edge_half_width(self) -> float:
        """Margin of error for floating-point accuracy on difficult images, in percentage points.

        Equation: For floating-point subgroup fraction p, convert z × sqrt(p(1 - p)/subgroup
        count) to percentage points.
        """
        from ...physics.statistics import calc_proportion_half_width

        return 100 * calc_proportion_half_width(self.float_edge / 100, self.edge_images, _z_two_sided(self.confidence))


class ArgumentConfidenceScenario(BaseScenario):
    """A safety claim needs every premise or can stand on any independent line of evidence.

    Adding a required premise makes ``conjunction`` smaller when that premise is uncertain.
    Adding another sufficient line of evidence raises ``multilegged`` because all lines must
    fail to leave the claim unsupported.

    Notes
    -----
    Equation: Multiply premise probabilities when all must hold. For alternatives, subtract the
    product of failure probabilities from one.

    Assumptions: Premise confidence and sufficient-leg confidence are stipulated probabilities
    with the specified independence structure.

    Excludes: Empirical validation of those probabilities and a formal safety guarantee.

    References
    ----------
    Derivation: An alternative argument fails only if every sufficient line of evidence fails.
    Independence lets their failure probabilities multiply.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.SafetyArgumentConfidence
    >>> value = case.conjunction
    >>> print(f"{value:.3g}")
    0.904
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    premise_confidence: float
    premises: int
    leg_confidence: float
    legs: int = 2  # independently sufficient arguments

    @property
    def conjunction(self) -> float:
        """Probability that every independent premise holds.

        Equation: premise confidence raised to the number of premises.
        """
        from ...physics import calc_conjunctive_confidence

        return calc_conjunctive_confidence([self.premise_confidence] * self.premises)

    @property
    def multilegged(self) -> float:
        """Probability that at least one independent argument holds.

        Equation: 1 - (1 - confidence per sufficient argument)^number of arguments.
        """
        from ...physics import calc_multilegged_confidence

        return calc_multilegged_confidence([self.leg_confidence] * self.legs)


class SubgroupEvaluationBudgetScenario(BaseScenario):
    """A team needs a precise accuracy estimate for a rare group.

    Read ``samples_needed`` for the group size that gives the desired precision. With random
    sampling, rarer groups take more draws to reach the separate target in ``target_per_group``. A
    gap between groups carries sampling error from both sides.

    Notes
    -----
    Equation: For rate p and margin m, round z² p(1 - p)/m² up. Double the variance before
    rounding for a gap between equal groups.

    Assumptions: Samples are independent Bernoulli observations. Equal-size groups and the
    declared rate underlie gap planning.

    Excludes: A guaranteed subgroup yield from random sampling, exact small-sample coverage, and
    cluster-sampling design effects.

    References
    ----------
    Derivation: A random draw belongs to the group with probability equal to its share. Divide
    the target count by that probability.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> scenario = Scenarios.OnePercentGroupEvaluationBudget
    >>> value = scenario.z
    >>> round(float(value), 3)
    1.96
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    rate: float = 0.5
    half_width: float  # absolute margin on a fraction
    confidence: float
    group_share: float
    target_per_group: int
    gap_half_width: Optional[float] = None  # absolute margin on a fraction

    @property
    def z(self) -> float:
        """Two-sided standard-normal quantile for the requested confidence, dimensionless.

        Equation: standard normal quantile at (1 + confidence)/2.
        """
        from statistics import NormalDist

        return NormalDist().inv_cdf(0.5 + self.confidence / 2)

    @property
    def variance(self) -> float:
        """Variance of a single pass or fail outcome, dimensionless.

        Equation: p(1 - p) for planning rate p.
        """
        return self.rate * (1 - self.rate)

    @property
    def samples_needed(self) -> int:
        """Whole observations needed for the target margin of error.

        Equation: Round z² × variance / half-width² up.
        """
        from ...physics.statistics import calc_samples_for_half_width

        return calc_samples_for_half_width(self.rate, self.half_width, self.z)

    @property
    def random_collection(self) -> float:
        """Expected draws to collect the target number of subgroup examples.

        Equation: ``target_per_group`` / population share. To plan for the calculated margin,
        divide ``samples_needed`` by the same share.
        """
        return self.target_per_group / self.group_share

    @property
    def random_multiple(self) -> float:
        """Expected draws per example from the target group.

        Equation: reciprocal of the group's population share.
        """
        return self.random_collection / self.target_per_group

    def gap_samples_per_group(self, half_width: Optional[float] = None) -> int:
        """Observations per group needed for the chosen margin on the difference.

        Equation: Use twice the single-group variance in the sample formula at the chosen gap
        half-width and round up. None uses ``gap_half_width``.
        """
        from ...physics.fairness import calc_gap_samples_per_group

        return calc_gap_samples_per_group(self.rate, self.gap_half_width if half_width is None else half_width, self.z)

    def gap_half_width_at(self, n_per_group: int) -> float:
        """Margin of error on the rate difference for a given count per group.

        Equation: z × sqrt(2 × variance / samples per group).
        """
        from ...physics.statistics import calc_proportion_gap_se

        return self.z * calc_proportion_gap_se(self.rate, self.rate, n_per_group, n_per_group)


class EqualOpportunityPriceScenario(BaseScenario):
    """A lender lowers a threshold to approve more borrowers who would repay.

    Matching another group's true positive rate also lets more defaults through in this case.
    The ``net_change`` weighs new repayment margins against added losses per applicant. The
    population average dilutes that change by the group's share.

    Notes
    -----
    Equation: Net change = extra repaid loans per applicant × margin - extra defaults per
    applicant × loss.

    Assumptions: The TPR target and added FPR are supplied jointly, with fixed base rates and
    monetary outcomes.

    Excludes: Estimating an ROC frontier, downstream behavioral changes, and a policy judgment
    about the acceptability of the tradeoff.

    References
    ----------
    Derivation: Weight each change in approvals by the fraction who would repay or default and
    the corresponding dollar outcome.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> scenario = Scenarios.CreditServiceEqualOpportunityPrice
    >>> value = scenario.base_rate
    >>> round(float(value), 3)
    0.5
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    confusion: GroupConfusionScenario
    group: str
    reference_group: str
    repay_margin: Quantity  # USD earned per repaid loan
    default_loss: Quantity  # USD lost per default
    fpr_increase: float  # absolute increase in false positive rate

    @property
    def base_rate(self) -> float:
        """Positive-label fraction for the selected group from the confusion-matrix scenario.

        Equation: applicants who would repay / applicants in the group.
        """
        return self.confusion.base_rate(self.group)

    @property
    def tpr_before(self) -> float:
        """Selected group's current true-positive rate, dimensionless.

        Equation: approved repayers / all would-be repayers in the group.
        """
        return self.confusion.tpr(self.group)

    @property
    def tpr_after(self) -> float:
        """Reference group's true-positive rate used as the selected group's target.

        Equation: approved repayers / all would-be repayers in the reference group.
        """
        return self.confusion.tpr(self.reference_group)

    @property
    def fpr_before(self) -> float:
        """Selected group's current false-positive rate, dimensionless.

        Equation: approved defaulters / all would-be defaulters in the group.
        """
        return self.confusion.fpr(self.group)

    @property
    def tpr_gap(self) -> float:
        """Target minus current true-positive rate, in fractional rate units.

        Equation: target true positive rate - current true positive rate.
        """
        return self.tpr_after - self.tpr_before

    @property
    def baseline_utility(self) -> Quantity:
        """Expected USD per applicant from repaid true positives less losses on false positives.

        Equation: repayment share × approval rate among repayers × margin minus default share ×
        approval rate among defaulters × loss.
        """
        p = self.base_rate
        return self.tpr_before * p * self.repay_margin - self.fpr_before * (1 - p) * self.default_loss

    @property
    def added_repaid_value(self) -> Quantity:
        """Additional USD per applicant from the TPR increase at the same base rate.

        Equation: true positive rate increase × repayment share × margin.
        """
        return self.tpr_gap * self.base_rate * self.repay_margin

    @property
    def added_default_cost(self) -> Quantity:
        """Additional USD per applicant from the supplied FPR increase among negative-label
        applicants.

        Equation: false positive rate increase × default share × loss per default.
        """
        return self.fpr_increase * (1 - self.base_rate) * self.default_loss

    @property
    def net_change(self) -> Quantity:
        """Additional repaid-loan value minus additional default loss, in USD per applicant.

        Equation: extra margin - extra loss.
        """
        return self.added_repaid_value - self.added_default_cost

    @property
    def utility_after(self) -> Quantity:
        """Baseline utility plus modeled change, in USD per applicant.

        Equation: baseline utility + net change.
        """
        return self.baseline_utility + self.net_change

    @property
    def loss_fraction(self) -> float:
        """Negative utility change divided by nonzero baseline utility, dimensionless.

        Equation: negative net change / baseline utility.
        """
        return (-self.net_change / self.baseline_utility).to("").magnitude

    @property
    def group_share(self) -> float:
        """Selected group's applicant share from the confusion-matrix scenario.

        Equation: applicants in the group / all applicants.
        """
        return self.confusion.share(self.group)

    @property
    def population_average_loss(self) -> Quantity:
        """Loss in USD per applicant averaged across all groups.

        Equation: group share × loss per group applicant.
        """
        return -self.net_change * self.group_share


class BiasFeedbackScenario(BaseScenario):
    """A model learns from decisions that affect which outcomes become visible.

    A small gap can grow each time the team retrains. Read ``breach_cycle`` for the first
    scheduled check at or above the limit. Sampling missing outcomes can leave a much smaller
    gap at that same check.

    Notes
    -----
    Equation: Gap after k cycles = launch gap × (next gap / launch gap)^k.

    Assumptions: The gap and gate use percentage points. For ``crossing`` and ``breach_cycle``,
    the gap must start positive and below the gate, then grow by a constant factor greater than
    one. A stable or shrinking gap below the gate never reaches it, so the calculation raises
    ``ValueError``.

    Excludes: A causal feedback model, saturation, sampling uncertainty, and assurance that the
    fitted factor persists.

    References
    ----------
    Derivation: A constant multiplier turns the starting gap into a geometric sequence. Take
    logarithms to locate the crossing.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> scenario = Scenarios.CreditServiceBiasFeedback
    >>> value = scenario.factor
    >>> round(float(value), 3)
    1.1
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    launch_gap: float  # disparity in percentage points
    next_audit_gap: float  # disparity in percentage points
    gate: float  # disparity in percentage points
    sampled_factor: float  # the refit factor once censored outcomes are sampled
    unmitigated_gap: float  # disparity in percentage points
    horizon_cycles: int

    @property
    def factor(self) -> float:
        """Multiplicative per-cycle disparity factor fitted from the first two audits.

        Equation: next observed gap / launch gap.
        """
        return self.next_audit_gap / self.launch_gap

    @property
    def crossing(self) -> float:
        """Continuous cycle index at which geometric disparity reaches the gate.

        Equation: ln(gate / launch gap) / ln(growth factor).
        """
        from ...physics.fairness import calc_cycles_to_gate

        return calc_cycles_to_gate(self.launch_gap, self.factor, self.gate)

    @property
    def breach_cycle(self) -> int:
        """Ceiling of the continuous gate-crossing index, including equality with the gate.

        Equation: Round the continuous crossing time up to a whole cycle.
        """
        return ceil_count(self.crossing)

    def gap_at(self, cycles: int, factor: Optional[float] = None) -> float:
        """Disparity in percentage points after ``cycles`` under the chosen multiplicative factor.

        Equation: launch gap × chosen factor^cycles. None uses the fitted
        factor; zero removes the gap.
        """
        from ...physics.fairness import calc_feedback_disparity

        return calc_feedback_disparity(self.launch_gap, self.factor if factor is None else factor, cycles)

    @property
    def gap_at_breach(self) -> float:
        """Fitted disparity at the integer gate-crossing cycle, in percentage points.

        Equation: launch gap × fitted factor^breach cycle.
        """
        return self.gap_at(self.breach_cycle)

    @property
    def unmitigated_at_horizon(self) -> float:
        """Unmitigated launch gap compounded through the horizon, in percentage points.

        Equation: unmitigated starting gap × fitted factor^horizon cycles.
        """
        from ...physics.fairness import calc_feedback_disparity

        return calc_feedback_disparity(self.unmitigated_gap, self.factor, self.horizon_cycles)

    @property
    def sampled_gap_at_breach(self) -> float:
        """Gap in percentage points with sampling at the original crossing cycle.

        Equation: launch gap × alternative factor^original breach cycle.
        """
        return self.gap_at(self.breach_cycle, self.sampled_factor)


class ExplorationExposureScenario(BaseScenario):
    """A recommender reserves some slots to try unfamiliar items.

    More exploration displaces regular recommendations. The daily count in
    ``explore_impressions`` can be large even when each person sees little of the catalog.
    Repeating an item still uses a slot.

    Notes
    -----
    Equation: Daily impressions are ``users × slots_per_user``, and expected exploration slots
    multiply by explore_share.

    Assumptions: Exposure accounting treats slots as opportunities, with a fixed exploration
    share.

    Excludes: Counting distinct items, tracking how often each repeats, assessing recommendation
    quality and comparing exposure across users.

    References
    ----------
    Derivation: Count every displayed slot once, then apply the probability that the slot goes
    to exploration.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> scenario = Scenarios.RecommenderExplorationExposure
    >>> value = scenario.impressions
    >>> round(float(value), 3)
    200000000.0
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    daily_users: int
    slots_per_user: int
    catalog_items: int
    explore_share: float

    @property
    def impressions(self) -> int:
        """Total daily recommendation slots, users times slots per user.

        Equation: daily users × slots per user.
        """
        return self.daily_users * self.slots_per_user

    @property
    def catalog_coverage(self) -> float:
        """Daily slots per user as a fraction of catalog size, counting repeats.

        Equation: slots per user / catalog size.
        """
        return self.slots_per_user / self.catalog_items

    @property
    def explore_impressions(self) -> float:
        """Expected number of daily slots used to try unfamiliar items.

        Equation: daily impressions × exploration share.
        """
        return self.impressions * self.explore_share


class AccuracyFrontierScenario(BaseScenario):
    """A team compares classifiers on accuracy and the gap between groups.

    The example curve rewards allowing more disparity, but the gains taper off. Use ``point`` to
    compare named choices. Near the plateau a large reduction in the gap can cost little
    accuracy.

    Notes
    -----
    Equation: Accuracy = floor + span × (1 - exp(-rate × disparity)) and named points index
    supplied disparities.

    Assumptions: The curve is an illustrative functional form, not a fit to measured accuracy or
    disparity.

    Excludes: Evidence that a deployed classifier can realize these points or that the curve is
    a universal fairness frontier.

    References
    ----------
    Derivation: The remaining distance to the accuracy ceiling shrinks exponentially as the
    allowed disparity grows.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> scenario = Scenarios.FairnessAccuracyFrontierSketch
    >>> value = scenario.point(next(iter(scenario.candidates)))
    >>> type(value).__name__
    'tuple'
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    floor: float  # accuracy at zero disparity
    span: float  # maximum additional accuracy
    rate: float  # decay per unit of disparity
    candidates: Dict[str, float]

    def accuracy(self, disparity):
        """Accuracy fraction at each chosen level of disparity.

        Equation: floor + span × (1 - exp(-rate × disparity)).
        """
        import numpy as np

        return self.floor + self.span * (1 - np.exp(-self.rate * np.asarray(disparity)))

    def point(self, name: str):
        """Named candidate's disparity and constructed dimensionless accuracy.

        Equation: Pair the named disparity with the curve value at that disparity.
        """
        x = self.candidates[name]
        return x, float(self.accuracy(x))

    def disparity_ratio(self, worse: str, better: str) -> float:
        """Named worse candidate's disparity divided by the nonzero better candidate's disparity.

        Equation: worse candidate's gap / better candidate's gap.
        """
        return self.candidates[worse] / self.candidates[better]


class DriftConfirmationScenario(BaseScenario):
    """A monitor suspects accuracy has fallen and waits for labeled outcomes.

    A smaller drop takes more labels to confirm at the same power. Use ``outcomes_needed`` to
    plan the test and ``collection_time_for`` to price that count in time. The default
    collection clock uses a separate evidence budget.

    Notes
    -----
    Equation: Required labels equal the squared ratio of the weighted sum of outcome standard
    deviations to the drop. Divide labels by arrival rate for elapsed time.

    Assumptions: Labels arrive at fixed named rates and outcome observations satisfy the
    independent binomial planning approximation.

    Excludes: Sequential testing corrections, labeling delay distributions, and proof the policy
    evidence budget meets the computed floor.

    References
    ----------
    Derivation: Weight the baseline spread by the confidence quantile and the reduced-rate
    spread by the power quantile before solving for the count.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> scenario = Scenarios.LabeledOutcomeDriftConfirmation
    >>> value = scenario.z_alpha
    >>> round(float(value), 3)
    1.96
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    baseline_accuracy: float
    drop: float  # absolute decline in accuracy fraction
    confidence: float
    power: float
    evidence_budget: int  # labels required by policy
    label_rates: Dict[str, Quantity]  # labels per unit time by collection method
    compared_drops: Optional[List[float]] = None

    @property
    def z_alpha(self) -> float:
        """Two-sided normal quantile for the confidence, dimensionless.

        Equation: standard normal quantile at (1 + confidence)/2.
        """
        from statistics import NormalDist

        return NormalDist().inv_cdf(1 - (1 - self.confidence) / 2)

    @property
    def z_beta(self) -> float:
        """Normal quantile for the detection power, dimensionless.

        Equation: standard normal quantile at the requested power.
        """
        from statistics import NormalDist

        return NormalDist().inv_cdf(self.power)

    def outcomes_needed(self, drop: Optional[float] = None) -> float:
        """Labeled outcomes needed to detect the drop before rounding.

        Equation: For baseline a and reduced rate b, square (z_alpha sqrt(a(1 - a)) + z_beta
        sqrt(b(1 - b))) / (a - b).
        """
        from ...physics.statistics import calc_one_proportion_sample_size

        d = self.drop if drop is None else drop
        return calc_one_proportion_sample_size(
            self.baseline_accuracy, self.baseline_accuracy - d, self.z_alpha, self.z_beta
        )

    def collection_time(self, rate: str) -> Quantity:
        """Seconds to collect the policy evidence budget at a named rate.

        Equation: evidence budget / labels per second.
        """
        return (self.evidence_budget / self.label_rates[rate]).to_base_units()

    def collection_time_for(self, samples: float, rate: str) -> Quantity:
        """Seconds to collect the requested number of labels.

        Equation: requested samples / labels per second.
        """
        return (samples / self.label_rates[rate]).to_base_units()


class DetectionDelayLossScenario(BaseScenario):
    """A service loses value while an accuracy drop goes unnoticed.

    Earlier detection shortens the time spent at lower quality. The ``annual_savings`` depend on
    how often the incident recurs. The loss ratio alone says nothing about the dollars saved.

    Notes
    -----
    Equation: Loss is annual value times quality drop times the fraction of a year spent
    undetected and incident frequency scales savings.

    Assumptions: Value accrues uniformly and each incident has the same constant quality loss.

    Excludes: Compounding, overlapping incidents, recovery costs, and uncertainty in the
    declared annual value.

    References
    ----------
    Derivation: Uniform value accrual makes lost value proportional to time spent at reduced
    quality.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> scenario = Scenarios.RecommenderDetectionDelayLoss
    >>> value = scenario.slow_loss
    >>> str(value.units)
    'USD'
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    annual_value: Quantity  # one year's value
    quality_drop: float  # fraction of value lost
    slow_detection: Quantity
    fast_detection: Quantity
    incidents_per_year: float

    def loss(self, delay: Quantity) -> Quantity:
        """USD lost while the fault persists for ``delay`` under a constant value-loss rate.

        Equation: annual value × quality drop × fraction of a year undetected.
        """
        from ...physics.economics import calc_detection_delay_loss

        return calc_detection_delay_loss(self.annual_value, self.quality_drop, delay).to("USD")

    @property
    def slow_loss(self) -> Quantity:
        """Per-incident USD loss under the slower detection duration.

        Equation: annual value × quality drop × slow delay in years.
        """
        return self.loss(self.slow_detection)

    @property
    def fast_loss(self) -> Quantity:
        """Per-incident USD loss under the faster detection duration.

        Equation: annual value × quality drop × fast delay in years.
        """
        return self.loss(self.fast_detection)

    @property
    def savings_per_incident(self) -> Quantity:
        """Slow minus fast loss, in USD per incident.

        Equation: slow loss - fast loss.
        """
        return self.slow_loss - self.fast_loss

    @property
    def annual_savings(self) -> Quantity:
        """Expected USD saved in a year at the supplied incident frequency.

        Equation: savings per incident × incidents per year.
        """
        return (self.savings_per_incident * self.incidents_per_year).to("USD")

    @property
    def full_year_loss(self) -> Quantity:
        """USD lost if the quality drop persisted for an entire year.

        Equation: annual value × quality drop.
        """
        return (self.annual_value * self.quality_drop).to("USD")

    @property
    def slow_over_fast(self) -> float:
        """Ratio of slow-detection to nonzero fast-detection loss, dimensionless.

        Equation: slow loss / fast loss.
        """
        return (self.slow_loss / self.fast_loss).to("").magnitude


class RetrainingIntervalScenario(BaseScenario):
    """A team pays to refresh a model as its predictions go stale.

    Frequent refreshes cost more to run, while long intervals expose more queries to errors. At
    ``optimal_interval`` the average daily losses from stale answers match daily retraining
    expense. Paying more for a run pushes the optimum later.

    Notes
    -----
    Equation: Daily cost = run cost / interval + staleness slope × interval / 2.

    Assumptions: Exponential accuracy decay is linearized locally, each retrain resets quality,
    and run cost is fixed.

    Excludes: Nonlinear long-interval drift, retraining duration, concurrent serving
    interference, and adaptation effectiveness uncertainty.

    References
    ----------
    Derivation: The loss rate rises from zero in a straight line. Its average is half the ending
    rate. Balance that average against run cost per day.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> scenario = Scenarios.RankingRetrainingInterval
    >>> value = scenario.staleness_slope
    >>> str(value.units)
    'USD/d²'
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    drift: AccuracyDecayScenario
    query_rate: Quantity  # queries per day
    value_per_query: Quantity  # USD per query for a unit change in accuracy fraction
    run_cost: Quantity  # USD per retraining run
    footprint: Optional[Any] = None  # ReleaseFootprintScenario (retraining accelerators and time)
    accelerator_price: Optional[Quantity] = None  # USD per accelerator-hour
    compared_intervals: Optional[List[Quantity]] = None
    scheduled_interval: Optional[Quantity] = None

    @property
    def staleness_slope(self) -> Quantity:
        """Daily increase in daily loss as the model ages, in USD per day squared.

        Equation: daily queries × value per query × initial accuracy × daily decay rate.
        """
        from ...physics.economics import calc_staleness_slope

        return calc_staleness_slope(
            self.query_rate, self.value_per_query, self.drift.initial_accuracy, self.drift.decay_rate
        ).to("USD/day**2")

    @property
    def optimal_interval(self) -> Quantity:
        """Days between refreshes that minimize average daily cost.

        Equation: sqrt(2 × cost per run / staleness slope).
        """
        from ...physics.economics import calc_optimal_retraining_interval

        return calc_optimal_retraining_interval(self.run_cost, self.staleness_slope).to("day")

    def cost_rate(self, interval: Quantity) -> Quantity:
        """Average daily cost of retraining and stale answers, in USD per day.

        Equation: cost per run / interval + staleness slope × interval / 2.
        """
        from ...physics.economics import calc_retraining_cost_rate

        return calc_retraining_cost_rate(interval, self.run_cost, self.staleness_slope).to("USD/day")

    @property
    def compute_cost(self) -> Quantity:
        """USD compute portion of one retraining run, device-hours times accelerator-hour price.

        Equation: accelerator-hours per run × price per accelerator-hour.
        """
        return (self.footprint.retrain_accelerator_hours * self.accelerator_price).to("USD")

    @property
    def compute_share(self) -> float:
        """Compute cost divided by full run cost, dimensionless.

        Equation: compute cost / total run cost.
        """
        return (self.compute_cost / self.run_cost).to("").magnitude


class SegmentAccuracyScenario(BaseScenario):
    """A service handles traffic from groups with different accuracies.

    Busy groups have more influence on ``overall_accuracy``. A shift toward easier traffic can
    lift the average without improving any group's model. Check ``worst_segment`` separately.

    Notes
    -----
    Equation: Overall accuracy sums traffic_share[k] × accuracy[k] and the worst segment
    minimizes the declared accuracy mapping.

    Assumptions: The two mappings use matching keys and traffic shares sum to one when
    interpreting the weighted sum as population accuracy.

    Excludes: Automatic share normalization, uncertainty intervals, and changes in segment
    traffic mix.

    References
    ----------
    Derivation: Each group's share times its accuracy gives the fraction of all traffic answered
    correctly in that group.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> scenario = Scenarios.RecommendationAccuracyByDevice
    >>> value = scenario.total_share
    >>> round(float(value), 3)
    1.0
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    traffic_shares: Dict[str, float]
    accuracies: Dict[str, float]

    @property
    def total_share(self) -> float:
        """Sum of traffic fractions before any normalization.

        Equation: Add the traffic fractions without rescaling.
        """
        return sum(self.traffic_shares.values())

    @property
    def overall_accuracy(self) -> float:
        """Sum of traffic share times accuracy by matching segment key, dimensionless.

        Equation: Sum traffic fraction × accuracy over segments in the traffic table.
        """
        return sum(self.traffic_shares[k] * self.accuracies[k] for k in self.traffic_shares)

    @property
    def worst_segment(self) -> str:
        """Segment key with the smallest accuracy, preserving mapping tie order.

        Equation: Choose the first minimum in the accuracy table.
        """
        return min(self.accuracies, key=self.accuracies.get)
