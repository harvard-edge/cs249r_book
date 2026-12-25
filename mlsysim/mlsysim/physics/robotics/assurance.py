"""What operating hours and trial outcomes tell us about a robot's reliability.

Start with the unit of observation. If a robot runs continuously, calc_empirical_testing_exposure
gives the hours needed to bound events per hour. If each attempt either succeeds or fails,
calc_clopper_pearson_lower_bound gives a lower bound on the chance of success. The rule of
three gives a quick estimate for rare failures when every attempt succeeds.

An event model connects a mission's duration to its chance of failure. The shield model
adds the rate of hazards that escape interception to the rate introduced by the hardware.
"""

from __future__ import annotations

import math
from decimal import Decimal, localcontext

from mlsysim.core.units import ureg
from mlsysim.core._validation import validate_at_least, validate_nonnegative, validate_positive


def calc_empirical_testing_exposure(target_hazard_rate, confidence: float = 0.95):
    """Compute zero-event exposure for a one-sided Poisson rate bound.

    Even at the target rate, a short test can easily finish without an event. Run long enough
    that this outcome would be rare if the rate were at the target.

    Parameters
    ----------
    target_hazard_rate : Quantity or float
        Positive target event rate; plain floats mean events per hour.
    confidence : float, optional
        One-sided confidence in (0, 1), default 0.95.

    Returns
    -------
    Quantity
        Required modeled failure-free operating exposure in hours.

    Notes
    -----
    Equation: exposure = -log(1 - confidence) / target_hazard_rate.

    Assumptions: A homogeneous Poisson process and complete event observation over
    accumulated exposure.

    Excludes: Nonstationary hazards, dependent exposure, unobserved failures, and safety
    certification.

    Under a Poisson failure arrival process with constant rate lambda, the probability
    of observing zero failures over total exposure duration T is P(0) = exp(-lambda * T).
    To claim lambda <= lambda_target at statistical confidence C = 1 - alpha:
        exp(-lambda_target * T) <= 1 - C  ==>  T >= -ln(1 - C) / lambda_target

    For 95% confidence (C = 0.95):
        -ln(0.05) ≈ 2.99573  ==>  T ≈ 3.0 / lambda_target

    Source: NIST/SEMATECH e-Handbook of Statistical Methods, Sec. 8.3.1.1 (see References).

    References
    ----------
    Derivation: Invert the zero-count likelihood ``exp(-rate*exposure)`` at the one-sided tail
    probability.

    NIST/SEMATECH e-Handbook of Statistical Methods, Sec. 8.3.1.1, "Exponential life
    distribution (or HPP model) tests", Test Length Guide Table, row r = 0.
    https://www.itl.nist.gov/div898/handbook/apr/section3/apr311.htm
    (bibliography key: guthrie2020nisthandbook). The row's factors 0.693 to 3.00 at 50 to
    95 percent confidence equal -ln(1 - C); multiply by the target mean time between
    failures to get the test length.
    Kalbfleisch and Prentice, The Statistical Analysis of Failure Time Data, Wiley, 2002,
    is a general text on failure-time analysis. Littlewood and Wright (1997) state the
    per-demand result and are cited at ``calc_zero_failure_sample_size``.

    Examples
    --------
    >>> from mlsysim.physics.robotics.assurance import calc_empirical_testing_exposure
    >>> from mlsysim.core.units import ureg
    >>> a = calc_empirical_testing_exposure(1 / ureg.hour)
    >>> b = calc_empirical_testing_exposure(2 / ureg.hour)
    >>> assert a == 2 * b
    """
    import math

    if not (0.0 < confidence < 1.0):
        raise ValueError(f"confidence must be in (0, 1), got {confidence}")

    if hasattr(target_hazard_rate, "magnitude"):
        rate_per_hr = target_hazard_rate.to(1 / ureg.hour).magnitude
    else:
        rate_per_hr = float(target_hazard_rate)

    validate_positive(rate_per_hr, "target_hazard_rate")

    factor = -math.log1p(-confidence)
    hours = factor / rate_per_hr
    return hours * ureg.hour


def calc_clopper_pearson_zero_failure_bound(n_trials: int, confidence: float = 0.95) -> float:
    """Compute a one-sided success-probability bound after no failures.

    At the lower bound, a robot would pass the whole run as often as the allowed tail
    probability. A longer streak rules out more low success probabilities.

    Parameters
    ----------
    n_trials : int
        Positive number of independent successful Bernoulli trials.
    confidence : float, optional
        One-sided confidence in (0, 1), default 0.95; caller must supply a valid
        probability.

    Returns
    -------
    float
        Dimensionless lower confidence limit on success probability.

    Notes
    -----
    Equation: success_lower = ``(1 - confidence)**(1 / n_trials)``.

    Assumptions: Independent trials with a common success probability and no observed
    failures.

    Excludes: Distribution shift, trial dependence, and a deterministic reliability
    guarantee.

    Equation:
        p_L = (1 - C)^(1 / n)

    References
    ----------
    Clopper and Pearson (1934), Biometrika 26(4). Section 1, p. 406, Eq. (5) and Fig. 1. With all
    trials successful, only the final term remains. Take the nth root of the one-sided tail
    probability.
    https://barestatistics.nl/uploads/1/1/7/9/11797954/clopper__pearson_1934.pdf#page=1

    NIST/SEMATECH e-Handbook, Section 7.2.4.1, step 2, gives the two-sided counterpart.
    https://www.itl.nist.gov/div898/handbook/prc/section2/prc241.htm
    (bibliography key: guthrie2020nisthandbook).

    Examples
    --------
    >>> from mlsysim.physics.robotics.assurance import calc_clopper_pearson_zero_failure_bound
    >>> from mlsysim.core.units import ureg
    >>> low = calc_clopper_pearson_zero_failure_bound(10)
    >>> high = calc_clopper_pearson_zero_failure_bound(20)
    >>> assert 0 < low < high < 1
    """
    validate_at_least(n_trials, 1, "n_trials")
    if not (0.0 < confidence < 1.0):
        raise ValueError(f"confidence must be in (0, 1), got {confidence}")
    alpha = 1.0 - confidence
    return float(alpha ** (1.0 / n_trials))


def _zero_failure_trials_for_rate(failure_rate: float, confidence: float) -> int:
    """Invert the all-success probability for the supplied per-trial failure rate."""
    if not 0 < failure_rate < 1 or not 0 < confidence < 1:
        raise ValueError("failure rate and confidence must be in (0, 1)")
    # Both forming 1-p and rounding the final, potentially large, trial
    # count need digits at the scale of p. Preserve the supplied float.
    p = Decimal.from_float(float(failure_rate))
    c = Decimal.from_float(float(confidence))
    with localcontext() as context:
        context.prec = 64 + 2 * max(0, -p.adjusted(), -c.adjusted())
        survival = 1 - p
        alpha = 1 - c
        count = max(1, math.ceil(alpha.ln() / survival.ln()))
        if count > 1 and survival ** (count - 1) <= alpha:
            return count - 1
        return count + int(survival ** count > alpha)


def calc_zero_failure_sample_size(target_lower_bound: float, confidence: float = 0.95) -> int:
    """Size an all-success sample for a binomial lower confidence limit.

    A higher success target makes a perfect run more likely at the target. It takes a longer run
    to make that result rare enough to support the claim.

    Parameters
    ----------
    target_lower_bound : float
        Desired success-probability lower limit in (0, 1).
    confidence : float, optional
        One-sided confidence in (0, 1), default 0.95; caller must supply a valid
        probability.

    Returns
    -------
    int
        Minimum integer count of failure-free trials under the model.

    Notes
    -----
    Equation: n = ceil(log(1-confidence) / log(target_lower_bound)).

    Assumptions: Independent identically distributed Bernoulli trials, all successful.

    Excludes: Trials with failures, heterogeneous hazards, and certification of future
    operation.

    Equation:
        n = ceil(ln(1 - C) / ln(p_L))

    References
    ----------
    Derivation: Invert the all-success binomial endpoint p_lower = ``(1-confidence)**(1/n)``,
    then round upward to a trial count.

    Littlewood and Wright (1997), "Some Conservative Stopping Rules for the Operational
    Testing of Safety-Critical Software." IEEE Transactions on Software Engineering 23(11),
    673-683. https://doi.org/10.1109/32.637384, Introduction: 4603 failure-free demands give
    a 99 percent bound on a probability of failure on demand of 1e-3. This function returns
    4603 for a target of 0.999 at 0.99 confidence.

    Examples
    --------
    >>> from mlsysim.physics.robotics.assurance import calc_zero_failure_sample_size
    >>> from mlsysim.core.units import ureg
    >>> n = calc_zero_failure_sample_size(0.9)
    >>> assert isinstance(n, int) and n > 0
    """
    if not (0.0 < target_lower_bound < 1.0):
        raise ValueError("target_lower_bound must be in (0, 1).")
    if not (0.0 < confidence < 1.0):
        raise ValueError(f"confidence must be in (0, 1), got {confidence}")
    # If the logarithm ratio is near an integer, rounding it down can leave
    # the claimed confidence unsupported by the selected number of trials.
    estimate = math.log1p(-confidence) / math.log(target_lower_bound)
    if abs(estimate - round(estimate)) > 2 * math.ulp(estimate):
        return math.ceil(estimate)
    with localcontext() as context:
        context.prec = 80
        target = Decimal.from_float(float(target_lower_bound))
        alpha = 1 - Decimal.from_float(float(confidence))
        n = max(1, math.ceil(alpha.ln() / target.ln()))
        if n > 1 and target ** (n - 1) <= alpha:
            return n - 1
        return n + int(target**n > alpha)


def calc_shielded_system_hazard_rate(brain_hazard_rate, shield_coverage: float, shield_hw_failure_rate=None):
    """Combine residual brain hazards with a shield failure rate.

    Coverage removes a fraction of the controller's hazardous actions. Even perfect interception
    leaves the hazards due to hardware failures.

    Parameters
    ----------
    brain_hazard_rate : Quantity
        Positive unshielded event rate in inverse time.
    shield_coverage : float
        Fraction of brain hazards intercepted, in [0, 1].
    shield_hw_failure_rate : Quantity, optional
        Nonnegative additive hardware hazard rate; None means zero.

    Returns
    -------
    Quantity
        Modeled total hazardous-event rate per hour.

    Notes
    -----
    Equation: system_rate = ``brain_rate*(1-shield_coverage)`` + hardware_rate.

    Assumptions: Coverage is a stable fraction of hazardous events and the hardware
    contribution is additive.

    Excludes: Common-cause failures, dependence, hazard severity, and proof of shield
    coverage.

    Equation:
        p_sys = p_brain * (1 - c_shield) + p_hw

    References
    ----------
    Derivation: Partition brain events into intercepted and residual events, then add the
    stipulated hardware-event stream.

    Examples
    --------
    >>> from mlsysim.physics.robotics.assurance import calc_shielded_system_hazard_rate
    >>> from mlsysim.core.units import ureg
    >>> rate = calc_shielded_system_hazard_rate(1 / ureg.hour, 1.0)
    >>> assert rate.magnitude == 0
    """
    validate_positive(brain_hazard_rate, "brain_hazard_rate")
    if not (0.0 <= shield_coverage <= 1.0):
        raise ValueError("shield_coverage must be between 0 and 1.")

    p_brain = brain_hazard_rate.to(1.0 / ureg.hour)
    p_hw = (0.0 / ureg.hour) if shield_hw_failure_rate is None else shield_hw_failure_rate.to(1.0 / ureg.hour)

    validate_nonnegative(p_hw, "shield_hw_failure_rate")
    p_sys = p_brain * (1.0 - shield_coverage) + p_hw
    return p_sys.to(1.0 / ureg.hour)


def calc_zero_failure_rate_upper_bound(n_trials: int, confidence: float = 0.95) -> float:
    """Compute a Poisson upper event-rate estimate per failure-free trial.

    Each trial contributes equal exposure. The result bounds the mean event count per trial,
    which can exceed one because a trial can contain several events.

    Parameters
    ----------
    n_trials : int
        Positive number of independent failure-free trials.
    confidence : float, optional
        One-sided confidence in (0, 1), default 0.95.

    Returns
    -------
    float
        Dimensionless Poisson approximation per trial; not clipped to a Bernoulli
        probability of one.

    Notes
    -----
    Equation: upper = -log(1-confidence) / n_trials.

    Assumptions: Rare events modeled as Poisson counts over equal trial exposures.

    Excludes: Exact binomial bounds, event dependence, and distribution shift. The exact
    binomial bound is 1 - (1 - C)^(1/n); at n = 100 and 95 percent confidence it is 0.029513
    against 0.029957 from this function.

    Under the Poisson approximation, P(0 failures) = exp(-p n); requiring it to
    stay at or above 1 - C gives p_upper = -ln(1 - C) / n. At 95 percent
    confidence -ln(0.05) = 2.996, the "rule of three": p_upper ~ 3 / n.

    Source: Hanley and Lippman-Hand, "If Nothing Goes Wrong, Is Everything All
    Right?", JAMA 249(13), 1983 (the rule of three).

    References
    ----------
    NIST/SEMATECH e-Handbook of Statistical Methods, Section 8.4.5.1. Confidence Interval Equation
    and Zero Fails Case. Take the reciprocal of the lower MTBF bound ``T/(-ln alpha)`` with
    exposure T = n in trial units to obtain the upper rate ``-ln(alpha)/n``.
    https://www.itl.nist.gov/div898/handbook/apr/section4/apr451.htm

    Examples
    --------
    >>> from mlsysim.physics.robotics.assurance import calc_zero_failure_rate_upper_bound
    >>> from mlsysim.core.units import ureg
    >>> a = calc_zero_failure_rate_upper_bound(10)
    >>> b = calc_zero_failure_rate_upper_bound(20)
    >>> assert a == 2 * b
    """
    validate_at_least(n_trials, 1, "n_trials")
    if not (0.0 < confidence < 1.0):
        raise ValueError(f"confidence must be in (0, 1), got {confidence}")
    return -math.log1p(-confidence) / n_trials


# --- Closed-loop evaluation: exact bounds with failures, mission counts ---
RULE_OF_THREE_NUMERATOR = 3.0  # -ln(0.05) = 2.996, rounded (Hanley and Lippman-Hand 1983)


def _binomial_upper_tail(successes: int, trials: int, p: float) -> float:
    """P(X >= successes) for X ~ Binomial(trials, p)."""
    if successes <= 0:
        return 1.0
    if successes > trials or p <= 0.0:
        return 0.0
    if p >= 1.0:
        return 1.0
    log_p = math.log(p)
    log_q = math.log1p(-p)
    log_n = math.lgamma(trials + 1)
    total = sum(
        math.exp(log_n - math.lgamma(j + 1) - math.lgamma(trials - j + 1) + j * log_p + (trials - j) * log_q)
        for j in range(successes, trials + 1)
    )
    return min(1.0, total)


def calc_clopper_pearson_lower_bound(successes: int, trials: int, confidence: float = 0.95) -> float:
    """Invert a binomial tail for a one-sided success lower limit.

    Try a candidate success probability and ask how often the robot would do at least as well as
    it did. The lower bound is where that chance reaches the allowed tail probability, unless no
    trial succeeded.

    Parameters
    ----------
    successes : int
        Observed successes from zero through trials inclusive.
    trials : int
        Positive total Bernoulli-trial count.
    confidence : float, optional
        One-sided confidence in (0, 1), default 0.95; caller must supply a valid
        probability.

    Returns
    -------
    float
        Lower success-probability limit; zero when no successes were observed.

    Notes
    -----
    Equation: Find p with ``sum(comb(n,j)*p**j*(1-p)**(n-j), j=k..n)`` = 1-confidence.

    Assumptions: Independent trials with one common probability; the numerical solve uses
    fixed bisection iterations.

    Excludes: Dependence, changing success rates, numerical guarantees for arbitrarily
    large counts, and safety certification. The limit is one-sided: the whole tail
    probability 1 - C sits below it. Two-sided statements of the same interval put alpha/2
    in each tail, so the lower end of a two-sided 95 percent interval needs confidence 0.975.

    Solves P(X >= k | n, p) = 1 - C for p by bisection, X ~ Binomial(n, p). At
    k = n it reduces to (1 - C)^(1/n), the zero-failure bound.

    Source: Clopper and Pearson, "The Use of Confidence or Fiducial Limits
    Illustrated in the Case of the Binomial," Biometrika 26(4), 1934.

    References
    ----------
    Clopper and Pearson (1934), Biometrika 26(4). Section 1, p. 406, Eq. (5) and Fig. 1. Invert the
    upper binomial tail using the full one-sided tail probability in place of the central interval
    example’s 0.025.
    https://barestatistics.nl/uploads/1/1/7/9/11797954/clopper__pearson_1934.pdf#page=1

    NIST/SEMATECH e-Handbook, Section 7.2.4.1, step 2, gives the two-sided counterpart.
    https://www.itl.nist.gov/div898/handbook/prc/section2/prc241.htm
    (bibliography key: guthrie2020nisthandbook).

    Examples
    --------
    >>> from mlsysim.physics.robotics.assurance import calc_clopper_pearson_lower_bound
    >>> from mlsysim.core.units import ureg
    >>> assert calc_clopper_pearson_lower_bound(0, 10) == 0.0
    >>> assert 0 < calc_clopper_pearson_lower_bound(8, 10) < 0.8
    """
    validate_at_least(trials, 1, "trials")
    if not 0 <= successes <= trials:
        raise ValueError("successes must lie between 0 and trials.")
    if not (0.0 < confidence < 1.0):
        raise ValueError(f"confidence must be in (0, 1), got {confidence}")
    if successes == 0:
        return 0.0
    if successes == trials:
        return float((1.0 - confidence) ** (1.0 / trials))
    alpha = 1.0 - confidence
    lo, hi = 0.0, 1.0
    # The chance of reaching the observed count rises with the success probability.
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if _binomial_upper_tail(successes, trials, mid) > alpha:
            hi = mid
        else:
            lo = mid
    return 0.5 * (lo + hi)


def calc_rule_of_three_bound(n_trials: int) -> float:
    """Approximate a failure upper limit after failure-free trials.

    The numerator approximates the event count that would make a failure-free run unlikely.
    Spreading that count over more trials lowers the bound.

    Parameters
    ----------
    n_trials : int
        Positive count of independent failure-free trials.

    Returns
    -------
    float
        Rounded Poisson upper limit 3/n, approximately at 95 percent one-sided confidence;
        not clipped to one.

    Notes
    -----
    Equation: upper = 3 / n_trials.

    Assumptions: Rare independent failures with equal trial exposure; the numerator rounds
    -log(0.05).

    Excludes: Exact binomial inference, small-sample probability clipping, and changing
    hazards.

    The rule rounds the numerator of ``calc_zero_failure_rate_upper_bound`` upward,
    so it slightly overstates the Poisson bound. For binary outcomes, use
    ``calc_clopper_pearson_zero_failure_bound`` to bound success probability.

    Source: Hanley and Lippman-Hand, JAMA 249(13), 1983.

    References
    ----------
    Derivation: Round the zero-event Poisson numerator -log(0.05) to three; Hanley and
    Lippman-Hand, JAMA 249(13), 1983.

    Examples
    --------
    >>> from mlsysim.physics.robotics.assurance import calc_rule_of_three_bound
    >>> from mlsysim.core.units import ureg
    >>> assert calc_rule_of_three_bound(30) == 3 / 30
    """
    validate_at_least(n_trials, 1, "n_trials")
    return RULE_OF_THREE_NUMERATOR / n_trials


def calc_rule_of_three_trials(target_lower_bound: float) -> float:
    """Invert the rounded rule of three for a success target.

    The gap between the target and certainty is the allowed failure probability. Halving that
    gap doubles the estimated test effort.

    Parameters
    ----------
    target_lower_bound : float
        Desired lower success-probability limit in (0, 1).

    Returns
    -------
    float
        Unrounded trial-count estimate; callers needing an integer must round upward.

    Notes
    -----
    Equation: trials = 3 / (1-target_lower_bound).

    Assumptions: The rare-failure Poisson approximation and a rounded 95-percent
    numerator.

    Excludes: Exact binomial sizing, observed failures, and certification.

    References
    ----------
    Derivation: Set the rule-of-three failure upper limit to 1-target_lower_bound and
    solve for the number of trials.

    Examples
    --------
    >>> from mlsysim.physics.robotics.assurance import calc_rule_of_three_trials
    >>> from mlsysim.core.units import ureg
    >>> lo = calc_rule_of_three_trials(0.5)
    >>> hi = calc_rule_of_three_trials(0.75)
    >>> assert hi == 2 * lo
    """
    if not (0.0 < target_lower_bound < 1.0):
        raise ValueError("target_lower_bound must lie in (0, 1).")
    return RULE_OF_THREE_NUMERATOR / (1.0 - target_lower_bound)


def calc_zero_failure_mission_count(target_hazard_rate, mission_time, confidence: float = 0.95) -> float:
    """Estimate failure-free missions needed for a hazard-rate target.

    A longer mission gives a hazard more time to occur. Only the total exposure counts, so the
    answer is the hours from ``calc_empirical_testing_exposure`` divided by the mission length.

    Parameters
    ----------
    target_hazard_rate : Quantity
        Positive assumed constant hazard rate in inverse time.
    mission_time : Quantity
        Positive duration per mission.
    confidence : float, optional
        One-sided confidence in (0, 1), default 0.95.

    Returns
    -------
    float
        Unrounded failure-free mission count; round upward for a whole-mission plan.

    Notes
    -----
    Equation: missions = ``-log(1-confidence) / (target_hazard_rate * mission_time)``.

    Assumptions: Independent identical missions and a hazard rate that stays constant in
    each, so a mission passes with probability ``exp(-rate*time)``.

    Excludes: Dependence between missions, changing exposure, and safety certification.

    At 0.01 events per hour and the default confidence, 300 one-hour missions are enough.

    References
    ----------
    Derivation: Set the chance that every mission passes, ``exp(-rate*time)**missions``,
    equal to 1-confidence and solve for missions.

    Examples
    --------
    >>> from mlsysim.physics.robotics.assurance import calc_zero_failure_mission_count
    >>> import math
    >>> from mlsysim.core.units import ureg
    >>> n = calc_zero_failure_mission_count(0.01 / ureg.hour, 1 * ureg.hour)
    >>> math.ceil(n)
    300
    """
    if not (0.0 < confidence < 1.0):
        raise ValueError(f"confidence must be in (0, 1), got {confidence}")
    exposure = (target_hazard_rate * mission_time).to("").magnitude
    if not exposure > 0:
        raise ValueError("target_hazard_rate * mission_time must be positive")
    return -math.log1p(-confidence) / exposure
