"""What does it cost to run a fleet and keep its predictions useful?

Start with ``calc_fleet_tco``. Buying a device costs money once. Running it adds
to the bill every hour. The rental comparisons hold either usage or the planning
period constant and solve for the other. Network traffic adds a separate bill.

A model can also lose value while the hardware runs normally. The skew and detection
functions price errors and delays. For gradual drift, start with ``calc_staleness_slope``
and use it to compare retraining schedules.
"""

from __future__ import annotations

from mlsysim.core.units import ureg, DAYS_PER_YEAR
from mlsysim.core._validation import validate_nonnegative, validate_positive

from ._units import _ensure_unit


def calc_monthly_egress_cost(bytes_per_sec, cost_per_gb):
    """Calculate the monthly cloud egress cost for sustained bandwidth usage.

    The provider bills for bytes sent. Even a modest stream can move a large payload if it
    runs all month.

    Parameters
    ----------
    bytes_per_sec : Quantity
        The sustained continuous data transfer rate (e.g., Bytes/s).
    cost_per_gb : Quantity
        The egress pricing tier from the cloud provider (e.g., $/GB).

    Returns
    -------
    float
        The total monthly cost in USD.

    Notes
    -----
    Equation: C = bandwidth * (30 days) * price per byte.

    Assumptions: Constant transfer rate and linear pricing for a 30-day month.

    Excludes: Calendar-month length, free tiers, and tiered discounts.

    This is a modeling choice of this package, not a published result.

    References
    ----------
    Derivation: Multiplying transferred volume by a per-volume price gives cost.

    Examples
    --------
    >>> calc_monthly_egress_cost(0, 1)
    0.0
    """
    b_s = _ensure_unit(bytes_per_sec, ureg.byte / ureg.second, "bytes_per_sec")
    validate_nonnegative(b_s, "bytes_per_sec")
    monthly_bytes = b_s * (30 * ureg.day)  # 30-day month convention (see Notes)
    cost_rate = _ensure_unit(cost_per_gb, ureg.dollar / ureg.gigabyte, "cost_per_gb")
    cost = monthly_bytes * cost_rate.to(ureg.dollar / ureg.byte)
    return cost.m_as(ureg.dollar)


def calc_fleet_tco(unit_cost, power_w, quantity, years, kwh_price):
    """Total Cost of Ownership (CapEx + energy OpEx) for a hardware fleet.

    Each device adds its purchase price once. Its electricity bill grows with the hours it
    draws power, including idle hours if it stays on.

    Parameters
    ----------
    unit_cost : Quantity
        The purchase price of a single hardware unit (e.g., USD).
    power_w : Quantity
        Power per device in watts, averaged over the full period including idle hours.
    quantity : int
        The total number of units in the fleet.
    years : Quantity or float
        Operating duration. The full purchase price applies even for a short run.
        Bare numbers denote years of 365 days. A Pint duration retains its physical length.
    kwh_price : Quantity
        The local cost of electricity (e.g., $/kWh).

    Returns
    -------
    float
        The total cost of ownership in USD.

    Notes
    -----
    Equation: TCO = N * unit_cost + N * power * duration * electricity_price.

    Assumptions: All devices draw the supplied average power throughout the duration.
    A bare planning year has 365 days. A Pint year uses the unit registry's definition.

    Excludes: PUE, cooling, maintenance, discounting, and amortization. Use EconomicsModel for
    facility accounting.

    This is a modeling choice of this package, not a published result. It keeps two terms of
    total cost of ownership, capital and energy, and is not a full datacenter cost model.

    References
    ----------
    Derivation: Capital and energy expenditures add; energy is power integrated over time.

    Examples
    --------
    >>> calc_fleet_tco(100, 0, 2, 1, 0.1)
    200.0
    """
    u_cost = _ensure_unit(unit_cost, ureg.dollar, "unit_cost")
    p_w = _ensure_unit(power_w, ureg.watt, "power_w")
    validate_nonnegative(p_w, "power_w")
    validate_nonnegative(quantity, "quantity")
    price = _ensure_unit(kwh_price, ureg.dollar / ureg.kilowatt_hour, "kwh_price")
    if isinstance(years, ureg.Quantity):
        hours = _ensure_unit(years, ureg.hour, "years")
        validate_nonnegative(hours, "years")
    else:
        time = _ensure_unit(years, ureg.year, "years")
        validate_nonnegative(time, "years")
        # A planning year uses DAYS_PER_YEAR even if the registry defines a longer year.
        hours = time.m_as(ureg.year) * float(DAYS_PER_YEAR) * 24.0 * ureg.hour
    fleet_capex = u_cost * quantity
    total_energy = p_w * quantity * hours
    power_opex = total_energy * price
    return (fleet_capex + power_opex).m_as(ureg.dollar)


def calc_payback_period(upfront_cost, annual_savings):
    """Calculate the time for running-cost savings to repay an up-front cost.

    Each year of savings pays down the same share of the purchase price.

    Parameters
    ----------
    upfront_cost : Quantity
        One-time capital cost (USD).
    annual_savings : Quantity
        Running cost avoided per year (USD/year); must be positive.

    Returns
    -------
    Quantity
        Payback period in years.

    Notes
    -----
    Equation: t = upfront_cost / annual_savings.

    Assumptions: Positive savings continue at a constant annual rate.

    Excludes: Discounting, taxes, depreciation, and changes in savings.

    References
    ----------
    Derivation: Accumulated savings equal rate times time; solve that equality for time.

    Examples
    --------
    >>> calc_payback_period(100, 50).m_as("year")
    2.0
    """
    cost = _ensure_unit(upfront_cost, ureg.dollar, "upfront_cost")
    validate_nonnegative(cost, "upfront_cost")
    savings = _ensure_unit(annual_savings, ureg.dollar / ureg.year, "annual_savings")
    if savings.magnitude <= 0:
        raise ValueError("annual_savings must be positive for the cost to pay back")
    return (cost / savings).to(ureg.year)


def calc_rent_crossover(upfront_cost, owned_cost_rate, rent_cost_rate):
    """Time at which cumulative rent overtakes owning: ``t = C_up / (r_rent - r_own)``.

    Owning still costs money while the device runs. Only the difference between the rental
    rate and the running cost pays back the purchase.

    Parameters
    ----------
    upfront_cost : Quantity
        Nonnegative initial purchase cost, in currency.
    owned_cost_rate : Quantity
        Owned running cost per time, in currency/time.
    rent_cost_rate : Quantity
        Rental cost per time, in currency/time.

    Returns
    -------
    Quantity or None
        Crossover time; None if rent does not overtake ownership.

    Notes
    -----
    Equation: t = upfront_cost / (rent_cost_rate - owned_cost_rate).

    Assumptions: Both cost rates are constant and use compatible time units.

    Excludes: Discounting and variable utilization; no crossover is returned when the rate gap is
    nonpositive.

    References
    ----------
    Derivation: Equate upfront cost plus owned running cost to accumulated rent.

    Examples
    --------
    >>> calc_rent_crossover(100 * ureg.dollar, 2 * ureg.dollar / ureg.hour,
    ...     12 * ureg.dollar / ureg.hour).m_as("hour")
    10.0
    """
    gap = rent_cost_rate - owned_cost_rate
    if gap.magnitude <= 0:
        return None
    return upfront_cost / gap


def calc_ownership_breakeven_utilization(
    upfront_cost, fixed_cost_per_year, rent_per_year_full, years, use_cost_per_year_full=0.0
):
    """Sustained utilization at which owning and renting cost the same over ``years``.

    The owner pays for idle hardware. Each busy hour avoids rent but adds usage costs. The
    remaining savings must cover both the purchase and the recurring fixed costs.

    Parameters
    ----------
    upfront_cost : float
        Initial cost in currency.
    fixed_cost_per_year : float
        Annual fixed ownership cost in the same currency.
    rent_per_year_full : float
        Annual rental cost at full utilization.
    years : float
        Positive duration in years.
    use_cost_per_year_full : float, optional
        Annual usage-dependent cost at full utilization; zero by default.

    Returns
    -------
    float
        Utilization at equal cumulative cost. With positive ownership overhead,
        a result above full utilization or below zero means renting costs less
        at every feasible utilization.

    Notes
    -----
    Equation: u = (C + Y * F) / (Y * (R - E)).

    Assumptions: Constant sustained utilization, positive duration, and a nonzero
    rent-minus-use-cost gap.

    Excludes: Discounting and capacity constraints; a result outside [0, 1] is not clipped.

    References
    ----------
    Derivation: Equate C + Y(F + uE) with uYR and solve for u.

    Examples
    --------
    >>> calc_ownership_breakeven_utilization(100, 0, 100, 2)
    0.5
    """
    return (upfront_cost + years * fixed_cost_per_year) / (years * (rent_per_year_full - use_cost_per_year_full))


def calc_skew_cost(skew_rate, query_rate, cost_per_error):
    """Cost rate of training-serving skew: ``Rate_skew * Q * C_error``.

    Count only errors caused by a difference between training and serving, such as a feature
    computed differently online.

    Parameters
    ----------
    skew_rate : float
        Fraction of queries made wrong by skew, in [0, 1].
    query_rate : float or Quantity
        Nonnegative queries per unit time.
    cost_per_error : float or Quantity
        Expected currency loss per erroneous query.

    Returns
    -------
    float or Quantity
        Expected currency loss per unit time.

    Notes
    -----
    Equation: loss_rate = skew_rate * query_rate * cost_per_error.

    Assumptions: Each affected query incurs the same supplied expected cost.

    Excludes: Correlated downstream losses and nonlinear business impact.

    References
    ----------
    Derivation: Multiply query volume by error fraction and loss per error.

    Examples
    --------
    >>> calc_skew_cost(0.5, 100, 2)
    100.0
    """
    if not 0 <= skew_rate <= 1:
        raise ValueError("skew_rate must be a fraction in [0, 1].")
    return skew_rate * query_rate * cost_per_error


def calc_detection_delay_loss(annual_value, quality_drop, delay, year_length=None):
    """Value lost while a quality drop goes undetected: ``V_year * drop * (delay / year)``.

    The delay determines how much of the year's value is at risk. The quality drop tells
    you what fraction of that amount is lost.

    Parameters
    ----------
    annual_value : float or Quantity
        Value produced in one reference year, in currency.
    quality_drop : float
        Fraction of value lost, in [0, 1].
    delay : Quantity
        Nonnegative detection delay, in time units.
    year_length : Quantity, optional
        Positive reference-year duration; defaults to DAYS_PER_YEAR days.

    Returns
    -------
    float or Quantity
        Currency value lost during detection delay.

    Notes
    -----
    Equation: loss = annual_value * quality_drop * delay / year_length.

    Assumptions: Value accrues uniformly and the quality loss is constant until detection.

    Excludes: Recovery time after detection, seasonality, and nonlinear effects of quality.

    References
    ----------
    Derivation: Prorate annual value by elapsed time and multiply by the lost fraction.

    Examples
    --------
    >>> calc_detection_delay_loss(100, 0.5, 365 * ureg.day)
    50.0
    """
    if not 0 <= quality_drop <= 1:
        raise ValueError("quality_drop must be a fraction in [0, 1].")
    year = ureg.Quantity(DAYS_PER_YEAR, "day") if year_length is None else year_length
    return annual_value * quality_drop * (delay / year).to("").magnitude


def calc_staleness_slope(query_rate, value_per_query, initial_accuracy, decay_rate):
    """Growth of value lost per unit time since the last retraining run: ``Q V A0 gamma``.

    The loss rate starts at zero and rises as accuracy falls. The slope tells you how much
    faster money is being lost with each passing unit of time.

    Parameters
    ----------
    query_rate : float or Quantity
        Queries per time, nonnegative.
    value_per_query : float or Quantity
        Currency value per query.
    initial_accuracy : float
        Reference correct fraction, in [0, 1].
    decay_rate : float or Quantity
        Nonnegative exponential decay rate in inverse time.

    Returns
    -------
    float or Quantity
        Loss-rate growth, in currency/time squared.

    Notes
    -----
    Equation: s = query_rate * value_per_query * initial_accuracy * decay_rate.

    Assumptions: Exponential accuracy decay is linearized near zero age, where decay_rate * age is
    small.

    Excludes: Long-horizon nonlinear decay and changing query volume.

    References
    ----------
    Derivation: The first-order expansion of A0 exp(-gamma t) gives an accuracy loss A0 gamma t.

    Examples
    --------
    >>> calc_staleness_slope(100, 2, 0.5, 0.1)
    10.0
    """
    return query_rate * value_per_query * initial_accuracy * decay_rate


def calc_retraining_cost_rate(interval, run_cost, staleness_slope):
    """Cost per unit time of retraining every ``interval``: ``C / T + (1/2) s T``.

    Waiting longer spreads the cost of a run over more time. The loss rate rises steadily from
    zero, so its average is half its value just before retraining.

    Parameters
    ----------
    interval : float or Quantity
        Positive time between retraining runs.
    run_cost : float or Quantity
        Nonnegative currency cost per run.
    staleness_slope : float or Quantity
        Nonnegative growth of loss rate, in currency/time squared.

    Returns
    -------
    float or Quantity
        Average total cost per time.

    Notes
    -----
    Equation: rate = run_cost / interval + staleness_slope * interval / 2.

    Assumptions: Positive cycle length, constant training cost, and linear staleness growth reset
    after each run.

    Excludes: Training downtime, discrete scheduling, and nonlinear drift.

    References
    ----------
    Derivation: Divide run cost plus the triangular integrated staleness loss by the cycle length.

    Examples
    --------
    >>> calc_retraining_cost_rate(2, 4, 2)
    4.0
    """
    return run_cost / interval + 0.5 * staleness_slope * interval


def calc_optimal_retraining_interval(run_cost, staleness_slope):
    """Interval that minimizes ``calc_retraining_cost_rate``: ``T* = sqrt(2 C / s)``.

    For a positive run cost, the cheapest schedule spends as much per unit time on
    retraining as it loses to stale predictions. More expensive runs favor longer gaps.
    If training is free, use the shortest feasible interval.

    Parameters
    ----------
    run_cost : float or Quantity
        Nonnegative cost per run. A free run gives a limiting interval of zero.
    staleness_slope : float or Quantity
        Positive growth of loss rate, in currency/time squared.

    Returns
    -------
    float or Quantity
        Optimal cycle length in the implied time units, or zero as a limit for free runs.

    Notes
    -----
    Equation: T = sqrt(2 * run_cost / staleness_slope).

    Assumptions: An interior minimum requires positive cost and slope. Each run resets quality.

    Excludes: Operational scheduling constraints, downtime, and nonlinear drift.

    References
    ----------
    Derivation: Set the derivative of C/T + sT/2 to zero; the positive stationary point minimizes
    the cost.

    Examples
    --------
    >>> calc_optimal_retraining_interval(4, 2)
    2.0
    """
    validate_nonnegative(run_cost, "run_cost")
    validate_positive(staleness_slope, "staleness_slope")
    return (2 * run_cost / staleness_slope) ** 0.5
