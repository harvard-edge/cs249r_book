"""How long can a robot rely on its last position estimate?

Start with ``calc_scalar_kalman_update`` to see how a sensor reading reduces
uncertainty. Between readings, ``calc_inertial_coast_errors`` tracks how noise and
bias accumulate as the robot estimates motion from its own sensors.

A standard deviation does not bound every possible error. If you have bounds on
unobserved motion, ``calc_belief_error_bound`` gives the error allowance at a chosen
time. ``calc_quadratic_invalidation_horizon`` finds when that allowance runs out.
"""

from __future__ import annotations

import math

from mlsysim.core.units import ureg
from mlsysim.core._validation import validate_nonnegative, validate_positive


def calc_scalar_kalman_update(prior_variance, measurement_variance):
    """Compute scalar Kalman gain and posterior variance.

    The gain tells the robot how far to move its estimate toward the reading. A noisy sensor
    changes a precise estimate very little. A precise reading can nearly replace an uncertain
    estimate.

    Parameters
    ----------
    prior_variance : Quantity
        Positive prior-error variance in squared state units.
    measurement_variance : Quantity
        Positive measurement-error variance with the same dimension as the prior.

    Returns
    -------
    tuple
        Dimensionless float gain and posterior variance in the prior variance unit.

    Notes
    -----
    Equation: ``gain = P/(P+R)`` and ``posterior = P*R/(P+R)``.

    Assumptions: A scalar direct observation with independent prior and measurement
    errors.

    Excludes: State propagation, cross-covariance, bias, and covariance consistency
    checks.

    In exact arithmetic the posterior variance is also ``(1 - gain)*P``. A rounded gain
    of one would erase the remaining uncertainty. The function instead scales both
    variances by the larger one after converting them to the same unit.

    Source: Kalman (1960), Trans. ASME J. Basic Eng. 82(1); Thrun, Burgard,
    and Fox, Probabilistic Robotics (2005), Table 3.1, in one dimension.

    References
    ----------
    Derivation: Minimizing the variance of a weighted combination of independent scalar
    estimates yields gain P/(P+R); the existing Kalman/Thrun references give the estimator
    context.

    Welch and Bishop (2004 revision), "An Introduction to the Kalman Filter," UNC-Chapel Hill
    TR 95-041, Eqs. (1.11) and (1.13), with the measurement matrix set to one.
    https://techreports.cs.unc.edu/papers/95-041.pdf

    Examples
    --------
    >>> from mlsysim.physics.robotics.estimation import calc_scalar_kalman_update
    >>> from mlsysim.core.units import ureg
    >>> gain, posterior = calc_scalar_kalman_update(1 * ureg.meter**2, 1 * ureg.meter**2)
    >>> assert gain == 0.5
    >>> assert posterior == 0.5 * ureg.meter**2
    """
    validate_positive(prior_variance, "prior_variance")
    validate_positive(measurement_variance, "measurement_variance")
    measurement = measurement_variance.to(prior_variance.units)
    # Scale by the larger variance. Subtracting a rounded gain from one
    # discards all posterior uncertainty when the prior is much wider.
    if prior_variance <= measurement:
        ratio = float((prior_variance / measurement).magnitude)
        return ratio / (1 + ratio), prior_variance / (1 + ratio)
    ratio = float((measurement / prior_variance).magnitude)
    return 1 / (1 + ratio), measurement / (1 + ratio)


def calc_inertial_coast_errors(gyro_noise_density, gyro_bias, accel_noise_density, accel_bias, duration):
    """Estimate open-loop inertial error components over a duration.

    A gyroscope measures turn rate, so a constant bias adds the same heading error each
    second. An accelerometer bias changes velocity first. That velocity error keeps growing,
    so the position error grows faster still.

    Parameters
    ----------
    gyro_noise_density : Quantity
        Angular-rate white-noise density in angle / sqrt(time).
    gyro_bias : Quantity
        Constant signed gyroscope bias in angle / time.
    accel_noise_density : Quantity
        Acceleration white-noise density in length / time**1.5.
    accel_bias : Quantity
        Constant signed acceleration bias in length / time**2.
    duration : Quantity
        Positive integration duration in time units.

    Returns
    -------
    dict
        ``heading_noise`` and ``position_noise`` are standard deviations. The constant
        biases produce signed offsets ``heading_bias`` and ``position_bias``. Heading uses
        degrees and position uses millimeters.

    Notes
    -----
    Equation: heading_noise = ``N_g*sqrt(T)``; heading_bias = ``b_g*T``; position_noise =
    ``N_a*sqrt(T**3/3)`` and position_bias = ``b_a*T**2/2``.

    The formulas use the supplied densities directly. Under the IEEE Std 952 two-sided
    PSD convention (``q_c = N_1**2 / 2``), divide a one-sided amplitude noise density
    by ``sqrt(2)`` before calling. Skipping this step inflates each standard deviation
    by that factor. Individual errors can exceed either estimate.

    Assumptions: White independent rate/acceleration noise and constant biases over the
    interval.

    Excludes: Gravity projection from attitude errors, bias drift, cross-axis coupling,
    and sensor fusion. A small tilt error can make gravity look like sustained horizontal
    acceleration, so position can drift even while the robot stands still.

    Source: Woodman, "An introduction to inertial navigation," University of
    Cambridge Computer Laboratory Tech. Rep. UCAM-CL-TR-696 (2007), Secs. 4.2
    and 4.3.

    References
    ----------
    Independent gyro errors add variance in proportion to elapsed time. An acceleration
    error at time u changes velocity for the remaining ``T - u`` seconds. Its contribution
    to position variance carries the squared weight ``(T - u)**2``. Integrating that weight
    over the interval gives ``T**3/3``. Take the square root to get the noise multiplier.

    Derivation: Integrate constant biases and white-noise covariance over time; Woodman
    (2007), UCAM-CL-TR-696, Sections 4.2 and 4.3, supplies the existing inertial-
    navigation context.

    Examples
    --------
    >>> from mlsysim.physics.robotics.estimation import calc_inertial_coast_errors
    >>> from mlsysim.core.units import ureg
    >>> errors = calc_inertial_coast_errors(0 * ureg.radian / ureg.second**0.5,
    ...     0 * ureg.radian / ureg.second, 0 * ureg.meter / ureg.second**1.5,
    ...     1 * ureg.meter / ureg.second**2, 2 * ureg.second)
    >>> assert errors["position_bias"] == 2 * ureg.meter
    """
    validate_positive(duration, "duration")
    t = duration.to(ureg.second)
    root_t = t.magnitude**0.5 * ureg.second**0.5
    # An acceleration error at time u affects position for T - u seconds.
    # Integrating the squared weight (T - u)^2 gives T^3 / 3 for the variance factor.
    return {
        "heading_noise": (gyro_noise_density * root_t).to(ureg.degree),
        "heading_bias": (gyro_bias * t).to(ureg.degree),
        "position_noise": (accel_noise_density * (t.magnitude**3 / 3) ** 0.5 * ureg.second**1.5).to(ureg.millimeter),
        "position_bias": (0.5 * accel_bias * t**2).to(ureg.millimeter),
    }


def calc_belief_error_bound(initial_error, growth_rate, elapsed, growth_acceleration=None):
    """Propagate a scalar error allowance without new evidence.

    Start with the uncertainty already present at the last reading. Allow for motion you could
    have missed since then, including any increase in speed.

    Parameters
    ----------
    initial_error : Quantity
        Initial nonnegative error allowance in length units.
    growth_rate : Quantity
        Nonnegative error-growth speed in length / time.
    elapsed : Quantity
        Nonnegative elapsed time since the last evidence update.
    growth_acceleration : Quantity, optional
        Nonnegative error-growth acceleration in length / time**2; None omits the
        quadratic term.

    Returns
    -------
    Quantity
        Propagated error allowance in millimeters.

    Notes
    -----
    Equation: E(t) = initial_error + ``growth_rate*t`` + ``growth_acceleration*t**2/2``.

    Assumptions: Inputs bound additive scalar disturbances over the interval.

    Excludes: Measurement updates, correlated error cancellation, and proof that supplied
    allowances are bounds.

    Let ``v`` bound the initial velocity error and ``a`` bound how fast it can grow.
    At time t the velocity error is at most ``v + a*t``. If the speed bound already
    covers the whole interval, omit the acceleration term.

    Source: kinematics of a bounded disturbance (displacement under a
    velocity bound plus a constant-acceleration bound).

    References
    ----------
    Derivation: Integrate a bounded velocity plus a constant acceleration allowance and
    add initial error.

    Examples
    --------
    >>> from mlsysim.physics.robotics.estimation import calc_belief_error_bound
    >>> from mlsysim.core.units import ureg
    >>> bound = calc_belief_error_bound(1 * ureg.millimeter, 1 * ureg.millimeter / ureg.second,
    ...     2 * ureg.second)
    >>> assert bound == 3 * ureg.millimeter
    """
    validate_nonnegative(elapsed, "elapsed")
    validate_nonnegative(growth_rate, "growth_rate")
    validate_nonnegative(initial_error, "initial_error")
    e = initial_error + growth_rate * elapsed
    if growth_acceleration is not None:
        validate_nonnegative(growth_acceleration, "growth_acceleration")
        e = e + growth_acceleration * elapsed**2 / 2
    return e.to(ureg.millimeter)


def calc_quadratic_invalidation_horizon(initial_error, growth_rate, growth_acceleration, error_limit):
    """Find when a growing error allowance reaches its limit.

    The robot can tolerate only the gap between its initial error and the limit. A growing
    speed error consumes that gap sooner than a constant speed error would.

    Parameters
    ----------
    initial_error : Quantity
        Initial nonnegative error allowance in length units.
    growth_rate : Quantity
        Positive error-growth speed in length / time.
    growth_acceleration : Quantity
        Nonnegative error-growth acceleration in length / time**2.
    error_limit : Quantity
        Allowed error in length units; a spent allowance yields zero time.

    Returns
    -------
    Quantity
        First-passage time in milliseconds, floored at zero.

    Notes
    -----
    Equation: Return zero if the initial error already meets or exceeds the limit.
    Otherwise solve ``initial_error + v*t + a*t**2/2 = error_limit`` for positive t.

    Assumptions: Monotone scalar error growth; zero acceleration uses the linear horizon.

    Excludes: Stochastic confidence interpretation and validation of the disturbance
    envelope.

    With ``a = 0`` this is ``calc_linear_invalidation_horizon``. A zero result
    means the initial error already spends the limit.

    Source: first-passage time of the bound ``calc_belief_error_bound``
    (definition of the invalidation horizon, T_inv = inf{dt >= 0 : E(dt) >= E_max}).

    References
    ----------
    Derivation: Set calc_belief_error_bound equal to the limit and solve the resulting
    quadratic; the linear branch is its zero-acceleration limit.

    Examples
    --------
    >>> from mlsysim.physics.robotics.estimation import calc_quadratic_invalidation_horizon
    >>> from mlsysim.core.units import ureg
    >>> horizon = calc_quadratic_invalidation_horizon(0 * ureg.meter,
    ...     1 * ureg.meter / ureg.second, 0 * ureg.meter / ureg.second**2, 1 * ureg.meter)
    >>> assert horizon == 1 * ureg.second
    """
    from .perception import calc_linear_invalidation_horizon

    validate_positive(growth_rate, "growth_rate")
    a = growth_acceleration.to(ureg.meter / ureg.second**2).magnitude
    if a == 0:
        return calc_linear_invalidation_horizon(initial_error, growth_rate, error_limit)
    validate_positive(growth_acceleration, "growth_acceleration")
    v = growth_rate.to(ureg.meter / ureg.second).magnitude
    c = (initial_error - error_limit).to(ureg.meter).magnitude
    if c >= 0:
        return 0.0 * ureg.millisecond
    # Rationalize the positive root so it approaches the linear horizon as
    # acceleration vanishes, without subtracting two nearly equal speeds.
    root = -2 * c / (v + math.sqrt(v * v - 2 * a * c))
    return (root * ureg.second).to(ureg.millisecond)
