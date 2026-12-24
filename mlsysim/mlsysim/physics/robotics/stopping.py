"""How much room a robot needs to stop and how fast it can enter that space.

Start with ``calc_safe_stopping_distance``. The robot travels at cruise speed until the
brakes respond. It then slows at a constant rate. ``calc_max_permitted_velocity`` works
backward from the available space to the highest speed that fits.

A motor takes time to build braking force. The smooth stop and S-curve functions describe
that transition. The S-curve limits jerk, the rate at which acceleration changes. Use its
speed limit when an obstacle can also move toward the robot during braking.

The latch model converts a contact force limit into room to stop. The blend functions
track how much of the stopping margin a controller spends as it eases into braking.
"""

from __future__ import annotations

import math

from mlsysim.core.units import ureg
from mlsysim.core._validation import validate_nonnegative, validate_positive
from .actuation import calc_tripwire_contact_force_accumulation
from mlsysim.core._rounding import at_most, ceil_count


def calc_safe_stopping_distance(
    velocity,
    total_latency,
    max_deceleration,
    loc_margin=None,
    physical_margin=None,
):
    """Calculate dynamic stopping distance under non-zero control latency.

    During the delay, each extra second costs a full second of cruise travel. Once braking starts,
    a faster robot takes longer to stop and travels faster throughout the stop. That makes braking
    distance grow with speed squared.

    Parameters
    ----------
    velocity : Quantity
        Current operational velocity (e.g. m/s).
    total_latency : Quantity
        End-to-end perception-to-brake latency (e.g. ms or s).
    max_deceleration : Quantity
        Maximum braking deceleration available (e.g. m/s^2).
    loc_margin : Quantity, optional
        Localization uncertainty bound (e.g. cm or m).
    physical_margin : Quantity, optional
        Physical obstacle clearance safety margin (e.g. cm or m).

    Returns
    -------
    Quantity
        Total stopping distance in meters.

    Notes
    -----
    Equation:
        d_stop = v * tau_latency + (v^2) / (2 * a_max) + delta_loc + delta_margin

    Assumptions: Forward speed is nonnegative, delay and available constant deceleration are
    positive, and optional nonnegative margins add linearly.

    Excludes: Jerk ramps, changing traction, moving obstacles, and safety certification.

    References
    ----------
    Reaction distance v * tau adds to constant-deceleration braking
    distance v^2 / (2 * a), from v^2 = v0^2 + 2 * a * (x - x0) (OpenStax,
    University Physics Volume 1, Sec. 3.4, Eq. 3.14; Example 3.10 adds
    reaction-time travel to braking distance the same way). The additive
    localization and clearance margins are a modeling assumption.

    Derivation: Integrate constant speed during the delay and constant deceleration during
    braking, then add clearance margins.

    Examples
    --------
    >>> from mlsysim.physics.robotics.stopping import calc_safe_stopping_distance
    >>> from mlsysim.core.units import ureg
    >>> calc_safe_stopping_distance(ureg('0 m/s'), ureg('1 s'), ureg('1 m/s**2')) == ureg('0 m')
    True
    """
    validate_nonnegative(velocity, "velocity")
    validate_positive(total_latency, "total_latency")
    validate_positive(max_deceleration, "max_deceleration")

    reaction_distance = velocity * total_latency
    braking_distance = (velocity**2) / (2 * max_deceleration)
    total_distance = reaction_distance + braking_distance

    if loc_margin is not None:
        validate_nonnegative(loc_margin, "loc_margin")
        total_distance = total_distance + loc_margin
    if physical_margin is not None:
        validate_nonnegative(physical_margin, "physical_margin")
        total_distance = total_distance + physical_margin

    return total_distance.to(ureg.meter)


def calc_max_permitted_velocity(
    d_clear,
    total_latency,
    max_deceleration,
    loc_margin=None,
    physical_margin=None,
):
    """Calculate the forward-velocity ceiling in the delayed stopping model.

    Set aside the margins first. The remaining distance must cover both the delay and the stop.
    Only the larger root of the resulting quadratic can describe forward motion.

    Parameters
    ----------
    d_clear : Quantity
        Detected clearance distance to obstacle along travel vector (e.g. m).
    total_latency : Quantity
        End-to-end sense-to-actuation latency tau_delay (e.g. s or ms).
    max_deceleration : Quantity
        Maximum braking deceleration capacity a_brake (e.g. m/s^2).
    loc_margin : Quantity, optional
        Localization uncertainty bound (e.g. cm or m).
    physical_margin : Quantity, optional
        Physical clearance safety buffer (e.g. cm or m).

    Returns
    -------
    Quantity
        Modeled forward-velocity ceiling in meters/second.

    Notes
    -----
    Equation:

    Subtract both margins from the clearance to get ``D_eff``. Reaction travel and
    braking distance must satisfy ``v*tau + v^2/(2*a) <= D_eff``. For positive clearance
    after margins, the larger root gives the speed limit ``sqrt((a*tau)^2 + 2*a*D_eff) - a*tau``.

    The function returns zero if the margins use all the clearance or more. In the
    latter case even a stationary robot violates the clearance requirement.

    Assumptions: Clearance is nonnegative; the delay and constant braking deceleration are
    positive. Margins consume clearance before solving.

    Excludes: Jerk ramps, approaching obstacles, changing traction, and certified safe-speed
    determination.

    References
    ----------
    The speed ceiling follows from the positive root of the
    calc_safe_stopping_distance quadratic, so it rests on the same kinematics
    (OpenStax, University Physics Volume 1, Sec. 3.4, Eq. 3.14) and the same
    additive-margin modeling assumption.

    Derivation: Take the nonnegative root of v tau + v squared/(2 a) = effective clearance,
    clamping to zero when no clearance remains.

    Examples
    --------
    >>> from mlsysim.physics.robotics.stopping import calc_max_permitted_velocity
    >>> from mlsysim.core.units import ureg
    >>> calc_max_permitted_velocity(ureg('0 m'), ureg('1 s'), ureg('1 m/s**2')) == ureg('0 m/s')
    True
    """
    validate_nonnegative(d_clear, "d_clear")
    validate_positive(total_latency, "total_latency")
    validate_positive(max_deceleration, "max_deceleration")

    d_eff = d_clear
    if loc_margin is not None:
        validate_nonnegative(loc_margin, "loc_margin")
        d_eff = d_eff - loc_margin
    if physical_margin is not None:
        validate_nonnegative(physical_margin, "physical_margin")
        d_eff = d_eff - physical_margin

    if d_eff.to(ureg.meter).magnitude <= 0.0:
        return (0.0 * (ureg.meter / ureg.second)).to(ureg.meter / ureg.second)

    a_tau = max_deceleration * total_latency
    discriminant = (a_tau**2) + 2.0 * max_deceleration * d_eff
    v_max = -a_tau + discriminant**0.5

    v_mps = max(0.0, v_max.to(ureg.meter / ureg.second).magnitude)
    return (v_mps * (ureg.meter / ureg.second)).to(ureg.meter / ureg.second)


def calc_c2_stop_suffix(entry_velocity, peak_deceleration):
    """Calculate the duration and distance of a C2-continuous stop from cruise.

    C2 means position, speed, and acceleration stay continuous. Braking peaks halfway through, so
    the average braking force is lower than if the brakes applied full force immediately.

    Parameters
    ----------
    entry_velocity : Quantity
        Cruise velocity at the start of the stop (e.g. m/s).
    peak_deceleration : Quantity
        Credible peak deceleration the stop may reach (e.g. m/s^2).

    Returns
    -------
    dict
        Duration (ms), distance (m), and peak_jerk (m/s^3).

    Notes
    -----
    Equation:

    A stop that begins and ends at zero acceleration, entered from constant
    velocity v_c, follows the minimum-order polynomial

        q(u) = q_c + v_c * T * (u - u^3 + u^4 / 2),  u = t / T in [0, 1],

    whose peak deceleration is 1.5 * v_c / T and whose distance is v_c * T / 2.
    Setting the peak equal to the credible deceleration a gives

        T = 1.5 * v / a,    d = 0.75 * v^2 / a,

    which is 1.5 times the constant-deceleration distance v^2 / (2 * a).
    The factor belongs to this polynomial, not to smooth stopping in general:
    its jerk q''' = -(6 v_c / T^2)(1 - 2u) peaks in magnitude at the ends,

        j_peak = 6 * v / T^2 = (8 / 3) * a^2 / v,

    and a jerk-limited S-curve with the same a and j_peak stops shorter
    (calc_scurve_stop_distance).

    Assumptions: Positive entry speed begins at zero acceleration; the specified quartic
    position polynomial stops with zero final acceleration.

    Excludes: An independent jerk bound, actuator tracking, and an optimality claim across other
    smooth profiles.

    This stop is a modeling choice of this package, not a published result.

    References
    ----------
    This polynomial construction satisfies q' = v_c, q'' = 0 at u = 0
    and q' = 0, q'' = 0 at u = 1; peak |q''| occurs at u = 1/2 (minimum of
    q''(u) = v_c / T * (-6u + 6u^2)); peak |q'''| occurs at u = 0 and u = 1.

    Derivation: Differentiate the displayed quartic to locate its peak deceleration at
    normalized time one-half, then solve for duration.

    Examples
    --------
    >>> from mlsysim.physics.robotics.stopping import calc_c2_stop_suffix
    >>> from mlsysim.core.units import ureg
    >>> calc_c2_stop_suffix(ureg('1 m/s'), ureg('1 m/s**2'))['distance'].check('[length]')
    True
    """
    validate_positive(entry_velocity, "entry_velocity")
    validate_positive(peak_deceleration, "peak_deceleration")

    v = entry_velocity.to(ureg.meter / ureg.second)
    a = peak_deceleration.to(ureg.meter / ureg.second**2)
    duration = 1.5 * v / a
    return {
        "duration": duration.to(ureg.millisecond),
        "distance": (0.75 * v**2 / a).to(ureg.meter),
        "peak_jerk": (6.0 * v / duration**2).to(ureg.meter / ureg.second**3),
    }


def _scurve_stop_si(v, a, j):
    """Duration (s) and distance (m) of a jerk-limited stop, SI magnitudes."""
    if v <= 0.0:
        return 0.0, 0.0
    # The ramps alone remove speed a * (a / j), the area under both triangles.
    if at_most(a * a / j, v):
        # Trapezoidal acceleration: ramp to a in a/j, hold, ramp back to zero.
        t = v / a + a / j
    else:
        # Triangular acceleration: the peak sqrt(v j) stays below a.
        t = 2.0 * math.sqrt(v / j)
    # The velocity profile is point-symmetric about its midpoint, so d = v T / 2.
    return t, 0.5 * v * t


def _scurve_si_inputs(entry_velocity, max_deceleration, max_jerk):
    validate_nonnegative(entry_velocity, "entry_velocity")
    validate_positive(max_deceleration, "max_deceleration")
    validate_positive(max_jerk, "max_jerk")
    return (
        entry_velocity.to(ureg.meter / ureg.second).magnitude,
        max_deceleration.to(ureg.meter / ureg.second**2).magnitude,
        max_jerk.to(ureg.meter / ureg.second**3).magnitude,
    )


def calc_scurve_stop_distance(entry_velocity, max_deceleration, max_jerk):
    """Distance of a jerk-limited S-curve stop entered from zero-acceleration cruise.

    Jerk limits how quickly the brakes can build and release force. The ramps mirror each other,
    so the average speed is half the entry speed even when the brakes never reach full force.

    Parameters
    ----------
    entry_velocity : Quantity
        Cruise velocity at stop onset (e.g. m/s); zero gives zero distance.
    max_deceleration : Quantity
        Deceleration bound a_max (e.g. m/s^2).
    max_jerk : Quantity
        Jerk bound j_max (e.g. m/s^3).

    Returns
    -------
    Quantity
        Stopping distance in meters.

    Notes
    -----
    Equation:

    The brakes build and release force at the jerk limit. At high speed they hold the
    deceleration limit between ramps. At low speed they start releasing before reaching
    that limit. Position, velocity, and acceleration stay continuous (C2) while jerk
    changes in steps. The distance in each regime is::

        if v >= a^2 / j:   d = (v / 2) * (v / a + a / j)
                             = v^2 / (2 a) + v * a / (2 j)
        else:              d = v * sqrt(v / j)     (a is never reached)

    In the first case the stop equals constant-deceleration braking at a plus
    cruise over half of one jerk ramp, a / (2 j). Under the bounds |a| <= a_max
    and |j| <= j_max this is the time-optimal stop, and for a stop that does not
    reverse it is also the shortest. These two claims have no cited source. They were
    checked numerically with a discretized linear program on three parameter sets,
    which is evidence and not a proof.

    Assumptions: Entry speed is nonnegative, acceleration and jerk limits are positive, and both
    boundary accelerations are zero.

    Excludes: Reaction delay, traction variation, tracking error, and safety certification.

    References
    ----------
    Biagiotti, L. and Melchiorri, C., Trajectory Planning for Automatic
    Machines and Robots, Springer (2008; DOI 10.1007/978-3-540-85629-0),
    ch. 3, trajectory with double S velocity profile, specialized here to a
    stop from v to rest with zero boundary accelerations. This book was not
    opened in the source review.
    Zollner (2025), "A New Perspective on Double-S Curve Motions of Higher Order and
    Optimal Motion Planning." https://arxiv.org/abs/2511.12615, Eq. (6), gives T = s/v + v/a
    for a move with bounded acceleration. It is an analog one derivative order up:
    replacing (s, v, a) with (v, a, j) gives the stop time v/a + a/j used here. That
    substitution is this package's. Eq. (23) of the same paper, with t1 = a/j and
    t2 = v/a, gives the stop distance ``v*a/(2j) + v^2/(2a)``.

    Derivation: Integrate symmetric jerk ramps with an optional constant-deceleration plateau;
    symmetry makes distance v T/2.

    Examples
    --------
    >>> from mlsysim.physics.robotics.stopping import calc_scurve_stop_distance
    >>> from mlsysim.core.units import ureg
    >>> calc_scurve_stop_distance(ureg('0 m/s'), ureg('1 m/s**2'), ureg('1 m/s**3')) == ureg('0 m')
    True
    """
    v, a, j = _scurve_si_inputs(entry_velocity, max_deceleration, max_jerk)
    return (_scurve_stop_si(v, a, j)[1] * ureg.meter).to(ureg.meter)


def calc_scurve_stop_time(entry_velocity, max_deceleration, max_jerk):
    """Duration of the jerk-limited S-curve stop of calc_scurve_stop_distance.

    At high speed the brakes hold full force between ramps. At low speed the ramps alone remove
    all the speed, and the controller must start releasing the brakes before they reach full
    force.

    Parameters
    ----------
    entry_velocity : Quantity
        Nonnegative speed at onset in m/s.
    max_deceleration : Quantity
        Positive braking deceleration bound in m/s^2.
    max_jerk : Quantity
        Positive jerk bound in m/s^3.

    Returns
    -------
    Quantity
        Stopping time in milliseconds.

    Notes
    -----
    Equation:

        if v >= a^2 / j:   T = v / a + a / j
        else:              T = 2 * sqrt(v / j)

    Assumptions: The stop has the same nonnegative entry speed, positive limits, and zero
    boundary accelerations as calc_scurve_stop_distance.

    Excludes: Pre-brake delay, tracking error, and dynamics beyond the acceleration and jerk
    bounds.

    References
    ----------
    Biagiotti and Melchiorri (2008), ch. 3, double S velocity profile;
    see calc_scurve_stop_distance.
    Zollner (2025), "A New Perspective on Double-S Curve Motions of Higher Order and
    Optimal Motion Planning." https://arxiv.org/abs/2511.12615, Eq. (6), gives T = s/v + v/a
    for a move with bounded acceleration. Replacing (s, v, a) with (v, a, j) gives the
    first case here; that substitution is this package's.

    Derivation: The area under the deceleration curve is the speed lost. Each full ramp
    lasts a/j and has average deceleration a/2. Together they remove a^2/j of speed.
    Above that speed the brakes hold a for the difference divided by a. Below it, the
    triangle has height j times its half-duration, so its area gives T = 2 sqrt(v/j).

    Examples
    --------
    >>> from mlsysim.physics.robotics.stopping import calc_scurve_stop_time
    >>> from mlsysim.core.units import ureg
    >>> calc_scurve_stop_time(ureg('0 m/s'), ureg('1 m/s**2'), ureg('1 m/s**3')) == ureg('0 ms')
    True
    """
    v, a, j = _scurve_si_inputs(entry_velocity, max_deceleration, max_jerk)
    return (_scurve_stop_si(v, a, j)[0] * ureg.second).to(ureg.millisecond)


def calc_scurve_max_permitted_velocity(
    d_clear,
    total_latency,
    max_deceleration,
    max_jerk,
    loc_margin=None,
    physical_margin=None,
    approach_velocity=None,
):
    """Highest cruise speed whose delayed S-curve stop fits the clearance.

    The robot coasts during the delay and slows during the stop. An approaching obstacle keeps
    moving at its full speed throughout both intervals. If it can use up the clearance during the
    delay alone, the function returns zero even though standing still may leave too little room.

    Parameters
    ----------
    d_clear : Quantity
        Clear distance to the obstacle (e.g. m).
    total_latency : Quantity
        Pre-brake delay tau (e.g. ms).
    max_deceleration : Quantity
        Maximum braking deceleration in m/s^2.
    max_jerk : Quantity
        Maximum rate of change of acceleration in m/s^3.
    loc_margin : Quantity, optional
        Distance reserved for position uncertainty.
    physical_margin : Quantity, optional
        Required separation after stopping.
    approach_velocity : Quantity, optional
        Speed at which the obstacle closes during delay and stop (e.g. m/s).

    Returns
    -------
    Quantity
        Speed ceiling in m/s. Zero can also mean that no speed fits.

    Notes
    -----
    Equation:

    Solves for the largest v with

        v * tau + d_S(v) + v_h * (tau + T_S(v)) <= D_clear - delta_loc - delta_margin,

    where d_S and T_S are the S-curve stop distance and time
    (calc_scurve_stop_distance, calc_scurve_stop_time) and v_h is an optional
    obstacle approach speed (zero for a static obstacle). The left side is
    continuous and monotonically increasing in v, so bisection finds the root.
    The same search works across the transition between triangular and trapezoidal
    braking. For a stationary obstacle in the trapezoidal regime,
    ``calc_max_permitted_velocity`` gives the same limit with delay tau + a / (2 j).

    The function returns zero when margins and obstacle travel during the delay use
    all the clearance. If they exceed it, zero also signals that no speed fits.

    Assumptions: Clearance, delay, margins, and obstacle approach speed are nonnegative;
    deceleration and jerk limits are positive and the obstacle approaches at constant speed.

    Excludes: Obstacle acceleration, curved motion, tracking error, and safety certification.

    References
    ----------
    This inverse uses calc_scurve_stop_distance (Biagiotti and
    Melchiorri 2008, ch. 3) and the additive delay-plus-braking budget of
    calc_safe_stopping_distance. The inverse is numerical and is this package's; no
    published source states it.

    Derivation: Find the largest root of delay travel plus S-curve travel plus obstacle closure
    minus available clearance by bisection.

    Examples
    --------
    >>> from mlsysim.physics.robotics.stopping import calc_scurve_max_permitted_velocity
    >>> from mlsysim.core.units import ureg
    >>> calc_scurve_max_permitted_velocity(ureg('0 m'), ureg('0 s'), ureg('1 m/s**2'),
    ...     ureg('1 m/s**3')) == ureg('0 m/s')
    True
    """
    validate_nonnegative(d_clear, "d_clear")
    validate_nonnegative(total_latency, "total_latency")
    a = max_deceleration.to(ureg.meter / ureg.second**2).magnitude
    j = max_jerk.to(ureg.meter / ureg.second**3).magnitude
    validate_positive(max_deceleration, "max_deceleration")
    validate_positive(max_jerk, "max_jerk")

    d_eff = d_clear.to(ureg.meter).magnitude
    for margin, name in ((loc_margin, "loc_margin"), (physical_margin, "physical_margin")):
        if margin is not None:
            validate_nonnegative(margin, name)
            d_eff -= margin.to(ureg.meter).magnitude
    tau = total_latency.to(ureg.second).magnitude
    v_h = 0.0
    if approach_velocity is not None:
        validate_nonnegative(approach_velocity, "approach_velocity")
        v_h = approach_velocity.to(ureg.meter / ureg.second).magnitude

    def excess(v):
        t_s, d_s = _scurve_stop_si(v, a, j)
        return v * tau + d_s + v_h * (tau + t_s) - d_eff

    zero = 0.0 * (ureg.meter / ureg.second)
    if excess(0.0) >= 0.0:
        return zero
    # d_S(v) >= v^2 / (2 a), so excess(sqrt(2 a d_eff)) >= 0: a valid upper bracket.
    lo, hi = 0.0, math.sqrt(2.0 * a * d_eff)
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if excess(mid) > 0.0:
            hi = mid
        else:
            lo = mid
        if hi - lo <= 1e-15 * max(1.0, hi):
            break
    return (lo * (ureg.meter / ureg.second)).to(ureg.meter / ureg.second)


def calc_scurve_rest_to_rest_time(distance, max_acceleration, max_jerk):
    """Calculate the duration of a jerk-limited rest-to-rest move with no cruise phase.

    The robot reaches peak speed halfway through the move. On a short move it must start reducing
    acceleration before reaching the acceleration limit so it can begin braking at the midpoint.

    Parameters
    ----------
    distance : Quantity
        Positive linear distance in m or angular distance in rad.
    max_acceleration : Quantity
        Positive acceleration limit in distance-units per second squared.
    max_jerk : Quantity
        Positive jerk limit in m/s^3 for linear motion or rad/s^3 for rotation.

    Returns
    -------
    dict
        Duration in s, peak_velocity in distance-units/s, and Boolean reaches_max_acceleration.

    Notes
    -----
    Equation:

    A symmetric double-S profile that accelerates, then immediately decelerates.
    With t_j = a/j and x the time from the start of the jerk ramp to the end of
    the constant-acceleration plateau (peak speed ``a*x``), the two cases are below.
    For a short move, tau is the duration of each equal jerk ramp.

        plateau reached (x >= t_j):  D = a * x * (x + t_j),  T = 2 (x + t_j)
        no plateau (D < 2 a^3 / j^2): D = 2 j tau^3,           T = 4 tau

    Returns a dict with ``duration``, ``peak_velocity``, and ``reaches_max_acceleration``.
    Works for linear or angular moves (distance in m or rad, rates to match).

    Assumptions: Distance and both limits are positive; the symmetric profile has no speed limit
    or cruise phase, with matching linear or angular units.

    Excludes: Velocity ceilings, tracking error, and asymmetric acceleration limits.

    References
    ----------
    Biagiotti and Melchiorri, Trajectory Planning for Automatic Machines
    and Robots (Springer, 2008), ch. 3, double-S velocity profile.
    Zollner (2025), "A New Perspective on Double-S Curve Motions of Higher Order and
    Optimal Motion Planning." https://arxiv.org/abs/2511.12615, Eq. (1), T = s/v + v/a + a/j
    with v and a the peak values reached, matches the plateau case; Sec. 3, Eq. (12),
    T = 4 t_1, matches the case with no plateau.

    Derivation: Integrate the symmetric double-S profile; solve a quadratic when the
    acceleration plateau exists and a cubic otherwise.

    Examples
    --------
    >>> from mlsysim.physics.robotics.stopping import calc_scurve_rest_to_rest_time
    >>> from mlsysim.core.units import ureg
    >>> calc_scurve_rest_to_rest_time(ureg('1 m'), ureg('1 m/s**2'),
    ...     ureg('1 m/s**3'))['duration'].check('[time]')
    True
    """
    validate_positive(distance, "distance")
    validate_positive(max_acceleration, "max_acceleration")
    validate_positive(max_jerk, "max_jerk")

    t_unit = ureg.second
    d_unit = distance.units
    d = distance.magnitude
    a = max_acceleration.to(d_unit / t_unit**2).magnitude
    j = max_jerk.to(d_unit / t_unit**3).magnitude

    # Try a full ramp first. The plateau lasts x - t_j, so x below t_j rules it out.
    t_j = a / j
    x = (-t_j + math.sqrt(t_j**2 + 4 * d / a)) / 2
    if at_most(t_j, x):
        duration = 2 * (x + t_j)
        v_peak = a * x
        plateau = True
    else:
        tau = (d / (2 * j)) ** (1.0 / 3.0)
        duration = 4 * tau
        v_peak = j * tau**2
        plateau = False
    return {
        "duration": duration * t_unit,
        "peak_velocity": v_peak * (d_unit / t_unit),
        "reaches_max_acceleration": plateau,
    }


def calc_latch_contact_stopping_profile(
    approach_velocity=None,
    tripwire_force=None,
    latch_stiffness=None,
    response_time=None,
    force_limit=None,
    *,
    scenario=None,
):
    """Calculate force rise and required braking after latch contact.

    The latch keeps compressing after the force sensor trips. Each moment spent waiting for the
    brakes leaves less spring travel to absorb the same approach speed.

    Parameters
    ----------
    approach_velocity : Quantity, optional
        Arm approach speed (e.g. m/s). If omitted and scenario is given, defaults to
        scenario.v_latch_approach.
    tripwire_force : Quantity, optional
        Tripwire threshold force (e.g. N). Defaults to scenario.f_latch_tripwire if scenario is
        given.
    latch_stiffness : Quantity, optional
        Spring stiffness of the latch mechanism (e.g. N/m). Defaults to scenario.k_latch.
    response_time : Quantity, optional
        Contact-loop response latency from tripwire detection to brake onset (e.g. ms).
        Defaults to scenario.t_contact_response.
    force_limit : Quantity, optional
        Maximum permissible contact force limit (e.g. N). Defaults to scenario.f_latch_limit.
    scenario : EmbodiedSiteScenario, optional
        Site scenario supplying default latch physical parameters.

    Returns
    -------
    dict

        - "f_at_brake_onset": Contact force at physical brake onset (Quantity in N).
        - "x_remaining": Remaining allowable displacement (Quantity in mm).
        - "a_arm_needed": Required arm deceleration to honor force limit (Quantity in m/s^2).
        - "t_arm_stop": Arm stopping duration (Quantity in ms).
        - "df_dt": Force rise rate at the approach speed before braking (Quantity in N/s).

    Notes
    -----
    Equation:

    When a robot manipulator contacts a compliant latch or strike plate:

    1. Force accumulation rate: df/dt = k_latch * v_approach
    2. Contact force at physical brake onset (tripwire force + accumulation during response time):
       f_onset = f_tripwire + k_latch * v_approach * t_response
    3. Remaining allowable deflection before exceeding contact limit f_limit:
       x_remaining = (f_limit - f_onset) / k_latch
    4. Required constant arm deceleration to halt within x_remaining:
       a_arm_needed = v_approach^2 / (2 * x_remaining)
    5. Duration of the arm stopping phase:
       t_arm_stop = v_approach / a_arm_needed

    Assumptions: Positive approach speed remains constant until brake onset; a positive linear
    stiffness sets force and braking deceleration is constant afterward. Brake-onset force must
    remain below the limit.

    Excludes: Jerk ramps, damping, actuator limits, and contact safety certification.

    References
    ----------
    Derivation: Use Hooke's law for the remaining compression and solve v squared/(2 a) =
    remaining compression for required deceleration.

    This function combines Hooke's law with constant-deceleration kinematics; the
    combination is this package's model.
    OpenStax, University Physics Volume 1, Sec. 7.1, "Work" (Hooke's law, stated inline).
    https://openstax.org/books/university-physics-volume-1/pages/7-1-work
    OpenStax, University Physics Volume 1, Sec. 3.4, Eq. 3.14.
    https://openstax.org/books/university-physics-volume-1/pages/3-4-motion-with-constant-acceleration

    Examples
    --------
    >>> from mlsysim.physics.robotics.stopping import calc_latch_contact_stopping_profile
    >>> from mlsysim.core.units import ureg
    >>> calc_latch_contact_stopping_profile(ureg('1 m/s'), ureg('1 N'), ureg('1 N/m'),
    ...     ureg('1 s'), ureg('10 N'))['a_arm_needed'].check('[length]/[time]**2')
    True
    """
    if scenario is not None:
        if approach_velocity is None:
            approach_velocity = scenario.v_latch_approach
        if tripwire_force is None:
            tripwire_force = scenario.f_latch_tripwire
        if latch_stiffness is None:
            latch_stiffness = scenario.k_latch
        if response_time is None:
            response_time = scenario.t_contact_response
        if force_limit is None:
            force_limit = scenario.f_latch_limit

    if (
        approach_velocity is None
        or tripwire_force is None
        or latch_stiffness is None
        or response_time is None
        or force_limit is None
    ):
        raise ValueError("All parameters must be provided directly or inferred from scenario.")

    validate_positive(approach_velocity, "approach_velocity")
    validate_positive(tripwire_force, "tripwire_force")
    validate_positive(latch_stiffness, "latch_stiffness")
    validate_positive(response_time, "response_time")
    validate_positive(force_limit, "force_limit")

    v = approach_velocity.to(ureg.meter / ureg.second)
    k = latch_stiffness.to(ureg.newton / ureg.meter)
    f_trip = tripwire_force.to(ureg.newton)
    t_resp = response_time.to(ureg.second)
    f_lim = force_limit.to(ureg.newton)

    df_dt = (k * v).to(ureg.newton / ureg.second)
    f_cmd = calc_tripwire_contact_force_accumulation(f_trip, k, v, t_resp).to(ureg.newton)
    if at_most(f_lim, f_cmd):
        raise ValueError(f"Brake onset force {f_cmd} already exceeds or meets limit {f_lim}")

    x_rem = ((f_lim - f_cmd) / k).to(ureg.millimeter)
    x_rem_m = x_rem.to(ureg.meter)
    a_need = (v**2 / (2 * x_rem_m)).to(ureg.meter / ureg.second**2)
    t_stop = (v / a_need).to(ureg.millisecond)

    return {
        "f_at_brake_onset": f_cmd,
        "x_remaining": x_rem,
        "a_arm_needed": a_need,
        "t_arm_stop": t_stop,
        "df_dt": df_dt,
    }


def calc_stopping_crossover_speed(total_latency, max_deceleration):
    """Speed at which travel during the pre-brake delay equals braking travel.

    Delay travel grows in proportion to speed. Braking travel grows faster because increasing the
    speed also extends the time spent braking.

    Parameters
    ----------
    total_latency : Quantity
        Pre-brake delay tau (e.g. ms or s); zero gives v* = 0.
    max_deceleration : Quantity
        Braking deceleration a (e.g. m/s^2).

    Returns
    -------
    Quantity
        Crossover speed in m/s.

    Notes
    -----
    Equation:
        v * tau = v^2 / (2 * a)  =>  v* = 2 * a * tau

    Below v*, delay travel is the larger term of the elementary stopping
    budget; above it, braking travel is.

    Assumptions: Delay is nonnegative and braking deceleration is positive and constant.

    Excludes: Margins, jerk ramps, and moving obstacles.

    References
    ----------
    The crossover equates the two terms of calc_safe_stopping_distance (OpenStax,
    University Physics Volume 1, Sec. 3.4, Eq. 3.14 and Example 3.10).

    Derivation: Equate v tau to v squared/(2 a) and select the nonzero crossover branch v = 2 a tau.

    Examples
    --------
    >>> from mlsysim.physics.robotics.stopping import calc_stopping_crossover_speed
    >>> from mlsysim.core.units import ureg
    >>> calc_stopping_crossover_speed(ureg('0 s'), ureg('1 m/s**2')) == ureg('0 m/s')
    True
    """
    validate_nonnegative(total_latency, "total_latency")
    validate_positive(max_deceleration, "max_deceleration")
    return (2 * max_deceleration * total_latency).to(ureg.meter / ureg.second)


def calc_braking_time(velocity, max_deceleration):
    """Time to brake from ``velocity`` to rest at constant deceleration.

    Parameters
    ----------
    velocity : Quantity
        Nonnegative forward speed in m/s.
    max_deceleration : Quantity
        Positive braking deceleration bound in m/s^2.

    Returns
    -------
    Quantity
        Braking time in seconds.

    Notes
    -----
    Equation:
        t_brake = v / a

    Assumptions: Speed is nonnegative and the positive braking deceleration is constant.

    Excludes: Reaction time, jerk ramps, and speed-dependent braking.

    References
    ----------
    The constant-acceleration relation v = v0 + a * t is evaluated at rest (OpenStax, University
    Physics Volume 1,
    Sec. 3.4, Eq. 3.12).

    Derivation: Integrate dv/dt = -a to rest to get elapsed time v/a.

    Examples
    --------
    >>> from mlsysim.physics.robotics.stopping import calc_braking_time
    >>> from mlsysim.core.units import ureg
    >>> calc_braking_time(ureg('1 m/s'), ureg('1 m/s**2')) == ureg('1 s')
    True
    """
    validate_nonnegative(velocity, "velocity")
    validate_positive(max_deceleration, "max_deceleration")
    return (velocity / max_deceleration).to(ureg.second)


def calc_travel_between_speeds(start_velocity, end_velocity, duration):
    """Distance covered while speed changes uniformly between two recorded values.

    With a uniform change in speed, the average of the endpoint speeds is also the average over
    the whole interval.

    Parameters
    ----------
    start_velocity : Quantity
        Nonnegative initial speed in m/s.
    end_velocity : Quantity
        Nonnegative final speed in m/s.
    duration : Quantity
        Nonnegative elapsed time in s.

    Returns
    -------
    Quantity
        Distance in meters.

    Notes
    -----
    Equation:
        x = (v_start + v_end) / 2 * t

    With equal speeds this is the delay travel v * tau of the stopping budget;
    with two recorded speeds it is the trapezoid estimate of the distance
    covered between them.

    Assumptions: Both endpoint speeds and duration are nonnegative; speed varies linearly
    between endpoints.

    Excludes: Unobserved nonlinear speed changes and reverse travel.

    References
    ----------
    Constant-acceleration travel is x = (v0 + v) / 2 * t (OpenStax,
    University Physics Volume 1, Sec. 3.4, Eq. 3.10 with Eq. 3.11).
    https://openstax.org/books/university-physics-volume-1/pages/3-4-motion-with-constant-acceleration

    Derivation: Integrate the linear velocity interpolation: mean endpoint speed times elapsed
    duration.

    Examples
    --------
    >>> from mlsysim.physics.robotics.stopping import calc_travel_between_speeds
    >>> from mlsysim.core.units import ureg
    >>> calc_travel_between_speeds(ureg('1 m/s'), ureg('1 m/s'), ureg('1 s')) == ureg('1 m')
    True
    """
    validate_nonnegative(start_velocity, "start_velocity")
    validate_nonnegative(end_velocity, "end_velocity")
    validate_nonnegative(duration, "duration")
    return (0.5 * (start_velocity + end_velocity) * duration).to(ureg.meter)


def calc_smoothstep_braking_blend(entry_velocity, deceleration, window):
    """Final velocity and displacement as a smoothstep blends cruise into braking.

    The brakes build force gradually across the window. Braking late removes speed but saves
    little distance because the robot has already covered most of the window at close to cruise
    speed.

    Parameters
    ----------
    entry_velocity : Quantity
        Nonnegative speed at onset in m/s.
    deceleration : Quantity
        Positive braking deceleration in m/s^2.
    window : Quantity
        Positive blend duration in s.

    Returns
    -------
    dict
        ``exit_speed`` is signed velocity (m/s) and ``travel`` is signed displacement (m).

    Notes
    -----
    Equation:
        a(t) = -a_b alpha(t / T),  alpha(s) = 10 s^3 - 15 s^4 + 6 s^5
        v_exit = v0 - a_b T / 2          (the integral of alpha over [0, 1] is 1/2)
        d_blend = v0 T - a_b T^2 / 7     (the integral of (1 - s) alpha over [0, 1] is 1/7)

    The quintic smoothstep has zero first and second derivatives at both ends,
    so the commanded deceleration rises from zero to a_b with continuous jerk.

    Assumptions: Entry speed is nonnegative; positive deceleration rises through a quintic
    smoothstep over a positive window. The intended regime avoids reversing before the window
    ends.

    Excludes: A stop at zero velocity. A long window lets the robot reverse and can
    even give negative displacement.

    Using the quintic to ramp a braking command is a modeling choice of this package, not a
    published result.

    References
    ----------
    Derivation: Integrate the quintic once for velocity and twice for displacement; the full-
    window integrals are one-half and one-seventh.

    Perlin (2002), "Improving Noise." ACM SIGGRAPH 2002.
    https://mrl.cs.nyu.edu/~perlin/paper445.pdf, Sec. 3, "Modifications", is the source of
    the quintic polynomial only.

    Examples
    --------
    >>> from mlsysim.physics.robotics.stopping import calc_smoothstep_braking_blend
    >>> from mlsysim.core.units import ureg
    >>> calc_smoothstep_braking_blend(ureg('1 m/s'), ureg('1 m/s**2'),
    ...     ureg('1 s'))['exit_speed'].check('[length]/[time]')
    True
    """
    validate_nonnegative(entry_velocity, "entry_velocity")
    validate_positive(deceleration, "deceleration")
    validate_positive(window, "window")
    v_exit = (entry_velocity - deceleration * window / 2).to(ureg.meter / ureg.second)
    travel = (entry_velocity * window - deceleration * window**2 / 7).to(ureg.meter)
    return {"exit_speed": v_exit, "travel": travel}


def calc_blend_reserve_use(entry_velocity, deceleration, max_jerk, window, tick):
    """Largest growth, over a smoothstep blend's ticks, of travel plus the backup stop.

    At each tick, imagine starting the backup stop (the resident stop). Add the distance
    already traveled to the distance that stop would take from the current speed. The largest
    increase over stopping at the start estimates the extra clearance needed at those ticks.

    Parameters
    ----------
    entry_velocity : Quantity
        Nonnegative speed at onset in m/s.
    deceleration : Quantity
        Positive braking deceleration in m/s^2.
    max_jerk : Quantity
        Positive jerk bound in m/s^3.
    window : Quantity
        Positive blend duration in s.
    tick : Quantity
        Positive permission sampling interval in s.

    Returns
    -------
    Quantity
        Reserve use in millimeters.

    Notes
    -----
    Equation:

    At each permission tick i of a blend of length T from cruise into braking,
    u = min(i * tick / T, 1); the blended speed and travel follow from the
    once- and twice-integrated smoothstep:

        A1(u) = u^6 - 3 u^5 + 2.5 u^4,   A2(u) = u^7 / 7 - u^6 / 2 + u^5 / 2
        v(u) = v0 - a T A1(u),            x(u) = v0 T u - a T^2 A2(u)
        use = max_i [ x(u_i) + d_S(v(u_i)) ] - d_S(v0)

    where d_S is the resident jerk-limited stop (``calc_scurve_stop_distance``).
    At each tick the backup stop starts at the current speed but assumes zero acceleration.
    If the robot is already braking, it may have too little speed left to release the brakes
    within the jerk limit without reversing. The calculation skips that check. Once the
    blend reaches zero speed, later ticks use the same stopping point.

    Assumptions: Positive window and tick define a finite permission grid; positive deceleration
    and jerk define the resident stop. Travel ends when the robot first comes to rest.

    Excludes: Between-tick maxima, acceleration-aware resident stopping, tracking error, and
    safety certification.

    The reserve-use measure is a modeling choice of this package, not a published result.

    References
    ----------
    Derivation: At each sampled permission time, integrate the blend and add the resident zero-
    acceleration stop; subtract the original stop distance and take the largest sampled growth.

    Perlin (2002), "Improving Noise." ACM SIGGRAPH 2002.
    https://mrl.cs.nyu.edu/~perlin/paper445.pdf, Sec. 3, "Modifications", is the source of
    the quintic polynomial only.

    Examples
    --------
    >>> from mlsysim.physics.robotics.stopping import calc_blend_reserve_use
    >>> from mlsysim.core.units import ureg
    >>> calc_blend_reserve_use(ureg('1 m/s'), ureg('1 m/s**2'), ureg('1 m/s**3'), ureg('0.1 s'),
    ...     ureg('0.01 s')).check('[length]')
    True
    """
    validate_positive(window, "window")
    validate_positive(tick, "tick")
    d_start = calc_scurve_stop_distance(entry_velocity, deceleration, max_jerk)
    dv_full = (deceleration * window).to(ureg.meter / ureg.second)
    v0 = entry_velocity.to(ureg.meter / ureg.second)
    a1_stop = (v0 / dv_full).to("").magnitude

    u_stop = None
    x_stop = None
    # If the full blend would reverse motion, find the first zero of v(u) by bisection.
    if a1_stop < 0.5:
        lo, hi = 0.0, 1.0
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            if mid**6 - 3.0 * mid**5 + 2.5 * mid**4 < a1_stop:
                lo = mid
            else:
                hi = mid
        u_stop = hi
        a2_stop = u_stop**7 / 7.0 - u_stop**6 / 2.0 + u_stop**5 / 2.0
        x_stop = (v0 * window * u_stop - deceleration * window**2 * a2_stop).to(ureg.meter)

    n = ceil_count((window / tick).to("").magnitude)
    worst = 0.0
    for i in range(n + 1):
        u = min((i * tick / window).to("").magnitude, 1.0)
        if u_stop is not None and u >= u_stop:
            grow = x_stop - d_start
        else:
            a1 = u**6 - 3 * u**5 + 2.5 * u**4
            a2 = u**7 / 7 - u**6 / 2 + u**5 / 2
            v = max(0.0, (v0 - dv_full * a1).magnitude) * (ureg.meter / ureg.second)
            x = entry_velocity * window * u - deceleration * window**2 * a2
            grow = x + calc_scurve_stop_distance(v, deceleration, max_jerk) - d_start
        worst = max(worst, grow.to(ureg.millimeter).magnitude)
    return worst * ureg.millimeter
