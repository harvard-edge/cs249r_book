"""How a motor heats under load and how winding resistance limits its speed.

Start with ``calc_first_order_temperature`` for a steady load with known equilibrium
temperature. Its inverse gives the time to a temperature limit. For repeated pulses,
``calc_periodic_burst_peak_rise`` takes the power dissipated as heat and includes heat
left from earlier pulses. Hot copper raises resistance, leaving less voltage for back EMF.

The gearing functions compare joint acceleration across gear ratios. At contact,
``calc_contact_force_rate`` translates approach speed into the rate at which force rises.

Sources: the first-order lumped thermal model and copper's linear resistance
coefficient are standard (Incropera and DeWitt, Fundamentals of Heat and Mass
Transfer, lumped capacitance; NBS Handbook 100, Copper Wire Tables); the
inertia match N* = sqrt(J_load / J_rotor) and the brushless terminal equation
follow Lynch and Park, Modern Robotics (2017), Sec. 8.9, and Krishnan,
Permanent Magnet Synchronous and Brushless DC Motor Drives (CRC Press, 2010).
"""

from __future__ import annotations

import math

from mlsysim.core.units import ureg
from mlsysim.core._validation import validate_positive, validate_nonnegative


def _k(t):
    """Convert a temperature to absolute kelvin, accepting degC offsets."""
    return t.to(ureg.kelvin)


def calc_copper_resistance_factor(temperature, alpha, reference_temperature):
    """Calculate winding resistance relative to its reference value.

    Warmer copper resists current more strongly. The coefficient gives the fractional change
    in resistance per degree relative to the reference temperature.

    Parameters
    ----------
    temperature : Quantity
        Winding temperature, convertible to absolute kelvin.
    alpha : Quantity
        Linear temperature coefficient, in inverse kelvin.
    reference_temperature : Quantity
        Reference temperature of the resistance measurement, convertible to kelvin.

    Returns
    -------
    float
        Dimensionless resistance ratio R(T)/R(T_0).

    Notes
    -----
    Equation: R(T)/R(T_0) = 1 + alpha * (T - T_0).
    Assumptions: alpha is constant over the temperature interval and the reference
    resistance is positive. Offset temperatures are converted to kelvin first.
    Excludes: nonlinear resistivity, self-heating feedback, and frequency effects.
    The caller must keep the linear approximation in its physical regime.

    References
    ----------
    Derivation: first-order expansion of resistivity about the reference
    temperature, with alpha = (1/R_0) dR/dT at that temperature.

    OpenStax (2016), "University Physics Volume 2," Sec. 9.3 "Resistivity and
    Resistance," Eq. 9.10; Table 9.1 lists the coefficient for copper.
    https://openstax.org/books/university-physics-volume-2/pages/9-3-resistivity-and-resistance

    Examples
    --------
    >>> calc_copper_resistance_factor(300 * ureg.K, 0.004 / ureg.K, 300 * ureg.K)
    1.0
    """
    return float((1 + alpha * (_k(temperature) - _k(reference_temperature))).to("").magnitude)


def calc_first_order_temperature(elapsed, start, asymptote, time_constant):
    """Evolve a lumped winding temperature under constant heating.

    As the winding warms, it sheds more heat to its surroundings. The closer it gets to
    equilibrium, the more slowly its temperature changes.

    Parameters
    ----------
    elapsed : Quantity
        Elapsed time, nonnegative, in seconds or compatible units.
    start : Quantity
        Initial absolute temperature, convertible to kelvin.
    asymptote : Quantity
        Constant equilibrium temperature, convertible to kelvin.
    time_constant : Quantity
        Positive thermal time constant, in seconds or compatible units.

    Returns
    -------
    Quantity
        Absolute temperature in kelvin.

    Notes
    -----
    Equation: T(t) = T_inf - (T_inf - T_0) exp(-t/tau).
    Assumptions: one uniform thermal state, constant thermal resistance and
    capacitance, and a constant heat input during the interval.
    Excludes: spatial gradients, changing cooling conditions, and temperature-dependent
    losses. The function rejects negative elapsed time and nonpositive time constants.

    References
    ----------
    Derivation: solve the lumped heat balance dT/dt = (T_inf - T)/tau with
    initial condition T(0) = T_0.

    Examples
    --------
    >>> calc_first_order_temperature(0 * ureg.s, 300 * ureg.K, 350 * ureg.K,
    ...     10 * ureg.s) == 300 * ureg.K
    True
    """
    validate_nonnegative(elapsed, "elapsed")
    validate_positive(time_constant, "time_constant")
    x = (elapsed / time_constant).to("").magnitude
    return (_k(asymptote) - (_k(asymptote) - _k(start)) * math.exp(-x)).to(ureg.kelvin)


def calc_first_order_time_to_temperature(start, target, asymptote, time_constant):
    """Invert the first-order heating or cooling trajectory.

    Each time constant shrinks the remaining temperature gap by the same factor. The logarithm
    counts how many such intervals it takes to reach the target.

    Parameters
    ----------
    start : Quantity
        Initial absolute temperature, convertible to kelvin.
    target : Quantity
        Target temperature between the initial state and asymptote; convertible to kelvin.
    asymptote : Quantity
        Constant equilibrium temperature, convertible to kelvin.
    time_constant : Quantity
        Positive thermal time constant, in seconds or compatible units.

    Returns
    -------
    Quantity or None
        Time in seconds. The starting temperature takes zero time. Any other target
        outside the open interval between start and equilibrium returns None.

    Notes
    -----
    Equation: t = tau * ln((T_inf - T_0)/(T_inf - T_target)); the cooling
    branch uses the equivalent ratio (T_0 - T_inf)/(T_target - T_inf).
    Assumptions: Heating or cooling conditions remain constant. The winding approaches
    equilibrium without reaching it in finite time unless it starts there.
    Excludes: Changes in heat input or cooling during the interval.

    References
    ----------
    Derivation: rearrange the exponential solution of
    :func:`calc_first_order_temperature` and take its natural logarithm. This
    function combines the first-order response of a lumped-capacitance body
    (Newton's law of cooling) with that inversion; the combination is this package's.

    Wikipedia, "Newton's law of cooling," section "First-order transient response
    of lumped-capacitance objects."
    https://en.wikipedia.org/wiki/Newton%27s_law_of_cooling

    Examples
    --------
    >>> calc_first_order_time_to_temperature(300 * ureg.K, 300 * ureg.K, 350 * ureg.K,
    ...     10 * ureg.s).m_as('s')
    0.0
    """
    validate_positive(time_constant, "time_constant")
    t0 = _k(start).magnitude
    tt = _k(target).magnitude
    ti = _k(asymptote).magnitude
    if tt == t0:
        return 0.0 * ureg.second
    if t0 < tt < ti:
        ratio = (ti - t0) / (ti - tt)
        return (time_constant * math.log(ratio)).to(ureg.second)
    if ti < tt < t0:
        ratio = (t0 - ti) / (tt - ti)
        return (time_constant * math.log(ratio)).to(ureg.second)
    return None


def calc_periodic_burst_peak_rise(power, thermal_resistance, on_time, period, time_constant):
    """Calculate steady-cycle peak temperature rise under periodic heating.

    The winding may still be warm when the next pulse starts. The numerator describes the rise
    from a single pulse starting at ambient. The denominator accounts for heat carried over
    from earlier pulses.

    Parameters
    ----------
    power : Quantity
        Nonnegative heat dissipation during the on interval, in watts.
    thermal_resistance : Quantity
        Positive thermal resistance to ambient, in kelvin/watt.
    on_time : Quantity
        On duration, from zero to period, in seconds.
    period : Quantity
        Positive cycle duration, in seconds.
    time_constant : Quantity
        Positive lumped thermal time constant, in seconds.

    Returns
    -------
    Quantity
        Peak rise above ambient in kelvin after many identical cycles.

    Notes
    -----
    Equation: delta_T_peak = P theta * (1 - exp(-t_on/tau)) /
    (1 - exp(-period/tau)).
    Assumptions: periodic square-wave heat input, zero heat input in the off
    interval, and constant thermal properties. The function checks pulse timing after
    dividing by the time constant. Supply a positive time constant and thermal resistance
    and nonnegative heating power.
    Excludes: transient startup cycles, changing ambient temperature, and separate
    thermal states for windings, housing, and coolant.

    References
    ----------
    Derivation: equate the temperature at the start of successive heating and
    cooling cycles using the first-order exponential solution.

    Examples
    --------
    >>> rise = calc_periodic_burst_peak_rise(10 * ureg.W, 2 * ureg.K / ureg.W, 5 * ureg.s,
    ...     5 * ureg.s, 10 * ureg.s)
    >>> round(rise.m_as('K'), 8) == (10 * ureg.W * 2 * ureg.K / ureg.W).m_as('K')
    True
    """
    on = (on_time / time_constant).to("").magnitude
    cyc = (period / time_constant).to("").magnitude
    if not 0 <= on <= cyc or cyc == 0:
        raise ValueError(f"on_time must lie in [0, period], got on_time={on_time}, period={period}")
    # expm1 preserves the small temperature change when a pulse is short compared with tau.
    return (power * thermal_resistance * math.expm1(-on) / math.expm1(-cyc)).to(ureg.kelvin)


def calc_voltage_limited_speed(torque, torque_constant, terminal_resistance, supply_voltage, no_load_speed):
    """Estimate brushless-motor speed at the available terminal voltage.

    More torque requires more current. The winding then takes a larger share of the supply
    voltage, leaving less for the back EMF that rises with speed. In a balanced motor,
    the equivalent star winding has half the measured terminal resistance per phase.
    The voltage difference between phases has a peak sqrt(3) times the phase peak.
    Together these give the sqrt(3)/2 factor below.

    Parameters
    ----------
    torque : Quantity
        Requested nonnegative output torque, in newton meters.
    torque_constant : Quantity
        Positive torque per amplitude-invariant phase current, in newton meters/ampere.
    terminal_resistance : Quantity
        Nonnegative line-to-line winding resistance, in ohms.
    supply_voltage : Quantity
        Positive DC supply voltage, in volts.
    no_load_speed : Quantity
        Positive measured no-load angular speed at the supply voltage, in rpm or compatible units.

    Returns
    -------
    Quantity
        Voltage-limited speed in revolutions/minute; can be negative if the resistive drop exceeds
        supply.

    Notes
    -----
    Equation: K_e,LL = V/omega_0 and omega =
    [V - (sqrt(3)/2) R_TT torque/K_t] / K_e,LL.
    Assumptions: amplitude-invariant sinusoidal phase current and a constant motor
    resistance; no-load speed supplies the line-to-line back-EMF coefficient.
    The factor sqrt(3)/2 is this package's assumption, not a published form. It
    takes a star-connected phase resistance of R_TT/2 and a line-to-line peak of
    sqrt(3) times the phase peak. The result depends on whether the supplied torque
    constant is per peak phase ampere, per RMS ampere, or per DC ampere.
    ``mlsysim.physics.drivetrain.calc_drive_voltage_headroom`` uses the six-step
    form V = e + I R instead, so for the same resistance and current the two
    resistive drops differ by the factor sqrt(3)/2, about 0.866.
    Excludes: inductive transients, inverter modulation limits, and saturation.
    The inductive drop omega L i lowers the true speed limit and is ignored.
    A negative result indicates an infeasible requested operating point; it is
    not clipped into a feasible motor speed.

    References
    ----------
    Derivation: substitute phase current i = torque/K_t into the steady motor
    terminal balance V = K_e,LL omega + (sqrt(3)/2) R_TT i. The current convention
    must match the supplied torque constant. This function combines the DC motor
    terminal equation and speed-torque line of the source with a three-phase
    conversion factor of sqrt(3)/2; the combination and the factor are this package's.

    Lynch and Park (2017), "Modern Robotics: Mechanics, Planning, and Control,"
    Sec. 8.9.1 "DC Motors and Gearing," Eq. (8.102) and the speed-torque line.
    https://hades.mech.northwestern.edu/images/7/7f/MR.pdf (bibliography key: lynch2017modern).

    Examples
    --------
    >>> speed = calc_voltage_limited_speed(0 * ureg.N * ureg.m, 1 * ureg.N * ureg.m / ureg.A,
    ...     1 * ureg.ohm, 24 * ureg.V, 100 * ureg.rpm)
    >>> round(speed.m_as('rpm'), 8) == 100
    True
    """
    validate_nonnegative(torque, "torque")
    validate_positive(no_load_speed, "no_load_speed")
    k_e = (supply_voltage / no_load_speed.to(ureg.radian / ureg.second)).to(ureg.volt * ureg.second / ureg.radian)
    drop = (math.sqrt(3) / 2 * terminal_resistance * (torque / torque_constant)).to(ureg.volt)
    return ((supply_voltage - drop) / k_e).to(ureg.revolution / ureg.minute)


def calc_inertia_matched_ratio(load_inertia, rotor_inertia) -> float:
    """Find the ideal gear ratio that maximizes joint acceleration.

    A larger reduction multiplies torque at the joint, but the rotor must spin faster. Its
    inertia as seen at the joint grows with the square of the reduction. Acceleration peaks
    when that inertia equals the load inertia.

    Parameters
    ----------
    load_inertia : Quantity
        Positive load inertia at the output shaft, in kilogram meter squared.
    rotor_inertia : Quantity
        Positive rotor inertia at the motor shaft, in kilogram meter squared.

    Returns
    -------
    float
        Dimensionless ideal reduction ratio; no minimum gear ratio is imposed.

    Notes
    -----
    Equation: N_star = sqrt(J_load/J_rotor).
    Assumptions: constant motor torque and an ideal lossless transmission, with
    acceleration proportional to N/(J_load + N^2 J_rotor).
    Excludes: gear inertia, friction, motor speed limits, efficiency, and discrete
    available gear ratios.

    References
    ----------
    Derivation: differentiate N/(J_load + N^2 J_rotor) with respect to N;
    the stationary point satisfies N^2 J_rotor = J_load.

    Examples
    --------
    >>> calc_inertia_matched_ratio(1 * ureg.kg * ureg.m**2, 1 * ureg.kg * ureg.m**2)
    1.0
    """
    validate_positive(load_inertia, "load_inertia")
    validate_positive(rotor_inertia, "rotor_inertia")
    return math.sqrt((load_inertia / rotor_inertia).to("").magnitude)


def calc_peak_normalized_response(ratio: float) -> float:
    """Calculate the fraction of peak joint acceleration at a chosen gear ratio.

    For a geared joint, divide the chosen reduction by the inertia-matched reduction.
    Reciprocal ratios give the same fraction of peak acceleration.

    Parameters
    ----------
    ratio : float
        Dimensionless operating ratio x, normally nonnegative; e.g. gear ratio divided by its
        optimum.

    Returns
    -------
    float
        Dimensionless relative response; signed inputs produce signed outputs.

    Notes
    -----
    Equation: f(x) = 2x/(1 + x^2).
    Assumptions: the mechanism has the same linear-over-quadratic response shape;
    gear acceleration and ideal phase-short braking are possible applications.
    Excludes: mechanism-specific limits and parameter identification. This helper
    does not establish that a particular motor follows the assumed curve.

    References
    ----------
    Derivation: normalize x/(1 + x^2) by its value at x = 1; the denominator
    stays positive for finite real x.

    Examples
    --------
    >>> calc_peak_normalized_response(1.0)
    1.0
    """
    return 2 * ratio / (1 + ratio**2)


def calc_contact_force_rate(stiffness, approach_velocity):
    """Calculate contact force buildup against a linear elastic surface.

    At constant speed the surface compresses by the same distance in equal time intervals. A stiffer
    surface adds more force for that distance.

    Parameters
    ----------
    stiffness : Quantity
        Positive contact stiffness, in newton/meter.
    approach_velocity : Quantity
        Nonnegative penetration speed, in meter/second.

    Returns
    -------
    Quantity
        Force increase rate in newton/millisecond.

    Notes
    -----
    Equation: dF/dt = k v.
    Assumptions: Hookean contact F = k x and constant nonnegative penetration speed.
    Excludes: damping, finite-mass impact dynamics, plastic deformation, and force
    controller response. This rate is not a contact-safety certification.

    References
    ----------
    Derivation: differentiate F = k x with constant stiffness and dx/dt = v.
    This function combines the Hooke's-law spring force of the source with a
    time derivative at constant speed; the combination is this package's.

    OpenStax (2016), "University Physics Volume 1," Sec. 8.1 "Potential Energy of a
    System" (spring force; potential energy Eq. 8.7).
    https://openstax.org/books/university-physics-volume-1/pages/8-1-potential-energy-of-a-system

    Examples
    --------
    >>> calc_contact_force_rate(1000 * ureg.N / ureg.m, 0 * ureg.m / ureg.s).m_as('N/ms')
    0.0
    """
    validate_positive(stiffness, "stiffness")
    validate_nonnegative(approach_velocity, "approach_velocity")
    return (stiffness * approach_velocity).to(ureg.newton / ureg.millisecond)
