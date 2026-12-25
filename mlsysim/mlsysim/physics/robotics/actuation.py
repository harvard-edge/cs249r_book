"""How a robot's motion loads its joints, compresses a contact, and draws on its power supply.

Start with ``calc_contact_force``. A spring pushes harder as the tool presses farther into it.
Which force estimate to use depends on what the motor does after contact.

- If the motor holds speed, the yield deadline gives the time left before the force limit.
- If a sensor trips, the tripwire calculation gives the force when the brake command starts.
  The stiffness bound also counts travel while the arm slows down.
- If the drive switches off, the arm still carries kinetic energy. The coasting calculation
  includes compression already present at release. For an unloaded spring, start with
  ``calc_transient_impact_force``, which also allows the other body to recoil.

Away from contact, reflected inertia sets the torque needed to accelerate the rotor. The
blend functions spread a command change over time. The pendulum and spill estimates describe
limits set by gravity. The voltage functions explain how a motor current surge can slow
logic on a shared supply.
"""

from __future__ import annotations

import math

from mlsysim.core.units import ureg
from mlsysim.core._validation import validate_at_least, validate_nonnegative, validate_positive


def calc_kinetic_energy(mass, velocity):
    """Calculate kinetic energy of a translating body.

    Parameters
    ----------
    mass : Quantity
        Total mass of the body (e.g. kg).
    velocity : Quantity
        Translational velocity (e.g. m/s).

    Returns
    -------
    Quantity
        Kinetic energy in Joules.

    Notes
    -----
    Equation:
        E_k = 0.5 * m * v^2

    Assumptions: A translating point mass has nonrelativistic speed; mass is positive and speed
    is nonnegative.

    Excludes: Rotation, deformation, and dissipated energy.

    References
    ----------
    OpenStax, University Physics Volume 1, Sec. 7.2, Eq. 7.6.

    Derivation: Integrating Newtonian work m v dv from rest gives m v squared divided by two.

    Examples
    --------
    >>> from mlsysim.physics.robotics.actuation import calc_kinetic_energy
    >>> from mlsysim.core.units import ureg
    >>> calc_kinetic_energy(ureg('2 kg'), ureg('3 m/s')).check('[energy]')
    True
    """
    validate_positive(mass, "mass")
    validate_nonnegative(velocity, "velocity")

    energy = 0.5 * mass * (velocity**2)
    return energy.to(ureg.joule)


def calc_reflected_inertia(gear_ratio: float, rotor_inertia):
    """Calculate reflected rotor inertia felt at the actuator output shaft.

    The rotor spins faster than the joint by the gear ratio. Its kinetic energy grows with the
    square of speed, so the inertia that stores the same energy at joint speed grows with the square
    of the ratio.

    Parameters
    ----------
    gear_ratio : float
        Transmission reduction ratio N (>= 1.0).
    rotor_inertia : Quantity
        Unloaded rotor moment of inertia (e.g. kg * m^2).

    Returns
    -------
    Quantity
        Reflected inertia in kg * m^2.

    Notes
    -----
    Equation:
        J_reflected = N^2 * J_rotor

    Assumptions: The ideal gear reduction has ratio at least one and a rigid rotor.

    Excludes: Gear compliance, efficiency losses, and load inertia.

    References
    ----------
    Lynch and Park, Modern Robotics, Cambridge University Press, 2017,
    Sec. 8.9.2 ("Apparent Inertia"), where G^2 * I_rotor is the rotor's
    apparent (often called reflected) inertia for gear ratio G.

    Derivation: Equate rotor kinetic energy to output-shaft kinetic energy with rotor speed N
    times output speed.

    Examples
    --------
    >>> from mlsysim.physics.robotics.actuation import calc_reflected_inertia
    >>> from mlsysim.core.units import ureg
    >>> calc_reflected_inertia(2, ureg('1 kg*m**2')) == 4 * ureg('1 kg*m**2')
    True
    """
    validate_at_least(gear_ratio, 1.0, "gear_ratio")
    validate_positive(rotor_inertia, "rotor_inertia")
    reflected = (gear_ratio**2) * rotor_inertia
    return reflected.to(ureg.kilogram * ureg.meter**2)


def calc_seam_acceleration_torque_jump(gear_ratio: float, rotor_inertia, delta_accel):
    """Calculate the jump in joint torque needed to accelerate the rotor at a segment boundary.

    Two motion segments can meet at the same position and speed yet demand different accelerations.
    The motor must change torque at that instant to accelerate the rotor at the new rate.

    Parameters
    ----------
    gear_ratio : float
        Transmission reduction ratio N (>= 1.0).
    rotor_inertia : Quantity
        Unloaded rotor moment of inertia (e.g. kg * m^2).
    delta_accel : Quantity
        Discontinuous acceleration step across the seam (e.g. rad / s^2).

    Returns
    -------
    Quantity
        Change in output torque due to rotor inertia in Newton-meters.

    Notes
    -----
    When an unblended trajectory transition injects an acceleration discontinuity
    delta_accel across a discrete boundary, the transmission's reflected rotor inertia
    amplifies the required inertial reaction torque at the output joint.

    Equation:
        tau_spike = J_reflected * delta_accel = (N^2 * J_rotor) * delta_accel

    Assumptions: A positive rotor inertia is reflected through an ideal reduction; the
    acceleration jump is nonnegative.

    Excludes: Link/load inertia, friction, gear compliance, and finite controller response.

    References
    ----------
    The torque relation tau = I * alpha (OpenStax, University Physics Volume 1, Sec. 10.7,
    Eq. 10.25) applied to the rotor's apparent (reflected) inertia
    G^2 * I_rotor (Lynch and Park, Modern Robotics, Cambridge University
    Press, 2017, Sec. 8.9.2). Link inertia, load, friction, and gear
    compliance are omitted, so this is the reflected-rotor share of the spike;
    treating the seam as an instantaneous acceleration step is a modeling
    assumption. The combination of the two published parts is this package's.

    Derivation: Multiply the gear-reflected inertia N squared J by the acceleration jump.

    Examples
    --------
    >>> from mlsysim.physics.robotics.actuation import calc_seam_acceleration_torque_jump
    >>> from mlsysim.core.units import ureg
    >>> calc_seam_acceleration_torque_jump(2, ureg('1 kg*m**2'),
    ...     ureg('1 rad/s**2')).check('[force]*[length]')
    True
    """
    validate_at_least(gear_ratio, 1.0, "gear_ratio")
    validate_positive(rotor_inertia, "rotor_inertia")
    validate_nonnegative(delta_accel, "delta_accel")

    reflected_inertia = calc_reflected_inertia(gear_ratio, rotor_inertia)
    torque_spike = reflected_inertia * delta_accel
    return torque_spike.to(ureg.newton * ureg.meter)


def calc_inverted_pendulum_fall_time(
    effective_length,
    gravity=None,
    theta_0=None,
    theta_fall=None,
):
    """Calculate characteristic instability timescale or fall duration for an inverted pendulum.

    As the body tips, gravity pulls it farther from upright. A longer pendulum tips more slowly
    because its inertia grows faster with length than the torque from gravity.

    Parameters
    ----------
    effective_length : Quantity
        Center-of-mass height or pendulum leg length L (e.g. meter).
    gravity : Quantity, optional
        Gravitational acceleration g (defaults to 9.80665 m/s^2).
    theta_0 : Quantity or float, optional
        Positive initial tilt from vertical. Supply both angles or neither.
    theta_fall : Quantity or float, optional
        Fall angle above theta_0. Both bare angles use radians. Use quantities for degrees.

    Returns
    -------
    Quantity
        Characteristic timescale or fall duration in seconds.

    Notes
    -----
    Equation:

    Near vertical, gravity makes angular acceleration proportional to tilt.
    The equation ``d^2 theta / dt^2 = (g / L) * theta`` gives the growth time
    ``tau_0 = sqrt(L / g)``. For a fall from rest at theta_0 to theta_fall,
    ``t_fall = tau_0 * acosh(theta_fall / theta_0)``.

    Assumptions: The pendulum has positive length and gravity. The optional fall estimate
    assumes small angles and zero initial angular velocity. It is the exact solution of the
    linearized equation for any theta_fall above theta_0.

    Excludes: Nonlinear large-angle motion, active balancing, and a proof that the chosen angle
    implies irrecoverability.

    References
    ----------
    The linear inverted pendulum has natural frequency
    omega_0 = sqrt(g / h), so tau_0 = sqrt(L / g) (Caron, "Biped Stabilization
    by Linear Feedback of the Variable-Height Inverted Pendulum Model",
    arXiv:1909.07732, Sec. II, the sentence after Eq. (3);
    https://arxiv.org/abs/1909.07732). The t_fall expression is derived here, not
    taken from a published model. With zero initial angular velocity the
    linearized solution is theta(t) = theta_0 * cosh(t / tau_0), so
    t = tau_0 * acosh(theta_fall / theta_0). The small-angle
    linearization loses accuracy as theta_fall grows.

    Derivation: The linearized equation has timescale sqrt(L/g); solving
    theta_0 * cosh(t / tau_0) = theta_fall for t gives the fall time.

    Examples
    --------
    >>> from mlsysim.physics.robotics.actuation import calc_inverted_pendulum_fall_time
    >>> from mlsysim.core.units import ureg
    >>> calc_inverted_pendulum_fall_time(ureg('1 m')).check('[time]')
    True
    """
    import math

    validate_positive(effective_length, "effective_length")
    if gravity is None:
        gravity = 9.80665 * (ureg.meter / (ureg.second**2))
    else:
        validate_positive(gravity, "gravity")

    tau_0 = ((effective_length / gravity) ** 0.5).to(ureg.second)

    if (theta_0 is None) != (theta_fall is None):
        raise ValueError("theta_0 and theta_fall must both be provided or both be omitted.")

    if theta_0 is not None and theta_fall is not None:
        th0 = theta_0.to(ureg.radian).magnitude if hasattr(theta_0, "to") else float(theta_0)
        th_f = theta_fall.to(ureg.radian).magnitude if hasattr(theta_fall, "to") else float(theta_fall)
        if th0 <= 0.0 or th_f <= th0:
            raise ValueError(f"theta_fall ({th_f}) must be greater than theta_0 ({th0}) > 0")
        t_fall = tau_0 * math.acosh(th_f / th0)
        return t_fall.to(ureg.second)

    return tau_0.to(ureg.second)


def calc_voltage_droop(current, internal_resistance):
    """Calculate DC bus voltage droop across internal battery and cable resistance.

    A motor surge increases the voltage drop across wiring shared with the processor.
    A regulator can hold the processor voltage steady until its input falls too low.

    Parameters
    ----------
    current : Quantity
        Total instantaneous draw current across actuators and compute (e.g. Amperes).
    internal_resistance : Quantity
        Combined battery internal DC resistance and harness resistance (e.g. Ohms).

    Returns
    -------
    Quantity
        Voltage droop in Volts.

    Notes
    -----
    Equation:
        Delta_V = I * R_internal

    Assumptions: Current is nonnegative and a positive lumped DC resistance describes the path.

    Excludes: Inductance, capacitance, and frequency-dependent impedance.

    References
    ----------
    Ohm's law, V = I R (OpenStax (2016), "University Physics Volume 2," Sec. 9.4
    "Ohm's Law," Eq. 9.11).
    https://openstax.org/books/university-physics-volume-2/pages/9-4-ohms-law

    Derivation: Ohm's law applied to the series resistance gives I R.

    Examples
    --------
    >>> from mlsysim.physics.robotics.actuation import calc_voltage_droop
    >>> from mlsysim.core.units import ureg
    >>> calc_voltage_droop(ureg('2 A'), ureg('1 ohm')) == ureg('2 V')
    True
    """
    validate_nonnegative(current, "current")
    validate_positive(internal_resistance, "internal_resistance")

    droop = current * internal_resistance
    return droop.to(ureg.volt)


def calc_contact_force(stiffness, displacement):
    """Calculate elastic contact force at a given spring compression.

    Parameters
    ----------
    stiffness : Quantity
        Positive linear spring stiffness in N/m.
    displacement : Quantity
        Nonnegative compression in m.

    Returns
    -------
    Quantity
        Elastic force in N.

    Notes
    -----
    Equation:
        F = k * delta_x

    Assumptions: The spring is linear with positive stiffness and nonnegative compression.

    Excludes: Damping, nonlinear material response, and dynamic impact trajectory.

    References
    ----------
    Derivation: Hooke's law gives force as stiffness times displacement.

    Examples
    --------
    >>> from mlsysim.physics.robotics.actuation import calc_contact_force
    >>> from mlsysim.core.units import ureg
    >>> calc_contact_force(ureg('100 N/m'), ureg('0.01 m')) == ureg('1 N')
    True
    """
    validate_positive(stiffness, "stiffness")
    validate_nonnegative(displacement, "displacement")
    f = stiffness.to(ureg.newton / ureg.meter) * displacement.to(ureg.meter)
    return f.to(ureg.newton)


def calc_contact_yield_deadline(yield_force, stiffness, approach_velocity):
    """Calculate the constant-speed contact deadline at a force threshold.

    The tool compresses the contact by the distance it travels after touching it. At constant speed
    the force rises steadily, and a stiffer surface leaves less time to react.

    Parameters
    ----------
    yield_force : Quantity
        Maximum permissible mechanical shock / yield force (e.g. N).
    stiffness : Quantity
        Contact environment stiffness (e.g. N/m).
    approach_velocity : Quantity
        Tool-center-point approach velocity (e.g. m/s).

    Returns
    -------
    Quantity
        Deadline duration in milliseconds.

    Notes
    -----
    Equation:

    At constant speed v, a spring of stiffness k develops force ``F(t) = k * v * t``.
    It reaches the threshold at ``t_deadline = F_yield / (k * v)``. If the arm must stop
    before then, allow for the distance it travels while braking.

    Assumptions: Positive approach speed stays constant while a positive linear stiffness
    accumulates force from zero.

    Excludes: Braking after detection, damping, initial preload, and safety certification.

    References
    ----------
    Derivation: Substitute compression v t into Hooke's law and solve k v t = F_yield.
    This function combines the Hooke's-law spring force of the source with compression
    at constant speed and solves for time; the combination is this package's.

    OpenStax (2016), "University Physics Volume 1," Sec. 8.1 "Potential Energy of a
    System" (spring force; potential energy Eq. 8.7).
    https://openstax.org/books/university-physics-volume-1/pages/8-1-potential-energy-of-a-system

    Examples
    --------
    >>> from mlsysim.physics.robotics.actuation import calc_contact_yield_deadline
    >>> from mlsysim.core.units import ureg
    >>> calc_contact_yield_deadline(ureg('10 N'), ureg('100 N/m'), ureg('1 m/s')).check('[time]')
    True
    """
    validate_positive(yield_force, "yield_force")
    validate_positive(stiffness, "stiffness")
    validate_positive(approach_velocity, "approach_velocity")

    f = yield_force.to(ureg.newton)
    k = stiffness.to(ureg.newton / ureg.meter)
    v = approach_velocity.to(ureg.meter / ureg.second)

    t = f / (k * v)
    return t.to(ureg.millisecond)


def calc_inductive_voltage_droop(loop_inductance, current_slew_rate):
    """Calculate inductive voltage drop during a current transient.

    The magnetic field around the supply loop changes as current rises. A sharper rise demands more
    voltage across the same inductance even when the final current is unchanged.

    Parameters
    ----------
    loop_inductance : Quantity
        Positive loop inductance in H.
    current_slew_rate : Quantity
        Positive current slew in A/s.

    Returns
    -------
    Quantity
        Inductive voltage drop in V.

    Notes
    -----
    Equation:
        Delta_V_ind = L * (dI / dt)

    Assumptions: A positive lumped loop inductance experiences a positive current slew.

    Excludes: Resistive droop, decoupling capacitance, and distributed PDN resonances.

    References
    ----------
    Derivation: The ideal inductor terminal relation is voltage L times the time derivative of
    current. The source states it with a minus sign; this function returns the magnitude.

    OpenStax (2016), "University Physics Volume 2," Sec. 14.2 "Self-Inductance and
    Inductors," Eq. 14.10.
    https://openstax.org/books/university-physics-volume-2/pages/14-2-self-inductance-and-inductors

    Examples
    --------
    >>> from mlsysim.physics.robotics.actuation import calc_inductive_voltage_droop
    >>> from mlsysim.core.units import ureg
    >>> calc_inductive_voltage_droop(ureg('1 H'), ureg('1 A/s')) == ureg('1 V')
    True
    """
    validate_positive(loop_inductance, "loop_inductance")
    validate_positive(current_slew_rate, "current_slew_rate")

    l = loop_inductance.to(ureg.henry)
    di_dt = current_slew_rate.to(ureg.ampere / ureg.second)
    dv = l * di_dt
    return dv.to(ureg.volt)


def calc_alpha_power_gate_delay_stretch(
    nominal_voltage,
    drooped_voltage,
    threshold_voltage=None,
    alpha: float = 1.3,
):
    """Estimate CMOS gate delay stretch using the alpha-power approximation.

    A lower supply reduces the charge a gate must move to switch. It also weakens the current that
    moves that charge. Near threshold the current falls so quickly that switching takes longer.

    Parameters
    ----------
    nominal_voltage : Quantity
        Nominal rail voltage in V, above threshold in the intended regime.
    drooped_voltage : Quantity
        Drooped rail voltage in V; must exceed threshold.
    threshold_voltage : Quantity, optional
        Threshold in V; None selects the assumed 0.42 V default.
    alpha : float, optional
        Dimensionless alpha-power exponent; assumed default is 1.3.

    Returns
    -------
    dict
        Dimensionless stretch_ratio and delay_expansion_percent relative to nominal delay.

    Notes
    -----
    Equation:

    Sakurai-Newton Alpha-Power Law:
        stretch_ratio = (V_droop / V_nom) * ((V_nom - V_th) / (V_droop - V_th))^alpha

    Assumptions: Both rail voltages exceed the threshold in the intended regime; threshold
    defaults to an assumed 0.42 V and exponent alpha to an assumed 1.3. Both defaults are
    this package's assumptions and have no published source.

    Excludes: Process-specific calibration, frequency control, temperature dependence, and
    behavior at or below threshold. The ratio keeps only the load-capacitance term of the
    alpha-power delay; the term that depends on input transition time is dropped, so the
    ratio holds for step inputs.

    References
    ----------
    Sakurai, T. (2004). Alpha Power-Law MOS Model (author's retrospective in 'A JSSC Classic Paper:
    The Simple Model of CMOS Drain Current'). IEEE Solid-State Circuits Society Newsletter
    9(4):4-5, October 2004.. Pages 4 and 5, Alpha Power-Law MOS Model, delay display. Divide the
    delay at the drooped supply by the nominal delay. Sakurai gives a typical exponent near 1.3 and
    leaves threshold variable. Sakurai and Newton (1990), JSSC not opened.
    https://www.eng.auburn.edu/~agrawvd/COURSE/READING/LOWP/alpha_power_law.pdf

    The 0.42 V threshold is an MLSysIM assumption with no published source. CMOS Analog IC Design,
    Problem 3.5, PDF p. 30, uses -0.42 V for PMOS and 0.4 V for NMOS.
    https://backend.orbit.dtu.dk/ws/portalfiles/portal/281854306/cmos_analog_ic_design_problems_and_solutions.pdf#page=30

    Derivation: Under the alpha-power approximation delay is proportional to ``V/(V-V_th)**alpha``;
    divide drooped delay by nominal delay.

    Examples
    --------
    >>> from mlsysim.physics.robotics.actuation import calc_alpha_power_gate_delay_stretch
    >>> from mlsysim.core.units import ureg
    >>> calc_alpha_power_gate_delay_stretch(ureg('1 V'), ureg('1 V'))['stretch_ratio'] == 1.0
    True
    """
    validate_positive(nominal_voltage, "nominal_voltage")
    validate_positive(drooped_voltage, "drooped_voltage")
    validate_positive(alpha, "alpha")

    v_th = (0.42 * ureg.volt) if threshold_voltage is None else threshold_voltage
    v_nom = nominal_voltage.to(ureg.volt).magnitude
    v_drop = drooped_voltage.to(ureg.volt).magnitude
    v_t = v_th.to(ureg.volt).magnitude

    if v_nom <= v_t:
        raise ValueError(f"Nominal voltage {v_nom} V is below or at threshold voltage {v_t} V (circuit stalls).")
    if v_drop <= v_t:
        raise ValueError(f"Drooped voltage {v_drop} V is below or at threshold voltage {v_t} V (circuit stalls).")

    num = v_drop / (v_drop - v_t) ** alpha
    den = v_nom / (v_nom - v_t) ** alpha
    ratio = num / den
    expansion_pct = (ratio - 1.0) * 100.0

    return {
        "stretch_ratio": float(ratio),
        "delay_expansion_percent": float(expansion_pct),
    }


def calc_reduced_mass(mass_a, mass_b):
    """Calculate the two-body reduced mass of a collision.

    The spring pushes the bodies in opposite directions. Both accelerations reduce their
    closing speed, so the accelerations per unit force add.

    Parameters
    ----------
    mass_a : Quantity
        Positive first-body mass in kg.
    mass_b : Quantity
        Positive second-body mass in kg.

    Returns
    -------
    Quantity
        Reduced mass in kg.

    Notes
    -----
    Equation:
        mu = (1/m_a + 1/m_b)^-1

    When one body cannot recoil (m_b -> infinity, a clamped contact), mu -> m_a.

    Assumptions: Both masses are positive and free to recoil in a one-dimensional two-body
    collision.

    Excludes: Rotational inertia coupling, constraints, and contact compliance.

    References
    ----------
    ISO/TS 15066:2016 Annex A, transient-contact model (content carried
    into ISO 10218-2:2025), as reproduced in Kirschner et al. 2022, eq. 2
    (arXiv:2203.02706).

    Derivation: In the relative coordinate, inverse effective mass is the sum of the two inverse
    masses.

    Examples
    --------
    >>> from mlsysim.physics.robotics.actuation import calc_reduced_mass
    >>> from mlsysim.core.units import ureg
    >>> calc_reduced_mass(ureg('2 kg'), ureg('2 kg')) == ureg('1 kg')
    True
    """
    validate_positive(mass_a, "mass_a")
    validate_positive(mass_b, "mass_b")
    m_a = mass_a.to(ureg.kg).magnitude
    m_b = mass_b.to(ureg.kg).magnitude
    return (1.0 / (1.0 / m_a + 1.0 / m_b)) * ureg.kg


def calc_transient_impact_force(contact_velocity, effective_mass, contact_stiffness, human_mass=None):
    """Calculate peak unbraked transient impact force on an elastic body.

    At maximum compression the bodies have stopped moving toward each other. The spring then holds
    the energy of their relative motion. A body that can recoil takes some of the motion with it and
    lowers the peak force.

    Parameters
    ----------
    contact_velocity : Quantity
        Positive relative approach speed in m/s.
    effective_mass : Quantity
        Positive robot-side effective mass in kg.
    contact_stiffness : Quantity
        Positive linear contact stiffness in N/m.
    human_mass : Quantity, optional
        Positive recoiling-body mass in kg; None uses the robot mass alone.

    Returns
    -------
    Quantity
        Modeled peak elastic force in N.

    Notes
    -----
    Equation:
        F_peak = v * sqrt(k * m)

    With ``human_mass=None`` the robot-side ``effective_mass`` acts alone
    (m = m_eff), the clamped impact case in which the body part cannot
    recoil. With ``human_mass`` given, the free body part recoils and the
    two-body reduced mass acts: m = mu = (1/m_eff + 1/m_H)^-1.

    Assumptions: A positive approach speed loads a positive linear stiffness without braking;
    optional human mass gives free recoil, otherwise the contacted body is clamped.

    Excludes: Damping, geometry-dependent stiffness, active control, injury prediction, and
    safety certification.

    The source that reproduces this model, Kirschner et al. (2022), reports that it
    underestimates measured contact force, by more than 100 N for some robots and
    poses, and states that its Eq. (2) "should not be used to estimate dynamic
    contact" forces. Treat the returned
    force as a lower estimate, not a bound.

    References
    ----------
    ISO/TS 15066:2016 Annex A energy model F = v * sqrt(mu * k)
    (content carried into ISO 10218-2:2025), as reproduced in Kirschner et al.
    2022, "ISO/TS 15066: How Different Interpretations Affect Risk Assessment,"
    Eqs. (1)-(2) (arXiv:2203.02706). The clamped case is the limit of Eq. (2) for an
    infinite human mass; the source does not give it as a separate formula.
    https://arxiv.org/abs/2203.02706 (bibliography key: kirschner2022iso15066).

    Derivation: Equate relative kinetic energy m v squared/2 with spring energy F squared/(2 k).

    Examples
    --------
    >>> from mlsysim.physics.robotics.actuation import calc_transient_impact_force
    >>> from mlsysim.core.units import ureg
    >>> calc_transient_impact_force(ureg('1 m/s'), ureg('1 kg'), ureg('1 N/m')) == ureg('1 N')
    True
    """
    validate_positive(contact_velocity, "contact_velocity")
    validate_positive(effective_mass, "effective_mass")
    validate_positive(contact_stiffness, "contact_stiffness")

    mass = effective_mass if human_mass is None else calc_reduced_mass(effective_mass, human_mass)
    v = contact_velocity.to(ureg.meter / ureg.second).magnitude
    m = mass.to(ureg.kg).magnitude
    k = contact_stiffness.to(ureg.newton / ureg.meter).magnitude

    f = v * math.sqrt(k * m)
    return (f * ureg.newton).to(ureg.newton)


def calc_transient_contact_speed_limit(force_limit, effective_mass, contact_stiffness, human_mass=None):
    """Calculate the highest contact speed whose transient peak force stays at a force limit.

    A stiffer contact reaches the force limit with less compression. It can store less energy at
    that force, so the bodies must approach more slowly.

    Parameters
    ----------
    force_limit : Quantity
        Force ceiling in N.
    effective_mass : Quantity
        Positive robot-side effective mass in kg.
    contact_stiffness : Quantity
        Positive linear contact stiffness in N/m.
    human_mass : Quantity, optional
        Positive recoiling-body mass in kg; None uses the robot mass alone.

    Returns
    -------
    Quantity
        Modeled contact-speed ceiling in m/s.

    Notes
    -----
    Equation:
        v_max = F_max / sqrt(k * m)

    The inverse of ``calc_transient_impact_force``: ``human_mass=None`` gives the
    clamped case (m = m_eff); a ``human_mass`` gives the free, recoiling case
    (m = mu, the two-body reduced mass).

    Assumptions: Positive force limit, effective mass, and linear stiffness describe the same
    elastic model as calc_transient_impact_force.

    Excludes: Damping, control response, biological variability, and certification of a safe
    operating speed.

    The source that reproduces this model, Kirschner et al. (2022), reports that it
    underestimates measured contact force, by more than 100 N for some robots and
    poses, and states that its Eq. (2) "should not be used to estimate dynamic
    contact" forces. A speed limit
    computed from a model that underestimates force is too high.

    References
    ----------
    ISO/TS 15066:2016 Annex A (carried into ISO 10218-2:2025), as used
    for v_rel,max in Kirschner et al. 2022, "ISO/TS 15066: How Different
    Interpretations Affect Risk Assessment," Eq. (1) solved for v_rel (arXiv:2203.02706).
    https://arxiv.org/abs/2203.02706 (bibliography key: kirschner2022iso15066).

    Derivation: Solve the elastic energy equation F = v sqrt(k m) for v.

    Examples
    --------
    >>> from mlsysim.physics.robotics.actuation import calc_transient_contact_speed_limit
    >>> from mlsysim.core.units import ureg
    >>> calc_transient_contact_speed_limit(ureg('1 N'), ureg('1 kg'),
    ...     ureg('1 N/m')) == ureg('1 m/s')
    True
    """
    validate_positive(force_limit, "force_limit")
    validate_positive(effective_mass, "effective_mass")
    validate_positive(contact_stiffness, "contact_stiffness")

    mass = effective_mass if human_mass is None else calc_reduced_mass(effective_mass, human_mass)
    f = force_limit.to(ureg.newton).magnitude
    m = mass.to(ureg.kg).magnitude
    k = contact_stiffness.to(ureg.newton / ureg.meter).magnitude

    return (f / math.sqrt(k * m)) * (ureg.meter / ureg.second)


def calc_tripwire_contact_force_accumulation(
    tripwire_force,
    contact_stiffness,
    penetration_velocity,
    loop_latency,
):
    """Calculate contact force at brake-command onset after a tripwire breach.

    The sensor trips when the spring already carries a load. The tool keeps pressing during the
    delay, so the extra compression adds force on top of that load.

    Parameters
    ----------
    tripwire_force : Quantity
        Force at tripwire detection in N.
    contact_stiffness : Quantity
        Positive linear contact stiffness in N/m.
    penetration_velocity : Quantity
        Positive continued penetration speed in m/s.
    loop_latency : Quantity
        Positive response delay in s.

    Returns
    -------
    Quantity
        Contact force at brake-command onset in N.

    Notes
    -----
    Equation:
        F_lat = F_trip + k * v * t_lat

    Assumptions: Positive speed remains constant during a positive loop delay after a positive
    tripwire threshold; stiffness is linear and positive.

    Excludes: Braking travel after command onset, damping, and contact safety certification.

    References
    ----------
    Derivation: Add the spring-force increment k times additional penetration v t to the
    tripwire force. This function combines the Hooke's-law spring force of the source with
    the extra compression during the loop delay; the combination is this package's.

    OpenStax (2016), "University Physics Volume 1," Sec. 8.1 "Potential Energy of a
    System" (spring force; potential energy Eq. 8.7).
    https://openstax.org/books/university-physics-volume-1/pages/8-1-potential-energy-of-a-system

    Examples
    --------
    >>> from mlsysim.physics.robotics.actuation import calc_tripwire_contact_force_accumulation
    >>> from mlsysim.core.units import ureg
    >>> calc_tripwire_contact_force_accumulation(ureg('1 N'), ureg('1 N/m'), ureg('1 m/s'),
    ...     ureg('1 s')) == ureg('2 N')
    True
    """
    validate_positive(tripwire_force, "tripwire_force")
    validate_positive(contact_stiffness, "contact_stiffness")
    validate_positive(penetration_velocity, "penetration_velocity")
    validate_positive(loop_latency, "loop_latency")

    f_trip = tripwire_force.to(ureg.newton)
    k = contact_stiffness.to(ureg.newton / ureg.meter)
    v = penetration_velocity.to(ureg.meter / ureg.second)
    t = loop_latency.to(ureg.second)

    f_lat = f_trip + (k * v * t).to(ureg.newton)
    return f_lat.to(ureg.newton)


def calc_quintic_blend_duration(delta_torque, max_allowable_jerk):
    """Compute the shortest quintic blend that limits the rate of change of torque.

    The torque changes slowly near both ends of the blend and fastest in the middle. Sizing the
    interval from the average rate alone would let the middle exceed the limit.

    Parameters
    ----------
    delta_torque : Quantity
        Signed torque change in N m; the magnitude sets duration.
    max_allowable_jerk : Quantity
        Positive torque-rate ceiling in N m/s, not angular jerk.

    Returns
    -------
    Quantity
        Required smoothstep duration in ms.

    Notes
    -----
    Equation:
        ``tau_blend >= 1.875 * abs(delta_torque) / torque_rate_limit``

    Assumptions: The torque command follows a fixed-endpoint quintic smoothstep; the positive
    rate limit is a torque rate, despite the legacy jerk parameter name.

    Excludes: Mechanical angular jerk, actuator tracking error, and time optimality among other
    trajectory families.

    References
    ----------
    Derivation: The peak derivative of 10 s cubed - 15 s fourth + 6 s fifth is 1.875; divide
    peak scaled torque slope by the allowed torque rate. This function combines the peak
    rate of fifth-order polynomial time scaling from the source with a torque change and
    a torque-rate limit; the combination is this package's.

    Lynch and Park (2017), "Modern Robotics: Mechanics, Planning, and Control,"
    Sec. 9.2.2.1 "Polynomial Time Scaling," fifth-order polynomials, Figure 9.4
    (peak rate 15/(8T)).
    https://hades.mech.northwestern.edu/images/7/7f/MR.pdf (bibliography key: lynch2017modern).

    Examples
    --------
    >>> from mlsysim.physics.robotics.actuation import calc_quintic_blend_duration
    >>> from mlsysim.core.units import ureg
    >>> calc_quintic_blend_duration(ureg('0 N*m'), ureg('1 N*m/s')) == ureg('0 ms')
    True
    """
    validate_positive(max_allowable_jerk, "max_allowable_jerk")
    d_tau = abs(delta_torque.to(ureg.newton * ureg.meter).magnitude) * (ureg.newton * ureg.meter)
    j_max = max_allowable_jerk.to(ureg.newton * ureg.meter / ureg.second)
    tau = (1.875 * d_tau) / j_max
    return tau.to(ureg.millisecond)


def calc_quasistatic_spill_acceleration(inner_radius, freeboard, gravity=None):
    """Calculate the steady-tilt acceleration ceiling for an open vessel.

    The surface rises on the side opposite the acceleration. In a wider cup the same slope lifts the
    liquid farther at the rim.

    Parameters
    ----------
    inner_radius : Quantity
        Positive vessel inner radius in m.
    freeboard : Quantity
        Positive liquid-to-rim height in m.
    gravity : Quantity, optional
        Positive gravitational acceleration in m/s^2; None uses standard gravity.

    Returns
    -------
    Quantity
        Steady-tilt acceleration ceiling in m/s^2.

    Notes
    -----
    Equation:
        tan(theta) = a / g ;  wall rise = R a / g ;  a_max = g h_f / R

    The surface settles perpendicular to effective gravity. A short pulse may end before
    the liquid reaches this tilt, and sloshing can lift it higher.

    Assumptions: An upright cylindrical cup accelerates horizontally under constant gravity.
    The bottom stays covered, so the surface tilts about its original center height.

    Excludes: Transient slosh, viscosity, vessel shape details, and a sufficient no-spill
    guarantee.

    References
    ----------
    Hydrostatics of a uniformly accelerated liquid gives a free surface normal
    to effective gravity. Container slosh is discussed by Mayer and Krechetnikov
    2012, "Walking with coffee: why does it spill?", Phys. Rev. E 85, 046117.
    This function combines the hydrostatic surface tilt tan(beta) = a/g of Bar-Meir
    with the wall rise in a cylinder and the inversion for acceleration; the combination
    is this package's.

    Bar-Meir, "Fluid Mechanics," Sec. 4.4.1 "Fluid in a Linearly Accelerated System"
    (Engineering LibreTexts).
    https://eng.libretexts.org/Bookshelves/Civil_Engineering/Book:_Fluid_Mechanics_(Bar-Meir)/04:_Fluids_Statics/4.4:_Fluid_in_an_Accelerated_System/4.4.1:_Fluid_in_a_Linearly_Accelerated_System

    Derivation: The free surface is perpendicular to effective gravity, so wall rise R a/g
    reaches freeboard h at a = g h/R.

    Examples
    --------
    >>> from mlsysim.physics.robotics.actuation import calc_quasistatic_spill_acceleration
    >>> from mlsysim.core.units import ureg
    >>> calc_quasistatic_spill_acceleration(ureg('1 m'), ureg('1 m'),
    ...     ureg('1 m/s**2')) == ureg('1 m/s**2')
    True
    """
    validate_positive(inner_radius, "inner_radius")
    validate_positive(freeboard, "freeboard")
    g = (1 * ureg.standard_gravity) if gravity is None else gravity
    return (g * freeboard / inner_radius).to(ureg.meter / ureg.second**2)


def calc_smoothstep_blend_window(change, rate_limit):
    """Shortest window of a fixed-endpoint quintic smoothstep whose peak rate stays at a limit.

    Stretching the transition in time reduces the slope everywhere in the same proportion. The
    steepest point determines the shortest allowed window.

    Parameters
    ----------
    change : Quantity
        Signed command change; its units must match rate_limit times seconds.
    rate_limit : Quantity
        Positive allowed command rate in change-units per second.

    Returns
    -------
    Quantity
        Window in seconds.

    Notes
    -----
    Equation:
        ``T >= 1.875 * abs(change) / rate_limit``

    The smoothstep alpha(s) = 10 s^3 - 15 s^4 + 6 s^5 has peak slope
    d alpha / ds = 30/16 = 1.875 at s = 1/2, so a change Delta u spread over T
    peaks at 1.875 Delta u / T. Unit-generic form of
    ``calc_quintic_blend_duration``: an acceleration change against a jerk
    bound, or a torque change against a torque-rate ceiling.

    Assumptions: The change has units compatible with a positive rate limit times time; a
    quintic fixed-endpoint smoothstep is used.

    Excludes: Tracking error, other profile shapes, and dynamic feasibility beyond the rate
    ceiling.

    References
    ----------
    Derivation: The quintic smoothstep peak slope is 1.875; scaling by absolute change and
    dividing by rate gives the required window. This function combines the peak rate of
    fifth-order polynomial time scaling from the source with a generic change and rate
    limit; the combination is this package's.

    Lynch and Park (2017), "Modern Robotics: Mechanics, Planning, and Control,"
    Sec. 9.2.2.1 "Polynomial Time Scaling," fifth-order polynomials, Figure 9.4
    (peak rate 15/(8T)).
    https://hades.mech.northwestern.edu/images/7/7f/MR.pdf (bibliography key: lynch2017modern).

    Examples
    --------
    >>> from mlsysim.physics.robotics.actuation import calc_smoothstep_blend_window
    >>> from mlsysim.core.units import ureg
    >>> calc_smoothstep_blend_window(ureg('0 m/s**2'), ureg('1 m/s**3')) == ureg('0 s')
    True
    """
    validate_positive(rate_limit, "rate_limit")
    return (1.875 * abs(change) / rate_limit).to(ureg.second)


def calc_coasting_contact_peak_force(contact_velocity, effective_mass, contact_stiffness, preload_force):
    """Calculate peak spring force as the arm coasts after drive removal.

    Use the speed and force when the drive stops doing work. If it keeps pushing after
    detection, the force can rise before release. The moving arm continues to compress the
    spring. Spring energy grows with the square of force, so the initial load and the motion
    contribute to the squared peak force.

    Parameters
    ----------
    contact_velocity : Quantity
        Positive relative approach speed in m/s.
    effective_mass : Quantity
        Positive robot-side effective mass in kg.
    contact_stiffness : Quantity
        Positive linear contact stiffness in N/m.
    preload_force : Quantity
        Initial spring-force magnitude in N, nonnegative in the intended model.

    Returns
    -------
    Quantity
        Peak elastic contact force in N.

    Notes
    -----
    Equation:

    At drive removal the spring already carries ``preload_force`` (F0). At peak compression,
    the spring holds all the energy that the moving mass and spring shared at release.

    ``F0^2 / (2k) + m v^2 / 2 = F_peak^2 / (2k)  =>  F_peak = sqrt(F0^2 + k m v^2)``

    With ``preload_force`` zero this is the unbraked transient force v sqrt(k m)
    (``calc_transient_impact_force``).

    Assumptions: After drive removal, a positive effective mass and approach speed compress a
    positive linear spring with a nonnegative preload magnitude.

    Excludes: Damping, residual drive torque, nonlinear contact, and safety certification.

    References
    ----------
    Derivation: Conserve initial spring energy plus kinetic energy to obtain F_peak squared = F0
    squared + k m v squared.

    Examples
    --------
    >>> from mlsysim.physics.robotics.actuation import calc_coasting_contact_peak_force
    >>> from mlsysim.core.units import ureg
    >>> calc_coasting_contact_peak_force(ureg('1 m/s'), ureg('1 kg'), ureg('1 N/m'),
    ...     ureg('0 N')) == ureg('1 N')
    True
    """
    validate_positive(contact_velocity, "contact_velocity")
    validate_positive(effective_mass, "effective_mass")
    validate_positive(contact_stiffness, "contact_stiffness")
    f0 = preload_force.to(ureg.newton).magnitude
    v = contact_velocity.to(ureg.meter / ureg.second).magnitude
    m = effective_mass.to(ureg.kg).magnitude
    k = contact_stiffness.to(ureg.newton / ureg.meter).magnitude
    return math.sqrt(f0**2 + k * m * v**2) * ureg.newton


def calc_passive_compliance_stiffness_bound(
    force_limit, tripwire_force, detection_speed, response_latency, arm_deceleration
):
    """Largest series stiffness that keeps force within the limit after the tripwire.

    The spring must absorb travel both before braking starts and while the arm slows down. A longer
    stopping stroke requires a softer spring for the same remaining force allowance.

    Parameters
    ----------
    force_limit : Quantity
        Force ceiling in N.
    tripwire_force : Quantity
        Force at tripwire detection in N.
    detection_speed : Quantity
        Positive contact approach speed in m/s.
    response_latency : Quantity
        Nonnegative delay before braking in s.
    arm_deceleration : Quantity
        Positive constant braking deceleration in m/s^2.

    Returns
    -------
    tuple of Quantity
        Stiffness bound in N/m and driven stroke in mm; nonpositive stiffness indicates no
        positive force headroom.

    Notes
    -----
    Equation:

    The arm travels ``v t_r`` during the response delay and ``v^2 / (2 a)`` while braking
    at constant deceleration a. Over the combined stroke s, the spring force rises by k s.

    ``F_trip + k s <= F_limit  <=>  k <= (F_limit - F_trip) / (v t_r + v^2 / (2 a))``

    Assumptions: The arm keeps a positive speed during a nonnegative delay, then brakes at
    positive constant deceleration; a usable bound requires force_limit greater than
    tripwire_force.

    Excludes: Jerk ramps, damping, controller tracking error, and certification. The
    implementation returns a nonpositive stiffness when no force headroom remains.

    References
    ----------
    Derivation: Add latency travel and constant-deceleration braking travel, then divide force
    headroom by that stroke.

    Examples
    --------
    >>> from mlsysim.physics.robotics.actuation import calc_passive_compliance_stiffness_bound
    >>> from mlsysim.core.units import ureg
    >>> calc_passive_compliance_stiffness_bound(ureg('10 N'), ureg('1 N'), ureg('1 m/s'),
    ...     ureg('1 s'), ureg('1 m/s**2'))[0].check('[force]/[length]')
    True
    """
    validate_positive(detection_speed, "detection_speed")
    validate_nonnegative(response_latency, "response_latency")
    validate_positive(arm_deceleration, "arm_deceleration")
    stroke = (detection_speed * response_latency + detection_speed**2 / (2 * arm_deceleration)).to(ureg.millimeter)
    k = ((force_limit - tripwire_force) / stroke).to(ureg.newton / ureg.meter)
    return k, stroke
