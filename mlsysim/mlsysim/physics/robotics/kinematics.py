"""How the bend of an arm limits the speed of its tool.

Read ``calc_two_link_singular_values`` first. Its smaller value gives the tool speed per unit of
joint speed in the hardest direction. ``calc_dls_joint_rate`` shows how much motion the
controller gives up to keep joint rates down.
"""

import math

from ...core.units import ureg
from ...core._validation import validate_nonnegative, validate_positive


def calc_two_link_singular_values(upper_arm, forearm, elbow_angle):
    """Calculate planar two-link Jacobian singular values.

    Near full extension, rotating either joint moves the tool mostly sideways. Even fast joint
    motion then produces little speed along the arm.

    Parameters
    ----------
    upper_arm : Quantity
        First link length in meters; positive physical lengths are assumed.
    forearm : Quantity
        Second link length in meters; positive physical lengths are assumed.
    elbow_angle : Quantity
        Elbow angle in angular units, converted to radians.

    Returns
    -------
    tuple of Quantity
        (sigma_max, sigma_min) in meters per radian of joint motion.

    Notes
    -----
    Equation: sigma_i = sqrt(eigenvalue_i(J.T J)); det J = l1 l2 sin(q2).

    The Jacobian maps joint rates (q1dot, q2dot) to tool velocity (x, y):

        J = [[-l1 sin q1 - l2 sin(q1+q2), -l2 sin(q1+q2)],
             [ l1 cos q1 + l2 cos(q1+q2),  l2 cos(q1+q2)]],

    and its singular values depend on q2 only (q1 rotates the whole picture),
    so q1 = 0 here. det J = l1 l2 sin q2, so the smaller singular value falls
    to zero as the elbow straightens: the singular pose. A tool speed v in the
    weakest direction needs a joint-rate vector of norm v / sigma_min.

    Assumptions: A rigid planar two-revolute-joint arm; shoulder rotation changes orientation
    but not singular values.

    Excludes: Joint limits, compliance, collision geometry, and safety certification.

    References
    ----------
    Derivation: The trace of J.T J gives the sum of squared singular values.
    The singular values themselves multiply to the absolute determinant of J.
    Divide that determinant by the larger
    singular value to avoid subtracting nearly equal numbers near full extension.

    Lynch, K. M. and Park, F. C., Modern Robotics (2017), ch. 5.

    Examples
    --------
    >>> largest, smallest = calc_two_link_singular_values(
    ...     1 * ureg.meter, 1 * ureg.meter, 0 * ureg.radian)
    >>> bool(largest > smallest and smallest == 0 * ureg.meter)
    True
    """
    s_max, s_min, _ = _two_link_spectrum(upper_arm, forearm, elbow_angle)
    return s_max, s_min


def _two_link_spectrum(upper_arm, forearm, elbow_angle):
    """Singular values and largest joint component of a weakest unit direction."""
    validate_positive(upper_arm, "upper_arm")
    validate_positive(forearm, "forearm")
    l1 = upper_arm.to(ureg.meter).magnitude
    l2 = forearm.to(ureg.meter).magnitude
    q2 = elbow_angle.to(ureg.radian).magnitude
    # Singular values of a 2x2 Jacobian without det(J^T J) cancellation:
    # tr(J^T J) = l1^2 + 2 l2^2 + 2 l1 l2 cos(q2), |det J| = |l1 l2 sin(q2)|,
    # (s_max + s_min)^2 = tr + 2|det J|, (s_max - s_min)^2 = tr - 2|det J|,
    # and s_min = |det J| / s_max avoids catastrophic subtraction near q2 = 0.
    tr = l1 * l1 + 2.0 * l2 * l2 + 2.0 * l1 * l2 * math.cos(q2)
    abs_det = abs(l1 * l2 * math.sin(q2))
    s_max = 0.5 * (math.sqrt(tr + 2.0 * abs_det) + math.sqrt(max(tr - 2.0 * abs_det, 0.0)))
    s_min = (abs_det / s_max) if s_max > 0.0 else 0.0
    # For the symmetric J.T @ J, tan(2 theta) = 2 B / (A - D).
    # The weak and strong axes are perpendicular, so their largest absolute
    # components coincide. At isotropy any direction is weak; use the worst.
    c = math.cos(q2)
    diagonal_difference = l1 * (l1 + 2 * l2 * c)
    twice_off_diagonal = 2 * l2 * (l2 + l1 * c)
    if math.hypot(diagonal_difference, twice_off_diagonal) <= math.ulp(tr):
        component = 1.0
    else:
        theta = 0.5 * math.atan2(twice_off_diagonal, diagonal_difference)
        component = max(abs(math.cos(theta)), abs(math.sin(theta)))
    return s_max * ureg.meter, s_min * ureg.meter, component


def calc_dls_joint_rate(tool_speed, singular_value, damping):
    """Calculate damped joint rate along one Jacobian singular direction.

    Damping puts a cost on fast joint motion. Near a straight elbow the controller accepts a
    larger speed error to avoid demanding extreme joint rates.

    Parameters
    ----------
    tool_speed : Quantity
        Tool speed along the selected direction in meters per second.
    singular_value : Quantity
        Nonnegative Jacobian singular value, represented in meters with radians dimensionless.
    damping : Quantity
        Nonnegative damping length in meters; it and singular_value cannot both be zero.

    Returns
    -------
    tuple
        (joint rate in rad/s, realized fraction of the tool motion).

    Notes
    -----
    Equation: ``qdot = v*sigma/(sigma**2 + damping**2)``. The fraction of requested motion
    is ``sigma**2/(sigma**2 + damping**2)``.

    Damped least squares minimizes ||J qdot - v||^2 + lambda^2 ||qdot||^2;
    for positive damping, the gain along a singular direction with value sigma is

        qdot / v = sigma / (sigma^2 + lambda^2)  <=  1 / (2 lambda),

    with the bound reached at sigma = lambda, and it realizes the fraction
    sigma^2 / (sigma^2 + lambda^2) of the requested tool motion. With
    ``damping`` zero the gain is the exact inverse, 1 / sigma.

    Assumptions: One singular direction and a nonzero denominator; the function rejects negative
    singular values and damping.

    Excludes: Joint saturation, full inverse-kinematics iteration, obstacle avoidance, and
    safety certification.

    References
    ----------
    Derivation: Differentiate the scalar regularized least-squares objective to obtain the
    damped inverse gain.

    Wampler, C. W. (1986), Manipulator inverse kinematic solutions
    based on vector formulations and damped least-squares methods, IEEE
    Trans. SMC 16(1); Nakamura, Y. and Hanafusa, H. (1986), ASME J. Dyn. Syst.

    Buss (2004, revised 2009), "Introduction to Inverse Kinematics with Jacobian Transpose,
    Pseudoinverse and Damped Least Squares methods," Sec. 5, Eqs. (9)-(11), and Sec. 6,
    Eq. (14).
    https://mathweb.ucsd.edu/~sbuss/ResearchWeb/ikmethods/iksurvey.pdf

    Examples
    --------
    >>> rate, share = calc_dls_joint_rate(
    ...     1 * ureg.meter / ureg.second, 1 * ureg.meter, 1 * ureg.meter)
    >>> bool(rate.to("radian/second").magnitude == share)
    True
    """
    validate_nonnegative(singular_value, "singular_value")
    validate_nonnegative(damping, "damping")
    s = singular_value.to(ureg.meter).magnitude
    lam = damping.to(ureg.meter).magnitude
    denom = s * s + lam * lam
    if denom == 0.0:
        raise ValueError("singular_value and damping cannot both be zero.")
    v = tool_speed.to(ureg.meter / ureg.second).magnitude
    gain = s / denom
    return v * gain * ureg.radian / ureg.second, (s * s) / denom
