"""How far a sensor can see and how far its estimate can miss the target.

Start with ``calc_stereo_depth_sigma``. A pair of cameras estimates depth along the optical
axis from the shift of a feature between images. The next functions find the depth at which
uncertainty reaches a limit and show how a camera spacing error biases the estimate.

The other functions isolate different parts of the measurement. A mounting angle affects
where the sensor points. The scan angle sets what fits in view, and fog reduces the contrast
of what lies there. Thermal expansion can change the spacing of cameras on a shared mount.
"""

from __future__ import annotations

import math

from mlsysim.core.units import ureg
from mlsysim.core._validation import validate_nonnegative, validate_positive


def calc_stereo_depth_sigma(depth, focal_length_px: float, baseline, disparity_sigma_px: float):
    """Estimate stereo depth uncertainty from disparity noise.

    The image shift, called disparity, shrinks as the target moves away. The same pixel error then
    represents a larger fraction of the shift. That fraction multiplies a larger depth, so the
    depth error grows with the square of depth.

    Parameters
    ----------
    depth : Quantity
        Positive distance along the optical axis.
    focal_length_px : float
        Positive rectified focal length in pixels.
    baseline : Quantity
        Positive separation between camera centers in length units.
    disparity_sigma_px : float
        Positive disparity standard deviation in pixels.

    Returns
    -------
    Quantity
        Depth standard deviation in millimeters.

    Notes
    -----
    Equation: sigma_z = ``z**2`` * sigma_d / (f * b).

    Assumptions: Rectified stereo, fixed calibration, and small disparity perturbations.

    Excludes: Calibration bias, correlated image errors, occlusions, and a safety bound.

    Source: Hartley and Zisserman, Multiple View Geometry, 2nd ed. (2003),
    Sec. 12.6; Gallup et al., CVPR 2008, eq. 2.

    References
    ----------
    Derivation: Differentiate z = ``f*b/d`` and multiply the magnitude of its derivative by
    disparity standard deviation.

    Gallup, Frahm, Mordohai and Pollefeys (2008), "Variable Baseline/Resolution Stereo,"
    IEEE CVPR 2008, Sec. 1.1, Eq. (1), and Sec. 3, Eq. (2).
    https://www.cvlibs.net/projects/autonomous_vision_survey/literature/Gallup2008CVPR.pdf

    Examples
    --------
    >>> from mlsysim.physics.robotics.sensing import calc_stereo_depth_sigma
    >>> from mlsysim.core.units import ureg
    >>> near = calc_stereo_depth_sigma(1 * ureg.meter, 100, 0.1 * ureg.meter, 1)
    >>> far = calc_stereo_depth_sigma(2 * ureg.meter, 100, 0.1 * ureg.meter, 1)
    >>> assert far == near * 4
    """
    validate_positive(depth, "depth")
    validate_positive(baseline, "baseline")
    if focal_length_px <= 0 or disparity_sigma_px <= 0:
        raise ValueError("focal_length_px and disparity_sigma_px must be positive")
    return (depth**2 * disparity_sigma_px / (focal_length_px * baseline)).to(ureg.millimeter)


def calc_stereo_range_for_sigma(depth_sigma, focal_length_px: float, baseline, disparity_sigma_px: float):
    """Invert the stereo depth-uncertainty relation.

    Wider camera spacing makes the shift easier to measure. Since depth uncertainty grows
    with the square of depth, the depth limit grows only as the square root of the spacing.

    Parameters
    ----------
    depth_sigma : Quantity
        Positive allowed one-sigma depth error in length units.
    focal_length_px : float
        Positive rectified focal length in pixels.
    baseline : Quantity
        Positive camera baseline in length units.
    disparity_sigma_px : float
        Positive disparity standard deviation in pixels.

    Returns
    -------
    Quantity
        Depth in meters where the modeled uncertainty reaches the allowance.

    Notes
    -----
    Equation: z = sqrt(depth_sigma * f * b / sigma_d).

    Assumptions: The same rectified, small-noise model as calc_stereo_depth_sigma.

    Excludes: A deterministic clearance guarantee, calibration bias, and occlusion.

    Beyond this depth, the predicted standard deviation exceeds the allowance.

    References
    ----------
    Derivation: Rearrange sigma_z = ``z**2*sigma_d/(f*b)`` and select the positive square
    root. This function combines the published depth-error relation (Eq. (1) below) with a
    solve for depth; the combination is this package's.

    Gallup, Frahm, Mordohai and Pollefeys (2008), "Variable Baseline/Resolution Stereo,"
    IEEE CVPR 2008, Sec. 1.1, Eq. (1).
    https://www.cvlibs.net/projects/autonomous_vision_survey/literature/Gallup2008CVPR.pdf

    Examples
    --------
    >>> from mlsysim.physics.robotics.sensing import calc_stereo_range_for_sigma
    >>> from mlsysim.core.units import ureg
    >>> limit = calc_stereo_range_for_sigma(0.1 * ureg.meter, 100, 0.1 * ureg.meter, 1)
    >>> assert limit.to("meter").magnitude == 1
    """
    validate_positive(depth_sigma, "depth_sigma")
    validate_positive(baseline, "baseline")
    if focal_length_px <= 0 or disparity_sigma_px <= 0:
        raise ValueError("focal_length_px and disparity_sigma_px must be positive")
    return ((depth_sigma * focal_length_px * baseline / disparity_sigma_px) ** 0.5).to(ureg.meter)


def calc_stereo_baseline_bias(depth, baseline, baseline_change):
    """Propagate a baseline calibration change into depth bias.

    Enter a camera spacing larger than the actual spacing and the estimated depth grows
    by the same percentage. Moving the cameras also changes the image shift, so updating
    the calibration to match their new spacing avoids this bias.

    Parameters
    ----------
    depth : Quantity
        Positive distance along the optical axis.
    baseline : Quantity
        Actual distance between camera centers.
    baseline_change : Quantity
        Magnitude of the error in the spacing used for reconstruction.

    Returns
    -------
    Quantity
        Depth-bias magnitude in millimeters.

    Notes
    -----
    Equation: ``|dz| = z |db| / b``.

    Assumptions: The same images and focal length are used with an incorrect baseline.

    Excludes: Other intrinsic/extrinsic calibration changes and random disparity noise.

    References
    ----------
    Derivation: The stereo equation z = ``f*b/d`` is linear in baseline at fixed f and d.
    This function combines the published stereo depth equation with a first-order change in
    baseline; the combination is this package's.

    Gallup, Frahm, Mordohai and Pollefeys (2008), "Variable Baseline/Resolution Stereo,"
    IEEE CVPR 2008, Sec. 3 (depth from baseline, focal length, and disparity).
    https://www.cvlibs.net/projects/autonomous_vision_survey/literature/Gallup2008CVPR.pdf

    Examples
    --------
    >>> from mlsysim.physics.robotics.sensing import calc_stereo_baseline_bias
    >>> from mlsysim.core.units import ureg
    >>> bias = calc_stereo_baseline_bias(1 * ureg.meter, 0.1 * ureg.meter, 1 * ureg.millimeter)
    >>> assert bias == (1 * ureg.meter) * (1 * ureg.millimeter) / (0.1 * ureg.meter)
    """
    validate_positive(depth, "depth")
    validate_positive(baseline, "baseline")
    validate_nonnegative(baseline_change, "baseline_change")
    return (depth * baseline_change / baseline).to(ureg.millimeter)


def calc_lever_arm_error(distance, angle):
    """Estimate signed lateral error from a small angular error.

    A small rotation sweeps the end of the arm through an arc. Near alignment, almost all of that
    motion is sideways.

    Parameters
    ----------
    distance : Quantity
        Nonnegative lever-arm length, in length units.
    angle : Quantity
        Signed angular error convertible to radians; use only small angles.

    Returns
    -------
    Quantity
        Signed lateral displacement in millimeters.

    Notes
    -----
    Equation: delta_y = distance * angle_radians.

    Assumptions: Small-angle linearization about the aligned direction.

    Excludes: Higher-order trigonometric terms and translational calibration error.

    For small angles, both sine and tangent are close to the angle in radians.
    Doubling the lever arm doubles the sideways error for the same rotation.

    References
    ----------
    Derivation: Linearize sin(theta) around zero, then multiply the angular displacement
    by the lever arm.

    Examples
    --------
    >>> from mlsysim.physics.robotics.sensing import calc_lever_arm_error
    >>> from mlsysim.core.units import ureg
    >>> error = calc_lever_arm_error(1 * ureg.meter, 0.01 * ureg.radian)
    >>> assert error == 0.01 * ureg.meter
    """
    validate_nonnegative(distance, "distance")
    theta = angle.to(ureg.radian).magnitude
    return (distance * theta).to(ureg.millimeter)


def calc_scan_sector_angle(width, distance):
    """Compute the full scan angle needed to span a width.

    The sightline to either edge forms a right triangle with the centerline. Its opposite side
    spans half the width, so the arctangent gives half the scan angle.

    Parameters
    ----------
    width : Quantity
        Positive transverse width in length units.
    distance : Quantity
        Positive perpendicular distance to the center of that width.

    Returns
    -------
    Quantity
        Full scan angle in degrees.

    Notes
    -----
    Equation: phi = 2 * atan(width / (2 * distance)).

    Assumptions: A centered planar width perpendicular to the viewing direction.

    Excludes: Lens distortion, occlusion, sampling density, and off-axis coverage.

    References
    ----------
    Derivation: The half-width and distance form a right triangle; double its arctangent
    half-angle.

    Examples
    --------
    >>> from mlsysim.physics.robotics.sensing import calc_scan_sector_angle
    >>> from mlsysim.core.units import ureg
    >>> angle = calc_scan_sector_angle(2 * ureg.meter, 1 * ureg.meter)
    >>> assert abs(angle.to("degree").magnitude - 90) < 1e-10
    """
    validate_positive(width, "width")
    validate_positive(distance, "distance")
    half = (width / 2 / distance).to(ureg.dimensionless).magnitude
    return (2 * math.atan(half) * ureg.radian).to(ureg.degree)


def calc_contrast_visibility_range(extinction, contrast_threshold: float):
    """Invert exponential contrast attenuation for a black target.

    Each equal stretch of fog removes the same fraction of the remaining contrast. Taking a
    logarithm turns that repeated loss into distance.

    Parameters
    ----------
    extinction : Quantity
        Positive homogeneous extinction coefficient in inverse length.
    contrast_threshold : float
        Detectable contrast fraction in (0, 1).

    Returns
    -------
    Quantity
        Modeled visibility range in meters.

    Notes
    -----
    Equation: range = log(1 / contrast_threshold) / extinction.

    Assumptions: Unit initial contrast and homogeneous extinction along the sightline.

    Excludes: Sensor-specific detection probability, lighting variation, and safety
    certification.

    Equation:
        C(d) = C_0 exp(-beta d)  =>  d = ln(1 / epsilon) / beta

    Koschmieder's law for a black target against the horizon sky; with
    epsilon = 0.05 the range is the meteorological optical range.

    Source: Koschmieder (1924); WMO Guide to Instruments and Methods of
    Observation (WMO-No. 8), Vol. I, Ch. 9 (5 percent contrast threshold).

    References
    ----------
    Derivation: Solve ``C(d) = exp(-beta*d)`` for d at the specified contrast threshold.

    Examples
    --------
    >>> from mlsysim.physics.robotics.sensing import calc_contrast_visibility_range
    >>> from mlsysim.core.units import ureg
    >>> a = calc_contrast_visibility_range(1 / ureg.meter, 0.1)
    >>> b = calc_contrast_visibility_range(2 / ureg.meter, 0.1)
    >>> assert a == 2 * b
    """
    validate_positive(extinction, "extinction")
    if not 0.0 < contrast_threshold < 1.0:
        raise ValueError("contrast_threshold must be in (0, 1)")
    return (math.log(1 / contrast_threshold) / extinction).to(ureg.meter)


def calc_thermal_expansion(coefficient, length, temperature_rise):
    """Compute a member's signed linear thermal expansion.

    Each segment of a uniformly heated bar expands by the same fraction. Adding those changes
    makes the total expansion proportional to the original length.

    Parameters
    ----------
    coefficient : Quantity
        Linear expansion coefficient in inverse temperature, assumed constant.
    length : Quantity
        Positive reference length in length units.
    temperature_rise : Quantity
        Signed temperature difference, using kelvin or a delta-temperature unit.

    Returns
    -------
    Quantity
        Signed length change in millimeters.

    Notes
    -----
    Equation: delta_L = coefficient * length * temperature_rise.

    Assumptions: Uniform temperature change and a constant linear expansion coefficient.

    Excludes: Thermal gradients, bending, constraints, and temperature-dependent
    coefficients.

    References
    ----------
    Derivation: The linear expansion coefficient is the fractional length change per unit
    temperature difference.

    Examples
    --------
    >>> from mlsysim.physics.robotics.sensing import calc_thermal_expansion
    >>> from mlsysim.core.units import ureg
    >>> change = calc_thermal_expansion(1e-5 / ureg.kelvin, 1 * ureg.meter, 10 * ureg.kelvin)
    >>> assert change.to("millimeter").magnitude > 0
    """
    if isinstance(temperature_rise, ureg.Quantity) and not temperature_rise._ok_for_muldiv():
        raise ValueError(
            "temperature_rise must be a temperature difference (e.g., kelvin or delta_degC), "
            "not an offset temperature such as degC."
        )
    validate_positive(length, "length")
    return (coefficient * length * temperature_rise).to(ureg.millimeter)
