"""How much coolant must pass through a machine to carry away its heat.

Give ``calc_coolant_mass_flow`` the temperature rise allowed between inlet and outlet. It
returns the mass needed each second. Choosing a pump also requires the pressure drop through the
cooling loop.
"""

from __future__ import annotations

from mlsysim.core.units import ureg
from mlsysim.core._validation import validate_nonnegative, validate_positive

from ._units import _ensure_unit


def calc_coolant_mass_flow(heat_load, specific_heat, temperature_rise):
    """Calculate coolant mass flow for a steady heat-removal load.

    Each kilogram absorbs its specific heat times its temperature rise. Allowing the outlet to
    run warmer lets a smaller mass carry away the same heat each second.

    Parameters
    ----------
    heat_load : Quantity or float
        Heat transferred into coolant, nonnegative; bare numbers mean watts.
    specific_heat : Quantity or float
        Positive coolant specific heat; bare numbers mean joule/(kilogram kelvin).
    temperature_rise : Quantity or float
        Positive outlet temperature minus inlet temperature. Bare numbers mean
        kelvin. For a Celsius rise, use ``Q_(rise, "delta_degC")``.

    Returns
    -------
    Quantity
        Required coolant mass flow in kilogram/second.

    Notes
    -----
    Equation: mass_flow = heat_load/(specific_heat * temperature_rise).
    Assumptions: steady single-phase flow, constant specific heat, and complete
    transfer of the stated heat load to the coolant. The function checks that the load is
    nonnegative
    and that both specific heat and temperature rise are positive.
    Excludes: pump power, pressure drop, phase change, and imperfect heat exchange.

    References
    ----------
    Derivation: divide the steady sensible-heat balance Q_dot = m_dot c_p delta_T
    by the heat absorbed per unit mass.

    Examples
    --------
    >>> calc_coolant_mass_flow(0, 4000, 10).m_as('kg/s')
    0.0
    """
    if isinstance(temperature_rise, ureg.Quantity) and not temperature_rise._ok_for_muldiv():
        raise ValueError(
            "temperature_rise must be a temperature difference (e.g., kelvin or delta_degC), "
            "not an offset temperature such as degC."
        )
    q = _ensure_unit(heat_load, ureg.watt, "heat_load")
    cp = _ensure_unit(specific_heat, ureg.joule / (ureg.kilogram * ureg.kelvin), "specific_heat")
    dt = _ensure_unit(temperature_rise, ureg.kelvin, "temperature_rise")
    validate_nonnegative(q.magnitude, "heat_load")
    validate_positive(cp.magnitude, "specific_heat")
    validate_positive(dt.magnitude, "temperature_rise")
    return (q / (cp * dt)).to(ureg.kilogram / ureg.second)
