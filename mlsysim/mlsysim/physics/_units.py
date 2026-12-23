"""Shared unit helpers for physics formulas."""

from __future__ import annotations

import numbers

import pint

from mlsysim.core.types import require_dimensionality, require_unit_family
from mlsysim.core.units import ureg


def _ensure_unit(val, expected_unit, param_name="Value"):
    """
    Attach a unit to a raw number, or validate and convert a Pint quantity.

    Returning the *converted* quantity (audit fix 2026-06-06; previously the
    quantity was returned unconverted) makes a downstream ``.magnitude`` read
    safe: a caller that passes ``Q_("120 1/minute")`` where Hz is expected now
    yields magnitude 2.0, not a silent 60x misread.
    """
    if isinstance(val, bool):
        raise TypeError(f"Expected a numeric scalar or Pint Quantity for {param_name}, got bool")
    if isinstance(val, numbers.Real):
        return val * expected_unit
    if isinstance(val, ureg.Quantity):
        if not val.check(expected_unit):
            raise pint.DimensionalityError(
                val.units,
                expected_unit,
                extra_msg=(
                    f"\n[Pedagogical Error] '{param_name}' requires units of "
                    f"{expected_unit.dimensionality}. You provided '{val.units}'."
                ),
            )
        # Pint treats bits and counts as dimensionless. Check the input before
        # conversion can turn a frequency into bandwidth or bytes into parameters.
        if expected_unit in (ureg.byte, ureg.byte / ureg.second):
            require_unit_family(val, expected_unit, param_name, "data")
        elif expected_unit in (ureg.count, ureg.param) and val.units != ureg.dimensionless:
            require_unit_family(val, expected_unit, param_name, "count")
        elif expected_unit == ureg.hertz:
            # An arrival rate may explicitly count requests per unit time.
            if val.to_root_units().units == ureg.count / ureg.second:
                require_unit_family(val, ureg.count / ureg.second, param_name, "count")
            else:
                require_dimensionality(val, expected_unit, param_name, match_root_units=True)
        return val.to(expected_unit)
    raise TypeError(
        f"Expected a number or Pint Quantity for {param_name}, got {type(val).__name__}"
    )
