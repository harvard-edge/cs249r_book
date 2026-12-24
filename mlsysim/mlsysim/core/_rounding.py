"""Whole counts from computed ratios.

Seven slots at 200 Hz cover 0.035 s exactly, but ``0.035 * 200`` evaluates to
7.000000000000001 and ``math.ceil`` returns 8. Start with ``ceil_count``, which returns 7.
It rounds to the nearest integer only when the count is already close to it.
A wider tolerance could make a job that overruns its slot appear to fit.

Use ``floor_count`` for the number of complete slots available. Use
``at_most`` to compare a duration directly with a deadline.
"""

import math
import sys

# Rounding errors a short chain of divisions and unit conversions can accumulate.
_ULPS = 16
# At 10**15 those errors span whole units, and half a unit is then a real difference.
_MOST = 1e-3


def rounding_error(value: float, scale: float = 0.0) -> float:
    """Tolerance for treating a computed count as an integer.

    Subtracting nearly equal times leaves a short interval. The rounding
    error in each time can be large compared with that interval. Pass the
    larger magnitude as ``scale``, converted to the same units as ``value``.
    The cap keeps the tolerance below a whole slot even for large counts.
    """
    return min(_MOST, _ULPS * sys.float_info.epsilon * max(1.0, abs(value), abs(scale)))


def _snap(value: float, scale: float) -> float:
    if not math.isfinite(value):
        return value
    nearest = round(value)
    return nearest if abs(value - nearest) <= rounding_error(value, scale) else value


def floor_count(value: float, scale: float = 0.0) -> int:
    """Round down, keeping a value that equals an integer up to rounding error."""
    return math.floor(_snap(value, scale))


def ceil_count(value: float, scale: float = 0.0) -> int:
    """Round up, keeping a value that equals an integer up to rounding error."""
    return math.ceil(_snap(value, scale))


def at_most(value, limit) -> bool:
    """Whether ``value <= limit``, counting a tie that rounding error hides as a tie.

    0.1 ms + 0.2 ms fits in 0.3 ms, though the floating-point sum is a hair above
    it. For quantities, the comparison uses the units of the limit. The
    allowance scales with the magnitudes being compared. A minimum allowance
    like the one for counts would change its physical size with the unit.
    """
    if hasattr(limit, "units"):
        value, limit = value.to(limit.units).magnitude, limit.magnitude
    size = max(abs(value), abs(limit))
    slack = _ULPS * sys.float_info.epsilon * size if math.isfinite(size) else 0.0
    return bool(value <= limit + slack)


def exceeds(value, limit) -> bool:
    """Whether ``value > limit`` by more than rounding error.

    A missing measurement (NaN) exceeds nothing. ``not at_most(value, limit)`` would
    say that it does.
    """
    return bool(value > limit) and not at_most(value, limit)


def same(a, b) -> bool:
    """Whether two numbers or quantities are equal up to rounding error."""
    return at_most(a, b) and at_most(b, a)
