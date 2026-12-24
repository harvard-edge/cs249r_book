"""Whole counts from computed ratios.

Seven slots at 200 Hz cover 0.035 s exactly, but ``0.035 * 200`` evaluates to
7.000000000000001 and ``math.ceil`` returns 8. These helpers treat a value within
a few rounding errors of an integer as that integer. A wider allowance would be
unsafe: it would admit work that misses a deadline by a small but real margin.
"""

import math
import sys

# Rounding errors a short chain of divisions and unit conversions can accumulate.
_ULPS = 16
# At 10**15 those errors span whole units, and half a unit is then a real difference.
_MOST = 1e-3


def rounding_error(value: float, scale: float = 0.0) -> float:
    """Largest difference from ``value`` that floating-point rounding explains.

    A difference of two numbers carries the rounding error of the larger one:
    2 s - 1.999 s is off by one part in 10**13, not in 10**16. Pass the size of
    that larger number, in the units of ``value``, as ``scale``.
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
    it. Takes two numbers or two quantities, and gives one verdict in any unit.
    """
    if hasattr(limit, "units"):
        value, limit = value.to(limit.units).magnitude, limit.magnitude
    size = max(abs(value), abs(limit))
    slack = _ULPS * sys.float_info.epsilon * size if math.isfinite(size) else 0.0
    return bool(value <= limit + slack)


def same(a, b) -> bool:
    """Whether two numbers or quantities are equal up to rounding error."""
    return at_most(a, b) and at_most(b, a)
