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


def rounding_error(value: float) -> float:
    """Largest difference from ``value`` that floating-point rounding explains."""
    return min(_MOST, _ULPS * sys.float_info.epsilon * max(1.0, abs(value)))


def _snap(value: float) -> float:
    if not math.isfinite(value):
        return value
    nearest = round(value)
    return nearest if abs(value - nearest) <= rounding_error(value) else value


def floor_count(value: float) -> int:
    """Round down, keeping a value that equals an integer up to rounding error."""
    return math.floor(_snap(value))


def ceil_count(value: float) -> int:
    """Round up, keeping a value that equals an integer up to rounding error."""
    return math.ceil(_snap(value))
