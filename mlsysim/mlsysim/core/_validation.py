"""Input validation helpers for mlsysim formulas and solvers.

These guards catch common student mistakes (zero bandwidth, negative efficiency,
n_gpus=0) before they produce confusing inf/nan results or crash with unhelpful
error messages.
"""

import math
from numbers import Integral


def validate_count(val, name: str, *, minimum: int = 1):
    """Require a discrete count, excluding booleans even though they subclass int."""
    if isinstance(val, bool) or not isinstance(val, Integral):
        raise ValueError(f"{name} must be an integer >= {minimum}, got {val}")
    if val < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {val}")


def validate_zero_stage(stage: int) -> None:
    """ZeRO stages are discrete. In particular, True is never a stage choice."""
    validate_count(stage, "zero_stage", minimum=0)
    if stage > 3:
        raise ValueError("zero_stage must be 0, 1, 2, or 3")


def _finite_magnitude(val, name: str):
    mag = getattr(val, 'magnitude', val)
    if not math.isfinite(mag):
        raise ValueError(f"{name} must be finite, got {val}")
    return mag


def validate_positive(val, name: str):
    """Ensure a numeric value is positive (> 0)."""
    mag = _finite_magnitude(val, name)
    if mag <= 0:
        raise ValueError(f"{name} must be positive, got {val}")


def validate_nonnegative(val, name: str):
    """Ensure a numeric value is non-negative (>= 0)."""
    mag = _finite_magnitude(val, name)
    if mag < 0:
        raise ValueError(f"{name} must be non-negative, got {val}")


def validate_range(val, lo, hi, name: str):
    """Ensure a numeric value is within [lo, hi]."""
    units = getattr(val, "units", None)
    if units is not None and "percent" in getattr(units, "_units", {}) and lo >= 0 and hi <= 1.0:
        val = val.to("dimensionless")
    mag = _finite_magnitude(val, name)
    if mag < lo or mag > hi:
        raise ValueError(f"{name} must be in [{lo}, {hi}], got {val}")


def validate_at_least(val, minimum, name: str):
    """Ensure a numeric value is >= minimum."""
    mag = _finite_magnitude(val, name)
    if mag < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {val}")
