"""Assertion guards and LaTeX math-mode formatting helpers."""

import re

from ..core.units import ureg
from .core import (
    MarkdownStr,
    _coerce_unit,
    _numeric_magnitude,
)


def assert_qty_close(actual, expected, display_unit, *, rel=1e-9, abs_tol=None, message=""):
    """Guard helper: compare quantities in display_unit within tolerance."""
    if not isinstance(actual, ureg.Quantity):
        raise TypeError("assert_qty_close actual must be a Pint Quantity.")
    display_unit = _coerce_unit(display_unit)
    actual_mag = actual.to(display_unit).magnitude
    if isinstance(expected, ureg.Quantity):
        expected_mag = expected.to(display_unit).magnitude
    else:
        expected_mag = _numeric_magnitude(expected)
    # Relative tolerance scales with the expected value itself. The former
    # floor, rel * max(|expected|, 1), made the verdict depend on the display
    # unit: 2 pJ passed as 1 pJ when shown in joules (red-team audit,
    # 2026-12-10). A zero expectation needs an explicit abs_tol. For offset
    # units such as degC a relative tolerance has no fixed meaning; compare
    # temperature differences in K or pass abs_tol.
    tol = abs_tol if abs_tol is not None else rel * abs(expected_mag)
    detail = message or (f"expected {expected_mag} {display_unit}, got {actual_mag} {display_unit}")
    check(abs(actual_mag - expected_mag) <= tol, detail)


def check(condition, message):
    """
    Invariant guard for narrative logic.
    Ensures that calculated values support the surrounding narrative claims.
    """
    if not condition:
        raise ValueError(f"Narrative broken: {message}")


def fmt_math(expression):
    """
    Wrap a LaTeX math expression in `$...$` so Quarto renders it as inline math.
    Returns a MarkdownStr.
    """
    out = MarkdownStr(f"${expression}$")
    assert isinstance(out, MarkdownStr), "fmt_math() must return MarkdownStr"
    return out


# Units the fmt_* quantity helpers print after a number, each mapped to its
# upright math-mode spelling. Matched longest first, so "m/s²" wins over "m/s"
# and "m".
_MATH_UNITS = {
    "m/s²": r"\text{m/s}^2",
    "TFLOP/s": r"\text{TFLOP/s}",
    "FLOP/byte": r"\text{FLOP/byte}",
    "GB/s": r"\text{GB/s}",
    "m/s": r"\text{m/s}",
    "kWh": r"\text{kWh}",
    "Wh": r"\text{Wh}",
    "kHz": r"\text{kHz}",
    "Hz": r"\text{Hz}",
    "GB": r"\text{GB}",
    "MB": r"\text{MB}",
    "kg": r"\text{kg}",
    "mm": r"\text{mm}",
    "ms": r"\text{ms}",
    "kW": r"\text{kW}",
    "kJ": r"\text{kJ}",
    "Ω": r"\Omega",
    "V": r"\text{V}",
    "A": r"\text{A}",
    "W": r"\text{W}",
    "J": r"\text{J}",
    "N": r"\text{N}",
    "m": r"\text{m}",
    "s": r"\text{s}",
}
_MATH_QUANTITY = re.compile(
    r"(?<![\w\\.^_])(\d[\d,]*(?:\.\d+)?) ("
    + "|".join(re.escape(u) for u in sorted(_MATH_UNITS, key=len, reverse=True))
    + r")(?![\w/²])"
)


# Text spans already set upright; their contents are prose, not quantities.
_TEXT_SPAN = re.compile(r"\\(?:text|mathrm|operatorname)\{[^{}]*\}")


def _upright_units(expression):
    """Reset each "number unit" pair a fmt_* helper printed as number, thin space, upright unit.

    Digits right after ``^`` or ``_`` and anything inside a flat (unnested)
    ``\\text{...}``, ``\\mathrm{...}`` or ``\\operatorname{...}`` span are left
    alone. A nested group inside such a span, or a number and unit inside some
    other macro's argument, cannot be told from a quantity and is converted, so
    pass ``upright_units`` only on reviewed displays.
    """
    held = []

    def _hold(match):
        held.append(match.group(0))
        return f"\x00{len(held) - 1}\x00"

    def _swap(match):
        number = match.group(1).replace(",", "{,}")
        return number + r"\," + _MATH_UNITS[match.group(2)]

    masked = _TEXT_SPAN.sub(_hold, str(expression))
    out = _MATH_QUANTITY.sub(_swap, masked)
    return re.sub("\x00(\\d+)\x00", lambda m: held[int(m.group(1))], out)


def fmt_display_math(expression, *, upright_units=False):
    r"""
    Wrap a LaTeX math expression in `$$...$$` for display math output.

    With ``upright_units=True``, the plain "562.5 mm" strings the fmt_*
    quantity helpers return are reset as ``562.5\,\text{mm}``, so math mode
    neither italicizes the unit nor drops the space before it.
    Returns a MarkdownStr.
    """
    if upright_units:
        expression = _upright_units(expression)
    out = MarkdownStr(f"$${expression}$$")
    assert isinstance(out, MarkdownStr), "fmt_display_math() must return MarkdownStr"
    return out


def fmt_text(*parts):
    """
    Compose already formatted Markdown fragments and literal text.

    This is the formatter-owned replacement for LEGO-cell
    ``MarkdownStr(f"...{fmt(...)}...")`` assembly. It preserves Quarto's raw
    Markdown rendering hook while keeping scalar formatting in typed helpers.
    """
    out = MarkdownStr("".join(str(part) for part in parts))
    assert isinstance(out, MarkdownStr), "fmt_text() must return MarkdownStr"
    return out
