"""A division shown in prose works out.

This runs the cells, reads the three values as a reader sees them, and divides, with units:

    `{python} C.data_str` / `{python} C.bandwidth_str` = `{python} C.time_str`

Bad, when they read "2 GB / 500 MB/s = 4 ms". Good: "2 GB / 500 MB/s = 4 s".
"""

from __future__ import annotations

import math
import re
from typing import Iterator

from binder.cli.core.cell_exec import INLINE_PY, evaluate_qmd, qmd_blocks
from binder.cli.core.visible_text import to_visible
from binder.topics.check import Check, Finding, Page

_TOLERANCE = 0.025
_NUMBER = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?"
_PRODUCT = re.compile(rf"({_NUMBER})\s*×\s*({_NUMBER})\s*([KMB])")  # "3 × 2K"
_SCALAR = re.compile(rf"(\$?)({_NUMBER})\s*(.*)")
_OPERATOR_BEFORE = re.compile(r"[+*/×÷−-]\s*$")
_UNIT_AFTER = re.compile(r"\s+([A-Za-zµμ][\w/⁻¹²³-]*(?:\s+per\s+[A-Za-zµμ][\w/⁻¹²³-]*)?)")
_NOT_UNITS = {"a", "an", "as", "at", "in", "is", "to"}
_SCALE = {"K": 1e3, "M": 1e6, "B": 1e9}


def _quantity(shown: str):
    """Read a displayed value, such as "500 MB/s" or "$3/hour", with its unit."""
    from mlsysim.core.units import ureg

    if shown.startswith("$") and not shown.endswith("$"):
        shown = "\\" + shown  # a price, not math
    text = to_visible(shown).replace(",", "").strip()
    if product := _PRODUCT.fullmatch(text):
        return ureg.Quantity(float(product[1]) * float(product[2]) * _SCALE[product[3]])
    scalar = _SCALAR.fullmatch(text)
    if not scalar:
        raise ValueError(f"not a scalar quantity: {shown!r}")
    currency, number, unit = scalar.groups()
    if currency:
        unit = "USD" + unit
    elif unit in ("×", "x"):
        unit = ""
    unit = re.sub(r"\bFLOP\b", "flop", unit)
    unit = re.sub(r"\bimages?\b", "count", unit)
    return ureg.Quantity(float(number), unit or "dimensionless")


def _divisions(line: str) -> Iterator[tuple[re.Match, re.Match, re.Match]]:
    """Yield the references in each ``a / b = c`` on a line."""
    refs = list(INLINE_PY.finditer(line))
    for a, b, c in zip(refs, refs[1:], refs[2:]):
        operators = line[a.end() : b.start()].strip(), line[b.end() : c.start()].strip()
        # In "x + a / b = c", the quotient alone is not the left-hand side.
        if operators == ("/", "=") and not _OPERATOR_BEFORE.search(line[: a.start()]):
            yield a, b, c


def _verify(left: str, right: str, result: str, after: str) -> None:
    """Raise ValueError, or an error from Pint, unless ``left / right`` equals ``result``."""
    from mlsysim.core.units import ureg
    from pint.errors import PintError

    quotient, target = _quantity(left) / _quantity(right), _quantity(result)
    unit = _UNIT_AFTER.match(after)
    if target.units == ureg.dimensionless and unit and unit[1] not in _NOT_UNITS:
        try:
            target *= _quantity("1 " + unit[1])  # the prose supplies the unit
        except PintError:
            pass  # an ordinary noun follows the number
    expected = quotient.to(target.units).magnitude
    if not math.isclose(expected, target.magnitude, rel_tol=_TOLERANCE, abs_tol=1e-12):
        raise ValueError(
            f"equation mismatch: {left} / {right} = {result}, "
            f"expected {expected:.4g} {target.units}"
        )


def find(page: Page) -> Iterator[Finding]:
    """Report divisions whose displayed result is wrong or cannot be read."""
    divisions = [
        (number, line, refs)
        for kind, number, line in qmd_blocks(page.lines)
        if kind == "prose"
        for refs in _divisions(line)
    ]
    if not divisions:
        return
    try:
        _, shown = evaluate_qmd(page.lines)
    except RuntimeError as exc:
        yield Finding(0, "lego_equation", f"cell exec failed: {exc}")
        return

    from pint.errors import PintError

    for number, line, refs in divisions:
        left, right, result = (shown[number, ref.start()] for ref in refs)
        try:
            _verify(left, right, result, line[refs[2].end() :])
        except (AttributeError, ValueError, ZeroDivisionError, PintError) as exc:
            yield Finding(number, "lego_equation", str(exc), line.strip()[:120])


CHECK = Check(
    group="code",
    name="lego-equations",
    report_name="lego-equations",
    description="LEGO equation coherence",
    find=find,
    note="A/B=C prose lines must match computed values",
    default=False,
)
