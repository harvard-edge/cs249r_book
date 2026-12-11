#!/usr/bin/env python3
"""Verify prose ``A / B = C`` equations backed by ``{python}`` refs.

Finds walkthrough lines with three inline-python refs in division form::

    `{python} Class.a_str` / `{python} Class.b_str` = `{python} Class.c_str`

Execs chapter cells (shared namespace), parses numeric values from resolved
exports, and checks ``A / B ≈ C`` within tolerance.

Legacy inline LEGO suppressions are skipped by this checker,
but authored chapters should not introduce them; use source-of-truth values or a
queued ``lego-ok-block`` exception instead.
"""

from __future__ import annotations

import argparse
import math
import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT / "mlsysim"))
sys.path.insert(0, str(Path(__file__).resolve().parent / "fmt"))

from audit_prose import evaluate_qmd  # noqa: E402
from cell_exec import qmd_blocks  # noqa: E402

CONTENTS = REPO_ROOT  / "books"

PY_REF = re.compile(r"`\{python\}\s+([A-Za-z_][\w.]*)`")
REL_TOL = 0.025
_NUMBER = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?"


def _quantity(display: str):
    """Read a displayed scalar in the chapter's Pint registry, retaining its unit."""
    from mlsysim.core.units import ureg
    from visible_text import to_visible

    if display.startswith("$") and not display.endswith("$"):
        display = "\\" + display
    text = to_visible(display).replace(",", "").strip()
    # A count written as a multiplication and a scale abbreviation, as in
    # the dataset-size example. Reject other expressions instead of taking
    # the first digit from them.
    product = re.fullmatch(rf"({_NUMBER})\s*×\s*({_NUMBER})\s*([KMB])", text)
    if product:
        factor = {"K": 1e3, "M": 1e6, "B": 1e9}[product[3]]
        return ureg.Quantity(float(product[1]) * float(product[2]) * factor)
    m = re.fullmatch(rf"(\$?)({_NUMBER})\s*(.*)", text)
    if not m:
        raise ValueError(f"not a scalar quantity: {display!r}")
    currency, number, unit = m.groups()
    if currency:
        unit = "USD" + unit
    elif unit in ("×", "x"):
        unit = ""
    unit = re.sub(r"\bFLOP\b", "flop", unit)
    unit = re.sub(r"\bimages?\b", "count", unit)
    return ureg.Quantity(float(number), unit or "dimensionless")


def _find_div_equations(line: str):
    """Find adjacent refs separated by just '/' and '=' in a simple quotient."""
    refs = list(PY_REF.finditer(line))
    for a, b, c in zip(refs, refs[1:], refs[2:]):
        if line[a.end():b.start()].strip() != "/" or line[b.end():c.start()].strip() != "=":
            continue
        # In 'x + A / B = C' the quotient alone is not the left-hand side.
        if re.search(r"[+*/×÷−-]\s*$", line[:a.start()]):
            continue
        yield a, b, c


def check_file(path: Path) -> list[tuple[int, str, list[str]]]:
    """Check one QMD file's ``A / B = C`` prose equations against executed cell values.

    Returns ``(line, snippet, messages)`` tuples. Cells are executed only when
    some line contains an equation; if execution raises, a single issue at
    line 0 is returned. Lines inside Python cells, other code fences, or
    carrying a ``<!-- lego-ok`` marker are skipped. Reports unresolved refs,
    non-numeric operands, division by zero, and quotients outside tolerance.
    """
    lines = path.read_text(encoding="utf-8").splitlines()
    equations = [
        (n, line, a, b, c)
        for kind, n, line in qmd_blocks(lines) if kind == "prose" and "<!-- lego-ok" not in line
        for a, b, c in _find_div_equations(line)
    ]
    if not equations:
        return []
    try:
        _, displays = evaluate_qmd(lines)
    except RuntimeError as exc:
        return [(0, "", [f"cell exec failed: {exc}"])]

    from mlsysim.core.units import ureg
    from pint.errors import PintError

    issues = []
    for n, line, a, b, c in equations:
        try:
            left, right, result = (displays[n, ref.start()] for ref in (a, b, c))
            quotient = _quantity(left) / _quantity(right)
            target = _quantity(result)
            # Open formatters can put the physical unit in surrounding prose.
            if target.units == ureg.dimensionless:
                tail = line[c.end():]
                unit = re.match(r"\s+([A-Za-zµμ][\w/⁻¹²³-]*(?:\s+per\s+[A-Za-zµμ][\w/⁻¹²³-]*)?)", tail)
                if unit and unit[1] not in {"a", "an", "as", "at", "in", "is", "to"}:
                    try:
                        target *= _quantity("1 " + unit[1])
                    except PintError:
                        # A dimensionless count may be followed by a noun.
                        # A physical result still has to convert below.
                        pass
            expected = quotient.to(target.units).magnitude
            if not math.isclose(expected, target.magnitude, rel_tol=REL_TOL, abs_tol=1e-12):
                raise ValueError(f"equation mismatch: {left} / {right} = {result}, expected {expected:.4g} {target.units}")
        except (KeyError, AttributeError, ValueError, ZeroDivisionError, PintError) as exc:
            issues.append((n, line.strip()[:120], [str(exc)]))
    return issues


def main() -> int:
    """Command-line entry point.

    Checks the given QMD files or directories (all of ``books/`` by default),
    prints issues grouped by file, and returns 1 if any file has issues,
    otherwise 0.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="*", type=Path, help="QMD files (default: all contents)")
    args = parser.parse_args()
    if args.paths:
        expanded: list[Path] = []
        for path in args.paths:
            p = path if path.is_absolute() else REPO_ROOT / path
            if p.is_dir():
                expanded.extend(sorted(p.rglob("*.qmd")))
            elif p.is_file() and p.suffix == ".qmd":
                expanded.append(p)
            else:
                parser.error(f"missing QMD file or directory: {path}")
        paths = expanded
    else:
        paths = sorted(CONTENTS.rglob("*.qmd"))
    if not paths:
        parser.error("no QMD files to check")
    failures = 0
    total = 0
    for path in paths:
        p = path if path.is_absolute() else REPO_ROOT / path
        if not p.exists() or p.suffix != ".qmd":
            continue
        issues = check_file(p)
        total += 1
        if not issues:
            continue
        failures += 1
        print(f"\n{p.relative_to(REPO_ROOT) if p.is_relative_to(REPO_ROOT) else p}")
        for lineno, snippet, labels in issues:
            uniq = ", ".join(dict.fromkeys(labels))
            loc = f"L{lineno}" if lineno else "exec"
            print(f"  {loc}: {uniq}")
            if snippet:
                print(f"    {snippet}")
    if failures:
        print(f"\n{failures} file(s) with LEGO equation violations")
        return 1
    print(f"OK LEGO equations ({total} QMD files checked)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
