#!/usr/bin/env python3
"""Registry pins: hand-typed numbers in static text, tied to the computation behind them.

Quiz JSON, figure alt text, study-sheet ``.tex`` and app code cannot run inline
``{python}``, so a number there is typed by hand even when MLSysIM or a chapter's
LEGO cell computes it. Each pin in ``binder/tools/audits/registry_pins.yaml``
records where such a number appears and how to recompute it:

    - id: L5-Q0123                 # SSOT audit errata id, or a new slug
      file: books/vol1/.../x_quizzes.json
      quote: "51.2\\\\text{ GB/s}"   # exact text that must occur in the file
      expr: Hardware.Mobile.iPhone15Pro.memory.bandwidth.m_as("GB/s")
      value: "51.2"                # the number as displayed (string keeps its digits)
      tol: 0.05                    # optional absolute tolerance; default: half a unit
                                   # in the last displayed digit
      chapter: books/vol1/.../x.qmd  # optional: also evaluate in the chapter's cells

``--check`` fails a pin when
  * the expression no longer rounds to the displayed value: the source changed,
    so update the text, then the pin's value;
  * the quote no longer occurs in the file: the text changed, so re-pin or drop it;
  * the expression raises.

Expressions see ``from mlsysim import *`` and ``from mlsysim.core.units import *``;
a pin with ``chapter:`` also sees that chapter's executed Python cells.

Added 2026-12-17 by the SSOT audit (Phase 5) for hand-typed values in surfaces
that cannot hold ``{python}``; the manifest holds the current set.

Tightened 2026-12-18 (final audit): the quote must occur exactly once, it must
contain the pin's value as a whole number (or its ``spelled:`` words, for a
number written out), and a non-finite expression result fails. A pin's value
therefore cannot drift from the text it guards. Still unseen: a quote moved
behind a wrong answer in the same file.
"""

from __future__ import annotations

import argparse
import math
import os
import re
import sys
import warnings
from decimal import Decimal
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
PINS_PATH = REPO_ROOT / "binder" / "tools" / "audits" / "registry_pins.yaml"
CELL_RE = re.compile(r"^```\{python\}[^\n]*\n(.*?)^```", re.S | re.M)


def _base_namespace() -> dict:
    """Return a namespace holding the MLSysIM public API and unit names."""
    for p in (REPO_ROOT / "mlsysim", REPO_ROOT, REPO_ROOT / "books"):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))
    ns: dict = {"__name__": "__registry_pins__"}
    exec("from mlsysim import *\nfrom mlsysim.core.units import *\nimport mlsysim", ns)
    return ns


_CHAPTERS: dict[str, dict] = {}


def _chapter_namespace(qmd: str, base: dict) -> dict:
    """Execute a chapter's Python cells once (cwd books/, as the render does) and cache the globals."""
    if qmd not in _CHAPTERS:
        os.environ.setdefault("MPLBACKEND", "Agg")
        ns = dict(base)
        ns["__name__"] = "__qmd__"
        src = (REPO_ROOT / qmd).read_text(encoding="utf-8")
        cwd = os.getcwd()
        os.chdir(REPO_ROOT / "books")
        try:
            for i, cell in enumerate(CELL_RE.findall(src)):
                exec(compile(cell, f"{qmd}#cell{i}", "exec"), ns)
        finally:
            os.chdir(cwd)
            try:
                import matplotlib.pyplot as plt
                plt.close("all")
            except Exception:
                pass
        _CHAPTERS[qmd] = ns
    return _CHAPTERS[qmd]


def _displayed(value) -> tuple[float, float]:
    """Parse a displayed number ("36,000", "0.95", "1.2e21") into (value, half-unit tolerance)."""
    text = str(value).replace(",", "").strip()
    dec = Decimal(text)
    exp = dec.as_tuple().exponent
    half_unit = 0.5 * 10.0 ** exp if isinstance(exp, int) else 0.0
    return float(dec), half_unit


def _value_in_quote(pin: dict) -> bool:
    """True when the quote shows the pin's value as a whole number, or its spelled-out words."""
    if pin.get("spelled"):
        return pin["spelled"] in pin["quote"]
    text = pin["quote"].replace("{,}", ",").replace("\\,", ",")
    return re.search(rf"(?<![\d.]){re.escape(str(pin['value']))}(?![\d]|\.\d)", text) is not None


def _magnitude(result) -> float:
    """Return a plain float from an expression result (bare number or dimensionless quantity)."""
    if hasattr(result, "magnitude") and not isinstance(result, (int, float)):
        if getattr(result, "dimensionless", False):
            return float(result.to("").magnitude)
        raise TypeError(f"expression returned a dimensioned quantity ({result}); convert with .m_as(unit)")
    return float(result)


def check(pins: list[dict]) -> list[str]:
    """Return one failure message per broken pin."""
    warnings.filterwarnings("ignore")
    base = _base_namespace()
    failures: list[str] = []
    texts: dict[str, str] = {}
    for pin in pins:
        pid = pin.get("id", "?")
        rel = pin["file"]
        if rel not in texts:
            path = REPO_ROOT / rel
            texts[rel] = path.read_text(encoding="utf-8") if path.exists() else ""
        occurrences = texts[rel].count(pin["quote"])
        if occurrences == 0:
            failures.append(f"{rel}: [{pid}] quote not found (text changed; re-pin or drop): {pin['quote'][:80]!r}")
            continue
        if occurrences > 1:
            failures.append(f"{rel}: [{pid}] quote occurs {occurrences} times; lengthen it until it is unique")
            continue
        if not _value_in_quote(pin):
            shown_as = pin.get("spelled") or pin["value"]
            failures.append(f"{rel}: [{pid}] quote does not contain {shown_as!r}; the pin no longer guards its text")
            continue
        try:
            ns = _chapter_namespace(pin["chapter"], base) if pin.get("chapter") else base
            got = _magnitude(eval(pin["expr"], ns))  # expressions are repo-authored data
        except Exception as exc:  # report, never crash the whole check
            failures.append(f"{rel}: [{pid}] expression failed: {type(exc).__name__}: {exc}")
            continue
        if not math.isfinite(got):
            failures.append(f"{rel}: [{pid}] {pin['expr']} = {got}; expected a finite number")
            continue
        shown, half_unit = _displayed(pin["value"])
        tol = float(pin["tol"]) if "tol" in pin else half_unit
        # A NaN, infinite or negative tolerance would accept (or reject)
        # every value; reject the pin instead (2026-12-18, Codex final audit 16).
        if not (math.isfinite(tol) and tol >= 0):
            failures.append(f"{rel}: [{pid}] tol {pin.get('tol')!r} must be a finite number >= 0")
            continue
        if abs(got - shown) > tol * (1 + 1e-9):
            failures.append(
                f"{rel}: [{pid}] shows {pin['value']} but {pin['expr']} = {got:.6g} "
                f"(tolerance {tol:g}); update the text, then the pin"
            )
    return failures


def load_pins(path: Path) -> list[dict]:
    """Load the pin list from a YAML file with a top-level ``pins:`` key."""
    import yaml

    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return list(data.get("pins") or [])


def main(argv: list[str] | None = None) -> int:
    """Check the pins file (or another YAML given with --file); exit 1 on any failure."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check", action="store_true", help="verify every pin (default action)")
    ap.add_argument("--file", type=Path, default=PINS_PATH, help="pins YAML to check")
    args = ap.parse_args(argv)
    pins = load_pins(args.file)
    failures = check(pins)
    for line in failures:
        print(f"✗ {line}")
    print(f"registry pins: {len(pins)} checked, {len(failures)} failing")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
