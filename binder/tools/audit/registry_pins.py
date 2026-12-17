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

Added 2026-12-17 by the SSOT audit (Phase 5): 235 verified hand-typed values
in surfaces that cannot hold ``{python}``.
"""

from __future__ import annotations

import argparse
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
        if pin["quote"] not in texts[rel]:
            failures.append(f"{rel}: [{pid}] quote not found (text changed; re-pin or drop): {pin['quote'][:80]!r}")
            continue
        try:
            ns = _chapter_namespace(pin["chapter"], base) if pin.get("chapter") else base
            got = _magnitude(eval(pin["expr"], ns))  # expressions are repo-authored data
        except Exception as exc:  # report, never crash the whole check
            failures.append(f"{rel}: [{pid}] expression failed: {type(exc).__name__}: {exc}")
            continue
        shown, half_unit = _displayed(pin["value"])
        tol = float(pin["tol"]) if "tol" in pin else half_unit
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
