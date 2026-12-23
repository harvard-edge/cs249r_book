#!/usr/bin/env python3
"""
audit_html.py
=============

Scan rendered Quarto HTML for spurious ``*.0`` in narrative prose (final check).

Strips code cells and Quarto chrome, then flags numbers like ``739,726.0`` or
``153.0 percent`` that should have been formatted as integers. Uses the same
false-positive filters as ``audit_prose.py`` (via ``spurious_zero``).

Usage::

    python3 binder/tools/audit/fmt/audit_html.py path/to/chapter.html

Exit code 0 prints ``CLEAN``; exit code 1 lists findings.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from binder.topics.check import Page
from binder.topics.math.rendered_currency import find as find_rendered_currency
from spurious_zero import find_spurious_zeros

try:
    from bs4 import BeautifulSoup
except ImportError as exc:  # pragma: no cover
    raise SystemExit(
        "audit_html.py requires beautifulsoup4 (pip install beautifulsoup4)"
    ) from exc


_ALGO_LATEX_MARKERS = (
    "begin{algorithm}",
    "end{algorithm}",
    "begin{algorithmic}",
    "end{algorithmic}",
    "\\endfor",
    "\\state",
    "\\comment{",
    "\\for{",
    "\\ensure",
    "\\return",
)


def _skip_rendered_violation(issue) -> bool:
    """Algorithm blocks often appear as raw LaTeX in HTML text extraction — not LEGO bugs."""
    if issue.code != "rendered_raw_latex":
        return False
    ctx = issue.context.lower()
    return any(marker in ctx for marker in _ALGO_LATEX_MARKERS)


def audit_html(file_path: Path) -> list[dict[str, str]]:
    """Return rendered-HTML issues as ``{"value", "context"}`` dicts.

    Combines the currency/math violations from
    ``check numbers --scope rendered-currency`` (``value`` holds the violation code;
    raw-LaTeX hits inside algorithm blocks are skipped) with spurious ``*.0``
    numbers found in the ``<main>`` (or ``<body>``) text after removing script,
    style, pre, code, cell-code, appendix, and figure elements.
    """
    issues = [
        {
            "value": issue.code,
            "context": issue.context,
        }
        for issue in find_rendered_currency(
            Page(str(file_path), file_path.read_text(encoding="utf-8", errors="replace"))
        )
        if not _skip_rendered_violation(issue)
    ]

    soup = BeautifulSoup(file_path.read_text(encoding="utf-8"), "html.parser")
    content = soup.find("main") or soup.body
    if not content:
        return issues

    for tag in content(["script", "style", "pre", "code"]):
        tag.decompose()
    for tag in content.find_all(class_=re.compile(r"cell-code|quarto-appendix-contents|quarto-figure")):
        tag.decompose()

    text = content.get_text(separator=" ")
    issues.extend(
        {"value": value, "context": context}
        for value, context in find_spurious_zeros(text)
    )
    return issues


def main() -> int:
    """Audit one HTML file; print ``CLEAN`` and return 0, or print findings and return 1.

    Also returns 1 when the file does not exist.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("html", type=Path, help="Rendered chapter .html file")
    args = parser.parse_args()

    if not args.html.is_file():
        print(f"File not found: {args.html}", file=sys.stderr)
        return 1

    issues = audit_html(args.html)
    if not issues:
        print("CLEAN")
        return 0

    for issue in issues:
        print(f"FOUND: {issue['value']} | Context: ...{issue['context']}...")
    return 1


if __name__ == "__main__":
    sys.exit(main())
