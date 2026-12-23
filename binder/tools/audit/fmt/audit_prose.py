#!/usr/bin/env python3
"""
audit_prose.py
==============

Exec a chapter's Python cells, substitute ``{python} Class.var_str`` inline
refs with rendered values, and print prose previews — without a full HTML build.

Use this while tuning fmt precision: read the sentence aloud, then confirm
with ``./binder/binder build <chapter>`` + ``audit_html.py`` as the final check.

See ``fmt/README.md`` for the full chapter workflow.

Usage::

    PYTHONPATH=mlsysim python3 binder/tools/audit/fmt/audit_prose.py \\
        books/vol1/introduction/introduction.qmd

    # Only lines that use a given LEGO class:
    ... introduction.qmd --class ResNet50DamExample

    # Machine-readable:
    ... introduction.qmd --json
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from spurious_zero import SPURIOUS_ZERO, is_spurious_zero_false_positive

from binder.cli.core.cell_exec import (
    filled_in_lines,
    plain_prose,
    setup_headless_matplotlib,
)

setup_headless_matplotlib()


@dataclass
class ProsePreview:
    """One prose line with its inline refs substituted.

    ``line`` is 1-based, ``refs`` lists the inline refs on the line, ``preview``
    is the substituted text with light markdown stripped, and ``flags`` holds
    the defect labels from ``_flag_preview``.
    """

    line: int
    refs: list[str]
    preview: str
    flags: list[str]


def _flag_preview(preview: str) -> list[str]:
    """Return ``spurious_.0`` and/or ``missing_ref`` flags for a preview.

    ``spurious_.0`` is added at most once, for the first spurious-zero match
    whose surrounding 20 characters are not a known false positive.
    """
    flags: list[str] = []
    for m in SPURIOUS_ZERO.finditer(preview):
        start = max(0, m.start() - 20)
        end = min(len(preview), m.end() + 20)
        ctx = preview[start:end]
        if is_spurious_zero_false_positive(ctx):
            continue
        flags.append("spurious_.0")
        break
    if "<MISSING:" in preview:
        flags.append("missing_ref")
    return flags


def audit_prose_previews(
    qmd_path: Path,
    *,
    class_filter: str | None = None,
) -> list[ProsePreview]:
    """Build substituted previews for every inline-ref prose line in a chapter.

    Executes cells and inline expressions in source order. A failing cell raises ``RuntimeError``.
    With *class_filter*, only lines with a ref whose first dotted component
    equals that name are kept. Unresolvable refs appear as ``<MISSING:ref>``.
    """
    lines = qmd_path.read_text(encoding="utf-8").splitlines()
    out: list[ProsePreview] = []
    for number, refs, text in filled_in_lines(lines):
        if class_filter and all(ref.split(".")[0] != class_filter for ref in refs):
            continue
        preview = plain_prose(text)
        flags = _flag_preview(preview)
        if "<MISSING:" in text and "missing_ref" not in flags:
            flags.append("missing_ref")
        out.append(ProsePreview(line=number, refs=refs, preview=preview, flags=flags))
    return out


def main() -> int:
    """Print prose previews for one chapter.

    Returns 1 when the file is missing, a cell fails to execute, or any printed
    preview is flagged, including in JSON mode.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("qmd", type=Path, help="Chapter .qmd file")
    parser.add_argument(
        "--class",
        dest="class_filter",
        metavar="NAME",
        help="Only show lines referencing this LEGO class (e.g. ResNet50DamExample)",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit machine-readable JSON",
    )
    parser.add_argument(
        "--flagged-only",
        action="store_true",
        help="Only show lines with spurious .0 or missing refs",
    )
    args = parser.parse_args()

    if not args.qmd.is_file():
        print(f"File not found: {args.qmd}", file=sys.stderr)
        return 1

    try:
        previews = audit_prose_previews(
            args.qmd, class_filter=args.class_filter
        )
    except RuntimeError as exc:
        print(exc, file=sys.stderr)
        return 1

    if args.flagged_only:
        previews = [p for p in previews if p.flags]

    if args.json:
        print(json.dumps([asdict(p) for p in previews], indent=2))
        return int(any(p.flags for p in previews))

    print(f"Prose preview: {args.qmd} ({len(previews)} inline-python lines)\n")
    for p in previews:
        flag = f"  ⚠ {','.join(p.flags)}" if p.flags else ""
        print(f"L{p.line:4d}{flag}")
        print(f"  {p.preview}\n")

    flagged = sum(1 for p in previews if p.flags)
    if flagged:
        print(f"Flagged: {flagged} line(s)")
        return 1
    print("No spurious .0 or missing refs in previews.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
