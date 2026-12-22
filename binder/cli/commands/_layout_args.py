"""The command line of ``binder layout``."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional

from binder.cli.core.cli_args import add_volume_flags


def layout_parser(book_dir: Optional[Path]) -> argparse.ArgumentParser:
    """Return the parser for ``binder layout`` and its subcommands."""
    parser = argparse.ArgumentParser(
        prog="binder layout",
        description=(
            "PDF auto-layout planner and low-level diagnostics.\n\n"
            "Default layout workflow: run `binder build pdf --vol1 "
            "--layout` after a render, or `binder layout --vol1 --no-build` "
            "to plan from an existing PDF. The high-level planner emits a "
            "single strategy-routed queue. Main prose flow is always "
            "phase 1; margin calibration is phase 2 and is deferred until "
            "the prose flow is stable."
        ),
        epilog=(
            "Examples:\n"
            "  binder layout --vol1\n"
            "      Build Volume I PDF, then emit the auto-layout plan.\n"
            "  binder layout --vol1 --no-build --json /tmp/layout-plan.json\n"
            "      Reuse the existing PDF and write the machine-readable plan.\n"
            "  binder layout check books/_build/pdf-vol1/Machine-Learning-Systems-Vol1.pdf --csv\n"
            "      Low-level main-flow whitespace diagnostics.\n"
            "  binder layout margins books/_build/pdf-vol1/Machine-Learning-Systems-Vol1.pdf "
            "--csv\n"
            "      Low-level native margin-geometry diagnostics.\n\n"
            "Layout repair contract:\n"
            "  1. Prefer the high-level planner (`layout --volN` or build `--layout`).\n"
            "  2. Route fixes by `channel` and `strategy`, not by prose wording.\n"
            "  3. Clear phase 1 main-flow rows before applying phase 2 margin rows.\n"
            "  4. Apply high-confidence ready rows, then rebuild and rescan.\n"
            "  5. Use subcommands for debugging one scanner or one chapter."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        add_help=True,
    )
    add_volume_flags(
        parser,
        book_dir=book_dir,
        mutually_exclusive=True,
        required=False,
        help_template="Run the high-level auto-layout planner for {label}.",
    )
    parser.add_argument(
        "--no-build",
        action="store_true",
        help="For high-level layout planning, reuse the existing built PDF "
        "instead of running `binder build pdf` first.",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.25,
        help="High-level planner whitespace threshold (default 0.25).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="High-level planner page limit (0 = all).",
    )
    parser.add_argument(
        "--include-frontmatter",
        action="store_true",
        help="Include roman-numeral frontmatter in high-level whitespace planning.",
    )
    parser.add_argument(
        "--json",
        dest="plan_json",
        default="",
        help="Write the high-level layout plan as JSON (use '-' for stdout).",
    )
    sub = parser.add_subparsers(
        dest="subcommand",
        title="low-level diagnostic subcommands",
        description=(
            "Optional. Omit the subcommand when using --vol1..--vol4 or "
            "--volume VOL for the high-level auto-layout planner."
        ),
        metavar="{chapter,collisions,check,margins,overlaps,release,purpose,tables}",
    )

    chapter = sub.add_parser(
        "chapter",
        help="Render one configured PDF QMD with full-volume context.",
        description=(
            "Build a configured chapter, frontmatter item, part opener, appendix, "
            "glossary, or references file while preserving its full-book number, "
            "starting folio, and external cross-reference text. Include-only "
            "fragments route to their owning wrapper. The source QMD is never "
            "modified; numbering comes from a trusted full-volume LaTeX .aux file."
        ),
        epilog=(
            "Example:\n"
            "  binder layout chapter ml_lifecycle --vol1 "
            "--aux /tmp/full/Machine-Learning-Systems-Vol1.aux\n\n"
            "Use this for iterative visual layout work. A full-volume PDF remains "
            "the authoritative sign-off build. Do not run two mapped renders in "
            "the same worktree; use separate worktrees for parallel builds."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    chapter.add_argument(
        "chapter",
        help="Configured PDF QMD stem or path relative to books/.",
    )
    add_volume_flags(
        chapter,
        book_dir=book_dir,
        mutually_exclusive=True,
        required=True,
        help_template="Render mapped chapter for {label}.",
    )
    chapter.add_argument(
        "--aux",
        type=Path,
        required=True,
        help="LaTeX .aux file from the authoritative full-volume source build.",
    )

    collisions = sub.add_parser(
        "collisions",
        help="Scan PDF for body content invading header / footer bands.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    collisions.add_argument("pdf", help="Path to PDF file to scan.")
    collisions.add_argument(
        "--chapter",
        type=str,
        default="",
        help="Only scan outline chapters matching this comma-separated "
        "title/slug/substring filter.",
    )
    collisions.add_argument(
        "--csv",
        action="store_true",
        help="Emit one CSV row per collision: chapter,sheet,label,band,y,snippet.",
    )

    check = sub.add_parser(
        "check",
        help="Scan PDF for whitespace gaps.",
        description=(
            "Low-level main-flow scanner. It flags pages with excessive "
            "bottom whitespace and classifies the likely next-page culprit."
        ),
        epilog=(
            "Examples:\n"
            "  binder layout check <pdf> --skip-frontmatter\n"
            '  binder layout check <pdf> --chapter "System Paradigms" --csv\n\n'
            "CSV columns:\n"
            "  chapter,sheet,label,gap_pct,pts,culprit,detail,size_hint,\n"
            "  fix_hint,is_frontmatter,source_file,source_line,section,\n"
            "  next_page_starts_chapter,class,action,layout_strategy,\n"
            "  suggested_fix\n\n"
            "For full volume layout work, prefer `binder layout --vol1 "
            "--no-build` or `binder build pdf --vol1 --layout`."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    check.add_argument("pdf", help="Path to PDF file to scan.")
    check.add_argument(
        "--chapter",
        type=str,
        default="",
        help="Only scan outline chapters matching this comma-separated "
        "title/slug/substring filter.",
    )
    check.add_argument(
        "--threshold",
        type=float,
        default=0.25,
        help="Flag pages where bottom whitespace exceeds this "
        "fraction of usable text height (default 0.25).",
    )
    check.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Only scan the first N pages (0 = all). For quick iteration.",
    )
    check.add_argument(
        "--only",
        type=str,
        default="",
        help="Comma-separated culprit classes to keep "
        "(table,figure,heading,paragraph,callout/box,unknown,"
        "end-of-document). Default: all.",
    )
    check.add_argument(
        "--skip-frontmatter",
        action="store_true",
        help="Hide pages with roman-numeral labels (frontmatter / intentional whitespace).",
    )
    check.add_argument(
        "--csv",
        action="store_true",
        help="Emit one CSV row per flagged page to stdout instead of "
        "the rich report. Includes source coordinates, "
        "layout_strategy, and suggested_fix.",
    )

    margins = sub.add_parser(
        "margins",
        help="Strict PyMuPDF margin-geometry gate: fails on both overlaps "
        "and footer/header overflow (use --legacy for the older "
        "pdfplumber heuristic).",
        description=(
            "Low-level native margin-geometry scanner. It uses rendered "
            "PDF boxes to find margin overlap plus footer/header overflow "
            "and maps findings back to footnote offsets or .column-margin "
            "spacing where possible."
        ),
        epilog=(
            "Examples:\n"
            "  binder layout margins <pdf> --csv\n"
            '  binder layout margins <pdf> --chapter "Inference at Scale"\n\n'
            "Native CSV includes layout_strategy and suggested_fix. "
            "Strategies `margin-offset` and `margin-vspace` are the "
            "deterministic margin repair routes."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    margins.add_argument("pdf", help="Path to PDF file to scan.")
    margins.add_argument(
        "--chapter",
        type=str,
        default="",
        help="Only scan outline chapters matching this comma-separated "
        "title/slug/substring filter.",
    )
    margins.add_argument(
        "--tol",
        type=float,
        default=2.0,
        help="Legacy mode only: points of slack below the footer line "
        "before margin content counts as overflow (default 2.0).",
    )
    margins.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Only scan the first N pages (0 = all). For quick iteration.",
    )
    margins.add_argument(
        "--include-overlaps",
        action="store_true",
        help="Legacy mode only: also emit warning-level margin text "
        "crowding and image/text overlap candidates.",
    )
    margins.add_argument(
        "--legacy",
        action="store_true",
        help="Use the older pdfplumber footer-band heuristic with suggested "
        "manual nudge recipes instead of the native PyMuPDF geometry gate.",
    )
    margins.add_argument(
        "--csv",
        action="store_true",
        help="Emit machine-readable findings. Native mode emits rendered "
        "geometry rows; legacy mode emits the old suggested_fix schema.",
    )

    overlaps = sub.add_parser(
        "overlaps",
        help="PyMuPDF margin-geometry scan: fails on element-on-element "
        "overlaps and reports footer/header overflow as advisory "
        "unless --strict is set (also supports --json).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    overlaps.add_argument("pdf", help="Path to PDF file to scan.")
    overlaps.add_argument(
        "--chapter",
        type=str,
        default="",
        help="Only scan outline chapters matching this comma-separated "
        "title/slug/substring filter.",
    )
    overlaps.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Only scan the first N pages (0 = all). For quick iteration.",
    )
    overlaps.add_argument(
        "--json",
        dest="json_out",
        type=str,
        default="",
        help="Write findings as JSON to this path.",
    )
    overlaps.add_argument(
        "--csv",
        action="store_true",
        help="Emit one CSV row per finding: chapter,sheet,label,issue,side,"
        "detail,source_file,source_line,section,snippet,"
        "layout_strategy,suggested_fix.",
    )
    overlaps.add_argument(
        "--strict",
        action="store_true",
        help="Also exit non-zero on overflow findings, not just overlaps. "
        "Default treats overflow as reported-but-non-blocking (the "
        "known residuals are in-callout figures).",
    )

    release = sub.add_parser(
        "release",
        help="Gate a release PDF on unsafe rendered layout geometry.",
        description=(
            "Scan every rendered page and fail on main-body text outside "
            "the text frame or content beyond the physical trim edge. "
            "Margin-column overflow and overlap candidates remain visible "
            "as advisory findings because diagrams, captions, margin notes, "
            "and part openers may intentionally share rendered boxes."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    release.add_argument("pdf", help="Path to the release PDF to scan.")
    release.add_argument(
        "--chapter",
        type=str,
        default="",
        help="Only scan outline chapters matching this comma-separated filter.",
    )
    release.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Only scan the first N pages (0 = all).",
    )
    release.add_argument(
        "--csv",
        action="store_true",
        help="Emit machine-readable findings using the margin geometry schema.",
    )

    tables = sub.add_parser(
        "tables",
        help="Render a table-only PDF audit for a volume or chapter.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    add_volume_flags(
        tables,
        book_dir=book_dir,
        mutually_exclusive=True,
        required=True,
        help_template="Audit {label} tables.",
    )
    tables.add_argument(
        "--chapter",
        type=str,
        default="",
        help="Only include these comma-separated chapter stems/slugs.",
    )
    tables.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Only include the first N extracted tables (0 = all).",
    )
    tables.add_argument(
        "--min-width",
        type=float,
        default=0.68,
        help="Advisory warning threshold for rendered table width as a "
        "fraction of the main text block (default 0.68).",
    )
    tables.add_argument(
        "--fail-under",
        type=float,
        default=0.0,
        help="Exit non-zero when any measured table renders below this "
        "width fraction. Default 0 keeps the audit advisory.",
    )
    tables.add_argument(
        "--no-render",
        action="store_true",
        help="Extract tables and write tables.qmd/json/csv without running Quarto.",
    )
    tables.add_argument(
        "--no-contact-sheets",
        action="store_true",
        help="Skip PNG contact sheet generation after rendering.",
    )
    tables.add_argument(
        "--contact-cols",
        type=int,
        default=3,
        help="Contact-sheet thumbnail columns (default 3).",
    )
    tables.add_argument(
        "--contact-rows",
        type=int,
        default=4,
        help="Contact-sheet thumbnail rows (default 4).",
    )
    tables.add_argument(
        "--dpi",
        type=int,
        default=110,
        help="PDF rasterization DPI for contact sheets (default 110).",
    )

    purpose = sub.add_parser(
        "purpose",
        help="Check that each chapter's Purpose fits on its opener page "
        "(no overflow onto the next page).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    purpose.add_argument("pdf", help="Path to the built volume PDF to scan.")
    add_volume_flags(
        purpose,
        book_dir=book_dir,
        mutually_exclusive=True,
        required=True,
        help_template="Check {label}.",
    )
    purpose.add_argument(
        "--chapter",
        help="Check only this configured chapter (filename or fuzzy title); "
        "required for a selective proof.",
    )
    return parser
