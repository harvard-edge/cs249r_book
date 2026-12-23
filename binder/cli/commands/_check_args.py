"""The options of ``binder check``."""

from __future__ import annotations

import argparse
from typing import Iterable


def check_parser(groups: Iterable[str]) -> argparse.ArgumentParser:
    """Return the parser for ``binder check``, whose first argument is one of the groups.

    A check reads its own options in its ``with_options`` function.
    """
    parser = argparse.ArgumentParser(
        prog="binder check",
        description="Run quality checks on book content",
        add_help=True,
    )
    parser.add_argument(
        "subcommand",
        nargs="?",
        choices=[*groups, "all", "pre-commit"],
        help="Check group to run; use `binder check` to see the live catalogue",
    )
    parser.add_argument(
        "files",
        nargs="*",
        help="Optional file(s) or directories to check; used by pre-commit",
    )
    parser.add_argument(
        "--scope",
        action="append",
        default=None,
        help="Narrow to specific check(s) within a group (repeatable)",
    )
    parser.add_argument(
        "--group",
        action="append",
        default=None,
        help="pre-commit: restrict execution to specific check group(s) (repeatable)",
    )
    parser.add_argument(
        "--all-files",
        action="store_true",
        default=False,
        help="pre-commit: force full-corpus scan across all consolidated scopes",
    )
    parser.add_argument(
        "--all-scopes",
        action="store_true",
        default=False,
        help="Include scopes marked default=False (heavy / not-yet-clean / opt-in). "
        "Without this flag, `binder check <group>` runs only the curated set.",
    )
    parser.add_argument(
        "--timing",
        action="store_true",
        default=False,
        help="Print a per-scope timing table sorted slowest-first even when all checks pass",
    )
    parser.add_argument("--path", default=None, help="File or directory path to check")
    parser.add_argument("--vol1", action="store_true", help="Scope to Volume I")
    parser.add_argument("--vol2", action="store_true", help="Scope to Volume II")
    parser.add_argument("--vol3", action="store_true", help="Scope to Volume III")
    parser.add_argument("--vol4", action="store_true", help="Scope to Volume IV")
    parser.add_argument("--json", action="store_true", help="Emit machine-readable JSON output")
    parser.add_argument(
        "--plain",
        action="store_true",
        help="Emit unstyled, machine-parseable single-line diagnostics",
    )
    parser.add_argument(
        "--verbose",
        "-v",
        action="store_true",
        default=True,
        help="Show context for each issue (default)",
    )
    parser.add_argument(
        "--quiet", "-q", action="store_true", dest="quiet", help="Suppress verbose output"
    )
    parser.add_argument(
        "--citations-in-code", action="store_true", help="refs: check citations in code fences"
    )
    parser.add_argument(
        "--citations-in-raw", action="store_true", help="refs: check citations in raw blocks"
    )
    # Default OFF: the inline scope ships in the curated set without
    # pattern checks (matches pre-2026-05 hook behavior; the pattern
    # corpus has known noise that needs cleanup before flipping default).
    parser.add_argument(
        "--check-patterns",
        action="store_true",
        default=False,
        help="refs --scope inline: include pattern hazard checks (opt-in; noisy on dev)",
    )
    parser.add_argument(
        "--no-check-patterns",
        action="store_false",
        dest="check_patterns",
        help="refs --scope inline: skip pattern hazard checks (default)",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        default=False,
        help="code --scope lego-prose-literals: also flag every quantity in a callout that displays a computed value",
    )
    parser.add_argument(
        "--include-lightbox",
        action="store_true",
        default=False,
        help="math --scope attr-leaks: also surface fig-cap/tbl-cap math that leaks into HTML lightbox tooltips (warning, opt-in; ~70 pre-existing instances on dev)",
    )
    parser.add_argument("--figures", action="store_true", help="labels: filter to figures")
    parser.add_argument("--tables", action="store_true", help="labels: filter to tables")
    parser.add_argument("--sections", action="store_true", help="labels: filter to sections")
    parser.add_argument("--equations", action="store_true", help="labels: filter to equations")
    parser.add_argument("--listings", action="store_true", help="labels: filter to listings")
    parser.add_argument("--all-types", action="store_true", help="labels: all label types")
    parser.add_argument(
        "-f",
        "--file",
        dest="refs_file",
        action="append",
        metavar="BIB",
        help="references: .bib file(s) to check",
    )
    parser.add_argument(
        "-o",
        "--output",
        dest="refs_output",
        metavar="FILE",
        help="references: write report to FILE",
    )
    parser.add_argument(
        "--limit",
        type=int,
        dest="refs_limit",
        metavar="N",
        help="references: check only first N refs (quick test)",
    )
    parser.add_argument(
        "--skip-verified",
        dest="refs_skip_verified",
        action="store_true",
        help="references: skip refs already verified in cache",
    )
    parser.add_argument(
        "--thorough",
        dest="refs_thorough",
        action="store_true",
        help="references: revalidate all refs (ignore cache)",
    )
    parser.add_argument(
        "--refs-cache",
        dest="refs_cache",
        metavar="FILE",
        help="references: cache file (default: .references_verified.json in repo root)",
    )
    parser.add_argument(
        "--only-from-report",
        dest="refs_only_from_report",
        metavar="FILE",
        help="references: validate only keys that had issues in this report file",
    )
    parser.add_argument(
        "--only-keys",
        dest="refs_only_keys_file",
        metavar="FILE",
        help="references: validate only keys listed in FILE (one key per line)",
    )
    # epub --scope hygiene: auto-repair source files in-place.
    parser.add_argument(
        "--fix",
        action="store_true",
        help="epub --scope hygiene: auto-repair SVG / BibTeX source invariants in place",
    )
    parser.add_argument(
        "--log",
        dest="pdf_log",
        type=str,
        default=None,
        help="pdf --scope verify: optional Quarto render log to scan for crossref warnings",
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        default=False,
        help="bib --scope verify: skip live network calls (ledger-only check)",
    )
    return parser
