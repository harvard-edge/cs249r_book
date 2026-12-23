#!/usr/bin/env python3
"""Report on ``.bib`` files, tidy them, and rebuild the baselines of the ``bib`` checks.

The rules are in ``binder/topics/bib/schema.py``. Use ``./binder/binder check bib`` to
check a file. This tool does what a check must not do, which is write:

    python3 binder/tools/scripts/maintenance/bib_lint.py --all --report          print every problem
    python3 binder/tools/scripts/maintenance/bib_lint.py --all --baseline        accept today's errors
    python3 binder/tools/scripts/maintenance/bib_lint.py --all --style-baseline  accept today's warnings
    python3 binder/tools/scripts/maintenance/bib_lint.py <file.bib> --fix        rewrite field layout
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

if __package__ in (None, ""):
    _repo_root = str(Path(__file__).resolve().parents[4])
    if _repo_root not in sys.path:
        sys.path.insert(0, _repo_root)

from binder.cli.core.bib_parser import format_entry, parse_bib
from binder.cli.core.project_config import resolve_baseline_path, resolve_bib_path
from binder.topics.bib.schema import Violation, validate_entry

# ─── Allow-list for pre-existing issues ──────────────────────────────────────

# Location of the baseline files that grandfather known pre-existing
# violations. The pre-commit hook checks new violations against this
# baseline -- violations in the baseline are allowed; anything else
# blocks the commit. The baseline is regenerated via --baseline /
# --style-baseline mode and committed to the repo so it's auditable.

REPO_ROOT = Path(__file__).resolve().parents[4]
ALLOW_LIST_PATH = resolve_baseline_path(REPO_ROOT, "bib_lint_baseline.json")
STYLE_ALLOW_LIST_PATH = resolve_baseline_path(REPO_ROOT, "bib_lint_style_baseline.json")
STYLE_BASELINE_SEVERITIES = {"warning", "info"}


def baseline_file_key(path: str | Path, repo_root: Path | None = None) -> str:
    """Return the stable repo-relative path stored in bib lint baselines."""
    p = Path(path)
    root = (repo_root or REPO_ROOT).resolve()
    if p.is_absolute():
        try:
            return p.resolve().relative_to(root).as_posix()
        except ValueError:
            return p.as_posix()
    return p.as_posix()


def _master_bib_rel(repo_root: Path | None = None) -> str:
    root = (repo_root or REPO_ROOT).resolve()
    return baseline_file_key(resolve_bib_path("master", root), root)


def load_baseline() -> set[tuple[str, str, str]]:
    """Load the baseline allow-list as a set of (file, key, rule) tuples."""
    if not ALLOW_LIST_PATH.exists():
        return set()
    data = json.loads(ALLOW_LIST_PATH.read_text())
    master_rel = _master_bib_rel()
    base = set()
    for e in data.get("allowed", []):
        f = e["file"]
        base.add((f, e["key"], e["rule"]))
        if f == "books/references.bib":
            base.add((master_rel, e["key"], e["rule"]))
        elif f == master_rel:
            base.add(("books/references.bib", e["key"], e["rule"]))
    return base


def load_style_baseline() -> set[tuple[str, str, str]]:
    """Load the warning/info allow-list as (file, key, rule) tuples."""
    if not STYLE_ALLOW_LIST_PATH.exists():
        return set()
    data = json.loads(STYLE_ALLOW_LIST_PATH.read_text())
    master_rel = _master_bib_rel()
    base = set()
    for e in data.get("allowed", []):
        f = e["file"]
        base.add((f, e["key"], e["rule"]))
        if f == "books/references.bib":
            base.add((master_rel, e["key"], e["rule"]))
        elif f == master_rel:
            base.add(("books/references.bib", e["key"], e["rule"]))
    return base


def save_baseline(violations: list[tuple[str, Violation]]) -> None:
    """Write the baseline allow-list from a list of (file, violation) pairs."""
    entries = sorted(
        [
            {"file": fp, "key": v.entry_key, "rule": v.rule,
             "message": v.message}
            for fp, v in violations
            if v.severity == "error"
        ],
        key=lambda e: (e["file"], e["key"], e["rule"]),
    )
    ALLOW_LIST_PATH.parent.mkdir(parents=True, exist_ok=True)
    ALLOW_LIST_PATH.write_text(
        json.dumps(
            {
                "description": (
                    "bib_lint allow-list: pre-existing violations grandfathered "
                    "at the time of the baseline. New violations NOT in this file "
                    "will block commits (`./binder/binder check bib --scope hygiene`). "
                    "Regenerate via: python3 binder/tools/scripts/maintenance/bib_lint.py --all --baseline"
                ),
                "generated": "2026-04-08",
                "allowed": entries,
            },
            indent=2,
        )
        + "\n"
    )


def save_style_baseline(violations: list[tuple[str, Violation]]) -> None:
    """Write the baseline allow-list for known warning/info metadata debt."""
    entries = sorted(
        [
            {
                "file": fp,
                "key": v.entry_key,
                "rule": v.rule,
                "severity": v.severity,
                "message": v.message,
            }
            for fp, v in violations
            if v.severity in STYLE_BASELINE_SEVERITIES
        ],
        key=lambda e: (e["file"], e["key"], e["rule"]),
    )
    STYLE_ALLOW_LIST_PATH.parent.mkdir(parents=True, exist_ok=True)
    STYLE_ALLOW_LIST_PATH.write_text(
        json.dumps(
            {
                "description": (
                    "bib_lint style allow-list: pre-existing warning/info "
                    "metadata debt grandfathered when the Binder bib style "
                    "ratchet was enabled. New warning/info issues NOT in this "
                    "file will block `./binder/binder check bib --scope style` with "
                    "actionable suggestions. Regenerate only after reviewing or "
                    "accepting current debt via: "
                    "python3 binder/tools/scripts/maintenance/bib_lint.py --all --style-baseline"
                ),
                "generated": "2026-06-14",
                "allowed": entries,
            },
            indent=2,
        )
        + "\n"
    )


# ─── Formatter (auto-fix) ────────────────────────────────────────────────────
# `format_entry` is imported and re-exported from `binder.cli.core.bib_parser` above.


def format_file(text: str) -> tuple[str, list[Violation]]:
    """Parse, validate, and re-emit a whole .bib file.

    Returns (formatted_text, violations). Violations are reported
    against the PRE-format file so line numbers match the source.
    """
    entries, preamble_chunks = parse_bib(text)
    all_violations: list[Violation] = []
    for e in entries:
        all_violations.extend(validate_entry(e))

    # Re-emit: preserve any leading preamble, then entries with blank
    # lines between them. We emit in original order.
    out_parts: list[str] = []
    if preamble_chunks and preamble_chunks[0].strip():
        out_parts.append(preamble_chunks[0].rstrip() + "\n\n")
    for e in entries:
        out_parts.append(format_entry(e))
        out_parts.append("\n\n")
    # Strip trailing double blank
    result = "".join(out_parts).rstrip() + "\n"
    return result, all_violations


# ─── CLI ─────────────────────────────────────────────────────────────────────

def report_violations(path: Path, violations: list[Violation]) -> None:
    """Print violations grouped by severity."""
    if not violations:
        print(f"  {path}: OK")
        return
    errs = [v for v in violations if v.severity == "error"]
    warns = [v for v in violations if v.severity == "warning"]
    infos = [v for v in violations if v.severity == "info"]
    print(f"  {path}: {len(errs)} errors, {len(warns)} warnings, {len(infos)} info")
    for v in errs:
        print(f"    ERROR {v.entry_key}:{v.entry_line} [{v.rule}] {v.message}")
    for v in warns:
        print(f"    WARN  {v.entry_key}:{v.entry_line} [{v.rule}] {v.message}")
    for v in infos[:10]:  # cap info to avoid flooding
        print(f"    INFO  {v.entry_key}:{v.entry_line} [{v.rule}] {v.message}")
    if len(infos) > 10:
        print(f"    ... and {len(infos) - 10} more info items")


def find_all_bib_files() -> list[Path]:
    """Walk the repo and return all tracked .bib files, deduplicated by real path."""
    import subprocess
    out = subprocess.check_output(
        ["git", "ls-files", "*.bib"], cwd=Path.cwd()
    ).decode()
    seen: set[Path] = set()
    result: list[Path] = []
    for p in out.splitlines():
        p_str = p.strip()
        if not p_str:
            continue
        path = Path(p_str)
        try:
            real = path.resolve()
        except Exception:
            real = path
        if real not in seen:
            seen.add(real)
            result.append(path)
    return result


def main() -> int:
    """Command-line entry point for linting, fixing, and baselining .bib files.

    Targets are the positional files, or every git-tracked ``.bib`` with
    ``--all``; with neither, help is printed and 2 is returned. ``--fix``
    rewrites non-canonical files in place. ``--baseline`` and
    ``--style-baseline`` write their allow-list files and return 0.
    ``--check`` reports only errors absent from the baseline allow-list and
    returns 1 if any remain. The default report mode prints every violation
    and returns 0.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", nargs="*", help=".bib files to process")
    parser.add_argument("--all", action="store_true",
                        help="process all tracked .bib files in the repo")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true",
                      help="validate only; exit 1 on any NEW error "
                      "(errors in the baseline allow-list are grandfathered)")
    mode.add_argument("--fix", action="store_true",
                      help="rewrite files in canonical form")
    mode.add_argument("--report", action="store_true",
                      help="print detailed violation report (default)")
    mode.add_argument("--baseline", action="store_true",
                      help="regenerate the baseline allow-list from "
                      "current violations; grandfathers all current errors")
    mode.add_argument("--style-baseline", action="store_true",
                      help="regenerate the style allow-list from current "
                      "warning/info violations")
    args = parser.parse_args()

    if args.all:
        targets = find_all_bib_files()
    else:
        targets = [Path(f) for f in args.files]

    if not targets:
        parser.print_help()
        return 2

    mode_str = (
        "check" if args.check else
        "fix" if args.fix else
        "style-baseline" if args.style_baseline else
        "baseline" if args.baseline else
        "report"
    )
    print(f"bib_lint: {mode_str} mode, {len(targets)} file(s)")

    total_errors = 0
    total_new_errors = 0  # errors NOT in baseline
    total_warnings = 0
    total_fixed = 0
    all_violations_for_baseline: list[tuple[str, Violation]] = []
    all_violations_for_style_baseline: list[tuple[str, Violation]] = []
    baseline = load_baseline()

    for path in targets:
        if not path.exists():
            print(f"  {path}: MISSING")
            total_errors += 1
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except Exception as exc:
            print(f"  {path}: READ ERROR {exc}")
            total_errors += 1
            continue

        try:
            entries, _ = parse_bib(text)
        except ValueError as exc:
            print(f"  {path}: PARSE ERROR {exc}")
            total_errors += 1
            continue

        violations: list[Violation] = []
        for e in entries:
            violations.extend(validate_entry(e))

        errs = [v for v in violations if v.severity == "error"]
        warns = [v for v in violations if v.severity == "warning"]
        total_errors += len(errs)
        total_warnings += len(warns)

        # For --baseline mode, collect all violations keyed by file
        fp_str = baseline_file_key(path)
        if args.baseline:
            for v in violations:
                all_violations_for_baseline.append((fp_str, v))
        if args.style_baseline:
            for v in violations:
                all_violations_for_style_baseline.append((fp_str, v))

        # For --check mode, filter out baseline-allowed violations
        new_errs = errs
        if args.check:
            new_errs = [
                v for v in errs
                if (fp_str, v.entry_key, v.rule) not in baseline
            ]
            total_new_errors += len(new_errs)

        if args.fix:
            new_text, _ = format_file(text)
            if new_text != text:
                path.write_text(new_text, encoding="utf-8")
                total_fixed += 1
                print(f"  {path}: FIXED ({len(entries)} entries)")
            else:
                print(f"  {path}: already canonical ({len(entries)} entries)")
        elif args.check:
            if new_errs:
                report_violations(path, new_errs)
        elif args.baseline:
            pass  # handled after loop
        elif args.style_baseline:
            pass  # handled after loop
        else:
            report_violations(path, violations)

    if args.baseline:
        save_baseline(all_violations_for_baseline)
        n_err = sum(
            1 for _, v in all_violations_for_baseline
            if v.severity == "error"
        )
        print(
            f"\nBaseline written to {ALLOW_LIST_PATH.name}: "
            f"{n_err} errors grandfathered"
        )
        return 0

    if args.style_baseline:
        save_style_baseline(all_violations_for_style_baseline)
        n_style = sum(
            1 for _, v in all_violations_for_style_baseline
            if v.severity in STYLE_BASELINE_SEVERITIES
        )
        print(
            f"\nStyle baseline written to {STYLE_ALLOW_LIST_PATH.name}: "
            f"{n_style} warning/info violations grandfathered"
        )
        return 0

    if args.check:
        grandfathered = total_errors - total_new_errors
        print(
            f"\nTotal: {total_new_errors} NEW errors ({grandfathered} grandfathered), "
            f"{total_warnings} warnings"
        )
        if total_new_errors > 0:
            return 1
        return 0

    print(f"\nTotal: {total_errors} errors, {total_warnings} warnings, {total_fixed} fixed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
