#!/usr/bin/env python3
"""Regenerate books/config/binder/baselines/captions_baseline.json.

Snapshots the current per-file counts of captionless-float violations
flagged by the `tables.caption-required`, `figures.label-required`, and
`listings.caption-required` scopes. New violations beyond the per-file
budget will fail the corresponding `book-check-*` pre-commit hook;
shrinking a count is always safe.

Run from the repo root:
    python3 binder/tools/scripts/maintenance/regen_captions_baseline.py
    python3 binder/tools/scripts/maintenance/regen_captions_baseline.py --dry-run
"""
import argparse
import datetime as _dt
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Optional, Sequence

REPO_ROOT = Path(__file__).resolve().parents[4]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from binder.cli.commands.validate import ValidateCommand  # noqa: E402
from binder.cli.core.captions import CAPTIONS_BASELINE_PATH  # noqa: E402


class _Config:
    """Minimal stand-in for the binder config manager; provides only ``book_dir``."""

    book_dir = REPO_ROOT / "books"


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="regen_captions_baseline.py",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Compute and print per-scope counts without writing captions_baseline.json.",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Rerun the three caption scopes with the baseline disabled and write ``CAPTIONS_BASELINE_PATH``.

    With ``--dry-run``, prints per-scope totals without touching disk.
    With ``--help``/``-h``, prints usage and exits 0 without scanning or writing.
    """
    args = _build_parser().parse_args(argv)

    vc = ValidateCommand(config_manager=_Config(), chapter_discovery=None)
    vc.use_captions_baseline = False
    root = _Config.book_dir

    counts = {}
    for code, group, scope in [
        ("table_caption_required", "tables", "caption-required"),
        ("figure_label_required", "figures", "label-required"),
        ("listing_caption_required", "listings", "caption-required"),
    ]:
        [result] = vc._run_group(group, scope, root, argparse.Namespace())
        per_file = Counter(issue.file for issue in result.issues)
        counts[code] = dict(sorted(per_file.items()))
        print(
            f"  {code}: "
            f"{sum(per_file.values())} violations across "
            f"{len(per_file)} files"
        )

    if args.dry_run:
        print(
            f"Dry run: would write {CAPTIONS_BASELINE_PATH.relative_to(REPO_ROOT)} "
            "(no files modified)"
        )
        return 0

    baseline = {
        "description": (
            "Per-file allow-list of pre-existing captionless-float "
            "violations grandfathered at baseline time. New violations "
            "beyond these counts block the commit. Regenerate via "
            "binder/tools/scripts/maintenance/regen_captions_baseline.py."
        ),
        "generated": _dt.date.today().isoformat(),
        "counts": counts,
    }
    CAPTIONS_BASELINE_PATH.parent.mkdir(parents=True, exist_ok=True)
    CAPTIONS_BASELINE_PATH.write_text(
        json.dumps(baseline, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Wrote {CAPTIONS_BASELINE_PATH.relative_to(REPO_ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
