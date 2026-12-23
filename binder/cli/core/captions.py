"""The caption baseline: older captionless tables, figures, and listings that are forgiven.

``captions_baseline.json`` records how many violations each file had when a
caption rule was introduced. A file may keep or reduce that number, and any
violation beyond it fails. Regenerate the file with
``binder/tools/scripts/maintenance/regen_captions_baseline.py``.
"""

from __future__ import annotations

import json
from collections import Counter

from binder.cli.core.project_config import default_repo_root, resolve_baseline_path
from binder.cli.core.validation_types import ValidationIssue

CAPTIONS_BASELINE_PATH = resolve_baseline_path(default_repo_root(), "captions_baseline.json")

# "/_shared/" holds front-matter partials that more than one volume includes, so
# they get the same exemption as the front matter they appear in.
UNCAPTIONED_PAGES = ("/frontmatter/", "/backmatter/", "/_shared/")


def load_baseline() -> dict[str, dict[str, int]]:
    """Return ``{rule: {file: allowed violations}}``, empty if the file is absent or invalid."""
    try:
        return json.loads(CAPTIONS_BASELINE_PATH.read_text(encoding="utf-8")).get("counts", {})
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


def within_baseline(issues: list[ValidationIssue], rule: str) -> list[ValidationIssue]:
    """Drop each file's first N issues, where N is the number ``rule`` forgives there."""
    allowed = load_baseline().get(rule, {})
    seen: Counter[str] = Counter()
    kept = []
    for issue in issues:
        seen[issue.file] += 1
        if seen[issue.file] > allowed.get(issue.file, 0):
            kept.append(issue)
    return kept
