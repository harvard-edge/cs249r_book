"""Run Binder's ``index:forbidden-contexts`` check as an audit scan category.

The rule lives in ``binder/topics/index/forbidden_contexts.py``. There is no
suggested fix, because moving an entry needs someone to read the paragraph.
"""

from __future__ import annotations

from pathlib import Path

import audit._project_config  # noqa: F401  (puts the repository root on sys.path)
from audit.ledger import Issue, make_issue_id
from binder.topics.check import Page
from binder.topics.index import forbidden_contexts

CATEGORY = "index-placement"
RULE = "Book style §7 / index placement"
RULE_TEXT = "\\index{} must be placed in body prose only (not in code, math, or attribute strings)"


def check(
    file_path: Path, text: str, scope: str, start_counter: int = 0
) -> tuple[list[Issue], int]:
    """Return the page's findings as audit issues, and the next issue number."""
    issues = [
        Issue(
            id=make_issue_id(scope, CATEGORY, number),
            category=CATEGORY,
            rule=RULE,
            rule_text=RULE_TEXT,
            file=str(file_path),
            line=found.line,
            col=0,
            before=found.context,
            suggested_after="",
            auto_fixable=False,
            needs_review=False,
            reason=found.message,
        )
        for number, found in enumerate(
            forbidden_contexts.find(Page(str(file_path), text)), start_counter
        )
    ]
    return issues, start_counter + len(issues)
