"""Run checks from ``binder/topics`` as audit scan categories."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import audit._project_config  # noqa: F401  (puts the repository root on sys.path)
from audit.ledger import Issue, make_issue_id
from binder.topics.check import Check, Page
from binder.topics.index import forbidden_contexts
from binder.topics.notation import consistency
from binder.topics.prose import (
    abbreviation_first_use,
    alt_text_style,
    compound_prefix,
    concept_caps,
    latin_abbrevs,
)


@dataclass(frozen=True)
class TopicCategory:
    """A topic check, with the ``check()`` function that the scan calls."""

    topic_check: Check

    def check(
        self, file_path: Path, text: str, scope: str, start_counter: int = 0
    ) -> tuple[list[Issue], int]:
        """Return the page's findings as audit issues, and the next issue number."""
        check = self.topic_check
        if not check.applies_to(str(file_path)):
            return [], start_counter
        issues = [
            Issue(
                id=make_issue_id(scope, found.code, number),
                category=found.code,
                rule=f"binder check {check.group} --scope {check.name}",
                rule_text=check.description,
                file=str(file_path),
                line=found.line,
                col=0,
                before=found.context,
                suggested_after=found.suggestion,
                auto_fixable=bool(found.suggestion) and found.severity == "error",
                needs_review=found.severity == "warning",
                reason=found.message,
            )
            for number, found in enumerate(check.find(Page(str(file_path), text)), start_counter)
        ]
        return issues, start_counter + len(issues)


TOPIC_CATEGORIES = {
    "alt-text-style": TopicCategory(alt_text_style.CHECK),
    "compound-prefix-closeup": TopicCategory(compound_prefix.CHECK),
    "concept-term-capitalization": TopicCategory(concept_caps.CHECK),
    "abbreviation-first-use": TopicCategory(abbreviation_first_use.CHECK),
    "latin-running-text": TopicCategory(latin_abbrevs.CHECK),
    "notation-consistency": TopicCategory(consistency.CHECK),
    "index-placement": TopicCategory(forbidden_contexts.CHECK),
}
