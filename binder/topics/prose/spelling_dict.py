"""Words that have two spellings or a canonical technical capitalization use the book's choice.

Bad: ``a tradeoff on a data set in pytorch``

Good: ``a trade-off on a dataset in PyTorch``

``rules/mitpress_terms.yaml`` lists spelling compounds and ``rules/terms.yaml``
lists canonical proper-noun capitalizations. ``binder format mitpress-terms``
auto-fixes unambiguous prose spellings.
"""

from __future__ import annotations

from typing import Iterator

from binder.topics.check import Check, Finding, Page
from binder.topics.prose.format import TECH_TERMS_FILE, TERMS_FILE, iter_term_issues


def find(page: Page) -> Iterator[Finding]:
    """Report each word that does not use the book's spelling or canonical casing."""
    for index, line, start, end, right, auto_fixable in iter_term_issues(
        page.lines, include_variants=True, include_attributes=True
    ):
        wrong = line[start:end]
        guidance = (
            "Auto-fix with './binder/binder format mitpress-terms'."
            if auto_fixable
            else "Edit manually (context-dependent variant or caption/title attribute)."
        )
        yield Finding(
            index + 1,
            "mitpress_spelling",
            f"Canonical spelling (§10.7): '{wrong}' → '{right}'. {guidance}",
            context=line[max(0, start - 20) : end + 12].strip(),
            suggestion=f"{wrong} → {right}",
        )


CHECK = Check(
    group="prose",
    name="spelling-dict",
    report_name="spelling-dict",
    description="MIT Press canonical spellings & technical term casing (§10.7)",
    find=find,
    note="canonical spellings & technical terms (§10.7): trade-off, dataset, PyTorch, GELU, …",
    skip=("/glossary/",),  # glossary entries are lowercase by convention
    rule_file=(TERMS_FILE, TECH_TERMS_FILE),
)
