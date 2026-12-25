"""Alt text writes concept terms in lowercase, as the body does.

Bad:  ``fig-alt="Diagram of the Memory Wall."``
Good: ``fig-alt="Diagram of the memory wall."``

The terms are those of ``concept-caps``. A term that starts the alt text keeps its
capital, and so do named works such as "Iron Law of Processor Performance".
"""

from __future__ import annotations

import re
from typing import Iterator

from binder.cli.core.protected_contexts import LineWalker
from binder.topics.check import Check, Finding, Page
from binder.topics.prose.concept_caps import TERMS_FILE, concept_terms, is_named_work

_ALT_TEXT = re.compile(r'fig-alt="((?:[^"\\]|\\.)*?)"')


def find(page: Page) -> Iterator[Finding]:
    """Report each capitalized concept term inside alt text."""
    terms = concept_terms()
    for line, state, number in LineWalker(page.text):
        if (
            state.in_yaml
            or state.in_code_fence
            or state.in_display_math
            or state.in_html_style_block
            or state.in_html_comment
        ):
            continue
        for alt_text in _ALT_TEXT.findall(line):
            start = len(alt_text) - len(alt_text.lstrip())
            for term, replacement in terms.items():
                for match in re.finditer(re.escape(term), alt_text):
                    if match.start() == start or is_named_work(alt_text, term, match.end()):
                        continue
                    yield Finding(
                        line=number,
                        code="alt-text-style",
                        message=f"alt-text: {term} -> {replacement}",
                        context=line[:120],
                        suggestion=f"In fig-alt: replace {term!r} with {replacement!r}",
                    )


CHECK = Check(
    group="figures",
    name="alt-text-style",
    report_name="alt-text-style",
    description="Alt text writes concept terms in lowercase",
    find=find,
    note="alt text follows the concept-caps rule",
    rule_file=TERMS_FILE,
)
