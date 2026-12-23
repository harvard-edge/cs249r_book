"""Concept terms in alt text."""

import pytest

from binder.topics.check import Page
from binder.topics.prose import alt_text_style

# name: (alt text, the replacements it must report)
CASES = {
    "one term": ("Diagram of the Memory Wall.", ["Memory Wall -> memory wall"]),
    "two terms": (
        "The Iron Law and Memory Wall.",
        ["Iron Law -> iron law", "Memory Wall -> memory wall"],
    ),
    "first word": ("Memory Wall in the roofline model.", []),
    "lowercase": ("Diagram of the iron law.", []),
    "named work": ("Compared with the Iron Law of Processor Performance.", []),
}


@pytest.mark.parametrize("alt_text, expected", CASES.values(), ids=CASES)
def test_alt_text(alt_text, expected):
    page = Page("a.qmd", f'Text\n\n::: {{#fig-x fig-alt="{alt_text}"}}\n')
    found = list(alt_text_style.find(page))
    assert {finding.line for finding in found} <= {3}
    assert sorted(finding.message.removeprefix("alt-text: ") for finding in found) == expected


@pytest.mark.parametrize(
    "text",
    [
        "The Iron Law in body text.",  # concept-caps reads the body
        '::: {#fig-x fig-cap="**A Memory Wall**: Text."}',
        '```\n::: {#fig-x fig-alt="The Memory Wall."}\n```',
    ],
)
def test_other_text_is_not_read(text):
    assert list(alt_text_style.find(Page("a.qmd", text))) == []
