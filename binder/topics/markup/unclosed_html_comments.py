"""Every ``<!--`` has its ``-->``.

Bad: ``<!-- TODO: check this number``. The rest of the chapter disappears.
"""

from __future__ import annotations

from typing import Iterator

from binder.topics.check import Check, Finding, Page


def find(page: Page) -> Iterator[Finding]:
    """Report the comment that never closes, if there is one."""
    text, end = page.text, 0
    while (start := text.find("<!--", end)) != -1:
        close = text.find("-->", start + 4)
        if close == -1:
            number = text.count("\n", 0, start) + 1
            yield Finding(
                number,
                "unclosed_html_comment",
                f"Unclosed '<!--' HTML comment starting on line {number} -- add '-->' to close "
                "comment and prevent text from being swallowed",
                context=text.split("\n")[number - 1].strip()[:100],
            )
            return
        end = close + 3


CHECK = Check(
    group="markup",
    name="unclosed-html-comments",
    report_name="unclosed-html-comments",
    description="Flag unclosed <!-- HTML comment tags",
    find=find,
    note="unclosed <!-- HTML comment tags that silently swallow prose",
)
