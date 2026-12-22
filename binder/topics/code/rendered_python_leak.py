"""The built site shows no literal ``{python}``.

One that survives is an inline reference that Quarto did not fill in. Code samples, which
are in ``<code>`` tags, may show it.
"""

from __future__ import annotations

import re
from typing import Iterator

from binder.topics.check import Check, Finding, Page

_CODE = re.compile(r"<code[^>]*>.*?\{python\}.*?</code>", re.DOTALL)


def _blank(match: re.Match) -> str:
    """Replace text with spaces, so that what follows keeps its position."""
    return re.sub(r"[^\n]", " ", match[0])


def find(page: Page) -> Iterator[Finding]:
    """Report ``{python}`` in the text of a built page."""
    text = _CODE.sub(_blank, page.text)
    for match in re.finditer(r"\{python\}", text):
        around = text[max(0, match.start() - 40) : match.end() + 40]
        yield Finding(
            line=text.count("\n", 0, match.start()) + 1,
            code="rendered_python_leak",
            message="Literal {python} in the built page: Quarto did not fill in the reference",
            context=around.replace("\n", " ").strip()[:120],
        )


CHECK = Check(
    group="code",
    name="rendered-python-leak",
    report_name="rendered-python-leak",
    description="Literal {python} leak scan",
    find=find,
    note="literal {python} leaked into rendered HTML",
    suffix=".html",
    default=False,
)
