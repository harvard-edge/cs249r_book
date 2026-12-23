"""The choices of a self-check question are lettered in order and do not mix number sources.

When a question uses a computed value, a typed number in a choice goes stale as soon as
the computed one changes. Markdown silently renumbers a skipped letter.

Bad:

    a. `{python} Transfer.duration_str`
    c. 12 hours

Good:

    a. `{python} Transfer.duration_str`
    b. `{python} Transfer.wrong_duration_str`

A question with no computed value may type its numbers. ``binder/docs/LEGO_CELLS.md``
explains how to write questions.
"""

from __future__ import annotations

import re
from string import ascii_lowercase
from typing import Iterator

from binder.topics.check import Check, Finding, Page

_QUESTION = re.compile(r'^::: \{\.quiz [^\n]*type="mcq"[^\n]*\}\n(.*?)^:::\n:::$', re.M | re.S)
_CHOICE = re.compile(r"^([a-z])\. (.*)$", re.M)
_COMPUTED = re.compile(r"`\{python\}[^`]*`")
# A digit that opens a word is a quantity (12, $10^{-3}$, 1.6x). One inside a word is part
# of a name (FP16, GPT-2).
_QUANTITY = re.compile(r"(?<![\w.,-])(?<!_\{)\d[\d,.]*|(?<!\w)(?:-|\.|x)\d")


def find(page: Page) -> Iterator[Finding]:
    """Report choices out of order, and typed numbers in a question that computes one."""
    for question in _QUESTION.finditer(page.text):
        prompt = question[1].split("\n::: {.answer}", 1)[0]
        choices = list(_CHOICE.finditer(prompt))
        first_line = page.text.count("\n", 0, question.start(1)) + 1
        letters = "".join(choice[1] for choice in choices)
        if not ascii_lowercase.startswith(letters):
            yield Finding(
                line=first_line,
                code="quiz_choice_letters",
                message=f"self-check choices are lettered {', '.join(letters)}",
                context=prompt[:120],
                suggestion="letter the choices a, b, c, d in order",
            )
        if not _COMPUTED.search(question[1]):
            continue
        for choice in choices:
            if _QUANTITY.search(_COMPUTED.sub("", choice[2])):
                yield Finding(
                    line=first_line + prompt.count("\n", 0, choice.start()),
                    code="quiz_choice_literal",
                    message="typed number in the choices of a question that uses a computed value",
                    context=choice[0][:120],
                    suggestion="compute the number in the question's LEGO cell",
                )


CHECK = Check(
    group="code",
    name="quiz-choices",
    report_name="quiz-choices",
    description="Self-check choices: letters in order, no typed number beside a computed one",
    find=find,
    note="self-check choices are in order and take their numbers from the cell",
)
