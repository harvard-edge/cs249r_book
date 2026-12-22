"""Where math is found on a page, and which symbols a page declares."""

import time

import pytest

from binder.topics.check import Page
from binder.topics.notation import markdown
from binder.topics.notation.markdown import cell_math, chapter_math, pseudocode_math, quiz_math

# name: (reader, text, the math it must find)
CASES = {
    "body": (chapter_math, "Cost \\$5 and $N$ here.\n", ["N"]),
    "display": (chapter_math, "$$\\beta$$\n\n$$\nx\n$$\n", ["\\beta", "\nx\n"]),
    "code": (chapter_math, "```{python}\nx = '$y$'\n```\n\n`$z$` <!-- $w$ -->\n", []),
    "prices": (chapter_math, "from $5 to $10 dollars", []),
    "spaces": (chapter_math, "a $ b$ and $c $ d", []),
    "caption": (chapter_math, '::: {#fig-x fig-cap="Speed $v$."}\n:::\n', ["v"]),
    "caption with doubled backslash": (
        chapter_math, '::: {#fig-x fig-cap="Shift $\\\\Delta x$."}\n:::\n', ["\\Delta x"]),
    "front matter": (chapter_math, "---\ntitle: $x$\n---\n$y$\n", ["y"]),
    "raw string": (cell_math, 'x = fmt_math(r"\\alpha + N")\n', ["\\alpha + N"]),
    "f-string": (
        cell_math, 'x = fmt_math(f"2^{{-{a:.3f}}} \\\\cdot {b}")\n', ["2^{-1} \\cdot 1"]),
    "joined strings": (
        cell_math, 'x = fmt_display_math(\n    rf"v + {a}"\n    rf" = 1"\n)\n', ["v + 1 = 1"]),
    "escaped quotes": (cell_math, 'x = fmt_math("say \\"hi\\"")\n', ['say \\"hi\\"']),
    "no closing quote": (cell_math, 'x = fmt_math(r"x\\")\n', []),
    "pseudocode": (pseudocode_math, "```pseudocode\n\\Require $N$ workers\n```\n$M$\n", ["N"]),
    "quiz": (quiz_math, '{"q": [{"a": "Find $p$ when $N=4$"}]}', ["p", "N=4"]),
}


@pytest.mark.parametrize("read, text, expected", CASES.values(), ids=CASES)
def test_math_found(read, text, expected):
    assert [math.text for math in read(text)] == expected


def test_math_knows_its_place():
    [math] = chapter_math("# One\n\nSee $$x$$.\n")
    assert (math.line, math.column, math.display, math.section) == (3, 5, True, "# One")
    [math] = quiz_math('{"q": [{"a": "$p$"}]}')
    assert math.section == "q/0/a"


def test_an_unclosed_string_does_not_take_exponential_time():
    start = time.perf_counter()  # the old pattern needed several seconds (CodeQL py/redos)
    cell_math('fmt_math("' + "\\" * 32 + "x" * 50)
    assert time.perf_counter() - start < 1


def test_symbols_in_tables():
    page = Page(
        "notation.qmd",
        "| **Symbol** | Notes |\n|---|---|\n| $\\A$ | uses $\\B$ |\n\n"
        "| Name | Symbol |\n|---|---|\n| $\\C$ | $\\D$ |\n",
    )
    assert markdown.table_symbols(page) == {"A": 3, "D": 7}
    rest = markdown.without_symbol_columns(page).text
    assert "\\B" in rest and "\\C" in rest and "\\A" not in rest and "\\D" not in rest


def test_symbols_in_front_matter():
    page = Page("a.qmd", "---\ntitle: T\nnotation-local: [\\A, \\B]\n---\n$\\A$\n")
    assert markdown.local_symbols(page) == (3, {"A", "B"})
    assert markdown.without_front_matter(page) == [(5, "$\\A$")]
    assert markdown.local_symbols(Page("a.qmd", "Text\n")) == (1, set())
