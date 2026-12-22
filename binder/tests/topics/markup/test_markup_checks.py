"""Each markup check, on a page that breaks its rule and one that follows it."""

import pytest

from binder.cli.core.project_config import default_repo_root
from binder.topics import markup
from binder.topics.check import Page
from binder.topics.markup import callouts

CHECK_BY_NAME = {check.name: check for check in markup.CHECKS}
CHAPTER = "# Title {#sec-title}\n## Purpose {.unnumbered}\nWhy?\n## First\n"
STORY = '::: {{.callout-war-story #ws-a title="A"}}\n{}\n:::\n'


def callout(attributes, body="Text."):
    return f"::: {{{attributes}}}\n{body}\n:::\n"


# name: (check, page text, the (line, code) pairs it must report)
CASES = {
    # patterns
    "no opening backtick": ("patterns", "Runs {python} n` h.\n", [(1, "missing_opening_backtick")]),
    "dollar for backtick": (
        "patterns",
        "Runs ${python} n` h.\n",
        [(1, "missing_opening_backtick"), (1, "dollar_before_python")],
    ),
    "four asterisks": ("patterns", "A ****b.\n", [(1, "quad_asterisks")]),
    "note in a table": ("patterns", "| a[^fn-b] | c |\n", [(1, "footnote_in_table")]),
    "python in display math": ("patterns", "$$ x = `{python} n`\n", [(1, "double_dollar_python")]),
    "python in inline math": ("patterns", "$x = `{python} n`$\n", [(1, "python_in_dollar_math")]),
    "python in a grid table": (
        "patterns", "+--+--+\n| `{python} n` | a |\n", [(2, "grid_table_python")]),
    "letter x": ("patterns", "It is 5x faster.\n", [(1, "lowercase_x_multiplication")]),
    "price with a comma": ("patterns", "It costs $1,000 now.\n", [(1, "unescaped_currency")]),
    "price with cents": ("patterns", "It costs $4.00 now.\n", [(1, "unescaped_currency")]),
    "price in millions": ("patterns", "It costs $50 million.\n", [(1, "unescaped_currency")]),
    "good markup": (
        "patterns",
        "It costs \\$1,000 for `{python} n` h, 5$\\times$ faster, with 8x A100 at 0x6x.\n"
        "Math $1.5 \\times 2$ and $10^{`{python} n`}$.\n"
        "```\n5x faster\n```\n",
        [],
    ),
    # prose-leaks
    "tie": ("prose-leaks", "Has 5~GB.\n", [(1, "latex-tie")]),
    "glued times": ("prose-leaks", "Size 128$\\times$32.\n", [(1, "math-closer-digit")]),
    "escape in a caption": (
        "prose-leaks", '![](a){fig-cap="a\\, b"}\n', [(1, "caption-attr-escape")]),
    "value after math": (
        "prose-leaks",
        "Off by $\\pm$`{python} n`.\n",
        [(1, "math-closer-before-inline-ref")],
    ),
    "no leaks": (
        "prose-leaks",
        'CO~2~, $a~b$, $128 \\times 32$, `a~b` $`{python} n`$ $\\pm$ `{python} n`\n![](a){fig-cap="a\\\\, b"}\n```\na~b\n```\n',
        [],
    ),
    # list-spacing
    "list after bold": (
        "list-spacing", "**Step**: add.\n- a\n", [(2, "bold_leadin_list_spacing")]),
    "numbered list after bold": (
        "list-spacing", "**Step**: add.\n1. a\n", [(2, "bold_leadin_list_spacing")]),
    "spaced lists": (
        "list-spacing",
        "---\ntitle: **a**\n- b\n---\n**Step**: add.\n\n- **a**\n  - b\n- c\n"
        "```\n**Step**\n- a\n```\n",
        [],
    ),
    # div-fences
    "text after a fence": (
        "div-fences",
        "::: note\n:::: note\n::::: note\n",
        [(n, f"malformed_div_fence_{min(n + 2, 4)}") for n in (1, 2, 3)],
    ),
    "good fences": ("div-fences", ":::: {.a}\n::: {.b}\n:::\n::::\n```\n::: note\n```\n", []),
    # callouts
    "unknown type": (
        "callouts", callout('.callout-zzz title="A"'), [(1, "unsupported_callout_type")]),
    "no title": ("callouts", callout(".callout-tip"), [(1, "callout_missing_title")]),
    "no icon": (
        "callouts", callout('.callout-tip title="A" icon=false'), [(1, "callout_icon_false")]),
    "titled objectives": (
        "callouts",
        callout('.callout-learning-objectives title="A"'),
        [(1, "learning_objectives_explicit_title")],
    ),
    "good callouts": (
        "callouts",
        callout('.callout-notebook title="A"')
        + callout(".callout-learning-objectives")
        + callout(".column-margin"),
        [],
    ),
    # callout-title-hygiene
    "untitled": ("callout-title-hygiene", callout(".callout-tip"), [(1, "callout_missing_title")]),
    "generic title": (
        "callout-title-hygiene",
        callout('.callout-tip title="Example"'),
        [(1, "callout_generic_title")],
    ),
    "title with a period": (
        "callout-title-hygiene",
        callout('.callout-tip title="Memory binds."'),
        [(1, "callout_title_trailing_period")],
    ),
    "title with a reference": (
        "callout-title-hygiene",
        callout('.callout-tip title="See @sec-a"'),
        [(1, "callout_title_xref_leak")],
    ),
    "good titles": (
        "callout-title-hygiene",
        callout('.callout-tip title="Memory binds"')
        + callout(".callout-tip", "## Memory binds")
        + callout(".callout-tip", "**Memory binds**")
        + callout(".callout-learning-objectives")
        + callout(".column-margin"),
        [],
    ),
    # callout-title-case
    "title case": (
        "callout-title-case",
        callout('.callout-tip title="Why Bandwidth Binds"'),
        [(1, "callout-title-case")],
    ),
    "sentence case": (
        "callout-title-case", callout('.callout-tip title="Why bandwidth binds"'), []),
    # callout-schema
    "missing labels": (
        "callout-schema",
        STORY.format("**Context**: a\n**Fix**: b"),
        [(1, "callout_schema_mismatch")],
    ),
    "definition without a term": (
        "callout-schema",
        callout('.callout-definition title="A"'),
        [(1, "callout_schema_mismatch")],
    ),
    "good labels": (
        "callout-schema",
        STORY.format("**Context**: a\n**Failure mode**: b\n**Systems lesson**: c")
        + callout('.callout-definition title="A"', "***Wall*** is a limit.")
        + callout('.callout-example title="A"', "**Anything**: a"),
        [],
    ),
    # unclosed-html-comments
    "open comment": (
        "unclosed-html-comments", "<!-- a --> b\n<!-- c\nd\n", [(2, "unclosed_html_comment")]),
    "closed comments": ("unclosed-html-comments", "<!-- a\nb --> c <!-- d -->\n", []),
    # raw-tex-inline-value
    "boxed value": (
        "raw-tex-inline-value", "\\mbox{`{python} n`}\n", [(1, "raw_tex_inline_value")]),
    "plain value": ("raw-tex-inline-value", "`{python} n` \\mbox{a}\n", []),
    # dropcaps
    "opens with a reference": ("dropcaps", CHAPTER + "@fig-a shows.\n", [(5, "dropcap_crossref")]),
    "opens with a capitalized reference": (
        "dropcaps", CHAPTER + "@Fig-a shows.\n", [(5, "dropcap_crossref")]),
    "opens with a reference after a nested div": (
        "dropcaps",
        CHAPTER + ":::: {.a}\n::: {.b}\n:::\n::::\n@Fig-a shows.\n",
        [(9, "dropcap_crossref")],
    ),
    "opens with a link": ("dropcaps", CHAPTER + "[a](b) is.\n", [(5, "dropcap_link")]),
    "opens with code": ("dropcaps", CHAPTER + "`a` is.\n", [(5, "dropcap_inline")]),
    "opens with a word": (
        "dropcaps", "---\na: b\n---\n" + CHAPTER + "::: {.a}\n`a`\n:::\n\nThe `a`.\n`b`\n", []),
    # cross-chapter-callout-ref, on one page
    "same chapter": ("cross-chapter-callout-ref", "{#nbk-a}\n\\ref{nbk-a}\n", []),
    # json
    "bad json": ("syntax", '{\n"a": 1,\n}\n', [(2, "json-syntax")]),
    "good json": ("syntax", '{"a": 1}\n', []),
}


@pytest.mark.parametrize("name, text, expected", CASES.values(), ids=CASES)
def test_check(name, text, expected):
    check, page = CHECK_BY_NAME[name], Page("vol2/chapter.qmd", text)
    found = check.find(page) if check.find else [f for _, f in check.find_across([page])]
    assert [(finding.line, finding.code) for finding in found] == expected


def test_every_page_check_has_a_failing_and_a_passing_case():
    for name, check in CHECK_BY_NAME.items():
        outcomes = {bool(expected) for case, _, expected in CASES.values() if case == name}
        assert outcomes == ({True, False} if check.find else {False}), name


def test_a_callout_is_only_referenced_from_its_own_chapter():
    text = "\\ref{nbk-a}\n\\ref{dfn-a}\n\\ref{nbk-unknown}\n"
    pages = [
        Page("vol2/a.qmd", "{#nbk-a}\n{#dfn-a}\n"),
        Page("vol2/b.qmd", text),
        Page("vol1/c.qmd", text),
        Page("notes/d.qmd", text),
    ]
    found = CHECK_BY_NAME["cross-chapter-callout-ref"].find_across(pages)
    assert [(page.path, finding.line) for page, finding in found] == [
        ("vol2/b.qmd", 1), ("vol2/b.qmd", 2), ("vol1/c.qmd", 1)]


def test_callout_types_come_from_the_book_configuration(tmp_path):
    book = default_repo_root() / "books/config/shared/base" / callouts.BLOCKS_FILE
    assert {"callout-note", "callout-war-story", "callout-quiz-question"} <= (
        callouts.allowed_types(book))

    custom = tmp_path / "blocks.yml"
    custom.write_text(
        "filter-metadata:\n  my/blocks:\n    classes:\n"
        "      callout-lab-guide: {}\n      other: {}\n")
    assert callouts.allowed_types(custom) - callouts.allowed_types(book) == {"callout-lab-guide"}
