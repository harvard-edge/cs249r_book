"""Each table and listing check, on a page that breaks its rule and one that follows it."""

import pytest

from binder.topics import tables
from binder.topics.check import Page

ROWS = "| a | b |\n|---|---|\n| 1 | 2 |\n"
CAPTION = ": **Title**: Text. {#tbl-x}\n"
GOOD_TABLE = f"{ROWS}\n{CAPTION}"
GRID = "+---+---+\n| a | b |\n+===+===+\n| CELL | d |\n+---+---+\n\n" + CAPTION
CHECK_BY_ID = {f"{check.group}:{check.name}": check for check in tables.CHECKS}

# name: (check, page text, the (line, code) pairs it must report)
CASES = {
    "grid table": ("tables:grid-tables", GRID, [(1, "grid-table")]),
    "grid drawing in code": ("tables:grid-tables", f"```\n{GRID}```\n", []),
    "pipe table": ("tables:grid-tables", GOOD_TABLE, []),
    "entity": ("tables:content", GRID.replace("CELL", "&gt;"), [(4, "HTML_ENTITY")]),
    "escaped pipe": ("tables:content", GRID.replace("CELL", r"\|"), [(4, "BACKSLASH_PIPE")]),
    "clean grid": ("tables:content", GRID, []),
    "fraction in one row": ("tables:content", GRID.replace("CELL", r"$\frac{1}{2}$"), []),
    "fraction in a tall cell": (
        "tables:content",
        GRID.replace("| CELL | d |\n", "| $\\frac{1}{2}$ | d |\n| e | f |\n"),
        [(4, "FRAC_MULTILINE")],
    ),
    "grid without caption": (
        "tables:content", GRID.replace(CAPTION, ""), [(1, "NO_CAPTION")]),
    "grid without label": (
        "tables:content", GRID.replace(" {#tbl-x}", ""), [(7, "NO_LABEL")]),
    "no caption": ("tables:caption-required", ROWS, [(1, "table_missing_caption")]),
    "no caption in a callout": (
        "tables:caption-required",
        f"::: {{.callout-note}}\n{ROWS}:::\n",
        [(2, "table_missing_caption")],
    ),
    "callout after a captioned table": (
        "tables:caption-required",
        f"{GOOD_TABLE}\n::: {{.callout-note}}\n{ROWS}:::\n",
        [(8, "table_missing_caption")],
    ),
    "no caption before a captioned table": (
        "tables:caption-required", f"{ROWS}\n{GOOD_TABLE}", [(1, "table_missing_caption")]),
    "misplaced caption": ("tables:caption-required", f"{CAPTION}\n{ROWS}", []),
    "no label": (
        "tables:caption-required",
        f"{ROWS}\n: **Title**: Text.\n",
        [(1, "table_caption_missing_label")],
    ),
    "captioned": ("tables:caption-required", GOOD_TABLE, []),
    "table in code": ("tables:caption-required", f"```\n{ROWS}```\n", []),
    "caption above": (
        "tables:caption-position",
        f"{CAPTION}\n{ROWS}",
        [(1, "table_caption_before_pipe_table")],
    ),
    "caption below": ("tables:caption-position", GOOD_TABLE, []),
    "caption between tables": ("tables:caption-position", f"{GOOD_TABLE}\n{GOOD_TABLE}", []),
    "caption between fences": (
        "tables:caption-orphan",
        f"::: {{.x}}\n::: {{.y}}\n{ROWS}:::\n\n{CAPTION}\n:::\n",
        [(8, "table_caption_orphan")],
    ),
    "orphan after a code block": (
        "tables:caption-orphan",
        f"```{{.tikz}}\n\\draw;\n```\n:::\n{CAPTION}:::\n",
        [(5, "table_caption_orphan")],
    ),
    "caption inside one fence": ("tables:caption-orphan", f"::: {{.x}}\n{GOOD_TABLE}:::\n", []),
    "prose before caption": (
        "tables:caption-detached",
        f"{ROWS}\nSome prose.\n\n{CAPTION}",
        [(7, "table_caption_detached")],
    ),
    "attached caption": ("tables:caption-detached", GOOD_TABLE, []),
    "widths over 100": (
        "tables:colwidths-sum",
        '{tbl-colwidths="[40,40,30]"}\n',
        [(1, "tbl_colwidths_sum")],
    ),
    "widths of 100": ("tables:colwidths-sum", '{tbl-colwidths="[36,36,28]"}\n', []),
    "listing without caption": (
        "listings:caption-required", "::: {#lst-a}\n", [(1, "listing_missing_caption")]),
    "listing with caption": (
        "listings:caption-required", '::: {#lst-a lst-cap="**A**: b."}\n', []),
}


@pytest.mark.parametrize("check_id, text, expected", CASES.values(), ids=CASES)
def test_check(check_id, text, expected):
    findings = CHECK_BY_ID[check_id].find(Page("vol1/chapter.qmd", text))
    assert [(found.line, found.code) for found in findings] == expected


def test_every_check_has_a_failing_and_a_passing_case():
    for check_id in CHECK_BY_ID:
        outcomes = {bool(expected) for case, _, expected in CASES.values() if case == check_id}
        assert outcomes == {True, False}, check_id


def test_approved_widths_apply_only_to_their_page():
    find = CHECK_BY_ID["tables:colwidths-sum"].find
    text = '{tbl-colwidths="[17,85]"}\n'
    assert not list(find(Page("vol1/frontmatter/_conventions.qmd", text)))
    assert list(find(Page("vol1/chapter.qmd", text)))


def test_front_matter_needs_no_captions():
    check = CHECK_BY_ID["tables:caption-required"]
    assert not check.applies_to("vol1/frontmatter/about.qmd")
    assert check.applies_to("vol1/01_introduction/01_introduction.qmd")
