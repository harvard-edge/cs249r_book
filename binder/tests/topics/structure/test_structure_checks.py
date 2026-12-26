"""Each structure and heading check, on a page that breaks its rule and one that follows it."""

import pytest

from binder.topics import structure
from binder.topics.check import Page
from binder.topics.structure import parts, purpose_stack, tree, unnumbered_target

CHECK_BY_NAME = {check.name: check for check in structure.CHECKS}
HEADING = "## Purpose {.unnumbered .unlisted}\n"
STACK = "![](images/svg/margin_stack.svg)\n"
OPENING = f"{HEADING}\n{STACK}\n_Why is it slow?_\n"


def settings(line):
    return f"---\ntitle: T\n{line}\n---\n\n# T\n"


# name: (check, page path, page text, the (line, code) pairs it must report)
# fmt: off
CASES = {
    "skips a level": (
        "heading-levels", "a.qmd", "# A\n\n## B\n\n#### C\n", [(5, "heading_level_skip")]),
    "one level at a time": ("heading-levels", "a.qmd", "# A\n\n## B\n\n### C\n\n## D\n", []),
    "level in a callout": (
        "heading-levels", "a.qmd", "## B\n\n::: {.callout-note}\n#### C\n:::\n", []),
    "level in code": ("heading-levels", "a.qmd", "## B\n\n```\n#### C\n```\n", []),

    "no landing": ("h2-landings", "a.qmd", "## A\n\n### B\n", [(1, "h2_missing_landing")]),
    "only index entries": (
        "h2-landings", "a.qmd", "## A\n\n\\index{A}\\index{B}\n<!-- x -->\n\n### B\n",
        [(1, "h2_missing_landing")]),
    "landing": ("h2-landings", "a.qmd", "## A\n\n\\index{A}Prose.\n\n### B\n", []),
    "landing is a figure": (
        "h2-landings", "a.qmd", "## A\n\n::: {#fig-a}\nx\n:::\n\n### B\n", []),

    "wrong offset": (
        "number-offset", "vol1/03_a/03_a.qmd", settings("number-offset: [4]"),
        [(3, "number_offset_mismatch")]),
    "right offset": (
        "number-offset", "vol1/03_a/03_a.qmd", settings("number-offset: [2]"), []),
    "offset outside a chapter": (
        "number-offset", "vol1/03_a/notes.qmd", settings("number-offset: [4]"), []),

    "numbering off": (
        "pdf-entry-numbering", "vol1/index.qmd", settings("number-sections: false"),
        [(3, "pdf_entry_number_sections_off")]),
    "numbering off in html": (
        "pdf-entry-numbering", "vol4/index.qmd", settings("    number-sections: false"), []),
    "numbering off elsewhere": (
        "pdf-entry-numbering", "shared/about.qmd", settings("number-sections: false"), []),

    "numbered purpose": (
        "purpose-unnumbered", "a.qmd", "## Purpose\n", [(1, "purpose_not_unnumbered")]),
    "unnumbered purpose": ("purpose-unnumbered", "a.qmd", "## Purpose {.unnumbered}\n", []),

    "chapter opening": ("purpose-stack", "01_a.qmd", OPENING, []),
    "not a chapter": ("purpose-stack", "about.qmd", "# A\n", []),
    "no purpose": ("purpose-stack", "01_a.qmd", "# A\n", [(1, "purpose_heading_missing")]),
    "purpose class": (
        "purpose-stack", "01_a.qmd", OPENING.replace(" .unlisted", ""),
        [(1, "purpose_heading_classes")]),
    "stack in a later section": (
        "purpose-stack", "01_a.qmd", f"{HEADING}\n_Why?_\n\n## Next\n\n{STACK}",
        [(1, "purpose_stack_missing")]),
    "no question": (
        "purpose-stack", "01_a.qmd", f"{HEADING}\n{STACK}\nText.\n",
        [(1, "purpose_hook_missing")]),

    "appendix paragraph": (
        "appendix-opening", "vol1/backmatter/appendix/a.qmd", "# A\n\nOne\nparagraph.\n\n## B\n\nMore.\n", []),
    "appendix purpose": (
        "appendix-opening", "vol1/backmatter/appendix/a.qmd", "# A\n\nOne.\n\n## Purpose\n",
        [(5, "appendix_opening_shape")]),
    "appendix question": (
        "appendix-opening", "vol1/backmatter/appendix/a.qmd", "# A\n\n_Why?_\n\nOne.\n\n## B\n",
        [(7, "appendix_opening_shape")]),
    "two paragraphs": (
        "appendix-opening", "vol1/backmatter/appendix/a.qmd", "# A\n\nOne.\n\nTwo.\n\n::: {.x}\n",
        [(1, "appendix_opening_shape")]),
    "chapter with two paragraphs": ("appendix-opening", "01_a.qmd", "# A\n\nOne.\n\nTwo.\n", []),

    "no label": ("ids", "a.qmd", "## A\n", [(1, "missing_section_id")]),
    "label": ("ids", "a.qmd", "## A {#sec-a}\n\n## B {.unnumbered}\n", []),
    "heading in a comment or math": ("ids", "a.qmd", "<!--\n## A\n-->\n$$\n# x\n$$\n", []),

    "title case": ("case", "a.qmd", "### The Memory Wall\n", [(1, "heading-case")]),
    "sentence case": ("case", "a.qmd", "## The Memory Wall\n\n### The GPU wall\n", []),

    "heading under text": ("blank-before", "a.qmd", "Text.\n## A\n", [(2, "heading-blank-before")]),
    "box under text": (
        "blank-before", "a.qmd", "Text.\n::: {#fig-a}\n:::\n", [(2, "heading-blank-before")]),
    "blank line": ("blank-before", "a.qmd", "Text.\n\n## A\n\n::: {.x}\n### B\n:::\n", []),
    "comment in code": ("blank-before", "a.qmd", "```\nx = 1\n# A\n```\n", []),
}
# fmt: on


@pytest.mark.parametrize(("name", "path", "text", "expected"), CASES.values(), ids=CASES)
def test_check(name, path, text, expected):
    found = CHECK_BY_NAME[name].find(Page(path, text))
    assert [(finding.line, finding.code) for finding in found] == expected


@pytest.mark.parametrize(
    ("target", "expected"),
    [
        ("# A\n\n## B {#sec-b}\n", []),
        ("# A {.unnumbered}\n\n## B {#sec-b}\n", [1, 2]),
        ("# A\n\n## B {#sec-b .unnumbered}\n", [1, 2]),
    ],
)
def test_references_into_unnumbered_pages(target, expected):
    page = Page("vol1/a.qmd", "@Sec-b opens.\nSee @sec-b.\nSee @sec-bc.\n")
    found = unnumbered_target.find_across([page, Page("vol1/b.qmd", target)])
    assert [(where.path, finding.line) for where, finding in found] == [
        ("vol1/a.qmd", line) for line in expected
    ]


def write(folder, path, text):
    file = folder / path
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_text(text, encoding="utf-8")
    return Page(path, text, file)


def test_part_keys(tmp_path):
    write(tmp_path, "vol1/parts/summaries.yml", "parts:\n  - key: vol1_build\n")
    page = write(tmp_path, "vol2/a.qmd", "\\part{key:Vol1-Build}\n\n\\part{key:vol1_biuld}\n")
    assert [(found.line, found.code) for found in parts.find(page)] == [(3, "invalid_part_key")]


def test_the_stack_diagram_must_exist(tmp_path):
    page = write(tmp_path, "vol1/01_a/01_a.qmd", OPENING)
    assert [(found.line, found.code) for found in purpose_stack.find(page)] == [
        (3, "purpose_stack_file_missing")
    ]
    write(tmp_path, "vol1/01_a/images/svg/margin_stack.svg", "<svg/>")
    assert list(purpose_stack.find(page)) == []


def test_every_volume_has_a_notation_page(tmp_path):
    pages = [write(tmp_path, f"vol{n}/01_a/01_a.qmd", "# A\n") for n in (1, 2)]
    pages.append(write(tmp_path, "shared/a.qmd", "# A\n"))
    write(tmp_path, "vol1/frontmatter/notation.qmd", "# Notation\n")
    found = [page.path for page, _ in tree.find_across(pages)]
    assert found == ["vol2/frontmatter/notation.qmd"]


def test_every_check_has_a_failing_and_a_passing_case():
    failing = {name for name, _, _, expected in CASES.values() if expected}
    passing = {name for name, _, _, expected in CASES.values() if not expected}
    separate = {"parts", "tree", "unnumbered-target", "contracts"}  # contracts: test_contracts.py
    assert failing == passing == set(CHECK_BY_NAME) - separate
