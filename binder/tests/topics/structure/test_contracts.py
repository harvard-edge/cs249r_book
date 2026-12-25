"""The contract block check, on small chapters that break one rule each."""

from pathlib import Path
import shutil
import subprocess

import pytest
import yaml

from binder.cli.core.contract_blocks import read_outline, render_outline, write_block
from binder.topics.check import Page
from binder.topics.structure import contracts

FILTER = Path(__file__).resolve().parents[4] / "books/shared/filters/strip_contracts.lua"
CHAPTER = write_block(
    "CHAPTER",
    {
        "Answer": "Time is work over the rate delivered.",
        "Assumes": "One training step.",
        "Argument": "Price the run, then find what limits it.",
        "Leaves out": ["Training across machines"],
    },
)


def section(*teaches, job="Price a run."):
    return write_block(
        "SECTION", {"Job": job, "Teaches": list(teaches), "Reader can": "Estimate run time."}
    )


def chapter(*parts, top=CHAPTER):
    """Return a chapter whose body is ``parts``, under a title, subtitle, and chapter block."""
    head = ["# Training {#sec-training}", "", "::: {.chapter-subtitle}", "How long?", ":::", ""]
    return "\n".join([*head, top, "", "## Purpose {.unnumbered .unlisted}", "", "Why.", "", *parts])


def heading(title, tail="ab12"):
    return f"## {title} {{#sec-training-{tail}}}\n"


def findings(tmp_path, text, first=("Iron law",), second=("Bubbles",), strict=False):
    folder = tmp_path / "vol1" / "08_training"
    folder.mkdir(parents=True, exist_ok=True)
    fields = {
        "schema_version": 2,
        "source": "08_training.qmd",
        "primary_concepts": list(first),
        "secondary_concepts": list(second),
        "claims": {name: "A claim." for name in (*first, *second)},
    }
    (folder / "training_concepts.yml").write_text(yaml.safe_dump({"concept_map": fields}))
    file = folder / "08_training.qmd"
    file.write_text(text)
    page = Page("vol1/08_training/08_training.qmd", text, file)
    return [found.message for found in contracts.find(page, strict=strict)]


GOOD = chapter(heading("The Law"), section("Iron law"), "", "Prose.", "", "## Summary {#sec-s}", "")
# name: (chapter text, parts of the messages the check must report)
CASES = {
    "complete": (GOOD, []),
    "second-order concept may stay unplaced": (GOOD, []),
    "section without a block": (
        chapter(heading("The Law"), section("Iron law"), "", heading("Cost", "cd34"), "Prose."),
        ["section 'Cost' has no contract"],
    ),
    "block after prose is misplaced": (
        chapter(heading("The Law"), "Prose first.", "", section("Iron law")),
        ["section 'The Law' has no contract", "follows neither"],
    ),
    "no chapter block": (
        chapter(heading("The Law"), section("Iron law"), top=""),
        ["no chapter contract"],
    ),
    "concept the chapter does not own": (
        chapter(heading("The Law"), section("Iron law", "Roofline")),
        ["teaches 'Roofline'"],
    ),
    "first-order concept with no home": (
        chapter(heading("The Law"), section()),
        ["'Iron law' is taught by no section"],
    ),
    "concept with two homes": (
        chapter(heading("The Law"), section("Iron law"), heading("Cost", "cd34"), section("Iron law")),
        ["already has a home"],
    ),
    "block on a fixed section": (
        GOOD + "\n" + section(),
        ["'Summary' takes no contract"],
    ),
    "fields out of order": (
        chapter(heading("The Law"), "<!-- # SECTION CONTRACT\nTeaches:\n  - Iron law\nJob:\n  x\n-->"),
        ["fields must be Job, Teaches, Reader can"],
    ),
    "cross-reference inside a block": (
        chapter(heading("The Law"), section("Iron law", job="Price the run of @sec-x.")),
        ["a cross-reference"],
    ),
    "unclosed block": (
        chapter(heading("The Law"), section("Iron law").replace("\n-->", "")),
        ["never closed"],
    ),
}


@pytest.mark.parametrize("name", CASES)
def test_contract_cases(tmp_path, name):
    text, expected = CASES[name]
    found = findings(tmp_path, text)
    assert len(found) >= len(expected), found
    for part in expected:
        assert any(part in message for message in found), (part, found)
    if not expected:
        assert not found


def test_chapter_without_blocks_fails_only_when_strict(tmp_path):
    text = "# Training {#sec-training}\n\n## The Law {#sec-training-ab12}\n\nProse.\n"
    assert findings(tmp_path, text) == []
    assert findings(tmp_path, text, strict=True) == ["the chapter has no contract blocks"]


def test_other_pages_are_not_chapters():
    page = Page("vol1/frontmatter/preface.qmd", "# Preface\n\n## Thanks\n")
    assert list(contracts.find(page, strict=True)) == []


def test_block_round_trip_and_outline():
    outline = read_outline(GOOD)
    assert outline.subtitle == "How long?"
    assert outline.chapter.items("Leaves out") == ["Training across machines"]
    law = outline.sections[1]
    assert (law.title, law.identifier) == ("The Law", "sec-training-ab12")
    assert law.block.items("Teaches") == ["Iron law"]
    assert read_outline(chapter(heading("A"), section())).sections[1].block.items("Teaches") == []
    page = render_outline("vol1/08_training/08_training.qmd", outline)
    assert "1. **The Law**" in page and "Summary" not in page


def test_long_values_wrap_and_read_back():
    long = "Decide which limit binds before choosing a remedy. " * 6
    block = write_block("SECTION", {"Job": long.strip(), "Teaches": [], "Reader can": "x"})
    assert max(map(len, block.splitlines())) <= 100
    assert read_outline(chapter(heading("A"), block)).sections[1].block.text("Job") == long.strip()


@pytest.mark.skipif(not shutil.which("quarto"), reason="requires Quarto's Pandoc")
def test_filter_removes_contracts_and_keeps_other_comments():
    source = GOOD + "\n<!-- a note to keep -->\n"
    html = subprocess.run(
        ["quarto", "pandoc", "-f", "markdown", "-t", "html", "-L", str(FILTER)],
        input=source, text=True, capture_output=True, check=True,
    ).stdout
    assert "CONTRACT" not in html and "Iron law" not in html
    assert "a note to keep" in html and "Prose." in html
