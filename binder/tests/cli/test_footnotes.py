"""`binder fix footnotes` moves footnotes without losing any."""

import pytest

from binder.cli.commands._footnotes import fix_footnotes


def reorganize(folder, text):
    page = folder / "a.qmd"
    page.write_text(text, encoding="utf-8")
    assert fix_footnotes(folder, "reorganize", dry_run=False, backup=False)
    return page.read_text(encoding="utf-8")


@pytest.mark.parametrize(
    "before, after",
    [
        # Cited on a line that is not the last of its paragraph.
        (
            "One[^a] line\nwraps.\n\nNext.\n\n[^a]: Note.\n",
            "One[^a] line\nwraps.\n\n[^a]: Note.\n\nNext.\n",
        ),
        # A definition of two paragraphs moves whole.
        (
            "One.[^a]\n\nNext.\n\n[^a]: Note.\n\n    More.\n",
            "One.[^a]\n\n[^a]: Note.\n\n    More.\n\nNext.\n",
        ),
        # So does one whose first paragraph is wrapped.
        ("One.[^a]\n\nNext.\n\n[^a]: Note\nwraps.\n", "One.[^a]\n\n[^a]: Note\nwraps.\n\nNext.\n"),
        # A list stays whole, and so does a table with its caption.
        ("1. A[^a]\n\n2. B\n\nNext.\n\n[^a]: Note.\n", "1. A[^a]\n\n2. B\n\n[^a]: Note.\n\nNext.\n"),
        (
            "A | B\n---|---\n1[^a] | 2\n| 3 | 4 |\n\n: Caption\n\nNext.\n\n[^a]: Note.\n",
            "A | B\n---|---\n1[^a] | 2\n| 3 | 4 |\n\n: Caption\n\n[^a]: Note.\n\nNext.\n",
        ),
        # Indented code after the paragraph does not become part of the note.
        ("A.[^a]\n\n    code\n\nNext.\n\n[^a]: N.\n", "A.[^a]\n\n    code\n\n[^a]: N.\n\nNext.\n"),
        # A mention in a cell or a comment is not a citation.
        (
            "```{python}\n# [^a]\n```\n\n<!-- [^a]\n\n-->\n\nOne.[^a]\n\nNext.\n\n[^a]: Note.\n",
            "```{python}\n# [^a]\n```\n\n<!-- [^a]\n\n-->\n\nOne.[^a]\n\n[^a]: Note.\n\nNext.\n",
        ),
        # A table is not split.
        (
            "| A[^a] |\n|---|\n| B |\n\nNext.\n\n[^a]: Note.\n",
            "| A[^a] |\n|---|\n| B |\n\n[^a]: Note.\n\nNext.\n",
        ),
    ],
)
def test_a_definition_follows_the_paragraph_that_cites_it(tmp_path, before, after):
    assert reorganize(tmp_path, before) == after
    assert reorganize(tmp_path, after) == after


@pytest.mark.parametrize(
    "text",
    ["Nothing cites it.\n\n[^a]: Note.\n\nNext.\n", "```\n[^a]: Example.\n```\n\nText.[^a]\n"],
)
def test_other_definitions_stay_where_they_are(tmp_path, text):
    assert reorganize(tmp_path, text) == text


def test_built_pages_are_left_alone(tmp_path):
    built = tmp_path / "_build" / "a.qmd"
    built.parent.mkdir()
    built.write_text("Text.[^none]\n", encoding="utf-8")
    assert fix_footnotes(tmp_path, "cleanup", dry_run=False, backup=False) is False
    assert built.read_text(encoding="utf-8") == "Text.[^none]\n"
