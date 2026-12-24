"""`binder headings`: checks, previews, and rewrites the case of headings."""

from types import SimpleNamespace

import pytest

from binder.cli.commands.headings import HeadingsCommand

WRONG = "# Model Serving\n\n### Why The Batch Size Matters\n\nText.\n"
RIGHT = "# Model Serving\n\n### Why the batch size matters\n\nText.\n"


@pytest.fixture
def book(tmp_path):
    books = tmp_path / "books"
    for volume, text in (("vol1", WRONG), ("vol2", RIGHT)):
        page = books / volume / "01_a" / "01_a.qmd"
        page.parent.mkdir(parents=True)
        page.write_text(text)
    return books


@pytest.fixture
def headings(book):
    return HeadingsCommand(SimpleNamespace(root_dir=book.parent, book_dir=book), None).run


def page(book, volume):
    return book / volume / "01_a" / "01_a.qmd"


def test_check_reports_and_changes_nothing(headings, book, capsys):
    assert not headings(["check"])
    output = capsys.readouterr().out
    assert "1 heading(s) in 1 file(s)" in output and "L3" in output
    assert "### Why the batch size matters" in output
    assert page(book, "vol1").read_text() == WRONG


def test_a_volume_or_a_path_limits_the_check(headings, book):
    assert headings(["check", "--vol2"])
    assert not headings(["check", "--vol1", "--vol2"])
    assert headings(["check", "--path", str(book / "vol2")])
    assert not headings(["check", "--path", str(page(book, "vol1"))])


def test_a_volume_without_files_does_not_pass(headings, capsys):
    assert not headings(["check", "--vol3"])
    assert not headings(["check", "--vol2", "--vol3"])
    assert "No .qmd files in vol2, vol3" in capsys.readouterr().out


def test_a_file_that_is_not_a_chapter_does_not_pass(headings, tmp_path):
    (tmp_path / "a.md").write_text(WRONG)
    assert not headings(["check", "--path", str(tmp_path / "a.md")])


def test_dry_run_shows_the_change_and_makes_none(headings, book, capsys):
    assert headings(["dry-run"])
    output = capsys.readouterr().out
    assert "would change 1 heading(s)" in output
    assert "- ### Why The Batch Size Matters" in output
    assert page(book, "vol1").read_text() == WRONG
    assert headings(["dry-run", "--vol2"])
    assert "no changes needed" in capsys.readouterr().out


def test_apply_changes_only_the_headings_in_scope(headings, book, capsys):
    assert headings(["apply", "--vol2"])
    assert page(book, "vol1").read_text() == WRONG
    assert headings(["apply"])
    assert "changed 1 heading(s) across 1 file(s)" in capsys.readouterr().out
    assert page(book, "vol1").read_text() == page(book, "vol2").read_text() == RIGHT
    assert headings(["check"])


def test_a_mistyped_path_changes_no_file(headings, book, capsys):
    assert not headings(["apply", "--path", str(book / "vol9")])
    assert "--path not found" in capsys.readouterr().out
    assert page(book, "vol1").read_text() == WRONG


@pytest.mark.parametrize(("arguments", "ok"), [([], True), (["help"], True), (["fix"], False)])
def test_no_subcommand_shows_help(headings, book, arguments, ok):
    assert headings(arguments) is ok
    assert page(book, "vol1").read_text() == WRONG


def test_accented_letters_belong_to_the_word(headings, book):
    text = "# Privacy\n\n### Rényi differential privacy\n\nText.\n"
    page(book, "vol2").write_text(text)
    assert headings(["check", "--vol2"])
    assert page(book, "vol2").read_text() == text
