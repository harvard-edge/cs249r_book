"""Regression tests for binder check reporting: no silent passes, usable locations."""

from pathlib import Path
from types import SimpleNamespace

import pymupdf

from binder.cli.commands.validate import ValidateCommand, ValidationRunResult
from binder.topics.code import python_syntax, rendered_python_leak
from binder.topics.pdf import numbering as pdf_numbering


def _command(book_dir: Path) -> ValidateCommand:
    return ValidateCommand(
        config_manager=SimpleNamespace(book_dir=book_dir, root_dir=book_dir.parent),
        chapter_discovery=None,
    )


def test_a_check_scans_a_single_file_path(tmp_path):
    # --path <file> used to reach rglob() on a file, scan nothing, and pass.
    qmd = tmp_path / "chapter.qmd"
    qmd.write_text("Models are pre-trained on large corpora.\n", encoding="utf-8")

    result = _command(tmp_path)._run_group("prose", "compound-prefix", qmd, SimpleNamespace(all_scopes=False))[0]

    assert result.files_checked == 1
    assert [issue.line for issue in result.issues] == [1]
    assert result.issues[0].file == "chapter.qmd"


def test_topic_check_reports_book_relative_path_for_single_file(tmp_path):
    chapter = tmp_path / "vol1" / "01_intro"
    chapter.mkdir(parents=True)
    qmd = chapter / "01_intro.qmd"
    qmd.write_text("```{python}\nx = (\n```\n", encoding="utf-8")

    result = _command(tmp_path)._run_topic_check(python_syntax.CHECK, qmd, SimpleNamespace())

    assert result.issues and result.issues[0].file == "vol1/01_intro/01_intro.qmd"
    assert result.issues[0].suggestion


def test_rendered_check_on_a_chapter_reports_a_missing_build(tmp_path):
    qmd = tmp_path / "chapter.qmd"
    qmd.write_text("# A\n", encoding="utf-8")

    result = _command(tmp_path)._run_topic_check(
        rendered_python_leak.CHECK, qmd, SimpleNamespace()
    )

    assert [issue.code for issue in result.issues] == ["html_audit_missing"]


def test_missing_pdf_is_reported_not_passed(tmp_path):
    result = _command(tmp_path)._run_topic_check(
        pdf_numbering.CHECK, tmp_path / "books", SimpleNamespace(vol3=True, vol4=True)
    )

    assert not result.passed
    assert [issue.code for issue in result.issues] == ["missing-pdf"] * 2
    assert "build pdf --vol3" in result.issues[0].suggestion


def test_pdf_volumes_come_from_flags_then_the_path_then_the_default(tmp_path):
    for volume in ("vol1", "vol2", "vol3"):
        (tmp_path / "books" / volume).mkdir(parents=True)
    command = _command(tmp_path)
    command.config_manager.book_dir = tmp_path / "books"

    def volumes(root, **flags):
        return command._pdf_volumes(tmp_path / "books" / root, SimpleNamespace(**flags))

    assert volumes("vol3", vol1=True, vol2=True) == ["vol1", "vol2"]
    assert volumes("vol3") == ["vol3"]
    assert volumes("") == ["vol1", "vol2"]


def test_a_check_reads_the_pdf_named_by_path(tmp_path):
    pdf = tmp_path / "01_boundary.pdf"
    with pymupdf.open() as document:
        document.new_page().insert_text((72, 72), "Table 8.2.1")
        document.save(pdf)

    result = _command(tmp_path)._run_topic_check(pdf_numbering.CHECK, pdf, SimpleNamespace())

    assert [issue.code for issue in result.issues] == ["malformed-object-number"]


def test_catalog_fills_missing_suggestions():
    from binder.cli.commands._check_report import fill_suggestions
    from binder.cli.commands.validate import ValidationIssue

    run = ValidationRunResult(
        name="x", description="x", files_checked=1, elapsed_ms=0,
        issues=[ValidationIssue(file="f", line=1, code="duplicate_word", message="m")],
    )

    fill_suggestions([run])

    assert run.issues[0].suggestion
    assert "group" not in run.to_dict() and "scope" not in run.to_dict()


def test_bib_hygiene_chapter_dir_without_local_bib_resolves_shared_bib(tmp_path):
    """check bib --scope hygiene on a chapter directory with no local .bib must not crash."""
    book_dir = tmp_path / "books"
    chapter_dir = book_dir / "vol1" / "01_introduction"
    chapter_dir.mkdir(parents=True)
    (chapter_dir / "01_introduction.qmd").write_text(
        "# Introduction {#sec-intro}\n\nAs shown in [@smith2020].\n",
        encoding="utf-8",
    )
    shared_bib = book_dir / "references.bib"
    shared_bib.write_text(
        "@article{smith2020,\n"
        "  author = {Smith, Jane},\n"
        "  title = {Systems Design for Machine Learning},\n"
        "  journal = {Journal of Machine Learning Systems},\n"
        "  year = {2020},\n"
        "  volume = {1},\n"
        "  pages = {1--12},\n"
        "}\n",
        encoding="utf-8",
    )

    cmd = _command(book_dir)

    assert cmd._bib_files(chapter_dir) == [shared_bib]

    assert cmd.run(["bib", "--scope", "hygiene", "--path", str(chapter_dir)]) is True
