"""`binder audit chapter-html` and `chapter-pdf`: choosing chapters, verdicts, the ledger."""

import json
import subprocess
from dataclasses import asdict, replace

import pytest

from binder.tools.audit import chapter_html_verify, chapter_pdf_verify, chapter_verify
from binder.tools.audit.chapter_verify import ChapterResult, find_chapter

CONFIG = """book:
  chapters:
    - index.qmd
    - vol1/frontmatter/preface.qmd
    - part: vol1/parts/one.qmd
      chapters:
        - vol1/02_training/02_training.qmd
        - file: vol1/01_intro/01_intro.qmd
  appendices:
    - vol1/backmatter/appendix_math.qmd
    - vol1/backmatter/glossary.qmd
"""
CHAPTERS = ["02_training/02_training", "01_intro/01_intro", "backmatter/appendix_math"]


@pytest.fixture
def repo(tmp_path, monkeypatch):
    """A repository with two chapters, whose source checks pass and whose builds write a file."""
    books = tmp_path / "books"
    (books / "config").mkdir(parents=True)
    (books / "config" / "_quarto-pdf-vol1.yml").write_text(CONFIG)
    for name in ("01_intro", "02_training"):
        (books / "vol1" / name).mkdir(parents=True)
        (books / "vol1" / name / f"{name}.qmd").write_text("# A\n")
    for name, value in (
        ("REPO_ROOT", tmp_path), ("BOOK_DIR", books), ("BUILD_DIR", books / "_build")):
        monkeypatch.setattr(chapter_verify, name, value)
    for module in (chapter_html_verify, chapter_pdf_verify):
        monkeypatch.setattr(module, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(chapter_verify, "check_registry", lambda qmd: (True, ""))
    monkeypatch.setattr(chapter_verify, "run_cells", lambda qmd: (True, "ok"))
    monkeypatch.setattr(chapter_html_verify, "_lego_focal", lambda qmd: (True, ""))
    return tmp_path


def builds(monkeypatch, files, code=0):
    """Replace the build with one that writes ``files``; return the commands it was given."""
    commands = []

    def run(command, **options):
        commands.append(command[1:])
        for path, content in files.items():
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content)
        return subprocess.CompletedProcess(command, code, "output\n", "error\n")

    monkeypatch.setattr(chapter_verify, "_run", run)
    return commands


def test_chapters_come_from_the_pdf_configuration(repo):
    assert chapter_verify.chapters("vol1", repo / "books") == CHAPTERS
    assert chapter_verify.chapters("vol2", repo / "books") == []


def test_a_chapter_is_found_by_path_name_or_name_without_number():
    for name in ("02_training/02_training", "02_training", "training"):
        assert find_chapter(name, CHAPTERS) == "02_training/02_training"
    assert find_chapter("train", CHAPTERS) is None
    assert find_chapter("a", ["01_a/01_a", "02_a/02_a"]) is None  # which one is not clear


# The page of a chapter

def html_page(repo, body):
    return {repo / "books/_build/html-vol1/chapters/01_intro/vol1/01_intro/01_intro.html":
            f"<main>{body}</main>"}


def verify_html(repo, monkeypatch, body, code=0):
    commands = builds(monkeypatch, html_page(repo, body), code)
    return chapter_html_verify.verify_chapter("vol1", "01_intro/01_intro"), commands


def test_a_clean_page_passes_and_is_kept(repo, monkeypatch):
    whole_volume = repo / "books/_build/html-vol1/vol1/01_intro/01_intro.html"
    whole_volume.parent.mkdir(parents=True)
    whole_volume.touch()
    result, [command] = verify_html(repo, monkeypatch, "<p>Training is slow.</p>")
    assert (result.status, result.build_ok) == ("pass", True), result.notes
    assert command[:4] == ["build", "html", "--vol1", "vol1/01_intro"]
    assert result.html == "books/_build/html-audit/vol1/01_intro.html"
    assert (repo / result.html).is_file() and whole_volume.exists()
    assert (repo / "books/_build/audit/html-vol1-01_intro.log").read_text() == "output\nerror\n"

    again = chapter_html_verify.verify_chapter("vol1", "01_intro/01_intro", skip_build=True)
    assert again.status == "pass"


@pytest.mark.parametrize(
    ("body", "note"),
    [
        ("<p>NameError: x</p>", "html errors"),
        ("<p>Text <span class='math'>NameError: x</span></p>", "html errors"),
        ("<p>See ?@sec-a</p>", "unresolved crossref"),
        ("<p>So $(p) = 1$ here</p>", "unrendered math"),
        ("<p>It is 3 x 4 wide</p>", "spaced ASCII multiplication"),
        ("<p>It took 153.0 percent.</p>", "spurious .0"),
        ("", "the page has no text"),
    ],
)
def test_an_error_that_readers_see_fails(repo, monkeypatch, body, note):
    result, _ = verify_html(repo, monkeypatch, body)
    assert result.status == "fail" and note in result.notes


def test_cell_placement_is_advice(repo, monkeypatch):
    monkeypatch.setattr(chapter_html_verify, "_lego_focal", lambda qmd: (False, "issues=6"))
    result, _ = verify_html(repo, monkeypatch, "<p>Text</p>")
    assert (result.status, result.lego_focal_ok) == ("pass", False)
    assert "issues=6" in result.notes
    monkeypatch.setattr(chapter_html_verify, "_lego_focal", lambda qmd: (None, "Traceback"))
    result, _ = verify_html(repo, monkeypatch, "<p>Text</p>")
    assert result.status == "fail" and "Traceback" in result.notes


def test_the_verdict_of_the_cell_placement_check(tmp_path):
    chapter = tmp_path / "a.qmd"
    chapter.write_text("# A\n")
    assert chapter_html_verify._lego_focal(chapter) == (True, "no inline Python refs")
    chapter.write_text("```{python}\nclass A:\n    x_str = '1'\n```\n`{python} A.x_str`\n")
    assert chapter_html_verify._lego_focal(chapter) == (True, "1 of 1 cells are well placed")
    chapter.write_text("```{python}\nclass B:\n    x_str = '1'\n```\n`{python} A.x_str`\n")
    assert chapter_html_verify._lego_focal(chapter) == (False, "0 of 1 cells are well placed")
    assert chapter_html_verify._lego_focal(tmp_path / "none.qmd")[0] is None


def test_an_old_page_is_not_checked_in_place_of_a_new_one(repo, monkeypatch):
    assert verify_html(repo, monkeypatch, "<p>Text</p>")[0].status == "pass"
    builds(monkeypatch, {})  # it succeeds, and writes nothing
    result = chapter_html_verify.verify_chapter("vol1", "01_intro/01_intro")
    assert result.status == "fail" and "not written by the build" in result.notes


def test_code_and_math_that_the_browser_draws_are_not_errors(repo, monkeypatch):
    body = (
        "<p>Text</p><pre>NameError: x</pre><span class='math inline'>\\(x\\)</span>"
        "<div class='pseudocode-container'>\\STATE $a \\times b$</div>"
    )
    assert verify_html(repo, monkeypatch, body)[0].status == "pass"


# The PDF of a chapter

@pytest.fixture
def pdf_text(monkeypatch):
    """The text of the PDF, which a test may change."""
    text = {"": "Training is slow."}
    monkeypatch.setattr(chapter_pdf_verify.shutil, "which", lambda name: name)
    monkeypatch.setattr(
        chapter_pdf_verify.subprocess, "run",
        lambda command, **k: subprocess.CompletedProcess(command, 0, text[""]))
    return text


def verify_pdf(repo, monkeypatch, tex="Text $x$ and\n\\begin{align}a\\end{align}\n", log=""):
    pdf = repo / "books/_build/pdf-vol1/chapters/01_intro/01_intro.pdf"
    files = {pdf: "PDF", repo / "books/01_intro.tex": tex, pdf.parent / "latex-build.log": log}
    commands = builds(monkeypatch, files)
    result = chapter_pdf_verify.verify_chapter("vol1", "01_intro/01_intro")
    # References to other chapters would otherwise fail every build of one chapter.
    assert commands == [["build", "pdf", "--vol1", "01_intro", "--skip-validate"]]
    return result


def test_a_clean_pdf_passes_and_is_kept(repo, monkeypatch, pdf_text):
    result = verify_pdf(repo, monkeypatch)
    assert result.status == "pass", result.notes
    assert (result.display_math_blocks, result.inline_math_lines) == (1, 1)
    assert (repo / result.pdf).read_text() == "PDF" and (repo / result.tex).is_file()


@pytest.mark.parametrize(
    ("tex", "note"),
    [
        ("! LaTeX Error: x", "tex errors"),
        ("\\begin{align}a", "align: begin=1 end=0"),
        ("\\[ a", "display brackets"),
        ("% only a comment", "the LaTeX is empty"),
    ],
)
def test_an_error_in_the_latex_fails(repo, monkeypatch, pdf_text, tex, note):
    result = verify_pdf(repo, monkeypatch, tex)
    assert result.status == "fail" and note in result.notes


@pytest.mark.parametrize(
    ("text", "log", "note"),
    [
        ("Text UserWarning: x", "", "leak"),
        ("Text", "Missing character: There is no x in font y!", "missing-glyph"),
        ("Text", "Unable to resolve crossref @sec-other", None),
    ],
)
def test_what_the_build_would_check(repo, monkeypatch, pdf_text, text, log, note):
    pdf_text[""] = text
    result = verify_pdf(repo, monkeypatch, log=log)
    assert result.status == ("fail" if note else "pass") and (note or "OK") in result.notes


def test_the_table_of_the_pdf_audit(repo, monkeypatch, pdf_text):
    entry = asdict(verify_pdf(repo, monkeypatch))
    table = chapter_pdf_verify.AUDIT.table({"updated_at": "", "chapters": {"vol1/a": entry}})
    [row] = [line for line in table.splitlines() if "01_intro" in line]
    assert row.split(" | ")[3:8] == ["✅", "✅", "✅", "✅", "1"]


def test_a_latex_comment_is_not_an_error(repo, monkeypatch, pdf_text):
    assert verify_pdf(repo, monkeypatch, "% ! LaTeX Error\nText\n").status == "pass"


def test_text_of_the_pdf(repo, monkeypatch, pdf_text):
    pdf_text[""] = "See @sec-other"  # another chapter is not in this PDF
    result = verify_pdf(repo, monkeypatch)
    assert result.status == "pass" and result.pdf_text_warnings
    assert result.notes.startswith("OK") and "xref warnings" in result.notes
    for text in ("See Figure ??", " \n\f"):
        pdf_text[""] = text
        assert verify_pdf(repo, monkeypatch).status == "fail"


def test_a_damaged_pdf_fails_and_does_not_stop_the_audit(repo, monkeypatch):
    monkeypatch.setattr(
        chapter_pdf_verify.subprocess, "run",
        lambda command, **k: subprocess.CompletedProcess(command, 1, "", "damaged"))
    assert verify_pdf(repo, monkeypatch).status == "fail"


def test_the_volume_is_known_to_the_numbering_check(repo, monkeypatch, pdf_text):
    volumes = []
    monkeypatch.setattr(
        chapter_pdf_verify.verify.numbering, "faults",
        lambda text, volume: volumes.append(volume) or [])
    verify_pdf(repo, monkeypatch)
    assert volumes == ["vol1"]


def test_a_pdf_whose_text_cannot_be_read_fails(repo, monkeypatch):
    monkeypatch.setattr(chapter_pdf_verify.shutil, "which", lambda name: None)
    result = verify_pdf(repo, monkeypatch)
    assert result.status == "fail" and "pdftotext is not installed" in result.notes


# Both

@pytest.mark.parametrize("module", [chapter_html_verify, chapter_pdf_verify])
def test_what_stops_an_audit_early(repo, monkeypatch, module):
    verify = module.verify_chapter
    assert verify("vol1", "backmatter/appendix_math").status == "skip"  # it has no file
    assert verify("vol1", "01_intro/01_intro", skip_build=True).status == "pending"
    builds(monkeypatch, {})
    result = verify("vol1", "01_intro/01_intro")
    assert result.status == "fail" and "not written by the build" in result.notes
    builds(monkeypatch, {}, code=1)
    result = verify("vol1", "01_intro/01_intro")
    assert (result.status, result.build_ok) == ("fail", False)
    assert "build failed" in result.notes


@pytest.mark.parametrize("check", ["check_registry", "run_cells"])
def test_a_fault_in_the_source_fails_a_clean_page(repo, monkeypatch, check):
    monkeypatch.setattr(chapter_verify, check, lambda qmd: (False, "a bad number"))
    result, _ = verify_html(repo, monkeypatch, "<p>Text</p>")
    assert result.status == "fail" and "a bad number" in result.notes
    (repo / result.html).unlink()  # still a failure when there is no page to check
    verify = chapter_html_verify.verify_chapter
    assert verify("vol1", "01_intro/01_intro", skip_build=True).status == "fail"


@pytest.fixture
def audit(repo):
    """The HTML audit, with a check that fails only the introduction."""
    def verify(volume, chapter, skip_build):
        name = chapter_verify.short_name(chapter)
        status = "fail" if name == "01_intro" else "pass"
        return chapter_html_verify.HtmlResult(
            volume, name, "a.qmd", status, notes="one | two\nthree")

    return replace(
        chapter_html_verify.AUDIT, verify=verify, folder=repo / "audit", book_dir=repo / "books")


def test_results_are_added_to_the_ledger(audit, capsys):
    assert audit.main("", ["--vol1", "training"]) == 0
    assert audit.main("", ["--volume", "vol1", "intro"]) == 1
    ledger = json.loads(audit.ledger_file.read_text())
    assert sorted(ledger["chapters"]) == ["vol1/01_intro", "vol1/02_training"]
    table = audit.table_file.read_text()
    assert "1 pass / 1 fail / 0 pending / 2 total" in table
    rows = [line for line in table.splitlines() if line.startswith("| ")]
    assert len(rows) == 4 and "one \\| two three" in rows[2]
    assert len({row.replace("\\|", "").count("|") for row in rows}) == 1

    audit.table_file.unlink()
    assert audit.main("", ["--report"]) == 0 and audit.table_file.is_file()


@pytest.mark.parametrize("status", ["skip", "pending"])
def test_a_chapter_that_was_not_checked_is_not_a_success(audit, status):
    incomplete = replace(audit, verify=lambda volume, chapter, skip: chapter_html_verify.HtmlResult(
        volume, "a", "a.qmd", status))
    assert incomplete.main("", ["--vol1", "training"]) == 1


def test_all_takes_every_chapter_in_order(audit, capsys):
    assert audit.main("", ["--vol1", "--all"]) == 1
    headings = [line for line in capsys.readouterr().out.splitlines() if line.startswith("===")]
    names = [chapter_verify.short_name(chapter) for chapter in CHAPTERS]
    assert headings == [f"=== vol1/{name} ===" for name in names]


@pytest.mark.parametrize("arguments", [["--vol1"], ["--vol1", "none"], ["training"], ["--vol1", "--vol2", "--all"]])
def test_an_unclear_request_is_an_error(audit, arguments, capsys):
    with pytest.raises(SystemExit) as stop:
        audit.main("", arguments)
    assert stop.value.code == 2 and not audit.folder.exists()


def test_no_request_prints_help(audit, capsys):
    assert audit.main("", []) == 2
    assert "--skip-build" in capsys.readouterr().out


def test_one_audit_at_a_time(audit):
    audit.folder.mkdir()
    with chapter_verify.build_lock(audit.folder):
        assert audit.main("", ["--vol1", "training"]) == 1
    assert not audit.ledger_file.exists()
    assert audit.main("", ["--vol1", "training"]) == 0


def test_marks():
    assert [chapter_verify.mark(value) for value in (True, False, None)] == ["✅", "❌", "—"]
    assert ChapterResult("vol1", "a", "a.qmd").status == "pending"
