"""The checks of built PDFs."""

from pathlib import Path
from types import SimpleNamespace

import pymupdf
import pytest

from binder.topics.check import Page
from binder.topics.pdf import (
    build_log,
    built,
    compression,
    figure_font_floor,
    leaks,
    numbering,
    references,
    table_spacing,
    verify,
    warnings,
)

PROSE = "The optimizer moves its data along this path on every step"


def _codes(findings):
    return [found.code for found in findings]


def _pdf(folder, *lines, name="Machine-Learning-Systems-Vol2.pdf", size=11, rules=(), at=72):
    """Write a one-page PDF with lines of text and ruled lines at the given heights."""
    folder.mkdir(parents=True, exist_ok=True)
    with pymupdf.open() as document:
        page = document.new_page(width=612, height=756)
        for number, line in enumerate(lines):
            page.insert_text((80, at + number * 20), line, fontsize=size)
        for height in rules:
            page.draw_line((80, height), (400, height))
        document.save(folder / name)
    return Page(name, "", folder / name)


# References


@pytest.mark.parametrize(
    ("text", "code"),
    [
        ("shows ?@tbl-defense.", "unresolved-crossref"),
        ("covered in @sec-robust-ai. ", "literal-crossref"),
        ("as Figure ?? shows", "undefined-latex-ref"),
        ("as figure ?? shows", "undefined-latex-ref"),
    ],
)
def test_a_reference_that_did_not_become_a_number(text, code):
    assert _codes(references.faults(text)) == [code]


def test_other_uses_of_an_at_sign_are_not_references():
    assert not list(references.faults("@staticmethod, a@b.com, @citekey, and Figure 2.1"))


# Numbering


def test_an_object_numbered_by_section():
    found = list(numbering.faults("Table 8.2.1 and again Table\n8.2.1 and Table 8.2", None))
    assert _codes(found) == ["malformed-object-number"] * 2


def test_a_section_heading_below_a_page_header_is_not_an_object():
    assert not list(numbering.faults("Case Study\n\n3.1.2 Costs", None))


@pytest.mark.parametrize("volume", ["vol1", "vol2", "vol3", "vol4"])
def test_a_box_in_an_appendix_has_a_letter(volume):
    last = len(built.chapters(volume))
    text = f"napkin math {last}.1 and Systems Perspective {last + 1}.1 and napkin math B.1"
    (found,) = numbering.faults(text, volume)
    assert found.code == "appendix-callout-number"
    assert f"Examples: Systems Perspective {last + 1}.1" in found.message


def test_a_value_in_a_margin_caption_is_not_a_box_number():
    text = "all five budgets now have a form (checkpoint\n176.5 V unclamped stop\n2.2)."
    assert not list(numbering.faults(text, "vol4"))


def test_two_tables_with_one_number():
    continued = "Table 3.1: Costs\nTable 3.1:  Costs\n"
    assert not list(numbering.faults(continued, None))
    assert _codes(numbering.faults(continued + "Table 3.1: Latencies", None)) == [
        "duplicate-table-number"
    ]


def test_numbering_reads_a_pdf(tmp_path):
    page = _pdf(tmp_path, "napkin math 40.1", "Table 8.2.1")
    assert _codes(numbering.find(page)) == ["malformed-object-number", "appendix-callout-number"]


# Leaks and warnings


def test_python_errors_and_layout_instructions():
    text = "NameError: name 'x' is not defined. Roofline position10[-25mm] depends"
    traceback, offset = leaks.faults(text)
    assert (traceback.code, offset.code) == ("python-traceback", "layout-offset-leak")
    assert "[-25mm]" in offset.message
    assert not list(leaks.faults("an array [3] and 25 mm"))


def test_each_printed_warning_is_reported_with_its_line(tmp_path):
    page = _pdf(tmp_path, "Fine", "a.py:4: UserWarning: Tight layout not applied")
    (found,) = warnings.find(page)
    assert found.code == "pdf_userwarning" and "Tight layout" in found.context
    assert found.line > 1


# The build log


def _log(folder, *lines):
    log = folder / "latex-build.log"
    log.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return log


def test_only_large_overflows_count(tmp_path):
    log = _log(
        tmp_path,
        r"Overfull \vbox (48.5pt too high) has occurred while \output is active [17]",
        r"Overfull \vbox (22.0pt too high) detected [33]",
        r"Overfull \vbox (5.0pt too high) has occurred while \output is active [40]",
        r"Overfull \hbox (35.0pt too wide) in paragraph at lines 100--102",
        r"Overfull \hbox (3.0pt too wide) in paragraph at lines 200--202",
    )
    wide, high = build_log.faults(log)
    assert (wide.code, high.code) == ("overfull-hbox", "overfull-vbox")
    assert "pages: 17, 33." in high.message and high.context == "2 occurrences"
    assert wide.message.startswith("1 overfull") and wide.severity == "error"


def test_an_overflow_names_its_chapter(tmp_path):
    cover = "\\includegraphics{vol3/06_long_term_memory/images/png/cover_memory.png}\n\n\n"
    (tmp_path / "Machine-Learning-Systems-Vol3.tex").write_text(cover)
    log = _log(tmp_path, r"Overfull \hbox (42.5pt too wide) in paragraph at lines 2--3")
    (found,) = build_log.faults(log)
    assert "06_long_term_memory: 1 overflow(s)" in found.message


def test_quarto_warnings_in_the_log(tmp_path):
    log = _log(tmp_path, "WARNING: Unable to resolve crossref @fig-missing")
    assert _codes(build_log.faults(log)) == ["quarto-crossref-warning"]


def test_lost_characters_are_grouped_by_font(tmp_path):
    lost = "Missing character: There is no {} in font {}!"
    log = _log(
        tmp_path,
        lost.format("× (U+00D7)", "lmroman10-regular"),
        lost.format("× (U+00D7)", "lmroman10-regular"),
        lost.format("^^e2", "[LibertinusSerif-Regular]:mode=node;script=latn;"),
        "This line mentions Missing character handling but is not a warning.",
    )
    (found,) = build_log.faults(log)
    assert found.code == "missing-glyph" and found.context == "3 occurrences"
    assert "2 glyph/font pair(s)" in found.message
    assert "from LibertinusSerif-Regular (x1)" in found.message


def test_a_lost_character_is_counted_even_if_the_log_wrapped_its_line(tmp_path):
    # LuaTeX wraps long lines, which once hid the warning completely (2026-09-02).
    whole = "Missing character: There is no × (U+00D7) in font lmroman10-regular!"
    wrapped = "Missing character: There is no ≤ (U+22\n64) in font [LibertinusSerif-Regular]!"
    (found,) = build_log.faults(_log(tmp_path, wrapped, wrapped))
    assert found.message.startswith("2 dropped") and "detail unavailable" in found.message
    (found,) = build_log.faults(_log(tmp_path, whole, wrapped))
    assert "1 further warning(s) too wrapped to attribute" in found.message


# Table spacing


@pytest.mark.parametrize(
    ("text", "last_rule", "crowded"),
    [
        (PROSE, 200, True),
        ("Insight: go", 200, True),
        ("Table 3.1: A caption that has more than seven words in it", 200, False),
        ("12 34 56 78", 200, False),
        (PROSE, 185, False),
    ],
)
def test_text_too_close_to_a_table(tmp_path, text, last_rule, crowded):
    page = _pdf(tmp_path, text, at=212, rules=(120, 150, last_rule))
    found = list(table_spacing.find(page))
    assert _codes(found) == ["table-prose-crowding"] * crowded
    assert all(each.severity == "warning" for each in found)


def test_the_axis_of_a_plot_is_not_prose(tmp_path):
    axis = "Mon 20 Tue 21 Wed 22 Thu 23 Fri 24 Sat 25 Sun 26"
    assert not list(table_spacing.find(_pdf(tmp_path, axis, at=212, rules=(120, 150, 200))))


def test_two_lines_are_not_a_table(tmp_path):
    assert not list(table_spacing.find(_pdf(tmp_path, PROSE, at=212, rules=(120, 200))))


# Figure text


def test_small_text_on_a_page_with_a_figure(tmp_path):
    small = _pdf(tmp_path, "Figure 4.1: Costs", "a", "b", "c", size=5)
    (found,) = figure_font_floor.find(small)
    assert found.line == 1 and "smallest 5.0 pt" in found.message
    assert not list(figure_font_floor.find(_pdf(tmp_path, "Figure 4.1: Costs", "a", "b", "c")))
    assert not list(figure_font_floor.find(_pdf(tmp_path, "No caption", "a", "b", "c", size=5)))


# Verify


def test_verify_reads_the_log_that_the_build_saved(tmp_path):
    folder = tmp_path / "_build" / "pdf-vol2"
    page = _pdf(folder, "Fine")
    assert not list(verify.CHECK.find(page))
    _log(folder, "Missing character: There is no × (U+00D7) in font lmroman10-regular!")
    assert _codes(verify.CHECK.find(page)) == ["missing-glyph"]


def test_verify_reads_the_log_it_is_given(tmp_path):
    page = _pdf(tmp_path / "_build" / "pdf-vol2", "Fine")
    log = _log(tmp_path, "Unable to resolve crossref @fig-missing")
    assert _codes(verify.with_log(log).find(page)) == ["quarto-crossref-warning"]


def test_verify_reports_text_across_the_trim_edge(tmp_path):
    (found,) = verify.CHECK.find(_pdf(tmp_path / "a" / "b", "Below the page", at=765))
    assert found.code == "page-edge-overflow" and found.line == 1


def test_the_log_is_still_read_without_pdftotext(tmp_path, monkeypatch):
    log = _log(tmp_path, "Missing character: There is no × (U+00D7) in font lmroman10-regular!")
    page = _pdf(tmp_path, "Fine")
    monkeypatch.setattr(verify.shutil, "which", lambda name: None)
    report = verify.examine(page.file, log)
    assert _codes(report.errors) == ["pdftotext-missing", "missing-glyph"]
    assert "[ⓘ] No Figure/Table/Section ?? in PDF text (skipped)" in verify.checklist(report, "II")


def test_the_checklist_separates_warnings_from_errors(tmp_path):
    page = _pdf(tmp_path, PROSE, at=212, rules=(120, 150, 200))
    report = verify.examine(page.file)
    verify.examine_table_spacing(report)
    shown = verify.checklist(report, "Volume II")
    assert not report.errors
    assert "Warnings (non-blocking):" in shown and "Issues:" not in shown
    assert "[⚠] No cramped text immediately after rendered table rules (warn)" in shown
    assert "[ⓘ] No dropped characters (Missing character in build log) (skipped)" in shown


def test_the_checklist_has_a_line_for_every_code():
    codes = {*verify._TEXT_CODES, *build_log.CODES, verify._TRIM_CODE, table_spacing.CODE}
    assert codes == set(verify._LABELS)


def test_a_failed_build_says_what_to_do(tmp_path):
    findings = list(references.faults("?@fig-a ?@fig-a"))
    shown = verify.failure_report("Chapter PDF", tmp_path / "a.pdf", findings)
    assert "1. [unresolved-crossref]" in shown and "(2 occurrences)" in shown
    assert "--skip-validate" in shown


# Compression


def test_compression_runs_its_tests(monkeypatch):
    ran = []

    def run_python(root, *arguments):
        ran.append(arguments)
        return False, "1 failed"

    monkeypatch.setattr(compression, "run_python", run_python)
    ((path, found),) = compression.find_in_repo(Path("."))
    assert path == compression.TESTS[0] and found.code == "BINDER-PDF-001"
    assert found.context == "1 failed" and set(compression.TESTS) <= set(ran[0])
    root = Path(__file__).resolve().parents[4]
    assert all((root / name).is_file() for name in compression.TESTS)


def test_a_failed_pdftotext_is_an_error(tmp_path, monkeypatch):
    bad = tmp_path / "bad.pdf"
    bad.write_bytes(b"not a PDF")
    failed = SimpleNamespace(returncode=1, stdout="", stderr="May not be a PDF file")
    monkeypatch.setattr(built.subprocess, "run", lambda *a, **k: failed)
    with pytest.raises(RuntimeError, match="May not be a PDF file"):
        built.text_of(bad)
