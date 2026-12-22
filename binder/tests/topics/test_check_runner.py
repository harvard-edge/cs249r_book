"""The loop that runs a check, and the caption baseline it applies."""

from pathlib import Path

import pytest

from binder.cli.core import captions
from binder.topics.check import Check, Finding, run_check


def _run(find, files=("a.qmd",), **options):
    check = Check("g", "c", "report", "what it does", find, **options)
    return run_check(check, [Path(f) for f in files], read_text=lambda p: "text", display_path=str)


def _two_findings(page):
    yield Finding(1, "bad", "first")
    yield Finding(2, "bad", "second")


def test_findings_become_issues_with_the_page_path():
    result = _run(_two_findings)
    assert [(i.file, i.line) for i in result.issues] == [("a.qmd", 1), ("a.qmd", 2)]
    assert (result.name, result.files_checked) == ("report", 1)


def test_exempt_pages_are_skipped():
    result = _run(_two_findings, ("vol1/frontmatter/a.qmd",), skip=("/frontmatter/",))
    assert result.issues == []


def test_a_crash_fails_the_run_instead_of_passing_the_page():
    def crash(page):
        yield Finding(1, "bad", "found before the crash")
        raise ValueError("boom")

    result = _run(crash)
    assert [issue.code for issue in result.issues] == ["bad", "checker_error"]
    assert "boom" in result.issues[-1].message


def test_baseline_forgives_only_the_recorded_number(monkeypatch):
    monkeypatch.setattr(captions, "load_baseline", lambda: {"rule": {"a.qmd": 1}})
    result = _run(_two_findings, ("a.qmd", "b.qmd"), baseline="rule")
    assert [(i.file, i.line) for i in result.issues] == [("a.qmd", 2), ("b.qmd", 1), ("b.qmd", 2)]


def _run_across(find_across):
    check = Check("g", "c", "report", "what it does", find_across=find_across)
    files = [Path("a.qmd"), Path("b.qmd")]
    return run_check(check, files, read_text=lambda p: "text", display_path=str)


def test_a_check_can_compare_pages():
    result = _run_across(lambda pages: [(pages[1], Finding(3, "bad", "same as a.qmd"))])
    assert [(issue.file, issue.line) for issue in result.issues] == [("b.qmd", 3)]


def test_a_crash_while_comparing_pages_fails_the_run():
    result = _run_across(lambda pages: pages[5])
    assert [issue.code for issue in result.issues] == ["checker_error"]


def test_a_check_needs_exactly_one_function():
    with pytest.raises(ValueError):
        Check("g", "c", "report", "what it does")
