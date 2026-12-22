"""The loop that runs a check, and the caption baseline it applies."""

from pathlib import Path

import pytest

from binder.cli.core import captions
from binder.topics.check import Check, Finding, run_check, run_repo_check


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


def test_a_volume_check_sees_the_whole_volume_but_reports_only_the_chosen_pages(tmp_path):
    for name in ("vol1/a.qmd", "vol1/b.qmd", "vol1/frontmatter/c.qmd", "vol2/d.qmd"):
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text("text")

    def find_in_volume(pages, volume):
        for page in pages:
            yield page, Finding(1, "seen", " ".join(other.path for other in volume))

    check = Check(
        "g", "c", "report", "what", find_in_volume=find_in_volume, skip=("/frontmatter/",))
    result = run_check(
        check,
        [tmp_path / "vol1/a.qmd", tmp_path / "vol2/d.qmd"],
        read_text=Path.read_text,
        display_path=lambda file: file.relative_to(tmp_path).as_posix(),
    )
    assert [(issue.file, issue.message) for issue in result.issues] == [
        ("vol1/a.qmd", "vol1/a.qmd vol1/b.qmd"),
        ("vol2/d.qmd", "vol2/d.qmd"),
    ]


def test_an_unreadable_file_is_reported_and_the_rest_are_checked(tmp_path):
    (tmp_path / "a.json").write_bytes(b"\xff")
    (tmp_path / "b.json").write_text("text")
    check = Check(
        "g", "c", "report", "what", find=lambda page: [Finding(1, "seen", "")], suffix=".json")
    result = run_check(
        check,
        sorted(tmp_path.iterdir()),
        read_text=lambda file: file.read_text(encoding="utf-8"),
        display_path=lambda file: file.name,
    )
    assert [(issue.file, issue.code) for issue in result.issues] == [
        ("a.json", "checker_error"),
        ("b.json", "seen"),
    ]


def test_a_check_needs_exactly_one_function():
    with pytest.raises(ValueError):
        Check("g", "c", "report", "what it does")


def test_a_repository_check_says_when_its_program_is_missing(tmp_path):
    check = Check(
        "g", "c", "report", "what it does", find_in_repo=lambda root: [], needs="no-such-program"
    )
    result = run_repo_check(check, tmp_path)
    assert result.files_checked == 0
    assert "no-such-program" in result.issues[0].message
