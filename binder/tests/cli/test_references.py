"""`check references --scope hallucinator`, with the lookup in online databases replaced."""

import json
import subprocess
from types import SimpleNamespace

import pytest

from binder.cli.commands import _references

pytest.importorskip("bibtexparser")

REPORT = """Hallucinator reference check report
Verified: 0, Not found: 1, Author mismatch: 0, Error: 0, Total: 1
"""
BIB = r"""@article{good2020,
  title = {A Study of {Large} Training Systems},
  author = {Hébert, Ann and {Google Research} and Lee, Bo},
  doi = {10.1/good},
}
@misc{gone2021,
  title = {Paper That Nobody Ever Wrote},
  author = {Doe, Jo},
  url = {https://arxiv.org/abs/2101.00001v2},
}
@article{twin2020,
  title = {A Study of Large Training Systems},
  author = {Hébert, Ann and {Google Research} and Lee, Bo},
  doi = {10.1/good},
}
@book{short2019,
  title = {Too Short},
}
"""


@pytest.fixture
def lookup(tmp_path, monkeypatch):
    """The databases: ``answers`` has a status for a title, and ``asked`` the titles so far."""
    (tmp_path / "books").mkdir()
    (tmp_path / "books" / "references.bib").write_text(BIB, encoding="utf-8")
    state = SimpleNamespace(root=tmp_path, asked=[], references=[], answers={})

    def run(command, **options):
        reference = json.loads(command[-1])
        state.asked.append(reference["title"])
        state.references.append(reference)
        status = state.answers.get(reference["title"].split()[0], "verified")
        if status == "timeout":
            raise subprocess.TimeoutExpired(command, options["timeout"])
        if status == "crash":
            return subprocess.CompletedProcess(command, 1, "", "")
        return subprocess.CompletedProcess(command, 0, "a log line\n" + json.dumps([status, "DBLP", reference["title"]]))

    monkeypatch.setattr(_references, "Reference", lambda title, **kw: SimpleNamespace(
        title=title, **kw))
    monkeypatch.setattr(_references, "Validator", object)
    monkeypatch.setattr(_references.subprocess, "run", run)
    return state


def check(lookup, **options):
    console = SimpleNamespace(print=lambda *a, **k: None)
    return _references.check_references(lookup.root, options, console)


def found(result):
    return [(issue.file, issue.message) for issue in result.issues]


def test_what_is_looked_up(lookup):
    result = check(lookup)
    assert result.files_checked == 3 and result.issues == []  # not the short title
    first, second = lookup.references
    assert first == {
        "title": "A Study of Large Training Systems",
        "authors": ["Hebert", "Google Research", "Lee"],
        "doi": "10.1/good",
        "arxiv_id": None,
    }
    assert second["arxiv_id"] == "2101.00001v2"


@pytest.mark.parametrize(
    ("answer", "message"),
    [
        ("not_found", "Paper That Nobody Ever Wrote"),
        ("author_mismatch", "author_mismatch: Paper That Nobody Ever Wrote"),
        ("timeout", "error: Paper That Nobody Ever Wrote"),
        ("maybe", "error: Paper That Nobody Ever Wrote"),
        ("crash", "error: Paper That Nobody Ever Wrote"),
    ],
)
def test_an_entry_that_is_not_confirmed_is_reported(lookup, answer, message):
    lookup.answers["Paper"] = answer
    assert found(check(lookup)) == [("gone2021", message)]


def test_each_limited_run_goes_on_where_the_last_one_stopped(lookup):
    counts = [
        check(lookup, refs_limit=1, refs_skip_verified=True).files_checked for _ in range(3)
    ]
    assert counts == [2, 1, 0]  # the first answer is also for the twin
    assert lookup.asked == ["A Study of Large Training Systems", "Paper That Nobody Ever Wrote"]


def test_a_changed_entry_is_looked_up_again(lookup):
    check(lookup)
    lookup.asked.clear()
    bib = lookup.root / "books" / "references.bib"
    bib.write_text(BIB.replace("Doe, Jo", "Roe, Jo"), encoding="utf-8")
    check(lookup, refs_skip_verified=True)
    assert lookup.asked == ["Paper That Nobody Ever Wrote"]


def test_thorough_looks_up_verified_entries_again(lookup):
    check(lookup)
    check(lookup, refs_skip_verified=True, refs_thorough=True)
    assert len(lookup.asked) == 4


def test_a_damaged_cache_is_replaced(lookup):
    cache = lookup.root / ".references_verified.json"
    cache.write_text("{")
    check(lookup, refs_skip_verified=True)
    assert {key: entry["status"] for key, entry in json.loads(cache.read_text()).items()} == {
        "good2020": "verified", "gone2021": "verified", "twin2020": "verified"}


def test_a_report_can_choose_what_to_check_next(lookup):
    lookup.answers["Paper"] = "not_found"
    report = lookup.root / "report.txt"
    check(lookup, refs_output=str(report))
    assert "[gone2021] Paper That Nobody Ever Wrote" in report.read_text()
    links = (lookup.root / "report.txt.search-links.txt").read_text().splitlines()
    assert len(links) == 2 and "q=Paper+That+Nobody" in links[1]
    lookup.asked.clear()
    check(lookup, refs_only_from_report="report.txt")
    assert lookup.asked == ["Paper That Nobody Ever Wrote"]


def test_a_file_of_keys_chooses_what_to_check(lookup):
    (lookup.root / "keys.txt").write_text("good2020\n\n")
    check(lookup, refs_only_keys_file="keys.txt")
    assert lookup.asked == ["A Study of Large Training Systems"]


def test_entries_with_other_authors_are_both_looked_up(lookup):
    bib = lookup.root / "books" / "references.bib"
    first, twin, last = BIB.partition("@article{twin2020")
    bib.write_text(first + twin + last.replace("Lee, Bo", "Poe, Bo"), encoding="utf-8")
    assert check(lookup).files_checked == 3


@pytest.mark.parametrize(
    "answer", ["verified", '["verified"]', '["verified", "", "T"]\nlast', "1"]
)
def test_an_incomplete_answer_is_an_error(lookup, monkeypatch, answer):
    monkeypatch.setattr(
        _references.subprocess, "run",
        lambda command, **k: subprocess.CompletedProcess(command, 0, answer))
    assert [message[:6] for _, message in found(check(lookup))] == ["error:"] * 3


def test_a_key_in_an_empty_bibliography_is_an_error(lookup):
    (lookup.root / "books" / "references.bib").write_text("")
    (lookup.root / "keys.txt").write_text("good2020\n")
    assert [issue.file for issue in check(lookup, refs_only_keys_file="keys.txt").issues] == [
        "good2020"]


def test_each_chosen_twin_is_reported(lookup):
    (lookup.root / "keys.txt").write_text("good2020\ntwin2020\n")
    lookup.answers["A"] = "not_found"
    result = check(lookup, refs_only_keys_file="keys.txt")
    assert [issue.file for issue in result.issues] == ["good2020", "twin2020"]
    assert len(lookup.asked) == 1


def test_a_limit_below_one_is_an_error(lookup):
    for limit in (0, -1):
        assert check(lookup, refs_limit=limit).issues
    assert lookup.asked == []


@pytest.mark.parametrize("bib", ["", "@book{a,\n  title = {Too Short},\n}\n"])
def test_nothing_to_look_up_does_not_pass(lookup, bib):
    (lookup.root / "keys.txt").write_text("\n")
    assert check(lookup, refs_only_keys_file="keys.txt").issues
    (lookup.root / "books" / "references.bib").write_text(bib)
    report = lookup.root / "report.txt"
    assert check(lookup, refs_output=str(report)).issues and lookup.asked == []
    assert not report.exists()


@pytest.mark.parametrize("key", ["none2020", "[@good2020]"])
@pytest.mark.parametrize("others", ["good2020\n", ""])
def test_an_unknown_key_is_in_the_report(lookup, key, others):
    keys = others + key + "\n"
    (lookup.root / "keys.txt").write_text(keys)
    report = lookup.root / "report.txt"
    result = check(lookup, refs_only_keys_file="keys.txt", refs_output=str(report))
    assert [issue.file for issue in result.issues] == [key]
    again = check(lookup, refs_only_from_report=str(report))
    assert [issue.file for issue in again.issues] == [key]


def test_a_chosen_twin_is_checked_and_an_unknown_key_is_an_error(lookup):
    (lookup.root / "keys.txt").write_text("twin2020\nnone2020\n")
    result = check(lookup, refs_only_keys_file="keys.txt")
    assert result.files_checked == 1 and [issue.file for issue in result.issues] == ["none2020"]


def test_a_reported_entry_whose_title_is_now_too_short_is_an_error(lookup):
    (lookup.root / "report.txt").write_text(REPORT + "  [short2019] An older and longer title\n")
    [issue] = check(lookup, refs_only_from_report="report.txt").issues
    assert issue.file == "short2019" and "fewer than" in issue.message


def test_a_failed_twin_stays_in_the_report_of_a_full_check(lookup):
    lookup.answers["A"] = "not_found"
    report = lookup.root / "report.txt"
    assert len(check(lookup, refs_output=str(report)).issues) == 2 and len(lookup.asked) == 2
    bib = lookup.root / "books" / "references.bib"
    bib.write_text(BIB[BIB.index("@misc"):], encoding="utf-8")  # without good2020
    again = check(lookup, refs_only_from_report=str(report))
    assert [issue.file for issue in again.issues] == ["twin2020"]


def test_an_incomplete_report_is_an_error(lookup):
    (lookup.root / "report.txt").write_text(REPORT)
    [issue] = check(lookup, refs_only_from_report="report.txt").issues
    assert "incomplete" in issue.message


def test_the_last_answer_for_a_twin_counts(lookup):
    check(lookup)
    (lookup.root / "keys.txt").write_text("good2020\n")
    lookup.answers["A"] = "not_found"
    check(lookup, refs_only_keys_file="keys.txt")
    again = check(lookup, refs_skip_verified=True)
    assert [issue.file for issue in again.issues] == ["good2020", "twin2020"]
    lookup.answers.clear()
    check(lookup, refs_only_keys_file="keys.txt")
    assert check(lookup, refs_skip_verified=True).files_checked == 0


def test_only_a_report_can_be_replayed(lookup):
    report = lookup.root / "report.txt"
    lookup.answers["A"] = "not_found"
    check(lookup, refs_output=str(report))
    links = str(report) + ".search-links.txt"
    assert "not a report" in check(lookup, refs_only_from_report=links).issues[0].message
    lookup.answers.clear()
    check(lookup, refs_output=str(report))
    assert check(lookup, refs_only_from_report=str(report)).issues == []  # it lists no failures


def test_an_entry_removed_since_the_report_is_settled(lookup):
    (lookup.root / "report.txt").write_text(REPORT + "  [removed2020] A title\n")
    assert check(lookup, refs_only_from_report="report.txt").issues == []


@pytest.mark.parametrize(
    "options",
    [
        {"refs_only_from_report": "none.txt"},
        {"refs_only_keys_file": "none.txt"},
        {"refs_file": ["none.bib"]},
    ],
)
def test_a_missing_file_is_an_error(lookup, options):
    [issue] = check(lookup, **options).issues
    assert "not found" in issue.message.lower() and lookup.asked == []


def test_without_the_package_nothing_passes(lookup, monkeypatch):
    monkeypatch.setattr(_references, "Reference", None)
    [issue] = check(lookup).issues
    assert "pip install hallucinator" in issue.message
