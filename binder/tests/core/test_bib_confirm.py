"""``bib confirm`` keeps what a person read, and refuses a quotation without the title."""

import json

from binder.cli.core import bib_confirm
from binder.cli.core.bib_parser import compute_entry_hash

ENTRY = """@techreport{nilsson1984shakey,
  title = {Shakey the {Robot}},
  editor = {Nilsson, Nils J.},
  year = {1984},
}
"""
URL = "https://example.org/shakey.pdf"


def _repo(tmp_path):
    (tmp_path / "bibs").mkdir()
    (tmp_path / "bibs/references.bib").write_text(ENTRY, encoding="utf-8")
    (tmp_path / "bibs/manifest.json").write_text("{}\n", encoding="utf-8")
    return tmp_path


def test_records_quotation_and_lists_it(tmp_path):
    repo = _repo(tmp_path)
    words = "SHAKEY THE ROBOT\nTechnical Note 323, April 1984. Edited by: Nils J. Nilsson"
    ok, _ = bib_confirm.confirm_entry(repo, "nilsson1984shakey", URL, words, "scanned report")
    assert ok
    record = json.loads((repo / "bibs/manifest.json").read_text())["nilsson1984shakey"]
    assert record["entry_hash"] == compute_entry_hash(ENTRY)
    assert record["details"]["source"] == "confirmed_by_hand"
    assert record["details"]["checked_fields"] == ["title", "author", "year"]
    assert "\n" not in record["details"]["quotation"]
    assert [r["key"] for r in bib_confirm.confirmed_by_hand(repo)] == ["nilsson1984shakey"]


def test_refuses_without_title_address_or_entry(tmp_path):
    repo = _repo(tmp_path)
    for key, url, words in (
        ("nilsson1984shakey", URL, "Just a moment... Nilsson 1984"),
        ("nilsson1984shakey", "shakey.pdf", "Shakey the Robot"),
        ("nobody2000", URL, "Shakey the Robot"),
    ):
        assert not bib_confirm.confirm_entry(repo, key, url, words, "scanned report")[0]
    assert (repo / "bibs/manifest.json").read_text() == "{}\n"


def test_dry_run_writes_nothing(tmp_path):
    repo = _repo(tmp_path)
    ok, _ = bib_confirm.confirm_entry(
        repo, "nilsson1984shakey", URL, "Shakey the Robot", "scanned report", dry_run=True
    )
    assert ok and bib_confirm.confirmed_by_hand(repo) == []
