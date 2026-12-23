"""When a sync renames a citation key, the pages that cite it follow."""

import subprocess

import pytest

from binder.cli.core import bib_sync_preserve as sync

ENTRY = "@article{%s,\n  title = {Tail Latency at Scale},\n  author = {Dean, Jeff},\n  year = {2013},\n}\n"


@pytest.fixture
def repo(tmp_path, monkeypatch):
    """A repository whose books/references.bib is a symlink into bibs/, like this one."""
    root = tmp_path.resolve()
    for folder in ("bibs", "books/vol1"):
        (root / folder).mkdir(parents=True)
    (root / "bibs/references.bib").write_text(ENTRY % "old2013tail")
    (root / "books/references.bib").symlink_to("../bibs/references.bib")
    (root / "books/vol1/a.qmd").write_text("Tails matter [@old2013tail].\n")
    subprocess.run(["git", "init", "-q"], cwd=root, check=True)
    subprocess.run(["git", "add", "."], cwd=root, check=True)
    monkeypatch.setattr(sync, "REPO", root)
    monkeypatch.setattr(sync, "SHARED_BIB", root / "bibs/references.bib")

    def rename(bib):
        bib.write_text(bib.read_text().replace("old2013tail", "dean2013tail"))
        return subprocess.CompletedProcess([], 0, "", "")

    monkeypatch.setattr(sync, "_run_betterbib_sync", rename)
    monkeypatch.setattr(sync, "_run_bib_mechanical_fix", lambda bib: None)
    return root


@pytest.mark.parametrize("name", ["books/references.bib", "bibs/references.bib"])
@pytest.mark.parametrize("clean", [True, False])
def test_chapters_follow_a_renamed_key_or_nothing_changes(repo, monkeypatch, name, clean):
    result = subprocess.CompletedProcess([], 0 if clean else 1, "", "")
    monkeypatch.setattr(sync, "_run_bib_lint_check", lambda bib: result)
    assert sync.sync_one(repo / name) is clean
    key = "dean2013tail" if clean else "old2013tail"
    assert (repo / "books/vol1/a.qmd").read_text() == f"Tails matter [@{key}].\n"
    assert f"{{{key}," in (repo / "bibs/references.bib").read_text()
    assert (repo / "books/references.bib").is_symlink()
