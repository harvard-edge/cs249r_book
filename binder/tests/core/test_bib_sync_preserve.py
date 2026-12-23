"""When a sync renames a citation key, the pages that cite it follow."""

import subprocess

import pytest

from binder.cli.core import bib_sync_preserve as sync
from binder.cli.core.bib_mechanical import apply_mechanical_fixes_to_text
from binder.cli.core.bib_parser import parse_bib

ENTRY = "@article{%s,\n  title = {Tail Latency at Scale},\n  author = {Dean, Jeff},\n  journal = {Communications of the ACM},\n  year = {2013},\n}\n"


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


def review(old, new, **options):
    """Compare the entries of two bibliographies; return the renames that are accepted."""
    _, renames, _ = sync._review_entry_pairs(parse_bib(old)[0], parse_bib(new)[0], **options)
    return [(rename.old, rename.new) for rename in renames]


def paper(key, *, title="Energy Models of Machines", doi="", journal="Nature"):
    fields = {"title": title, "author": "Doe, Jane", "journal": journal, "year": "2020", "doi": doi}
    return f"@article{{{key},\n" + "".join(f"  {k} = {{{v}}},\n" for k, v in fields.items() if v) + "}\n"


def test_an_entry_is_replaced_only_by_the_same_work():
    old = paper("a", doi="10.1234/a")
    assert review(old, paper("b", doi="10.1234/a")) == [("a", "b")]
    assert review(old, paper("b", title="Energy Models of Neurons", doi="10.1234/b")) == []
    # A preprint that is now published.
    assert review(paper("a", doi="10.48550/arXiv.1"), paper("b", doi="10.1234/a")) == [("a", "b")]
    # arXiv holds more than one paper.
    archive = "@misc{%s, title = {%s}, archiveprefix = {arXiv}, year = {%s}}"
    assert not sync._same_work(
        parse_bib(archive % ("a", "Tails", 2020))[0][0], parse_bib(archive % ("b", "Chips", 2021))[0][0]
    )


def test_an_incomplete_entry_is_not_accepted():
    assert review(paper("a"), paper("b", journal=""), entry_validator=lambda entry: [
        type("Fault", (), {"severity": "error", "message": "no DOI"})
    ]) == []


def test_a_key_is_given_out_once_across_batches():
    reserved = set()
    assert review(paper("a"), paper("same"), reserved_keys=reserved) == [("a", "same")]
    assert review(paper("b"), paper("same"), reserved_keys=reserved) == []


@pytest.mark.parametrize(
    "text, renamed",
    [
        ("[-@old]", "[-@new]"),
        ("See @old.", "See @new."),
        ("[@old; @old, p. 3]", "[@new; @new, p. 3]"),
        ("@old+test @older @old:b me@old", "@old+test @older @old:b me@old"),
    ],
)
def test_keys_are_read_as_pandoc_reads_them(text, renamed):
    assert sync._replace_qmd_md(text, [sync.Rename("old", "new")]) == renamed


def test_text_between_entries_is_kept():
    text = "% Top\n@string{n = {Nature}}\n" + paper("a") + "\n% Part two\n" + paper("b") + "\n% End\n"
    result = apply_mechanical_fixes_to_text(text)
    assert all(part in result for part in ("% Top\n@string{n = {Nature}}\n@", "% Part two\n@", "\n% End\n"))
    assert apply_mechanical_fixes_to_text(result) == result
