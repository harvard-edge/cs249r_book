"""The PDF names its version, and prints the MIT Press page only when asked."""

import importlib.util
from datetime import date
from pathlib import Path

import pytest

BOOKS = Path(__file__).resolve().parents[3] / "books"
spec = importlib.util.spec_from_file_location("write_edition", BOOKS / "shared/scripts/write_edition.py")
we = importlib.util.module_from_spec(spec)
spec.loader.exec_module(we)


def fake_git(tags="", tag_commit="aaa", head="bbb"):
    def git(*args):
        if args[0] == "tag":
            return tags
        return head if args[-1] == "HEAD" else tag_commit
    return git


@pytest.mark.parametrize("given", ["vol1-v0.8.4", "v0.8.4", "0.8.4"])
def test_release_version_wins(given):
    assert we.label(1, given) == "Version 0.8.4"


def test_bad_version_stops_the_build():
    with pytest.raises(SystemExit):
        we.label(1, "next")


def test_version_comes_from_the_newest_tag(monkeypatch):
    monkeypatch.setattr(we, "git", fake_git("vol1-v0.8.9\nvol1-v0.8.10\nvol1-v0.9.0-rc1"))
    assert we.label(1, "") == "Preview build after version 0.8.10"
    monkeypatch.setattr(we, "git", fake_git("vol1-v0.8.10", "ccc", "ccc"))
    assert we.label(1, "") == "Version 0.8.10"


def test_unreleased_volume_is_a_draft(monkeypatch):
    monkeypatch.setattr(we, "git", fake_git())
    assert we.draft_label('    doi: "v0.1.0-draft"\n') == "Draft 0.1.0, not yet released"
    assert we.draft_label('    doi: "v0.1.0"\n') == "Version 0.1.0 (Open Preview)"
    assert we.draft_label("") == "Draft, not yet released"
    assert we.label(4, "") == we.draft_label((BOOKS / "vol4/index.qmd").read_text(encoding="utf-8"))
    assert we.label(4, "") == "Version 0.1.0 (Open Preview)"


def test_only_drafts_carry_the_notice():
    day = date(2026, 12, 24)
    assert we.DRAFT_NOTICE in we.render(4, "Draft 0.1.0, not yet released", day, "abc", press=False)
    assert we.DRAFT_NOTICE not in we.render(4, "Version 0.1.0 (Open Preview)", day, "abc", press=False)
    assert we.DRAFT_NOTICE not in we.render(1, "Version 0.8.4", day, "abc", press=False)


def test_mit_press_file_loads_only_for_the_press_edition():
    day = date(2026, 12, 24)
    ours = we.render(1, "Version 0.8.4", day, "abc", press=False)
    assert "Version 0.8.4" in ours and "mit-press" not in ours
    press = we.render(1, "Version 0.8.4", day, "abc", press=True)
    assert "vol1/tex/mit-press.tex" in press and "0.8.4" not in press


def test_press_edition_needs_its_file():
    with pytest.raises(SystemExit):
        we.render(4, "Draft", date(2026, 12, 24), "", press=True)


def test_shared_front_pages_do_not_name_the_publisher():
    for tex in (BOOKS / "vol1/tex/frontmatter.tex", BOOKS / "vol2/tex/frontmatter.tex",
                BOOKS / "vol3/tex/frontmatter.tex", BOOKS / "vol4/tex/frontmatter.tex"):
        assert "MIT Press" not in tex.read_text(encoding="utf-8"), tex


@pytest.mark.parametrize("config", sorted((BOOKS / "config").glob("_quarto-pdf-vol*.yml")), ids=lambda p: p.stem)
def test_every_pdf_config_records_its_version(config):
    text = config.read_text(encoding="utf-8")
    assert "shared/scripts/write_edition.py" in text
    assert we.volume(text) == int(config.stem.split("vol")[1][0])
