"""The ``binder notation`` command."""

import json
import shutil

import pytest

from binder.cli.commands import notation
from binder.cli.core.project_config import default_repo_root

ROOT = default_repo_root()
CHAPTER = ROOT / "books/vol1/01_introduction/01_introduction.qmd"
MACROS = {"\\Devices": "N", "\\Link": "\\beta", "\\Decode": "T_{\\text{decode}}"}

needs_katex = pytest.mark.skipif(
    not (shutil.which("node") and (ROOT / "binder/tools/notation/node_modules/katex").exists()),
    reason="needs Node and `npm ci` in binder/tools/notation",
)


@pytest.fixture
def page(tmp_path, monkeypatch):
    """A page in an otherwise empty repository."""
    monkeypatch.setattr(notation, "default_repo_root", lambda: tmp_path.resolve())
    path = tmp_path / "books" / "a.qmd"
    path.parent.mkdir()
    path.write_text("## Cost\n\nSend $N$ bytes.\n", encoding="utf-8")
    return path


def test_help_and_wrong_arguments(capsys):
    assert notation.run([]) and notation.run(["help"])
    assert "notation report" in capsys.readouterr().out
    assert not notation.run(["report"])
    assert not notation.run(["nonsense"])


def test_a_chapter_without_raw_symbols_passes(capsys):
    assert notation.run(["report", str(CHAPTER)])
    assert "0 raw symbol(s)" in capsys.readouterr().out


def test_report_assign_and_apply(page, tmp_path, capsys):
    assert not notation.run(["report", str(page)])
    assert "[letter]" in capsys.readouterr().out
    assert not notation.run(["report", "--json", str(page)])
    [report] = json.loads(capsys.readouterr().out)
    assert (report["file"], report["raw_symbols"]) == ("books/a.qmd", 1)

    glossary, assignments = tmp_path / "glossary.json", tmp_path / "assignments.json"
    row = {"symbol": "N", "macro": "DataVolume", "lines": [3]}
    glossary.write_text(json.dumps({"rows": [row]}), encoding="utf-8")
    assert notation.run(["assign", str(glossary), str(page)])
    chosen = json.loads(capsys.readouterr().out)["assignments"]
    assignments.write_text(json.dumps(chosen), encoding="utf-8")
    assert notation.run(["apply", str(assignments), str(page)])
    assert page.read_text(encoding="utf-8") == "## Cost\n\nSend $\\DataVolume$ bytes.\n"


def test_find_lists_the_best_match_first(capsys):
    assert notation.run(["find", "peak", "rate"])
    assert "\\PeakRate " in capsys.readouterr().out


def test_concordance_shows_every_use(capsys):
    assert notation.run(["concordance", "PeakRate", "--json"])
    found = json.loads(capsys.readouterr().out)
    assert found["macro"] == "PeakRate" and found["meaning"] and len(found["uses"]) > 10


def differences(before, after, macros=MACROS):
    return notation.differences(before, after, "a.qmd", MACROS, macros)


@needs_katex
def test_macros_that_render_the_same_are_not_a_difference():
    before = "Ring $2(N-1)\\beta$ and $T_{\\text{decode}}$ and $x^\\beta$."
    after = "Ring $2(\\Devices-1)\\Link$ and $\\Decode$ and $x^{\\Link}$."
    assert differences(before, after) == []


@needs_katex
@pytest.mark.parametrize(
    "before, after",
    [
        ("$\\frac{a}{b}$", "$\\frac{ab}{}$"),
        ("$x^{10}$", "$x^10$"),
        ("$\\text{a b}$", "$\\text{ab}$"),
        ("$2(N-1)$", "$2(\\Devices+1)$"),
        ("$x_{t}$", "$x$"),
        ("$x$", "Nothing."),
    ],
)
def test_a_change_in_rendering_is_found(before, after):
    assert len(differences(before, after)) == 1


@needs_katex
def test_a_changed_registry_entry_is_found():
    assert differences("$\\Link$", "$\\Link$", dict(MACROS, **{"\\Link": "\\gamma"}))
