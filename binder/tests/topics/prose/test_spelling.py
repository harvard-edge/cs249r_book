"""The spelling checks, with a stand-in for aspell and, if installed, the real one."""

import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from binder.topics.check import Page, run_check
from binder.topics.prose import aspell, spelling_prose, spelling_tikz

DIAGRAM = "Text.\n\\begin{tikzpicture}\n%s\n\\end{tikzpicture}\n"


@pytest.fixture
def unknown_words(monkeypatch):
    """Make aspell reject only words that contain "zz", and its separator."""

    def run(command, *, input, **options):
        unknown = [w for w in input.split() if "zz" in w.lower() or w == aspell._BREAK]
        return SimpleNamespace(stdout="\n".join(unknown))

    monkeypatch.setattr(subprocess, "run", run)


def test_words_are_returned_with_the_text_they_came_from(unknown_words):
    texts = ["good", "bazz Quzz", "", "fine\nfizz"]
    assert aspell.misspelled(texts, {"quzz"}) == [[], ["bazz"], [], ["fizz"]]
    assert aspell.misspelled([], set()) == []


@pytest.mark.parametrize(
    "line, words",
    [
        ("The *wozzrd* here.", ["wozzrd"]),
        ("Text [lizznk](bazz.png) and `cozzde` and $mazzth$.", ["lizznk"]),
        ("See @fig-bazz, [@bazz2020], and https://bazz.org.", []),
        ("![](images/bazz.png){#fig-bazz}", []),
        ("```\ncozzde\n```", []),
    ],
)
def test_only_prose_is_checked(unknown_words, line, words):
    found = list(spelling_prose.find(Page("a.qmd", f"---\ntitle: bazz\n---\n{line}\n")))
    assert [f.message for f in found] == ([f"Misspelled: {', '.join(words)}"] if words else [])
    assert all(f.line == 4 for f in found)


@pytest.mark.parametrize(
    "tikz, place",
    [
        ("\\node[draw] (a) at (0,0) {\\textbf{Gazzte}};", '\\node{...}: "\\textbf{Gazzte"'),
        ("\\draw (a) -- node[above] {Gazzte} (b);", 'node{...} in draw/path/fill: "Gazzte"'),
        ("% The gazzte", "% The gazzte"),
        ("\\def\\gazzte{1}", "\\def\\gazzte"),
        ("\\node {Gate};", None),
        ("\\node {blue!20};", None),
    ],
)
def test_diagram_text_is_checked(unknown_words, tikz, place):
    contexts = [f.context for f in spelling_tikz.find(Page("a.qmd", DIAGRAM % tikz))]
    assert place in contexts if place else not contexts


def test_a_missing_program_fails_the_run_instead_of_passing(monkeypatch):
    monkeypatch.setattr(shutil, "which", lambda program: None)
    result = run_check(
        spelling_prose.CHECK, [Path("a.qmd")], read_text=lambda p: "text", display_path=str)
    assert [issue.code for issue in result.issues] == ["aspell_missing"]
    assert result.files_checked == 0


@pytest.mark.skipif(shutil.which("aspell") is None, reason="aspell is not installed")
def test_with_aspell():
    assert aspell.misspelled(["the sequensse", "the sequence"], set()) == [["sequensse"], []]
