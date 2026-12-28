"""An outline edit leaves a figure's fingerprint alone, and an edit to the chapter does not."""

import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

from binder.cli.core.explore_figures import normalized_source, reviewed_source, sha1, without_contracts

ROOT = Path(__file__).resolve().parents[4]
BOOKS = ROOT / "books"
FILTERS = (
    BOOKS / "_extensions/mlsysbook-ext/figure-explore/figure-explore.lua",
    BOOKS / "shared/filters/reviewed_figure_assets.lua",
)
BLOCK = "<!-- # SECTION CONTRACT\nQuestion: >-\n  {}\nTeaches:\n  - One idea\n-->\n\n"
CHAPTER = "## Memory {{#sec-memory}}\n\n{}The model needs 32 GB.\n\n<!-- a note -->\n"
EDGES = [
    CHAPTER.format(BLOCK.format("What fills memory?")),
    CHAPTER.format(BLOCK.format("What fills memory?").rstrip("\n") + "\n"),
    CHAPTER.format(BLOCK.format("One?") + BLOCK.format("Two?")),
    "Text\n\n\n" + BLOCK.format("What?") + "\n\nText with no final newline",
    "Text\n" + BLOCK.format("What?").rstrip("\n"),
    "",
]


def test_an_outline_edit_needs_no_review():
    bare = CHAPTER.format("")
    for question in ("What fills memory?", "Where does the memory go?"):
        assert reviewed_source(CHAPTER.format(BLOCK.format(question))) == bare


def test_a_chapter_edit_needs_a_review():
    chapter = CHAPTER.format(BLOCK.format("What fills memory?"))
    assert reviewed_source(chapter) != reviewed_source(chapter.replace("32 GB", "64 GB"))
    assert reviewed_source(chapter) != reviewed_source(chapter.replace("a note", "another note"))


def test_enrolling_a_figure_keeps_the_outline():
    chapter = CHAPTER.format(BLOCK.format("What fills memory?"))
    assert normalized_source(chapter) == chapter


@pytest.mark.skipif(not shutil.which("quarto"), reason="Quarto required to run the Lua filters")
@pytest.mark.parametrize("filter_file", FILTERS, ids=lambda file: file.stem)
def test_the_website_uses_the_same_rule(tmp_path, filter_file):
    registry = json.loads((FILTERS[0].parent / "figure-registry.json").read_text())
    texts = EDGES + [(ROOT / s).read_text() for s in sorted({e["source"] for e in registry.values()})]
    for number, text in enumerate(texts):
        (tmp_path / f"{number}.txt").write_bytes(text.encode())
    function = re.search(r"^local function without_contracts.*?^end$", filter_file.read_text(), re.M | re.S)
    script = tmp_path / "digests.lua"
    script.write_text(
        f"{function[0]}\nfor n = 0, {len(texts) - 1} do\n"
        f"  local f = io.open('{tmp_path}/' .. n .. '.txt', 'rb'); local t = f:read('*a'); f:close()\n"
        "  print(pandoc.utils.sha1(without_contracts(t)))\nend\n"
    )
    run = subprocess.run(["quarto", "pandoc", "lua", str(script)], capture_output=True, text=True, check=True)
    assert run.stdout.split() == [sha1(without_contracts(text).encode()) for text in texts]
