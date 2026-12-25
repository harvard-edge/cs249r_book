"""The four volumes share one folder layout (docs/REPO_LAYOUT.md)."""
from pathlib import Path
import re
import subprocess

import pytest

ROOT = Path(__file__).resolve().parents[3]
VOLUMES = ("vol1", "vol2", "vol3", "vol4")
FOLDERS = {"frontmatter", "parts", "backmatter", "covers", "styles", "tex"}
FRONTMATTER = {"about.qmd", "acknowledgements.qmd", "ai_use.qmd", "author_note.qmd", "dedication.qmd",
               "notation.qmd", "images/svg/chapter_dependency_map.svg", "images/tikz/chapter_dependency_map.tex"}
BACKMATTER = {"glossary/glossary.qmd", "references.qmd"}
STYLES = {"dark-mode.scss", "epub.css", "style.scss"}
# Files outside the shared layout, used by one volume.
EXTRA = {"vol4": {"image-sources.yml"}}
CHAPTER = re.compile(r"(\d\d)_(\w+)")


def tracked(volume, root="books"):
    base = f"{root}/{volume}/"
    names = subprocess.run(["git", "ls-files", base], cwd=ROOT, check=True, capture_output=True, text=True).stdout
    return {line.removeprefix(base) for line in names.splitlines()}


@pytest.mark.parametrize("volume", VOLUMES)
def test_top_level(volume):
    top = {name.split("/")[0] for name in tracked(volume)}
    rest = {name for name in top if not CHAPTER.fullmatch(name)}
    assert rest - EXTRA.get(volume, set()) == FOLDERS | {"index.qmd", "README.md", "studysheets.qmd"}


@pytest.mark.parametrize("volume", VOLUMES)
def test_shared_files(volume):
    files = tracked(volume)
    expected = ({f"frontmatter/{n}" for n in FRONTMATTER} | {f"backmatter/{n}" for n in BACKMATTER}
                | {f"styles/{n}" for n in STYLES} | {"parts/summaries.yml"})
    assert expected <= files
    backmatter = {n.split("/")[1] for n in files if n.startswith("backmatter/")}
    assert backmatter - {"backmatter_pins.yml"} == {"appendix", "glossary", "references.qmd"}
    assert any(re.fullmatch(r"backmatter/appendix/[a-z0-9_]+\.qmd", n) for n in files)
    assert not any("/appendix_" in n for n in files)
    assert all(n.endswith("_principles.qmd") for n in files if re.fullmatch(r"parts/[^/]+\.qmd", n))


@pytest.mark.parametrize("volume", VOLUMES)
def test_chapters(volume):
    files = tracked(volume)
    sheet_files = tracked(volume, root="studysheets")
    chapters = sorted({n.split("/")[0] for n in files if CHAPTER.fullmatch(n.split("/")[0])})
    assert [int(c[:2]) for c in chapters] == list(range(1, len(chapters) + 1))
    for chapter in chapters:
        name = CHAPTER.fullmatch(chapter)[2]
        for required in (f"{chapter}.qmd", f"{name}_concepts.yml"):
            assert f"{chapter}/{required}" in files
        for required_sheet in (f"{name}_studysheet.tex", f"{name}_studysheet_numbers.py"):
            assert f"{chapter}/{required_sheet}" in sheet_files
