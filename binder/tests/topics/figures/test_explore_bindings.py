"""Tests for the check that interactive figures match what was reviewed."""

import json
import shutil
from pathlib import Path

import pytest

from binder.cli.core.explore_figures import figure_svg_paths
from binder.topics.check import Page
from binder.topics.figures import explore_bindings
from binder.topics.figures.explore_bindings import CHECK, FOLDER, REGISTRY, REVIEWED_ART

REAL_BOOKS = explore_bindings.BOOKS


@pytest.fixture
def books(tmp_path: Path, monkeypatch) -> Path:
    """Copy the players' records and files, and every chapter that has a player."""
    copy = tmp_path.resolve() / "books"
    shutil.copytree(REAL_BOOKS / FOLDER, copy / FOLDER)
    for entry in json.loads((copy / REGISTRY).read_text()).values():
        real_chapter = REAL_BOOKS.parent / entry["source"]
        chapter = copy.parent / entry["source"]
        chapter.parent.mkdir(parents=True, exist_ok=True)
        if not chapter.exists():
            shutil.copy(real_chapter, chapter)
        if entry.get("art_kind") == "svg":
            for rel in figure_svg_paths(chapter.read_text(), entry["figure_id"]):
                real_svg = real_chapter.parent / rel
                if real_svg.is_file():
                    dst_svg = chapter.parent / rel
                    dst_svg.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy(real_svg, dst_svg)
    monkeypatch.setattr(explore_bindings, "BOOKS", copy)
    return copy


def check(books: Path, *names: str) -> list[tuple[str, str]]:
    files = [books / name for name in names] or sorted(books.glob("vol*/**/*.qmd"))
    pages = [Page(str(file.relative_to(books)), file.read_text(), file) for file in files]
    return [(page.path, found.message) for page, found in CHECK.find_across(pages)]


def first(books: Path) -> tuple[str, dict, str]:
    """Return the key and record of one enrolled figure, and its chapter."""
    key, entry = next(iter(json.loads((books / REGISTRY).read_text()).items()))
    return key, entry, entry["source"].removeprefix("books/")


def test_the_book_matches_its_records(books):
    assert check(books) == []


def test_an_edited_chapter_needs_a_review(books):
    key, _, name = first(books)
    chapter = books / name
    chapter.write_text(chapter.read_text() + "\nChanged example.\n")
    found = check(books, name)
    assert (name, f"{key} needs a review of the changed chapter and artwork") in found
    assert all("changed chapter" in message for _, message in found)


def test_an_edited_player_needs_a_review(books):
    key, entry, name = first(books)
    (books / FOLDER / entry["script"]).write_text("changed")
    assert (name, f"{key} needs a review of the changed player or data bundle") in check(
        books, name
    )


def test_a_figure_must_keep_its_enrollment_and_its_name(books):
    key, entry, name = first(books)
    chapter = books / name
    text = chapter.read_text()
    chapter.write_text(text.replace(f' data-explore-key="{key}"', ""))
    assert (name, f"{key} has a different figure enrollment") in check(books, name)
    chapter.write_text(text.replace("{#" + entry["figure_id"], "{#fig-renamed"))
    assert any("expected one exact figure wrapper" in message for _, message in check(books, name))


def test_reviewed_artwork_must_match_its_chapter(books):
    chapter = json.loads((books / REVIEWED_ART).read_text())["owning_source"]
    file = books.parent / chapter
    file.write_text(file.read_text() + "\n")
    paths = [path for path, _ in check(books, chapter.removeprefix("books/"))]
    assert REVIEWED_ART in paths


def test_a_missing_player_file_is_reported_at_the_registry(books):
    _, entry, name = first(books)
    (books / FOLDER / entry["script"]).unlink()
    assert [path for path, _ in check(books, name)] == [REGISTRY]


def test_chapters_without_players_pass(books):
    other = books / "vol1" / "other.qmd"
    other.write_text("# Other\n")
    assert check(books, "vol1/other.qmd") == []


def test_a_player_needs_the_plot_it_was_reviewed_with(books):
    registry = json.loads((books / REGISTRY).read_text())
    key, entry = next((k, e) for k, e in registry.items() if e["art_kind"] == "png")
    name = str(Path(entry["source"]).relative_to("books"))
    plot = books / FOLDER / f"reviewed-plots/vol{entry['volume']}/{entry['figure_id']}.png"
    plot.write_bytes(plot.read_bytes() + b"changed")
    assert f"{key} has a stored plot" in " ".join(message for _, message in check(books, name))
    plot.unlink()
    assert f"{key} has no stored plot" in " ".join(message for _, message in check(books, name))


def test_a_player_needs_the_svg_it_was_reviewed_with(books):
    registry = json.loads((books / REGISTRY).read_text())
    key, entry, rel = next(
        (k, e, paths[0])
        for k, e in registry.items()
        if e.get("art_kind") == "svg"
        for paths in [figure_svg_paths((books.parent / e["source"]).read_text(), e["figure_id"])]
        if paths
    )
    name = str(Path(entry["source"]).relative_to("books"))
    svg = (books.parent / entry["source"]).parent / rel
    svg.write_text(svg.read_text().replace("</svg>", '<g data-drift="1"/></svg>'))
    assert f"{key} has a chapter SVG ({rel})" in " ".join(
        message for _, message in check(books, name)
    )
    svg.unlink()
    assert f"{key} has no chapter SVG at {rel}" in " ".join(
        message for _, message in check(books, name)
    )


def test_a_tikz_drawing_needs_a_stored_copy(books):
    key = "vol1:fig-alexnet"
    entry = json.loads((books / REGISTRY).read_text())[key]
    name = str(Path(entry["source"]).relative_to("books"))
    drawing = books / FOLDER / f"reviewed-plots/vol1/{entry['figure_id']}.svg"
    drawing.write_bytes(drawing.read_bytes() + b"changed")
    assert f"{key} has a stored plot" in " ".join(message for _, message in check(books, name))
    drawing.unlink()
    assert f"{key} has no stored plot" in " ".join(message for _, message in check(books, name))
