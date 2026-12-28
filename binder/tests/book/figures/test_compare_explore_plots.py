"""The build names each interactive plot that changed since its review."""

import importlib.util
import json
import struct
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[4]
SCRIPT = ROOT / "books/shared/scripts/compare_explore_plots.py"
spec = importlib.util.spec_from_file_location("compare_explore_plots", SCRIPT)
plots = importlib.util.module_from_spec(spec)
spec.loader.exec_module(plots)

KEY = "vol4:fig-example"


def png(width: int, height: int, body: bytes = b"") -> bytes:
    """Return the parts of a PNG that the script reads."""
    header = struct.pack(">II", width, height)
    return b"\x89PNG\r\n\x1a\n" + struct.pack(">I", 13) + b"IHDR" + header + body


@pytest.fixture
def site(tmp_path):
    """Make a small build and its records, with one plot that matches its review."""
    folder, page = tmp_path / "explore", tmp_path / "build/vol4/ch/ch.html"
    (folder / "reviewed-plots").mkdir(parents=True)
    page.parent.mkdir(parents=True)
    page.write_text('<img src="other.png"><div id="fig-example"><img class="x" src="my%20plot.png"></div>')
    entry = {"source": "books/vol4/ch/ch.qmd", "figure_id": "fig-example", "volume": 4}
    (folder / "figure-registry.json").write_text(json.dumps({KEY: entry}))
    record = {"drawn_sha1": plots.sha1(png(1000, 500)), "width": 1000, "height": 500}
    (folder / "reviewed-plots/plots.json").write_text(json.dumps({KEY: record}))
    plot = page.parent / "my plot.png"
    plot.write_bytes(png(1000, 500))
    return tmp_path / "build", folder, plot


def test_an_unchanged_plot_passes(site):
    build, folder, _ = site
    assert plots.changed_plots(build, folder, exact=True) == []


def test_a_new_label_counts_only_where_plots_are_reviewed(site):
    build, folder, plot = site
    plot.write_bytes(png(1000, 501, b"new label"))
    assert plots.changed_plots(build, folder, exact=True) == [f"{KEY}: the drawing changed"]
    assert plots.changed_plots(build, folder, exact=False) == []


def test_a_new_size_counts_everywhere(site):
    build, folder, plot = site
    plot.write_bytes(png(1044, 500))
    expected = [f"{KEY}: its size went from 1000x500 to 1044x500"]
    assert plots.changed_plots(build, folder, exact=False) == expected


def test_a_build_without_the_chapter_passes(site, tmp_path):
    assert plots.changed_plots(tmp_path / "empty", site[1], exact=True) == []


def svg(name: str, width: float = 100, body: str = "") -> bytes:
    """Return a small drawing whose ID names change from build to build."""
    text = f'<svg viewBox="0 0 {width} 50"><g id="{name}"/><use href="#{name}"/>{body}</svg>'
    return text.encode()


def test_a_drawing_is_compared_without_its_id_names(site):
    build, folder, plot = site
    record = {"drawn_sha1": plots.art_sha1(svg("a")), "width": 100, "height": 50}
    (folder / "reviewed-plots/plots.json").write_text(json.dumps({KEY: record}))
    plot.write_bytes(svg("b"))
    assert plots.changed_plots(build, folder, exact=True) == []
    plot.write_bytes(svg("b", body="<path/>"))
    assert plots.changed_plots(build, folder, exact=True) == [f"{KEY}: the drawing changed"]
    plot.write_bytes(svg("b", width=104))
    assert len(plots.changed_plots(build, folder, exact=False)) == 1


def test_accepting_a_drawing_stores_it(site):
    build, folder, plot = site
    registry = json.loads((folder / "figure-registry.json").read_text())
    registry[KEY]["art_kind"] = "svg"
    (folder / "figure-registry.json").write_text(json.dumps(registry))
    plot.write_bytes(svg("a", body="<path/>"))
    plots.accept(build, KEY, folder)
    entry = json.loads((folder / "figure-registry.json").read_text())[KEY]
    assert (folder / "reviewed-plots/vol4/fig-example.svg").read_bytes() == plot.read_bytes()
    assert entry["art_structural_sha1"] == plots.art_sha1(plot.read_bytes())
    assert (entry["art_width"], entry["art_height"]) == (1200, 600)
    assert plots.changed_plots(build, folder, exact=True) == []


def test_every_interactive_plot_has_a_record():
    registry = json.loads((plots.FOLDER / "figure-registry.json").read_text())
    records = json.loads((plots.FOLDER / "reviewed-plots/plots.json").read_text())
    stored = {
        f"{file.parent.name}:{file.stem}": file
        for file in (plots.FOLDER / "reviewed-plots").glob("vol*/*.*")
    }
    assert set(records) == set(stored)
    assert set(records) >= {key for key, entry in registry.items() if entry["art_kind"] == "png"}
    for key, record in records.items():
        entry = registry[key]
        assert stored[key].suffix == f".{entry['art_kind']}"
        assert plots.sha1(stored[key].read_bytes()) == entry["art_sha1"]
        size = (record["width"], record["height"])
        assert plots.art_size(stored[key].read_bytes()) == size
        if entry["art_kind"] == "png":
            assert size == (entry["art_width"], entry["art_height"])
