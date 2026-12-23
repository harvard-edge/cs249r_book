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


def test_every_interactive_plot_has_a_record():
    registry = json.loads((plots.FOLDER / "figure-registry.json").read_text())
    records = json.loads((plots.FOLDER / "reviewed-plots/plots.json").read_text())
    assert set(records) == {key for key, entry in registry.items() if entry["art_kind"] == "png"}
    for key, record in records.items():
        entry = registry[key]
        stored = plots.FOLDER / f"reviewed-plots/vol{entry['volume']}/{entry['figure_id']}.png"
        size = (record["width"], record["height"])
        assert plots.png_size(stored.read_bytes()) == size == (entry["art_width"], entry["art_height"])
