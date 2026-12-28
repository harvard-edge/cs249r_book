#!/usr/bin/env python3
"""
Post-render notice: name the interactive plots that changed since their review.

WHY THIS EXISTS
---------------
Some matplotlib and TikZ figures have a "Step through" player that draws on top of the plot. The
player uses a stored copy of the plot, kept in ``figure-explore/reviewed-plots``, because the same
code draws slightly different pictures on macOS and on the Linux machine that publishes the
site. If someone then edits the plot, the Diagram tab shows the new one and the Step through tab
still shows the old one. The commit hook reads only the chapter, so it cannot see this.

This script compares each plot in the build with the one that was reviewed. On macOS, where
the plots are reviewed, any change counts. Elsewhere the fonts differ, so only a change of
more than 2 percent in the size counts.

It prints a warning and does not stop the build, since a new matplotlib or font can also
change a plot.

USAGE
-----
1. Post-render hook: Quarto passes the build in ``QUARTO_PROJECT_OUTPUT_DIR``.
2. By hand: ``python3 shared/scripts/compare_explore_plots.py <build-dir>``.
3. After comparing the player with the new plot, and correcting it if needed, store the plot:
   ``python3 shared/scripts/compare_explore_plots.py <build-dir> --accept vol4:fig-03-example``.
   This needs macOS and Pillow.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import struct
import sys
from pathlib import Path
from urllib.parse import unquote

BOOKS = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(BOOKS.parent))

from binder.cli.core.explore_figures import structural_svg  # noqa: E402

FOLDER = BOOKS / "_extensions/mlsysbook-ext/figure-explore"
SIZE_TOLERANCE = 0.02


def sha1(data: bytes) -> str:
    return hashlib.sha1(data).hexdigest()


def png_size(data: bytes) -> tuple[int, int]:
    """Return the width and height in a PNG's header."""
    return struct.unpack(">II", data[16:24])


def art_size(data: bytes) -> tuple[float, float]:
    """Return the width and height of a PNG, or of an SVG's viewBox."""
    if data.startswith(b"\x89PNG"):
        return png_size(data)
    box = re.search(rb"""\bviewBox=["']([^"']+)["']""", data).group(1).split()
    return float(box[2]), float(box[3])


def art_sha1(data: bytes) -> str:
    """Return a PNG's digest, or an SVG's digest without its metadata and ID names."""
    return sha1(data) if data.startswith(b"\x89PNG") else structural_svg(data)


def built_plot(build: Path, entry: dict) -> Path | None:
    """Return the plot that the build drew for a figure, or None if its page is not there."""
    page = build / Path(entry["source"]).relative_to("books").with_suffix(".html")
    if not page.exists():
        return None
    html = page.read_text(encoding="utf-8")
    start = html.find(f'id="{entry["figure_id"]}"')
    image = re.search(r'<img\b[^>]*?\bsrc="([^"]+)"', html[start:]) if start >= 0 else None
    plot = page.parent / unquote(image.group(1)) if image else None
    return plot if plot and plot.is_file() else None


def difference(drawn: bytes, reviewed: dict, exact: bool) -> str | None:
    """Say how a drawn plot differs from the reviewed one, or return None."""
    if art_sha1(drawn) == reviewed["drawn_sha1"]:
        return None
    width, height = art_size(drawn)
    old_width, old_height = reviewed["width"], reviewed["height"]
    if (
        abs(width - old_width) > SIZE_TOLERANCE * old_width
        or abs(height - old_height) > SIZE_TOLERANCE * old_height
    ):
        return f"its size went from {old_width}x{old_height} to {width}x{height}"
    return "the drawing changed" if exact else None


def changed_plots(build: Path, folder: Path = FOLDER, exact: bool | None = None) -> list[str]:
    """Return one line for each interactive plot in the build that needs a new review."""
    exact = sys.platform == "darwin" if exact is None else exact
    registry = json.loads((folder / "figure-registry.json").read_text(encoding="utf-8"))
    reviewed = json.loads((folder / "reviewed-plots/plots.json").read_text(encoding="utf-8"))
    lines = []
    for key, record in reviewed.items():
        plot = built_plot(build, registry[key])
        change = difference(plot.read_bytes(), record, exact) if plot else None
        if change:
            lines.append(f"{key}: {change}")
    return lines


def fewer_colors(drawn: bytes) -> bytes:
    """Return a plot in 256 colors, which keep its look at under half the size."""
    from io import BytesIO

    from PIL import Image

    small = BytesIO()
    picture = Image.open(BytesIO(drawn)).convert("RGB")
    picture.quantize(256, dither=Image.Dither.NONE).save(small, "PNG", optimize=True)
    return small.getvalue()


def accept(build: Path, key: str, folder: Path = FOLDER) -> None:
    """Store the build's plot as the reviewed one, and record it."""
    registry_file = folder / "figure-registry.json"
    plots_file = folder / "reviewed-plots/plots.json"
    registry = json.loads(registry_file.read_text(encoding="utf-8"))
    plots = json.loads(plots_file.read_text(encoding="utf-8")) if plots_file.exists() else {}
    entry = registry[key]
    plot = built_plot(build, entry)
    if plot is None:
        raise SystemExit(f"{key}: the build has no plot for this figure")
    drawn = plot.read_bytes()
    kind = entry["art_kind"]
    width, height = art_size(drawn)
    if kind == "svg":
        small = drawn
        # The registry records an SVG at 1200 pixels wide.
        entry.update(
            art_structural_sha1=art_sha1(drawn),
            art_width=1200,
            art_height=round(1200 * height / width),
        )
    else:
        small = fewer_colors(drawn)
        entry.update(art_width=width, art_height=height)
    stored = folder / f"reviewed-plots/vol{entry['volume']}/{entry['figure_id']}.{kind}"
    stored.parent.mkdir(parents=True, exist_ok=True)
    stored.write_bytes(small)
    entry["art_sha1"] = sha1(small)
    plots[key] = {"drawn_sha1": art_sha1(drawn), "width": width, "height": height}
    plots_file.write_text(json.dumps(dict(sorted(plots.items())), indent=2) + "\n", encoding="utf-8")
    registry_file.write_text(
        json.dumps(registry, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Compare interactive plots with their review.")
    parser.add_argument("build", nargs="?", default=os.environ.get("QUARTO_PROJECT_OUTPUT_DIR"))
    parser.add_argument("--accept", nargs="+", metavar="KEY", default=[])
    args = parser.parse_args()
    if not args.build:
        parser.error("name the build folder")
    build = Path(args.build)
    if not build.is_absolute() and not build.exists():
        build = BOOKS / build
    if args.accept:
        if sys.platform != "darwin":
            parser.error("--accept needs macOS, where the plots are reviewed")
        for key in args.accept:
            accept(build, key)
            print(f"stored {key}")
        return 0
    lines = changed_plots(build)
    if lines:
        print("⚠️  Interactive plots that changed since their review:")
        for line in lines:
            print(f"   {line}")
        print("   Compare each player with its new plot, then store it with --accept.")
    else:
        print("✅ Interactive plots match their review.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
