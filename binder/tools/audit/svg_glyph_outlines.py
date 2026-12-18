#!/usr/bin/env python3
"""Rebuild the trusted glyph outlines for matplotlib SVGs that registry pins guard.

matplotlib writes text in an SVG as outlined glyphs (``<path id="Font-xx">``)
after an XML comment holding the text. A registry pin on that comment guards
the drawing only if the outlines are the font's own. This script renders the
comment text of every pinned SVG with the font files given on the command
line, using matplotlib's SVG backend, and records a SHA-1 of each glyph's
whitespace-normalized path data, and each label's glyph sequence and x
offsets, in ``binder/tools/audits/svg_glyph_outlines.json``.
``registry_pins.py --check`` compares the committed outlines with that table,
so the check itself needs no font (2026-12-18, Codex gate 20 S2-4: replacing
the outline of "0" with that of "3" used to pass).

Usage (from the repo root, with the font files the SVGs were drawn with):

    python3 binder/tools/audit/svg_glyph_outlines.py \\
        --font /usr/local/texlive/2026/texmf-dist/fonts/opentype/public/tex-gyre/texgyreheros-regular.otf \\
        --write

Without --write it reports whether the committed table matches the fonts.
"""

from __future__ import annotations

import argparse
import hashlib
import html
import io
import json
import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
PINS_PATH = REPO_ROOT / "binder" / "tools" / "audits" / "registry_pins.yaml"
TABLE_PATH = REPO_ROOT / "binder" / "tools" / "audits" / "svg_glyph_outlines.json"
_PATH_DEF = re.compile(r'<path id="([^"]+)"(?: d="([^"]*)")?')
sys.path.insert(0, str(Path(__file__).resolve().parent))
from registry_pins import svg_text_labels  # noqa: E402  (the checker's own parser)


def outline_hash(path_data: str) -> str:
    """SHA-1 of path data with whitespace collapsed (the repo strips trailing spaces)."""
    return hashlib.sha1(" ".join(path_data.split()).encode("utf-8")).hexdigest()


def pinned_svgs() -> list[Path]:
    """Every SVG that a registry pin guards through a matplotlib text comment."""
    import yaml

    pins = yaml.safe_load(PINS_PATH.read_text(encoding="utf-8"))["pins"]
    return sorted({REPO_ROOT / p["file"] for p in pins if p["file"].endswith(".svg") and "<!--" in p["quote"]})


def render(texts: list[str], font_files: list[str]) -> tuple[dict[str, str], dict[str, list]]:
    """Glyph outlines and label layouts for ``texts`` drawn in each font with matplotlib's SVG backend.

    Returns glyph id -> path data, and label -> [[glyph id, x offset], ...]
    for the first font that draws the label (offsets are in font units, so
    they do not depend on the font size).
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.font_manager import FontProperties

    plt.rcParams["svg.fonttype"] = "path"
    outlines: dict[str, str] = {}
    layouts: dict[str, list] = {}
    for font in font_files:
        fig = plt.figure(figsize=(4, 4))
        for i, text in enumerate(texts):
            fig.text(0.05, 0.02 + (i % 40) * 0.024, text, fontproperties=FontProperties(fname=font))
        buffer = io.StringIO()
        fig.savefig(buffer, format="svg")
        plt.close(fig)
        outlines.update(dict(_PATH_DEF.findall(buffer.getvalue())))
        labels, problem = svg_text_labels(buffer.getvalue())
        if problem:
            raise SystemExit(f"matplotlib wrote an SVG the checker rejects: {problem}")
        for text, glyphs, _ in labels:
            layouts.setdefault(text, [[g, round(x, 6)] for g, x in glyphs])
    return outlines, layouts


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--font", action="append", required=True, help="font file the SVG text was drawn with")
    ap.add_argument("--write", action="store_true", help="write the table instead of comparing")
    args = ap.parse_args(argv)

    texts, used = [], set()
    for svg_path in pinned_svgs():
        labels, problem = svg_text_labels(svg_path.read_text(encoding="utf-8"))
        if problem:
            print(f"{svg_path.relative_to(REPO_ROOT)}: {problem}")
            return 1
        for label, glyphs, _ in labels:
            texts.append(label)
            used |= {g for g, _ in glyphs}
    rendered, layouts = render(sorted(set(texts)), args.font)
    missing = sorted(g for g in used if g not in rendered)
    if missing:
        print(f"glyphs not produced by the given fonts: {missing}")
        return 1
    table = {"glyphs": {g: outline_hash(rendered[g]) for g in sorted(used)},
             "labels": {t: layouts[t] for t in sorted(set(texts))}}
    if args.write:
        TABLE_PATH.write_text(json.dumps(table, indent=1, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"wrote {len(table['glyphs'])} glyph outlines and {len(table['labels'])} label layouts "
              f"to {TABLE_PATH.relative_to(REPO_ROOT)}")
        return 0
    committed = json.loads(TABLE_PATH.read_text(encoding="utf-8"))
    differ = sorted(k for part in ("glyphs", "labels") for k in table[part]
                    if committed.get(part, {}).get(k) != table[part][k])
    print(f"{len(table['glyphs'])} glyphs, {len(table['labels'])} labels; {len(differ)} differ from the committed table"
          + (f": {differ}" if differ else ""))
    return 1 if differ else 0


if __name__ == "__main__":
    sys.exit(main())
