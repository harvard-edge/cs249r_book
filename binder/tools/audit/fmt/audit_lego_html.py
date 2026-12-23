#!/usr/bin/env python3
"""Verify archived chapter HTML contains values from inline-python LEGO outputs.

For each QMD chapter with archived HTML under ``html-audit/<vol>/``:

1. Exec python cells (shared namespace).
2. Group ``{python} Class.attr`` refs by class (LEGO focal point).
3. Resolve each output from Python.
4. Check rendered HTML:
   - Match complete plain quantities with their case-sensitive units.
   - Match math expressions after normalizing Quarto delimiters and common LaTeX glyphs.

Usage (repo root)::

    PYTHONPATH=mlsysim python3 binder/tools/audit/fmt/audit_lego_html.py
    PYTHONPATH=mlsysim python3 binder/tools/audit/fmt/audit_lego_html.py --json
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

try:
    from bs4 import BeautifulSoup
except ImportError as exc:  # pragma: no cover
    raise SystemExit("audit_lego_html.py requires beautifulsoup4") from exc

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from binder.cli.core.cell_exec import (  # noqa: E402
    INLINE_PY as INLINE,
    evaluate_qmd,
    qmd_blocks,
    setup_headless_matplotlib,
)
from binder.cli.core.visible_text import to_visible  # noqa: E402

setup_headless_matplotlib()

CLASS = re.compile(r"^class\s+(\w+)", re.M)
LEGO_MARK = re.compile(
    r"#\s*[│┌].*LEGO"
    r"|#\s*│\s*(?:Context|Goal|Scope|Show|How):"
    r"|#.*\b4\.\s*OUTPUT\b"
)


def _chapter_name_matches(vol: str, name: str, slug: str) -> bool:
    short = re.sub(r"^\d+_", "", name)
    return slug in (f"{vol}/{name}", f"{vol}/{short}")


def _chapter_paths(root: Path) -> list[tuple[str, str, Path, Path]]:
    """Discover volume pages with inline Python and locate their archived or live HTML."""
    books = root / "books"
    out = []
    for volume in sorted(books.glob("vol[0-9]*")):
        if not re.fullmatch(r"vol\d+", volume.name) or not volume.is_dir():
            continue
        for qmd in sorted(volume.rglob("*.qmd")):
            # Quarto partials have no standalone HTML page.
            if qmd.name.startswith("_"):
                continue
            lines = qmd.read_text(encoding="utf-8").splitlines()
            if not any(kind == "prose" and INLINE.search(line) for kind, _, line in qmd_blocks(lines)):
                continue
            vol = volume.name
            name = qmd.stem
            archive = books / "_build/html-audit" / vol
            build = books / "_build" / f"html-{vol}"
            relative_html = qmd.relative_to(books).with_suffix(".html")
            live = build / relative_html
            short = re.sub(r"^\d+_", "", name)
            # Binder places single- and multi-chapter builds under chapters/<selection>.
            candidates = [archive / f"{name}.html", archive / f"{short}.html", live]
            candidates.extend((build / "chapters").glob(f"*/{relative_html}"))
            html = max((p for p in candidates if p.is_file()), key=lambda p: p.stat().st_mtime_ns, default=live)
            out.append((vol, name, qmd, html))
    return out


def _exec_cells(qmd: Path) -> tuple[dict, set[str], str | None]:
    """Exec a chapter's python cells in order in one shared namespace.

    Returns ``(displays, lego_classes, error)``. Displays are indexed by
    source line and column at the point of use. ``lego_classes`` holds the
    top-level classes defined in cells that carry a LEGO marker.
    Execution stops at the first failing cell, whose exception text is
    returned as ``error``; otherwise ``error`` is None.
    """
    lines = qmd.read_text(encoding="utf-8").splitlines()
    lego = set()
    try:
        _, displays = evaluate_qmd(lines)
        for kind, _, code in qmd_blocks(lines):
            if kind == "python" and LEGO_MARK.search(code):
                lego.update(CLASS.findall(code))
    except RuntimeError as exc:
        return {}, lego, str(exc)
    return displays, lego, None


def _display_kind(ref: str) -> str:
    return "math" if re.search(r"(?:_math|_eq|_frac|_eqn_str)(?:\[.*\])?$", ref) else "plain"


def _resolve(ref: str, ns: dict) -> tuple[str, str]:
    """Resolve dotted *ref* from *ns* and return ``(str(value), kind)``.

    ``kind`` is ``"math"`` for names ending in ``_math``, ``_eq``, ``_frac``, or
    ``_eqn_str`` and ``"plain"`` otherwise. Evaluation failures propagate.
    """
    obj = eval(ref, ns)  # noqa: S307 - the chapter cells run in this namespace
    return str(obj), _display_kind(ref)


def _html_narrative(html: Path) -> str:
    """Return the whitespace-collapsed text of ``<main>`` (or ``<body>``) without script, style, pre, or code."""
    soup = BeautifulSoup(html.read_text(encoding="utf-8"), "html.parser")
    main = soup.find("main") or soup.body
    if main is None:
        return ""
    for tag in main(["script", "style", "pre", "code"]):
        tag.decompose()
    return " ".join(main.get_text(separator=" ").split())


def _normalize(s: str) -> str:
    """Canonicalize grouping, whitespace, numeric ranges and typographic minus."""
    s = re.sub(r"(?<=\d)--(?=\d)", "–", s)
    s = re.sub(r"(?<=\d),(?=\d{3}(?:\D|$))", "", s)
    return " ".join(s.replace("−", "-").replace(r"\$", "$").split())


@lru_cache(maxsize=4096)
def _comparison_text(text: str, math: bool, *, rendered: bool = False) -> str:
    """Keep currency dollars when simplifying math in the rendered narrative."""
    if math:
        # Quarto consumes the Markdown escape in prices. Math delimiters in
        # HTML are parentheses or brackets, so bare dollars here are literal.
        if rendered:
            text = re.sub(r"(?<!\\)\$", lambda _: r"\$", text)
        for delimiter in (r"\(", r"\)", r"\[", r"\]"):
            text = text.replace(delimiter, " ")
        text = to_visible(text)
    return _normalize(text)


def _html_matches(value: str, kind: str, ht: str, tail: str = "", prefix: str = ""):
    """Find a complete case-sensitive display; respect a divisor supplied by the source."""
    # "8 GB" must not accidentally match "18 GB", "8 Gb" or "8 GB/s".
    # If the *source* appends "/month" or divides by another inline value,
    # that slash belongs to the reader-visible expression.
    divisor = re.match(r"(?:/[\w-]+)+", tail)
    if divisor:
        value += divisor[0]
    suffix = re.match(r"(?:st|nd|rd|th|K|M|B|T)\b", tail)
    division = tail.startswith("/`{python}")
    compound = re.search(r"(\b\w+)-$", prefix)
    contains_math = kind == "math" or re.search(r"(?<!\\)\$[^$]+(?<!\\)\$", value)
    for math in ([False, True] if contains_math else [False]):
        needle = _comparison_text(value, math)
        if not needle:
            continue
        left = r"(?<![\w.+-])" if needle[0].isdigit() else r"(?<!\w)"
        if compound and needle[0].isdigit():
            left = rf"(?<={re.escape(compound[1])}-)"
        elif prefix.endswith(("+", "−")) and needle[0].isdigit():
            # A sign or an operator can belong to the prose, as in 4+2.
            left = rf"(?<={re.escape(_normalize(prefix[-1]))})"
        right = r"(?=/)" if division else r"(?![\w/]|\.\d)"
        if suffix:
            # Math spans can introduce a gap before a prose ordinal.
            gap = r"\s*" if math else ""
            right = gap + re.escape(suffix[0]) + right
        haystack = _comparison_text(ht, math, rendered=True)
        for match in re.finditer(left + re.escape(needle) + right, haystack):
            yield haystack, match


def _match_html(value: str, kind: str, ht: str, tail: str = "", prefix: str = "") -> bool:
    return next(_html_matches(value, kind, ht, tail, prefix), None) is not None


def _ref_tails(lines, displays):
    """Group occurrence-time displays by ref and the source-owned divisor."""
    by_class = defaultdict(dict)
    for kind, n, line in qmd_blocks(lines):
        if kind == "prose":
            for m in INLINE.finditer(line):
                key = (m[1], displays[n, m.start()])
                by_class[m[1].split(".")[0]].setdefault(key, set()).add((line[:m.start()], line[m.end():]))
    return by_class


def audit_chapter(vol: str, name: str, qmd: Path, html: Path) -> dict:
    """Check that every inline ref in one chapter renders into its HTML.

    Refs are grouped by class (first dotted component) together with any
    LEGO-marked classes. Plain refs pass on a plain match (or a math match when
    the value contains math delimiters); math refs allow glyph normalization. A class with
    no prose refs is recorded as ``NO_REFS`` and does not fail the chapter.
    Returns a row dict whose ``status`` is ``NO_QMD``, ``NO_HTML``,
    ``EXEC_FAIL`` (with ``error``), ``PASS``, or ``FAIL``, plus per-class blocks.
    """
    row: dict = {"vol": vol, "chapter": name, "qmd": str(qmd), "html": str(html)}
    if not qmd.is_file():
        row["status"] = "NO_QMD"
        return row
    if not html.is_file():
        row["status"] = "NO_HTML"
        return row

    displays, lego, err = _exec_cells(qmd)
    if err:
        row["status"] = "EXEC_FAIL"
        row["error"] = err
        return row

    ht = _html_narrative(html)
    refs_by_class = _ref_tails(qmd.read_text(encoding="utf-8").splitlines(), displays)
    classes = sorted(set(lego) | set(refs_by_class.keys()))
    blocks: list[dict] = []
    chapter_ok = True

    for cls in classes:
        refs = sorted(refs_by_class.get(cls, []))
        block = {
            "class": cls,
            "lego_marked": cls in lego,
            "refs_in_prose": len(refs),
            "refs": [],
            "status": "NO_REFS" if not refs else "PASS",
        }
        if not refs:
            blocks.append(block)
            continue

        block_ok = True
        for ref, val in refs:
            entry = {"ref": ref}
            if val.startswith("<MISSING:"):
                entry.update({"status": "RESOLVE_FAIL", "error": val})
                block_ok = False
                block["refs"].append(entry)
                continue
            kind = _display_kind(ref)
            found = all(_match_html(val, kind, ht, tail, prefix) for prefix, tail in refs_by_class[cls][ref, val])
            entry.update({
                "kind": kind,
                "expected_preview": val[:100],
                "in_html": found,
                "status": "PASS" if found else "FAIL",
            })
            if not found:
                block_ok = False
            block["refs"].append(entry)

        block["status"] = "PASS" if block_ok else "FAIL"
        if not block_ok:
            chapter_ok = False
        blocks.append(block)

    row["status"] = "PASS" if chapter_ok else "FAIL"
    row["lego_blocks"] = len([b for b in blocks if b["refs_in_prose"] > 0])
    row["lego_blocks_pass"] = len([b for b in blocks if b["status"] == "PASS" and b["refs_in_prose"] > 0])
    row["blocks"] = blocks
    return row


def main() -> int:
    """Audit every chapter, write the JSON report, and print a summary.

    The report always goes to ``--report`` or
    ``books/_build/html-audit/lego_html_verify_report.json``. With ``--json``
    the full report is printed. Empty coverage and non-passing chapters fail in either mode.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true", help="Print full JSON report")
    parser.add_argument("--report", type=Path, help="Write JSON report path")
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[4]
    report = [audit_chapter(vol, name, qmd, html) for vol, name, qmd, html in _chapter_paths(root)]

    out_path = args.report or root / "books/_build/html-audit/lego_html_verify_report.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    if args.json:
        print(json.dumps(report, indent=2))
        return int(not report or any(r["status"] != "PASS" for r in report))

    total = len(report)
    ch_pass = sum(1 for r in report if r["status"] == "PASS")
    print("LEGO × HTML verification report")
    print("=" * 72)
    print(f"Chapters: {total} | PASS: {ch_pass} | FAIL: {total - ch_pass}")
    print(f"Full report: {out_path}\n")

    for r in report:
        if r["status"] != "PASS":
            print(f"FAIL {r['vol']}/{r['chapter']}: {r.get('error', r['status'])}")
            for b in r.get("blocks", []):
                if b["status"] == "FAIL":
                    miss = [x["ref"] for x in b["refs"] if x.get("status") == "FAIL"]
                    resolve = [x["ref"] for x in b["refs"] if x.get("status") == "RESOLVE_FAIL"]
                    if miss:
                        print(f"  {b['class']}: not in HTML ({len(miss)}) -> {miss[:4]}")
                    if resolve:
                        print(f"  {b['class']}: resolve fail ({len(resolve)}) -> {resolve[:4]}")
            continue
        n = r.get("lego_blocks", 0)
        print(f"PASS {r['vol']}/{r['chapter']}: {n} LEGO blocks, all refs found in HTML")

    return 0 if total and ch_pass == total else 1


if __name__ == "__main__":
    sys.exit(main())
