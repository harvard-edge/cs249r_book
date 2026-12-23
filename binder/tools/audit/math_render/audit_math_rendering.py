#!/usr/bin/env python3
"""
Math-rendering audit for MLSysBook HTML output.

Builds every volume, or only the chapters named (via `./binder/binder build html`),
then scans the rendered HTML for raw LaTeX leakage that escaped MathJax.

A "leak" is a LaTeX command or pattern that appears in user-visible prose
(outside <script>, <style>, <code>, <pre>, or <span class="math ...">
elements). These render as literal text in browsers and indicate a bug.

Usage (run from repo root):
    python3 binder/tools/audit/math_render/audit_math_rendering.py               # all chapters
    python3 binder/tools/audit/math_render/audit_math_rendering.py vol1/01_introduction  # one chapter
    python3 binder/tools/audit/math_render/audit_math_rendering.py --skip-build  # just scan
"""

from __future__ import annotations
import argparse
import json
import re
import subprocess
import sys
import time
from dataclasses import dataclass, field, asdict
from html.parser import HTMLParser
from pathlib import Path
from typing import Optional

REPO = Path(__file__).resolve().parents[4]
VOLUMES = ("vol1", "vol2", "vol3", "vol4")
BUILD_DIRS = {
    vol: REPO / "books" / "_build" / f"html-{vol}"
    for vol in VOLUMES
}
BINDER = REPO / "binder" / "binder"

# Patterns that, if found in user-visible HTML text, indicate a rendering bug.
# Order matters for reporting; most diagnostic first.
LEAK_PATTERNS: list[tuple[str, re.Pattern]] = [
    ("backslash-cmd", re.compile(r"\\(?:times|frac|approx|alpha|beta|gamma|delta|sigma|mu|eta|lambda|theta|sqrt|sum|int|cdot|leq|geq|neq|partial|nabla|infty|log|ln|exp|min|max|pm|mp|forall|exists|in|notin|to|gets|mapsto|rightarrow|Rightarrow|prod|approx|equiv|sim|propto|land|lor|neg|text|mathbf|mathit|mathcal|mathbb)\b")),  # codespell:ignore notin
    ("caret-brace", re.compile(r"(?<![A-Za-z0-9_])\^\{[^}\n]{1,40}\}")),
    ("under-brace", re.compile(r"(?<![A-Za-z0-9_])_\{[^}\n]{1,40}\}")),
    ("bare-pow10", re.compile(r"\b10\^\{[+-]?\d{1,4}\}")),
    ("dollar-math-text", re.compile(r"\$\\[a-zA-Z]+|\\[a-zA-Z]+\$")),
]

SKIP_TEXT_TAGS = {"script", "style", "pre", "code", "mjx-container", "math", "annotation", "head"}
VOID_TAGS = {"img", "input", "br", "hr", "source", "track", "wbr", "embed", "col", "area"}


class VisibleTextExtractor(HTMLParser):
    """Collect the text readers see, skipping code, math, and hidden elements."""

    def __init__(self) -> None:
        """Start outside any skipped element."""
        super().__init__(convert_charrefs=True)
        self._skipped_tag = ""
        self._depth = 0  # how many open elements inside the skipped one share its tag
        self._chunks: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        """Start skipping at code, math, and hidden elements, such as the macro definitions."""
        if self._skipped_tag:
            self._depth += tag == self._skipped_tag
            return
        values = {name: value or "" for name, value in attrs}
        style = values.get("style", "").replace(" ", "")
        hidden = "hidden" in values or "display:none" in style
        math = tag == "span" and "math" in values.get("class", "").split()
        if tag in SKIP_TEXT_TAGS or math or (hidden and tag not in VOID_TAGS):
            self._skipped_tag, self._depth = tag, 1

    def handle_endtag(self, tag: str) -> None:
        """Stop skipping at the end of the element that started it."""
        if tag == self._skipped_tag:
            self._depth -= 1
            if not self._depth:
                self._skipped_tag = ""

    def handle_data(self, data: str) -> None:
        """Keep text unless it is in a skipped element."""
        if not self._skipped_tag:
            self._chunks.append(data)

    def text(self) -> str:
        """Return the collected text chunks joined with single spaces."""
        return " ".join(self._chunks)


def visible_text_from_html(html: str) -> str:
    """Return the user-visible text of an HTML document, excluding code and math zones."""
    parser = VisibleTextExtractor()
    parser.feed(html)
    parser.close()
    return parser.text()


@dataclass
class Leak:
    """One leak-pattern hit in visible HTML text.

    ``char_offset`` is the match position within the extracted visible text,
    not within the raw HTML.
    """

    pattern: str
    match: str
    context: str
    char_offset: int


@dataclass
class ChapterReport:
    """Per-chapter result of the HTML math audit, serialized into the JSON report."""

    name: str
    volume: str
    qmd_path: str
    build_ok: bool
    build_seconds: float
    html_path: str | None = None
    leaks: list[Leak] = field(default_factory=list)
    error: str | None = None


def list_chapters() -> list[tuple[str, str, Path]]:
    """Return list of (name, volume, qmd_path) for all chapters across all volumes."""
    chapters = []
    for vol in VOLUMES:
        contents = REPO / "books" / vol
        if not contents.is_dir():
            continue
        for qmd in sorted(contents.glob("*/*.qmd")):
            # Skip non-chapter files (parts, frontmatter sub-files starting with _)
            if qmd.name.startswith("_"):
                continue
            # Use the chapter slug (filename stem) -- binder accepts that
            chapters.append((qmd.stem, vol, qmd))
    return chapters


def build(target: str, timeout: Optional[int] = None) -> tuple[bool, float, str]:
    """Run `./binder/binder build html <target>` and return (ok, secs, output).

    ``target`` is a chapter such as ``vol1/01_introduction``, or a volume such as ``--vol1``.
    """
    t0 = time.time()
    proc = subprocess.run(
        [str(BINDER), "build", "html", target],
        cwd=REPO,
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    secs = time.time() - t0
    ok = proc.returncode == 0 and "build complete" in (proc.stdout or "").lower()
    return ok, secs, (proc.stdout or "") + (proc.stderr or "")


def find_html(name: str, volume: str, qmd_path: Path) -> Path | None:
    """Locate the newest rendered HTML for this chapter: built alone, or with its volume."""
    base = BUILD_DIRS[volume]
    rel = qmd_path.relative_to(REPO / "books").with_suffix(".html")
    built = [p for p in (base / "chapters" / name / rel, base / rel) if p.exists()]
    if built:
        return max(built, key=lambda p: p.stat().st_mtime)
    # Fallback: search by filename stem
    for hit in base.rglob(f"{name}.html"):
        return hit
    return None


def scan_html(html: str) -> list[Leak]:
    """Return the ``LEAK_PATTERNS`` hits in the visible text of ``html``.

    Stops once more than 200 leaks have been collected.
    """
    text = visible_text_from_html(html)

    leaks: list[Leak] = []
    for label, pat in LEAK_PATTERNS:
        for m in pat.finditer(text):
            start = max(0, m.start() - 40)
            end = min(len(text), m.end() + 40)
            ctx = text[start:end].replace("\n", " ").strip()
            leaks.append(Leak(label, m.group(0), ctx, m.start()))
            if len(leaks) > 200:  # cap per-chapter
                return leaks
    return leaks


def audit_chapter(name: str, volume: str, qmd_path: Path, skip_build: bool) -> ChapterReport:
    """Build (unless ``skip_build``), locate, and scan one chapter's rendered HTML.

    A build timeout, build failure, missing HTML file, or read error is recorded
    in ``error`` and ends the chapter early; only build problems clear
    ``build_ok``.
    """
    rep = ChapterReport(
        name=name,
        volume=volume,
        qmd_path=str(qmd_path.relative_to(REPO)),
        build_ok=True,
        build_seconds=0.0,
    )
    if not skip_build:
        try:
            ok, secs, output = build(f"{volume}/{name}", timeout=600)
        except subprocess.TimeoutExpired:
            rep.build_ok = False
            rep.error = "build timed out"
            return rep
        rep.build_ok = ok
        rep.build_seconds = secs
        if not ok:
            rep.error = (output[-2000:] if output else "no output")
            return rep

    html_path = find_html(name, volume, qmd_path)
    if html_path is None:
        rep.error = "html output not found"
        return rep
    rep.html_path = str(html_path.relative_to(REPO))
    try:
        html = html_path.read_text(encoding="utf-8", errors="replace")
    except Exception as e:
        rep.error = f"read error: {e}"
        return rep
    rep.leaks = scan_html(html)
    return rep


def main():
    """Audit the selected chapters and write the JSON and Markdown reports.

    Positional tokens match ``vol/<chapter>`` or a bare chapter stem; with none,
    every chapter is audited. An exception while auditing a chapter is recorded
    as a build failure and the run continues. Exits 1 when any chapter leaked or
    failed to build; other errors, such as missing HTML, leave the exit code 0.
    """
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "chapters",
        nargs="*",
        help="<vol>/<chap> tokens (vol1..vol4) to audit; default = all",
    )
    ap.add_argument("--skip-build", action="store_true", help="reuse existing _build HTML")
    ap.add_argument("--report", default="audit-math-report.json")
    ap.add_argument("--text-report", default="audit-math-report.md")
    args = ap.parse_args()

    all_chapters = list_chapters()
    if args.chapters:
        wanted = set(args.chapters)
        chapters = [c for c in all_chapters if f"{c[1]}/{c[0]}" in wanted or c[0] in wanted]
    else:
        chapters = all_chapters

    # Building one chapter takes minutes, and a whole volume not many more.
    failed_volumes: dict[str, str] = {}
    if not args.chapters and not args.skip_build:
        for vol in dict.fromkeys(vol for _, vol, _ in chapters):
            print(f"Building {vol} ... ", end="", flush=True)
            ok, secs, output = build(f"--{vol}")
            print(f"{'done' if ok else 'FAILED'} ({secs:.0f}s)", flush=True)
            if not ok:
                failed_volumes[vol] = output[-2000:] or "no output"

    print(f"Auditing {len(chapters)} chapters", flush=True)
    reports: list[ChapterReport] = []
    for i, (name, vol, qmd) in enumerate(chapters, 1):
        print(f"[{i:3d}/{len(chapters)}] {vol}/{name} ... ", end="", flush=True)
        if vol in failed_volumes:  # its pages may be from an older build
            print("NOT BUILT", flush=True)
            reports.append(ChapterReport(
                name=name, volume=vol, qmd_path=str(qmd.relative_to(REPO)),
                build_ok=False, build_seconds=0.0, error=failed_volumes[vol],
            ))
            continue
        try:
            rep = audit_chapter(name, vol, qmd, args.skip_build or not args.chapters)
        except Exception as e:
            print(f"EXCEPTION: {e}", flush=True)
            rep = ChapterReport(
                name=name, volume=vol, qmd_path=str(qmd.relative_to(REPO)),
                build_ok=False, build_seconds=0.0, error=f"exception: {e}",
            )
        if not rep.build_ok:
            print(f"BUILD FAILED ({rep.error[:80] if rep.error else '?'})", flush=True)
        elif rep.error:
            print(f"ERROR: {rep.error[:80]}", flush=True)
        elif rep.leaks:
            counts: dict[str, int] = {}
            for L in rep.leaks:
                counts[L.pattern] = counts.get(L.pattern, 0) + 1
            print(f"{len(rep.leaks)} leak(s): {dict(counts)} ({rep.build_seconds:.0f}s)", flush=True)
        else:
            print(f"clean ({rep.build_seconds:.0f}s)", flush=True)
        reports.append(rep)

    # JSON dump
    Path(args.report).write_text(json.dumps([asdict(r) for r in reports], indent=2))

    # Human-readable report
    lines = ["# Math Rendering Audit Report", "",
             f"Total chapters audited: **{len(reports)}**", ""]
    failed = [r for r in reports if not r.build_ok]
    leaky = [r for r in reports if r.build_ok and r.leaks]
    clean = [r for r in reports if r.build_ok and not r.leaks and not r.error]
    errored = [r for r in reports if r.build_ok and r.error]

    lines += [f"- Clean: **{len(clean)}**",
              f"- Leaky: **{len(leaky)}**",
              f"- Build failures: **{len(failed)}**",
              f"- Other errors: **{len(errored)}**", ""]

    if leaky:
        lines += ["## Chapters with LaTeX leakage", ""]
        for r in leaky:
            counts: dict[str, int] = {}
            for L in r.leaks:
                counts[L.pattern] = counts.get(L.pattern, 0) + 1
            lines += [f"### `{r.volume}/{r.name}` ({len(r.leaks)} leaks: {dict(counts)})",
                      f"- qmd: `{r.qmd_path}`",
                      f"- html: `{r.html_path}`",
                      ""]
            shown: dict[str, int] = {}
            for L in r.leaks[:30]:
                if shown.get(L.pattern, 0) >= 5:
                    continue
                shown[L.pattern] = shown.get(L.pattern, 0) + 1
                lines += [f"  - **{L.pattern}** match `{L.match}`",
                          f"    > ...{L.context}..."]
            lines.append("")

    if failed:
        lines += ["## Build failures", ""]
        for r in failed:
            lines += [f"- `{r.volume}/{r.name}`: {(r.error or '?')[:200]}"]
        lines.append("")

    if errored:
        lines += ["## Other errors", ""]
        for r in errored:
            lines += [f"- `{r.volume}/{r.name}`: {(r.error or '?')[:200]}"]
        lines.append("")

    if clean:
        lines += ["## Clean chapters", ""]
        for r in clean:
            lines += [f"- `{r.volume}/{r.name}` ({r.build_seconds:.0f}s)"]
        lines.append("")

    Path(args.text_report).write_text("\n".join(lines))
    print(f"\nReports written: {args.report}, {args.text_report}", flush=True)
    print(f"Summary: {len(clean)} clean | {len(leaky)} leaky | "
          f"{len(failed)} build-failed | {len(errored)} errored", flush=True)
    sys.exit(0 if not leaky and not failed else 1)


if __name__ == "__main__":
    main()
