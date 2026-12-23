#!/usr/bin/env python3
"""
Post-render guard: fail the build if any unresolved cross-reference literal
(`?@xxx-yyy`) remains in the rendered output or generated search index.

WHY THIS EXISTS
---------------
vol1/vol2 build as `project.type: website`, so Quarto cannot resolve
cross-chapter `@xref`s natively. `scripts/resolve_cross_references.py` patches
them up using a manually-maintained label registry. That registry has had
gaps in the past — most recently, the regex only handled `sec-`/`pri-` and
silently dropped every cross-chapter `@fig-`/`@tbl-`/`@eq-`/`@lst-` ref,
shipping literal `?@fig-foo` text into the live HTML.

Static pre-commit checks (`./binder/binder check labels --scope orphans`) cannot
catch this class of bug — they only verify a label exists in *some* source
file, not that Quarto's render-time crossref resolver actually wired it up.

This script is the render-truth backstop. It scans the build output for any
residual `?@` literal and exits non-zero. Wired into Quarto's post-render
hook chain so every build (local or CI) gates on it.

USAGE
-----
1. Post-render hook (Quarto invokes with no args): scans the most recent
   build directory under `_build/html*/` or `_build/epub*/`.
2. Manual: `python3 scripts/verify_rendered_xrefs.py [<build-dir>]` to scan
   a specific directory.

EXIT CODES
----------
0 — no residual `?@` references found.
1 — one or more residual references found (build should fail).
"""

from __future__ import annotations

from html.parser import HTMLParser
import os
import re
import sys
from pathlib import Path

BOOKS = Path(__file__).resolve().parents[2]

# Matches the literal that survives when the post-render fix script can't
# resolve a reference. Quarto emits both `<strong>?@xxx-yyy</strong>` (the
# common shape in our website-mode builds) and bare `?@xxx-yyy` in some
# contexts; we look for the bare core pattern so both forms are caught.
RESIDUAL_XREF_RE = re.compile(r'\?@([a-z]+-[a-zA-Z0-9_-]+)')

# Recognised cross-reference anchor prefixes on relative HTML links.
# Deliberately excludes fragment-less cross-volume footer links (e.g. `../vol2/`).
XREF_FRAGMENT_RE = re.compile(
    r"^(?:sec|pri|fig|tbl|eq|lst|nb|thm|lem|cor|prp|cnj|def|exm|exr|rem|sol)-[a-zA-Z0-9_-]+$"
)
RAW_TEX_IN_ANCHOR_RE = re.compile(r"\\[A-Za-z]{2,}|C\^[23]\b")

# Files inside the build tree we never want to scan (third-party assets that
# can legitimately contain `?@` substrings in minified JS, EPUB nav/cover/title
# pages, etc.)
SKIP_PATH_FRAGMENTS = (
    "site_libs/",
    "sitemap.xml",
    "robots.txt",
    "nav.xhtml",
    "cover.xhtml",
    "title_page.xhtml",
)

CONTENT_GLOBS = ("*.html", "*.xhtml", "search.json")


def _iter_files(build_dir: Path):
    """Yield content HTML/XHTML files under the build directory.

    Handles three build layouts:
      - HTML site:  build_dir/contents/.../*.html + build_dir/index.html
      - EPUB extracted: build_dir/EPUB/text/*.xhtml
      - Anything else: recursive walk picking up *.html / *.xhtml
    """
    seen = set()
    for pattern in CONTENT_GLOBS:
        for f in build_dir.rglob(pattern):
            if f in seen:
                continue
            seen.add(f)
            yield f


def scan_build_dir(build_dir: Path) -> dict[str, list[tuple[Path, int, str]]]:
    """Return mapping of unresolved-ref → list of (file, line_no, context).

    `context` is a short prose snippet for the user to locate the failure.
    """
    findings: dict[str, list[tuple[Path, int, str]]] = {}

    for f in _iter_files(build_dir):
        rel = f.relative_to(build_dir)
        if any(frag in str(rel) for frag in SKIP_PATH_FRAGMENTS):
            continue
        try:
            text = f.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue

        for i, line in enumerate(text.splitlines(), start=1):
            for m in RESIDUAL_XREF_RE.finditer(line):
                ref = m.group(1)
                start = max(0, m.start() - 40)
                end = min(len(line), m.end() + 40)
                snippet = line[start:end].strip()
                findings.setdefault(ref, []).append((rel, i, snippet))

    return findings


class _XrefAnchorCollector(HTMLParser):
    """Collect relative HTML anchors targeting cross-reference fragments and plain text."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.anchors: list[tuple[int, str, str]] = []  # (line_no, href, visible_non_math_text)
        self._in_a = False
        self._a_line = 0
        self._a_href = ""
        self._a_text: list[str] = []
        self._math_depth = 0
        self._skip_depth = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attr_map = dict(attrs)
        if tag in ("script", "style", "code", "pre"):
            self._skip_depth += 1
            return
        if self._skip_depth:
            return
        if tag == "a" and not self._in_a:
            href = (attr_map.get("href") or "").strip()
            if href and "#" in href and not href.startswith(("http://", "https://", "mailto:", "javascript:", "tel:", "/")):
                frag = href.split("#", 1)[1]
                if XREF_FRAGMENT_RE.match(frag):
                    self._in_a = True
                    self._a_line = self.getpos()[0]
                    self._a_href = href
                    self._a_text = []
                    self._math_depth = 0
        elif self._in_a:
            cls = attr_map.get("class") or ""
            if tag == "math" or (tag == "span" and "math" in cls.split()):
                self._math_depth += 1

    def handle_endtag(self, tag: str) -> None:
        if tag in ("script", "style", "code", "pre") and self._skip_depth:
            self._skip_depth -= 1
            return
        if self._in_a:
            if tag == "a":
                self.anchors.append((self._a_line, self._a_href, "".join(self._a_text).strip()))
                self._in_a = False
                self._math_depth = 0
            elif self._math_depth and tag in ("span", "math"):
                self._math_depth -= 1

    def handle_data(self, data: str) -> None:
        if self._in_a and not self._math_depth and not self._skip_depth:
            self._a_text.append(data)


def _left_out(target: Path, build_root: Path) -> bool:
    """True if a build of selected chapters links to a page of the book that it did not build.

    ``binder build html <chapter>`` writes to ``_build/html-volN/chapters/<chapter>``.
    """
    source = BOOKS / target.relative_to(build_root).with_suffix(".qmd")
    return build_root.parent.name == "chapters" and source.is_file()


def scan_broken_xref_links(
    build_dir: Path,
) -> tuple[list[tuple[Path, int, str, str]], list[tuple[Path, int, str, str]]]:
    """Scan HTML files in build_dir for:
      1. Relative crossref anchors pointing outside build_dir or to a non-existent HTML file
         (catches cross-volume link hijacking such as `../../vol1/...` inside `html-vol2/`).
      2. Raw LaTeX commands or literal `C^2`/`C^3` carets inside resolved crossref anchor text.

    Returns (broken_targets, leaked_math_titles).
    """
    build_root = build_dir.resolve()
    broken_targets: list[tuple[Path, int, str, str]] = []
    leaked_titles: list[tuple[Path, int, str, str]] = []

    for f in build_dir.rglob("*.html"):
        rel = f.relative_to(build_dir)
        if any(frag in str(rel) for frag in SKIP_PATH_FRAGMENTS):
            continue
        try:
            text = f.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        collector = _XrefAnchorCollector()
        collector.feed(text)
        collector.close()

        for line_no, href, visible_text in collector.anchors:
            path_part, frag = href.split("#", 1)
            if path_part:
                target = (f.parent / path_part).resolve()
                try:
                    target.relative_to(build_root)
                    in_build = True
                except ValueError:
                    in_build = False
                if not in_build:
                    broken_targets.append((rel, line_no, href, "points outside build dir (cross-volume hijack)"))
                elif not target.is_file() and not _left_out(target, build_root):
                    broken_targets.append((rel, line_no, href, "target HTML file does not exist"))

            if visible_text and RAW_TEX_IN_ANCHOR_RE.search(visible_text):
                leaked_titles.append((rel, line_no, href, visible_text))

    return broken_targets, leaked_titles


def _active_quarto_output_dir() -> Path | None:
    cfg = Path("_quarto.yml")
    if not cfg.exists():
        return None
    try:
        m = re.search(r"^\s*output-dir:\s*(\S+)\s*$", cfg.read_text(encoding="utf-8"), re.M)
    except OSError:
        return None
    if not m:
        return None
    out = Path(m.group(1).strip().strip("\"'"))
    return out if out.is_dir() else None


def _pick_build_dirs(explicit: Path | None) -> list[Path]:
    if explicit is not None:
        return [explicit]
    # Prefer the active _quarto.yml output-dir, then QUARTO_PROJECT_OUTPUT_DIR,
    # matching resolve_cross_references.py so both post-render hooks inspect the
    # exact same build directory.
    active = _active_quarto_output_dir()
    if active is not None:
        return [active]
    quarto_out = os.environ.get("QUARTO_PROJECT_OUTPUT_DIR")
    if quarto_out:
        path = Path(quarto_out)
        return [path] if path.is_dir() else []
    # Manual invocation with no args and no active Quarto context: scan every
    # html-* and epub-* directory.
    build_root = Path("_build")
    if not build_root.is_dir():
        return []
    dirs = []
    for pattern in ("html*", "epub*"):
        dirs.extend(sorted(build_root.glob(pattern), key=lambda p: p.stat().st_mtime, reverse=True))
    return [d for d in dirs if d.is_dir()]


def _format_report(build_dir: Path, findings: dict) -> str:
    lines = [f"❌ Unresolved cross-references in {build_dir}:"]
    for ref in sorted(findings):
        occurrences = findings[ref]
        lines.append(f"  ?@{ref}  ({len(occurrences)} occurrence{'s' if len(occurrences) != 1 else ''})")
        # Show at most 3 sample locations per ref to keep the report scannable.
        for path, line_no, snippet in occurrences[:3]:
            lines.append(f"    {path}:{line_no}  ...{snippet}...")
        if len(occurrences) > 3:
            lines.append(f"    ({len(occurrences) - 3} more)")
    return "\n".join(lines)


def main() -> int:
    explicit = Path(sys.argv[1]) if len(sys.argv) > 1 else None
    build_dirs = _pick_build_dirs(explicit)

    if not build_dirs:
        print("⚠️  No build directory found — skipping render-truth crossref check")
        return 0

    any_failures = False
    for build_dir in build_dirs:
        findings = scan_build_dir(build_dir)
        broken_targets, leaked_titles = scan_broken_xref_links(build_dir)
        if findings or broken_targets or leaked_titles:
            any_failures = True
            # Write failure details to stderr so they survive the binder build
            # wrapper's `subprocess.run(capture_output=True)` — that wrapper
            # surfaces stderr on non-zero exit but suppresses stdout.
            if findings:
                print(_format_report(build_dir, findings), file=sys.stderr)
                total = sum(len(v) for v in findings.values())
                print(
                    f"  → {total} unresolved reference{'s' if total != 1 else ''} "
                    f"across {len(findings)} distinct label{'s' if len(findings) != 1 else ''}.",
                    file=sys.stderr,
                )
            if broken_targets:
                print(
                    f"❌ Broken or cross-volume cross-reference links in {build_dir} "
                    f"({len(broken_targets)}):",
                    file=sys.stderr,
                )
                for rel, line_no, href, reason in broken_targets[:15]:
                    print(f"    {rel}:{line_no}  href={href!r}  ({reason})", file=sys.stderr)
                if len(broken_targets) > 15:
                    print(f"    ({len(broken_targets) - 15} more)", file=sys.stderr)
            if leaked_titles:
                print(
                    f"❌ Raw TeX or caret leaks in resolved cross-reference anchor text in {build_dir} "
                    f"({len(leaked_titles)}):",
                    file=sys.stderr,
                )
                for rel, line_no, href, title_txt in leaked_titles[:15]:
                    print(f"    {rel}:{line_no}  href={href!r}  text={title_txt!r}", file=sys.stderr)
                if len(leaked_titles) > 15:
                    print(f"    ({len(leaked_titles) - 15} more)", file=sys.stderr)
            print(
                "  Fix: verify volume scoping and title normalization in "
                "scripts/resolve_cross_references.py.",
                file=sys.stderr,
            )
        else:
            print(f"✅ All rendered cross-references verified in {build_dir}")

    return 1 if any_failures else 0


if __name__ == "__main__":
    sys.exit(main())
