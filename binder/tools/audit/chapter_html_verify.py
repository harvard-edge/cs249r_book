#!/usr/bin/env python3
"""Build chapter HTML, audit raw output, and track pass/fail in a ledger.

Usage (repo root)::

    python3 binder/tools/audit/chapter_html_verify.py --list
    python3 binder/tools/audit/chapter_html_verify.py --vol1 01_introduction
    python3 binder/tools/audit/chapter_html_verify.py --vol3 --all
    python3 binder/tools/audit/chapter_html_verify.py --volume vol4 01_boundary
    python3 binder/tools/audit/chapter_html_verify.py --report

Ledger: binder/tools/audit/artifacts/chapter_html_audit.json
Table:   binder/tools/audit/artifacts/chapter_html_audit.md
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
BOOK_DIR = REPO_ROOT / "books"
AUDIT_HTML = REPO_ROOT / "binder/tools/audit/fmt/audit_html.py"
LEDGER_JSON = REPO_ROOT / "binder/tools/audit/artifacts/chapter_html_audit.json"
LEDGER_MD = REPO_ROOT / "binder/tools/audit/artifacts/chapter_html_audit.md"

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from binder.cli.core.cli_args import canonical_volumes  # noqa: E402
from binder.cli.core.pdf import PDF_BY_VOLUME  # noqa: E402

VOLUMES: tuple[str, ...] = canonical_volumes(BOOK_DIR)
PDF_NAMES: dict[str, str] = {v: PDF_BY_VOLUME[v] for v in VOLUMES}
TEX_NAMES: dict[str, str] = {
    v: Path(PDF_BY_VOLUME[v]).with_suffix(".tex").name for v in VOLUMES
}


def _extract_config_paths(entries) -> list[str]:
    """Flatten Quarto chapter/part YAML entries into a list of relative QMD paths."""
    out: list[str] = []
    for entry in entries or []:
        if isinstance(entry, str):
            out.append(entry)
        elif isinstance(entry, dict):
            if entry.get("file"):
                out.append(entry["file"])
            out.extend(_extract_config_paths(entry.get("chapters")))
    return out


def _discover_chapters(book_dir: Path, volumes: tuple[str, ...]) -> dict[str, list[str]]:
    """Build per-volume chapter/appendix relative paths from PDF Quarto configs."""
    import yaml

    chapters: dict[str, list[str]] = {}
    prefix_skip = ("frontmatter/", "parts/")
    stem_skip = {"index", "references", "glossary"}
    for vol in volumes:
        cfg = book_dir / "config" / f"_quarto-pdf-{vol}.yml"
        vol_paths: list[str] = []
        if cfg.is_file():
            raw = yaml.safe_load(cfg.read_text(encoding="utf-8")) or {}
            book = raw.get("book") or {}
            seen: set[str] = set()
            for section in ("chapters", "appendices"):
                for entry_path in _extract_config_paths(book.get(section)):
                    if not isinstance(entry_path, str) or not entry_path.endswith(".qmd"):
                        continue
                    prefix = f"{vol}/"
                    if not entry_path.startswith(prefix):
                        continue
                    rel = entry_path[len(prefix):-4]
                    if any(rel.startswith(skip) for skip in prefix_skip):
                        continue
                    stem = rel.split("/")[-1]
                    if stem in stem_skip:
                        continue
                    if rel not in seen:
                        seen.add(rel)
                        vol_paths.append(rel)
        chapters[vol] = vol_paths
    return chapters


def _resolve_chapter_name(vol: str, name: str) -> str | None:
    """Resolve an exact stem, relative path, or unique unnumbered suffix alias."""
    paths = CHAPTERS.get(vol, [])
    by_stem = {p.split("/")[-1]: p for p in paths}
    if name in by_stem:
        return by_stem[name]
    if name in paths:
        return name
    matches = [
        p for p in paths
        if re.sub(r"^\d+_", "", p.split("/")[-1]) == name
    ]
    if len(matches) == 1:
        return matches[0]
    return None


CHAPTERS: dict[str, list[str]] = _discover_chapters(BOOK_DIR, VOLUMES)

HTML_ERROR_PATTERNS = [
    re.compile(r"NameError:", re.I),
    re.compile(r"KeyError:", re.I),
    re.compile(r"AttributeError:", re.I),
    re.compile(r"ModuleNotFoundError:", re.I),
    re.compile(r"Traceback \(most recent call last\)"),
    re.compile(r"Error rendering"),
]

HTML_MATH_RENDER_PATTERNS = [
    (
        "spaced ASCII multiplication",
        re.compile(r"\b\d[\d,]*(?:\.\d+)?\s+x\s+(?:\d|\$|USD|[A-Za-z_(])"),
    ),
    (
        "literal dollar-times",
        re.compile(r"\$\s*\\times\s*\$"),
    ),
    # 2026-06-07: added after mutation testing — an unclosed `$...` in QMD
    # renders as a literal dollar + broken math in reader-visible prose
    # ("$() = 1 - (1 - p)^N.") and nothing below caught it. These scan
    # _visible_text(), which excludes rendered math spans, so legitimate
    # `\(...\)` MathJax sources never match.
    (
        "unrendered math delimiter",
        re.compile(r"\\\(|\\\)|\\\[|\\\]"),
    ),
    (
        # `)` deliberately excluded: "(bandwidth/$)" and "per 1M tokens ($)"
        # are legitimate currency parentheticals.
        "unrendered math: $ before symbol",
        re.compile(r"\$\s*[(=\\]"),
    ),
    (
        "unresolved crossref",
        re.compile(r"\?@(?:sec|fig|tbl|eq|lst|algo)-|(?<![\w./])@(?:sec|fig|tbl|eq|lst|algo)-[\w-]+"),
    ),
]


@dataclass
class ChapterResult:
    """Ledger record for one chapter's HTML verification run.

    Optional boolean check fields stay None when that check did not run.
    """

    vol: str
    chapter: str
    qmd: str
    html: str
    status: str  # pass | fail | pending | skip
    build_ok: bool = False
    build_seconds: float = 0.0
    html_spurious_clean: bool | None = None
    html_error_hits: list[str] = field(default_factory=list)
    html_math_artifacts_clean: bool | None = None
    html_math_artifact_hits: list[str] = field(default_factory=list)
    lego_focal_ok: bool | None = None
    prose_ok: bool | None = None
    registry_ok: bool | None = None
    notes: str = ""
    updated_at: str = ""


def _chapter_id(vol: str, ch_path: str) -> str:
    """Return the ledger key ``<vol>/<chapter short name>``."""
    return f"{vol}/{ch_path.split('/')[-1]}"


def _qmd_path(vol: str, ch_path: str) -> Path:
    """Return the absolute QMD path for a chapter path such as ``training/training``."""
    return REPO_ROOT / "books" / vol / f"{ch_path}.qmd"


def _prepare_single_chapter_build(vol: str) -> None:
    """Drop stale chapter HTML so post-render xref scan cannot false-fail.

    Fast single-chapter binder builds only re-render the target QMD; leftover
    HTML from prior full or partial builds remains under ``html-{vol}/`` and
    ``verify_rendered_xrefs.py`` scans the whole output tree.
    """
    build_dir = REPO_ROOT / "books/_build" / f"html-{vol}"
    contents = build_dir / vol
    if contents.is_dir():
        for html in contents.rglob("*.html"):
            html.unlink()
    search_json = build_dir / "search.json"
    if search_json.is_file():
        search_json.unlink()


def _build_html(vol: str, ch_path: str) -> tuple[bool, float, str]:
    """Render one chapter with ``./binder/binder build html``, skipping hygiene and validation.

    Deletes stale chapter HTML first, writes combined stdout and stderr to
    ``/tmp/render_<vol>_<chapter>.log``, and returns
    ``(succeeded, elapsed_seconds, log_path)``.
    """
    name = ch_path.split("/")[-1]
    binder_vol = f"--{vol}"
    binder_ch = f"{vol}/{name}"
    log = Path(f"/tmp/render_{vol}_{name}.log")
    _prepare_single_chapter_build(vol)
    t0 = time.monotonic()
    proc = subprocess.run(
        ["./binder/binder", "build", "html", binder_vol, binder_ch,
         "--skip-hygiene", "--skip-validate"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
    )
    elapsed = time.monotonic() - t0
    log.write_text((proc.stdout or "") + (proc.stderr or ""), encoding="utf-8")
    return proc.returncode == 0, elapsed, str(log)


def _live_html(vol: str, ch_path: str) -> Path:
    """Return where the build writes the chapter page, under ``books/_build/html-<vol>/<vol>/``."""
    build_dir = REPO_ROOT / "books/_build" / f"html-{vol}" / vol
    return build_dir / f"{ch_path}.html"


def _archive_html(vol: str, ch_path: str, live: Path) -> Path:
    """Copy the built page to ``books/_build/html-audit/<vol>/<chapter>.html`` and return the copy."""
    name = ch_path.split("/")[-1]
    archive_dir = REPO_ROOT / "books/_build/html-audit" / vol
    archive_dir.mkdir(parents=True, exist_ok=True)
    dest = archive_dir / f"{name}.html"
    dest.write_bytes(live.read_bytes())
    return dest


def _audit_spurious(html: Path) -> tuple[bool, list[str]]:
    """Run ``fmt/audit_html.py`` on the page to find spurious ``.0`` numbers in prose.

    Returns ``(True, [])`` when the script exits 0 and prints ``CLEAN``;
    otherwise ``False`` with up to 10 non-blank lines of its output.
    """
    proc = subprocess.run(
        [sys.executable, str(AUDIT_HTML), str(html)],
        capture_output=True,
        text=True,
    )
    if proc.returncode == 0 and "CLEAN" in proc.stdout:
        return True, []
    issues = [ln for ln in (proc.stdout or proc.stderr).splitlines() if ln.strip()]
    return False, issues[:10]


def _scan_html_errors(html: Path) -> list[str]:
    """Return the ``HTML_ERROR_PATTERNS`` that match the page's main content text.

    Script, style, pre, and code elements are removed before matching.
    Returns an empty list, meaning no errors, when BeautifulSoup is not
    installed or the page has no body.
    """
    try:
        from bs4 import BeautifulSoup
    except ImportError:
        return []
    soup = BeautifulSoup(html.read_text(encoding="utf-8", errors="replace"), "html.parser")
    content = soup.find("main") or soup.body
    if not content:
        return []
    for tag in content(["script", "style", "pre", "code"]):
        tag.decompose()
    text = content.get_text(separator=" ")
    hits: list[str] = []
    for pat in HTML_ERROR_PATTERNS:
        if pat.search(text):
            hits.append(pat.pattern)
    return hits


def _visible_text(html: Path) -> str:
    """Return the page's reader-visible main content text, whitespace-collapsed.

    Removes scripts, styles, code, MathJax annotation and assistive markup, and
    client-rendered math and pseudocode containers. Returns an empty string
    when BeautifulSoup is not installed or the page has no body.
    """
    try:
        from bs4 import BeautifulSoup
    except ImportError:
        return ""
    soup = BeautifulSoup(html.read_text(encoding="utf-8", errors="replace"), "html.parser")
    content = soup.find("main") or soup.body
    if not content:
        return ""
    for tag in content(["script", "style", "annotation", "mjx-assistive-mml", "pre", "code"]):
        tag.decompose()
    # Rendered math spans legitimately contain raw `\(...\)` source (MathJax
    # processes client-side), and pseudocode blocks contain raw algorithmic
    # LaTeX (pseudocode.js renders client-side too); exclude both so the
    # unrendered-math patterns only fire on LaTeX that leaked OUTSIDE a
    # client-rendered container. (2026-06-07)
    for tag in content.find_all(class_=re.compile(r"\bmath\b|pseudocode")):
        tag.decompose()
    return re.sub(r"\s+", " ", content.get_text(separator=" "))


def _scan_math_render_artifacts(html: Path) -> list[str]:
    """Scan visible text for math-rendering artifacts and unresolved cross-references.

    Returns ``"<label>: <context>"`` strings with up to 50 characters of
    context on each side of the match, capped at 10 hits.
    """
    text = _visible_text(html)
    if not text:
        return []
    hits: list[str] = []
    for label, pat in HTML_MATH_RENDER_PATTERNS:
        for match in pat.finditer(text):
            start = max(0, match.start() - 50)
            end = min(len(text), match.end() + 50)
            context = text[start:end].strip()
            hits.append(f"{label}: {context}")
            if len(hits) >= 10:
                return hits
    return hits


def _lego_focal(qmd: Path) -> tuple[bool, str]:
    """Run ``lego_focal_verify.py`` on the QMD and return ``(ok, message)``.

    Passes on a zero exit with no output, or a zero exit whose output contains
    ``issues=0``. The message is the last output line.
    """
    proc = subprocess.run(
        [sys.executable, str(REPO_ROOT / "binder/tools/audit/lego_focal_verify.py"), str(qmd)],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
    )
    out = (proc.stdout or "") + (proc.stderr or "")
    if proc.returncode == 0 and not out.strip():
        return True, "no inline Python refs"
    ok = proc.returncode == 0 and "issues=0" in out
    return ok, out.strip().splitlines()[-1] if out.strip() else "no output"


def _prose_exec(qmd: Path, timeout_s: int = 120) -> tuple[bool, str]:
    """Execute the chapter's cells and prose previews via ``fmt/audit_prose.py``.

    Runs with ``mlsysim`` on ``PYTHONPATH`` and the Agg matplotlib backend.
    Returns ``(True, "ok")`` on a zero exit; otherwise ``False`` with the first
    300 characters of error output, or a timeout message after ``timeout_s``.
    """
    env = {**os.environ, "PYTHONPATH": str(REPO_ROOT / "mlsysim"), "MPLBACKEND": "Agg"}
    try:
        proc = subprocess.run(
            [sys.executable, "-W", "ignore::UserWarning",
             str(REPO_ROOT / "binder/tools/audit/fmt/audit_prose.py"), str(qmd)],
            cwd=REPO_ROOT,
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
    except subprocess.TimeoutExpired:
        return False, f"prose exec timed out after {timeout_s}s"
    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout or "prose exec failed").strip()
        return False, err[:300]
    return True, "ok"


def _registry_scan(qmd: Path) -> tuple[bool, str]:
    """Run ``book_check_registry_sources.py`` on the QMD; return (exit 0, last 200 chars of output)."""
    proc = subprocess.run(
        [sys.executable, str(REPO_ROOT / "binder/tools/audit/book_check_registry_sources.py"), str(qmd)],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
    )
    return proc.returncode == 0, (proc.stdout or proc.stderr or "").strip()[-200:]


def verify_chapter(vol: str, ch_path: str, skip_build: bool = False) -> ChapterResult:
    """Run every check for one chapter and return its ledger record.

    Runs the registry source scan, LEGO focal check, and prose execution, then
    builds and archives the chapter HTML (or, with ``skip_build``, reuses the
    archived copy) and scans it for error text, math-rendering artifacts, and
    spurious ``.0`` numbers. Failure details accumulate in ``notes``. Status is
    ``skip`` when the QMD is missing, ``pending`` when ``skip_build`` finds no
    archive, ``fail`` on a build failure, missing output, or any failed check,
    and ``pass`` otherwise.
    """
    qmd = _qmd_path(vol, ch_path)
    name = ch_path.split("/")[-1]
    res = ChapterResult(
        vol=vol,
        chapter=name,
        qmd=str(qmd.relative_to(REPO_ROOT)),
        html="",
        status="pending",
        updated_at=datetime.now(timezone.utc).isoformat(),
    )

    if not qmd.is_file():
        res.status = "skip"
        res.notes = "QMD missing"
        return res

    reg_ok, reg_msg = _registry_scan(qmd)
    res.registry_ok = reg_ok
    if not reg_ok:
        res.notes += f"registry: {reg_msg}; "

    lego_ok, lego_msg = _lego_focal(qmd)
    res.lego_focal_ok = lego_ok
    if not lego_ok:
        res.notes += f"lego: {lego_msg}; "

    prose_ok, prose_msg = _prose_exec(qmd)
    res.prose_ok = prose_ok
    if not prose_ok:
        res.notes += f"prose: {prose_msg}; "

    if skip_build:
        archive = REPO_ROOT / "books/_build/html-audit" / vol / f"{name}.html"
        if not archive.is_file():
            res.status = "pending"
            res.notes += "no archived HTML (--skip-build)"
            return res
        html = archive
        res.build_ok = True
        res.build_seconds = 0.0
    else:
        build_ok, secs, log = _build_html(vol, ch_path)
        res.build_ok = build_ok
        res.build_seconds = round(secs, 1)
        if not build_ok:
            res.status = "fail"
            res.notes += f"build failed ({log}); "
            return res
        live = _live_html(vol, ch_path)
        if not live.is_file():
            res.status = "fail"
            res.notes += f"HTML missing at {live}; "
            return res
        html = _archive_html(vol, ch_path, live)

    res.html = str(html.relative_to(REPO_ROOT))
    res.html_error_hits = _scan_html_errors(html)
    res.html_math_artifact_hits = _scan_math_render_artifacts(html)
    res.html_math_artifacts_clean = not res.html_math_artifact_hits
    clean, spurious = _audit_spurious(html)
    res.html_spurious_clean = clean
    if res.html_error_hits:
        res.notes += f"html errors: {res.html_error_hits}; "
    if res.html_math_artifact_hits:
        res.notes += f"math artifacts: {res.html_math_artifact_hits[:2]}; "
    if not clean:
        res.notes += f"spurious .0: {spurious[:2]}; "

    passed = (
        res.build_ok
        and not res.html_error_hits
        and res.html_math_artifacts_clean
        and res.html_spurious_clean
        and res.lego_focal_ok
        and res.prose_ok
        and res.registry_ok
    )
    res.status = "pass" if passed else "fail"
    if passed:
        res.notes = "OK — build + HTML clean + LEGO/registry consistent"
    return res


def load_ledger() -> dict:
    """Load the JSON ledger, or return an empty ledger if the file does not exist."""
    if LEDGER_JSON.is_file():
        return json.loads(LEDGER_JSON.read_text(encoding="utf-8"))
    return {"updated_at": "", "chapters": {}}


def save_ledger(ledger: dict) -> None:
    """Stamp ``updated_at`` on the ledger, write the JSON, and regenerate the Markdown table."""
    LEDGER_JSON.parent.mkdir(parents=True, exist_ok=True)
    ledger["updated_at"] = datetime.now(timezone.utc).isoformat()
    LEDGER_JSON.write_text(json.dumps(ledger, indent=2), encoding="utf-8")
    _write_markdown_table(ledger)


def _write_markdown_table(ledger: dict) -> None:
    """Write the ledger to ``LEDGER_MD`` as a status table with pass/fail/pending totals."""
    rows = []
    for key in sorted(ledger.get("chapters", {}).keys()):
        c = ledger["chapters"][key]
        rows.append(c)

    def yn(v):
        """Map True, False, or anything else to a check, cross, or dash cell."""
        if v is True:
            return "✅"
        if v is False:
            return "❌"
        return "—"

    lines = [
        "# Chapter HTML audit ledger",
        "",
        f"Updated: {ledger.get('updated_at', '')}",
        "",
        "Registry migration chapter verification: build HTML → raw HTML scan → LEGO/prose/registry checks.",
        "",
        "| Vol | Chapter | Status | Build | HTML | Math | Spurious | LEGO | Prose | Registry | s | Notes |",
        "|-----|---------|--------|-------|------|------|----------|------|-------|----------|---|-------|",
    ]
    pass_n = fail_n = pending_n = 0
    for c in rows:
        st = c.get("status", "pending")
        if st == "pass":
            pass_n += 1
        elif st == "fail":
            fail_n += 1
        else:
            pending_n += 1
        notes = (c.get("notes") or "").replace("|", "\\|")[:80]
        lines.append(
            f"| {c['vol']} | {c['chapter']} | **{st}** | {yn(c.get('build_ok'))} | "
            f"{yn(not c.get('html_error_hits')) if c.get('html') else '—'} | "
            f"{yn(c.get('html_math_artifacts_clean'))} | "
            f"{yn(c.get('html_spurious_clean'))} | {yn(c.get('lego_focal_ok'))} | "
            f"{yn(c.get('prose_ok'))} | {yn(c.get('registry_ok'))} | "
            f"{c.get('build_seconds', '')} | {notes} |"
        )
    lines.extend([
        "",
        f"**Summary:** {pass_n} pass / {fail_n} fail / {pending_n} pending / {len(rows)} total",
        "",
        "Re-run one chapter: `python3 binder/tools/audit/chapter_html_verify.py --vol1 training`",
        "",
    ])
    LEDGER_MD.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    """Command-line entry point.

    ``--list`` prints chapter names and ``--report`` only regenerates the
    Markdown table. Otherwise verifies the chapters named after ``--vol1``..
    ``--vol4`` or ``--volume VOL``, saving the ledger after each one. ``--all``
    selects every chapter of each flagged volume, or of all volumes when no
    volume flag is given. Returns 0 when no chapter fails, 1 if any fails, and
    2 (after printing help) when nothing is selected; unknown chapter names
    exit through ``parser.error``.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    for vol in VOLUMES:
        parser.add_argument(
            f"--{vol}",
            nargs="*",
            metavar="CHAPTER",
            help=f"{vol} chapter(s) by stem or unnumbered alias",
        )
    parser.add_argument(
        "--volume",
        choices=list(VOLUMES),
        default=None,
        metavar="VOL",
        help=f"Select volume explicitly ({', '.join(VOLUMES)})",
    )
    parser.add_argument(
        "chapters",
        nargs="*",
        metavar="CHAPTER",
        help="Optional chapter(s) when using --volume",
    )
    parser.add_argument("--all", action="store_true", help="All chapters in selected volume(s)")
    parser.add_argument("--list", action="store_true", help="List chapters")
    parser.add_argument("--report", action="store_true", help="Regenerate markdown table only")
    parser.add_argument("--skip-build", action="store_true", help="Audit archived HTML only")
    args = parser.parse_args()

    if args.list:
        for vol, paths in CHAPTERS.items():
            print(f"\n{vol}:")
            for p in paths:
                print(f"  {p.split('/')[-1]}")
        return 0

    if args.report:
        save_ledger(load_ledger())
        print(f"Wrote {LEDGER_MD}")
        return 0

    per_vol_args: dict[str, list[str] | None] = {
        vol: getattr(args, vol, None) for vol in VOLUMES
    }
    if args.volume:
        existing = per_vol_args[args.volume]
        if existing is None:
            per_vol_args[args.volume] = list(args.chapters)
        else:
            per_vol_args[args.volume] = [*existing, *args.chapters]
    elif args.chapters:
        parser.error("Positional CHAPTER arguments require --volume VOL (or pass after --volN)")

    requested_vols = [v for v in VOLUMES if per_vol_args[v] is not None]
    targets: list[tuple[str, str]] = []
    if args.all:
        vols_to_run = requested_vols or list(VOLUMES)
        for vol in vols_to_run:
            targets.extend((vol, p) for p in CHAPTERS.get(vol, []))
    else:
        for vol in requested_vols:
            names = per_vol_args[vol] or []
            if not names:
                parser.error(f"Provide chapter names or --all for {vol}")
            for name in names:
                resolved = _resolve_chapter_name(vol, name)
                if resolved is None:
                    parser.error(f"Unknown {vol} chapter: {name}")
                targets.append((vol, resolved))

    if not targets:
        parser.print_help()
        return 2

    ledger = load_ledger()
    ledger.setdefault("chapters", {})
    fail = 0
    for vol, ch_path in targets:
        cid = _chapter_id(vol, ch_path)
        print(f"\n=== {cid} ===")
        result = verify_chapter(vol, ch_path, skip_build=args.skip_build)
        ledger["chapters"][cid] = asdict(result)
        save_ledger(ledger)
        print(f"  {result.status.upper()} ({result.build_seconds}s) — {result.notes[:120]}")
        if result.status == "fail":
            fail += 1

    print(f"\nLedger: {LEDGER_JSON}")
    print(f"Table:  {LEDGER_MD}")
    return 1 if fail else 0


if __name__ == "__main__":
    raise SystemExit(main())
