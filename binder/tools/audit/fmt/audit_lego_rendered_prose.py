#!/usr/bin/env python3
"""Verify every LEGO inline ref against rendered HTML prose context.

For each ``{python} Class.field`` reference in a chapter:

1. Exec cells and resolve the export value (same namespace as Quarto).
2. Locate that value in archived chapter HTML narrative text.
3. Extract the surrounding sentence/paragraph from HTML.
4. Substitute the value into the QMD source line and compare.
5. Flag mechanical prose defects (missing render, duplicate units, spurious .0,
   literal ``{python}`` leaks, empty context).

Usage (repo root, after HTML archive exists)::

    PYTHONPATH=mlsysim python3 binder/tools/audit/fmt/audit_lego_rendered_prose.py
    PYTHONPATH=mlsysim python3 binder/tools/audit/fmt/audit_lego_rendered_prose.py \\
        --markdown binder/tools/audit/artifacts/lego_rendered_prose_audit.md
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from collections import defaultdict
from functools import lru_cache

sys.path.insert(0, str(Path(__file__).resolve().parent))

from audit_lego_html import (  # noqa: E402
    _match_html,
    _html_matches,
    INLINE,
    _chapter_paths,
    _chapter_name_matches,
    _comparison_text,
    _exec_cells,
    _html_narrative,
    _display_kind,
)

from cell_exec import qmd_blocks

try:
    from bs4 import BeautifulSoup
except ImportError as exc:  # pragma: no cover
    raise SystemExit("audit_lego_rendered_prose.py requires beautifulsoup4") from exc

UNIT_SUFFIXES = (
    " GB",
    " MB",
    " KB",
    " TB",
    " ms",
    " s",
    " kW",
    " W",
    " FLOP/byte",
    " tokens",
    " GPUs",
    " percent",
    " USD",
    " GPU-hour",
    " GPU-hours",
    " MWh",
    " kWh",
)


def _html_paragraphs(html: Path) -> list[str]:
    """Split a chapter's rendered HTML into whitespace-collapsed prose blocks.

    Reads ``<main>`` (or ``<body>``) after removing script, style, pre, and code
    elements, and collects the text of paragraphs, list items, table cells,
    captions, blockquotes, definition bodies, and h3-h5 headings, plus any
    callout/notebook/lighthouse element whose text is not already collected.
    Falls back to the whole narrative as one block when nothing matches, and
    returns an empty list when the page has neither ``<main>`` nor ``<body>``.
    """
    soup = BeautifulSoup(html.read_text(encoding="utf-8"), "html.parser")
    main = soup.find("main") or soup.body
    if not main:
        return []
    for tag in main(["script", "style", "pre", "code"]):
        tag.decompose()
    paras: list[str] = []
    for el in main.find_all(["p", "li", "tr", "td", "th", "caption", "figcaption", "blockquote", "dd", "h1", "h2", "h3", "h4", "h5", "h6"]):
        text = " ".join(el.get_text(separator=" ").split())
        if text:
            paras.append(text)
    for el in main.find_all(class_=re.compile(r"callout|notebook|lighthouse", re.I)):
        text = " ".join(el.get_text(separator=" ").split())
        if text and text not in paras:
            paras.append(text)
    if not paras:
        paras.append(_html_narrative(html))
    return paras


@lru_cache(maxsize=4096)
def _words(text: str) -> tuple[str, ...]:
    return tuple(re.findall(r"[^\W_]+", _comparison_text(text, math=True).casefold()))


def _flanks(line: str, m: re.Match) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Take adjacent source words from this sentence, stopping at another inline."""
    def visible(fragment: str):
        # Index subentries use "!", which is punctuation only *outside* the tag.
        fragment = re.sub(r"\\index\{[^{}]*\}|\{[#.][^}]*\}|\[\^[^\]]+\]:?", " ", fragment)
        return re.sub(r"!?\[([^\]]*)\]\([^)]*\)", r"\1", fragment)

    left = visible(INLINE.split(line[:m.start()])[-1])
    tail = re.sub(r"^/[\w-]+", "", line[m.end():])
    right = visible(INLINE.split(tail)[0])
    return _words(re.split(r"[.!?;]", left)[-1])[-4:], _words(re.split(r"[.!?;]", right)[0])[:4]


def _locate(value, kind, prefix, tail, flanks, paragraphs, full_html, ambiguous):
    """Separate missing displays, misplaced displays, and unmappable source context."""
    left, right = flanks
    if not _match_html(value, kind, full_html, tail, prefix):
        return [], "VALUE_MISSING"
    if ambiguous or not (left or right):
        return [], "CONTEXT_UNRESOLVED"

    possible_source = False
    for paragraph in paragraphs:
        # Whitespace and inline styling can change while the neighboring words
        # stay in the same order. Match on *both* sides when both are available.
        words = " " + " ".join(_words(paragraph)) + " "
        if any(" " + " ".join(side) + " " not in words for side in (left, right) if side):
            continue
        possible_source = True
        for text, span in _html_matches(value, kind, paragraph, tail, prefix):
            before = _words(text[:span.start()])
            after = _words(text[span.end():])
            if left and before[-len(left):] != left:
                continue
            if right and after[:len(right)] != right:
                continue
            return [text[max(0, span.start() - 110):span.end() + 110]], "MATCHED"
    return [], "CONTEXT_MISMATCH" if possible_source else "CONTEXT_UNRESOLVED"


def _duplicate_unit_after_value(qmd_line: str, ref: str, value: str) -> str | None:
    """Closed-formatter value followed by the same unit typed in prose.

    2026-06-07: rewritten after mutation testing showed the original version
    received the WHOLE substituted line and compared the line's end against the
    unit suffixes — it could effectively never fire ("150 ms ms" passed). Now
    checks the prose immediately after each `{python} ref` token in the QMD
    source line against the unit the formatter already emitted.
    """
    val = value.strip()
    for suffix in UNIT_SUFFIXES:
        if not val.endswith(suffix):
            continue
        unit = suffix.strip()
        for match in INLINE.finditer(qmd_line):
            tail = qmd_line[match.end():]
            if match[1] == ref and re.match(rf"(?i)\s*{re.escape(unit)}\b", tail):
                return f"duplicate unit '{unit}' after closed formatter value"
    return None


def _mechanical_issues(
    *,
    ref: str,
    value: str,
    qmd_line: str,
    location: str,
    full_html: str,
) -> list[str]:
    """Report missing displays, failed local attribution, leaked tokens, and duplicate units."""
    issues: list[str] = []
    if "{python}" in full_html:
        issues.append("literal {python} in HTML")
    if location != "MATCHED":
        issues.append({
            "VALUE_MISSING": "value absent from the HTML narrative",
            "CONTEXT_MISMATCH": "value present elsewhere but missing at the source wording",
            "CONTEXT_UNRESOLVED": "value present; source wording could not identify its location",
        }[location])
    dup = _duplicate_unit_after_value(qmd_line, ref, value)
    if dup:
        issues.append(dup)
    # Spurious .0 is covered by chapter-level audit_html; skip here — wide HTML
    # context windows pick up unrelated formula terms (e.g. times 1.0 nearby).
    return issues


def audit_chapter(vol: str, name: str, qmd: Path, html: Path) -> dict:
    """Audit every inline ``{python}`` ref in one chapter against its HTML.

    Executes the chapter's python cells in a shared namespace, then for each
    ref outside a cell records the resolved value, the QMD line with all refs
    substituted, the HTML contexts found, and the mechanical issues. Returns a
    row dict whose ``status`` is ``NO_QMD``, ``NO_HTML``, ``EXEC_FAIL`` (with
    ``exec_error``), ``PASS``, ``FAIL``, or ``NO_REFS``; a ref that raises
    during resolution or checking is recorded as ``RESOLVE_FAIL``.
    """
    row: dict = {
        "vol": vol,
        "chapter": name,
        "refs_total": 0,
        "refs_pass": 0,
        "refs": [],
        "status": "PASS",
    }
    if not qmd.is_file():
        row["status"] = "NO_QMD"
        return row
    if not html.is_file():
        row["status"] = "NO_HTML"
        return row

    displays, _, exec_err = _exec_cells(qmd)
    if exec_err:
        row["status"] = "EXEC_FAIL"
        row["exec_error"] = exec_err
        return row

    content = qmd.read_text(encoding="utf-8")
    lines = content.splitlines()
    paragraphs = _html_paragraphs(html)
    full_html = _html_narrative(html)
    chapter_ok = True
    prose = {n: line for kind, n, line in qmd_blocks(lines) if kind == "prose"}
    references = []
    flank_refs = defaultdict(set)
    for n, line in prose.items():
        for m in INLINE.finditer(line):
            # An author can wrap a sentence onto another source line. Extend
            # within its paragraph only when the reference is at a line edge.
            before = prose.get(n - 1, "") + " " if not line[:m.start()].strip() else ""
            after = " " + prose.get(n + 1, "") if not line[m.end():].strip() else ""
            source = before + line + after
            position = INLINE.match(source, len(before) + m.start())
            flanks = _flanks(source, position)
            flank_refs[flanks].add((m[1], displays[n, m.start()]))
            references.append((n, line, m, flanks))

    for line_no, qmd_line, m, flanks in references:
        ref = m[1]
        entry: dict = {
            "ref": ref,
            "qmd_line": line_no,
            "qmd_source": qmd_line.strip()[:240],
        }
        try:
            value = displays[line_no, m.start()]
            if value.startswith("<MISSING:"):
                raise ValueError(value)
            kind = _display_kind(ref)
            entry["expected"] = value[:160]
            entry["kind"] = kind
            qmd_rendered = INLINE.sub(lambda token: displays[line_no, token.start()], qmd_line)
            entry["qmd_rendered"] = " ".join(qmd_rendered.split())[:320]
            html_contexts, location = _locate(
                value, kind, qmd_line[:m.start()], qmd_line[m.end():], flanks, paragraphs, full_html,
                len(flank_refs[flanks]) > 1,
            )
            entry["location"] = location
            entry["html_contexts"] = html_contexts
            issues = _mechanical_issues(
                ref=ref,
                value=value,
                qmd_line=qmd_line,
                location=location,
                full_html=full_html,
            )
            entry["issues"] = issues
            entry["status"] = "PASS" if not issues else "FAIL"
            if location == "CONTEXT_UNRESOLVED" and len(issues) == 1:
                entry["status"] = "UNRESOLVED"
            if issues:
                chapter_ok = False
            else:
                row["refs_pass"] += 1
        except Exception as exc:
            entry["status"] = "RESOLVE_FAIL"
            entry["error"] = str(exc)
            chapter_ok = False
        row["refs"].append(entry)
        row["refs_total"] += 1

    if not row["refs"]:
        row["status"] = "NO_REFS"
    elif not chapter_ok:
        statuses = {entry["status"] for entry in row["refs"]}
        row["status"] = "UNRESOLVED" if statuses <= {"UNRESOLVED", "PASS"} else "FAIL"
    return row


def _write_full_markdown(path: Path, report: list[dict]) -> None:
    """Human-readable corpus: every ref with QMD substitution + HTML context."""
    lines = ["# LEGO rendered prose — full corpus review", ""]
    for row in sorted(report, key=lambda r: (r.get("vol", ""), r.get("chapter", ""))):
        if row.get("status") in ("NO_QMD", "NO_HTML", "EXEC_FAIL"):
            lines.append(f"## {row.get('vol')}/{row.get('chapter')} — {row.get('status')}")
            if row.get("exec_error"):
                lines.append(f"- {row['exec_error']}")
            lines.append("")
            continue
        lines.append(
            f"## {row.get('vol')}/{row.get('chapter')} "
            f"({row.get('refs_pass', 0)}/{row.get('refs_total', 0)} pass)"
        )
        lines.append("")
        for ref_row in row.get("refs", []):
            status = ref_row.get("status", "?")
            lines.append(f"### L{ref_row.get('qmd_line')} `{ref_row.get('ref')}` — **{status}**")
            lines.append(f"- **Expected:** `{ref_row.get('expected', ref_row.get('error', ''))}`")
            lines.append(f"- **QMD rendered:** {ref_row.get('qmd_rendered', ref_row.get('qmd_source', ''))}")
            contexts = ref_row.get("html_contexts") or []
            if contexts:
                for i, ctx in enumerate(contexts, 1):
                    lines.append(f"- **HTML {i}:** …{ctx}…")
            else:
                lines.append("- **HTML:** *(no context extracted)*")
            for issue in ref_row.get("issues") or []:
                lines.append(f"- **Issue:** {issue}")
            lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def _write_markdown(path: Path, report: list[dict]) -> None:
    """Write the failure digest: a summary line plus every non-passing ref.

    Only chapters with status ``FAIL``, ``EXEC_FAIL``, or ``NO_HTML`` get a
    section, and within them only refs whose status is not ``PASS``.
    """
    lines = [
        "# LEGO rendered prose audit",
        "",
        "Every `{python}` ref: QMD line with substitution + HTML prose context.",
        "",
    ]
    total = sum(r.get("refs_total", 0) for r in report)
    passed = sum(r.get("refs_pass", 0) for r in report)
    fails = sum(1 for r in report if r.get("status") != "PASS")
    lines.append(f"**Summary:** {passed}/{total} refs pass mechanical checks; {fails} chapters requiring review.")
    lines.append("")

    for row in sorted(report, key=lambda r: (r.get("vol", ""), r.get("chapter", ""))):
        if row.get("status") == "PASS":
            continue
        lines.append(f"## {row.get('vol')}/{row.get('chapter')} — {row.get('status')}")
        lines.append("")
        for ref_row in row.get("refs", []):
            if ref_row.get("status") == "PASS":
                continue
            lines.append(f"### L{ref_row.get('qmd_line')} `{ref_row.get('ref')}` — {ref_row.get('status')}")
            if ref_row.get("error"):
                lines.append(f"- **Error:** {ref_row['error']}")
            if ref_row.get("expected"):
                lines.append(f"- **Expected:** `{ref_row['expected']}`")
            lines.append(f"- **QMD rendered:** {ref_row.get('qmd_rendered', '')}")
            for i, ctx in enumerate(ref_row.get("html_contexts") or [], 1):
                lines.append(f"- **HTML context {i}:** …{ctx}…")
            for issue in ref_row.get("issues") or []:
                lines.append(f"- **Issue:** {issue}")
            lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    """Run the audit over all chapters (or ``--chapter``) and write reports.

    Writes the JSON report, the markdown failure digest, and one full
    per-chapter review under ``artifacts/lego_chapter_reports/`` (skipping
    ``NO_QMD``/``NO_HTML`` chapters); the corpus-wide
    ``lego_rendered_prose_full.md`` is written only when ``--chapter`` is not
    given. Any incomplete chapter or failed reference produces a nonzero exit.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", type=Path, help="Write JSON report")
    parser.add_argument("--markdown", type=Path, help="Write markdown failure digest")
    parser.add_argument("--chapter", help="Single chapter slug vol1/name")
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[4]
    paths = _chapter_paths(root)
    if args.chapter:
        paths = [p for p in paths if _chapter_name_matches(p[0], p[1], args.chapter)]

    if not paths:
        parser.error(f"no pages with inline Python matched {args.chapter or root}")

    report = [audit_chapter(vol, name, qmd, html) for vol, name, qmd, html in paths]

    json_path = args.json or root / "binder/tools/audit/artifacts/lego_rendered_prose_audit.json"
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    md_path = args.markdown or root / "binder/tools/audit/artifacts/lego_rendered_prose_audit.md"
    md_path.parent.mkdir(parents=True, exist_ok=True)
    _write_markdown(md_path, report)
    reports_dir = root / "binder/tools/audit/artifacts/lego_chapter_reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    for row in report:
        if row.get("status") in ("NO_QMD", "NO_HTML"):
            continue
        ch_report = reports_dir / f"{row['vol']}_{row['chapter']}_rendered_prose.md"
        _write_full_markdown(ch_report, [row])
    full_md = md_path.with_name("lego_rendered_prose_full.md")
    if not args.chapter:
        _write_full_markdown(full_md, report)

    total_refs = sum(r.get("refs_total", 0) for r in report)
    pass_refs = sum(r.get("refs_pass", 0) for r in report)
    ch_pass = sum(1 for r in report if r.get("status") == "PASS")

    print("LEGO rendered prose audit (HTML context + mechanical checks)")
    print("=" * 72)
    print(f"Chapters: {len(report)} | chapter PASS: {ch_pass} | refs PASS: {pass_refs}/{total_refs}")
    print(f"JSON: {json_path}")
    print(f"Markdown failures: {md_path}")
    if not args.chapter:
        print(f"Full corpus review: {full_md}")
    for row in report:
        if row.get("status") != "PASS":
            print(f"FAIL {row.get('vol')}/{row.get('chapter')}: {row.get('status')} "
                  f"({row.get('refs_pass', 0)}/{row.get('refs_total', 0)} refs)")
        else:
            rep = reports_dir / f"{row['vol']}_{row['chapter']}_rendered_prose.md"
            print(f"PASS {row.get('vol')}/{row.get('chapter')}: "
                  f"{row.get('refs_pass', 0)}/{row.get('refs_total', 0)} refs — report {rep}")
    return int(any(r.get("status") != "PASS" for r in report))


if __name__ == "__main__":
    sys.exit(main())
