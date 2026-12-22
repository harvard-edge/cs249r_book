"""Find the chapter source, line and section behind a place in a built PDF."""

from __future__ import annotations

import re
import sys
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple


@dataclass(frozen=True)
class CalloutBlock:
    """A source callout block and its likely manual page-break controls."""

    start_line: int
    end_line: int
    fence: str
    title: str
    kind: str
    existing_breaks: List[int]


def repo_root_for(pdf_path: Path) -> Optional[Path]:
    """Return the nearest of up to eight PDF ancestors that contains ``books/``, or None."""
    cur = Path(pdf_path).resolve().parent
    for _ in range(8):
        if (cur / "books").is_dir():
            return cur
        if cur.parent == cur:
            break
        cur = cur.parent
    return None


def volume_from_pdf_path(pdf_path: Path) -> Optional[str]:
    """Infer ``vol1`` to ``vol4`` from the deepest path component naming a volume.

    Returns None when no component names a volume.
    """
    for component in reversed(Path(pdf_path).parts):
        match = re.search(r"(?:^|[^a-z0-9])vol([1-4])(?:$|[^a-z0-9])", component.lower())
        if match:
            return f"vol{match.group(1)}"
    return None


def build_source_map(pdf_path: Path) -> Dict[str, Path]:
    """Return ``{chapter_title -> QMD path}``, scoped to the PDF volume when known.

    Volumes share chapter titles such as "Introduction". Source localization
    therefore scans only the matching ``volN`` tree when the PDF path/name
    identifies a volume.
    """
    repo_root = repo_root_for(pdf_path)
    if repo_root is None:
        return {}

    contents = repo_root / "books"
    volume = volume_from_pdf_path(pdf_path)
    if volume and (contents / volume).is_dir():
        vol_dirs = [contents / volume]
    else:
        vol_dirs = [path for path in sorted(contents.glob("vol[1-4]")) if path.is_dir()]
    out: Dict[str, Path] = {}
    for vol_dir in vol_dirs:
        for chapter_dir in sorted(vol_dir.iterdir()):
            if not chapter_dir.is_dir():
                continue
            qmd = chapter_dir / f"{chapter_dir.name}.qmd"
            if not qmd.exists():
                continue
            try:
                with qmd.open(encoding="utf-8") as f:
                    for line in f:
                        line = line.rstrip("\n")
                        if line.startswith("# ") and not line.startswith("##"):
                            title = line[2:].strip()
                            hash_idx = title.find("{#")
                            if hash_idx != -1:
                                title = title[:hash_idx].rstrip()
                            out[title] = qmd.relative_to(repo_root)
                            break
            except OSError:
                continue
    return out


def parse_chapter_filter(raw: str) -> List[str]:
    """Split a comma-separated chapter filter into trimmed, non-empty entries."""
    return [part.strip() for part in (raw or "").split(",") if part.strip()]


def chapter_key(text: str) -> str:
    """Normalize text to lowercase alphanumeric words separated by single spaces."""
    return re.sub(r"[^a-z0-9]+", " ", (text or "").lower()).strip()


def matches_chapter(
    chapter: str,
    chapter_filter: Optional[List[str]],
) -> bool:
    """True when a chapter title passes the filter; an empty filter matches everything."""
    if not chapter_filter:
        return True
    ckey = chapter_key(chapter)
    cslug = ckey.replace(" ", "-")
    for raw in chapter_filter:
        wanted_key = chapter_key(raw)
        wanted_slug = wanted_key.replace(" ", "-")
        if not wanted_key:
            continue
        if wanted_key == ckey or wanted_slug == cslug:
            return True
        if wanted_key in ckey:
            return True
    return False


def source_key(text: str) -> str:
    """Normalize source/rendered text for fuzzy line localization."""
    text = unicodedata.normalize("NFKC", text)
    return re.sub(r"[^0-9a-z]+", "", text.lower())


def find_source_line(
    qmd_path: Path,
    detail: str,
    allow_short: bool = True,
) -> int:
    """Find a line in the QMD file matching the detail text (1-indexed, or 0)."""
    if not detail or not qmd_path.exists():
        return 0
    raw_needle = source_key(detail)
    if len(raw_needle) < 12:
        return 0
    title_key = ""
    title_raw = detail.split(":", 1)[0] if ":" in detail else ""
    if title_raw:
        title_key = source_key(re.sub(r"^\s*\d+\s+", "", title_raw))
    needles = []
    had_leading_digits = bool(re.match(r"^\d+", raw_needle))
    bases = [raw_needle]
    stripped = re.sub(r"^\d+", "", raw_needle)
    if stripped and stripped != raw_needle:
        bases.append(stripped)
    for base in bases:
        if allow_short:
            lengths = (48, 32, 24, 16, 12)
            for n in lengths:
                if len(base) >= n:
                    needles.append(base[:n])
        else:
            needles.append(base[: min(48, len(base))])
    needles = list(dict.fromkeys(needles))
    try:
        lines = qmd_path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return 0
    if had_leading_digits:
        if len(title_key) >= 12:
            for i, raw in enumerate(lines, start=1):
                if not raw.lstrip().startswith("[^"):
                    continue
                bold_titles = re.findall(r"\*\*(.*?)\*\*", raw)
                for bold in bold_titles:
                    bold_key = source_key(bold)
                    if len(bold_key) >= 12 and (
                        title_key in bold_key or bold_key in title_key
                    ):
                        return i
        for i, raw in enumerate(lines, start=1):
            if not raw.lstrip().startswith("[^"):
                continue
            haystack = source_key(raw)
            if any(needle and needle in haystack for needle in needles):
                return i
    for i, raw in enumerate(lines, start=1):
        haystack = source_key(raw)
        if any(needle and needle in haystack for needle in needles):
            return i
    for i in range(len(lines) - 1):
        haystack = source_key(lines[i] + " " + lines[i + 1])
        if any(needle and needle in haystack for needle in needles):
            return i + 1
    return 0


def find_callout_blocks(qmd_path: Path) -> List[CalloutBlock]:
    """Return source callout divs with balanced fence bounds."""
    if not qmd_path.exists():
        return []
    try:
        lines = qmd_path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return []

    open_re = re.compile(r"^(?P<fence>:{3,})\s*\{(?P<attrs>[^}]*)\}\s*$")
    close_re = re.compile(r"^(?P<fence>:{3,})\s*$")
    stack: List[Tuple[str, int, str]] = []
    blocks: List[CalloutBlock] = []

    for i, line in enumerate(lines, start=1):
        opened = open_re.match(line.strip())
        if opened:
            attrs = opened.group("attrs")
            if "callout-" in attrs:
                stack.append((opened.group("fence"), i, attrs))
            continue

        closed = close_re.match(line.strip())
        if not closed or not stack:
            continue
        fence = closed.group("fence")
        if fence != stack[-1][0]:
            continue
        open_fence, start, attrs = stack.pop()
        body = lines[start:i]
        title_m = re.search(r'title="([^"]+)"', attrs)
        title = title_m.group(1) if title_m else ""
        kind_m = re.search(r"\.([A-Za-z0-9_-]*callout-[A-Za-z0-9_-]+)", attrs)
        kind = kind_m.group(1) if kind_m else "callout"
        breaks = [
            line_no
            for line_no, raw in enumerate(body, start=start + 1)
            if r"\tcbbreak" in raw
        ]
        blocks.append(
            CalloutBlock(
                start_line=start,
                end_line=i,
                fence=open_fence,
                title=title,
                kind=kind,
                existing_breaks=breaks,
            )
        )

    return blocks


def callout_block_for_line(
    qmd_path: Path,
    line_num: int,
) -> Optional[CalloutBlock]:
    """Return the innermost callout block in a QMD file that contains a line, or None."""
    if line_num <= 0:
        return None
    containing = [
        block
        for block in find_callout_blocks(qmd_path)
        if block.start_line <= line_num <= block.end_line
    ]
    if not containing:
        return None
    return min(containing, key=lambda b: b.end_line - b.start_line)


def semantic_callout_break_line(
    qmd_path: Path,
    block: CalloutBlock,
    target_line: int,
) -> int:
    """Choose the nearest stable semantic boundary before *target_line*."""
    try:
        lines = qmd_path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return target_line

    start = max(block.start_line + 1, 1)
    end = min(target_line, len(lines))
    for line_no in range(end, start - 1, -1):
        raw = lines[line_no - 1].strip()
        if not raw:
            continue
        if raw.startswith("```"):
            continue
        if raw.startswith("**") or raw.startswith("***"):
            return line_no
        if re.match(r"^[-*]\s+\*\*", raw):
            return line_no
        if re.match(r"^\d+\.\s+\*\*", raw):
            return line_no
        if raw.startswith("| **"):
            return line_no
    return target_line


def suggest_callout_break_fix(
    repo_root: Path,
    source_file: str,
    source_line: int,
    detail: str,
) -> str:
    """Return a rendered-PDF callout split recipe for a gap finding."""
    if not source_file or source_line <= 0:
        return (
            "callout gap: locate the next-page callout source, then insert "
            "\\tcbbreak at the first semantic label that appears on the "
            "next page"
        )
    qmd_path = repo_root / source_file
    block = callout_block_for_line(qmd_path, source_line)
    if block is None:
        return (
            f"callout gap near {source_file}:{source_line}: source line is "
            "not inside a callout block; inspect adjacent block movement"
        )

    candidate = semantic_callout_break_line(
        qmd_path,
        block,
        source_line,
    )
    title_suffix = f' "{block.title}"' if block.title else ""
    block_ref = (
        f"{block.kind}"
        f"{title_suffix}"
        f" ({source_file}:{block.start_line}-{block.end_line})"
    )

    first_content = block.start_line + 1
    if candidate <= first_content + 1:
        return (
            f"callout gap: {block_ref} starts too late for the remaining "
            "page; move the whole callout or its lead-in earlier before "
            "adding micro-spacing"
        )

    later_breaks = [line for line in block.existing_breaks if line > candidate]
    earlier_breaks = [line for line in block.existing_breaks if line <= candidate]
    if later_breaks:
        return (
            f"callout gap: move existing \\tcbbreak from line "
            f"{later_breaks[0]} to before line {candidate} in {block_ref}"
        )
    if earlier_breaks:
        return (
            f"callout gap: existing \\tcbbreak at line {earlier_breaks[-1]} "
            f"is before the next-page start; add another \\tcbbreak before "
            f"line {candidate} in {block_ref}"
        )
    return (
        f"callout gap: insert \\tcbbreak before line {candidate} in "
        f"{block_ref}"
    )


def find_section(qmd_path: Path, line_num: int) -> str:
    """Walk backwards from *line_num* to find the nearest H2/H3 heading."""
    if not qmd_path.exists() or line_num <= 0:
        return ""
    try:
        with qmd_path.open(encoding="utf-8") as f:
            lines = f.readlines()
    except OSError:
        return ""
    start = min(line_num, len(lines)) - 1
    for i in range(start, -1, -1):
        line = lines[i].rstrip("\n")
        m = None
        if line.startswith("### "):
            m = line[4:]
        elif line.startswith("## "):
            m = line[3:]
        if m is not None:
            hash_idx = m.find("{#")
            if hash_idx != -1:
                m = m[:hash_idx]
            return m.strip()
    return ""


def locate_text(repo_root: Optional[Path],
    source_map: Dict[str, Path],
    chapter: str,
    line_texts: List[str],
) -> Tuple[str, int, str]:
    """Find the source file, line, and section for margin text on a chapter's page.

    Candidate texts are tried longest first against the chapter's QMD. Returns ``("", 0, "")``
    when the chapter has no mapped source, and the file with line 0 and no section when nothing
    matches or the repository root is unknown.
    """
    qmd = source_map.get(chapter)
    if qmd is None:
        return "", 0, ""
    src_file, src_line, section = str(qmd), 0, ""
    if repo_root is not None and line_texts:
        abs_path = repo_root / qmd
        # Try the longest margin lines first — caption text matches the
        # source line more reliably than a short wrapped fragment.
        for cand in sorted(line_texts, key=len, reverse=True):
            src_line = find_source_line(abs_path, cand)
            if src_line > 0:
                break
        if src_line > 0:
            section = find_section(abs_path, src_line)
    return src_file, src_line, section


def clickable_source(rel_path: str, repo_root: Path) -> str:
    """Wrap a repo-relative ``source_file`` as an OSC 8 terminal hyperlink.

    The visible text stays the relative path, but a cmd+click (Ghostty, iTerm2)
    opens the file via its absolute ``file://`` URL. The escape is emitted only
    when stdout is an interactive TTY, so a redirected/piped CSV stays plain and
    grep-able (the raw relative path, no control characters). Ghostty needs an
    absolute, schemed URL to resolve a path — a bare relative path is never
    clickable — so the link target is always the resolved absolute path.
    """
    if not rel_path or not sys.stdout.isatty():
        return rel_path
    try:
        target = (repo_root / rel_path).resolve().as_uri()
    except (OSError, ValueError):
        return rel_path
    esc = "\033"
    return f"{esc}]8;;{target}{esc}\\{rel_path}{esc}]8;;{esc}\\"
