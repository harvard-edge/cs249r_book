"""``binder fix headers``: add, repair, list, or remove the ``{#sec-...}`` labels of headings."""

from __future__ import annotations

import hashlib
import re
import shutil
import time
from pathlib import Path

from rich.console import Console

console = Console()


def _simple_slugify(text: str) -> str:
    """Convert header text to a slug, removing stopwords."""
    try:
        from nltk.corpus import stopwords

        stop_words = set(stopwords.words("english"))
    except Exception:
        stop_words = {
            "a",
            "an",
            "the",
            "and",
            "or",
            "but",
            "in",
            "on",
            "at",
            "to",
            "for",
            "of",
            "with",
            "by",
            "from",
            "is",
            "it",
            "as",
            "be",
            "was",
            "are",
            "were",
            "been",
            "being",
            "have",
            "has",
            "had",
            "do",
            "does",
            "did",
            "will",
            "would",
            "could",
            "should",
            "may",
            "might",
            "shall",
            "can",
            "not",
            "no",
            "so",
            "if",
            "than",
            "that",
            "this",
            "these",
            "those",
            "then",
            "there",
            "what",
            "which",
            "who",
            "whom",
            "how",
            "when",
            "where",
            "why",
            "all",
            "each",
            "every",
            "both",
            "few",
            "more",
            "most",
            "other",
            "some",
            "such",
            "only",
            "own",
            "same",
            "too",
            "very",
        }
    words = text.lower().split()
    filtered = []
    for word in words:
        word = re.sub(r"[^\w\s]", "", word)
        if word and word not in stop_words:
            filtered.append(word)
    return "-".join(filtered)


def _generate_section_id(title, file_path, chapter_title, parent_sections=None, is_chapter=False):
    """Generate a unique section ID."""
    clean_title = _simple_slugify(title)
    if is_chapter:
        return f"sec-{clean_title}"
    clean_chapter = _simple_slugify(chapter_title)
    hierarchy = ""
    if parent_sections:
        hierarchy = "|".join(_simple_slugify(p) for p in parent_sections)
    hash_input = f"{file_path}|{chapter_title}|{title}|{hierarchy}".encode("utf-8")
    hash_suffix = hashlib.sha1(hash_input).hexdigest()[:4]
    return f"sec-{clean_chapter}-{clean_title}-{hash_suffix}"


def fix_section_ids(root: Path, action: str, force: bool, dry_run: bool, backup: bool) -> bool:
    """Manage section IDs: add, repair, list, remove."""
    header_pat = re.compile(r"^(#{1,6})\s+(.+?)(?:\s*\{[^}]*\})?$")
    div_start = re.compile(r"^:::\s*\{\.")
    div_end = re.compile(r"^:::\s*$")
    code_pat = re.compile(r"^```[^`]*$")
    sec_id_pat = re.compile(r"\{#(sec-[^}]+)\}")

    files = (
        sorted(root.rglob("*.qmd")) if root.is_dir() else ([root] if root.suffix == ".qmd" else [])
    )
    if not files:
        console.print("[yellow]No .qmd files found.[/yellow]")
        return False

    total_added = 0
    total_updated = 0
    total_removed = 0
    total_listed = 0
    id_replacements: dict[str, str] = {}

    for file in files:
        lines = file.read_text(encoding="utf-8").splitlines(keepends=True)
        in_code = False
        in_div = False
        in_html_comment = False
        modified = False
        chapter_title = None
        section_hierarchy: list[str] = []

        # Find chapter title first
        tmp_code = False
        tmp_div = False
        tmp_html_comment = False
        for line in lines:
            s = line.strip()
            # HTML comments are tracked OUTSIDE code blocks so a fence
            # inside an HTML comment (e.g. a hidden TikZ example) does
            # not flip in_code and corrupt the rest of the file's state.
            if not tmp_code:
                if "<!--" in s and "-->" not in s:
                    tmp_html_comment = True
                    continue
                if tmp_html_comment:
                    if "-->" in s:
                        tmp_html_comment = False
                    continue
            if code_pat.match(s):
                tmp_code = not tmp_code
                continue
            if tmp_code:
                continue
            if div_start.match(s):
                tmp_div = True
                continue
            if div_end.match(s):
                tmp_div = False
                continue
            if tmp_div:
                continue
            m = header_pat.match(line)
            if m and len(m.group(1)) == 1:
                chapter_title = m.group(2).strip()
                break

        if not chapter_title and action in ("add", "repair"):
            console.print(f"[yellow]⚠️ No chapter title in {file}, skipping[/yellow]")
            continue

        if action == "list":
            console.print(f"\n[cyan]📋 {file}[/cyan]")
            count = 0
            for i, line in enumerate(lines, 1):
                s = line.strip()
                if not in_code:
                    if "<!--" in s and "-->" not in s:
                        in_html_comment = True
                        continue
                    if in_html_comment:
                        if "-->" in s:
                            in_html_comment = False
                        continue
                if code_pat.match(s):
                    in_code = not in_code
                    continue
                if in_code:
                    continue
                if div_start.match(s):
                    in_div = True
                    continue
                if div_end.match(s):
                    in_div = False
                    continue
                if in_div:
                    continue
                m = header_pat.match(line)
                if not m:
                    continue
                attrs = ""
                if "{" in line:
                    a_s = line.find("{")
                    a_e = line.rfind("}")
                    if a_e > a_s:
                        attrs = line[a_s : a_e + 1]
                if ".unnumbered" in attrs:
                    continue
                count += 1
                sid = sec_id_pat.search(line)
                if sid:
                    console.print(f"  {count:3d}. {m.group(2).strip()}  →  #{sid.group(1)}")
                else:
                    console.print(f"  {count:3d}. {m.group(2).strip()}  [red](NO ID)[/red]")
            total_listed += count
            continue

        if backup and not dry_run:
            bak = f"{file}.backup.{int(time.time())}"
            shutil.copy2(file, bak)
            console.print(f"[dim]💾 Backup: {bak}[/dim]")

        for i, line in enumerate(lines):
            s = line.strip()
            if not in_code:
                if "<!--" in s and "-->" not in s:
                    in_html_comment = True
                    continue
                if in_html_comment:
                    if "-->" in s:
                        in_html_comment = False
                    continue
            if code_pat.match(s):
                in_code = not in_code
                continue
            if in_code:
                continue
            if div_start.match(s):
                in_div = True
                continue
            if div_end.match(s):
                in_div = False
                continue
            if in_div:
                continue

            m = header_pat.match(line)
            if not m:
                continue

            hashes, title = m.groups()
            level = len(hashes)

            while len(section_hierarchy) >= level:
                section_hierarchy.pop()
            section_hierarchy.append(title.strip())
            parent_sections = section_hierarchy[:-1] if len(section_hierarchy) > 1 else []

            attrs = ""
            if "{" in line:
                a_s = line.find("{")
                a_e = line.rfind("}")
                if a_e > a_s:
                    attrs = line[a_s : a_e + 1]
            if ".unnumbered" in attrs:
                continue

            existing = sec_id_pat.search(line)

            if action == "remove":
                if existing:
                    new_attrs = re.sub(r"#sec-[^}\s]+", "", attrs)
                    new_attrs = re.sub(r"\s+", " ", new_attrs).strip()
                    if new_attrs in ("{}", "{ }", ""):
                        lines[i] = f"{hashes} {title}\n"
                    else:
                        lines[i] = f"{hashes} {title} {new_attrs}\n"
                    modified = True
                    total_removed += 1
                    console.print(f"  🗑️  Removed: {title.strip()}")

            elif action == "add":
                if not existing:
                    is_ch = level == 1
                    new_id = _generate_section_id(
                        title, str(file), chapter_title, parent_sections, is_ch
                    )
                    if attrs:
                        lines[i] = f"{hashes} {title} {attrs} {{#{new_id}}}\n"
                    else:
                        lines[i] = f"{hashes} {title} {{#{new_id}}}\n"
                    modified = True
                    total_added += 1
                    console.print(f"  ➕ Added: {title.strip()} → #{new_id}")

            elif action == "repair":
                is_ch = level == 1
                new_id = _generate_section_id(
                    title, str(file), chapter_title, parent_sections, is_ch
                )
                if existing:
                    old_id = existing.group(1)
                    if old_id != new_id:
                        id_replacements[old_id] = new_id
                        new_attrs = re.sub(r"#sec-[^}\s]+", f"#{new_id}", attrs)
                        lines[i] = f"{hashes} {title} {new_attrs}\n"
                        modified = True
                        total_updated += 1
                        console.print(f"  🔄 {title.strip()}: {old_id} → {new_id}")
                else:
                    if attrs:
                        lines[i] = f"{hashes} {title} {attrs} {{#{new_id}}}\n"
                    else:
                        lines[i] = f"{hashes} {title} {{#{new_id}}}\n"
                    modified = True
                    total_added += 1
                    console.print(f"  ➕ Added: {title.strip()} → #{new_id}")

        if modified and not dry_run:
            file.write_text("".join(lines), encoding="utf-8")
            console.print(f"[green]✅ Saved: {file}[/green]")

    # Summary
    console.print("\n[bold]Summary:[/bold]")
    if action == "list":
        console.print(f"  Total sections: {total_listed}")
    else:
        console.print(f"  Added: {total_added}  Updated: {total_updated}  Removed: {total_removed}")
        if dry_run:
            console.print("[dim]  (dry-run — no files modified)[/dim]")
        if id_replacements and action == "repair":
            console.print(f"  [yellow]{len(id_replacements)} ID replacement(s) collected[/yellow]")
            console.print("  [dim]Run cross-reference update separately if needed.[/dim]")

    return True
