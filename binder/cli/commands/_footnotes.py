"""``binder fix footnotes``: tidy, move, or remove footnotes."""

from __future__ import annotations

import re
import shutil
from pathlib import Path

from rich.console import Console

from binder.cli.core.qmd import fenced_line_mask, iter_qmd_files

console = Console()

_REFERENCE = re.compile(r"\[\^([^\]]+)\]")
_DEFINITION = re.compile(r"\[\^([^\]]+)\]:")
_STARTS_A_BLOCK = re.compile(r"\[\^[^\]]+\]:|:::|```|~~~|#")

# Indented text, a list item, or a caption, which belongs with what is above it.
_CONTINUES = re.compile(r"\s|(?:[-*+:]|Table:|\(?(?:\w{1,4}|@\w*|#)[.)])\s")


def _is_code_or_comment(lines: list[str]) -> list[bool]:
    """Mark the lines of fenced code and of HTML comments, where nothing is a footnote."""
    mask = fenced_line_mask(lines)
    inside = False
    for i, line in enumerate(lines):
        if mask[i]:
            continue
        opened = inside or "<!--" in line
        inside = opened and "-->" not in line.rpartition("<!--")[2]
        mask[i] = opened
    return mask


def _definitions(lines: list[str], skipped: list[bool]) -> dict[str, range]:
    """Return the lines of each footnote definition, up to the end of its last paragraph."""
    found: dict[str, range] = {}
    for start, line in enumerate(lines):
        match = _DEFINITION.match(line)
        if skipped[start] or not match or match[1] in found:
            continue
        end = start + 1
        while end < len(lines) and lines[end].strip() and not _STARTS_A_BLOCK.match(lines[end]):
            end += 1
        for i in range(end, len(lines)):  # further paragraphs are indented
            if lines[i].startswith(("    ", "\t")) and lines[i].strip():
                end = i + 1
            elif lines[i].strip():
                break
        found[match[1]] = range(start, end)
    return found


def _reorganize(text: str) -> str:
    """Put each definition after the paragraph, list, or table that first cites it.

    A definition that nothing cites stays where it is.
    """
    lines = text.split("\n")
    skipped = _is_code_or_comment(lines)
    definitions = _definitions(lines, skipped)
    inside = {i for span in definitions.values() for i in span}
    cites = {
        i: [note for note in _REFERENCE.findall(line) if note in definitions]
        for i, line in enumerate(lines)
        if i not in inside and not skipped[i]
    }
    moved: set[int] = set()
    for note in {note for notes in cites.values() for note in notes}:
        span = definitions[note]
        moved.update(span)
        if span.stop < len(lines) - 1 and not lines[span.stop].strip():
            moved.add(span.stop)  # the blank line that set it apart

    kept = [i for i in range(len(lines)) if i not in moved]
    result: list[str] = []
    pending: list[str] = []
    placed: set[str] = set()
    for position, i in enumerate(kept):
        result.append(lines[i])
        for note in cites.get(i, []):
            if note not in placed:
                pending.append(note)
                placed.add(note)
        rest = kept[position + 1 :]
        if not pending or skipped[i] or (rest and lines[rest[0]].strip()):
            continue
        # Here a definition would swallow indented text, split a list, or part a table from
        # its caption, so wait for the next gap.
        following = next((lines[j] for j in rest if lines[j].strip()), "")
        if not _CONTINUES.match(following):
            for note in pending:
                result += ["", *(lines[j] for j in definitions[note])]
            pending = []
    for note in pending:
        result += ["", *(lines[j] for j in definitions[note])]
    text = "\n".join(result)
    return text.rstrip("\n") + "\n" if moved and text.endswith("\n") else text


def fix_footnotes(root: Path, action: str, dry_run: bool, backup: bool) -> bool:
    """Manage footnotes: cleanup, reorganize, remove."""
    ref_pat = re.compile(r"\[\^([^]]+)\]")
    def_pat = re.compile(r"^\[\^([^]]+)\]:\s*(.+)$", re.MULTILINE)

    files = iter_qmd_files(root)
    if not files:
        console.print("[yellow]No .qmd files found.[/yellow]")
        return False

    total_modified = 0
    total_issues_fixed = 0

    for file in files:
        content = file.read_text(encoding="utf-8")
        original = content

        if action == "cleanup":
            # Remove undefined refs and unused defs
            fn_defs = {m.group(1): m.group(2) for m in def_pat.finditer(content)}
            fn_refs: set[str] = set()
            lines = content.split("\n")
            for line in lines:
                for m in ref_pat.finditer(line):
                    fn_id = m.group(1)
                    dm = def_pat.match(line)
                    if dm and dm.group(1) == fn_id:
                        continue
                    fn_refs.add(fn_id)

            undefined = fn_refs - set(fn_defs.keys())
            unused = set(fn_defs.keys()) - fn_refs
            if not undefined and not unused:
                continue

            # Remove undefined refs
            for ref_id in undefined:
                content = re.sub(rf"\[\^{re.escape(ref_id)}\]", "", content)
                total_issues_fixed += 1

            # Remove unused defs
            new_lines = []
            skip = False
            for line in content.split("\n"):
                dm = re.match(r"^\[\^([^]]+)\]:", line)
                if dm and dm.group(1) in unused:
                    skip = True
                    total_issues_fixed += 1
                    continue
                if skip:
                    if line and (line[0] in (" ", "\t")):
                        continue
                    elif not line.strip():
                        skip = False
                        continue
                    else:
                        skip = False
                new_lines.append(line)
            content = "\n".join(new_lines)

        elif action == "remove":
            # Remove all footnote refs and defs
            fn_defs = {m.group(1) for m in def_pat.finditer(content)}
            fn_refs_set: set[str] = set()
            for m in ref_pat.finditer(content):
                fn_refs_set.add(m.group(1))

            for ref_id in fn_refs_set:
                content = re.sub(rf"\[\^{re.escape(ref_id)}\]", "", content)

            new_lines = []
            skip = False
            for line in content.split("\n"):
                if re.match(r"^\[\^[^\]]+\]:", line):
                    skip = True
                    continue
                if skip:
                    if line and (line[0] in (" ", "\t")):
                        continue
                    elif not line.strip():
                        skip = False
                        continue
                    else:
                        skip = False
                new_lines.append(line)
            content = "\n".join(new_lines)

        elif action == "reorganize":
            content = _reorganize(content)

        if content != original:
            total_modified += 1
            if backup and not dry_run:
                bak = file.with_suffix(file.suffix + ".bak")
                shutil.copy2(file, bak)
            if not dry_run:
                file.write_text(content, encoding="utf-8")
            console.print(f"[green]✅ {action}: {file}[/green]")
        else:
            console.print(f"[dim]⏭️  No changes: {file}[/dim]")

    console.print(f"\n[bold]Summary:[/bold] {total_modified} file(s) modified")
    if action == "cleanup":
        console.print(f"  Issues fixed: {total_issues_fixed}")
    if dry_run:
        console.print("[dim]  (dry-run — no files modified)[/dim]")
    return True
