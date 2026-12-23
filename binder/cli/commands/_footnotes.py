"""``binder fix footnotes``: tidy, move, or remove footnotes."""

from __future__ import annotations

import re
import shutil
from pathlib import Path

from rich.console import Console

from binder.cli.core.qmd import iter_qmd_files

console = Console()

_REFERENCE = re.compile(r"\[\^([^\]]+)\]")
_DEFINITION = re.compile(r"\[\^([^\]]+)\]:")


def _definitions(lines: list[str]) -> dict[str, range]:
    """Return the lines of each footnote definition, with its indented continuation."""
    found: dict[str, range] = {}
    fenced = False
    for start, line in enumerate(lines):
        if line.lstrip().startswith("```"):
            fenced = not fenced
        match = _DEFINITION.match(line)
        if fenced or not match or match[1] in found:
            continue
        end = start + 1
        for i in range(start + 1, len(lines)):
            if lines[i].startswith(("    ", "\t")):
                end = i + 1
            elif lines[i].strip():
                break
        found[match[1]] = range(start, end)
    return found


def _ends_paragraph(line: str, following: str) -> bool:
    """Tell whether the paragraph or table that *line* belongs to ends before *following*."""
    following = following.strip()
    if following.startswith("|"):
        return not line.strip().startswith("|")
    return not following or following.startswith(("#", ":::", "```"))


def _reorganize(text: str) -> str:
    """Put each definition after the paragraph that first cites it.

    A definition that nothing cites stays where it is.
    """
    lines = text.split("\n")
    definitions = _definitions(lines)
    inside = {i for span in definitions.values() for i in span}
    cited = {
        note
        for i, line in enumerate(lines)
        if i not in inside
        for note in _REFERENCE.findall(line)
        if note in definitions
    }
    moved: set[int] = set()
    for note in cited:
        span = definitions[note]
        moved.update(span)
        if span.stop < len(lines) - 1 and not lines[span.stop].strip():
            moved.add(span.stop)  # the blank line that set it apart

    kept = [i for i in range(len(lines)) if i not in moved]
    result: list[str] = []
    pending: list[str] = []
    placed: set[str] = set()
    for i, following in zip(kept, [*kept[1:], None]):
        result.append(lines[i])
        if i not in inside:
            for note in _REFERENCE.findall(lines[i]):
                if note in cited and note not in placed:
                    pending.append(note)
                    placed.add(note)
        if pending and _ends_paragraph(lines[i], "" if following is None else lines[following]):
            for note in pending:
                result += ["", *(lines[j] for j in definitions[note])]
            pending = []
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
