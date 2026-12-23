"""``binder fix footnotes``: tidy, move, or remove footnotes."""

from __future__ import annotations

import re
import shutil
from collections import defaultdict
from pathlib import Path

from rich.console import Console

console = Console()


def fix_footnotes(root: Path, action: str, dry_run: bool, backup: bool) -> bool:
    """Manage footnotes: cleanup, reorganize, remove."""
    ref_pat = re.compile(r"\[\^([^]]+)\]")
    def_pat = re.compile(r"^\[\^([^]]+)\]:\s*(.+)$", re.MULTILINE)

    files = (
        sorted(root.rglob("*.qmd")) if root.is_dir() else ([root] if root.suffix == ".qmd" else [])
    )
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
            # Move definitions to after their first reference paragraph
            fn_defs_map = {}
            for m in def_pat.finditer(content):
                fn_defs_map[m.group(1)] = m.group(2)
            fn_refs_map: dict[str, list[int]] = defaultdict(list)
            lines = content.split("\n")
            for line_num, line in enumerate(lines):
                for m in ref_pat.finditer(line):
                    fn_id = m.group(1)
                    dm = def_pat.match(line)
                    if dm and dm.group(1) == fn_id:
                        continue
                    fn_refs_map[fn_id].append(line_num)

            if not fn_defs_map:
                continue

            # Remove existing defs
            skip_lines: set[int] = set()
            for i, line in enumerate(lines):
                if def_pat.match(line):
                    skip_lines.add(i)

            new_lines = []
            processed: set[str] = set()
            for i, line in enumerate(lines):
                if i in skip_lines:
                    continue
                new_lines.append(line)

                # Check for refs in this line
                line_refs = []
                for m in ref_pat.finditer(line):
                    fn_id = m.group(1)
                    if fn_id in fn_defs_map and fn_id not in processed:
                        line_refs.append(fn_id)

                if line_refs:
                    # Find paragraph end
                    para_end = i
                    for j in range(i + 1, len(lines)):
                        if j in skip_lines:
                            continue
                        next_line = lines[j].strip()
                        if (
                            not next_line
                            or next_line.startswith("#")
                            or next_line.startswith(":::")
                            or next_line.startswith("```")
                            or next_line.startswith("|")
                            or def_pat.match(lines[j])
                        ):
                            break
                        para_end = j

                    if i == para_end:
                        new_lines.append("")
                        for fn_id in line_refs:
                            if fn_id in fn_defs_map:
                                new_lines.append(f"[^{fn_id}]: {fn_defs_map[fn_id]}")
                                processed.add(fn_id)

            content = "\n".join(new_lines)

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
