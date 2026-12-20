"""
Format commands for MLSysBook CLI.

Auto-formatters for QMD content: blank lines, Python code blocks,
list spacing, div spacing, and table formatting.

Usage:
    binder format blanks   — Collapse extra blank lines
    binder format python   — Format hidden executable Python cells (Black; 150)
    binder format python --include-display
                           — Also format displayed code (layout-changing opt-in)
    binder format lists    — Fix bullet list spacing
    binder format divs     — Fix div/callout spacing
    binder format tables   — Prettify grid tables
    binder format all      — Run all formatters
"""

import importlib.util
import re
import sys
import subprocess
from pathlib import Path
from typing import List, Tuple

from rich.console import Console
from rich.markup import escape as _rich_escape
from rich.panel import Panel
from rich.table import Table

try:
    from ..core.discovery import display_path
except ImportError:  # pragma: no cover - alternate import layouts
    try:
        from core.discovery import display_path
    except ImportError:
        from binder.cli.core.discovery import display_path

console = Console()

# Paths to legacy scripts (used for complex formatters not yet natively ported)
_SCRIPTS_DIR = Path(__file__).resolve().parent.parent.parent / "tools" / "scripts"
_SCRIPT_PATHS = {
    "python": _SCRIPTS_DIR / "content" / "format_python_in_qmd.py",
    "tables": _SCRIPTS_DIR / "content" / "format_tables.py",
    "divs": _SCRIPTS_DIR / "content" / "format_div_spacing.py",
    "prettify": _SCRIPTS_DIR / "utilities" / "prettify_pipe_tables.py",
}


class FormatCommand:
    """Auto-format QMD content."""

    TARGETS = ["blanks", "python", "lists", "divs", "percent-tables", "mitpress-terms", "tables", "prettify", "pre-commit", "all"]

    def __init__(self, config_manager, chapter_discovery):
        """Store the shared config manager and chapter discovery helpers."""
        self.config_manager = config_manager
        self.chapter_discovery = chapter_discovery

    def run(self, args: List[str]) -> bool:
        """Entry point — parse args and dispatch."""
        if not args or args[0] == "help" or any(arg in ("-h", "--help") for arg in args):
            self._print_help()
            return True

        target = args[0]
        if target not in self.TARGETS:
            console.print(f"[red]Unknown format target: {target}[/red]")
            self._print_help()
            return False

        # Reject the entire request before a formatter can fall back to all chapters.
        try:
            files, check_only, include_display = self._parse_rest(target, args[1:])
        except ValueError as exc:
            console.print(f"[red]{_rich_escape(str(exc))}[/red]")
            return False

        if target == "all":
            return self._run_all(files, check_only)

        if target == "python":
            return self._run_python(
                files, check_only, include_display=include_display
            )

        dispatch = {
            "blanks": self._run_blanks,
            "lists": self._run_lists,
            "divs": self._run_divs,
            "percent-tables": self._run_percent_tables,
            "mitpress-terms": self._run_mitpress_terms,
            "tables": self._run_tables,
            "prettify": self._run_prettify,
            "pre-commit": self._run_pre_commit,
        }
        return dispatch[target](files, check_only)

    # ------------------------------------------------------------------
    # Argument helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _parse_rest(target: str, rest: List[str]) -> tuple[List[str], bool, bool]:
        """Validate flags and explicit paths before dispatching any formatter."""
        files = []
        check_only = include_display = False
        for arg in rest:
            if arg in ("--check", "-c"):
                check_only = True
            elif arg == "--include-display" and target == "python":
                include_display = True
            elif arg.startswith("-"):
                raise ValueError(f"Unknown option for format {target}: {arg}")
            elif not arg or not (Path(arg).is_dir() or (arg.endswith(".qmd") and Path(arg).is_file())):
                raise ValueError(f"Expected an existing QMD file or directory: {arg}")
            else:
                files.append(arg)
        return files, check_only, include_display

    def _resolve_files(self, file_args: List[str]) -> List[Path]:
        """Resolve file arguments to a list of QMD paths."""
        if file_args:
            result = []
            for f in file_args:
                p = Path(f)
                if not p.is_absolute():
                    p = (Path.cwd() / p).resolve()
                if p.is_dir():
                    result.extend(sorted(p.rglob("*.qmd")))
                elif p.suffix == ".qmd" and p.exists():
                    result.append(p)
            return result
        # Default: all content files
        base = self.config_manager.book_dir
        return sorted(base.rglob("*.qmd"))

    # ------------------------------------------------------------------
    # Help
    # ------------------------------------------------------------------

    def _print_help(self) -> None:
        """Print the format targets and usage examples."""
        table = Table(show_header=True, header_style="bold cyan", box=None)
        table.add_column("Target", style="cyan", width=18, no_wrap=True)
        table.add_column("Description", style="white", overflow="fold")

        table.add_row("blanks", "Collapse extra blank lines (native)")
        table.add_row("python", "Format hidden executable Python cells (Black; 150)")
        table.add_row("lists", "Fix bullet list spacing (blank line before lists)")
        table.add_row("divs", "Fix div/callout spacing (paragraph <-> list gaps)")
        table.add_row("percent-tables", "Rewrite 'percent' -> % inside pipe tables (native)")
        table.add_row("mitpress-terms", "Apply §10.7 canonical spellings (trade-off, Wi-Fi, etc.)")
        table.add_row("tables", "Prettify grid tables (align columns, bold headers)")
        table.add_row("prettify", "Prettify pipe tables (align columns)")
        table.add_row("pre-commit", "Run all 6 pre-commit QMD formatters in one pass")
        table.add_row("all", "Run all formatters")

        console.print(Panel(
            table,
            title=_rich_escape("binder format <target> [files...] [-c|--check]"),
            border_style="cyan",
        ))
        console.print("[dim]Options:[/dim]")
        console.print("  [cyan]-c, --check[/cyan]        [dim]Check formatting without writing files (exits non-zero if changes needed)[/dim]")
        console.print("  [cyan]--include-display[/cyan]  [dim]For `python` target only: also format displayed code blocks[/dim]")
        console.print("[dim]Examples:[/dim]")
        console.print("  [cyan]./binder/binder format blanks[/cyan]                [dim]# fix all files[/dim]")
        console.print("  [cyan]./binder/binder format tables --check[/cyan]        [dim]# check only, no writes (alias: -c)[/dim]")
        console.print("  [cyan]./binder/binder format python path/to/ch.qmd[/cyan] [dim]# single file[/dim]")
        console.print("  [cyan]./binder/binder format python --include-display path/to/ch.qmd[/cyan]")
        console.print("                                              [dim]# intentional layout-changing opt-in[/dim]")
        console.print()

    # ------------------------------------------------------------------
    # Run all
    # ------------------------------------------------------------------

    def _run_all(self, files: List[str], check_only: bool) -> bool:
        """Run every formatter in a fixed order and print a summary table.

        All formatters run even after one reports changes, and
        ``--include-display`` is not forwarded to the Python formatter. Returns
        True only when every formatter reports its files clean.
        """
        results = []
        for target in ("blanks", "lists", "divs", "python", "percent-tables", "mitpress-terms", "tables", "prettify"):
            dispatch = {
                "blanks": self._run_blanks,
                "python": self._run_python,
                "lists": self._run_lists,
                "divs": self._run_divs,
                "percent-tables": self._run_percent_tables,
                "mitpress-terms": self._run_mitpress_terms,
                "tables": self._run_tables,
                "prettify": self._run_prettify,
            }
            ok = dispatch[target](files, check_only)
            results.append((target, ok))

        table = Table(show_header=True, header_style="bold cyan", box=None)
        table.add_column("Formatter", style="cyan")
        table.add_column("Status", style="white")
        for name, ok in results:
            status = "[green]PASS[/green]" if ok else "[red]MODIFIED[/red]"
            table.add_row(name, status)
        console.print(Panel(table, title="Binder Format Summary", border_style="cyan"))

        return all(ok for _, ok in results)

    # ------------------------------------------------------------------
    # Pre-commit batched pipeline (6 formatters in one Python process)
    # ------------------------------------------------------------------

    @staticmethod
    def _load_script_module(module_name: str, script_path: Path):
        """Load a formatter script in-process, reusing sys.modules if already loaded."""
        existing = sys.modules.get(module_name)
        if existing is not None and getattr(existing, "__file__", None) == str(script_path):
            return existing
        spec = importlib.util.spec_from_file_location(module_name, script_path)
        if spec is None or spec.loader is None:
            raise ImportError(f"Cannot load formatter script: {script_path}")
        mod = importlib.util.module_from_spec(spec)
        sys.modules[module_name] = mod
        spec.loader.exec_module(mod)
        return mod

    def _run_pre_commit(self, file_args: List[str], check_only: bool) -> bool:
        """Run all 6 pre-commit QMD formatters in exact sequence within one process.

        Pipeline order:
          1. python (hidden executable cells, include_display=False)
          2. blanks (collapse consecutive blank lines)
          3. lists (blank before lists, tight consecutive items)
          4. percent-tables ('percent' -> % inside pipe tables)
          5. mitpress-terms (§10.7 canonical spellings; skips glossary files)
          6. prettify (align pipe-table columns)

        Reads each file once and writes at most once. Returns True (exit 0) when
        no files changed, or False (exit 1) when any file was modified (or would
        be modified under ``--check``).
        """
        files = self._resolve_files(file_args)
        if not files:
            console.print("[green]pre-commit: All files clean[/green]")
            return True

        python_script = _SCRIPT_PATHS["python"]
        prettify_script = _SCRIPT_PATHS["prettify"]
        if not python_script.exists():
            console.print(f"[red]pre-commit: Script not found: {python_script}[/red]")
            return False
        if not prettify_script.exists():
            console.print(f"[red]pre-commit: Script not found: {prettify_script}[/red]")
            return False

        python_mod = self._load_script_module("_binder_format_python_in_qmd", python_script)
        prettify_mod = self._load_script_module("_binder_prettify_pipe_tables", prettify_script)
        format_python_blocks = python_mod.format_python_blocks
        prettify_all_tables = prettify_mod.prettify_all_tables

        try:
            from ..checks.percent_tables import fix_text as fix_percent_tables
            from ..checks.mitpress_terms import (
                fix_text as fix_mitpress_terms,
                should_skip_file as should_skip_mitpress,
            )
        except ImportError:  # pragma: no cover - alternate import layouts
            try:
                from checks.percent_tables import fix_text as fix_percent_tables
                from checks.mitpress_terms import (
                    fix_text as fix_mitpress_terms,
                    should_skip_file as should_skip_mitpress,
                )
            except ImportError:
                try:
                    from cli.checks.percent_tables import fix_text as fix_percent_tables
                    from cli.checks.mitpress_terms import (
                        fix_text as fix_mitpress_terms,
                        should_skip_file as should_skip_mitpress,
                    )
                except ImportError:
                    from binder.cli.checks.percent_tables import fix_text as fix_percent_tables
                    from binder.cli.checks.mitpress_terms import (
                        fix_text as fix_mitpress_terms,
                        should_skip_file as should_skip_mitpress,
                    )

        modified: List[Tuple[Path, List[str]]] = []
        for path in files:
            original = path.read_text(encoding="utf-8")
            text = original
            stages_changed: List[str] = []

            nxt = format_python_blocks(text, include_display=False)
            if nxt != text:
                text = nxt
                stages_changed.append("python")

            nxt = self._collapse_blank_lines(text)
            if nxt != text:
                text = nxt
                stages_changed.append("blanks")

            nxt = self._fix_list_spacing(text)
            if nxt != text:
                text = nxt
                stages_changed.append("lists")

            nxt = fix_percent_tables(text)[0]
            if nxt != text:
                text = nxt
                stages_changed.append("percent-tables")

            if not should_skip_mitpress(path):
                nxt = fix_mitpress_terms(text)[0]
                if nxt != text:
                    text = nxt
                    stages_changed.append("mitpress-terms")

            prettified, table_count = prettify_all_tables(text)
            if table_count > 0 and prettified != text:
                text = prettified
                stages_changed.append("prettify")

            if text != original:
                if not check_only:
                    path.write_text(text, encoding="utf-8")
                modified.append((path, stages_changed))

        if not modified:
            console.print("[green]pre-commit: All files clean[/green]")
            return True

        label = "Would modify" if check_only else "Modified"
        console.print(f"[yellow]pre-commit: {label} {len(modified)} file(s)[/yellow]")
        for path, stages in modified[:10]:
            rel = display_path(path, self.config_manager.book_dir)
            console.print(f"  {_rich_escape(rel)} {_rich_escape('[' + ', '.join(stages) + ']')}")
        if len(modified) > 10:
            console.print(f"  [dim]... {len(modified) - 10} more[/dim]")
        if check_only:
            console.print("[dim]Apply by rerunning ./binder/binder format pre-commit without --check.[/dim]")
        return False

    # ------------------------------------------------------------------
    # Blanks  (native — ported from format_blank_lines.py)
    # ------------------------------------------------------------------

    def _run_mitpress_terms(self, file_args: List[str], check_only: bool) -> bool:
        """Apply the MIT Press canonical spelling dictionary (§10.7).

        Rewrites unambiguous spelling/hyphenation errors and proper-noun
        miscapitalizations (tradeoff → trade-off, datacenter → data center,
        WiFi → Wi-Fi, …). Shares its detection/rewrite with the
        ``spelling-dict`` validator scope via ``cli.checks.mitpress_terms`` so
        the fixer fixes exactly what the check flags; skips glossary files.
        """
        try:
            from ..checks.mitpress_terms import fix_text, should_skip_file
        except ImportError:  # pragma: no cover - alternate import layouts
            try:
                from checks.mitpress_terms import fix_text, should_skip_file
            except ImportError:
                try:
                    from cli.checks.mitpress_terms import fix_text, should_skip_file
                except ImportError:
                    from binder.cli.checks.mitpress_terms import fix_text, should_skip_file

        files = [p for p in self._resolve_files(file_args) if not should_skip_file(p)]
        return self._rewrite_files("mitpress-terms", files, lambda text: fix_text(text)[0], check_only)

    def _run_percent_tables(self, file_args: List[str], check_only: bool) -> bool:
        """Rewrite the word 'percent' to the % symbol inside pipe tables.

        Tables invert the prose convention: dense cells use the % symbol
        ('86.4%') where body prose spells out 'percent'. Shares its detection
        and rewrite with the ``percent-in-tables`` validator scope via
        ``cli.checks.percent_tables`` so the fixer fixes exactly what the
        check flags. Must run BEFORE ``prettify`` so columns realign after the
        substitution shortens cells.
        """
        try:
            from ..checks.percent_tables import fix_text
        except ImportError:  # pragma: no cover - alternate import layouts
            try:
                from checks.percent_tables import fix_text
            except ImportError:
                try:
                    from cli.checks.percent_tables import fix_text
                except ImportError:
                    from binder.cli.checks.percent_tables import fix_text

        files = self._resolve_files(file_args)
        return self._rewrite_files("percent-tables", files, lambda text: fix_text(text)[0], check_only)

    def _run_blanks(self, file_args: List[str], check_only: bool) -> bool:
        """Collapse multiple consecutive blank lines into single blank lines."""
        files = self._resolve_files(file_args)
        return self._rewrite_files("blanks", files, self._collapse_blank_lines, check_only)

    @staticmethod
    def _collapse_blank_lines(content: str) -> str:
        """Replace multiple consecutive blank lines with a single blank line.

        Preserves content inside code blocks and HTML comments. Fence
        tracking must ignore HTML comments: commented-out figures often
        contain partial code blocks whose unbalanced ``` lines would
        otherwise desync the toggle, making the formatter treat real
        code cells as prose for the rest of the file.
        """
        lines = content.split("\n")
        result = []
        in_code_block = False
        in_html_comment = False
        blank_count = 0

        for line in lines:
            if in_html_comment:
                # Leave commented-out regions verbatim; their fences
                # (often unbalanced) must not toggle code-block state.
                result.append(line)
                if "-->" in line:
                    in_html_comment = False
                continue

            if not in_code_block and "<!--" in line and "-->" not in line:
                if blank_count > 0:
                    result.append("")
                    blank_count = 0
                result.append(line)
                in_html_comment = True
                continue

            if line.strip().startswith("```"):
                in_code_block = not in_code_block
                if blank_count > 0:
                    result.append("")
                    blank_count = 0
                result.append(line)
                continue

            if in_code_block:
                result.append(line)
                continue

            if line.strip() == "":
                blank_count += 1
            else:
                if blank_count > 0:
                    result.append("")
                    blank_count = 0
                result.append(line)

        if blank_count > 0:
            result.append("")

        return "\n".join(result)

    # ------------------------------------------------------------------
    # Lists  (native — ported from fix_bullet_spacing.py)
    # ------------------------------------------------------------------

    _LIST_ITEM_RE = re.compile(r"^\s*(?:[-*+]\s+\S|\d+[.)]\s+\S)")
    _BOLD_MARKDOWN_RE = re.compile(r"(?<!\\)\*\*[^*\n]+\*\*")

    def _run_lists(self, file_args: List[str], check_only: bool) -> bool:
        """Fix list spacing: blank line before lists, tight consecutive items."""
        files = self._resolve_files(file_args)
        return self._rewrite_files("lists", files, self._fix_list_spacing, check_only)

    @classmethod
    def _is_list_item(cls, line: str) -> bool:
        """Check if a line is a bullet or numbered list item."""
        return bool(cls._LIST_ITEM_RE.match(line))

    @classmethod
    def _has_bold_markdown(cls, line: str) -> bool:
        """Check if a line contains Markdown bold text."""
        return bool(cls._BOLD_MARKDOWN_RE.search(line))

    @classmethod
    def _fix_list_spacing(cls, content: str) -> str:
        """Fix list spacing in content.

        1. Add blank line before lists when preceded by paragraph text ending with ':'
           or a bold lead-in paragraph
        2. Remove blank lines between consecutive list items (tight lists)

        Skips code blocks.
        """
        lines = content.split("\n")
        result: List[str] = []
        in_code = False
        i = 0

        while i < len(lines):
            line = lines[i]
            stripped = line.strip()

            # Track code blocks
            if stripped.startswith("```"):
                in_code = not in_code
                result.append(line)
                i += 1
                continue

            if in_code:
                result.append(line)
                i += 1
                continue

            # Fix 1: Add blank line before list when missing
            if i < len(lines) - 1:
                next_line = lines[i + 1]
                if (
                    (stripped.endswith(":") or cls._has_bold_markdown(stripped))
                    and not stripped.startswith("```")
                    and not stripped.startswith("#|")
                    and "://" not in stripped
                    and not stripped.startswith("def ")
                    and not stripped.startswith("class ")
                    and not cls._is_list_item(line)
                    and cls._is_list_item(next_line)
                ):
                    result.append(line)
                    result.append("")
                    i += 1
                    continue

            # Fix 2: Remove blank lines between consecutive list items
            if cls._is_list_item(line):
                result.append(line)
                j = i + 1
                blank_count = 0
                while j < len(lines) and lines[j].strip() == "":
                    blank_count += 1
                    j += 1
                if blank_count > 0 and j < len(lines) and cls._is_list_item(lines[j]):
                    # Skip the blank lines — go directly to next list item
                    i = j
                    continue
                i += 1
                continue

            result.append(line)
            i += 1

        return "\n".join(result)

    # ------------------------------------------------------------------
    # Python  (delegates to format_python_in_qmd.py)
    # ------------------------------------------------------------------

    def _run_python(
        self,
        file_args: List[str],
        check_only: bool,
        include_display: bool = False,
    ) -> bool:
        """Format hidden Python cells, with displayed code as an opt-in."""
        script = _SCRIPT_PATHS["python"]
        if not script.exists():
            console.print(f"[red]python: Script not found: {script}[/red]")
            return False

        qmd_files = self._resolve_files(file_args)
        if not qmd_files:
            console.print("[green]python: No files to process[/green]")
            return True

        cmd = [sys.executable, str(script)]
        if check_only:
            cmd.append("--check")
        if include_display:
            cmd.append("--include-display")
        cmd.extend(str(f) for f in qmd_files)
        result = subprocess.run(cmd, capture_output=True, text=True)

        if result.returncode == 0:
            console.print("[green]python: All files clean[/green]")
            return True
        else:
            if result.stdout:
                for line in result.stdout.strip().splitlines()[:10]:
                    console.print(f"  [yellow]{line}[/yellow]")
            console.print(f"[yellow]python: {len(qmd_files)} file(s) processed[/yellow]")
            return False

    # ------------------------------------------------------------------
    # Divs  (delegates to format_div_spacing.py)
    # ------------------------------------------------------------------

    def _run_divs(self, file_args: List[str], check_only: bool) -> bool:
        """Fix div/callout spacing."""
        script = _SCRIPT_PATHS["divs"]
        if not script.exists():
            console.print(f"[red]divs: Script not found: {script}[/red]")
            return False

        qmd_files = self._resolve_files(file_args)
        if not qmd_files:
            console.print("[green]divs: No files to process[/green]")
            return True

        options = ["--check"] if check_only else []
        modified = [
            path for path in qmd_files
            if subprocess.run([sys.executable, str(script), *options, "-f", str(path)],
                              capture_output=True, text=True).returncode != 0
        ]
        return self._report_modified("divs", modified, check_only)

    # ------------------------------------------------------------------
    # Tables  (delegates to format_tables.py)
    # ------------------------------------------------------------------

    def _run_tables(self, file_args: List[str], check_only: bool) -> bool:
        """Prettify grid tables."""
        script = _SCRIPT_PATHS["tables"]
        if not script.exists():
            console.print(f"[red]tables: Script not found: {script}[/red]")
            return False

        mode = "--check" if check_only else "--fix"
        # The grid-table script accepts only one file or directory per run.
        # Repeating -f would silently check just the last path.
        clean = True
        for path in map(Path, file_args or [self.config_manager.book_dir]):
            selector = "-d" if path.is_dir() else "-f"
            cmd = [sys.executable, str(script), mode, selector, str(path.resolve())]
            result = subprocess.run(cmd, capture_output=True, text=True)
            if result.returncode:
                clean = False
                console.print(f"[yellow]tables: {_rich_escape(str(path))} (exit {result.returncode})[/yellow]")
                console.print((result.stderr or result.stdout).strip(), markup=False)
        return clean

    def _run_prettify(self, file_args: List[str], check_only: bool) -> bool:
        """Prettify pipe tables (align columns)."""
        script = _SCRIPT_PATHS["prettify"]
        if not script.exists():
            console.print(f"[red]prettify: Script not found: {script}[/red]")
            return False

        cmd = [sys.executable, str(script)]
        if check_only:
            cmd.append("--check")
        if file_args:
            cmd.extend(file_args)
        else:
            content_dir = self.config_manager.book_dir
            cmd.append(str(content_dir))

        result = subprocess.run(cmd, capture_output=True, text=True)

        if result.returncode == 0:
            return True
        else:
            if result.stdout:
                for line in result.stdout.strip().splitlines()[:10]:
                    console.print(f"  [yellow]{line}[/yellow]")
            console.print(f"[yellow]prettify: Tables reformatted (exit {result.returncode})[/yellow]")
            return False

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _rewrite_files(self, name: str, files: List[Path], transform, check_only: bool) -> bool:
        """Apply *transform* (text -> text) to each file, writing changes unless *check_only*.

        Returns False when any file changed (or would change): the pre-commit
        convention that a modifying hook exits 1.
        """
        modified = []
        for path in files:
            content = path.read_text(encoding="utf-8")
            new_content = transform(content)
            if new_content != content:
                if not check_only:
                    path.write_text(new_content, encoding="utf-8")
                modified.append(path)
        return self._report_modified(name, modified, check_only)

    def _report_modified(self, name: str, modified: List[Path], check_only: bool) -> bool:
        """Print which files *name* changed (first ten) and return True only when none did."""
        if not modified:
            console.print(f"[green]{name}: All files clean[/green]")
            return True
        label = "Would modify" if check_only else "Modified"
        console.print(f"[yellow]{name}: {label} {len(modified)} file(s)[/yellow]")
        for path in modified[:10]:
            console.print(f"  {display_path(path, self.config_manager.book_dir)}")
        if len(modified) > 10:
            console.print(f"  [dim]... {len(modified) - 10} more[/dim]")
        if check_only:
            console.print(f"[dim]Apply by rerunning ./binder/binder format {name} without --check.[/dim]")
        return False

