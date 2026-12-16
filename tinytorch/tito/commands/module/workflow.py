"""
Enhanced Module Workflow for TinyTorch CLI.

Implements the natural workflow:
1. tito module start 01 → Opens module 01 in Jupyter
2. Student works and saves
3. tito module complete 01 → Tests, exports, updates progress
"""

import re
import os
import subprocess
import sys
from argparse import ArgumentParser, Namespace
from pathlib import Path
from typing import Dict, List, Optional

from rich.markup import escape
from rich.panel import Panel
from rich.text import Text
from rich.progress import Progress, SpinnerColumn, TextColumn
from rich.prompt import Confirm

from ..base import BaseCommand
from .reset import ModuleResetCommand
from .test import ModuleTestCommand
from ...core.exceptions import ModuleNotFoundError
from ...core import auth
from ...core.submission import SubmissionHandler, auto_sync_after_completion
from ...core.virtual_env_manager import resolve_venv_tool
from ...core.modules import (
    get_module_mapping,
    get_module_name,
    get_module_display_name,
    get_next_module,
    normalize_module_number,
    get_total_modules,
    module_exists,
    get_all_module_metadata,
)


# ---------------------------------------------------------------------------
# Export fingerprints: detect a package that no longer matches the notebook.
#
# `tito module complete` (or export) records, per module, a hash of the
# notebook cells nbdev exports. `tito milestone run` recomputes it and warns
# when the student edited the notebook after the last export, because the
# milestone would otherwise run the OLD package code silently.
# Only export-directive cells are hashed, so running cells (new outputs,
# execution counts) or editing tests/markdown never triggers a warning.
# ---------------------------------------------------------------------------

EXPORT_RECORD_FILE = "exports.json"
_EXPORT_DIRECTIVES = ("default_exp", "export", "exporti", "exports")


def _cell_source(cell: dict) -> str:
    source = cell.get("source", "")
    return "".join(source) if isinstance(source, list) else str(source)


def _neutralize_magics(source: str) -> str:
    """Turn IPython magics and shell escapes (`%timeit ...`, `!pip ...`) into `pass`.

    They are not Python, so compiling a notebook that uses them would raise a
    spurious SyntaxError. `pass` at the same indentation keeps the line numbers
    and any enclosing block valid.
    """
    return "\n".join(
        line[: len(line) - len(line.lstrip())] + "pass" if line.lstrip().startswith(("%", "!")) else line
        for line in source.splitlines()
    )


def notebook_code(notebook: dict) -> str:
    """All code cells as one Python source, as if run top to bottom (magics neutralized)."""
    return "\n".join(
        _neutralize_magics(_cell_source(cell))
        for cell in notebook.get("cells", []) if cell.get("cell_type") == "code"
    )


def _is_export_cell(source: str) -> bool:
    """True if the cell's leading #| directives include an nbdev export."""
    import re
    for line in source.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if not stripped.startswith("#"):
            return False
        match = re.match(r"#\s*\|\s*(\w+)", stripped)
        if match and match.group(1) in _EXPORT_DIRECTIVES:
            return True
    return False


def notebook_export_fingerprint(notebook_path: Path) -> Optional[str]:
    """SHA-256 over the source of the notebook's exported code cells.

    Returns None if the notebook is missing or unreadable.
    """
    import hashlib
    import json
    try:
        nb = json.loads(Path(notebook_path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    digest = hashlib.sha256()
    for cell in nb.get("cells", []):
        if cell.get("cell_type") != "code":
            continue
        source = _cell_source(cell)
        if _is_export_cell(source):
            # Normalize line endings so a Windows re-save is not an edit.
            digest.update(source.replace("\r\n", "\n").encode("utf-8"))
            digest.update(b"\n\x00cell\x00\n")
    return digest.hexdigest()


def student_notebook_path(project_root: Path, module_name: str) -> Path:
    short_name = module_name.split("_", 1)[-1]
    return Path(project_root) / "modules" / module_name / f"{short_name}.ipynb"


def _export_record_path(project_root: Path) -> Path:
    return Path(project_root) / ".tito" / EXPORT_RECORD_FILE


def load_export_records(project_root: Path) -> dict:
    import json
    try:
        data = json.loads(_export_record_path(project_root).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    modules = data.get("modules") if isinstance(data, dict) else None
    return modules if isinstance(modules, dict) else {}


def record_module_export(project_root: Path, module_name: str) -> None:
    """Remember the fingerprint of the notebook that was just exported."""
    import json
    from datetime import datetime
    number = module_name.split("_", 1)[0]
    notebook = student_notebook_path(project_root, module_name)
    fingerprint = notebook_export_fingerprint(notebook)
    if fingerprint is None:
        return
    records = load_export_records(project_root)
    records[number] = {
        "module": module_name,
        # POSIX form, so the record reads the same on every OS (Windows CI
        # caught backslashes, 2026-09-30).
        "notebook": notebook.relative_to(project_root).as_posix(),
        "sha256": fingerprint,
        "exported_at": datetime.now().isoformat(),
    }
    path = _export_record_path(project_root)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"modules": records}, indent=2), encoding="utf-8")


def stale_export_report(project_root: Path, module_numbers) -> Dict[str, List[str]]:
    """Classify required modules by export freshness.

    Returns {"stale": [...], "unrecorded": [...]} of two-digit module numbers.
    - stale: the notebook's exported cells changed since the recorded export.
    - unrecorded: a student notebook exists but no export was ever recorded
      (e.g. completed with an older tito). Freshness is unknown.
    A module with no student notebook (fresh checkout, package built from
    src/) is neither: there is no student edit that could be missing.
    """
    mapping = get_module_mapping()
    records = load_export_records(project_root)
    report: Dict[str, List[str]] = {"stale": [], "unrecorded": []}
    for num in module_numbers:
        key = f"{int(num):02d}"
        module_name = mapping.get(key)
        if not module_name:
            continue
        current = notebook_export_fingerprint(student_notebook_path(project_root, module_name))
        if current is None:
            continue
        record = records.get(key)
        if not isinstance(record, dict) or not record.get("sha256"):
            report["unrecorded"].append(key)
        elif record["sha256"] != current:
            report["stale"].append(key)
    return report


class ModuleWorkflowCommand(BaseCommand):
    """Enhanced module command with natural workflow."""

    PRIMARY_EXPORT_LABELS = {
        "01": "Tensor",
        "02": "Activations",
        "03": "Linear",
        "04": "Losses",
        "05": "DataLoader",
        "06": "Autograd",
        "07": "Optimizers",
        "08": "Trainer",
        "09": "Spatial",
        "10": "Tokenizer",
        "11": "Embedding",
        "12": "Attention",
        "13": "Transformer",
        "14": "Profiler",
        "15": "Quantizer",
        "16": "Compressor",
        "17": "Acceleration",
        "18": "Memoization",
        "19": "Benchmark",
        "20": "Olympics",
    }

    @property
    def name(self) -> str:
        return "module"

    @property
    def description(self) -> str:
        return "Module development workflow - open, work, complete"

    def add_arguments(self, parser: ArgumentParser) -> None:
        """Add module workflow arguments."""
        # Add subcommands - clean lifecycle workflow
        subparsers = parser.add_subparsers(
            dest='module_command',
            help='Module lifecycle operations'
        )

        # START command - begin working on a module
        start_parser = subparsers.add_parser(
            'start',
            help='Start working on a module (first time)'
        )
        start_parser.add_argument(
            'module_number',
            help='Module number to start (01, 02, 03, etc.)'
        )
        start_parser.add_argument(
            '--no-jupyter',
            action='store_true',
            help='Create notebook but skip opening Jupyter (for CI/testing)'
        )
        start_parser.add_argument(
            '--exercise', '--assignment',
            action='store_true',
            dest='exercise',
            help='Create notebook with solution holes/stubs to implement (for self-assessment)'
        )

        # VIEW command - just open the notebook
        view_parser = subparsers.add_parser(
            'view',
            help='Open module notebook in Jupyter (no status updates)'
        )
        view_parser.add_argument(
            'module_number',
            help='Module number to view (01, 02, 03, etc.)'
        )

        # RESUME command - continue working on a module
        resume_parser = subparsers.add_parser(
            'resume',
            help='Resume working on a module (continue previous work)'
        )
        resume_parser.add_argument(
            'module_number',
            nargs='?',
            help='Module number to resume (01, 02, 03, etc.) - defaults to last worked'
        )

        # COMPLETE command - finish and validate a module
        complete_parser = subparsers.add_parser(
            'complete',
            help='Complete module: run tests, export if passing, update progress'
        )
        complete_parser.add_argument(
            'module_number',
            nargs='?',
            help='Module number to complete (01, 02, 03, etc.) - defaults to current'
        )
        complete_parser.add_argument(
            '--skip-tests',
            action='store_true',
            help='Skip integration tests'
        )
        complete_parser.add_argument(
            '--skip-export',
            action='store_true',
            help='Skip automatic export'
        )
        complete_parser.add_argument(
            '--all',
            action='store_true',
            help='Complete all modules (test + export all)'
        )

        # TEST command - run module tests (three-phase testing)
        test_parser = subparsers.add_parser(
            'test',
            help='Run module tests: inline → pytest → integration'
        )
        test_parser.add_argument(
            'module_number',
            nargs='?',
            help='Module number to test (01, 02, 03, etc.)'
        )
        test_parser.add_argument(
            '--all',
            action='store_true',
            help='Test all modules sequentially'
        )
        test_parser.add_argument(
            '--verbose', '-v',
            action='store_true',
            help='Show detailed test output'
        )
        test_parser.add_argument(
            '--stop-on-fail',
            action='store_true',
            help='Stop testing if a module fails (only with --all)'
        )
        test_parser.add_argument(
            '--unit-only',
            action='store_true',
            help='Run only inline unit tests (skip pytest and integration)'
        )
        test_parser.add_argument(
            '--no-integration',
            action='store_true',
            help='Skip integration tests'
        )

        # RESET command - reset module to clean state
        reset_parser = subparsers.add_parser(
            'reset',
            help='Reset module to clean state'
        )
        reset_parser.add_argument(
            'module_number',
            nargs='?',
            default=None,
            help='Module number to reset (01, 02, etc.)'
        )
        reset_parser.add_argument(
            '--all',
            action='store_true',
            help='Reset ALL modules to pristine state'
        )
        reset_parser.add_argument(
            '--force',
            action='store_true',
            help='Skip confirmation prompts'
        )
        reset_parser.add_argument(
            '--exercise', '--assignment',
            action='store_true',
            dest='exercise',
            help='Reset to student exercise notebook with implementation stubs',
        )

        # STATUS command - show progress
        status_parser = subparsers.add_parser(
            'status',
            help='Show module completion status and progress'
        )

        # LIST command - show available modules
        list_parser = subparsers.add_parser(
            'list',
            help='List all available modules'
        )
        list_parser.add_argument(
            '--json',
            action='store_true',
            help='Output as JSON (for IDE integrations)'
        )

        # PATH command - get file paths for a module
        path_parser = subparsers.add_parser(
            'path',
            help='Get file path for a module (for IDE integrations)'
        )
        path_parser.add_argument(
            'module_number',
            help='Module number (01, 02, etc.)'
        )
        path_group = path_parser.add_mutually_exclusive_group(required=True)
        path_group.add_argument(
            '--notebook',
            action='store_true',
            help='Path to module notebook (.ipynb)'
        )
        path_group.add_argument(
            '--source',
            action='store_true',
            help='Path to module source (.py)'
        )
        path_group.add_argument(
            '--guide',
            action='store_true',
            help='Path to module Lab Guide chapter (guide/modules/NN_xxx.qmd)'
        )

    # Module mapping and normalization now imported from core.modules

    def start_module(self, module_number: str, no_jupyter: bool = False, exercise: bool = False) -> int:
        """Start working on a module with prerequisite checking and visual feedback.
        
        Args:
            module_number: The module to start (e.g., "01", "02")
            no_jupyter: If True, create notebook but don't open Jupyter (for CI/testing)
            exercise: If True, create notebook with exercise stubs for self-assessment.
                      Default (False) provides full working solutions for early preview.
        """
        from rich import box
        from rich.table import Table

        module_mapping = get_module_mapping()
        normalized = normalize_module_number(module_number)

        if normalized not in module_mapping:
            self.console.print(f"[red]❌ Module {normalized} not found[/red]")
            max_module = max(module_mapping.keys()) if module_mapping else "??"
            self.console.print(f"💡 Available modules: 01-{max_module}")
            return 1

        module_name = module_mapping[normalized]
        module_num = int(normalized)

        # Check if already started. Tracking (started_modules) and the
        # notebook on disk can desync, e.g. `tito system reset
        # --keep-progress` clears modules/ but intentionally preserves
        # started_modules/completed_modules. If that's happened, don't
        # dead-end the student on "already started"; fall through to the
        # recreate-from-src/ logic below instead.
        if self.is_module_started(normalized):
            if (self.config.project_root / "modules" / module_name).exists():
                if not exercise:
                    self.console.print(f"[yellow]⚠️  Module {normalized} already started[/yellow]")
                    self.console.print(f"💡 Did you mean: [bold cyan]tito module resume {normalized}[/bold cyan]")
                    return 1
                self.console.print(f"[cyan]🔁 Recreating module {normalized} with exercise stubs...[/cyan]")
            else:
                self.console.print(f"[yellow]⚠️  Module {normalized} was started before, but its notebook is missing[/yellow]")
                self.console.print(f"[cyan]🔁 Recreating it from source...[/cyan]")

        # Check prerequisites - all previous modules must be completed
        progress = self.get_progress_data()
        completed = progress.get('completed_modules', [])

        # Module 01 has no prerequisites
        if module_num > 1:
            missing_prereqs = []
            for i in range(1, module_num):
                prereq_num = f"{i:02d}"
                if prereq_num not in completed:
                    missing_prereqs.append((prereq_num, module_mapping.get(prereq_num, "Unknown")))

            if missing_prereqs:
                # Show locked module panel
                self.console.print(Panel(
                    f"[yellow]Module {normalized}: {module_name} is locked[/yellow]\n\n"
                    f"Complete the prerequisites first to unlock this module.",
                    title="🔒 Module Locked",
                    border_style="yellow",
                    box=box.ROUNDED
                ))
                self.console.print()

                # Show missing prerequisites table
                table = Table(title="Missing Prerequisites", box=box.SIMPLE)
                table.add_column("Module", style="cyan")
                table.add_column("Name", style="white")

                for prereq_num, prereq_name in missing_prereqs:
                    table.add_row(prereq_num, prereq_name)

                self.console.print(table)
                self.console.print()
                self.console.print("💡 [bold]Next step:[/bold] Run [cyan]tito module status[/cyan] to see your progress")
                return 1

        # Check if module notebook exists, create if not (or recreate if --exercise requested)
        module_dir = self.config.project_root / "modules" / module_name
        short_name = module_name.split("_", 1)[1] if "_" in module_name else module_name
        notebook_file = module_dir / f"{short_name}.ipynb"
        if not notebook_file.exists() or exercise:
            # Create module from src/ using export
            src_dir = self.config.project_root / "src" / module_name
            if not src_dir.exists():
                self.console.print(f"[red]❌ Source not found: src/{module_name}[/red]")
                return 1

            self.console.print(f"[cyan]📝 Creating module from source...[/cyan]")
            tier = "student" if exercise else None
            if not self._create_module_from_src(module_name, release_tier=tier):
                self.console.print(f"[red]❌ Failed to create module {module_name}[/red]")
                return 1
            self.console.print(f"[green]✅ Module {normalized} ready![/green]")
            self.console.print()

        # Show success panel
        self.console.print(Panel(
            f"[green]Starting Module {normalized}: {module_name}[/green]\n\n"
            f"Build your ML framework one component at a time.",
            title=f"🚀 Module {normalized} Unlocked!",
            border_style="bright_green",
            box=box.ROUNDED
        ))
        self.console.print()

        # Early Preview Callout: when shipping full working solutions
        if not exercise:
            self.console.print(Panel(
                "[bold cyan]📌 TinyTorch Early Preview Edition[/bold cyan]\n\n"
                "We're actively preparing the interactive exercise tracks for the upcoming classroom release.\n"
                "For now, modules ship with [bold]full working solutions intact[/bold]!\n\n"
                "You're welcome to explore the code, run the unit tests, and experiment with the implementations—\n"
                "reading and running working systems code is part of the learning process.\n\n"
                f"[dim]Want to practice implementing the components yourself? Re-run with:[/dim] "
                f"[cyan]tito module start {normalized} --exercise[/cyan]",
                title="[bold yellow]Welcome to TinyTorch[/bold yellow]",
                border_style="yellow",
                box=box.ROUNDED
            ))
            self.console.print()

        # Show module info table
        info_table = Table(
            show_header=False,
            box=None,
            padding=(0, 2)
        )
        info_table.add_column("Field", style="dim", width=18)
        info_table.add_column("Value")

        info_table.add_row("📦 Module", f"[bold cyan]{normalized} - {module_name}[/bold cyan]")
        info_table.add_row("📊 Progress", f"{len(completed)}/{len(module_mapping)} modules completed")

        # Check for milestone unlocks
        milestones = self._get_milestones_for_module(module_num)
        if milestones:
            completed_nums = {
                int(str(module).split("_", 1)[0])
                for module in completed
                if str(module).split("_", 1)[0].isdigit()
            }
            for mid, mname, required in milestones:
                if module_num in required:
                    modules_left = len([r for r in required if r not in completed_nums and r >= module_num])
                    if modules_left <= 3:
                        info_table.add_row("🏆 Milestone", f"[magenta]{mid} - {mname}[/magenta]")
                        unit = "module" if modules_left == 1 else "modules"
                        info_table.add_row("", f"[dim]{modules_left} {unit} until unlock[/dim]")

        self.console.print(info_table)
        self.console.print()

        # Mark as started. The notebook is ready either way, but say so and
        # fail if the record couldn't be saved, rather than report success.
        if not self.mark_module_started(normalized):
            self.console.print("💡 Check that you can write to the .tito/ folder, then run this again.")
            return 1

        if no_jupyter:
            # CI/testing mode - just create notebook, don't open Jupyter
            self.console.print(f"[green]✅ Module {normalized} ready (notebook created)[/green]")
            self.console.print(f"💡 Next: [bold cyan]tito module complete {normalized}[/bold cyan]")
            return 0

        # Instructions
        self.console.print("💡 [bold]What to do:[/bold]")
        self.console.print("   1. Work in Jupyter Lab (opening now...)")
        self.console.print("   2. Build your implementation")
        self.console.print("   3. Run: [bold cyan]tito module complete " + normalized + "[/bold cyan]")
        self.console.print()

        return self._open_jupyter(module_name)

    def view_module(self, module_number: str) -> int:
        """Open a module notebook in Jupyter without any status ceremony."""
        module_mapping = get_module_mapping()
        normalized = normalize_module_number(module_number)

        if normalized not in module_mapping:
            self.console.print(f"[red]❌ Module {normalized} not found[/red]")
            return 1

        module_name = module_mapping[normalized]
        # Notebooks are in modules/ directory, not src/ (which is modules_dir in config).
        # Check for the notebook file itself, not just the directory: see the
        # matching comment in start_module for why directory-existence alone is
        # not a reliable signal that a notebook actually exists.
        module_dir = self.config.project_root / "modules" / module_name
        short_name = module_name.split("_", 1)[1] if "_" in module_name else module_name
        notebook_file = module_dir / f"{short_name}.ipynb"

        if not notebook_file.exists():
            self.console.print(f"[yellow]⚠️  Module {normalized} not started yet[/yellow]")
            self.console.print(f"💡 Run: [bold cyan]tito module start {normalized}[/bold cyan]")
            return 1

        return self._open_jupyter(module_name)

    def _create_module_from_src(self, module_name: str, release_tier: Optional[str] = None) -> bool:
        """Create the module notebook in modules/ from src/.

        Default (release_tier=None) provides the full working reference notebook
        matching the original source, with solution markers (### BEGIN/END SOLUTION)
        and all educational walkthroughs (APPROACH, EXAMPLE, HINTS) intact.

        'student' (via --exercise) clears student-core solution regions to
        nbgrader stubs with clear # BEGIN / # END delimiters, while keeping
        scaffold clean of stale TODO/HINTS comments.
        """
        from ..export_utils import convert_py_to_notebook

        src_path = self.config.project_root / "src" / module_name
        if not src_path.exists():
            return False

        return convert_py_to_notebook(
            src_path,
            self.venv_path,
            self.console,
            release_tier=release_tier,
            project_root=self.config.project_root,
        )

    def _get_milestones_for_module(self, module_num: int) -> List[tuple]:
        """Get all milestones this module contributes to."""
        from ..milestone import MILESTONE_SCRIPTS, _required_modules_for

        matching = []
        for mid, milestone in sorted(MILESTONE_SCRIPTS.items()):
            required = _required_modules_for(milestone)
            if module_num in required:
                matching.append((mid, milestone["name"], required))

        return matching

    def _get_milestone_for_module(self, module_num: int) -> Optional[tuple]:
        """Get the primary milestone this module contributes to."""
        milestones = self._get_milestones_for_module(module_num)
        return milestones[0] if milestones else None

    def _get_export_path_for_module(self, module_name: str) -> str:
        """Return the generated package path for a module based on default_exp."""
        from ..export_utils import export_file_path, get_export_target

        # Read src/ from the project root, not the cwd, so this is right from
        # any folder (students also run tito inside modules/NN_name/).
        export_target = get_export_target(self.config.project_root / "src" / module_name)
        if export_target != "unknown":
            return export_file_path(export_target).as_posix()

        short_name = module_name.split("_", 1)[1] if "_" in module_name else module_name
        return f"tinytorch/core/{short_name}.py"

    def _skipped_export_problem(self, module_name: str) -> Optional[str]:
        """Why a module can't be recorded under --skip-export, or None if it can.

        With --skip-export nothing is built in this run, so the module is only
        recorded when an earlier run left a non-empty export. Otherwise the
        progress record would claim work the package doesn't contain (#2229
        follow-up). Shared by single and --all completion.
        """
        export_path = self._get_export_path_for_module(module_name)
        export_file = self.config.project_root / export_path
        if not export_file.exists():
            return f"--skip-export was given and {export_path} does not exist yet."
        if export_file.stat().st_size == 0:
            return f"--skip-export was given and {export_path} is empty."
        return None

    def _get_primary_export_label(self, module_name: str) -> str:
        """Return a concise user-facing label for the module's exported API."""
        module_num = module_name.split("_", 1)[0]
        return self.PRIMARY_EXPORT_LABELS.get(module_num, module_name.split("_", 1)[-1].title())

    def resume_module(self, module_number: Optional[str] = None) -> int:
        """Resume working on a module (continue previous work)."""
        module_mapping = get_module_mapping()

        # If no module specified, resume last worked
        if not module_number:
            last_worked = self.get_last_worked_module()
            if not last_worked:
                self.console.print("[yellow]⚠️  No module to resume[/yellow]")
                self.console.print("💡 Start with: [bold cyan]tito module start 01[/bold cyan]")
                return 1
            module_number = last_worked

        normalized = normalize_module_number(module_number)

        if normalized not in module_mapping:
            self.console.print(f"[red]❌ Module {normalized} not found[/red]")
            max_module = max(module_mapping.keys()) if module_mapping else "??"
            self.console.print(f"💡 Available modules: 01-{max_module}")
            return 1

        module_name = module_mapping[normalized]

        # Check if module was started
        if not self.is_module_started(normalized):
            self.console.print(f"[yellow]⚠️  Module {normalized} not started yet[/yellow]")
            self.console.print(f"💡 Start with: [bold cyan]tito module start {normalized}[/bold cyan]")
            return 1

        # Tracking says started, but the notebook itself may be missing,
        # e.g. `tito system reset --keep-progress` clears modules/ while
        # intentionally preserving started_modules/completed_modules.
        # Recreate it from src/ instead of dead-ending inside _open_jupyter
        # with "directory not found" and no way forward.
        module_dir = self.config.project_root / "modules" / module_name
        if not module_dir.exists():
            self.console.print(f"[yellow]⚠️  Module {normalized} was started before, but its notebook is missing[/yellow]")
            self.console.print(f"[cyan]🔁 Recreating it from source...[/cyan]")
            if not self._create_module_from_src(module_name):
                self.console.print(f"[red]❌ Could not recreate module {module_name}[/red]")
                self.console.print(f"💡 Try: [bold cyan]tito module reset {normalized} --force[/bold cyan]")
                return 1
            self.console.print(f"[green]✅ Module {normalized} ready![/green]")

        # Update last worked
        self.update_last_worked(normalized)

        self.console.print(f"🔄 Resuming Module {normalized}: {module_name}")
        self.console.print("💡 Continue your work, then run:")
        self.console.print(f"   [bold cyan]tito module complete {normalized}[/bold cyan]")

        return self._open_jupyter(module_name)

    def _jupyter_pid_file(self) -> Path:
        return self.config.project_root / ".tito" / "jupyter.pid"

    def _jupyter_log_file(self) -> Path:
        return self.config.project_root / ".tito" / "jupyter.log"

    def _running_jupyter_pid(self) -> Optional[int]:
        """Return the PID of a tito-launched Jupyter Lab server still running, if any."""
        pid_file = self._jupyter_pid_file()
        if not pid_file.exists():
            return None
        try:
            pid = int(pid_file.read_text(encoding='utf-8').strip())
        except (ValueError, OSError):
            return None

        if not self._pid_is_running_jupyter(pid):
            # The server is gone. Drop the file so later runs do not keep
            # re-probing a dead or recycled PID.
            try:
                pid_file.unlink()
            except OSError:
                pass
            return None
        return pid

    @staticmethod
    def _pid_is_running_jupyter(pid: int) -> bool:
        """Check whether a PID is alive and looks like a Jupyter process.

        Uses only the standard library (no psutil -- it isn't a project
        dependency in pyproject.toml/requirements.txt). Windows needs its own
        path: os.kill(pid, 0) does not implement POSIX signal-0 "probe only"
        semantics there -- it calls TerminateProcess for any signal value, so
        using it to "check" liveness would actually kill the process. Query
        the process via the Win32 API instead, which never touches it.
        """
        if sys.platform == "win32":
            import ctypes
            from ctypes import wintypes

            PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
            kernel32 = ctypes.windll.kernel32

            # HANDLE is pointer-width (64-bit on Win64). Without an explicit
            # restype, ctypes defaults OpenProcess's return to a 32-bit
            # signed int and truncates it -- harmless for the small handle
            # values Windows actually hands out, but not correct per the
            # Win32 API contract. Declare the real signatures instead of
            # relying on that truncation happening to be safe.
            kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
            kernel32.OpenProcess.restype = wintypes.HANDLE
            kernel32.QueryFullProcessImageNameW.argtypes = [
                wintypes.HANDLE, wintypes.DWORD, wintypes.LPWSTR, ctypes.POINTER(wintypes.DWORD)
            ]
            kernel32.QueryFullProcessImageNameW.restype = wintypes.BOOL
            kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
            kernel32.CloseHandle.restype = wintypes.BOOL

            handle = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
            if not handle:
                return False
            try:
                buf = ctypes.create_unicode_buffer(260)
                size = wintypes.DWORD(260)
                if not kernel32.QueryFullProcessImageNameW(handle, 0, buf, ctypes.byref(size)):
                    return False
                return "jupyter" in buf.value.lower()
            finally:
                kernel32.CloseHandle(handle)

        # POSIX: signal 0 really is just a liveness probe, no signal is sent.
        try:
            os.kill(pid, 0)
        except OSError:
            return False

        # Confirm it is actually still Jupyter, because PIDs get recycled and
        # the pid file outlives the server it names. /proc is Linux-only, so
        # fall back to ps, which macOS and the BSDs do provide. Treating "alive"
        # alone as "is Jupyter" made any live process of the user's own answer
        # yes on macOS, which permanently blocked launching a new server.
        try:
            with open(f"/proc/{pid}/cmdline", "rb") as f:
                cmdline = f.read().replace(b"\x00", b" ").decode(errors="replace").lower()
            return "jupyter" in cmdline
        except OSError:
            pass

        try:
            probe = subprocess.run(
                ["ps", "-p", str(pid), "-o", "command="],
                capture_output=True, text=True, encoding="utf-8",
                errors="replace", timeout=5,
            )
        except (OSError, subprocess.SubprocessError):
            # Cannot tell. Say no: the cost is one extra Jupyter process, the
            # cost of a wrong yes is the student never getting a server at all.
            return False

        if probe.returncode != 0:
            return False
        return "jupyter" in probe.stdout.lower()

    def _stop_jupyter(self) -> bool:
        """Stop the running Jupyter Lab server launched by tito, if any."""
        pid = self._running_jupyter_pid()
        pid_file = self._jupyter_pid_file()

        if pid is None:
            if pid_file.exists():
                try:
                    pid_file.unlink()
                except OSError:
                    pass
            return False

        stopped = False
        try:
            if sys.platform == "win32":
                import ctypes
                PROCESS_TERMINATE = 0x0001
                kernel32 = ctypes.windll.kernel32
                handle = kernel32.OpenProcess(PROCESS_TERMINATE, False, pid)
                if handle:
                    try:
                        kernel32.TerminateProcess(handle, 0)
                        stopped = True
                    finally:
                        kernel32.CloseHandle(handle)
            else:
                import signal
                import time
                os.kill(pid, signal.SIGTERM)
                # Give it up to 2 seconds to terminate cleanly
                for _ in range(20):
                    time.sleep(0.1)
                    if not self._pid_is_running_jupyter(pid):
                        stopped = True
                        break
                else:
                    try:
                        os.kill(pid, signal.SIGKILL)
                        stopped = True
                    except OSError:
                        pass
        except OSError:
            pass

        try:
            if pid_file.exists():
                pid_file.unlink()
        except OSError:
            pass

        if stopped:
            self.console.print("[dim]🛑 Stopped Jupyter Lab server for completed module.[/dim]")

        return stopped

    def _open_jupyter(self, module_name: str) -> int:
        """Open Jupyter Lab for a module."""
        import time

        try:
            # Notebooks are in modules/ directory, not src/ (which is modules_dir in config)
            modules_dir = self.config.project_root / "modules"
            module_dir = modules_dir / module_name
            if not module_dir.exists():
                self.console.print(f"[yellow]⚠️  Module directory not found: {module_name}[/yellow]")
                return 1

            # Find the notebook file to open directly
            # Notebook uses short name (e.g., "tensor.ipynb" not "01_tensor.ipynb")
            short_name = module_name.split("_", 1)[1] if "_" in module_name else module_name
            notebook_path = module_dir / f"{short_name}.ipynb"
            if not notebook_path.exists():
                # Fallback: look for any .ipynb file
                notebooks = list(module_dir.glob("*.ipynb"))
                if notebooks:
                    notebook_path = notebooks[0]
                else:
                    notebook_path = None

            # If a tito-launched Jupyter Lab server is already running, reuse it
            # instead of spawning another one. Without this, every tito module
            # start/resume/view call launches its own untracked jupyter lab
            # process that nothing ever stops, and they accumulate for the rest
            # of the session.
            existing_pid = self._running_jupyter_pid()
            if existing_pid is not None:
                self.console.print(f"\n[cyan]Jupyter Lab is already running (pid {existing_pid}).[/cyan]")
                if notebook_path:
                    relative_nb = notebook_path.relative_to(modules_dir).as_posix()
                    self.console.print(f"  Open [cyan]http://localhost:8888/lab/tree/{relative_nb}[/cyan] in your browser")
                else:
                    self.console.print("  Open [cyan]http://localhost:8888[/cyan] in your browser")
                self.console.print("  [dim]Stop that server first if you want a fresh one.[/dim]")
                return 0

            self.console.print(f"\n[cyan]🚀 Opening Jupyter Lab for module {module_name}...[/cyan]")

            # Launch Jupyter Lab with the notebook file directly
            jupyter_path = resolve_venv_tool("jupyter")
            cmd = [jupyter_path, "lab", f"--ServerApp.root_dir={modules_dir}"]
            if notebook_path and notebook_path.exists():
                cmd.append(notebook_path.relative_to(modules_dir).as_posix())

            log_file = self._jupyter_log_file()
            log_file.parent.mkdir(parents=True, exist_ok=True)
            with open(log_file, "a", encoding="utf-8") as log_f:
                process = subprocess.Popen(
                    cmd,
                    cwd=str(modules_dir),
                    stdout=log_f,
                    stderr=subprocess.STDOUT,
                )

            pid_file = self._jupyter_pid_file()
            pid_file.parent.mkdir(parents=True, exist_ok=True)
            pid_file.write_text(str(process.pid), encoding='utf-8')

            # Give Jupyter a moment to start and capture the URL
            time.sleep(2)

            if process.poll() is not None:
                self.console.print(f"[red]❌ Jupyter Lab failed to start (exit code {process.returncode}).[/red]")
                self.console.print(f"[dim]Check {log_file} for error details.[/dim]")
                return 1

            self.console.print("[green]✅ Jupyter Lab started![/green]")
            self.console.print(f"[dim]Working directory: {modules_dir}[/dim]")
            self.console.print(f"[dim]Log file: {log_file}[/dim]")
            self.console.print()
            self.console.print("[bold]If Jupyter doesn't open automatically:[/bold]")
            if notebook_path and notebook_path.exists():
                relative_nb = notebook_path.relative_to(modules_dir).as_posix()
                self.console.print(f"  Open [cyan]http://localhost:8888/lab/tree/{relative_nb}[/cyan] in your browser")
            else:
                self.console.print("  Open [cyan]http://localhost:8888[/cyan] in your browser")
            self.console.print(f"  [dim]Or check {log_file.name} for the full URL with token[/dim]")
            return 0

        except FileNotFoundError:
            self.console.print(f"[yellow]⚠️  Jupyter not found at '{jupyter_path}' and not on PATH.[/yellow]")
            self.console.print("[dim]Activate your virtual environment, or run: tito setup[/dim]")
            return 1
        except Exception as e:
            self.console.print(f"[red]❌ Failed to launch Jupyter: {e}[/red]")
            return 1

    def complete_module(self, module_number: Optional[str] = None, skip_tests: bool = False, skip_export: bool = False) -> int:
        """Complete a module with enhanced visual feedback and celebration."""
        from rich import box
        from rich.table import Table

        module_mapping = get_module_mapping()

        # If no module specified, complete current/last worked
        if not module_number:
            last_worked = self.get_last_worked_module()
            if not last_worked:
                self.console.print("[yellow]⚠️  No module to complete[/yellow]")
                self.console.print("💡 Start with: [bold cyan]tito module start 01[/bold cyan]")
                return 1
            module_number = last_worked

        normalized = normalize_module_number(module_number)

        if normalized not in module_mapping:
            self.console.print(f"[red]❌ Module {normalized} not found[/red]")
            return 1

        module_name = module_mapping[normalized]

        # Validate sequential completion: all previous modules must be completed
        module_num = int(normalized)
        if module_num > 1:
            prev_num = f"{module_num - 1:02d}"
            if prev_num not in self.completed_module_ids():
                self.console.print(f"[red]❌ Cannot complete module {normalized}[/red]")
                self.console.print(f"[yellow]⚠️  You must complete module {prev_num} first[/yellow]")
                self.console.print(f"💡 Run: [bold cyan]tito module complete {prev_num}[/bold cyan]")
                return 1

        # Header
        self.console.print(Panel(
            f"Unit tests → Export → Integration tests → Progress tracking",
            title=f"🎯 Completing Module {normalized}: {module_name}",
            border_style="bright_cyan",
            box=box.ROUNDED
        ))
        self.console.print()

        success = True
        unit_test_count = 0
        integration_test_count = 0

        # Step 1: Run the inline unit tests in the student's own notebook
        if not skip_tests:
            self.console.print("[bold]━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━[/bold]")
            self.console.print()
            self.console.print("[bold cyan] Step 1/4: Running Unit Tests[/bold cyan]")
            self.console.print()

            unit_result = self._run_inline_unit_tests(module_name, verbose=True)
            unit_test_count = unit_result['passed']

            if unit_result['failed'] > 0:
                self.console.print()
                self.console.print(f"[red]   ❌ Unit tests failed for {module_name}[/red]")
                self.console.print("   💡 Fix the issues and try again")
                return 1

            self.console.print(f"   ✅ Unit tests: {unit_result['passed']}/{unit_result['passed']} passed")

        # Step 1.5: Catch notebook syntax errors before export. Export runs
        # nbdev without executing the notebook, so with --skip-tests a
        # SyntaxError would otherwise slip through to a silent, broken export.
        if not skip_export:
            syntax_check = self._check_notebook_syntax(module_name)
            if not syntax_check['ok']:
                self.console.print()
                self.console.print(f"[red]   ❌ {escape(syntax_check['error'])}[/red]")
                self.console.print("   💡 Fix the syntax error in your notebook and try again")
                return 1

        # Step 2: Export to package (BEFORE integration tests, since they need the export)
        if not skip_export:
            self.console.print()
            self.console.print("[bold]━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━[/bold]")
            self.console.print()
            self.console.print("[bold cyan] Step 2/4: Exporting to TinyTorch Package[/bold cyan]")
            self.console.print()

            export_result = self.export_module(module_name)
            if export_result != 0:
                self.console.print(f"[red]   ❌ Export failed for {module_name}[/red]")
                self.console.print("   💡 Fix the issues and try again")
                return 1
            else:
                export_path = self._get_export_path_for_module(module_name)
                export_label = self._get_primary_export_label(module_name)
                self.console.print(f"   ✅ Exported: {export_path}")
                self.console.print(f"   ✅ Updated: tinytorch/__init__.py")
                self.console.print()
                self.console.print(f"   [dim]Your {export_label} implementation is now part of the framework![/dim]")

        # Step 3: Run INTEGRATION tests (AFTER export, since they import from tinytorch.core.*)
        if not skip_tests and success:
            self.console.print()
            self.console.print("[bold]━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━[/bold]")
            self.console.print()
            self.console.print("[bold cyan] Step 3/4: Running Integration Tests[/bold cyan]")
            self.console.print()

            integration_result = self._run_integration_tests(module_name, verbose=True)
            integration_test_count = integration_result['passed']

            if integration_result['failed'] > 0:
                self.console.print()
                self.console.print(f"[red]   ❌ Integration tests failed for {module_name}[/red]")
                self.console.print("   💡 Fix the issues and try again")
                return 1

            if integration_result['passed'] > 0:
                self.console.print(f"   ✅ Integration tests: {integration_result['passed']}/{integration_result['passed']} passed")
            else:
                self.console.print(f"   [dim]No integration tests for this module[/dim]")

        if skip_export:
            problem = self._skipped_export_problem(module_name)
            if problem:
                self.console.print()
                self.console.print(f"[red]   ❌ Not recording Module {normalized}: {problem}[/red]")
                self.console.print(f"   💡 Run: [bold cyan]tito module complete {normalized}[/bold cyan]")
                return 1

        # Step 4: Update progress tracking
        self.console.print()
        self.console.print("[bold]━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━[/bold]")
        self.console.print()
        self.console.print("[bold cyan] Step 4/4: Tracking Progress[/bold cyan]")
        self.console.print()

        if not self.update_progress(normalized, module_name):
            self.console.print(f"[red]   ❌ Module {normalized} passed but could not be recorded (see above).[/red]")
            self.console.print("   💡 Check that you can write to the .tito/ folder, then run this again.")
            return 1

        new_progress = self.get_progress_data()
        completed_count = len(new_progress.get('completed_modules', []))
        total_modules = len(module_mapping)
        progress_percent = int((completed_count / total_modules) * 100)

        self.console.print(f"   ✅ Module {normalized} marked complete")
        self.console.print(f"   📈 Progress: {completed_count}/{total_modules} modules ({progress_percent}%)")

        self.console.print()
        self.console.print("[bold]━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━[/bold]")
        self.console.print()

        # Step 4: Celebration panel
        if success:
            component_name = module_name.split('_', 1)[1].title()

            celebration_text = Text()
            celebration_text.append(f"You didn't import {component_name}. You BUILT it.\n\n", style="bold green")
            celebration_text.append("What you can do now:\n", style="bold")
            celebration_text.append(f"  >>> from tinytorch import {component_name}\n", style="cyan")
            celebration_text.append(f"  >>> # Use your {component_name} implementation!\n\n", style="dim cyan")

            # Next module suggestion
            next_num = f"{int(normalized) + 1:02d}"
            if next_num in module_mapping:
                next_module = module_mapping[next_num]
                next_name = next_module.split('_', 1)[1].title()
                celebration_text.append("💡 Next: ", style="")
                celebration_text.append(f"tito module start {next_num}", style="bold cyan")
                celebration_text.append("\n", style="")
                celebration_text.append(f"         Build {next_name}", style="dim")

            self.console.print(Panel(
                celebration_text,
                title="🎉 Module Complete!",
                border_style="bright_green",
                box=box.ROUNDED
            ))

        # Step 5: Check for milestone unlocks
        if success:
            self._check_milestone_unlocks(module_name)
            self._trigger_submission()
            self._stop_jupyter()

        return 0 if success else 1

    def complete_all_modules(self, skip_tests: bool = False, skip_export: bool = False) -> int:
        """Complete all modules in sequence.

        This iterates through all modules in order (01 → 20) and runs
        complete_module on each one. Useful for:
        - CI validation of all modules
        - Students who want to export everything they've built
        - Rebuilding the full package from existing notebooks

        Note: This expects notebooks to exist in modules/. For rebuilding
        from src/, use 'tito dev export --all' instead.
        """
        from rich import box

        module_mapping = get_module_mapping()
        module_nums = sorted(module_mapping.keys(), key=lambda x: int(x))

        console = self.console
        console.print(Panel(
            f"[bold cyan]Completing All Modules ({len(module_nums)} total)[/bold cyan]\n\n"
            "This will test and export each module in sequence.\n"
            "[dim]Modules without notebooks will be skipped.[/dim]",
            title="🔄 Complete All Modules",
            border_style="cyan",
            box=box.ROUNDED
        ))
        console.print()

        passed = 0
        failed = 0
        skipped = 0

        for module_num in module_nums:
            module_name = module_mapping[module_num]

            # Check if notebook exists
            short_name = module_name.split("_", 1)[1] if "_" in module_name else module_name
            notebook_path = self.config.project_root / "modules" / module_name / f"{short_name}.ipynb"

            if not notebook_path.exists():
                console.print(f"  [dim]⏭️  Module {module_num}: {module_name} (no notebook)[/dim]")
                skipped += 1
                continue

            console.print(f"  [cyan]▶[/cyan] Module {module_num}: {module_name}...", end=" ")

            # Temporarily suppress the elaborate complete_module output
            # by calling the core logic directly
            result = self._complete_module_quiet(module_num, module_name, skip_tests, skip_export)

            if result == 0:
                passed += 1
                console.print("[green]✓[/green]")
            else:
                failed += 1
                console.print("[red]✗[/red]")
                # Stop on first failure
                console.print(f"\n[red]❌ Failed at module {module_num}[/red]")
                break

        console.print()

        if failed == 0:
            console.print(Panel(
                f"[bold green]✅ All modules completed![/bold green]\n\n"
                f"Passed: {passed}  Skipped: {skipped}",
                title="🎉 Success",
                border_style="green",
                box=box.ROUNDED
            ))
            return 0
        else:
            console.print(Panel(
                f"[bold red]❌ Module completion failed[/bold red]\n\n"
                f"Passed: {passed}  Failed: {failed}  Skipped: {skipped}",
                title="⚠️ Failure",
                border_style="red",
                box=box.ROUNDED
            ))
            return 1

    def _complete_module_quiet(self, module_num: str, module_name: str,
                                skip_tests: bool, skip_export: bool) -> int:
        """Complete a single module without verbose output.

        Core logic extracted from complete_module for use in batch operations.
        Returns 0 on success, 1 on failure.
        """
        # Run unit tests
        if not skip_tests:
            unit_result = self._run_inline_unit_tests(module_name, verbose=False)
            if unit_result['failed'] > 0:
                return 1

        # Catch notebook syntax errors before export (see complete_module Step 1.5)
        if not skip_export:
            syntax_check = self._check_notebook_syntax(module_name)
            if not syntax_check['ok']:
                self.console.print(f"[red]❌ {escape(syntax_check['error'])}[/red]")
                return 1

        # Export to package, or confirm an earlier export exists
        if not skip_export:
            export_result = self.export_module(module_name)
            if export_result != 0:
                return 1
        else:
            problem = self._skipped_export_problem(module_name)
            if problem:
                self.console.print(f"[red]❌ {problem}[/red]")
                return 1

        # Run integration tests (after export)
        if not skip_tests:
            integration_result = self._run_integration_tests(module_name, verbose=False)
            if integration_result['failed'] > 0:
                return 1

        # Update progress
        return 0 if self.update_progress(module_num, module_name) else 1

    def _trigger_submission(self):
        """Offer to sync progress after a module completes.

        Delegates the whole "should we sync, and should we prompt" decision to
        the shared :func:`auto_sync_after_completion` helper so module, milestone,
        and login paths stay consistent. In particular, this no longer skips the
        sync on a non-TTY shell (Git Bash / IDE terminals) -- that silent skip
        was the cause of dashboards never updating (#1849).
        """
        self.console.print()  # Add a blank line for spacing
        auto_sync_after_completion(
            self.config,
            self.console,
            total_modules=len(get_module_mapping()),
        )


    def run_module_tests(self, module_name: str, verbose: bool = True) -> int:
        """
        Run comprehensive tests for a module:
        1. Inline unit tests (from the student's notebook in modules/XX_modulename/)
        2. Progressive integration tests (from tests/XX_modulename/test_XX_modulename_progressive.py)
        """
        from rich.table import Table
        from rich import box

        project_root = Path.cwd()
        total_passed = 0
        total_failed = 0

        # Phase 1: Run inline unit tests
        if verbose:
            self.console.print("[bold cyan]Phase 1: Unit Tests[/bold cyan] [dim](inline tests from module)[/dim]")
            self.console.print()

        unit_result = self._run_inline_unit_tests(module_name, verbose)
        total_passed += unit_result['passed']
        total_failed += unit_result['failed']

        if unit_result['failed'] > 0:
            self.console.print(f"\n[red]❌ Unit tests failed ({unit_result['failed']} failures)[/red]")
            self.console.print()
            return 1

        if verbose and unit_result['passed'] > 0:
            self.console.print(f"[green]✅ Unit tests: {unit_result['passed']}/{unit_result['passed']} passed[/green]")
            self.console.print()

        # Phase 2: Run integration tests
        if verbose:
            self.console.print("[bold cyan]Phase 2: Integration Tests[/bold cyan] [dim](progressive integration)[/dim]")
            self.console.print()

        integration_result = self._run_integration_tests(module_name, verbose)
        total_passed += integration_result['passed']
        total_failed += integration_result['failed']

        if integration_result['failed'] > 0:
            self.console.print(f"\n[red]❌ Integration tests failed ({integration_result['failed']} failures)[/red]")
            self.console.print()
            return 1

        if verbose and integration_result['passed'] > 0:
            self.console.print(f"[green]✅ Integration tests: {integration_result['passed']}/{integration_result['passed']} passed[/green]")
            self.console.print()

        # Summary panel
        if verbose and total_passed > 0:
            self.console.print(Panel(
                f"[bold green]✅ All tests passed ({total_passed}/{total_passed})[/bold green]\n\n"
                f"Unit tests: {unit_result['passed']}  •  Integration tests: {integration_result['passed']}",
                title="Test Results",
                border_style="green",
                box=box.ROUNDED
            ))
            self.console.print()

        return 0

    def _run_inline_unit_tests(self, module_name: str, verbose: bool) -> Dict[str, int]:
        """Run the inline unit tests in the student's notebook and parse the output.

        Only the working notebook in modules/ is certified (#2117). There is
        deliberately no fallback to the reference in src/: with the notebook
        missing, a fallback would pass on the instructor's code and mark the
        module complete for work the student never did.
        """
        project_root = self.config.project_root
        short_name = module_name.split("_", 1)[1] if "_" in module_name else module_name
        notebook_path = project_root / "modules" / module_name / f"{short_name}.ipynb"

        if not notebook_path.exists():
            module_num = module_name.split("_", 1)[0]
            error = (
                f"Notebook not found: modules/{module_name}/{short_name}.ipynb "
                f"(run: tito module start {module_num})"
            )
            if verbose:
                self.console.print(f"   [red]❌ {error}[/red]")
            return {
                'passed': 0,
                'failed': 1,
                'tests': [{'name': 'notebook', 'passed': False, 'error': error}],
                'returncode': 1,
            }

        contract = self._notebook_contract(module_name)
        if not contract["ok"]:
            if verbose:
                self.console.print(f"[red]❌ {escape(contract['error'])}[/red]")
            return {'passed': 0, 'failed': 1,
                    'tests': [{'name': 'notebook_contract', 'passed': False, 'error': contract['error']}],
                    'returncode': 1}

        # Set up environment with project root in PYTHONPATH
        # This allows module code to import from tinytorch.core.*
        env = os.environ.copy()
        pythonpath = env.get('PYTHONPATH', '')
        if pythonpath:
            env['PYTHONPATH'] = f"{project_root}{os.pathsep}{pythonpath}"
        else:
            env['PYTHONPATH'] = str(project_root)

        runner = """
import json, sys
from pathlib import Path
p = Path(sys.argv[1])  # the notebook: used as the filename in tracebacks
expected = set(json.loads(sys.argv[2]))
seen = set()
code = sys.stdin.read()  # notebook_code(); stdin then hits EOF, so input() can't hang
def record_test(frame, event, arg):
    if event == 'call' and frame.f_code.co_filename == str(p):
        seen.add(frame.f_code.co_name)
# Tracebacks read source lines by filename; without this they quote lines of
# the raw .ipynb JSON, not the student's code.
import linecache
linecache.cache[str(p)] = (len(code), None, code.splitlines(True), str(p))
sys.setprofile(record_test)
try:
    exec(compile(code, str(p), 'exec'), {'__name__': '__main__'})
except BaseException as exc:
    import traceback
    frames = [f for f in traceback.extract_tb(exc.__traceback__) if f.filename == str(p)]
    test = next((f.name for f in reversed(frames) if f.name.startswith('test_')), None)
    line = frames[-1].line.strip() if frames and frames[-1].line else ''
    reason = f"{type(exc).__name__}: {exc}" if str(exc) else type(exc).__name__
    where = f" at `{line}`" if line else ''
    print(f"❌ {test or 'notebook code'}: {reason}{where}", flush=True)
    raise
finally:
    sys.setprofile(None)
missing = expected - seen
if missing:
    raise RuntimeError('Required inline tests did not run: ' + ', '.join(sorted(missing)))
"""
        import json
        cmd = [sys.executable, "-c", runner, str(notebook_path.absolute()), json.dumps(contract["tests"])]

        # Bound notebook execution just as the standalone module-test command did.
        try:
            result = subprocess.run(
                cmd,
                input=contract["code"],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                cwd=project_root,
                env=env,
                timeout=300,
            )
        except subprocess.TimeoutExpired:
            error = "Notebook tests timed out after 300 seconds; check for a nonterminating loop or unexpectedly large workload."
            if verbose:
                self.console.print(f"[red]❌ {error}[/red]")
            return {'passed': 0, 'failed': 1,
                    'tests': [{'name': 'notebook_timeout', 'passed': False, 'error': error}],
                    'returncode': 1}

        # Parse output to extract individual test results
        tests_run = self._parse_test_output(result.stdout, result.stderr, result.returncode)

        if verbose:
            self._print_test_results(tests_run)

        passed = sum(1 for t in tests_run if t['passed'])
        failed = sum(1 for t in tests_run if not t['passed'])

        return {
            'passed': passed,
            'failed': failed,
            'tests': tests_run,
            'returncode': result.returncode
        }

    def _run_integration_tests(self, module_name: str, verbose: bool) -> Dict[str, int]:
        """Run progressive integration tests using pytest."""
        project_root = self.config.project_root

        # Find integration test file(s). Most modules are named
        # tests/<module>/test_<module>_progressive.py (e.g. test_01_tensor_progressive.py),
        # so match that first and fall back to any test_*_progressive.py in the dir.
        # Some modules (e.g. 15_quantization, 16_compression, 17_acceleration,
        # 19_benchmarking, 20_capstone) instead use test_<topic>_core.py /
        # test_<topic>_integration.py naming with no "_progressive" in the name at
        # all, so if neither of the above match anything, fall back further to
        # every test_*.py file in the module's test directory.
        module_test_dir = project_root / "tests" / module_name
        integration_test_targets = []
        primary_test_file = module_test_dir / f"test_{module_name}_progressive.py"
        if primary_test_file.exists():
            integration_test_targets = [primary_test_file]
        elif module_test_dir.exists():
            matches = sorted(module_test_dir.glob("test_*_progressive.py"))
            if matches:
                integration_test_targets = matches
            else:
                integration_test_targets = sorted(module_test_dir.glob("test_*.py"))

        if not integration_test_targets:
            # No integration tests for this module yet
            if verbose:
                self.console.print(f"   [dim yellow]No integration tests found: {primary_test_file}[/dim yellow]")
            return {'passed': 0, 'failed': 0, 'tests': [], 'returncode': 0}

        # Scope conftest's export gate to this module and the ones before it,
        # so completing module 01 is not blocked by modules 02-04 being absent.
        env = os.environ.copy()
        module_num = module_name.split("_", 1)[0]
        if module_num.isdigit():
            env["TINYTORCH_EXPORT_CHECK_THROUGH"] = str(int(module_num))

        # Run pytest with verbose output
        result = subprocess.run(
            [
                sys.executable,
                "-m",
                "pytest",
                *[str(f) for f in integration_test_targets],
                "-v",
                "--tb=short",
                "-o",
                "addopts=",
            ],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            cwd=project_root,
            env=env,
        )

        # Parse pytest output
        tests_run = self._parse_pytest_output(result.stdout, result.stderr)

        no_tests_collected = result.returncode == 5
        if result.returncode != 0 and not no_tests_collected and all(t['passed'] for t in tests_run):
            # pytest failed without a FAILED test line: a collection-time
            # import error, an ERROR in setup, or conftest's export gate (exit
            # code 4, "TINYTORCH PACKAGE NOT EXPORTED") finding one of this
            # student's own modules missing or broken. All are real failures.
            # The export gate checks only modules through
            # TINYTORCH_EXPORT_CHECK_THROUGH for the student's current stage.
            error_msg = (result.stderr or result.stdout).strip()
            concise_error = '\n'.join(error_msg.split('\n')[:5]) if error_msg else "pytest exited with an error"
            tests_run.append({
                'name': 'pytest_collection',
                'passed': False,
                'error': concise_error,
            })

        if verbose:
            self._print_test_results(tests_run)

        passed = sum(1 for t in tests_run if t['passed'])
        failed = sum(1 for t in tests_run if not t['passed'])

        return {
            'passed': passed,
            'failed': failed,
            'tests': tests_run,
            'returncode': result.returncode
        }

    def _print_test_results(self, tests: list) -> None:
        """One line per test; a failure's first three error lines go underneath.

        Test names and errors come from the student's code, so they are escaped:
        Rich would otherwise eat text such as `x[index]` as markup.
        """
        for test in tests:
            icon, color = ("✅", "green") if test['passed'] else ("❌", "red")
            self.console.print(f"   [{color}]{icon} {escape(test['name'])}[/{color}]")
            if not test['passed'] and test.get('error'):
                for error_line in test['error'].split('\n')[:3]:
                    if error_line.strip():
                        self.console.print(f"      [dim red]{escape(error_line.strip())}[/dim red]")

    def _parse_test_output(self, stdout: str, stderr: str, returncode: int) -> list:
        """
        Parse inline test output to extract individual test results.
        Looks for patterns like:
        - ✅ test_function_name
        - ❌ test_function_name: AssertionError
        """
        tests = []
        lines = stdout.split('\n')

        for line in lines:
            line_stripped = line.strip()
            # Look for test result markers
            if line_stripped.startswith('✅') or line_stripped.startswith('❌'):
                passed = line_stripped.startswith('✅')
                # Extract test name and error
                if ':' in line_stripped:
                    parts = line_stripped.split(':', 1)
                    name = parts[0][2:].strip()  # Remove emoji
                    error = parts[1].strip() if len(parts) > 1 else None
                else:
                    name = line_stripped[2:].strip()  # Remove emoji
                    error = None

                tests.append({
                    'name': name,
                    'passed': passed,
                    'error': error
                })

        # A crash after some tests printed ✅ still fails the run. When the
        # runner already named the failing test, that line is the message.
        if tests and returncode != 0 and all(t['passed'] for t in tests):
            error_msg = stderr.strip() if stderr.strip() else stdout.strip()
            tests.append({
                'name': 'module_execution',
                'passed': False,
                'error': '\n'.join(error_msg.split('\n')[-3:]) if error_msg else "Test execution failed",
            })

        # If no explicit test markers found, infer from return code
        if not tests:
            if returncode == 0:
                # Tests passed (or no tests)
                if stdout.strip() or stderr.strip():
                    tests.append({
                        'name': 'module_execution',
                        'passed': True,
                        'error': None
                    })
            else:
                # Tests failed
                # Try to extract error from stderr or stdout
                error_msg = stderr.strip() if stderr.strip() else stdout.strip()
                # Get just the first few lines of error
                error_lines = error_msg.split('\n')
                concise_error = '\n'.join(error_lines[:5]) if error_lines else "Test execution failed"

                tests.append({
                    'name': 'module_execution',
                    'passed': False,
                    'error': concise_error
                })

        return tests

    def _parse_pytest_output(self, stdout: str, stderr: str) -> list:
        """
        Parse pytest verbose output to extract individual test results.
        Looks for patterns like:
        - tests/02_activations/test_progressive_integration.py::TestClass::test_method PASSED
        """
        tests = []
        lines = stdout.split('\n')
        seen_tests = set()  # Avoid duplicates

        for line in lines:
            if '::' in line and ('PASSED' in line or 'FAILED' in line):
                passed = 'PASSED' in line

                # Extract test path and status
                parts = line.split()
                if len(parts) >= 2:
                    test_path = parts[0]

                    # Skip if already seen
                    if test_path in seen_tests:
                        continue
                    seen_tests.add(test_path)

                    # Format: file.py::Class::method -> "Class: method"
                    path_parts = test_path.split('::')
                    if len(path_parts) >= 3:
                        # TestModule01Prerequisites -> "Module 01 Prerequisites"
                        raw_class = re.sub(r'^Test', '', path_parts[1])
                        class_name = re.sub(r'(?<=[a-z])(?=[A-Z0-9])|(?<=[0-9])(?=[A-Z])', ' ', raw_class)
                        method_name = path_parts[2].replace('test_', '').replace('_', ' ').title()
                        display_name = f"{class_name}: {method_name}"
                    elif len(path_parts) >= 2:
                        method_name = path_parts[1].replace('test_', '').replace('_', ' ').title()
                        display_name = method_name
                    else:
                        display_name = test_path

                    tests.append({
                        'name': display_name,
                        'passed': passed,
                        'error': None if passed else self._extract_pytest_error(stdout, stderr, test_path)
                    })

        return tests

    def _extract_pytest_error(self, stdout: str, stderr: str, test_path: str) -> Optional[str]:
        """Extract error message for a specific failed test from pytest output."""
        lines = stdout.split('\n')
        for i, line in enumerate(lines):
            if test_path in line and 'FAILED' in line:
                # Look ahead for error details (typically in next 5-10 lines)
                for j in range(i+1, min(i+15, len(lines))):
                    error_line = lines[j].strip()
                    if 'AssertionError' in error_line or 'Error:' in error_line or 'assert' in error_line:
                        return error_line

        # Fallback: check stderr
        if stderr:
            stderr_lines = stderr.split('\n')
            for line in stderr_lines:
                if 'Error' in line or 'assert' in line:
                    return line.strip()

        return "Test failed (see output for details)"

    def _check_notebook_syntax(self, module_name: str) -> dict:
        """Compile each code cell of the student notebook to catch syntax errors
        before export. Export runs nbdev on the notebook without executing it,
        so when unit tests are skipped a SyntaxError in the notebook would
        otherwise slip silently into a broken package.

        Returns ``{'ok': bool, 'error': Optional[str]}``. A missing notebook is
        not an error; some flows have nothing to check yet.
        """
        import json

        short_name = module_name.split("_", 1)[1] if "_" in module_name else module_name
        notebook_path = self.config.project_root / "modules" / module_name / f"{short_name}.ipynb"
        if not notebook_path.exists():
            return {'ok': True, 'error': None}
        try:
            nb = json.loads(notebook_path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError) as e:
            return {'ok': False, 'error': f"Could not read {notebook_path.name}: {e}"}

        for idx, cell in enumerate(nb.get("cells", [])):
            if cell.get("cell_type") != "code":
                continue
            code = _neutralize_magics(_cell_source(cell))
            if not code.strip():
                continue
            try:
                compile(code, f"{notebook_path.name}[cell {idx}]", "exec")
            except SyntaxError as e:
                return {
                    'ok': False,
                    'error': (
                        f"SyntaxError in {notebook_path.name} cell {idx}"
                        f" (line {e.lineno}): {e.msg}"
                    ),
                }
        return {'ok': True, 'error': None}

    def _notebook_contract(self, module_name: str) -> dict:
        """Check identity and required tests against the canonical module source.

        Reject missing tests and mismatched exports before executing student code.
        """
        import ast
        import json
        import re

        root = self.config.project_root
        short_name = module_name.split("_", 1)[-1]
        notebook_path = root / "modules" / module_name / f"{short_name}.ipynb"
        source_path = root / "src" / module_name / f"{module_name}.py"
        try:
            reference = source_path.read_text(encoding="utf-8")
            code = notebook_code(json.loads(notebook_path.read_text(encoding="utf-8")))
            directive = r"^#\|\s*default_exp\s+([\w.]+)\s*$"
            targets = re.findall(directive, reference, re.M)
            if len(targets) != 1 or not all(part.isidentifier() for part in targets[0].split(".")):
                raise ValueError("The module source must declare one valid default_exp target")
            target = targets[0]
            if re.findall(directive, code, re.M) != [target]:
                raise ValueError(f"Notebook must declare exactly '#| default_exp {target}'")
            for explicit_target in re.findall(r"^#\|\s*exporti?[ \t]+(\S+)", code, re.M):
                if explicit_target != target:
                    raise ValueError(f"Notebook export target must be {target}, not {explicit_target}")
            expected_tests = {
                node.name for node in ast.parse(reference, filename=str(source_path)).body
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
                and (node.name.startswith("test_unit_") or node.name == "test_module")
            }
            definitions = {
                # A label, not the real path: given a file that exists, CPython
                # quotes the "offending line" from disk, i.e. raw notebook JSON.
                node.name for node in ast.parse(code, filename=f"<{notebook_path.name}>").body
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
            }
            if not expected_tests or "test_module" not in expected_tests:
                raise ValueError("Module source has no canonical inline test runner")
            missing = expected_tests - definitions
            if missing:
                raise ValueError("Notebook is missing required tests: " + ", ".join(sorted(missing)))
            return {"ok": True, "target": target, "tests": sorted(expected_tests),
                    "code": code, "error": None}
        except SyntaxError as error:
            bad_line = (error.text or "").strip()
            where = f" ({error.msg})" + (f" at `{bad_line}`" if bad_line else "")
            if error.filename == str(source_path):
                # The course's own source is broken: not the student's mistake.
                return {"ok": False, "error": (
                    f"The course source src/{module_name}/{source_path.name} has a syntax error{where}. "
                    "This is a TinyTorch problem, not your code; please report it."
                )}
            # The student's code doesn't parse; the locked cells are probably fine.
            return {"ok": False, "error": (
                f"Your notebook {notebook_path.name} has a Python syntax error{where}. "
                "Fix it and run the command again."
            )}
        except (OSError, ValueError, KeyError, TypeError) as error:
            return {"ok": False, "error": f"Cannot certify {notebook_path.name}: {error}. Restore the module's header and locked test cells."}

    def export_module(self, module_name: str) -> int:
        """Validate a fresh export before replacing the student's package file."""
        import ast
        import tempfile
        from pathlib import Path

        contract = self._notebook_contract(module_name)
        if not contract["ok"]:
            self.console.print(f"[red]❌ {escape(contract['error'])}[/red]")
            return 1
        target = contract["target"]
        root = self.config.project_root
        short_name = module_name.split("_", 1)[-1]
        notebook_path = root / "modules" / module_name / f"{short_name}.ipynb"
        relative_target = Path(*target.split(".")).with_suffix(".py")
        destination = root / "tinytorch" / relative_target
        try:
            from nbdev.export import nb_export

            self.console.print(f"[dim]📦 Exporting {notebook_path.name} → tinytorch/{relative_target}[/dim]")
            # nbdev may succeed without producing anything. A fresh directory
            # prevents a previous export from masquerading as this notebook's work.
            # Use dir=root to prevent cross-drive ValueError on Windows CI (D: vs C:).
            with tempfile.TemporaryDirectory(dir=root, prefix="tinytorch-export-") as staging:
                nb_export(notebook_path, lib_path=Path(staging))
                produced = Path(staging) / relative_target
                if not produced.is_file():
                    raise ValueError(f"No fresh {relative_target} was produced; restore the notebook's #| export cells")
                content = produced.read_text(encoding="utf-8")
                tree = ast.parse(content)
                implementation = [node for node in tree.body if not (
                    isinstance(node, ast.Assign) and any(
                        isinstance(name, ast.Name) and name.id == "__all__" for name in node.targets
                    )
                )]
                if not implementation:
                    raise ValueError(f"Fresh export {relative_target} contains no implementation")
                destination.parent.mkdir(parents=True, exist_ok=True)
                # Stage beside the target for atomic replacement on the same filesystem.
                with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=destination.parent,
                                                 suffix=".py", delete=False) as replacement:
                    replacement.write(content)
                    replacement_path = Path(replacement.name)
                try:
                    os.replace(replacement_path, destination)
                finally:
                    replacement_path.unlink(missing_ok=True)
            try:
                record_module_export(root, module_name)
            except OSError as record_error:
                self.console.print(f"[yellow]⚠️  Could not record export fingerprint: {record_error}[/yellow]")
            self.console.print("[dim]✅ Your code is now part of the tinytorch package![/dim]")
            return 0
        except ImportError:
            self.console.print("[red]❌ nbdev not found — cannot export module[/red]")
            self.console.print("[yellow]   Fix: pip install nbdev[/yellow]")
            return 1
        except Exception as error:
            self.console.print(f"[red]❌ Export failed: {error}[/red]")
            return 1

    def read_progress(self) -> tuple:
        """Read .tito/progress.json once: return (record, problem).

        problem is None when the file is fine or absent (a fresh checkout), and
        otherwise says why it can't be used. In that case record is the empty
        default, so commands keep working, and callers that care (health,
        save_progress_data) can see that the empty record is a stand-in (#2229).
        """
        import json

        empty = {
            'started_modules': [],
            'completed_modules': [],
            'last_worked': None,
            'last_completed': None,
            'last_updated': None
        }
        progress_file = self.config.project_root / ".tito" / "progress.json"
        if not progress_file.exists():
            return empty, None
        restore = "Restore it from a backup, or delete it to start the record again"
        try:
            data = json.loads(progress_file.read_text(encoding="utf-8"))
        except (OSError, ValueError) as e:
            return empty, (f".tito/progress.json can't be read ({type(e).__name__}), so your "
                           f"completed modules aren't being tracked. {restore}.")
        def is_id_list(value) -> bool:
            return isinstance(value, list) and all(isinstance(entry, str) for entry in value)

        if not (isinstance(data, dict) and is_id_list(data.get('completed_modules', []))
                and is_id_list(data.get('started_modules', []))):
            return empty, (".tito/progress.json is not in the expected format, so your completed "
                           f"modules aren't being tracked. {restore}.")
        return data, None

    def get_progress_data(self) -> dict:
        """Get current progress data from .tito/progress.json (empty if unreadable)."""
        return self.read_progress()[0]

    def progress_file_problem(self) -> Optional[str]:
        """Why .tito/progress.json can't be used, or None when it's fine or absent."""
        return self.read_progress()[1]

    def completed_module_ids(self, record: Optional[dict] = None) -> List[str]:
        """Completed modules as two-digit IDs ("01"), counting only real modules.

        Accepts "1", "01" or "01_tensor". Pass a record from read_progress() to
        avoid reading the file again.
        """
        record = self.get_progress_data() if record is None else record
        known = get_module_mapping()
        ids = []
        for entry in record.get('completed_modules', []):
            try:
                module_id = normalize_module_number(entry)
            except ValueError:  # e.g. "²": str.isdigit() accepts it, int() does not
                continue
            if module_id in known and module_id not in ids:
                ids.append(module_id)
        return ids

    def save_progress_data(self, progress: dict) -> bool:
        """Save progress data to .tito/progress.json. Returns False (after saying why) if it couldn't."""
        import json
        import shutil
        import tempfile
        from datetime import datetime

        tito_dir = self.config.project_root / ".tito"
        progress_file = tito_dir / "progress.json"
        try:
            tito_dir.mkdir(parents=True, exist_ok=True)
            # Never overwrite a record we could not read without keeping it:
            # the caller got an empty stand-in, so writing now would erase every
            # completed module (#2229 follow-up). If the copy fails, nothing is written.
            if self.progress_file_problem():
                stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
                backup = tito_dir / f"progress.json.unreadable-{stamp}"
                shutil.copy2(progress_file, backup)
                self.console.print(
                    f"[yellow]⚠️  .tito/progress.json could not be read; kept a copy at {backup.name}[/yellow]"
                )
            progress['last_updated'] = datetime.now().isoformat()
            # Write a temp file and rename it over the old one, so an interrupted
            # save leaves the previous record intact instead of half a file.
            # The temp name is unique, so two tito processes saving at once
            # can't publish each other's half-written file.
            fd, tmp_name = tempfile.mkstemp(dir=tito_dir, prefix="progress.", suffix=".tmp")
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as f:
                    json.dump(progress, f, indent=2)
                os.replace(tmp_name, progress_file)
            finally:
                if os.path.exists(tmp_name):
                    os.unlink(tmp_name)
            return True
        except Exception as e:
            self.console.print(f"[red]❌ Could not save .tito/progress.json: {escape(str(e))}[/red]")
            return False

    def is_module_started(self, module_number: str) -> bool:
        """Check if a module has been started."""
        progress = self.get_progress_data()
        return module_number in progress.get('started_modules', [])

    def is_module_completed(self, module_number: str) -> bool:
        """Check if a module has been completed."""
        progress = self.get_progress_data()
        return module_number in progress.get('completed_modules', [])

    def mark_module_started(self, module_number: str) -> bool:
        """Mark a module as started. Returns False if the record couldn't be saved."""
        progress = self.get_progress_data()

        if 'started_modules' not in progress:
            progress['started_modules'] = []

        if module_number not in progress['started_modules']:
            progress['started_modules'].append(module_number)

        progress['last_worked'] = module_number
        return self.save_progress_data(progress)

    def update_last_worked(self, module_number: str) -> None:
        """Update the last worked module."""
        progress = self.get_progress_data()
        progress['last_worked'] = module_number
        self.save_progress_data(progress)

    def get_last_worked_module(self) -> Optional[str]:
        """Get the last worked module."""
        progress = self.get_progress_data()
        return progress.get('last_worked')

    def update_progress(self, module_number: str, module_name: str) -> bool:
        """Record a module as complete. Returns False if the record couldn't be saved."""
        progress = self.get_progress_data()

        # Update completed modules
        if 'completed_modules' not in progress:
            progress['completed_modules'] = []

        if module_number not in progress['completed_modules']:
            progress['completed_modules'].append(module_number)

        # Remove from started modules when completing (prevent double-tracking)
        if 'started_modules' in progress and module_number in progress['started_modules']:
            progress['started_modules'].remove(module_number)

        progress['last_completed'] = module_number
        if not self.save_progress_data(progress):
            return False

        self.console.print(f"📈 Progress updated: {len(progress['completed_modules'])} modules completed")
        return True

    def show_next_steps(self, completed_module: str) -> None:
        """Show next steps after completing a module."""
        module_mapping = get_module_mapping()
        completed_num = int(completed_module)
        next_num = f"{completed_num + 1:02d}"

        if next_num in module_mapping:
            next_module = module_mapping[next_num]
            self.console.print(Panel(
                f"🎉 Module {completed_module} completed!\n\n"
                f"Next steps:\n"
                f"  [bold cyan]tito module start {next_num}[/bold cyan] - Start {next_module}\n"
                f"  [dim]tito module status[/dim] - View overall progress",
                title="What's Next?",
                border_style="green"
            ))
        else:
            self.console.print(Panel(
                f"🎉 Module {completed_module} completed!\n\n"
                "🏆 Congratulations! You've completed all available modules!\n"
                "🚀 You're now ready to run MLPerf benchmarks!",
                title="All Modules Complete!",
                border_style="gold1"
            ))

    def list_modules(self, json_mode: bool = False) -> int:
        """List all available modules with descriptions (auto-discovered)."""
        import json

        # Auto-discover modules from filesystem
        module_mapping = get_module_mapping()
        metadata = get_all_module_metadata()
        progress = self.get_progress_data()
        started = progress.get('started_modules', [])
        completed = progress.get('completed_modules', [])

        if json_mode:
            # Machine-readable output for IDE integrations
            modules = []
            for num, folder_name in sorted(module_mapping.items()):
                meta = metadata.get(num)
                title = meta.title if meta else get_module_display_name(num)
                desc = meta.description if meta else ""

                if num in completed:
                    status = "completed"
                elif num in started:
                    status = "started"
                else:
                    status = "not_started"

                modules.append({
                    "number": num,
                    "folder": folder_name,
                    "title": title,
                    "description": desc,
                    "status": status,
                })
            print(json.dumps(modules))
            return 0

        # Human-readable Rich table output
        from rich.table import Table
        from rich import box

        table = Table(
            title="📚 Tiny🔥Torch Modules",
            box=box.ROUNDED,
            show_header=True,
            header_style="bold blue"
        )
        table.add_column("#", style="cyan", width=3)
        table.add_column("Module", style="bold", no_wrap=True)
        table.add_column("Description", style="dim")

        for num, folder_name in sorted(module_mapping.items()):
            meta = metadata.get(num)
            if meta:
                title = meta.title
                desc = meta.description
            else:
                title = get_module_display_name(num)
                desc = ""
            table.add_row(num, title, desc)

        self.console.print()
        self.console.print(table)
        self.console.print()
        self.console.print("[dim]Start a module: [bold]tito module start 01[/bold][/dim]")
        self.console.print("[dim]Check progress: [bold]tito module status[/bold][/dim]")
        self.console.print()

        return 0

    def get_path(self, module_number: str, notebook: bool = False,
                 source: bool = False, guide: bool = False) -> int:
        """Print the absolute path to a module file. For IDE integrations."""
        module_mapping = get_module_mapping()
        normalized = normalize_module_number(module_number)

        if normalized not in module_mapping:
            self.console.print(f"[red]❌ Module {normalized} not found[/red]")
            return 1

        folder = module_mapping[normalized]
        project_root = self.config.project_root

        if notebook:
            slug = folder.split("_", 1)[1] if "_" in folder else folder
            target = project_root / "modules" / folder / f"{slug}.ipynb"
        elif source:
            target = project_root / "src" / folder / f"{folder}.py"
        elif guide:
            target = project_root / "guide" / "modules" / f"{folder}.qmd"
        else:
            self.console.print("[red]❌ Specify --notebook, --source, or --guide[/red]")
            return 1

        print(str(target))
        return 0 if target.exists() else 1

    def show_status(self) -> int:
        """Show module completion status with enhanced visuals."""
        from rich.table import Table
        from rich import box
        from rich.text import Text
        from datetime import datetime, timedelta

        module_mapping = get_module_mapping()
        progress = self.get_progress_data()

        started = progress.get('started_modules', [])
        completed = progress.get('completed_modules', [])
        last_worked = progress.get('last_worked')
        last_updated = progress.get('last_updated')

        # Calculate progress percentage
        total_modules = len(module_mapping)
        if total_modules == 0:
            # Happens when tito runs outside a TinyTorch checkout (e.g. from an
            # installed wheel): there is no src/ curriculum to report on.
            self.console.print(Panel(
                "[yellow]No TinyTorch modules found.[/yellow]\n\n"
                f"Looked for the curriculum under: [cyan]{self.config.project_root}[/cyan]\n"
                "Run [bold]tito module status[/bold] from inside your TinyTorch repository checkout "
                "(the folder that contains [cyan]src/[/cyan] and [cyan]modules/[/cyan]).",
                title="📋 Module Status", border_style="yellow"
            ))
            return 1
        completed_count = len(completed)
        progress_percent = int((completed_count / total_modules) * 100)

        # Create progress bar
        filled = int(progress_percent / 5)  # 20 blocks total
        progress_bar = "█" * filled + "░" * (20 - filled)

        # Calculate streak and last activity
        streak_days = 0  # TODO: Calculate from completion dates
        last_activity = "just now"
        if last_updated:
            try:
                last_time = datetime.fromisoformat(last_updated)
                time_diff = datetime.now() - last_time
                if time_diff < timedelta(hours=1):
                    last_activity = f"{int(time_diff.total_seconds() / 60)} minutes ago"
                elif time_diff < timedelta(days=1):
                    last_activity = f"{int(time_diff.total_seconds() / 3600)} hours ago"
                else:
                    last_activity = f"{time_diff.days} days ago"
            except (ValueError, TypeError):
                pass  # malformed timestamp in progress.json; keep "just now"

        # Header panel with progress summary
        header_text = Text()
        header_text.append(f"Progress: {progress_bar} {completed_count}/{total_modules} modules ({progress_percent}%)\n", style="bold")
        if streak_days > 0:
            header_text.append(f"Streak: 🔥 {streak_days} days  •  ", style="dim")
        header_text.append(f"Last activity: {last_activity}", style="dim")

        self.console.print(Panel(
            header_text,
            title="📊 Your Learning Journey",
            border_style="bright_cyan",
            box=box.ROUNDED
        ))

        self.console.print()

        # Create module status table
        status_table = Table(
            show_header=True,
            header_style="bold blue",
            box=box.SIMPLE,
            padding=(0, 1)
        )

        status_table.add_column("##", style="cyan", width=4, justify="right")
        status_table.add_column("Module", style="bold", width=18)
        status_table.add_column("Status", width=12, justify="center")
        status_table.add_column("Next Action", style="dim", width=30)

        # Add rows for each module (show all modules - no collapsing)
        for num, name in sorted(module_mapping.items()):
            module_num = int(num)

            # Determine status
            if num in completed:
                status = "✅ Done"
                status_style = "green"
                next_action = "─"
            elif num in started:
                if num == last_worked:
                    status = "🚀 Working"
                    status_style = "yellow bold"
                    next_action = f"tito module complete {num}"
                else:
                    status = "💻 Started"
                    status_style = "cyan"
                    next_action = f"tito module resume {num}"
            else:
                # Check if previous module is completed
                prev_num = f"{int(num) - 1:02d}"
                if prev_num in completed or int(num) == 1:
                    status = "⏳ Ready"
                    status_style = "dim"
                    next_action = f"tito module start {num}"
                else:
                    status = "🔒 Locked"
                    status_style = "dim"
                    next_action = f"Complete module {prev_num} first"

            status_table.add_row(
                num,
                name,
                f"[{status_style}]{status}[/{status_style}]",
                next_action
            )

        self.console.print(status_table)
        self.console.print()

        # Milestones section (if any are unlocked or ready)
        # Show every milestone with state — slicing to the first few hid later
        # milestones once early ones were unlocked (issue #1615), so students
        # never saw that milestones 04+ were ready to be unlocked.
        if completed_count >= 1:
            milestone_unlocks = self._check_milestone_readiness(completed)
            if milestone_unlocks:
                self.console.print("[bold magenta]🏆 Historical Milestones:[/bold magenta]")
                for milestone_id, milestone_name, state in milestone_unlocks:
                    if state in ("completed", "unlocked"):
                        self.console.print(f"  [magenta]✅ {milestone_id} - {milestone_name} [Done][/magenta]")
                    elif state == "ready":
                        self.console.print(f"  [yellow]🎯 {milestone_id} - {milestone_name} [Ready to run][/yellow]")
                self.console.print()

        # Next steps
        if last_worked:
            if last_worked not in completed:
                self.console.print(f"💡 Next: [bold cyan]tito module complete {last_worked}[/bold cyan]")
            else:
                next_num = f"{int(last_worked) + 1:02d}"
                if next_num in module_mapping:
                    self.console.print(f"💡 Next: [bold cyan]tito module start {next_num}[/bold cyan]")
        else:
            self.console.print("💡 Next: [bold cyan]tito module start 01[/bold cyan]")

        return 0

    def _check_milestone_readiness(self, completed_modules: list) -> list:
        """Check which milestones are unlocked or ready.

        Uses the canonical ``MILESTONE_SCRIPTS`` table from ``tito milestone``
        so module status, milestone list, and milestone run share one set of
        prerequisites.
        """
        import json
        from ..milestone import MILESTONE_SCRIPTS, _module_progress_to_int, _required_modules_for

        # Check which milestones have been run successfully.
        milestones_file = self.config.project_root / ".tito" / "milestones.json"
        completed_milestones = []
        if milestones_file.exists():
            try:
                with open(milestones_file, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                    completed_milestones = data.get("completed_milestones", [])
            except Exception:
                pass

        completed_set = {
            module_num
            for module_num in (_module_progress_to_int(m) for m in completed_modules)
            if module_num is not None
        }

        result = []
        for mid, milestone in sorted(MILESTONE_SCRIPTS.items()):
            required = _required_modules_for(milestone)
            name = milestone["name"]
            all_modules_done = all(m in completed_set for m in required)

            if mid in completed_milestones:
                # Milestone has been run and completed
                result.append((mid, name, "completed"))
            elif all_modules_done:
                # All required modules done but milestone not yet run
                result.append((mid, name, "ready"))

        return result

    def run(self, args: Namespace) -> int:
        """Execute the module workflow command."""
        # Handle subcommands
        if hasattr(args, 'module_command') and args.module_command:
            if args.module_command == 'start':
                return self.start_module(
                    args.module_number,
                    no_jupyter=getattr(args, 'no_jupyter', False),
                    exercise=getattr(args, 'exercise', False),
                )
            elif args.module_command == 'view':
                return self.view_module(args.module_number)
            elif args.module_command == 'resume':
                return self.resume_module(getattr(args, 'module_number', None))
            elif args.module_command == 'complete':
                # Check for --all flag
                if getattr(args, 'all', False):
                    return self.complete_all_modules(
                        getattr(args, 'skip_tests', False),
                        getattr(args, 'skip_export', False)
                    )
                return self.complete_module(
                    getattr(args, 'module_number', None),
                    getattr(args, 'skip_tests', False),
                    getattr(args, 'skip_export', False)
                )
            elif args.module_command == 'test':
                # Delegate to ModuleTestCommand
                test_command = ModuleTestCommand(self.config)
                return test_command.run(args)
            elif args.module_command == 'reset':
                # Delegate to ModuleResetCommand
                reset_command = ModuleResetCommand(self.config)
                return reset_command.run(args)
            elif args.module_command == 'status':
                return self.show_status()
            elif args.module_command == 'list':
                return self.list_modules(json_mode=getattr(args, 'json', False))
            elif args.module_command == 'path':
                return self.get_path(
                    args.module_number,
                    notebook=getattr(args, 'notebook', False),
                    source=getattr(args, 'source', False),
                    guide=getattr(args, 'guide', False),
                )

        # Show help if no valid command
        self.console.print(Panel(
            "[bold cyan]Module Lifecycle Commands[/bold cyan]\n\n"
            "[bold]Core Workflow:[/bold]\n"
            "  [bold green]tito module start 01[/bold green]     - Start working on Module 01 (first time)\n"
            "  [bold green]tito module view 01[/bold green]      - Open Module 01 notebook\n"
            "  [bold green]tito module resume 01[/bold green]    - Resume working on Module 01 (continue)\n"
            "  [bold green]tito module complete 01[/bold green]  - Complete Module 01 (test + export)\n"
            "  [bold yellow]tito module reset 01[/bold yellow]    - Reset Module 01 to clean state (with backup)\n\n"
            "[bold]Smart Defaults:[/bold]\n"
            "  [bold]tito module resume[/bold]        - Resume last worked module\n"
            "  [bold]tito module complete[/bold]      - Complete current module\n"
            "  [bold]tito module status[/bold]        - Show progress with states\n\n"
            "[bold]Natural Learning Flow:[/bold]\n"
            "  1. [dim]tito module start 01[/dim]     → Begin tensors (first time)\n"
            "  2. [dim]Work in Jupyter, save[/dim]    → Ctrl+S to save progress\n"
            "  3. [dim]tito module complete 01[/dim]  → Test, export, track progress\n"
            "  4. [dim]tito module start 02[/dim]     → Begin activations\n"
            "  5. [dim]tito module view 02[/dim]      → Just open the notebook\n\n"
            "[bold]Module States:[/bold]\n"
            "  ⏳ Not started  🚀 In progress  ✅ Completed\n\n"
            "[bold]Reset Options:[/bold]\n"
            "  [dim]tito module reset[/dim]         - Prompt for module to reset\n"
            "  [dim]tito module reset 01[/dim]      - Reset module 01\n"
            "  [dim]tito module reset --all[/dim]   - Reset all modules (fresh install)",
            title="Module Development Workflow",
            border_style="bright_cyan"
        ))

        return 0

    def _check_milestone_unlocks(self, module_name: str) -> None:
        """Show newly runnable milestones after completing a module."""
        try:
            import json
            from datetime import datetime
            from rich import box
            from ..milestone import MILESTONE_SCRIPTS, _module_progress_to_int, _required_modules_for

            progress = self.get_progress_data()
            completed = {
                module_num
                for module_num in (_module_progress_to_int(m) for m in progress.get("completed_modules", []))
                if module_num is not None
            }

            milestones_file = self.config.project_root / ".tito" / "milestones.json"
            milestones_file.parent.mkdir(parents=True, exist_ok=True)
            if milestones_file.exists():
                try:
                    with open(milestones_file, 'r', encoding='utf-8') as f:
                        milestone_progress = json.load(f)
                except Exception:
                    milestone_progress = {}
            else:
                milestone_progress = {}

            unlocked = set(milestone_progress.get("unlocked_milestones", []))
            completed_milestones = set(milestone_progress.get("completed_milestones", []))
            newly_unlocked = []

            for milestone_id, milestone in sorted(MILESTONE_SCRIPTS.items()):
                if milestone_id in unlocked or milestone_id in completed_milestones:
                    continue
                required = set(_required_modules_for(milestone))
                if required.issubset(completed):
                    unlocked.add(milestone_id)
                    newly_unlocked.append((milestone_id, milestone))

            if not newly_unlocked:
                return

            milestone_progress["unlocked_milestones"] = sorted(unlocked)
            milestone_progress["completed_milestones"] = sorted(completed_milestones)
            milestone_progress.setdefault("unlock_dates", {})
            for milestone_id, _ in newly_unlocked:
                milestone_progress["unlock_dates"][milestone_id] = datetime.now().isoformat()
            milestone_progress["total_unlocked"] = len(unlocked)
            milestone_progress.setdefault("achievements", [])

            with open(milestones_file, 'w', encoding='utf-8') as f:
                json.dump(milestone_progress, f, indent=2)

            for milestone_id, milestone in newly_unlocked:
                self.console.print()
                self.console.print(Panel.fit(
                    f"[bold green]Milestone ready to run[/bold green]\n\n"
                    f"[bold cyan]Milestone {milestone_id}: {milestone['name']}[/bold cyan]\n"
                    f"{milestone['description']}\n\n"
                    f"[bold]Run:[/bold] [yellow]tito milestone run {milestone_id}[/yellow]",
                    border_style="green",
                    box=box.DOUBLE,
                ))
                self.console.print()

        except ImportError:
            pass
        except Exception as e:
            # Don't fail the workflow if milestone checking fails
            self.console.print(f"[dim]Note: Could not check milestone unlocks: {e}[/dim]")
