"""
Enhanced Module Workflow for TinyTorch CLI.

Implements the natural workflow:
1. tito module start 01 → Opens module 01 in Jupyter
2. Student works and saves
3. tito module complete 01 → Tests, exports, updates progress
"""

import ast
import re
import os
import subprocess
from ...core import timeouts
import sys
from argparse import ArgumentParser, Namespace
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from rich.markup import escape
from rich.panel import Panel
from rich.text import Text

from ..base import BaseCommand
from .reset import ModuleResetCommand
from .test import ModuleTestCommand
from ...core.submission import auto_sync_after_completion
from ...core.virtual_env_manager import resolve_venv_tool
from ...core import notebook_runner
from ...core.notebook_runner import cell_as_python, cell_source, notebook_code
from ...core.notebook_snapshot import (
    NotebookSnapshot, notebook_code_fingerprint, notebook_export_fingerprint,
)
from ...core.progress import (
    first_open_module, missing_prerequisites, next_step, read_progress, save_progress,
)
from ...core.modules import (
    back_up_student_notebook,
    curriculum_mapping,
    get_all_module_metadata,
    get_module_display_name,
    get_module_mapping,
    missing_module_sources,
    normalize_module_number,
    restore_sources_hint,
    student_notebook_path,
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
# The fingerprints themselves live in tito.core.notebook_snapshot (imported above).


def _export_record_path(project_root: Path) -> Path:
    return Path(project_root) / ".tito" / EXPORT_RECORD_FILE


def load_export_records(project_root: Path) -> dict:
    from ...core.safe_io import read_json, warn_once
    path = _export_record_path(project_root)
    data, problem = read_json(path)
    if problem:
        warn_once(
            f"exports:{path}",
            f"{problem}, so every module will look un-exported until you run "
            "`tito module complete` again. A copy of the damaged file is kept on the next save.")
        return {}
    modules = data.get("modules") if isinstance(data, dict) else None
    return modules if isinstance(modules, dict) else {}


def record_module_export(project_root: Path, module_name: str,
                         fingerprint: Optional[str] = None) -> None:
    """Remember the fingerprint of the notebook that was just exported.

    Pass the fingerprint of the snapshot that was exported: reading the file
    again here could record a save made after the export.
    """
    import json
    from datetime import datetime
    from ...core.safe_io import atomic_write_json, locked, set_aside_unreadable
    number = module_name.split("_", 1)[0]
    notebook = student_notebook_path(project_root, module_name)
    if fingerprint is None:
        fingerprint = notebook_export_fingerprint(notebook)
    if fingerprint is None:
        return
    path = _export_record_path(project_root)
    try:
        # Lock the read-modify-write so two tito processes exporting at once
        # cannot each write back a record that lacks the other's module.
        with locked(path):
            records = load_export_records(project_root)
            records[number] = {
                "module": module_name,
                # POSIX form, so the record reads the same on every OS (Windows CI
                # caught backslashes, 2026-09-30).
                "notebook": notebook.relative_to(project_root).as_posix(),
                "sha256": fingerprint,
                "exported_at": datetime.now().isoformat(),
            }
            set_aside_unreadable(path)  # keep a damaged record; raises if it can't
            atomic_write_json(path, {"modules": records})
    except OSError as e:
        print(f"tito: could not save the export record: {e}", file=sys.stderr)


def stale_export_report(project_root: Path, module_numbers) -> Dict[str, List[str]]:
    """Classify required modules by export freshness.

    Returns {"stale": [...], "unrecorded": [...]} of two-digit module numbers.
    - stale: the notebook's exported cells changed since the recorded export.
    - unrecorded: a student notebook exists but no export was ever recorded
      (e.g. completed with an older tito). Freshness is unknown.
    A module with no student notebook (fresh checkout, package built from
    src/) is neither: there is no student edit that could be missing.
    """
    mapping = curriculum_mapping()  # notebooks are checked whether or not src/ is there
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
            help="Skip the notebook's unit tests and the integration tests"
        )
        complete_parser.add_argument(
            '--skip-export',
            action='store_true',
            help='Skip the export and use the module\'s existing export (instructor use)'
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
        ModuleResetCommand(self.config).add_arguments(reset_parser)  # one definition of its flags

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
            self.console.print(f"[red]❌ Module {escape(str(normalized))} not found[/red]")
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
            if student_notebook_path(self.config.project_root, module_name).exists():
                if not exercise:
                    self.console.print(f"[yellow]⚠️  Module {normalized} already started[/yellow]")
                    self.console.print(f"💡 Did you mean: [bold cyan]tito module resume {normalized}[/bold cyan]")
                    return 1
                self.console.print(f"[cyan]🔁 Recreating module {normalized} with exercise stubs...[/cyan]")
            else:
                self.console.print(f"[yellow]⚠️  Module {normalized} was started before, but its notebook is missing[/yellow]")
                self.console.print(f"[cyan]🔁 Recreating it from source...[/cyan]")

        # Every earlier module must be complete (Module 01 has none).
        completed = self.get_progress_data()['completed_modules']
        missing = missing_prerequisites(normalized, completed)
        if missing:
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

            for prereq_num in missing:
                table.add_row(prereq_num, module_mapping.get(prereq_num, "(source folder missing)"))

            self.console.print(table)
            self.console.print()
            self.console.print("💡 [bold]Next step:[/bold] Run [cyan]tito module status[/cyan] to see your progress")
            return 1

        # Check if module notebook exists, create if not (or recreate if --exercise requested)
        notebook_file = student_notebook_path(self.config.project_root, module_name)
        if not notebook_file.exists() or exercise:
            # Create module from src/ using export
            src_dir = self.config.project_root / "src" / module_name
            if not src_dir.exists():
                self.console.print(f"[red]❌ Source not found: src/{module_name}[/red]")
                return 1

            # --exercise rebuilds a notebook that may hold the student's work:
            # keep a copy first, the same way `tito module reset` does.
            backed_up, backup = back_up_student_notebook(self.config.project_root, module_name, self.console,
                                                         unchanged="the notebook was not recreated")
            if not backed_up:
                return 1
            self.console.print(f"[cyan]📝 Creating module from source...[/cyan]")
            tier = "student" if exercise else None
            if not self._create_module_from_src(module_name, release_tier=tier, caller_backup=backup):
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
            completed_nums = {int(mid) for mid in completed}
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
            self.console.print(f"[red]❌ Module {escape(str(normalized))} not found[/red]")
            return 1

        module_name = module_mapping[normalized]
        # Notebooks are in modules/ directory, not src/ (which is modules_dir in config).
        # Check for the notebook file itself, not just the directory: see the
        # matching comment in start_module for why directory-existence alone is
        # not a reliable signal that a notebook actually exists.
        notebook_file = student_notebook_path(self.config.project_root, module_name)

        if not notebook_file.exists():
            self.console.print(f"[yellow]⚠️  Module {normalized} not started yet[/yellow]")
            self.console.print(f"💡 Run: [bold cyan]tito module start {normalized}[/bold cyan]")
            return 1

        return self._open_jupyter(module_name)

    def _create_module_from_src(self, module_name: str, release_tier: Optional[str] = None,
                                caller_backup: Optional[Path] = None) -> bool:
        """Create the module notebook in modules/ from src/.

        Default (release_tier=None) provides the full working reference notebook
        matching the original source, with solution markers (### BEGIN/END SOLUTION)
        and all educational walkthroughs (APPROACH, EXAMPLE, HINTS) intact.

        'student' (via --exercise) clears student-core solution regions to
        nbgrader stubs with clear # BEGIN / # END delimiters, while keeping
        scaffold clean of stale TODO/HINTS comments.

        ``caller_backup`` is the caller's own copy of the notebook, if it took one
        (see convert_py_to_notebook).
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
            caller_backup=caller_backup,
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

    def _get_export_path_for_module(self, module_name: str) -> str:
        """Return the generated package path for a module based on default_exp."""
        from ..export_utils import export_file_path, get_export_target, module_export_file

        # Read src/ from the project root, not the cwd, so this is right from
        # any folder (students also run tito inside modules/NN_name/).
        export_target = get_export_target(self.config.project_root / "src" / module_name)
        if export_target != "unknown":
            return export_file_path(export_target).as_posix()

        # No src/ to read: use the fixed export list (09 is core.spatial, 14+ aren't core.*).
        known = module_export_file(module_name)
        if known:
            return known.as_posix()
        short_name = module_name.split("_", 1)[1] if "_" in module_name else module_name
        return f"tinytorch/core/{short_name}.py"

    def _skipped_export_problem(self, module_name: str) -> Optional[str]:
        """Why a module can't be recorded under --skip-export, or None if it can.

        With --skip-export nothing is built in this run, so the module is only
        recorded when an earlier run left an export that compiles and defines
        classes or functions (whether it is current is not checked:
        --skip-export is an instructor flag and trusts the caller). Otherwise the
        progress record would claim work the package doesn't contain (#2229
        follow-up). Shared by single and --all completion.
        """

        export_path = self._get_export_path_for_module(module_name)
        export_file = self.config.project_root / export_path
        if not export_file.is_file():
            return f"--skip-export was given and {export_path} does not exist yet."
        try:
            source = export_file.read_text(encoding="utf-8")
            compile(source, export_path, "exec")  # also catches e.g. `return` outside a function
        except (OSError, ValueError, SyntaxError) as e:
            return f"--skip-export was given and {export_path} is not valid Python ({type(e).__name__})."
        # A real export defines the module's classes and functions.
        if not any(isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
                   for node in ast.parse(source).body):
            return f"--skip-export was given and {export_path} defines no classes or functions."
        return None

    def _import_hint(self, module_name: str) -> Optional[str]:
        """A line the student can paste to use what they just exported, or None.

        The primary class when the export defines it (from tinytorch.core.tensor
        import Tensor); otherwise the exported module itself, which always imports.
        """
        from ..export_utils import export_file_path, get_export_target

        target = get_export_target(self.config.project_root / "src" / module_name)
        if target == "unknown":
            return None
        label = self._get_primary_export_label(module_name)
        try:
            source = export_file_path(target, self.config.project_root / "tinytorch").read_text(encoding="utf-8")
            classes = {node.name for node in ast.parse(source).body if isinstance(node, ast.ClassDef)}
        except (OSError, ValueError, SyntaxError):
            classes = set()
        if label in classes:
            return f"from tinytorch.{target} import {label}"
        return f"import tinytorch.{target} as {target.rsplit('.', 1)[-1]}"

    def _get_primary_export_label(self, module_name: str) -> str:
        """Return a concise user-facing label for the module's exported API."""
        module_num = module_name.split("_", 1)[0]
        return self.PRIMARY_EXPORT_LABELS.get(module_num, module_name.split("_", 1)[-1].title())

    def resume_module(self, module_number: Optional[str] = None) -> int:
        """Resume working on a module (continue previous work)."""
        module_mapping = get_module_mapping()

        # If no module specified, resume last worked (if it is still in progress)
        if not module_number:
            last_worked = self.get_last_worked_module()
            if not last_worked or not self.is_module_started(last_worked):
                self.console.print("[yellow]⚠️  No module to resume[/yellow]")
                self._print_next_step()
                return 1
            module_number = last_worked

        normalized = normalize_module_number(module_number)

        if normalized not in module_mapping:
            self.console.print(f"[red]❌ Module {escape(str(normalized))} not found[/red]")
            max_module = max(module_mapping.keys()) if module_mapping else "??"
            self.console.print(f"💡 Available modules: 01-{max_module}")
            return 1

        module_name = module_mapping[normalized]

        # Check if module was started
        if not self.is_module_started(normalized):
            if normalized in self.get_progress_data()['completed_modules']:
                self.console.print(f"[green]✅ Module {normalized} is already complete[/green]")
                self._print_next_step()
                return 0
            self.console.print(f"[yellow]⚠️  Module {normalized} not started yet[/yellow]")
            self.console.print(f"💡 Start with: [bold cyan]tito module start {normalized}[/bold cyan]")
            return 1

        # Tracking says started, but the notebook itself may be missing,
        # e.g. `tito system reset --keep-progress` clears modules/ while
        # intentionally preserving started_modules/completed_modules.
        # Recreate it from src/ instead of dead-ending inside _open_jupyter
        # with "directory not found" and no way forward.
        if not student_notebook_path(self.config.project_root, module_name).exists():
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
            notebook_path = student_notebook_path(self.config.project_root, module_name)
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
            self.console.print(f"[red]❌ Failed to launch Jupyter: {escape(str(e))}[/red]")
            return 1

    def complete_module(self, module_number: Optional[str] = None, skip_tests: bool = False, skip_export: bool = False) -> int:
        """Complete a module with enhanced visual feedback and celebration."""
        from rich import box

        module_mapping = get_module_mapping()

        # If no module specified, complete current/last worked
        if not module_number:
            last_worked = self.get_last_worked_module()
            if not last_worked or not self.is_module_started(last_worked):
                self.console.print("[yellow]⚠️  No module to complete[/yellow]")
                self._print_next_step()
                return 1
            module_number = last_worked

        normalized = normalize_module_number(module_number)

        if normalized not in module_mapping:
            self.console.print(f"[red]❌ Module {escape(str(normalized))} not found[/red]")
            return 1

        module_name = module_mapping[normalized]

        # Every earlier module must be complete (the same rule as `module start`).
        missing = missing_prerequisites(normalized, self.get_progress_data()['completed_modules'])
        if missing:
            self.console.print(f"[red]❌ Cannot complete module {normalized}[/red]")
            self.console.print(f"[yellow]⚠️  You must complete module {missing[0]} first[/yellow]")
            self.console.print(f"💡 Run: [bold cyan]tito module complete {missing[0]}[/bold cyan]")
            return 1

        # Header
        self.console.print(Panel(
            f"Unit tests → Export → Integration tests → Progress tracking",
            title=f"🎯 Completing Module {normalized}: {module_name}",
            border_style="bright_cyan",
            box=box.ROUNDED
        ))
        self.console.print()

        if self._run_completion_gates(module_name, normalized, skip_tests, skip_export, verbose=True) != 0:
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

        # Celebration panel
        component_name = module_name.split('_', 1)[1].title()

        celebration_text = Text()
        celebration_text.append(f"You didn't import {component_name}. You BUILT it.\n\n", style="bold green")
        import_hint = self._import_hint(module_name)
        if import_hint:
            celebration_text.append("Use it from Python:\n", style="bold")
            celebration_text.append(f"  >>> {import_hint}\n\n", style="cyan")

        # What to do next: the first module not complete (after revisiting an
        # earlier module, the one after it may already be done).
        record = self.get_progress_data()
        step = next_step(self.config.project_root, record)
        if step:
            next_name = curriculum_mapping()[first_open_module(record)].split('_', 1)[-1].title()
            celebration_text.append("💡 Next: ", style="")
            celebration_text.append(step, style="bold cyan")
            celebration_text.append(f"\n         Build {next_name}", style="dim")

        self.console.print(Panel(
            celebration_text,
            title="🎉 Module Complete!",
            border_style="bright_green",
            box=box.ROUNDED
        ))

        # Milestone unlocks, community sync, and stopping Jupyter
        self._check_milestone_unlocks(module_name)
        self._trigger_submission()
        self._stop_jupyter()

        return 0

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
            notebook_path = student_notebook_path(self.config.project_root, module_name)

            if not notebook_path.exists():
                console.print(f"  [dim]⏭️  Module {module_num}: {module_name} (no notebook)[/dim]")
                skipped += 1
                continue

            # Same order rule as `module complete NN`: every earlier module first.
            missing = missing_prerequisites(module_num, self.get_progress_data()['completed_modules'])
            if missing:
                failed += 1
                console.print(f"  [red]✗ Module {module_num}: complete Module {missing[0]} first "
                              f"(tito module start {missing[0]})[/red]")
                break

            console.print(f"  [cyan]▶[/cyan] Module {module_num}: {module_name}...", end=" ")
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

        if failed == 0 and passed == 0:
            console.print("[yellow]⚠️  No module notebooks to complete.[/yellow]")
            console.print("💡 Start with: [bold cyan]tito module start 01[/bold cyan]")
            return 1
        if failed == 0:
            console.print(Panel(
                f"[bold green]✅ Completed every module with a notebook[/bold green]\n\n"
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

    def _run_completion_gates(self, module_name: str, normalized: str,
                              skip_tests: bool, skip_export: bool, verbose: bool) -> int:
        """Everything that must pass before a module is recorded complete.

        The one sequence for `module complete NN` (verbose) and `--all` (quiet):
        a usable earlier export when --skip-export is given → a readable
        notebook → unit tests in it → syntax check → export → integration tests,
        with the notebook's code unchanged after every gate. Returns 0 when
        every gate passed, 1 at the first failure (after saying why).
        """
        rule = "[bold]━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━[/bold]"

        def step(title: str) -> None:
            if verbose:
                self.console.print()
                self.console.print(rule)
                self.console.print()
                self.console.print(f"[bold cyan] {title}[/bold cyan]")
                self.console.print()

        def fail(message: str, hint: str = "Fix the issues and try again", tests=None) -> int:
            if tests and not verbose:  # verbose runs already listed every test
                self._print_test_results([t for t in tests if not t['passed']])
            self.console.print()
            self.console.print(f"[red]   ❌ {escape(message)}[/red]")
            if verbose:
                self.console.print(f"   💡 {hint}")
            return 1

        # --skip-export trusts an earlier export: check it before running anything.
        if skip_export:
            problem = self._skipped_export_problem(module_name)
            if problem:
                return fail(f"Not recording Module {normalized}: {problem}",
                            f"Run: tito module complete {normalized}")

        # Jupyter may save the notebook at any moment while the gates run. So
        # the notebook is read once: the unit tests run this snapshot's code,
        # and the syntax check and export read it too, so they all certify one
        # version. After every gate the file must still hold the snapshot's
        # code; otherwise the student's notebook is no longer what was checked,
        # and nothing is recorded. What is left: a save after the last check
        # and before the progress record is written. The record then certifies
        # the snapshot (what was tested and exported), and the stale-export
        # warning flags the newer notebook, since the export record holds the
        # snapshot's fingerprint too.
        notebook_path = student_notebook_path(self.config.project_root, module_name)
        snapshot = NotebookSnapshot.read(notebook_path)
        if snapshot is None:  # nothing to certify, even with both skip flags
            return fail(f"Not recording Module {normalized}: "
                        f"{self._unreadable_notebook_error(module_name)}")
        if not snapshot.has_code:  # an emptied notebook proves nothing, skip flags or not
            relative = notebook_path.relative_to(self.config.project_root).as_posix()
            return fail(f"Not recording Module {normalized}: {relative} has no code in it "
                        f"(run: tito module reset {normalized} to rebuild it; your current file "
                        "is kept as a backup)")

        def notebook_changed() -> int:
            """After a gate: 1 (after saying why) if the file's code is no longer the snapshot's."""
            if notebook_code_fingerprint(notebook_path) == snapshot.code_fingerprint:
                return 0
            return fail(f"Your notebook changed while it was being checked, so Module {normalized} "
                        "was not recorded complete",
                        f"Save your notebook, then run: tito module complete {normalized}")

        # Step 1: the inline unit tests in the student's own notebook
        if not skip_tests:
            step("Step 1/4: Running Unit Tests")
            unit_result = self._run_inline_unit_tests(module_name, verbose=verbose, snapshot=snapshot)
            if unit_result['failed'] > 0:  # a non-zero runner exit always parses as a failure
                return fail(f"Unit tests failed for {module_name}", tests=unit_result.get('tests'))
            if verbose:
                self.console.print(f"   ✅ Unit tests: {unit_result['passed']}/{unit_result['passed']} passed")
            if notebook_changed():
                return 1

        if not skip_export:
            # Export runs nbdev without executing the notebook, so with
            # --skip-tests a SyntaxError would otherwise slip into the package.
            syntax_check = self._check_notebook_syntax(module_name, snapshot)
            if not syntax_check['ok']:
                return fail(syntax_check['error'], "Fix the syntax error in your notebook and try again")
            if notebook_changed():
                return 1

            # Step 2: export (before integration tests, which import the package)
            step("Step 2/4: Exporting to TinyTorch Package")
            if self.export_module(module_name, snapshot) != 0:
                return fail(f"Export failed for {module_name}")
            if notebook_changed():
                return 1
            if verbose:
                export_label = self._get_primary_export_label(module_name)
                self.console.print(f"   ✅ Exported: {self._get_export_path_for_module(module_name)}")
                self.console.print()
                self.console.print(f"   [dim]Your {export_label} implementation is now part of the framework![/dim]")

        # Step 3: integration tests, against the exported package
        if not skip_tests:
            step("Step 3/4: Running Integration Tests")
            integration_result = self._run_integration_tests(module_name, verbose=verbose)
            if integration_result['failed'] > 0:
                return fail(f"Integration tests failed for {module_name}", tests=integration_result.get('tests'))
            if verbose and integration_result['passed'] > 0:
                self.console.print(f"   ✅ Integration tests: {integration_result['passed']}/{integration_result['passed']} passed")
            elif verbose:
                self.console.print("   [dim]No integration tests for this module[/dim]")
            if notebook_changed():
                return 1
        return 0

    def _complete_module_quiet(self, module_num: str, module_name: str,
                                skip_tests: bool, skip_export: bool) -> int:
        """Complete a single module without verbose output.

        Same gates as complete_module, for batch operations.
        Returns 0 on success, 1 on failure.
        """
        if self._run_completion_gates(module_name, module_num, skip_tests, skip_export, verbose=False) != 0:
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


    def _run_inline_unit_tests(self, module_name: str, verbose: bool,
                               snapshot: Optional[NotebookSnapshot] = None) -> Dict[str, Any]:
        """Run the inline unit tests in the student's notebook and parse the output.

        Only the working notebook in modules/ is certified (#2117). There is
        deliberately no fallback to the reference in src/: with the notebook
        missing, a fallback would pass on the instructor's code and mark the
        module complete for work the student never did. Given a snapshot, its
        code is what runs; otherwise the notebook is read from disk.
        """
        project_root = self.config.project_root
        notebook_path = student_notebook_path(project_root, module_name)

        if snapshot is None and not notebook_path.exists():
            error = self._unreadable_notebook_error(module_name)
            if verbose:
                self.console.print(f"   [red]❌ {escape(str(error))}[/red]")
            return {
                'passed': 0,
                'failed': 1,
                'tests': [{'name': 'notebook', 'passed': False, 'error': error}],
                'returncode': 1,
            }

        contract = self._notebook_contract(module_name, snapshot)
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
        # The parent decodes the runner's output as UTF-8 (✅/❌ markers, student text).
        env['PYTHONIOENCODING'] = 'utf-8'

        import json
        import tempfile
        # The runner (tito/core/notebook_runner.py) runs the notebook's code, sent
        # on stdin, and writes its verdict to a file of its own (see its docstring).
        with tempfile.TemporaryDirectory(prefix="tito-verdict-") as verdict_dir:
            verdict_file = Path(verdict_dir) / "verdict.json"
            cmd = [sys.executable, notebook_runner.__file__,
                   str(notebook_path.absolute()), json.dumps(contract["tests"]), str(verdict_file)]
            # Student code can loop forever, so this is bounded by the same
            # configurable TEST budget as the integration tests below.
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
                    timeout=timeouts.TEST,
                )
            except subprocess.TimeoutExpired:
                error = (f"Notebook tests did not finish within {timeouts.TEST}s and were stopped. "
                         "Check your code for an infinite loop, or raise the limit with TITO_TIMEOUT_TEST.")
                if verbose:
                    self.console.print(f"[red]❌ {escape(str(error))}[/red]")
                return {'passed': 0, 'failed': 1,
                        'tests': [{'name': 'notebook_timeout', 'passed': False, 'error': error}],
                        'returncode': 1}
            try:
                verdict = json.loads(verdict_file.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                verdict = None  # the process died before writing one (os._exit, a crash)
        tests_run = self._inline_test_results(result, verdict)

        if verbose:
            self._print_test_results(tests_run)

        passed = sum(1 for t in tests_run if t['passed'])
        failed = sum(1 for t in tests_run if not t['passed'])

        return {
            'passed': passed,
            'failed': failed,
            'tests': tests_run,
            'returncode': 0 if failed == 0 else (result.returncode or 1),  # os._exit(0) is still a failure
        }

    def _run_integration_tests(self, module_name: str, verbose: bool) -> Dict[str, Any]:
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

        # Run pytest with verbose output. A student's own code can loop forever,
        # so this is bounded instead of freezing `tito module complete`.
        try:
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
                timeout=timeouts.TEST,
            )
        except subprocess.TimeoutExpired:
            result = subprocess.CompletedProcess(
                [], 124, "",
                f"Tests did not finish within {timeouts.TEST}s and were stopped. "
                "Check your code for an infinite loop, or raise the limit with TITO_TIMEOUT_TEST.")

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

    def _inline_test_results(self, result, verdict: Optional[dict]) -> list:
        """The notebook's test results, for counting and display.

        Only the runner's verdict file certifies the module. The ✅ lines the
        tests print on stdout are listed as passed, for display; stdout is never
        read for failures, because the notebook can print anything there (even
        TinyTorch's own "❌ ..." error messages in a handled exception).
        """
        if not isinstance(verdict, dict):
            verdict = None  # not something the runner writes
        tests = []
        for line in result.stdout.splitlines():
            line = line.strip()
            if line.startswith('✅'):
                tests.append({'name': line[1:].split(':', 1)[0].strip(), 'passed': True, 'error': None})

        if result.returncode == 0 and verdict is not None and verdict.get("ok") is True:
            return tests or [{'name': 'notebook', 'passed': True, 'error': None}]
        if verdict and not verdict.get("ok"):
            tests.append({'name': verdict.get("test") or "notebook code", 'passed': False,
                          'error': verdict.get("error") or "failed"})
        else:  # no verdict: the process ended before the runner could check the tests
            last_lines = "\n".join(result.stderr.strip().splitlines()[-3:])
            tests.append({'name': 'notebook code', 'passed': False,
                          'error': f"the notebook stopped before its tests were checked "
                                   f"(exit code {result.returncode})" + (f"\n{last_lines}" if last_lines else "")})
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

    def _check_notebook_syntax(self, module_name: str,
                               snapshot: Optional[NotebookSnapshot] = None) -> dict:
        """Compile each code cell of the student notebook to catch syntax errors
        before export. Export runs nbdev on the notebook without executing it,
        so when unit tests are skipped a SyntaxError in the notebook would
        otherwise slip silently into a broken package.

        Returns ``{'ok': bool, 'error': Optional[str]}``. A missing notebook is
        not an error; some flows have nothing to check yet. Given a snapshot,
        its cells are checked instead of the file on disk.
        """
        import json

        notebook_path = student_notebook_path(self.config.project_root, module_name)
        if snapshot is not None:
            nb = snapshot.notebook
        elif not notebook_path.exists():
            return {'ok': True, 'error': None}
        else:
            try:
                nb = json.loads(notebook_path.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, OSError) as e:
                return {'ok': False, 'error': f"Could not read {notebook_path.name}: {e}"}

        for idx, cell in enumerate(nb.get("cells", [])):
            if cell.get("cell_type") != "code":
                continue
            code = cell_as_python(cell_source(cell))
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

    def _notebook_contract(self, module_name: str,
                           snapshot: Optional[NotebookSnapshot] = None) -> dict:
        """Check identity and required tests against the canonical module source.

        Reject missing tests and mismatched exports before executing student code.
        Given a snapshot, its cells are checked instead of the file on disk.
        """
        import json
        import re

        root = self.config.project_root
        notebook_path = student_notebook_path(root, module_name)
        source_path = root / "src" / module_name / f"{module_name}.py"
        try:
            reference = source_path.read_text(encoding="utf-8")
            notebook = snapshot.notebook if snapshot else json.loads(notebook_path.read_text(encoding="utf-8"))
            code = notebook_code(notebook)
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

    def _unreadable_notebook_error(self, module_name: str) -> str:
        """Why a module's notebook can't be checked: it is missing, or not a notebook tito can read."""
        notebook_path = student_notebook_path(self.config.project_root, module_name)
        module_num = module_name.split("_", 1)[0]
        if notebook_path.exists():
            return (f"Cannot read modules/{module_name}/{notebook_path.name}: it is not a valid "
                    f"notebook file (run: tito module reset {module_num} to rebuild it; "
                    "your current file is kept as a backup)")
        return (f"Notebook not found: modules/{module_name}/{notebook_path.name} "
                f"(run: tito module start {module_num})")

    def export_module(self, module_name: str, snapshot: Optional[NotebookSnapshot] = None) -> int:
        """Validate a fresh export before replacing the student's package file.

        What is exported is one snapshot of the notebook (read here unless the
        caller passes the one it already tested), never the file Jupyter may be
        saving meanwhile; the export record gets that snapshot's fingerprint.
        """
        import tempfile
        from pathlib import Path

        root = self.config.project_root
        notebook_path = student_notebook_path(root, module_name)
        if snapshot is None:
            snapshot = NotebookSnapshot.read(notebook_path)
        if snapshot is None:
            self.console.print(f"[red]❌ {escape(self._unreadable_notebook_error(module_name))}[/red]")
            return 1
        contract = self._notebook_contract(module_name, snapshot)
        if not contract["ok"]:
            self.console.print(f"[red]❌ {escape(contract['error'])}[/red]")
            return 1
        target = contract["target"]
        from ..export_utils import export_file_path
        relative_target = export_file_path(target, Path())
        destination = root / "tinytorch" / relative_target
        try:
            from nbdev.export import nb_export

            self.console.print(f"[dim]📦 Exporting {notebook_path.name} → tinytorch/{relative_target}[/dim]")
            # nbdev may succeed without producing anything. A fresh directory
            # prevents a previous export from masquerading as this notebook's work.
            # Use dir=root to prevent cross-drive ValueError on Windows CI (D: vs C:).
            with tempfile.TemporaryDirectory(dir=root, prefix="tinytorch-export-") as staging:
                # nbdev reads the snapshot's bytes from a copy in the staging
                # folder, never the live notebook. The staging folder mirrors
                # the project (modules/<name>/ beside tinytorch/), so nbdev
                # writes exactly what it would export directly: the same
                # "File to edit" line naming the real notebook, and the same
                # tinytorch.* imports turned relative. Nothing is written
                # under the project's modules/.
                staged_notebook = Path(staging) / notebook_path.relative_to(root)
                staged_notebook.parent.mkdir(parents=True)
                staged_notebook.write_bytes(snapshot.data)
                staged_package = Path(staging) / "tinytorch"
                nb_export(staged_notebook, lib_path=staged_package)
                produced = staged_package / relative_target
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
                # The path is known before anything is written, so a failed write
                # or close leaves no partial .py behind.
                fd, replacement_name = tempfile.mkstemp(dir=destination.parent, suffix=".py")
                replacement_path = Path(replacement_name)
                try:
                    with os.fdopen(fd, "w", encoding="utf-8") as replacement:
                        replacement.write(content)
                    os.replace(replacement_path, destination)
                finally:
                    replacement_path.unlink(missing_ok=True)
            try:
                record_module_export(root, module_name, snapshot.export_fingerprint)
            except OSError as record_error:
                self.console.print(f"[yellow]⚠️  Could not record export fingerprint: {record_error}[/yellow]")
            self.console.print("[dim]✅ Your code is now part of the tinytorch package![/dim]")
            return 0
        except ImportError:
            self.console.print("[red]❌ nbdev not found — cannot export module[/red]")
            self.console.print("[yellow]   Fix: pip install nbdev[/yellow]")
            return 1
        except Exception as error:
            self.console.print(f"[red]❌ Export failed: {escape(str(error))}[/red]")
            return 1

    # Progress: the record itself lives in tito.core.progress, shared by every command.
    def get_progress_data(self) -> dict:
        """The clean progress record (empty when .tito/progress.json is absent or unusable)."""
        return read_progress(self.config.project_root)[0]

    def save_progress_data(self, progress: dict) -> bool:
        """Save the progress record. Returns False (after saying why) if it couldn't."""
        return save_progress(self.config.project_root, progress, self.console)

    def is_module_started(self, module_number: str) -> bool:
        """Check if a module has been started."""
        progress = self.get_progress_data()
        return module_number in progress.get('started_modules', [])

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

    def _print_next_step(self) -> None:
        """The shared 'what to do now' hint (status and health give the same one)."""
        step = next_step(self.config.project_root, self.get_progress_data())
        self.console.print(f"💡 Next: [bold cyan]{step or 'tito module status'}[/bold cyan]")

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
            # Completing it again keeps the first date, as milestones do.
            progress['completion_dates'][module_number] = datetime.now().isoformat()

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
            self.console.print(f"[red]❌ Module {escape(str(normalized))} not found[/red]")
            return 1

        folder = module_mapping[normalized]
        project_root = self.config.project_root

        if notebook:
            target = student_notebook_path(project_root, folder)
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
        progress, problem = read_progress(self.config.project_root)
        if problem:
            self.console.print(f"[yellow]⚠️  {escape(str(problem))}[/yellow]")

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
        total_modules = len(curriculum_mapping())  # the whole course, even if a src/ folder is missing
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

        # One row per curriculum module, even one whose src/ folder is missing.
        for num, name in sorted(curriculum_mapping().items()):
            # Determine status. A gap before a module locks it even if it was
            # started: complete would refuse it (see missing_prerequisites).
            missing = missing_prerequisites(num, completed)
            if num not in module_mapping:  # src/ folder gone: the footer says how to restore it
                status = "❌ No source"
                status_style = "red"
                next_action = f"restore src/{name}"
            elif num in completed:
                status = "✅ Done"
                status_style = "green"
                next_action = "─"
            elif missing:
                status = "🔒 Locked"
                status_style = "dim"
                next_action = f"Complete module {missing[0]} first"
            elif num in started:
                if num == last_worked:
                    status = "🚀 Working"
                    status_style = "yellow bold"
                    # The first step only (the column is narrow): start recreates a lost notebook.
                    notebook = student_notebook_path(self.config.project_root, name)
                    next_action = f"tito module {'complete' if notebook.exists() else 'start'} {num}"
                else:
                    status = "💻 Started"
                    status_style = "cyan"
                    next_action = f"tito module resume {num}"
            else:
                status = "⏳ Ready"
                status_style = "dim"
                next_action = f"tito module start {num}"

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

        if missing_sources := missing_module_sources(self.config.project_root):  # nothing works until they're back
            self.console.print(f"💡 Next: restore the missing source folders: {restore_sources_hint(missing_sources)}")
        elif step := next_step(self.config.project_root, self.get_progress_data()):
            self.console.print(f"💡 Next: [bold cyan]{step}[/bold cyan]")

        return 0

    def _check_milestone_readiness(self, completed_modules: list) -> list:
        """Check which milestones are unlocked or ready.

        Uses the canonical ``MILESTONE_SCRIPTS`` table from ``tito milestone``
        so module status, milestone list, and milestone run share one set of
        prerequisites.
        """
        import json
        from ..milestone import MILESTONE_SCRIPTS, _required_modules_for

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

        completed_set = {int(mid) for mid in completed_modules}  # ids from the clean record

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
            # These build from src/; with a module's source gone they would skip it
            # or report success for it, so stop and say what is missing.
            if args.module_command in ('start', 'resume', 'complete', 'test'):
                missing = missing_module_sources(self.config.project_root)
                if missing:
                    self.console.print("[red]❌ Module source folder(s) missing: "
                                       f"{', '.join('src/' + m for m in missing)}[/red]")
                    self.console.print(f"💡 Restore them: {restore_sources_hint(missing)}, then run this again.")
                    return 1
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
            "  [bold yellow]tito module reset 01[/bold yellow]    - Reset Module 01 to clean state (keeps a backup copy)\n\n"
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
            from rich import box
            from ...core import milestone_tracker
            from ..milestone import MILESTONE_SCRIPTS, _required_modules_for

            completed = {int(mid) for mid in self.get_progress_data()["completed_modules"]}
            runnable = [
                milestone_id for milestone_id, milestone in sorted(MILESTONE_SCRIPTS.items())
                if set(_required_modules_for(milestone)).issubset(completed)
            ]
            # Locked, atomic, and keeps a damaged ledger aside (milestone_tracker).
            result = milestone_tracker.record_unlocks(self.config.project_root / ".tito", runnable)
            if not result["saved"]:
                self.console.print()
                self.console.print(
                    "[yellow]Note: tito could not update .tito/milestones.json (see the message "
                    "above), so newly unlocked milestones were not recorded. Your module "
                    "completion is saved.[/yellow]")
                return

            for milestone_id in result["newly_unlocked"]:
                milestone = MILESTONE_SCRIPTS[milestone_id]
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
            self.console.print(f"[dim]Note: Could not check milestone unlocks: {escape(str(e))}[/dim]")
