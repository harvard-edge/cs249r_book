"""
Health command for TinyTorch CLI: environment health check and validation.
"""

import sys
import os
from argparse import ArgumentParser, Namespace
from pathlib import Path
from rich.markup import escape
from rich.panel import Panel
from rich.table import Table

from ..base import BaseCommand
from ...core.modules import curriculum_mapping, missing_module_sources, restore_sources_hint
from ...core.progress import complete_command, next_step, read_progress, rebuild_order
from ..export_utils import module_export_file
from ...core.virtual_env_manager import list_kernelspecs, same_interpreter

class HealthCommand(BaseCommand):
    @property
    def name(self) -> str:
        return "health"

    @property
    def description(self) -> str:
        return "Quick environment health check"

    def add_arguments(self, parser: ArgumentParser) -> None:
        # No arguments needed for quick health check
        pass

    def run(self, args: Namespace) -> int:
        console = self.console

        # Run quick health check
        console.print(Panel("💚 TinyTorch Environment Health Check",
                           title="System Health", border_style="bright_green"))
        console.print()

        # Track issues for summary
        issues = []

        # Environment checks table - STATUS ONLY (no version numbers)
        env_table = Table(title="Environment Check", show_header=True, header_style="bold blue")
        env_table.add_column("Component", style="cyan", width=30)
        env_table.add_column("Status", justify="center", width=15)

        # Python environment
        env_table.add_row("Python", "[green]✅ OK[/green]")

        # Virtual environment - check if it exists and if we're using it
        venv_exists = self.venv_path.exists()
        in_venv = (
            # Method 1: Check VIRTUAL_ENV environment variable (most reliable for activation)
            os.environ.get('VIRTUAL_ENV') is not None or
            # Method 2: Check sys.prefix vs sys.base_prefix (works for running Python in venv)
            (hasattr(sys, 'base_prefix') and sys.base_prefix != sys.prefix) or
            # Method 3: Check for sys.real_prefix (older Python versions)
            hasattr(sys, 'real_prefix')
        )

        if venv_exists and in_venv:
            venv_status = "[green]✅ OK[/green]"
        elif venv_exists:
            venv_status = "[yellow]⚠️  Not Activated[/yellow]"
            issues.append("Virtual environment exists but is not activated")
        else:
            venv_status = "[red]❌ Missing[/red]"
            issues.append("Virtual environment not found — run: tito setup")
        env_table.add_row("Virtual Environment", venv_status)

        # Required dependencies (from requirements.txt)
        required_deps = [
            ('NumPy', 'numpy'),
            ('Rich', 'rich'),
            ('PyYAML', 'yaml'),
            ('Pytest', 'pytest'),
            ('Jupytext', 'jupytext'),
        ]
        for display_name, import_name in required_deps:
            try:
                __import__(import_name)
                env_table.add_row(display_name, "[green]✅ OK[/green]")
            except ImportError:
                env_table.add_row(display_name, "[red]❌ Missing[/red]")
                issues.append(f"{display_name} not installed")

        # Workflow-critical dependencies (needed for module complete/export)
        workflow_deps = [
            ('nbdev (export)', 'nbdev'),
            ('ipykernel (Jupyter)', 'ipykernel'),
        ]
        for display_name, import_name in workflow_deps:
            try:
                __import__(import_name)
                env_table.add_row(display_name, "[green]✅ OK[/green]")
            except ImportError:
                env_table.add_row(display_name, "[red]❌ Missing[/red]")
                issues.append(f"{display_name} not installed — run: pip install {import_name}")

        # Optional dependencies (nice to have, not required for core workflow)
        optional_deps = [
            ('JupyterLab', 'jupyterlab'),
            ('Matplotlib', 'matplotlib'),
        ]
        for display_name, import_name in optional_deps:
            try:
                __import__(import_name)
                env_table.add_row(f"{display_name} (optional)", "[green]✅ Installed[/green]")
            except ImportError:
                env_table.add_row(f"{display_name} (optional)", "[dim]○ Not installed[/dim]")

        console.print(env_table)
        console.print()

        # ── Notebook Readiness checks ──
        # These diagnose the exact "ModuleNotFoundError" problem students hit
        nb_table = Table(title="Notebook Readiness", show_header=True, header_style="bold yellow")
        nb_table.add_column("Check", style="cyan", width=30)
        nb_table.add_column("Status", justify="center", width=15)
        nb_table.add_column("Detail", style="dim", width=35)

        # 1. Can we import the tinytorch package at all? Importing it also
        # imports the exports present; tinytorch/__init__.py tolerates an
        # ImportError inside one, but other errors (a syntax error, an
        # exception at import) surface here. The checks below name the file.
        try:
            import tinytorch
            nb_table.add_row(
                "TinyTorch package",
                "[green]✅ OK[/green]",
                f"v{getattr(tinytorch, '__version__', 'unknown')}"
            )
        except (Exception, SystemExit) as e:  # a broken export can raise anything, even exit()
            if isinstance(e, ModuleNotFoundError) and e.name == "tinytorch":
                nb_table.add_row(
                    "TinyTorch package",
                    "[red]❌ Not importable[/red]",
                    "run: pip install -e ."
                )
                issues.append("tinytorch package not importable — run: pip install -e .")
            else:
                nb_table.add_row("TinyTorch package", "[red]❌ Import fails[/red]", type(e).__name__)
                issues.append(f"import tinytorch fails ({type(e).__name__}: {e})")

        # A fresh checkout has no exports at all (they are gitignored), so a
        # missing export is only a problem once its module is recorded complete.
        # tensor.py, once present, must always import, whatever the record says (#2229).
        root = self.config.project_root
        progress, progress_problem = read_progress(root)
        if progress_problem:
            nb_table.add_row("Progress record", "[red]❌ Unreadable[/red]", ".tito/progress.json")
            issues.append(progress_problem)
        completed = progress['completed_modules']
        module_01_done = '01' in completed
        module_mapping = curriculum_mapping()  # all 20, whatever src/ holds now

        # Each fix goes on its own line so a narrow terminal never splits the command.
        fix_prefix = "\n    "

        # 1b. Every module's source must be there: start, complete and reset read it.
        missing_sources = missing_module_sources(root)
        if missing_sources:
            folders = ", ".join(f"src/{name}" for name in missing_sources)
            nb_table.add_row("Module sources", "[red]❌ Missing[/red]", escape(folders[:35]))
            issues.append(f"Module source folder(s) missing: {folders}."
                          f"{fix_prefix}Restore them: {restore_sources_hint(missing_sources)}")

        # 2. Does every completed module still have its export?
        core_dir = root / "tinytorch" / "core"
        tensor_file = core_dir / "tensor.py"
        tensor_present = tensor_file.exists()
        lost = {}  # module id -> its missing export, relative to the project
        for mid in completed:
            export = module_export_file(module_mapping[mid], root / "tinytorch")
            if export is not None and not export.exists():
                lost[mid] = export.relative_to(root).as_posix()
        if lost:
            nb_table.add_row("Core module files", "[red]❌ Missing[/red]", "rebuild them (see issues below)")
            issues.append(
                f"Module(s) {', '.join(lost)} are recorded complete but their exports "
                f"({', '.join(lost.values())}) are missing (removed by a reset or a clean?)."
                f"{fix_prefix}Rebuild them, in order:"
                + "".join(f"{fix_prefix}{complete_command(root, mid)}"
                          for mid in rebuild_order(list(lost), completed))
            )
        elif tensor_present:
            nb_table.add_row(
                "Core module files",
                "[green]✅ OK[/green]",
                f"{len(list(core_dir.glob('*.py')))} files in tinytorch/core/"
            )
        else:
            nb_table.add_row(
                "Core module files",
                "[dim]○ Not built yet[/dim]",
                "start with Module 01"
            )

        # 3. Does the Tensor class import? Only meaningful once there is an export.
        if not tensor_present:
            nb_table.add_row(
                "Tensor import",
                "[dim]○ Not built yet[/dim]" if not module_01_done else "[dim]○ Skipped[/dim]",
                f"run: {next_step(root, progress)}" if not module_01_done else "export missing (see above)"
            )
        else:
            try:
                from tinytorch.core.tensor import Tensor
                import_error = None if Tensor is not None else "Tensor is None"
            except (Exception, SystemExit) as e:  # a half-written export can raise anything
                import_error = f"{type(e).__name__}: {e}"
            if import_error is None:
                nb_table.add_row(
                    "Tensor import",
                    "[green]✅ OK[/green]",
                    "from tinytorch.core.tensor import Tensor"
                )
            else:
                nb_table.add_row("Tensor import", "[red]❌ Failed[/red]", escape(import_error[:35]))
                issues.append(
                    f"tinytorch/core/tensor.py is present but does not import ({import_error})."
                    f"{fix_prefix}Fix Module 01 in your notebook, then run: {complete_command(root, '01')}"
                )

        # 4. Jupyter kernel check — does a kernel exist that points to this Python?
        kernel_status, kernel_detail, kernels = self._check_jupyter_kernel()
        nb_table.add_row("Jupyter kernel", kernel_status, kernel_detail)
        if "❌" in kernel_status or "⚠️" in kernel_status:
            issues.append(kernel_detail)

        # 5. Check that this Python == the Jupyter kernel's Python
        #    (catches the exact mismatch that causes ModuleNotFoundError in notebooks)
        kernel_python = self._get_kernel_python(kernels)
        if kernel_python:
            if same_interpreter(kernel_python, sys.executable):
                nb_table.add_row(
                    "Kernel ↔ tito Python",
                    "[green]✅ Match[/green]",
                    "Same interpreter"
                )
            else:
                nb_table.add_row(
                    "Kernel ↔ tito Python",
                    "[red]❌ Mismatch[/red]",
                    f"Kernel: {kernel_python}"
                )
                issues.append(
                    f"Jupyter kernel uses a different Python than tito — "
                    f"run: python -m ipykernel install --user --name tinytorch"
                )
        else:
            nb_table.add_row(
                "Kernel ↔ tito Python",
                "[dim]○ Skipped[/dim]",
                "No kernel to check"
            )

        console.print(nb_table)
        console.print()

        # ── Issues Summary ──
        if issues:
            console.print(Panel(
                "\n".join(f"  • {escape(issue)}" for issue in issues),
                title=f"⚠️  {len(issues)} issue{'s' if len(issues) > 1 else ''} found",
                border_style="yellow"
            ))
            console.print()

        # Module structure table
        struct_table = Table(title="Module Structure", show_header=True, header_style="bold magenta")
        struct_table.add_column("Path", style="cyan", width=25)
        struct_table.add_column("Status", justify="left")
        struct_table.add_column("Type", style="dim", width=25)

        required_paths = [
            ('src/', 'Source modules directory (replaced by tito system update)'),
            ('tests/', 'Test suite directory'),
            ('tito/', 'CLI infrastructure'),
            ('requirements.txt', 'Dependencies file')
        ]

        for path, desc in required_paths:
            if Path(path).exists():
                struct_table.add_row(path, "[green]✅ Found[/green]", desc)
            else:
                struct_table.add_row(path, "[red]❌ Missing[/red]", desc)

        console.print(struct_table)
        console.print()

        # Module implementations. This used to reinvoke InfoCommand here,
        # which just reprints the System Details table above a second time
        # (Python version, disk space, memory) -- nothing module-related --
        # instead of actual per-module status. Read the real completion
        # data directly instead.
        completed_count = len(completed)
        total_count = len(module_mapping)

        status_text = f"[bold]{completed_count}/{total_count}[/bold] modules completed"
        step = next_step(root, progress)
        if missing_sources:  # nothing else works until they are back
            status_text += "\n[dim]Next: restore the missing module sources (see the issues above)[/dim]"
        elif lost:  # the rebuild comes first; it is spelled out in the issues above
            status_text += "\n[dim]Next: rebuild your modules (see the issues above)[/dim]"
        elif step:
            status_text += f"\n[dim]Next: {step}[/dim]"
        else:
            status_text += "\n[dim]All modules complete![/dim]"

        console.print(Panel(status_text,
                           title="📋 Module Status", border_style="bright_blue"))
        # Non-zero when any issue was reported, so scripts/CI can gate on it.
        return 1 if issues else 0

    def _check_jupyter_kernel(self):
        """(status, detail, kernels) for the kernel row.

        kernels is the {name: spec} listing, reused by the interpreter check
        below so Jupyter is asked once; None when it couldn't be listed.
        """
        try:
            kernels = list_kernelspecs()
        except FileNotFoundError:
            return "[dim]○ Skipped[/dim]", "jupyter not installed", None
        except ValueError:  # the listing isn't the expected JSON: Jupyter itself is misbehaving
            return "[yellow]⚠️  Cannot list[/yellow]", "jupyter kernelspec output unreadable", None
        except Exception as e:  # e.g. Jupyter hung past the timeout: worth a look, not silence
            return "[yellow]⚠️  Cannot list[/yellow]", f"jupyter failed ({type(e).__name__})", None
        if kernels is None:
            return "[yellow]⚠️  Cannot list[/yellow]", "jupyter kernelspec list failed", None
        if "tinytorch" in kernels:
            return "[green]✅ Registered[/green]", "tinytorch kernel found", kernels
        return (
            "[yellow]⚠️  No tinytorch kernel[/yellow]",
            "run: python -m ipykernel install --user --name tinytorch",
            kernels,
        )

    def _get_kernel_python(self, kernels):
        """The Python the tinytorch kernel runs (else the default python3 kernel's), or None."""
        import json

        if not kernels:
            return None
        for kernel_name in ("tinytorch", "python3"):
            if kernel_name not in kernels:
                continue
            try:
                kernel_json = Path(kernels[kernel_name]["resource_dir"]) / "kernel.json"
                argv = json.loads(kernel_json.read_text(encoding="utf-8")).get("argv", [])
            except (OSError, ValueError, AttributeError, KeyError, TypeError):  # malformed entry
                continue
            if isinstance(argv, list) and argv and isinstance(argv[0], str):
                return argv[0]  # First element is the Python path
        return None
