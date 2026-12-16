"""
Health command for TinyTorch CLI: environment health check and validation.
"""

import sys
import os
import subprocess
from argparse import ArgumentParser, Namespace
from pathlib import Path
from rich.markup import escape
from rich.panel import Panel
from rich.table import Table

from ..base import BaseCommand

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
        # imports every export present, so a student's broken export (a syntax
        # error, an exception at import) surfaces here as well; the export
        # checks below name the file.
        try:
            import tinytorch
            nb_table.add_row(
                "TinyTorch package",
                "[green]✅ OK[/green]",
                f"v{getattr(tinytorch, '__version__', 'unknown')}"
            )
        except Exception as e:  # a broken export can raise anything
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

        # tensor.py is the student's Module 01 export. A fresh checkout has no
        # exports at all (they are gitignored), so "absent" is only a problem
        # once Module 01 is recorded complete. A file that IS present must
        # always import, whatever the progress record says (#2229).
        from ..module.workflow import ModuleWorkflowCommand
        workflow = ModuleWorkflowCommand(self.config)
        progress_problem = workflow.progress_file_problem()
        if progress_problem:
            nb_table.add_row("Progress record", "[red]❌ Unreadable[/red]", ".tito/progress.json")
            issues.append(progress_problem)
        completed = workflow.completed_module_ids()
        module_01_done = '01' in completed

        # How to rebuild Module 01: `complete` needs the notebook, which a
        # `system reset` removes even with --keep-progress.
        notebook = self.config.project_root / "modules" / "01_tensor" / "tensor.ipynb"
        rebuild = ("tito module complete 01" if notebook.exists()
                   else "tito module start 01, then tito module complete 01")
        # Each fix goes on its own line so a narrow terminal never splits the command.
        fix_prefix = "\n    "

        # 2. Is Module 01's export there?
        core_dir = self.config.project_root / "tinytorch" / "core"
        tensor_file = core_dir / "tensor.py"
        tensor_present = tensor_file.exists()
        if tensor_present:
            nb_table.add_row(
                "Core module files",
                "[green]✅ OK[/green]",
                f"{len(list(core_dir.glob('*.py')))} files in tinytorch/core/"
            )
        elif module_01_done:
            nb_table.add_row(
                "Core module files",
                "[red]❌ Missing[/red]",
                "rebuild it (see issues below)"
            )
            issues.append(
                "Module 01 is recorded complete but its export tinytorch/core/tensor.py "
                f"is missing (removed by a reset or a clean?).{fix_prefix}Rebuild it: {rebuild}"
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
                "run: tito module start 01" if not module_01_done else "export missing (see above)"
            )
        else:
            try:
                from tinytorch.core.tensor import Tensor
                import_error = None if Tensor is not None else "Tensor is None"
            except Exception as e:  # a half-written export can raise anything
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
                    f"{fix_prefix}Fix Module 01 in your notebook, then run: {rebuild}"
                )

        # 4. Jupyter kernel check — does a kernel exist that points to this Python?
        kernel_status, kernel_detail = self._check_jupyter_kernel()
        nb_table.add_row("Jupyter kernel", kernel_status, kernel_detail)
        if "❌" in kernel_status or "⚠️" in kernel_status:
            issues.append(kernel_detail)

        # 5. Check that this Python == the Jupyter kernel's Python
        #    (catches the exact mismatch that causes ModuleNotFoundError in notebooks)
        kernel_python = self._get_kernel_python()
        if kernel_python:
            if os.path.realpath(kernel_python) == os.path.realpath(sys.executable):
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
            ('src/', 'Source modules directory (student workspace)'),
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
        from ...core.modules import get_module_mapping

        module_mapping = get_module_mapping()
        completed_count = len(completed)
        total_count = len(module_mapping)

        status_text = f"[bold]{completed_count}/{total_count}[/bold] modules completed"
        if completed_count < total_count:
            next_modules = [m for m in sorted(module_mapping) if m not in completed]
            if next_modules:
                status_text += f"\n[dim]Next: tito module start {next_modules[0]}[/dim]"
        else:
            status_text += "\n[dim]All modules complete![/dim]"

        console.print(Panel(status_text,
                           title="📋 Module Status", border_style="bright_blue"))
        # Non-zero when any issue was reported, so scripts/CI can gate on it.
        return 1 if issues else 0

    def _kernelspecs(self):
        """`jupyter kernelspec list --json` as {name: spec}, or None if Jupyter can't list.

        Raises FileNotFoundError when Jupyter isn't installed at all.
        """
        import json

        result = subprocess.run(
            [sys.executable, "-m", "jupyter", "kernelspec", "list", "--json"],
            capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=10
        )
        if result.returncode != 0:
            return None
        return json.loads(result.stdout).get("kernelspecs", {})

    def _check_jupyter_kernel(self):
        """Check if a TinyTorch Jupyter kernel is registered."""
        try:
            kernels = self._kernelspecs()
            # Match the kernel by name: a plain-text search of the listing also
            # matched "tinytorch" in any kernel's directory path.
            if kernels is None:
                return "[yellow]⚠️  Cannot list[/yellow]", "jupyter kernelspec list failed"
            if "tinytorch" in kernels:
                return "[green]✅ Registered[/green]", "tinytorch kernel found"
            return (
                "[yellow]⚠️  No tinytorch kernel[/yellow]",
                "run: python -m ipykernel install --user --name tinytorch"
            )
        except FileNotFoundError:
            return "[dim]○ Skipped[/dim]", "jupyter not installed"
        except Exception:
            return "[dim]○ Skipped[/dim]", "could not check"

    def _get_kernel_python(self):
        """Get the Python executable path used by the tinytorch kernel, else the default python3 one."""
        try:
            import json

            kernels = self._kernelspecs() or {}
            for kernel_name in ("tinytorch", "python3"):
                if kernel_name in kernels:
                    kernel_dir = kernels[kernel_name].get("resource_dir", "")
                    kernel_json = Path(kernel_dir) / "kernel.json"
                    if kernel_json.exists():
                        spec = json.loads(kernel_json.read_text(encoding='utf-8'))
                        argv = spec.get("argv", [])
                        if argv:
                            return argv[0]  # First element is the Python path
        except Exception:
            pass
        return None
