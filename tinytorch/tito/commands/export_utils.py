"""
Shared helpers for TinyTorch export workflows.

These utilities are used by both ExportCommand and SrcCommand to avoid
duplicate logic when converting source files to notebooks, exporting via
nbdev, and protecting generated files.
"""

from rich.markup import escape
import json
import os
import re
import shutil
import stat
import subprocess
from ..core import timeouts
import tempfile
from pathlib import Path
from typing import Dict, List, Optional

# The tinytorch checkout this file lives in (tinytorch/tito/commands/export_utils.py).
_PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Mapping from generated package paths back to source files
# Keys are (subpackage, module) tuples matching default_exp directives
SOURCE_MAPPINGS = {
    ("core", "tensor"): "src/01_tensor/01_tensor.py",
    ("core", "activations"): "src/02_activations/02_activations.py",
    ("core", "layers"): "src/03_layers/03_layers.py",
    ("core", "losses"): "src/04_losses/04_losses.py",
    ("core", "dataloader"): "src/05_dataloader/05_dataloader.py",
    ("core", "autograd"): "src/06_autograd/06_autograd.py",
    ("core", "optimizers"): "src/07_optimizers/07_optimizers.py",
    ("core", "training"): "src/08_training/08_training.py",
    ("core", "spatial"): "src/09_convolutions/09_convolutions.py",
    ("core", "tokenization"): "src/10_tokenization/10_tokenization.py",
    ("core", "embeddings"): "src/11_embeddings/11_embeddings.py",
    ("core", "attention"): "src/12_attention/12_attention.py",
    ("core", "transformers"): "src/13_transformers/13_transformers.py",
    ("perf", "profiling"): "src/14_profiling/14_profiling.py",
    ("perf", "quantization"): "src/15_quantization/15_quantization.py",
    ("perf", "compression"): "src/16_compression/16_compression.py",
    ("perf", "acceleration"): "src/17_acceleration/17_acceleration.py",
    ("perf", "memoization"): "src/18_memoization/18_memoization.py",
    ("perf", "benchmarking"): "src/19_benchmarking/19_benchmarking.py",
    ("olympics",): "src/20_capstone/20_capstone.py",
}


def get_export_target(module_path: Path) -> str:
    """Read the dotted export target (e.g. "core.tensor") from `#| default_exp`.

    module_path is either src/NN_name or a student's modules/NN_name; the
    latter is mapped to its src/ sibling. Absolute and relative paths both work.
    """
    module_name = module_path.name
    if module_path.parent.name == "modules":
        source_path = module_path.parent.parent / "src" / module_name
    else:
        source_path = module_path
    dev_file = source_path / f"{module_name}.py"
    if not dev_file.exists():
        return "unknown"

    try:
        content = dev_file.read_text(encoding="utf-8")
        match = re.search(r"#\|\s*default_exp\s+([^\n\r]+)", content)
        if match:
            return match.group(1).strip()
    except Exception:
        return "unknown"

    return "unknown"


def export_file_path(export_target: str, package_dir: Path = Path("tinytorch")) -> Path:
    """The package file nbdev writes for a dotted target: core.tensor → tinytorch/core/tensor.py."""
    return package_dir.joinpath(*export_target.split(".")).with_suffix(".py")


def module_export_file(module_name: str, package_dir: Path = Path("tinytorch")) -> Optional[Path]:
    """The file a module's export becomes (01_tensor → tinytorch/core/tensor.py), or None.

    Read from SOURCE_MAPPINGS, so it needs no src/ folder.
    """
    for parts, source in SOURCE_MAPPINGS.items():
        if Path(source).parent.name == module_name:
            return export_file_path(".".join(parts), package_dir)
    return None


def generated_export_files(project_root: Path) -> List[Path]:
    """The generated package files that exist now: the only ones safe to delete.

    SOURCE_MAPPINGS is the fixed list of files the exporter writes (a test keeps
    it in step with src/). Everything else under tinytorch/ (__init__.py,
    extensions/, models/) is hand-written and tracked in git.
    """
    package_dir = project_root / "tinytorch"
    files = [export_file_path(".".join(parts), package_dir) for parts in SOURCE_MAPPINGS]
    return [path for path in files if path.is_file()]


def discover_modules(source_dir: Path = Path("src")) -> List[str]:
    """List module directories under src/ excluding common non-module folders."""
    modules = []
    if source_dir.exists():
        exclude_dirs = {".quarto", "__pycache__", ".git", ".pytest_cache"}
        for module_dir in source_dir.iterdir():
            if module_dir.is_dir() and module_dir.name not in exclude_dirs:
                modules.append(module_dir.name)
    return sorted(modules)


def validate_notebook_integrity(notebook_path: Path) -> Dict:
    """Basic validation for generated notebooks."""
    try:
        notebook_data = json.loads(notebook_path.read_text(encoding="utf-8"))

        issues = []
        warnings = []

        if "cells" not in notebook_data:
            issues.append("Missing 'cells' field")
        elif not isinstance(notebook_data["cells"], list):
            issues.append("'cells' field is not a list")

        if "metadata" not in notebook_data:
            warnings.append("Missing metadata field")

        if "nbformat" not in notebook_data:
            warnings.append("Missing nbformat field")

        cell_count = 0
        code_cells = 0
        markdown_cells = 0
        if "cells" in notebook_data:
            for i, cell in enumerate(notebook_data["cells"]):
                cell_count += 1
                if "cell_type" not in cell:
                    issues.append(f"Cell {i}: missing cell_type")
                    continue
                cell_type = cell["cell_type"]
                if cell_type == "code":
                    code_cells += 1
                    if "source" not in cell:
                        warnings.append(f"Code cell {i}: missing source")
                elif cell_type == "markdown":
                    markdown_cells += 1
                    if "source" not in cell:
                        warnings.append(f"Markdown cell {i}: missing source")
                else:
                    warnings.append(f"Cell {i}: unusual cell type '{cell_type}'")

        return {
            "valid": len(issues) == 0,
            "issues": issues,
            "warnings": warnings,
            "stats": {
                "total_cells": cell_count,
                "code_cells": code_cells,
                "markdown_cells": markdown_cells,
            },
        }

    except json.JSONDecodeError as e:
        return {
            "valid": False,
            "issues": [f"Invalid JSON: {str(e)}"],
            "warnings": [],
            "stats": {},
        }
    except Exception as e:
        return {
            "valid": False,
            "issues": [f"Validation error: {str(e)}"],
            "warnings": [],
            "stats": {},
        }


def _write_student_notebook(
    reference_file: Path,
    notebook_file: Path,
    console,
    release_tier: str = "student",
) -> bool:
    """Clear solutions according to release_tier and write notebook_file.

    Writes nothing unless every solution marker is gone afterwards, so a
    malformed region can never leak a reference implementation to a learner.
    """
    from ..core.solutions import cells_with_solution_markers, make_student_notebook

    try:
        import nbformat
    except ImportError:
        console.print("[red]❌ nbformat not found. Install with: pip install nbformat[/red]")
        return False

    notebook = nbformat.read(str(reference_file), as_version=4)
    errors = make_student_notebook(notebook, release_tier=release_tier)
    leftovers = cells_with_solution_markers(notebook)
    if errors or leftovers:
        console.print(f"[red]❌ Could not prepare the {release_tier} notebook for this module:[/red]")
        for error in errors:
            console.print(f"[red]  • {escape(str(error))}[/red]")
        for index in leftovers:
            console.print(f"[red]  • Cell {index} still contains a solution marker[/red]")
        return False

    nbformat.write(notebook, str(notebook_file))
    if release_tier == "student":
        console.print("[dim]✂️  Reference solutions replaced with stubs for you to implement[/dim]")
    return True


def convert_py_to_notebook(
    module_path: Path,
    venv_path: Path,
    console,
    *,
    student: bool = False,
    release_tier: Optional[str] = None,
    project_root: Optional[Path] = None,
    caller_backup: Optional[Path] = None,
) -> bool:
    """Convert src/<module>.py to modules/<module>.ipynb without losing the notebook it replaces.

    The notebook in modules/ may hold a student's work, and every command that
    rebuilds it (dev export, dev test, module start, module reset) comes through
    here, so:

    - An existing notebook is copied aside first; if that copy fails, nothing
      is converted. A caller that took its own copy passes it as
      ``caller_backup`` (module reset, module start --exercise), so there is
      never a second one.
    - The new notebook is written to a temporary file beside the old one and
      moved into place (one atomic rename, keeping the old file's permissions)
      only if the notebook still holds the backup's bytes. A save made in
      Jupyter meanwhile is left as it is, and the command fails asking for a
      rerun. What remains is the instant between that last read and the rename.
    - When the old and new notebooks hold the same authored content (see
      NotebookSnapshot.authored_fingerprint), our copy has nothing the new
      notebook lacks and is removed, so repeated developer exports leave no
      clutter. A caller's own copy is never removed.

    See _convert_py_to_notebook for the conversion itself.
    """
    from ..core.modules import (
        announce_backup,
        back_up_student_notebook,
        student_notebook_path,
    )

    project_root = Path(project_root) if project_root is not None else _PROJECT_ROOT
    module_name = Path(module_path).name
    notebook = student_notebook_path(project_root, module_name)
    try:
        backup = None  # our own copy, if we take one (a caller's copy is the caller's)
        if caller_backup is None:
            backed_up, backup = back_up_student_notebook(
                project_root, module_name, console,
                unchanged="the notebook was not recreated", announce=False,
            )
            if not backed_up:
                return False
        # The notebook is replaced only if it still holds exactly what the
        # backup holds. Taking those bytes from the backup itself, not from a
        # separate read, means any save since (even one undone again) is kept.
        kept = caller_backup or backup
        expected = kept.read_bytes() if kept is not None else None
        notebook.parent.mkdir(parents=True, exist_ok=True)
        # Beside the notebook, so the final rename is atomic; not *.ipynb, so
        # nothing takes it for a notebook. An exclusive create (not mkstemp's
        # 0600) gives it, and so the notebook, the usual permissions.
        staged = notebook.with_name(f".{notebook.name}.{os.urandom(6).hex()}.tito-new")
        staged.touch(exist_ok=False)
    except OSError as error:
        console.print(f"[red]❌ Could not prepare {notebook.name} ({escape(str(error))}); the notebook was not recreated.[/red]")
        return False

    try:
        converted = _convert_py_to_notebook(
            module_path, venv_path, console,
            student=student, release_tier=release_tier, project_root=project_root,
            destination=staged,
        )
        if converted and _bytes_or_none(notebook) != expected:
            console.print(f"[red]❌ {notebook.name} was saved while it was being rebuilt, so it was "
                          "left as you saved it. Run the command again.[/red]")
            converted = False
        if converted:
            if expected is not None:  # keep the notebook's permissions (a private or read-only file stays so)
                shutil.copymode(notebook, staged)
            os.replace(staged, notebook)
    except OSError as error:
        console.print(f"[red]❌ Could not replace {notebook.name} ({escape(str(error))}); it was left as it was.[/red]")
        converted = False
    finally:
        try:
            staged.unlink(missing_ok=True)
        except OSError:
            leftover = staged.relative_to(project_root).as_posix()
            console.print(f"[yellow]⚠️  A temporary file was left at {leftover}; you can delete it.[/yellow]")

    if backup is not None:
        if converted and _same_authored_content(backup, notebook):
            try:
                backup.unlink()
                return converted
            except OSError:
                pass  # then it stays, and the student is told where
        announce_backup(project_root, backup, console)
    return converted


def _bytes_or_none(path: Path) -> Optional[bytes]:
    """The file's bytes, or None when it doesn't exist (other read errors are raised)."""
    try:
        return path.read_bytes()
    except FileNotFoundError:
        return None


def _same_authored_content(old: Path, new: Path) -> bool:
    """True when both are readable notebooks holding the same authored content."""
    from ..core.notebook_snapshot import NotebookSnapshot

    old_snapshot, new_snapshot = NotebookSnapshot.read(old), NotebookSnapshot.read(new)
    return bool(old_snapshot and new_snapshot
                and old_snapshot.authored_fingerprint == new_snapshot.authored_fingerprint)


def _convert_py_to_notebook(
    module_path: Path,
    venv_path: Path,
    console,
    *,
    student: bool = False,
    release_tier: Optional[str] = None,
    project_root: Optional[Path] = None,
    destination: Optional[Path] = None,
) -> bool:
    """Convert src/<module>.py to modules/<module>.ipynb using jupytext.

    ``destination`` is where the notebook is written instead (the caller moves
    it into modules/).

    ``student=False`` and ``release_tier=None`` (``tito dev export``) keeps the full
    reference, solution markers included, so the package build matches the source of truth.

    ``release_tier='instructor'`` (default for ``tito module start`` preview) keeps all
    reference code while cleanly removing marker lines.

    ``student=True`` or ``release_tier='student'`` (``tito module start --exercise``)
    clears every student-core solution region to nbgrader's stub before the notebook
    reaches modules/, so a learner can practice implementing components.

    ``project_root`` defaults to the tinytorch checkout this module lives in.
    """
    project_root = Path(project_root) if project_root is not None else _PROJECT_ROOT
    module_path = module_path if module_path.is_absolute() else project_root / module_path
    module_name = module_path.name
    dev_file = module_path / f"{module_name}.py"
    if not dev_file.exists():
        console.print(f"[red]❌ Python file not found: {dev_file}[/red]")
        return False

    short_name = module_name.split("_", 1)[1] if "_" in module_name else module_name
    modules_dir = project_root / "modules" / module_name
    modules_dir.mkdir(parents=True, exist_ok=True)
    notebook_file = modules_dir / f"{short_name}.ipynb"
    destination = Path(destination) if destination is not None else notebook_file

    # Copy static diagram assets (SVGs, PNGs) from source to modules directory
    for asset in dev_file.parent.glob("*"):
        if asset.is_file() and asset.suffix.lower() in {".svg", ".png", ".jpg", ".jpeg"}:
            dest = modules_dir / asset.name
            if not dest.exists() or dest.stat().st_mtime < asset.stat().st_mtime:
                shutil.copy2(asset, dest)

    rel_notebook = notebook_file.relative_to(project_root)
    console.print(f"[dim]📄 Source: {dev_file.name} → Target: {rel_notebook}[/dim]")
    console.print("[dim]🔄 Overwriting existing notebook (Python file is source of truth)[/dim]" if notebook_file.exists() else "[dim]✨ Creating new notebook from Python file[/dim]")

    try:
        from ..core.virtual_env_manager import resolve_venv_tool
        jupytext_path = "jupytext"
        venv_jupytext = resolve_venv_tool("jupytext", venv_path)

        if venv_jupytext != "jupytext":
            # A venv jupytext that hangs on --version is as unusable as one that
            # errors: fall back to the system copy in both cases, rather than
            # letting the conversion's timeout handler below report it.
            try:
                probe_ok = subprocess.run(
                    [venv_jupytext, "--version"], capture_output=True, text=True,
                    encoding="utf-8", errors="replace", timeout=timeouts.QUICK,
                ).returncode == 0
            except subprocess.TimeoutExpired:
                probe_ok = False
            if probe_ok:
                jupytext_path = venv_jupytext
                console.print(f"[dim]🔧 Using venv jupytext: {venv_jupytext}[/dim]")
            else:
                console.print("[dim]⚠️  Venv jupytext has issues, falling back to system[/dim]")
                console.print(f"[dim]🔧 Using system jupytext: {jupytext_path}[/dim]")
        else:
            console.print(f"[dim]🔧 Using system jupytext: {jupytext_path}[/dim]")

        tier = release_tier or ("student" if student else None)
        apply_tier = tier is not None

        with tempfile.TemporaryDirectory(prefix="tito-notebook-") as tmp:
            # Convert in a temporary folder first, so raw un-processed files never
            # sit in modules/ and nothing is written there until it is complete.
            output_file = Path(tmp) / notebook_file.name
            console.print(f"[dim]⚙️  Running: {jupytext_path} --to ipynb {dev_file.name} --output {output_file}[/dim]")
            result = subprocess.run(
                [jupytext_path, "--to", "ipynb", str(dev_file), "--output", str(output_file)],
                capture_output=True,
                text=True, encoding="utf-8", errors="replace",
                cwd=project_root,
                timeout=timeouts.CONVERT,
            )

            if result.returncode != 0:
                console.print(f"[red]❌ Jupytext failed with return code {result.returncode}[/red]")
                if result.stderr:
                    console.print(f"[red]Error: {result.stderr.strip()}[/red]")
                return False

            if not apply_tier:
                shutil.copyfile(output_file, destination)
            elif not _write_student_notebook(output_file, destination, console, release_tier=tier):
                return False

        validation = validate_notebook_integrity(destination)
        if not validation["valid"]:
            console.print("[red]❌ Generated notebook has integrity issues:[/red]")
            for issue in validation["issues"]:
                console.print(f"[red]  • {issue}[/red]")
            return False

        if validation["warnings"]:
            console.print("[yellow]⚠️  Notebook warnings:[/yellow]")
            for warning in validation["warnings"]:
                console.print(f"[yellow]  • {warning}[/yellow]")

        stats = validation["stats"]
        console.print(
            f"[dim]📊 Generated notebook: {stats.get('total_cells', 0)} cells "
            f"({stats.get('code_cells', 0)} code, {stats.get('markdown_cells', 0)} markdown)[/dim]"
        )
        return True

    except subprocess.TimeoutExpired:
        console.print(f"[red]❌ Jupytext did not finish within {timeouts.CONVERT}s and was stopped.[/red]")
        console.print("[dim]Try again, or raise the limit: TITO_TIMEOUT_CONVERT=600[/dim]")
        return False
    except FileNotFoundError:
        console.print(
            f"[red]❌ Jupytext not found at '{jupytext_path}' and not on PATH.[/red]\n"
            f"[dim]It may still be installed inside your venv ({venv_path}) — "
            f"activate your virtual environment, or run: tito setup[/dim]"
        )
        return False
    except Exception as e:
        console.print(f"[red]❌ Conversion error: {escape(str(e))}[/red]")
        return False


def convert_all_modules(venv_path: Path, console) -> List[str]:
    """Convert all src modules to notebooks."""
    converted = []
    for module_name in discover_modules():
        module_path = Path("src") / module_name
        if convert_py_to_notebook(module_path, venv_path, console):
            converted.append(module_name)
    return converted


def find_source_file_for_export(exported_file: Path) -> str:
    """Map an exported package file back to its source file."""
    rel_path = exported_file.relative_to(Path("tinytorch"))
    module_parts = rel_path.with_suffix("").parts
    if module_parts in SOURCE_MAPPINGS:
        return SOURCE_MAPPINGS[module_parts]
    if len(module_parts) >= 2:
        module_name = module_parts[-1]
        return f"src/XX_{module_name}/XX_{module_name}.py"
    return "src/[unknown]/[unknown].py"


def add_autogenerated_warnings(console, files: Optional[List[Path]] = None) -> None:
    """Inject DO NOT EDIT headers into generated package files.

    ``files`` (paths under tinytorch/) limits this to the files just exported;
    by default every package file is stamped.
    """
    console.print("[yellow]🔧 Adding DO NOT EDIT warnings to all exported files...[/yellow]")
    tinytorch_path = Path("tinytorch")
    if not tinytorch_path.exists():
        return

    files_updated = 0
    for py_file in tinytorch_path.rglob("*.py") if files is None else files:
        if py_file.name == "__init__.py" or not py_file.is_file():
            continue
        # tinytorch/extensions/ and tinytorch/models/ are hand-written and
        # tracked in git, not exported from src/; stamping them "DO NOT EDIT"
        # told contributors the opposite (models/transformer.py pointed at a
        # src/XX_transformer path that never existed).
        parts = py_file.relative_to(tinytorch_path).parts
        if "extensions" in parts or "models" in parts:
            continue
        try:
            content = py_file.read_text(encoding="utf-8")
            if "╔═══════════════════════════════════════════════════════════════════════════════╗" in content:
                continue
            if "AUTOGENERATED! DO NOT EDIT! File to edit:" in content:
                lines = content.split("\n")
                if lines and "AUTOGENERATED! DO NOT EDIT! File to edit:" in lines[0]:
                    lines = lines[1:]
                    if lines and lines[0].strip() == "":
                        lines = lines[1:]
                    content = "\n".join(lines)

            source_file = find_source_file_for_export(py_file)
            warning_header = f"""# ╔═══════════════════════════════════════════════════════════════════════════════╗
# ║                        🚨 CRITICAL WARNING 🚨                                ║
# ║                     AUTOGENERATED! DO NOT EDIT!                              ║
# ║                                                                               ║
# ║  This file is AUTOMATICALLY GENERATED from source modules.                   ║
# ║  ANY CHANGES MADE HERE WILL BE LOST when modules are re-exported!            ║
# ║                                                                               ║
# ║  ✅ TO EDIT: {source_file:<54} ║
# ║  ✅ TO EXPORT: Run 'tito dev export' (src/) or 'tito module complete XX'     ║
# ║                                                                               ║
# ║  🛡️ STUDENT PROTECTION: This file contains optimized implementations.        ║
# ║     Editing it directly may break module functionality and training.         ║
# ║                                                                               ║
# ║  🎓 LEARNING TIP: Work in src/ (developers) or modules/ (learners)           ║
# ║     The tinytorch/ directory is generated code - edit source files instead!  ║
# ╚═══════════════════════════════════════════════════════════════════════════════╝
"""
            lines = content.split("\n")
            insert_index = 0
            if lines and lines[0].startswith("#!"):
                insert_index = 1
            lines.insert(insert_index, warning_header.rstrip())
            py_file.write_text("\n".join(lines), encoding="utf-8")
            files_updated += 1
        except Exception as e:
            console.print(f"[yellow]⚠️  Could not add warning to {py_file}: {escape(str(e))}[/yellow]")

    if files_updated > 0:
        console.print(f"[green]✅ Added auto-generated warnings to {files_updated} files[/green]")


def ensure_writable_target(export_target: str) -> None:
    """Ensure target file is writable before export."""
    if export_target == "unknown":
        return
    target_file = export_file_path(export_target)
    if target_file.exists():
        try:
            target_file.chmod(target_file.stat().st_mode | stat.S_IWUSR)
        except Exception:
            # Best effort; ignore permission errors
            pass
