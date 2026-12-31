"""
Module definitions for TinyTorch CLI.

The curriculum's 20 modules are fixed (curriculum_mapping); get_module_mapping()
is the part of it whose folder is in src/ now. A missing folder is reported by
name (missing_module_sources), never silently skipped.
"""

from rich.markup import escape
import itertools
import shutil
from dataclasses import dataclass
from datetime import datetime
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional, Tuple


@dataclass
class ModuleMetadata:
    """Metadata extracted from module.yaml file."""
    title: str
    subtitle: str
    description: str


# Required fields in module.yaml
REQUIRED_METADATA_FIELDS = {'title', 'subtitle', 'description'}


def _find_project_root() -> Path:
    """Find the TinyTorch project root directory."""
    # Start from this file's location and walk up
    current = Path(__file__).resolve().parent
    while current != current.parent:
        if (current / 'pyproject.toml').exists() and (current / 'src').exists():
            return current
        current = current.parent
    # Fallback to cwd
    return Path.cwd()


@lru_cache(maxsize=1)
def _discover_modules() -> Dict[str, str]:
    """The curriculum modules whose folder is in src/ now: {"01": "01_tensor", ...}.

    Only the curriculum's own folder names count, so a copy such as
    src/02_activations_backup can never stand in for module 02.
    """
    src_dir = _find_project_root() / 'src'
    return {num: name for num, name in curriculum_mapping().items() if (src_dir / name).is_dir()}


def student_notebook_path(project_root: Path, module_name: str) -> Path:
    """A student's notebook for a module folder: modules/01_tensor/tensor.ipynb."""
    short_name = module_name.split("_", 1)[-1]
    return Path(project_root) / "modules" / module_name / f"{short_name}.ipynb"


def announce_backup(project_root: Path, backup: Path, console) -> None:
    """Tell the student where their previous notebook went."""
    rel = backup.relative_to(project_root).as_posix()
    console.print(f"[dim]💾 Your previous notebook is kept as {rel}[/dim]")


def back_up_student_notebook(project_root: Path, module_name: str, console,
                             unchanged: str = "nothing was changed",
                             announce: bool = True) -> Tuple[bool, Optional[Path]]:
    """Copy the student's notebook aside before a command rebuilds it.

    Returns (ok, backup): (True, the copy), (True, None) when there is no
    notebook to keep, or (False, None) when the copy failed, after saying so;
    ``unchanged`` finishes that message with what the caller left untouched.
    With announce=False the caller says where the copy is (announce_backup),
    if it keeps it.

    Every command that recreates a notebook from src/ calls this first, so the
    student's work is never lost silently. The copy (tensor.ipynb.backup-<time>)
    sits next to the notebook; it doesn't end in .ipynb, so nothing that looks
    for the module's notebook picks it up. The name is claimed with an
    exclusive create, so two backups in the same second (even from two tito
    processes) get -2, -3, ... instead of one overwriting the other.
    """
    notebook = student_notebook_path(project_root, module_name)
    if not notebook.exists():
        return True, None
    stem = f"{notebook.name}.backup-{datetime.now():%Y%m%d-%H%M%S}"
    backup = None
    try:
        for n in itertools.count(1):
            candidate = notebook.with_name(stem if n == 1 else f"{stem}-{n}")
            try:
                with open(candidate, "xb"):
                    pass
            except FileExistsError:
                continue
            backup = candidate
            break
        shutil.copyfile(notebook, backup)
        shutil.copystat(notebook, backup)
    except OSError as e:
        console.print(f"[red]❌ Could not back up {notebook.name} ({escape(str(e))}); {unchanged}.[/red]")
        if backup is not None:
            try:
                backup.unlink(missing_ok=True)  # our own empty or partial copy
            except OSError:
                rel = backup.relative_to(project_root).as_posix()
                console.print(f"[yellow]⚠️  An incomplete copy was left at {rel}; you can delete it.[/yellow]")
        return False, None
    if announce:
        announce_backup(project_root, backup, console)
    return True, backup


def curriculum_mapping() -> Dict[str, str]:
    """The curriculum's 20 modules, {"01": "01_tensor", ..., "20": "20_capstone"}.

    Fixed by the exporter's SOURCE_MAPPINGS, not read from src/: a progress
    record, a prerequisite check or a reset must not change meaning because a
    src/ folder is missing. get_module_mapping() is what is on disk now.
    """
    from ..commands.export_utils import SOURCE_MAPPINGS  # lazy: avoid an import cycle
    names = sorted({Path(source).parent.name for source in SOURCE_MAPPINGS.values()})
    return {name.split("_", 1)[0]: name for name in names}


def restore_sources_hint(missing) -> str:
    """The git command that brings back only these folders (not the student's other edits in src/)."""
    return "git checkout -- " + " ".join(f"src/{name}" for name in missing)


def missing_module_sources(project_root: Path) -> List[str]:
    """The curriculum modules whose src/ folder is gone from a checkout ("02_activations", ...).

    Empty when there is no src/ at all: that is not a checkout (an installed
    wheel), and the commands report it as such.
    """
    src = Path(project_root) / "src"
    if not src.is_dir():
        return []
    return [name for name in curriculum_mapping().values() if not (src / name).is_dir()]


def get_module_mapping() -> Dict[str, str]:
    """Get the module number to folder name mapping (auto-discovered)."""
    return _discover_modules().copy()


def get_module_name(module_input: str) -> Optional[str]:
    """Get the folder name for a module number or return None if not found."""
    normalized = normalize_module_number(module_input)
    return _discover_modules().get(normalized)


def get_module_display_name(module_input: str) -> str:
    """
    Get a human-readable display name from module folder name.
    E.g., "15_quantization" -> "Quantization"
    """
    folder = get_module_name(module_input)
    if folder and "_" in folder:
        return folder.split("_", 1)[1].replace("_", " ").title()
    return "Unknown"


def get_next_module(current_module: str) -> Optional[Tuple[str, str, str]]:
    """
    Get the next module after the current one.

    Returns: (module_number, folder_name, display_name) or None if no next module.
    """
    mapping = _discover_modules()
    normalized = normalize_module_number(current_module)

    try:
        current_num = int(normalized)
        next_num = f"{current_num + 1:02d}"
        if next_num in mapping:
            folder = mapping[next_num]
            display = get_module_display_name(next_num)
            return (next_num, folder, display)
    except ValueError:
        pass
    return None


def normalize_module_number(module_input: str) -> str:
    """
    Normalize module input to 2-digit format.

    Examples:
        "1" -> "01"
        "15" -> "15"
        "15_quantization" -> "15"
    """
    # If it's a pure number
    if module_input.isdigit():
        return f"{int(module_input):02d}"
    # If it's a folder name like "15_quantization", extract the number
    if "_" in module_input:
        prefix = module_input.split("_")[0]
        if prefix.isdigit():
            return f"{int(prefix):02d}"
    return module_input


def get_total_modules() -> int:
    """Get the total number of discovered modules."""
    return len(_discover_modules())


def module_exists(module_input: str) -> bool:
    """Check if a module exists."""
    return get_module_name(module_input) is not None


def _parse_yaml_file(content: str) -> Dict[str, str]:
    """
    Parse simple YAML content (key: value format).

    This is a lightweight parser that handles the simple module.yaml format
    without requiring the pyyaml dependency.

    Args:
        content: YAML file content

    Returns:
        Dictionary of parsed key-value pairs
    """
    data = {}
    for line in content.strip().split('\n'):
        line = line.strip()
        if not line or line.startswith('#'):
            continue
        if ':' in line:
            key, value = line.split(':', 1)
            data[key.strip()] = value.strip()
    return data


def _validate_module_yaml(data: Dict[str, str], yaml_path: Path) -> Optional[str]:
    """
    Validate module.yaml content has all required fields.

    Args:
        data: Parsed YAML data
        yaml_path: Path to the YAML file (for error messages)

    Returns:
        Error message string if invalid, None if valid
    """
    missing = REQUIRED_METADATA_FIELDS - set(data.keys())
    if missing:
        return f"module.yaml missing required fields: {', '.join(sorted(missing))} in {yaml_path}"

    # Check for empty values
    for field in REQUIRED_METADATA_FIELDS:
        if not data[field]:
            return f"module.yaml has empty '{field}' field in {yaml_path}"

    return None


def get_module_metadata(module_input: str) -> Optional[ModuleMetadata]:
    """
    Get metadata for a module from its module.yaml file.

    Args:
        module_input: Module number ("01") or folder name ("01_tensor")

    Returns:
        ModuleMetadata or None if not found/parseable
    """
    folder = get_module_name(module_input)
    if not folder:
        return None

    project_root = _find_project_root()
    yaml_file = project_root / 'src' / folder / 'module.yaml'

    if not yaml_file.exists():
        return None

    try:
        content = yaml_file.read_text(encoding='utf-8')
        data = _parse_yaml_file(content)

        # Validate
        error = _validate_module_yaml(data, yaml_file)
        if error:
            # Log warning but don't crash
            import sys
            print(f"Warning: {error}", file=sys.stderr)
            return None

        return ModuleMetadata(
            title=data['title'],
            subtitle=data['subtitle'],
            description=data['description']
        )
    except Exception as e:
        import sys
        print(f"Warning: Failed to parse {yaml_file}: {e}", file=sys.stderr)
        return None


@lru_cache(maxsize=1)
def get_all_module_metadata() -> Dict[str, ModuleMetadata]:
    """
    Get metadata for all modules.

    Returns: {"01": ModuleMetadata(...), "02": ModuleMetadata(...), ...}
    Cached for performance.
    """
    mapping = _discover_modules()
    result = {}

    for num in mapping:
        metadata = get_module_metadata(num)
        if metadata:
            result[num] = metadata

    return result


def clear_cache():
    """Clear all module caches (useful after adding new modules)."""
    _discover_modules.cache_clear()
    get_all_module_metadata.cache_clear()
