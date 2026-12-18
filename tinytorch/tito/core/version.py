"""
Find the installed TinyTorch version without importing the ``tinytorch`` package.

Importing ``tinytorch`` runs the student's exported code (its ``__init__``
imports every completed module), so a SyntaxError or an infinite loop there
would break any command that only wanted a version number, including the
`tito system update` that is supposed to repair the install. These helpers
read the version from text instead.

(``tinytorch/__init__.py`` keeps its own copy of the pyproject parser on
purpose: the package must not depend on the CLI.)
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional


def project_name(pyproject_path: Path) -> Optional[str]:
    """The ``[project].name`` in this pyproject.toml, or None if it is missing, unreadable, or has none."""
    return _project_fields(pyproject_path)[0]


def version_from_pyproject(pyproject_path: Path) -> Optional[str]:
    """Return [project].version if this pyproject belongs to tinytorch, else None."""
    name, version = _project_fields(pyproject_path)
    return version if name == "tinytorch" and version else None


def _project_fields(pyproject_path: Path):
    """(name, version) from the [project] table; each None when absent or empty."""
    try:
        content = Path(pyproject_path).read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return None, None
    section, name, version = None, None, None
    for raw in content.splitlines():
        line = raw.strip()
        if line.startswith("["):
            section = line.strip("[]").strip()
            continue
        if section != "project" or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key, value = key.strip(), value.strip().strip('"').strip("'")
        if key == "name":
            name = value
        elif key == "version":
            version = value
    return name or None, version or None


def tinytorch_version(project_root: Path) -> Optional[str]:
    """The TinyTorch version of the install at ``project_root``, or None.

    Order of precedence:
      1. ``project_root/pyproject.toml``, when it belongs to the ``tinytorch``
         project (a repo checkout / editable install -- the file is the source
         of truth and may be ahead of stale install metadata).
      2. ``importlib.metadata.version("tinytorch")`` (an installed wheel, which
         ships no pyproject.toml).
    """
    version = version_from_pyproject(Path(project_root) / "pyproject.toml")
    if version:
        return version
    try:
        from importlib.metadata import PackageNotFoundError, version as dist_version
        try:
            return dist_version("tinytorch")
        except PackageNotFoundError:
            pass
    except ImportError:
        pass
    return None
