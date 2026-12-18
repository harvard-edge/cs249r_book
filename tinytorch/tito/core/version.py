"""
Find the installed TinyTorch version without importing the ``tinytorch`` package.

Importing ``tinytorch`` runs the student's exported code (its ``__init__``
imports every completed module), so a SyntaxError or an infinite loop there
would break any command that only wanted a version number, including the
`tito system update` that is supposed to repair the install. These helpers
parse pyproject.toml instead.

(``tinytorch/__init__.py`` keeps its own copy of the pyproject parser on
purpose: the package must not depend on the CLI.)
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Tuple


def project_name(pyproject_path: Path) -> Optional[str]:
    """The ``[project].name`` in this pyproject.toml, or None if it is missing, unreadable, or has none."""
    return pyproject_identity(pyproject_path)[1]


def version_from_pyproject(pyproject_path: Path) -> Optional[str]:
    """Return [project].version if this pyproject belongs to tinytorch, else None."""
    project = _project_table(pyproject_path)
    if project is None or project.get("name") != "tinytorch":
        return None
    version = project.get("version")
    return version if isinstance(version, str) and version else None


def pyproject_identity(pyproject_path: Path) -> Tuple[bool, Optional[str]]:
    """``(parsed, name)``: did the file parse as TOML, and its ``[project].name`` if any.

    ``parsed`` is False when the file is missing, unreadable, or not valid TOML
    (an interrupted write, say), so its contents say nothing about whose it is.
    """
    project = _project_table(pyproject_path)
    if project is None:
        return False, None
    name = project.get("name")
    return True, name if isinstance(name, str) and name else None


def toml_parser():
    """tomllib (Python 3.11+) or tomli (Python 3.10, a declared dependency there); None if neither."""
    try:
        import tomllib
    except ModuleNotFoundError:
        try:
            import tomli as tomllib
        except ModuleNotFoundError:
            return None
    return tomllib


def _project_table(pyproject_path: Path) -> Optional[dict]:
    """The parsed ``[project]`` table ({} if the TOML has none), or None if the file can't be parsed.

    A real TOML parser, not a line scan: comments after a table header,
    and a ``name = ...`` line inside a multiline string, must not change
    whose project this is.
    """
    tomllib = toml_parser()
    if tomllib is None:
        return None                        # can't read it: treated as unparsed, never as TinyTorch's
    try:
        document = tomllib.loads(Path(pyproject_path).read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError):
        return None
    project = document.get("project", {})
    return project if isinstance(project, dict) else {}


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
