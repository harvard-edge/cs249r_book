"""``binder.yaml`` names files that exist, inside the repository.

``books/config/binder/binder.yaml`` tells Binder where the book, its bibliography, and its
rules are. Bad::

    paths:
      rules_dir: ../rules             outside the repository
      lycheeignore: /home/me/ignore   works on one computer only

This is part of ``check cli --scope boundary``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterator

import yaml

from binder.cli.core.project_config import (
    PROJECT_CONFIG_REL_PATH,
    SUPPORTED_SCHEMA_VERSIONS,
)
from binder.topics.check import Finding

NAME = PROJECT_CONFIG_REL_PATH.as_posix()
_BIBLIOGRAPHY = ("master", "manifest", "inbox")


def faults(root: Path) -> Iterator[tuple[str, Finding]]:
    """Yield what is wrong with ``binder.yaml``."""
    file = root / PROJECT_CONFIG_REL_PATH
    if not file.is_file():
        if (root / "books" / "config").is_dir():
            yield _fault(1, f"Expected project config at {NAME} was not found.")
        return
    try:
        document = yaml.compose(file.read_text(encoding="utf-8"), yaml.SafeLoader)
        settings = yaml.safe_load(file.read_text(encoding="utf-8")) or {}
    except yaml.YAMLError as exc:
        yield _fault(1, f"Could not parse {NAME}: {exc}")
        return
    if not isinstance(settings, dict):
        message = f"{NAME} must be a YAML mapping (got {type(settings).__name__})."
        yield _fault(1, message)
        return
    lines = _line_numbers(document)

    version = settings.get("schema_version")
    if version is None:
        yield _fault(1, f"{NAME} is missing required 'schema_version'.")
    elif type(version) is not int:  # in Python, True is an int
        message = f"Invalid 'schema_version' in {NAME}: {version!r} is not a whole number."
        yield _fault(lines["schema_version"], message)
    elif version not in SUPPORTED_SCHEMA_VERSIONS:
        message = (
            f"Unsupported 'schema_version' in {NAME}: {version!r} "
            f"(supported: {sorted(SUPPORTED_SCHEMA_VERSIONS)})."
        )
        yield _fault(lines["schema_version"], message)

    declared = {}
    for section in ("paths", "project", "project.bibliography"):
        values = settings
        for key in section.split("."):
            values = values.get(key) if isinstance(values, dict) else None
        if values is None:
            continue
        if not isinstance(values, dict):
            yield _fault(lines[section], f"'{section}' section in {NAME} must be a YAML mapping.")
            continue
        names = {"project": ("books_dir",), "project.bibliography": _BIBLIOGRAPHY}
        for key in names.get(section, values):
            if key in values:
                declared[f"{section}.{key}"] = values[key]
    for key, value in declared.items():
        problem = _problem(root, value)
        if problem:
            message = f"Path '{key}' declared in {NAME} {problem}: {value!r}."
            yield _fault(lines[key], message, f"{key}: {value}")


def _fault(line: int, message: str, context: str = "") -> tuple[str, Finding]:
    return NAME, Finding(line, "BINDER-BOUND-005", message, context)


def _line_numbers(node: yaml.Node | None, prefix: str = "") -> dict[str, int]:
    """Return the line of each key, such as ``project.books_dir``."""
    lines = {}
    if isinstance(node, yaml.MappingNode):
        for key, value in node.value:
            name = f"{prefix}{key.value}"
            lines[name] = key.start_mark.line + 1
            lines |= _line_numbers(value, f"{name}.")
    return lines


def _problem(root: Path, value: object) -> str:
    """Return what is wrong with a path, or "" if nothing is."""
    if not isinstance(value, str) or not value.strip():
        return "is empty or not a string"
    path = root / value.strip()
    if Path(value.strip()).is_absolute():
        return "must be repo-relative, not absolute"
    try:
        inside = path.resolve().is_relative_to(root)
    except (OSError, RuntimeError):  # a link that points to itself
        return "could not be resolved"
    if not inside:
        return "escapes the repository root"
    return "" if path.exists() else "does not exist on disk"
