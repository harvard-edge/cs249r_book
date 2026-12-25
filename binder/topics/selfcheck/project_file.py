"""``binder.yaml`` and ``books/config/binder/rules/*.yaml`` schema & path guard.

``books/config/binder/binder.yaml`` tells Binder where the book, its bibliography, and its
rules are, and every rule file under ``books/config/binder/rules/`` must be a ``.yaml``
mapping carrying ``schema_version: 1`` and only active schema keys (no dead sections or
ad-hoc ``.txt`` files).

This is part of ``check cli --scope boundary``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterator

import yaml

from binder.cli.core.project_config import (
    DEFAULT_RULES_DIR,
    PROJECT_CONFIG_REL_PATH,
    SUPPORTED_SCHEMA_VERSIONS,
)
from binder.topics.check import Finding

NAME = PROJECT_CONFIG_REL_PATH.as_posix()
_BIBLIOGRAPHY = ("master", "manifest", "inbox")

# Allowed top-level keys (aside from required ``schema_version``) per rule file.
RULE_SCHEMAS: dict[str, frozenset[str]] = {
    "abbreviations.yaml": frozenset({"canonical_expansions"}),
    "bib_terms.yaml": frozenset(
        {
            "corporate_author_tokens",
            "standards_key_prefixes",
            "canonical_publishers",
            "journal_abbrev_patterns",
            "preprint_servers",
            "volumeless_journals",
            "required_fields",
            "forbidden_fields",
            "title_small_words",
        }
    ),
    "concept_terms.yaml": frozenset({"terms", "exempt_principles", "named_works"}),
    "footnote_allowlist.yaml": frozenset({"lowercase_start_ok", "legacy_slug_ok"}),
    "heading_rules.yaml": frozenset(
        {
            "acronyms_and_proper_nouns",
            "compound_names",
            "named_terms",
            "dam_axes",
            "legislation_acronyms",
            "formal_rule_nouns",
            "headline_lowercase_words",
            "skip_headings",
            "skip_callout_titles",
            "skip_titles",
        }
    ),
    "index_allowlist.yaml": frozenset(
        {
            "index_lowercase_ok",
            "index_generic_bare",
            "index_parenthetical_ok",
            "prose_lowercase_ok",
        }
    ),
    "mitpress_terms.yaml": frozenset({"spelling_terms", "case_terms", "exempt_patterns"}),
    "prose_rules.yaml": frozenset(
        {
            "banned_coined_nouns",
            "compound_prefix_closeup",
            "doubled_words_ok",
            "unnamed_case_study_authorities",
            "dataset_provenance",
            "footnote_basic_definitions",
        }
    ),
    "spelling_allowlist.yaml": frozenset({"prose", "tikz"}),
    "terms.yaml": frozenset(
        {"strict_case", "strict_plural_roots", "variant_groups", "heading_preserve_only"}
    ),
    "unit_allowlist.yaml": frozenset({"tokens"}),
}


def faults(root: Path) -> Iterator[tuple[str, Finding]]:
    """Yield what is wrong with ``binder.yaml`` and ``rules/*.yaml``."""
    file = root / PROJECT_CONFIG_REL_PATH
    if not file.is_file():
        if (root / "books" / "config").is_dir():
            yield _fault(1, f"Expected project config at {NAME} was not found.")
        return
    try:
        raw_text = file.read_text(encoding="utf-8")
        document = yaml.compose(raw_text, yaml.SafeLoader)
        settings = yaml.safe_load(raw_text) or {}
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

    rules_rel = (
        settings.get("paths", {}).get("rules_dir", DEFAULT_RULES_DIR.as_posix())
        if isinstance(settings.get("paths"), dict)
        else DEFAULT_RULES_DIR.as_posix()
    )
    if isinstance(rules_rel, str) and not _problem(root, rules_rel):
        yield from _rule_file_faults(root, root / rules_rel.strip())


def _rule_file_faults(root: Path, rules_dir: Path) -> Iterator[tuple[str, Finding]]:
    if not rules_dir.is_dir():
        return
    for item in sorted(rules_dir.iterdir()):
        if not item.is_file() or item.name.startswith("."):
            continue
        rel = item.relative_to(root).as_posix()
        if item.suffix.lower() != ".yaml":
            yield rel, Finding(
                1,
                "BINDER-BOUND-007",
                f"Rule file {rel!r} must use '.yaml' (found {item.suffix!r}).",
                suggestion="Convert plain-text or .yml rule lists to structured .yaml with schema_version: 1.",
            )
            continue
        try:
            raw = item.read_text(encoding="utf-8")
            doc = yaml.compose(raw, yaml.SafeLoader)
            parsed = yaml.safe_load(raw)
        except yaml.YAMLError as exc:
            yield rel, Finding(1, "BINDER-BOUND-007", f"Could not parse {rel}: {exc}")
            continue
        if not isinstance(parsed, dict):
            yield rel, Finding(
                1,
                "BINDER-BOUND-007",
                f"{rel} must be a YAML mapping (got {type(parsed).__name__}).",
            )
            continue
        key_lines = _line_numbers(doc)
        ver = parsed.get("schema_version")
        if ver is None:
            yield rel, Finding(1, "BINDER-BOUND-007", f"{rel} is missing required 'schema_version'.")
        elif type(ver) is not int or ver not in SUPPORTED_SCHEMA_VERSIONS:
            yield rel, Finding(
                key_lines.get("schema_version", 1),
                "BINDER-BOUND-007",
                f"Unsupported or invalid 'schema_version' in {rel}: {ver!r}.",
            )
        allowed_keys = RULE_SCHEMAS.get(item.name)
        if allowed_keys is not None:
            for key in parsed:
                if key != "schema_version" and key not in allowed_keys:
                    yield rel, Finding(
                        key_lines.get(str(key), 1),
                        "BINDER-BOUND-007",
                        f"Unknown or retired key {key!r} in {rel} (allowed: {sorted(allowed_keys)}).",
                    )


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
    except (OSError, RuntimeError):
        return "could not be resolved"
    if not inside:
        return "escapes the repository root"
    return "" if path.exists() else "does not exist on disk"
