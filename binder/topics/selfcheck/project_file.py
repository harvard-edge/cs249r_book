"""``binder.yaml`` and ``books/config/binder/rules/*.yaml`` schema, type & path guard.

``books/config/binder/binder.yaml`` tells Binder where the book, its bibliography, and its
rules are, and every rule file under ``books/config/binder/rules/`` must be a registered
``.yaml`` mapping carrying ``schema_version: 1``, valid top-level and nested keys, and
the expected container types (no dead sections, string-vs-list typos, or ad-hoc ``.txt`` files).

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

# Allowed top-level keys and their expected container types per registered rule file.
RULE_FIELD_TYPES: dict[str, dict[str, type]] = {
    "abbreviations.yaml": {"canonical_expansions": dict},
    "bib_terms.yaml": {
        "corporate_author_tokens": list,
        "standards_key_prefixes": list,
        "canonical_publishers": list,
        "journal_abbrev_patterns": list,
        "preprint_servers": list,
        "volumeless_journals": list,
        "required_fields": dict,
        "forbidden_fields": list,
        "title_small_words": list,
    },
    "concept_terms.yaml": {
        "terms": dict,
        "exempt_principles": list,
        "named_works": list,
    },
    "footnote_allowlist.yaml": {
        "lowercase_start_ok": dict,
        "legacy_slug_ok": dict,
    },
    "heading_rules.yaml": {
        "acronyms_and_proper_nouns": list,
        "compound_names": list,
        "named_terms": list,
        "dam_axes": list,
        "legislation_acronyms": list,
        "formal_rule_nouns": list,
        "headline_lowercase_words": list,
        "skip_headings": list,
        "skip_callout_titles": list,
        "skip_titles": list,
    },
    "index_allowlist.yaml": {
        "index_lowercase_ok": list,
        "index_generic_bare": list,
        "index_parenthetical_ok": list,
        "prose_lowercase_ok": list,
    },
    "mitpress_terms.yaml": {
        "spelling_terms": list,
        "case_terms": list,
        "exempt_patterns": list,
    },
    "prose_rules.yaml": {
        "banned_coined_nouns": list,
        "compound_prefix_closeup": list,
        "doubled_words_ok": dict,
        "unnamed_case_study_authorities": list,
        "dataset_provenance": dict,
        "footnote_basic_definitions": list,
    },
    "spelling_allowlist.yaml": {
        "prose": list,
        "tikz": list,
    },
    "terms.yaml": {
        "strict_case": list,
        "strict_plural_roots": list,
        "variant_groups": list,
        "heading_preserve_only": list,
    },
    "unit_allowlist.yaml": {
        "tokens": dict,
    },
}

RULE_SCHEMAS: dict[str, frozenset[str]] = {
    fname: frozenset(spec) for fname, spec in RULE_FIELD_TYPES.items()
}

_NESTED_DICT_SCHEMAS: dict[tuple[str, str], dict[str, type]] = {
    ("prose_rules.yaml", "doubled_words_ok"): {
        "source_prose": list,
        "rendered_prose": list,
    },
    ("prose_rules.yaml", "dataset_provenance"): {
        "placeholders": list,
        "empty_answers": list,
        "banned_reassurance_words": list,
        "real_hyphen_exceptions": list,
    },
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
    present = [item for item in sorted(rules_dir.iterdir()) if item.is_file() and not item.name.startswith(".")]
    # If this is a populated book repo (has volumes + rules), ensure core terms.yaml wasn't deleted.
    if len(present) >= 5 and (rules_dir / "terms.yaml").name not in {p.name for p in present}:
        rel_dir = rules_dir.relative_to(root).as_posix()
        yield f"{rel_dir}/terms.yaml", Finding(
            1,
            "BINDER-BOUND-007",
            f"Required technical-terms registry '{rel_dir}/terms.yaml' is missing.",
        )

    for item in present:
        rel = item.relative_to(root).as_posix()
        if item.suffix.lower() != ".yaml":
            yield rel, Finding(
                1,
                "BINDER-BOUND-007",
                f"Rule file {rel!r} must use '.yaml' (found {item.suffix!r}).",
                suggestion="Convert plain-text or .yml rule lists to structured .yaml with schema_version: 1.",
            )
            continue
        if item.name not in RULE_FIELD_TYPES:
            yield rel, Finding(
                1,
                "BINDER-BOUND-007",
                f"Unregistered rule file {rel!r} (registered: {sorted(RULE_FIELD_TYPES)}).",
                suggestion="Register its schema in binder/topics/selfcheck/project_file.py and DEFAULT_RULE_FILES.",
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

        field_types = RULE_FIELD_TYPES[item.name]
        for key, val in parsed.items():
            if key == "schema_version":
                continue
            line_no = key_lines.get(str(key), 1)
            if key not in field_types:
                yield rel, Finding(
                    line_no,
                    "BINDER-BOUND-007",
                    f"Unknown or retired key {key!r} in {rel} (allowed: {sorted(field_types)}).",
                )
                continue
            expected_type = field_types[key]
            if not isinstance(val, expected_type):
                yield rel, Finding(
                    line_no,
                    "BINDER-BOUND-007",
                    f"Key {key!r} in {rel} must be a {expected_type.__name__} (got {type(val).__name__}).",
                )
                continue
            nested_spec = _NESTED_DICT_SCHEMAS.get((item.name, key))
            if nested_spec is not None and isinstance(val, dict):
                for nkey, nval in val.items():
                    nline = key_lines.get(f"{key}.{nkey}", line_no)
                    if nkey not in nested_spec:
                        yield rel, Finding(
                            nline,
                            "BINDER-BOUND-007",
                            f"Unknown nested key '{key}.{nkey}' in {rel} (allowed: {sorted(nested_spec)}).",
                        )
                    elif not isinstance(nval, nested_spec[nkey]):
                        yield rel, Finding(
                            nline,
                            "BINDER-BOUND-007",
                            f"Key '{key}.{nkey}' in {rel} must be a {nested_spec[nkey].__name__} (got {type(nval).__name__}).",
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
