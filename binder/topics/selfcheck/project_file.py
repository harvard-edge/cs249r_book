"""``binder.yaml`` and ``books/config/binder/rules/*.yaml`` schema, type & path guard.

``books/config/binder/binder.yaml`` tells Binder where the book, its bibliography, and its
rules are, and every rule file under ``books/config/binder/rules/`` must be a registered
``.yaml`` mapping carrying ``schema_version: 1``, valid top-level and nested keys, and
the expected container types (no dead sections, string-vs-list typos, or ad-hoc ``.txt`` files).

This is part of ``check cli --scope boundary``.
"""

from __future__ import annotations

from pathlib import Path
import re
from typing import Any, Iterator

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


_REGEX_STRING_LISTS: frozenset[tuple[str, str]] = frozenset(
    {
        ("prose_rules.yaml", "unnamed_case_study_authorities"),
        ("prose_rules.yaml", "footnote_basic_definitions"),
        ("prose_rules.yaml", "dataset_provenance.placeholders"),
        ("prose_rules.yaml", "dataset_provenance.banned_reassurance_words"),
    }
)

_DICT_LIST_SPECS: dict[tuple[str, str], tuple[frozenset[str], frozenset[str], bool]] = {
    # (required_keys, optional_keys, compile_pattern_key)
    ("bib_terms.yaml", "journal_abbrev_patterns"): (
        frozenset({"pattern", "replacement"}),
        frozenset({"note"}),
        True,
    ),
    ("concept_terms.yaml", "named_works"): (
        frozenset({"term"}),
        frozenset({"following_prefix", "line_pattern", "note"}),
        False,
    ),
    ("mitpress_terms.yaml", "spelling_terms"): (
        frozenset({"pattern", "replacement"}),
        frozenset({"note"}),
        True,
    ),
    ("mitpress_terms.yaml", "exempt_patterns"): (
        frozenset({"pattern"}),
        frozenset({"note"}),
        True,
    ),
    ("prose_rules.yaml", "banned_coined_nouns"): (
        frozenset({"pattern", "replacement_hint"}),
        frozenset({"note"}),
        True,
    ),
}


_OPTIONAL_RULE_FIELDS: frozenset[tuple[str, str]] = frozenset(
    {("heading_rules.yaml", "acronyms_and_proper_nouns")}
)

_NON_EMPTY_FIELDS: frozenset[tuple[str, str]] = frozenset(
    {
        ("abbreviations.yaml", "canonical_expansions"),
        ("bib_terms.yaml", "required_fields"),
        ("concept_terms.yaml", "terms"),
        ("heading_rules.yaml", "headline_lowercase_words"),
        ("mitpress_terms.yaml", "spelling_terms"),
        ("prose_rules.yaml", "compound_prefix_closeup"),
        ("spelling_allowlist.yaml", "prose"),
        ("terms.yaml", "strict_case"),
        ("unit_allowlist.yaml", "tokens"),
    }
)


class _UniqueKeySafeLoader(yaml.SafeLoader):
    """YAML SafeLoader that raises ConstructorError on duplicate mapping keys."""


def _construct_unique_mapping(
    loader: _UniqueKeySafeLoader, node: yaml.MappingNode, deep: bool = False
) -> dict[Any, Any]:
    mapping: dict[Any, Any] = {}
    for key_node, value_node in node.value:
        key = loader.construct_object(key_node, deep=deep)
        try:
            is_dup = key in mapping
        except TypeError as exc:
            raise yaml.constructor.ConstructorError(
                "while constructing a mapping",
                node.start_mark,
                f"unhashable YAML key {key!r}",
                key_node.start_mark,
            ) from exc
        if is_dup:
            raise yaml.constructor.ConstructorError(
                "while constructing a mapping",
                node.start_mark,
                f"duplicate YAML key {key!r}",
                key_node.start_mark,
            )
        mapping[key] = loader.construct_object(value_node, deep=deep)
    return mapping


_UniqueKeySafeLoader.add_constructor(
    yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG,
    _construct_unique_mapping,
)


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
        settings = yaml.load(raw_text, Loader=_UniqueKeySafeLoader) or {}
    except yaml.YAMLError as exc:
        mark = getattr(exc, "problem_mark", None)
        line_no = (mark.line + 1) if mark is not None else 1
        yield _fault(line_no, f"Could not parse {NAME}: {exc}")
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
    present = [
        item for item in sorted(rules_dir.iterdir()) if item.is_file() and not item.name.startswith(".")
    ]
    present_names = {p.name for p in present}
    present_registered = present_names & set(RULE_FIELD_TYPES)
    # When a populated rules directory exists (>= 5 registered rule files), flag any
    # registered rule file that was deleted so checks cannot silently fall back to empty defaults.
    if len(present_registered) >= 5:
        rel_dir = rules_dir.relative_to(root).as_posix()
        for req_name in sorted(RULE_FIELD_TYPES):
            if req_name not in present_names:
                yield f"{rel_dir}/{req_name}", Finding(
                    1,
                    "BINDER-BOUND-007",
                    f"Required registered rule file '{rel_dir}/{req_name}' is missing.",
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
            parsed = yaml.load(raw, Loader=_UniqueKeySafeLoader)
        except yaml.YAMLError as exc:
            mark = getattr(exc, "problem_mark", None)
            err_line = (mark.line + 1) if mark is not None else 1
            yield rel, Finding(err_line, "BINDER-BOUND-007", f"Could not parse {rel}: {exc}")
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
        required_top = {
            k for k in field_types if (item.name, k) not in _OPTIONAL_RULE_FIELDS
        }
        missing_top = sorted(required_top - {k for k in parsed if k != "schema_version"})
        if missing_top:
            yield rel, Finding(
                1,
                "BINDER-BOUND-007",
                f"Missing required top-level key(s) {missing_top} in {rel}.",
            )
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
            if (item.name, key) in _NON_EMPTY_FIELDS and len(val) == 0:
                yield rel, Finding(
                    line_no,
                    "BINDER-BOUND-007",
                    f"Core registry key {key!r} in {rel} must not be empty.",
                )
            nested_spec = _NESTED_DICT_SCHEMAS.get((item.name, key))
            if nested_spec is not None and isinstance(val, dict):
                missing_nested = sorted(set(nested_spec) - set(val))
                if missing_nested:
                    yield rel, Finding(
                        line_no,
                        "BINDER-BOUND-007",
                        f"Missing required nested key(s) {missing_nested} under {key!r} in {rel}.",
                    )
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
                    elif isinstance(nval, list):
                        yield from _validate_string_list(
                            rel,
                            nline,
                            f"{key}.{nkey}",
                            nval,
                            is_regex=(item.name, f"{key}.{nkey}") in _REGEX_STRING_LISTS,
                        )
                continue
            yield from _validate_field_elements(rel, item.name, str(key), val, line_no)

        if item.name == "terms.yaml":
            yield from _validate_terms_invariants(rel, parsed, key_lines)


def _validate_string_list(
    rel: str,
    line_no: int,
    field_label: str,
    items: list[Any],
    *,
    is_regex: bool = False,
) -> Iterator[tuple[str, Finding]]:
    for idx, elem in enumerate(items):
        if type(elem) is not str or not elem.strip():
            yield rel, Finding(
                line_no,
                "BINDER-BOUND-007",
                f"Element {idx} of {field_label!r} in {rel} must be a non-empty string (got {elem!r}).",
            )
            continue
        if is_regex:
            try:
                re.compile(elem)
            except re.error as exc:
                yield rel, Finding(
                    line_no,
                    "BINDER-BOUND-007",
                    f"Element {idx} of {field_label!r} in {rel} has invalid regex {elem!r}: {exc}",
                )


def _replacement_template_error(replacement: str, compiled: re.Pattern[str]) -> str | None:
    parser = getattr(re, "_parser", None)
    parse_template = getattr(parser, "parse_template", None)
    if callable(parse_template):
        try:
            parse_template(replacement, compiled)
            return None
        except (re.error, IndexError) as exc:
            return str(exc)
    for m in re.finditer(r"\\(?:(\d+)|g<([^>]*)>)", replacement):
        if m.group(1) is not None:
            gid = int(m.group(1))
            if gid > compiled.groups:
                return f"invalid group reference {gid}"
        else:
            gname = m.group(2) or ""
            if gname.isdigit():
                if int(gname) > compiled.groups:
                    return f"invalid group reference {gname}"
            elif gname not in compiled.groupindex:
                return f"unknown group name {gname!r}"
    return None


def _validate_field_elements(
    rel: str,
    fname: str,
    key: str,
    val: Any,
    line_no: int,
) -> Iterator[tuple[str, Finding]]:
    if isinstance(val, list):
        if (fname, key) in _DICT_LIST_SPECS:
            req_keys, opt_keys, check_re = _DICT_LIST_SPECS[(fname, key)]
            allowed = req_keys | opt_keys
            for idx, entry in enumerate(val):
                if not isinstance(entry, dict):
                    yield rel, Finding(
                        line_no,
                        "BINDER-BOUND-007",
                        f"Entry {idx} of {key!r} in {rel} must be a mapping (got {type(entry).__name__}).",
                    )
                    continue
                missing = req_keys - set(entry)
                extra = set(entry) - allowed
                if missing or extra:
                    yield rel, Finding(
                        line_no,
                        "BINDER-BOUND-007",
                        f"Entry {idx} of {key!r} in {rel} must have keys {sorted(req_keys)} "
                        f"(missing={sorted(missing)}, unknown={sorted(extra)}).",
                    )
                    continue
                for k, v in entry.items():
                    if type(v) is not str or (k != "following_prefix" and not v.strip()):
                        yield rel, Finding(
                            line_no,
                            "BINDER-BOUND-007",
                            f"Field '{key}[{idx}].{k}' in {rel} must be a string (got {v!r}).",
                        )
                if check_re and type(entry.get("pattern")) is str:
                    try:
                        compiled_pat = re.compile(entry["pattern"])
                    except re.error as exc:
                        yield rel, Finding(
                            line_no,
                            "BINDER-BOUND-007",
                            f"Field '{key}[{idx}].pattern' in {rel} has invalid regex {entry['pattern']!r}: {exc}",
                        )
                    else:
                        if type(entry.get("replacement")) is str:
                            repl_err = _replacement_template_error(
                                entry["replacement"], compiled_pat
                            )
                            if repl_err is not None:
                                yield rel, Finding(
                                    line_no,
                                    "BINDER-BOUND-007",
                                    f"Field '{key}[{idx}].replacement' in {rel} has invalid backreference "
                                    f"{entry['replacement']!r} for pattern {entry['pattern']!r}: {repl_err}",
                                )
                if (fname, key) == ("concept_terms.yaml", "named_works"):
                    if "following_prefix" not in entry and "line_pattern" not in entry:
                        yield rel, Finding(
                            line_no,
                            "BINDER-BOUND-007",
                            f"Entry {idx} of 'named_works' in {rel} must define 'following_prefix' or 'line_pattern'.",
                        )
                    elif type(entry.get("line_pattern")) is str:
                        try:
                            re.compile(entry["line_pattern"])
                        except re.error as exc:
                            yield rel, Finding(
                                line_no,
                                "BINDER-BOUND-007",
                                f"Field 'named_works[{idx}].line_pattern' in {rel} has invalid regex: {exc}",
                            )
            return
        if (fname, key) == ("heading_rules.yaml", "compound_names"):
            for idx, pair in enumerate(val):
                if (
                    not isinstance(pair, list)
                    or len(pair) != 2
                    or any(type(p) is not str or not p.strip() for p in pair)
                ):
                    yield rel, Finding(
                        line_no,
                        "BINDER-BOUND-007",
                        f"Entry {idx} of 'compound_names' in {rel} must be a 2-element string list (got {pair!r}).",
                    )
            return
        if (fname, key) == ("terms.yaml", "variant_groups"):
            for idx, grp in enumerate(val):
                if (
                    not isinstance(grp, list)
                    or len(grp) < 2
                    or any(type(p) is not str or not p.strip() for p in grp)
                ):
                    yield rel, Finding(
                        line_no,
                        "BINDER-BOUND-007",
                        f"Entry {idx} of 'variant_groups' in {rel} must be a list of >=2 non-empty strings (got {grp!r}).",
                    )
                    continue
                lowers = {p.lower() for p in grp}
                if len(lowers) != 1 or len(set(grp)) != len(grp):
                    yield rel, Finding(
                        line_no,
                        "BINDER-BOUND-007",
                        f"Entry {idx} of 'variant_groups' in {rel} must contain distinct case variants of the same token (got {grp!r}).",
                    )
            return
        yield from _validate_string_list(
            rel,
            line_no,
            key,
            val,
            is_regex=(fname, key) in _REGEX_STRING_LISTS,
        )
    elif isinstance(val, dict):
        for dkey, dval in val.items():
            if type(dkey) is not str or not dkey.strip():
                yield rel, Finding(
                    line_no,
                    "BINDER-BOUND-007",
                    f"Mapping key {dkey!r} under {key!r} in {rel} must be a non-empty string.",
                )
            if (fname, key) == ("bib_terms.yaml", "required_fields"):
                if not isinstance(dval, list):
                    yield rel, Finding(
                        line_no,
                        "BINDER-BOUND-007",
                        f"Value for '{key}.{dkey}' in {rel} must be a list (got {type(dval).__name__}).",
                    )
                else:
                    yield from _validate_string_list(rel, line_no, f"{key}.{dkey}", dval)
            elif (fname, key) == ("abbreviations.yaml", "canonical_expansions"):
                if type(dval) is str:
                    if not dval.strip():
                        yield rel, Finding(
                            line_no,
                            "BINDER-BOUND-007",
                            f"Value for '{key}.{dkey}' in {rel} must be non-empty.",
                        )
                elif isinstance(dval, list):
                    yield from _validate_string_list(rel, line_no, f"{key}.{dkey}", dval)
                else:
                    yield rel, Finding(
                        line_no,
                        "BINDER-BOUND-007",
                        f"Value for '{key}.{dkey}' in {rel} must be a string or list of strings.",
                    )
            elif type(dval) is not str:
                yield rel, Finding(
                    line_no,
                    "BINDER-BOUND-007",
                    f"Value for '{key}.{dkey}' in {rel} must be a string (got {dval!r}).",
                )


def _validate_terms_invariants(
    rel: str, parsed: dict[str, Any], key_lines: dict[str, int]
) -> Iterator[tuple[str, Finding]]:
    strict = parsed.get("strict_case")
    plural_roots = parsed.get("strict_plural_roots")
    variants = parsed.get("variant_groups")
    if not isinstance(strict, list):
        return
    strict_strs = [s for s in strict if type(s) is str and s.strip()]
    strict_set = set(strict_strs)
    seen_lower: dict[str, str] = {}
    strict_line = key_lines.get("strict_case", 1)
    for s in strict_strs:
        low = s.lower()
        if low in seen_lower:
            yield rel, Finding(
                strict_line,
                "BINDER-BOUND-007",
                f"Duplicate case-insensitive 'strict_case' entries in {rel}: {seen_lower[low]!r} and {s!r} (move multi-form homographs to 'variant_groups').",
            )
        else:
            seen_lower[low] = s
    if isinstance(plural_roots, list):
        pr_line = key_lines.get("strict_plural_roots", 1)
        for root in plural_roots:
            if type(root) is str and root.strip() and root not in strict_set:
                yield rel, Finding(
                    pr_line,
                    "BINDER-BOUND-007",
                    f"'strict_plural_roots' entry {root!r} in {rel} is absent from 'strict_case'.",
                )
    if isinstance(variants, list):
        vg_line = key_lines.get("variant_groups", 1)
        seen_vg: set[str] = set()
        for grp in variants:
            if isinstance(grp, list) and grp and all(type(x) is str and x.strip() for x in grp):
                low = grp[0].lower()
                if low in seen_lower:
                    yield rel, Finding(
                        vg_line,
                        "BINDER-BOUND-007",
                        f"'variant_groups' token {grp!r} in {rel} collides with 'strict_case' entry {seen_lower[low]!r}.",
                    )
                elif low in seen_vg:
                    yield rel, Finding(
                        vg_line,
                        "BINDER-BOUND-007",
                        f"Duplicate 'variant_groups' key {low!r} in {rel}.",
                    )
                seen_vg.add(low)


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
