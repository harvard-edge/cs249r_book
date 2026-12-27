"""Load the contract template, which defines the fields of a contract block.

The template is ``books/config/contract-template.yml``: the fields, their order, the form of
each value, and the guidance for writing it. This file only reads it. The reader and writer (``blocks.py``),
the check (``check.py``), and the export (``export.py``) take the fields from here, so a field
added to the template needs no change in them.
"""

from __future__ import annotations

from typing import Any, Mapping

import yaml

from binder.cli.core.project_config import default_repo_root, resolve_manifest_path

CHAPTER, SECTION = "CHAPTER", "SECTION"
TEMPLATE_FILE = "books/config/contract-template.yml"
FORMS = ("question", "sentence", "prose", "list", "parts", "refs")
LISTED = ("list", "parts", "refs")  # forms whose value is a set of entries


def read_template(data: Mapping[str, Any]) -> dict[str, Any]:
    """Return the contract template in the form the reader, writer, and check use.

    ``specs`` maps a block kind to its fields in order, each field to its rules.
    """
    specs: dict[str, dict[str, dict[str, Any]]] = {}
    for kind, key in ((CHAPTER, "chapter"), (SECTION, "section")):
        specs[kind] = {}
        for entry in data[key]["fields"]:
            if entry.get("form") not in FORMS:
                raise ValueError(f"{TEMPLATE_FILE}: {entry.get('name')!r} needs a form in {FORMS}")
            if not entry.get("guide"):
                raise ValueError(f"{TEMPLATE_FILE}: {entry['name']!r} needs a guide")
            specs[kind][entry["name"]] = dict(entry)
    return {
        "specs": specs,
        "question": dict(data["chapter"].get("question") or {}),
        "exempt": tuple(data["section"].get("exempt") or ()),
        "outlined": tuple(data.get("outlined") or ()),
    }


def load_template() -> dict[str, Any]:
    """Read the contract template from the project."""
    path = resolve_manifest_path(default_repo_root(), "contract_template")
    return read_template(yaml.safe_load(path.read_text(encoding="utf-8")))


TEMPLATE = load_template()
SPECS: Mapping[str, Mapping[str, Mapping[str, Any]]] = TEMPLATE["specs"]
FIELDS: Mapping[str, tuple[str, ...]] = {kind: tuple(spec) for kind, spec in SPECS.items()}
OUTLINED: tuple[str, ...] = TEMPLATE["outlined"]


def expected_fields(kind: str, outlined: bool) -> tuple[str, ...]:
    """Return the fields a block of this kind must have, in order, in a volume of this state."""
    skip = "legacy" if outlined else "outlined"
    return tuple(name for name, rules in SPECS[kind].items() if rules.get("when") != skip)


def is_outlined(path: str) -> bool:
    """True if the chapter at this path is in a volume that carries the full outline."""
    return any(part in OUTLINED for part in str(path).split("/"))


OPTIONAL: Mapping[str, frozenset[str]] = {
    kind: frozenset(name for name, rules in spec.items() if rules.get("when"))
    for kind, spec in SPECS.items()
}
LISTS: Mapping[str, frozenset[str]] = {
    kind: frozenset(name for name, rules in spec.items() if rules["form"] in LISTED)
    for kind, spec in SPECS.items()
}
FIXED_SECTIONS: tuple[str, ...] = TEMPLATE["exempt"]
