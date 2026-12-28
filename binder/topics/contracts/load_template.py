"""Load the contract template, which defines the fields of a contract block.

The template is ``books/config/contract-template.yml``: the fields, their order, the form of
each value, and the guidance for writing it. This file only reads it. The other files here take
the fields from this one, so a field added to the template needs no change in the code.
"""

from __future__ import annotations

from typing import Any, Mapping

import yaml

from binder.cli.core.project_config import default_repo_root, resolve_manifest_path

CHAPTER, SECTION = "CHAPTER", "SECTION"  # the two kinds of block
FORMS = ("question", "sentence", "prose", "list", "parts", "refs")
LISTED = ("list", "parts", "refs")  # the forms whose value is a set of entries

Rules = Mapping[str, Any]  # what the template says about one field


def load_template() -> dict[str, Any]:
    """Return the contract template as it is written."""
    path = resolve_manifest_path(default_repo_root(), "contract_template")
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def read_fields(template: Mapping[str, Any]) -> dict[str, dict[str, Rules]]:
    """Return each kind of block with its fields in order, and each field with its rules."""
    fields: dict[str, dict[str, Rules]] = {}
    for kind in (CHAPTER, SECTION):
        fields[kind] = {}
        for rules in template[kind.lower()]["fields"]:
            name = rules["name"]
            if rules.get("form") not in FORMS:
                raise ValueError(f"contract template: {name!r} needs a form, one of {', '.join(FORMS)}")
            for key in ("guide", "example"):
                if not rules.get(key):
                    raise ValueError(f"contract template: {name!r} needs a value for {key!r}")
            fields[kind][name] = rules
    return fields


_TEMPLATE = load_template()
FIELDS = read_fields(_TEMPLATE)
FIXED_SECTIONS: tuple[str, ...] = tuple(_TEMPLATE["section"]["exempt"])  # these take no block


def is_listed(kind: str, name: str) -> bool:
    """True if this field of this kind of block holds a set of entries."""
    return FIELDS[kind].get(name, {}).get("form") in LISTED
