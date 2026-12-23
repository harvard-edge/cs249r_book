"""Read the ``*_concepts.yml`` files that say which concepts each chapter owns."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator, Optional

import yaml

from binder.cli.core.qmd import is_generated

_LOADER = getattr(yaml, "CSafeLoader", yaml.SafeLoader)
_OWNED = (("First-order", "primary_concepts"), ("Second-order", "secondary_concepts"))
_MENTIONED = (("Previews", "previews"), ("Touches", "touches"))


@dataclass(frozen=True)
class Mention:
    """A concept that a chapter previews or touches, and the chapter folder that owns it."""

    kind: str  # "previews" or "touches"
    concept: str
    owner: str


@dataclass(frozen=True)
class ConceptMap:
    """One concept map file. ``fields`` is its ``concept_map`` object, if it has one."""

    path: Path
    text: str = field(repr=False)
    data: dict[str, Any] = field(repr=False)
    error: str = ""  # why the file is not valid YAML

    @property
    def chapter(self) -> str:
        """The name of the chapter's folder."""
        return self.path.parent.name

    @property
    def fields(self) -> dict[str, Any]:
        """The ``concept_map`` object, or an empty dict."""
        found = self.data.get("concept_map")
        return found if isinstance(found, dict) else {}

    @property
    def is_contract(self) -> bool:
        """True for schema version 2, in which a map states what its chapter owns."""
        return self.fields.get("schema_version") == 2

    def names(self, key: str) -> list[str]:
        """Return the entries of a list of names, such as ``primary_concepts``."""
        found = self.fields.get(key)
        names = [str(name).strip() for name in found] if isinstance(found, list) else []
        return [name for name in names if name]

    @property
    def owned(self) -> list[str]:
        """The concepts the chapter owns, first-order ones first."""
        return [name for _, key in _OWNED for name in self.names(key)]

    def mentions(self) -> Iterator[Mention]:
        """Yield the previews and touches that name both a concept and its owner."""
        for _, kind in _MENTIONED:
            entries = self.fields.get(kind)
            for entry in entries if isinstance(entries, list) else ():
                if isinstance(entry, dict):
                    concept, owner = (str(entry.get(k) or "").strip() for k in ("concept", "owner"))
                    if concept and owner:
                        yield Mention(kind, concept, owner)

    def line_of(self, name: str) -> int:
        """Return the first line that contains a name, or 1."""
        lines = enumerate(self.text.splitlines(), 1)
        return next((number for number, line in lines if name in line), 1)


def read_concept_map(path: Path) -> ConceptMap:
    """Read one concept map."""
    text = path.read_text(encoding="utf-8")
    try:
        data = yaml.load(text, Loader=_LOADER)
    except yaml.YAMLError as exc:
        return ConceptMap(path, text, {}, error=" ".join(str(exc).split()))
    return ConceptMap(path, text, data if isinstance(data, dict) else {})


def read_concept_maps(volume: Path) -> list[ConceptMap]:
    """Read the concept maps of a volume's chapters, in folder order."""
    paths = sorted(volume.glob("*/*_concepts.y*ml"))
    return [read_concept_map(path) for path in paths if not is_generated(path, volume)]


def chapter_number(folder: str) -> int:
    """Return 4 for ``04_data_engineering``. Folders without a number come last."""
    number = re.match(r"\d+(?=_|$)", folder)
    return int(number[0]) if number else 10_000


def render_volume_map(volume: Path, config: Optional[Path] = None) -> str:
    """Return a Markdown page listing what each chapter of a volume owns and mentions.

    Chapters follow the order of ``config``, the volume's PDF settings, if it exists.
    """
    maps = {found.chapter: found for found in read_concept_maps(volume) if found.is_contract}
    order = _printed_order(config, maps) if config and config.exists() else {}
    for chapter in sorted(maps, key=chapter_number):
        order.setdefault(chapter, "")

    first, second = (sum(len(m.names(key)) for m in maps.values()) for _, key in _OWNED)
    page = [
        f"# Concept map: {volume.name}",
        "",
        f"{len(maps)} chapters own {first} first-order and {second} second-order concepts. "
        "Generated from the chapters' `*_concepts.yml` files by "
        "`./binder/binder info concept-map`; edit those files, not this page.",
        "",
    ]
    current = ""
    for chapter, part in order.items():
        if part and part != current:
            page += [f"## {part}", ""]
            current = part
        page += _render_chapter(maps[chapter])
    return "\n".join(page).rstrip() + "\n"


def _printed_order(config: Path, maps: dict[str, ConceptMap]) -> dict[str, str]:
    """Return {chapter folder: part heading} in the order the volume prints them."""
    order: dict[str, str] = {}
    part = ""
    for line in config.read_text(encoding="utf-8").splitlines():
        if line.strip().startswith("# Part "):
            part = line.strip()[2:]
        elif line.strip().startswith("- "):
            for chapter in maps:
                if f"/{chapter}/" in line:
                    order.setdefault(chapter, part)
    return order


def _render_chapter(found: ConceptMap) -> list[str]:
    """Return the lines about one chapter."""
    lines = [f"### {found.chapter}", ""]
    claims = found.fields.get("claims") or {}
    for label, key in _OWNED:
        if names := found.names(key):
            lines += [f"**{label}**", ""]
            lines += [f"- **{name}**: {claims.get(name, '').strip()}" for name in names]
            lines.append("")
    for label, kind in _MENTIONED:
        by_owner: dict[str, list[str]] = {}
        for mention in found.mentions():
            if mention.kind == kind:
                by_owner.setdefault(mention.owner, []).append(mention.concept)
        if by_owner:
            count = sum(map(len, by_owner.values()))
            owners = sorted(by_owner, key=chapter_number)
            listed = "; ".join(f"{owner}: {', '.join(by_owner[owner])}" for owner in owners)
            lines += [f"*{label}* ({count}): {listed}", ""]
    return lines
