"""Each chapter's concept map is complete and agrees with the rest of its volume.

A map is a contract. It lists the concepts a chapter owns, states one claim for each, and
names the owner of every concept the chapter only previews or touches:

    concept_map:
      schema_version: 2
      source: 08_training.qmd
      primary_concepts: [Training iron law]
      secondary_concepts: [Gradient checkpointing]
      claims:
        Training iron law: Training time is work divided by effective throughput.
        Gradient checkpointing: Recomputing activations trades time for memory.
      previews:
        - {concept: Quantization, owner: 10_model_compression}

Bad: ``Quantization`` has two owners, or none, or a preview's owner is an earlier chapter.
The chapter's front matter must also name its map (``concepts: training_concepts.yml``).
"""

from __future__ import annotations

import sys
from collections import Counter
from dataclasses import replace
from functools import partial
from pathlib import Path
from typing import Any, Iterator, Mapping, Sequence

from binder.cli.core.concept_maps import (
    ConceptMap,
    chapter_number,
    read_concept_map,
    read_concept_maps,
)
from binder.cli.core.qmd import extract_frontmatter
from binder.topics.check import Check, Finding, Page

_REQUIRED = ("primary_concepts", "secondary_concepts")
_LISTS = (
    "primary_concepts",
    "secondary_concepts",
    "technical_terms",
    "methodologies",
    "formulas",
    "lighthouse_models",
    "applications",
)
_SPLIT = ("concept", "here", "with", "there")
_MOST_FIRST_ORDER = 8

_Problems = Iterator[tuple[int, str]]  # (line, message)


def find_in_volume(
    pages: Sequence[Page], volume: Sequence[Page], *, validate_taxonomy: bool = True
) -> Iterator[tuple[Page, Finding]]:
    """Report problems in the maps of ``pages``, and in maps that have no chapter."""
    chapters = {page.file: page for page in volume}
    folders = {page.file.parent for page in volume}
    wanted = {page.file.parent for page in pages}
    maps = _maps_near(pages[0], wanted)
    named = {}  # the map that each chapter's front matter names
    for page in volume:
        if reference := extract_frontmatter(page.text)[0].get("concepts"):
            named[page.file] = reference
            if page.file.parent in wanted:
                for message in _bad_reference(page, reference):
                    yield page, _finding(1, message)

    contracts = [found for found in maps if found.is_contract]
    owners, names = _owners(contracts), {found.chapter for found in contracts}
    for found in maps:
        if found.path.parent in folders - wanted:
            continue
        shown = _page_of(found, pages[0])
        problems = [*_shape(found), *_source(found, chapters, named)]
        if found.is_contract:
            problems += [*_claims(found), *_mentions(found), *_ownership(found, owners, names)]
        for line, message in problems:
            severity = "warning" if "may be two chapters" in message else "error"
            yield shown, _finding(line, message, severity)

    graphs = [m for m in contracts if {"learner_graph", "explorer_graph"} & m.fields.keys()]
    if graphs and (problem := _graph_problem(pages[0], graphs[0], validate_taxonomy)):
        culprit = next((m for m in graphs if m.chapter in problem), graphs[0])
        yield _page_of(culprit, pages[0]), _finding(1, f"learner_graph: {problem}")


def _finding(line: int, message: str, severity: str = "error") -> Finding:
    """Describe one problem."""
    return Finding(line, "concept_map_wiring", message, severity=severity)


def _maps_near(page: Page, folders: set[Path]) -> list[ConceptMap]:
    """Read the maps of the page's volume, or those beside the pages if they have none."""
    volume = page.root / Path(page.path).parts[0]
    if volume.name.startswith("vol"):
        return read_concept_maps(volume)
    return [read_concept_map(p) for f in sorted(folders) for p in sorted(f.glob("*_concepts.yml"))]


def _page_of(found: ConceptMap, page: Page) -> Page:
    """Return the map as a page, so that findings show its path."""
    return Page(found.path.relative_to(page.root).as_posix(), found.text, found.path)


def _bad_reference(page: Page, reference: Any) -> Iterator[str]:
    """Report a front matter entry that does not name a concept map."""
    if not isinstance(reference, str):
        yield "front matter: concepts must be a file name"
    elif not (page.file.parent / reference).exists():
        yield f"front matter: concepts file does not exist: {reference}"
    elif not reference.endswith("_concepts.yml"):
        yield f"front matter: name the concepts file <chapter>_concepts.yml, not {reference}"


def _shape(found: ConceptMap) -> _Problems:
    """Report missing fields, and fields of the wrong type."""
    if found.error:
        yield 1, f"not valid YAML: {found.error}"
        return
    if "concept_map" not in found.data:
        yield 1, "missing top-level concept_map object"
        return
    if not isinstance(found.data["concept_map"], dict):
        yield found.line_of("concept_map"), "concept_map must be a mapping"
        return
    for key in _REQUIRED:
        if key not in found.fields:
            yield 1, f"concept_map.{key} is required"
    for key in _LISTS:
        if not isinstance(found.fields.get(key, []), list):
            yield found.line_of(f"{key}:"), f"concept_map.{key} must be a list"
        counts = Counter(name.casefold() for name in found.names(key))
        for name in found.names(key):
            if counts.pop(name.casefold(), 0) > 1:
                yield found.line_of(name), f"concept_map.{key} lists {name!r} twice"
    for key in ("keywords", "topics_covered"):
        if not isinstance(found.data.get(key, []), list):
            yield found.line_of(f"{key}:"), f"top-level {key} must be a list"


def _source(found: ConceptMap, chapters: dict[Path, Page], named: dict[Path, Any]) -> _Problems:
    """Report a map and a chapter that do not name each other."""
    if not found.fields:
        return
    folder, name = found.path.parent, found.path.name
    referring = [
        chapter
        for chapter, reference in named.items()
        if isinstance(reference, str) and chapter.parent / reference == found.path
    ]
    source = found.fields.get("source")
    line = found.line_of("source:")
    if not isinstance(source, str) or not source.strip():
        yield line, "concept_map.source must be the file name of the chapter"
    elif not (folder / source).exists():
        yield line, f"concept_map.source does not exist: {source}"
    elif folder / source not in chapters:
        yield line, f"concept_map.source is not a chapter: {source}"
    elif folder / source not in referring:
        reference = named.get(folder / source)
        yield line, f"the front matter of {source} names {reference or 'no map'}, not {name}"
    if not referring:
        yield 1, "no chapter's front matter names this concept map"


def _claims(found: ConceptMap) -> _Problems:
    """Report owned concepts without a claim, and claims about anything else."""
    first, owned = found.names("primary_concepts"), found.owned
    if len(first) > _MOST_FIRST_ORDER:
        yield (
            found.line_of("primary_concepts:"),
            f"{len(first)} first-order concepts (more than {_MOST_FIRST_ORDER}); "
            "the chapter may be two chapters",
        )
    second = {name.casefold() for name in found.names("secondary_concepts")}
    for name in first:
        if name.casefold() in second:
            yield found.line_of(name), f"concept {name!r} is both first-order and second-order"

    if "claims" not in found.fields:
        yield 1, "concept_map.claims is required"
        return
    claims, line = found.fields["claims"], found.line_of("claims:")
    if not isinstance(claims, dict):
        yield line, "concept_map.claims must map each concept to its claim"
        return
    for name in owned:
        if not str(claims.get(name) or "").strip():
            yield found.line_of(name), f"owned concept {name!r} has no claim"
    for name in claims:
        if name not in owned:
            yield found.line_of(str(name)), f"claim for {name!r}, which this chapter does not own"


def _mentions(found: ConceptMap) -> _Problems:
    """Report malformed previews, touches, and splits, and mentions of owned concepts."""
    for kind in ("previews", "touches"):
        entries, line = found.fields.get(kind) or [], found.line_of(f"{kind}:")
        if not isinstance(entries, list):
            yield line, f"concept_map.{kind} must be a list"
        elif not all(_has(entry, ("concept", "owner")) for entry in entries):
            yield line, f"concept_map.{kind} entries need concept and owner"
    for mention in found.mentions():
        if mention.concept in found.owned:
            yield (
                found.line_of(mention.concept),
                f"{mention.kind} lists {mention.concept!r}, which this chapter owns",
            )
    splits = found.fields.get("splits") or []
    if not isinstance(splits, list) or not all(_has(entry, _SPLIT) for entry in splits):
        yield found.line_of("splits:"), f"concept_map.splits entries need {', '.join(_SPLIT)}"


def _has(entry: Any, keys: Sequence[str]) -> bool:
    """Return True for a mapping that has a value for each key."""
    return isinstance(entry, dict) and all(str(entry.get(key) or "").strip() for key in keys)


def _owners(maps: Sequence[ConceptMap]) -> dict[str, str]:
    """Return {concept: chapter folder}. The first chapter to list a concept owns it."""
    owners: dict[str, str] = {}
    for found in maps:
        for name in found.owned:
            owners.setdefault(name.casefold(), found.chapter)
    return owners


def _ownership(found: ConceptMap, owners: dict[str, str], chapters: set[str]) -> _Problems:
    """Report concepts with a second owner, and mentions that name the wrong owner."""
    for name in found.owned:
        owner = owners[name.casefold()]
        if owner != found.chapter:
            yield (
                found.line_of(name),
                f"concept {name!r} is also owned by {owner}; a concept has one owner",
            )
    for mention in found.mentions():
        kind, name, owner = mention.kind, mention.concept, mention.owner
        actual = owners.get(name.casefold())
        if owner not in chapters:
            problem = f"owner {owner!r} is not a chapter folder in this volume"
        elif actual != owner:
            truth = f"its owner is {actual}" if actual else "no chapter owns it"
            problem = f"{name!r} -> {owner}, but {truth}"
        elif kind == "previews" and chapter_number(owner) <= chapter_number(found.chapter):
            problem = f"{name!r} is owned by earlier chapter {owner}; list it under touches"
        else:
            continue
        yield found.line_of(name), f"{kind}: {problem}"


def _graph_problem(page: Page, found: ConceptMap, validate_taxonomy: bool) -> str:
    """Return why the volume's learner graphs do not load, or an empty string."""
    volume, repo = found.path.parent.parent.name, page.root.parent
    folder = str(Path(__file__).resolve().parents[3] / "taxonomy")
    if folder not in sys.path:
        sys.path.insert(0, folder)
    from mlsys_taxonomy.book.concept_graph import ConceptGraphError, load_graph

    try:
        load_graph(repo, (volume,), validate_taxonomy=validate_taxonomy)
    except (ConceptGraphError, OSError, KeyError, TypeError, ValueError) as exc:
        return str(exc) or type(exc).__name__
    return ""


def _with_options(options: Mapping[str, Any]) -> Check:
    """Skip the taxonomy for a commit that changes no concept map: loading it takes seconds."""
    return CHECK if options.get("validate_taxonomy", True) else WITHOUT_TAXONOMY


CHECK = Check(
    group="structure",
    name="concept-maps",
    report_name="concept-maps",
    description="Concept-map YAML files and frontmatter wiring",
    find_in_volume=find_in_volume,
    note="validate concept-map YAML files and frontmatter wiring",
    with_options=_with_options,
)
WITHOUT_TAXONOMY = replace(CHECK, find_in_volume=partial(find_in_volume, validate_taxonomy=False))
