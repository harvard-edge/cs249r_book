"""Resolve book selections against the current field vocabulary.

A chapter can borrow a term through an explicit passage link, and can
illustrate a field relationship by ID. The book owns the teaching question,
local context and evidence. The taxonomy owns the proposition, including its
direction and conditions. Nothing here infers identity from similar wording.
"""

from collections import defaultdict
from collections.abc import Callable, Iterator
from functools import cached_property
from pathlib import Path

from .concept_graph import ConceptGraphError, _required


def example_references(
    chapter: dict, *, include_statement: bool = False
) -> Iterator[dict]:
    """Include statement text only for the report that lacks the relationship table."""
    example = chapter.get("field_example")
    if not example:
        return
    for link in example["links"]:
        entry = {
            "chapter": chapter["id"],
            "question": example["question"],
            "section": link["section"],
            "relationship": link["relationship"],
            "source": link["source"]["id"],
            "target": link["target"]["id"],
        }
        if include_statement:
            entry.update(predicate=link["predicate"], conditions=link["conditions"])
        yield entry


def chapter_examples(
    chapters: dict, available: Callable[[str], bool] | None = None
) -> list[dict]:
    """Index validated teaching examples in chapter order, once per relationship."""
    examples = []
    for chapter in chapters.values():
        for entry in example_references(chapter):
            url = chapter["url"] + "#" + entry["section"]
            if available is not None and not available(url):
                continue
            entry.update(
                volume=chapter["volume"], chapter_title=chapter["title"], url=url
            )
            examples.append(entry)
    return examples


class FieldIndex:
    """One lazy lookup per compilation, including scoped and refresh runs."""

    def __init__(self, root: Path, *, validate_taxonomy: bool = True):
        self.root = root
        self.validate_taxonomy = validate_taxonomy

    @cached_property
    def _bundle(self):
        if self.validate_taxonomy:
            from ..field_graph import load_unified_taxonomy
            bundle = load_unified_taxonomy(self.root)
        else:
            from ..field_graph import load_unified_taxonomy_raw
            bundle = load_unified_taxonomy_raw(self.root)
        if not bundle:
            raise ConceptGraphError(
                "Chapter field references require taxonomy/taxonomy.yml"
            )
        return bundle

    @cached_property
    def terms(self):
        homes = {
            ident: {
                "id": row["id"],
                "code": row["code"],
                "label": row.get("display_label") or row["label"],
            }
            for area in self._bundle["framework"]["areas"]
            for row in area["rows"]
            for ident in row["concepts"]
        }
        return {
            term["id"]: {
                "id": term["id"],
                "label": term["label"],
                "definition": term["definition"],
                "subject": homes[term["id"]],
            }
            for term in self._bundle["field"]["concepts"]
        }

    @cached_property
    def relationships(self):
        return {edge["id"]: edge for edge in self._bundle["field"]["relationships"]}

    @cached_property
    def _passages(self):
        from ..field_graph import load_taxonomy_yaml

        path = self.root / "taxonomy/mlsysbook-alignment.yml"
        if not path.is_file():
            raise ConceptGraphError("A taxonomy label needs a book passage link")
        result = defaultdict(list)
        for link in load_taxonomy_yaml(path)["links"]:
            result[link["book_concept"]].append(link["concept"])
        return result

    def resolve_label(self, node: dict) -> dict:
        """Only an author opting in to the linked preferred label can reuse it."""
        if not isinstance(node, dict) or "label_from" not in node:
            return node
        _required(node, ("id",), "taxonomy label")
        ident = node["id"]
        _required(node, ("label_from",), ident)
        if "label" in node:
            raise ConceptGraphError(
                f"{ident}: use a local label or label_from, never both"
            )
        target = node["label_from"]
        if target not in self._passages.get(ident, []) or target not in self.terms:
            raise ConceptGraphError(
                f"{ident}: label_from needs an active passage link to {target}"
            )
        return {**node, "label": self.terms[target]["label"]}

    def example(self, chapter: dict, raw: dict) -> dict:
        """Bind selected relationships to exact evidence in the current chapter."""
        owner = chapter["id"]
        _required(raw, ("question",), owner)
        links = raw.get("links")
        if (
            set(raw) - {"question", "links", "check"}
            or not isinstance(links, list)
            or not links
        ):
            raise ConceptGraphError(f"{owner}: invalid field_example or missing links")
        resolved = []
        seen = set()
        for link in links:
            keys = ("relationship", "context", "section", "quote")
            _required(link, keys, owner)
            if set(link) != set(keys):
                raise ConceptGraphError(
                    f"{owner}: unexpected field_example link attribute"
                )
            ident = link["relationship"]
            edge = self.relationships.get(ident)
            if not edge or ident in seen:
                raise ConceptGraphError(
                    f"{owner}: unknown or repeated field relationship {ident}"
                )
            seen.add(ident)
            section = chapter["sections"].get(link["section"], "")
            quote = link["quote"].split()
            if len(quote) < 6 or " ".join(quote) not in " ".join(section.split()):
                raise ConceptGraphError(
                    f"{owner}: {ident} needs a supporting quote in {link['section']}"
                )
            resolved.append(
                {
                    "relationship": ident,
                    "source": self.terms[edge["source"]],
                    "target": self.terms[edge["target"]],
                    "predicate": edge["predicate"],
                    "conditions": edge["conditions"],
                    "context": link["context"],
                    "section": link["section"],
                }
            )
        example = {"question": raw["question"], "links": resolved}
        if "check" in raw:
            check = raw["check"]
            _required(check, ("question", "answer"), owner)
            if set(check) != {"question", "answer"}:
                raise ConceptGraphError(f"{owner}: invalid field_example check")
            example["check"] = check
        return example
