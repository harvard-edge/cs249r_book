"""Generate an editorial comparison of volume intentions and book evidence.

The report joins current goal decisions, passage links, and teaching examples
by field ID. A literal objective mention remains a separate review lead. This
module never changes a chapter contract, approves a mapping or edits the field.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from .concept_coverage import coverage_report
from .concept_graph import ConceptGraphError
from .curriculum_resources import resources_for_chapter, section_resources
from .field_examples import example_references
from ..field_graph import load_taxonomy_yaml

SCOPE = Path("books/config/taxonomy-scope.yml")
OUTPUT = Path("books/_build/concepts/curriculum.html")
_VIEW = Path(__file__).with_name("curriculum_view")


def _homes(field: dict) -> dict:
    return {
        ident: (area, row)
        for area in field["framework"]["areas"]
        for row in area["rows"]
        for ident in row["concepts"]
    }


def load_plans(root: Path, field: dict, volumes: set[str]) -> dict:
    """Validate the proposed syllabus independently of observed chapter links."""
    raw = load_taxonomy_yaml(root / SCOPE)
    if (
        not isinstance(raw, dict)
        or set(raw) != {"schema_version", "status", "volumes"}
        or raw["schema_version"] != 1
        or raw["status"] != "proposed"
        or not isinstance(raw["volumes"], dict)
        or set(raw["volumes"]) != volumes
    ):
        raise ConceptGraphError(f"{SCOPE}: expected a proposed plan for each volume")
    homes = _homes(field)
    subjects = {
        row["id"] for area in field["framework"]["areas"] for row in area["rows"]
    }
    for vol, plan in raw["volumes"].items():
        if (
            not isinstance(plan, dict)
            or set(plan) != {"question", "subjects", "focus", "support"}
            or not isinstance(plan["question"], str)
            or not plan["question"].strip()
        ):
            raise ConceptGraphError(f"{SCOPE}: invalid {vol} plan")
        for key, allowed in (
            ("subjects", subjects),
            ("focus", homes),
            ("support", homes),
        ):
            items = plan[key]
            if (
                not isinstance(items, list)
                or not items
                or not all(isinstance(i, str) and i in allowed for i in items)
                or len(set(items)) != len(items)
            ):
                raise ConceptGraphError(
                    f"{SCOPE}: unknown, empty or repeated {vol} {key} selection"
                )
        if set(plan["focus"]) & set(plan["support"]):
            raise ConceptGraphError(f"{SCOPE}: overlapping focus and support in {vol}")
        for ident in plan["focus"] + plan["support"]:
            if homes[ident][1]["id"] not in plan["subjects"]:
                raise ConceptGraphError(
                    f"{SCOPE}: {vol} needs scope review for {ident} in {homes[ident][1]['id']}"
                )
    return raw["volumes"]


def _scope(ident: str, home: str, plan: dict) -> str:
    for level in ("focus", "support"):
        if ident in plan[level]:
            return level
    return "context" if home in plan["subjects"] else "open"


def _objectives(chapter: dict):
    """Read bullets in the objectives callout, never the entire manuscript."""
    text = chapter["source"].read_text(encoding="utf-8")
    for block in re.finditer(
        r"^(:{3,}) *\{\.callout-learning-objectives[^}]*\} *\n(.*?)^\1 *$",
        text,
        re.MULTILINE | re.DOTALL,
    ):
        for bullet in re.finditer(r"^- +(.+)$", block[2], re.MULTILINE):
            yield {
                "chapter": chapter["id"],
                "text": bullet[1].strip(),
                "line": text.count("\n", 0, block.start(2) + bullet.start()) + 1,
            }


def _goal(item: dict, authored: dict, nearby: dict) -> dict:
    decision = item["decision"] or {}
    current = item["status"] == "current"
    evidence = decision.get("evidence", [])
    resources = list(authored.get(item["label"], []))
    if current:
        for section in dict.fromkeys(e["section"] for e in evidence):
            resources.extend(nearby.get(section, []))
    return {
        "id": item["inventory_id"],
        "chapter": item["chapter"],
        "label": item["label"],
        "role": item["role"],
        "status": item["status"],
        "stale_reasons": item["stale_reasons"],
        "reviewer": decision.get("reviewer_kind"),
        "relation": decision.get("disposition", "unreviewed"),
        "why": decision.get("rationale", ""),
        "targets": decision.get("field_concepts", []),
        "evidence": [
            dict(**e, anchor=e["section"] if current else "") for e in evidence
        ],
        "resources": resources,
    }


def curriculum_data(root: Path, graph: dict, field: dict, audit: dict) -> dict:
    """Reverse all evidence, retaining distinct chapter and field identities."""
    chapters = graph["chapters"]
    plans = load_plans(root, field, {ch["volume"] for ch in chapters.values()})
    homes = _homes(field)
    objectives = [obj for ch in chapters.values() for obj in _objectives(ch)]
    records = {}
    for concept in field["concepts"]:
        ident, label = concept["id"], concept["label"]
        area, subject = homes[ident]
        match = re.compile(r"(?<!\w)" + re.escape(label) + r"(?!\w)", re.IGNORECASE)
        records[ident] = {
            "id": ident,
            "label": label,
            "definition": concept["definition"],
            "aliases": concept.get("aliases", []),
            "code": subject["code"],
            "subject": subject.get("display_label") or subject["label"],
            "area": area["code"],
            "areaName": area.get("display_label") or area["label"],
            "scope": {
                v: _scope(ident, subject["id"], plan) for v, plan in plans.items()
            },
            "goals": [],
            "passages": [],
            "examples": [],
            "leads": [o for o in objectives if match.search(o["text"])],
        }
    unassigned = []
    resources = {}
    for key, ch in chapters.items():
        resources[key] = (resources_for_chapter(root, ch), section_resources(ch))
        for entry in example_references(ch, include_statement=True):
            for endpoint in (entry["source"], entry["target"]):
                records[endpoint]["examples"].append(entry)
    for item in audit["inventory"]:
        goal = _goal(item, *resources[item["chapter"]])
        if goal["status"] != "current" or not goal["targets"]:
            unassigned.append(goal)
        else:
            for target in goal["targets"]:
                records[target]["goals"].append(goal)
    for p in field["book_links"]:
        records[p["concept"]]["passages"].append(
            {
                "chapter": p["chapter"],
                "node": p["book_concept"],
                "label": p["label"],
                "anchor": p["section"],
                "status": p["status"],
                "depth": p["depth"],
            }
        )
    return {
        "schema_version": 1,
        "version": field["framework"]["version"],
        "plans": plans,
        "chapters": {
            key: {"title": c["title"], "url": c["url"]} for key, c in chapters.items()
        },
        "records": records,
        "unassigned": unassigned,
        "gate": audit["gate_passed"],
    }


def curriculum_artifacts(
    root: Path, graph: dict, field: dict, audit: dict | None = None
) -> dict[Path, bytes]:
    """Build a self-contained private report outside the published book tree."""
    if audit is None:
        audit = coverage_report(root, graph=graph, field=field)
    report = curriculum_data(root, graph, field, audit)
    html = (_VIEW / "index.html").read_text(encoding="utf-8")
    for key, asset in (("__STYLES__", "review.css"), ("__JAVASCRIPT__", "review.js")):
        html = html.replace(key, (_VIEW / asset).read_text(encoding="utf-8"))
    payload = json.dumps(
        report, sort_keys=True, ensure_ascii=False, separators=(",", ":")
    )
    html = html.replace("__PAYLOAD__", payload.replace("<", r"\u003c"))
    return {
        root / OUTPUT: html.encode(),
        root / OUTPUT.with_suffix(".json"): (payload + "\n").encode(),
    }
