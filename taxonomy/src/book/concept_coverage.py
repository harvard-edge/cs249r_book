"""Reconcile declared chapter concepts against `taxonomy/taxonomy.yml` and `taxonomy/coverage-ledger.yml`.

Validates `taxonomy/coverage-ledger.yml` against `CoverageLedgerModel` in
`taxonomy/schema/mlsys-taxonomy.linkml.yml`, verifies manuscript evidence quotes and
source hashes against chapter QMD files, and flags stale or orphaned review decisions.
"""
from __future__ import annotations

from collections import Counter
from datetime import date
import json
from pathlib import Path
import re
import unicodedata

from .concept_graph import ConceptGraphError, digest, load_graph
from ..field_graph import load_field, load_taxonomy_yaml
from ..vocabulary.records import CONCEPT_ID_RE
from ..vocabulary.schema import get_class_slots, get_enum_values


LEDGER_KEYS = set(get_class_slots("CoverageLedgerModel"))
DECISION_KEYS = set(get_class_slots("CoverageLedgerDecision"))
EVIDENCE_KEYS = set(get_class_slots("LedgerEvidenceQuote"))
ROLES = set(get_enum_values("ConceptRoleEnum"))
REVIEWER_KINDS = set(get_enum_values("ReviewerKindEnum"))
DISPOSITIONS = set(get_enum_values("LedgerDispositionEnum"))
TARGETED = {"mapped-to", "narrower-than", "broader-than"}


def _hash(value):
    return digest(json.dumps(value, sort_keys=True, ensure_ascii=False))


def _lookup_key(value):
    """Preserve metric operators in suggestions without changing the ledger hash format."""
    return " ".join(re.findall(r"\w+(?:[@^]\w+)*", unicodedata.normalize("NFKC", value).casefold()))


def _normal(value):
    return " ".join(re.findall(r"\w+", unicodedata.normalize("NFKC", value).casefold()))


def decision_hashes(
    chapter,
    label,
    role,
    field_nodes,
    decision,
    *,
    untargeted_field_hash: str | None = None,
):
    """Bind a disposition to its declaration, cited sections, and field targets."""
    declaration = dict(label=label, role=role, claim=chapter["contract"].get("claims", {}).get(label, ""))
    evidence = sorted({(e["section"], digest(chapter["sections"].get(e["section"], ""))) for e in decision.get("evidence", [])})
    source_hash = _hash(dict(declaration=declaration, evidence=evidence))
    targets = decision.get("field_concepts", [])
    if targets:
        content = [{k: field_nodes[t].get(k) for k in ("id", "label", "definition", "aliases", "family", "scope")} for t in sorted(targets) if t in field_nodes]
        return source_hash, _hash(content)
    if untargeted_field_hash is not None:
        return source_hash, untargeted_field_hash
    content = sorted((c["id"], _normal(c["label"]), sorted(map(_normal, c.get("aliases", []))), c.get("definition"), c.get("scope"), c.get("family")) for c in field_nodes.values())
    return source_hash, _hash(content)


def coverage_report(
    root: Path,
    volumes: tuple[str, ...] = (),
    *,
    graph: dict | None = None,
    field: dict | None = None,
) -> dict:
    """Inventory every declaration; suggestions never become review decisions.

    Edits to cited sections, the declaration, or dependent field records reopen
    a decision. IDs match catalog goal IDs; renaming a label or chapter orphans
    its decision and requires explicit rebinding.
    """
    if graph is None:
        graph = load_graph(root)
    if field is None:
        field = load_field(root, graph)
    if field is None:
        raise ConceptGraphError("coverage: field model is required")
    field_nodes = {c["id"]: c for c in field["concepts"]}
    path = root / "taxonomy/coverage-ledger.yml"
    ledger = load_taxonomy_yaml(path) if path.exists() else {"schema_version": 1, "decisions": []}
    if not isinstance(ledger, dict) or ledger.get("schema_version") != 1 or not isinstance(ledger.get("decisions"), list):
        raise ConceptGraphError("coverage: invalid ledger schema")
    if set(ledger) - LEDGER_KEYS:
        raise ConceptGraphError("coverage: unknown ledger keys")
    decisions = {}
    for decision in ledger["decisions"]:
        if not isinstance(decision, dict) or not isinstance(decision.get("inventory_id"), str):
            raise ConceptGraphError("coverage: decision requires inventory_id")
        ident = decision["inventory_id"]
        if set(decision) - DECISION_KEYS:
            raise ConceptGraphError(f"coverage: unknown decision keys {ident}")
        if ident in decisions:
            raise ConceptGraphError(f"coverage: duplicate decision {ident}")
        if decision.get("disposition") not in DISPOSITIONS:
            raise ConceptGraphError(f"coverage: invalid disposition {ident}")
        for name in ("rationale", "reviewer", "source_hash", "field_hash", "chapter", "label", "role"):
            if not isinstance(decision.get(name), str) or not decision[name].strip():
                raise ConceptGraphError(f"coverage: {ident} requires {name}")
        raw_date = decision.get("reviewed_on")
        try:
            reviewed = date.fromisoformat(raw_date) if isinstance(raw_date, str) else raw_date
            if type(reviewed) is not date or reviewed > date.today():
                raise ValueError()
        except (ValueError, TypeError):
            raise ConceptGraphError(f"coverage: {ident} requires a nonfuture ISO reviewed_on") from None
        decision = {**decision, "reviewed_on": reviewed.isoformat()}
        if decision["role"] not in ROLES:
            raise ConceptGraphError(f"coverage: invalid role {ident}")
        if decision.get("reviewer_kind") not in REVIEWER_KINDS:
            raise ConceptGraphError(f"coverage: invalid reviewer_kind {ident}")
        targets = decision.get("field_concepts", [])
        if not isinstance(targets, list) or any(not isinstance(t, str) or not CONCEPT_ID_RE.fullmatch(t) for t in targets) or len(set(targets)) != len(targets):
            raise ConceptGraphError(f"coverage: invalid field targets {ident}")
        if bool(targets) != (decision["disposition"] in TARGETED):
            raise ConceptGraphError(f"coverage: disposition/targets mismatch {ident}")
        evidence = decision.get("evidence")
        if not isinstance(evidence, list) or not evidence:
            raise ConceptGraphError(f"coverage: decision requires manuscript evidence {ident}")
        for item in evidence:
            if not isinstance(item, dict) or set(item) != EVIDENCE_KEYS or any(not isinstance(item.get(k), str) or not item[k].strip() for k in ("section", "quote")):
                raise ConceptGraphError(f"coverage: invalid manuscript evidence {ident}")
        if any(len(re.findall(r"\w+", e["quote"])) < 6 for e in evidence):
            raise ConceptGraphError(f"coverage: manuscript quote too short {ident}")
        if len({(e["section"], e["quote"]) for e in evidence}) != len(evidence):
            raise ConceptGraphError(f"coverage: duplicate evidence {ident}")
        decisions[ident] = decision
    from ..vocabulary.schema import validate_linkml
    validate_linkml({**ledger, "decisions": list(decisions.values())}, "CoverageLedgerModel", root, "coverage")
    aliases = {}
    for concept in field["concepts"]:
        for label in [concept["label"], *concept.get("aliases", [])]:
            aliases.setdefault(_lookup_key(label), set()).add(concept["id"])
    untargeted_field_hash = _hash(
        sorted(
            (
                c["id"],
                _normal(c["label"]),
                sorted(map(_normal, c.get("aliases", []))),
                c.get("definition"),
                c.get("scope"),
                c.get("family"),
            )
            for c in field_nodes.values()
        )
    )
    inventory, seen = [], set()
    for chapter in graph["chapters"].values():
        contract = chapter["contract"]
        for role, key in (("primary", "primary_concepts"), ("secondary", "secondary_concepts")):
            for label in contract.get(key, []):
                ident = chapter["id"] + ":" + digest(label)[:16]
                if ident in seen:
                    raise ConceptGraphError(f"coverage: duplicate declaration {ident}: {label}")
                seen.add(ident)
                source_hash, field_hash = decision_hashes(
                    chapter,
                    label,
                    role,
                    field_nodes,
                    {},
                    untargeted_field_hash=untargeted_field_hash,
                )
                book_ids = {n["id"] for n in graph["nodes"].values() if n["chapter"] == chapter["id"] and n.get("teaches", n.get("concept")) == label}
                passage_suggestions = sorted({link["concept"] for link in field["book_links"] if link["book_concept"] in book_ids})
                item = dict(inventory_id=ident, chapter=chapter["id"], volume=chapter["volume"], label=label, role=role,
                            source=chapter["source"].relative_to(root).as_posix(), source_hash=source_hash, field_hash=field_hash,
                            status="unreviewed", decision=None, stale_reasons=[], suggestions=dict(label_matches=sorted(aliases.get(_lookup_key(label), [])), related_passage_links=passage_suggestions))
                decision = decisions.get(ident)
                if decision:
                    stale = []
                    source_hash, field_hash = decision_hashes(
                        chapter,
                        label,
                        role,
                        field_nodes,
                        decision,
                        untargeted_field_hash=untargeted_field_hash,
                    )
                    item.update(source_hash=source_hash, field_hash=field_hash)
                    if any(decision[k] != item[k] for k in ("chapter", "label", "role")):
                        stale.append("declaration-mismatch")
                    if any(t not in field_nodes for t in decision.get("field_concepts", [])):
                        stale.append("field-target-removed")
                    if decision["source_hash"] != source_hash:
                        stale.append("cited-section-or-declaration-changed")
                    if decision["field_hash"] != field_hash:
                        stale.append("dependent-field-records-changed")
                    for evidence in decision["evidence"]:
                        section = chapter["sections"].get(evidence["section"])
                        if section is None or " ".join(evidence["quote"].split()) not in " ".join(section.split()):
                            stale.append("manuscript-evidence-changed:" + evidence["section"])
                    item.update(status="stale" if stale else "current", decision=decision, stale_reasons=sorted(set(stale)))
                inventory.append(item)
    orphaned = sorted(i for i in set(decisions) - seen if not volumes or i.split("/", 1)[0] in volumes)
    selected = [i for i in inventory if not volumes or i["volume"] in volumes]
    counts = {}
    for volume in sorted({i["volume"] for i in selected}):
        entries = [i for i in selected if i["volume"] == volume]
        counts[volume] = {"declarations": len(entries), "statuses": dict(Counter(i["status"] for i in entries)),
                          "dispositions": dict(Counter(i["decision"]["disposition"] for i in entries if i["status"] == "current")),
                          "dispositions_by_reviewer": {kind: dict(Counter(i["decision"]["disposition"] for i in entries if i["status"] == "current" and i["decision"]["reviewer_kind"] == kind)) for kind in ("human", "ai")},
                          "reviewer_kinds": dict(Counter(i["decision"]["reviewer_kind"] for i in entries if i["status"] == "current")),
                          "unresolved_primary": sum(i["role"] == "primary" and (i["status"] != "current" or i["decision"]["reviewer_kind"] != "human") for i in entries)}
    return dict(schema_version=1, scope="Declared primary and secondary chapter concepts only; manuscript extraction, relation validity, and field completeness are not audited.",
                inventory=selected, by_volume=counts, orphaned_decisions=orphaned,
                gate_passed=bool(selected) and not orphaned and all(i["status"] == "current" and i["decision"]["reviewer_kind"] == "human" for i in selected if i["role"] == "primary"),
                gate_meaning="Gate requirement: every selected primary declaration has a current human disposition against the draft vocabulary, with no orphaned decisions in scope. Secondary declarations are inventoried but not gated. Passing does not certify correctness, teaching depth, or completeness.")


def write_coverage_report(root: Path, volumes: tuple[str, ...] = ()) -> dict:
    """Compute the chapter-concept reconciliation report and write JSON and Markdown summaries to `books/_build/concepts/`."""
    from .curriculum import SCOPE, curriculum_artifacts

    graph = load_graph(root)
    field = load_field(root, graph)
    report = coverage_report(root, volumes, graph=graph, field=field)
    # A scoped audit must never replace the series-wide comparison.
    outputs = {}
    if not volumes and (root / SCOPE).is_file():
        outputs = curriculum_artifacts(root, graph, field, report)
    folder = root / "books/_build/concepts"
    folder.mkdir(parents=True, exist_ok=True)
    for path, payload in outputs.items():
        path.write_bytes(payload)
    suffix = "-" + "-".join(volumes) if volumes else ""
    (folder / f"coverage-audit{suffix}.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    lines = ["# Chapter concept reconciliation", "", report["scope"], "", "| Volume | Declarations | Unreviewed | Stale | Current human | Current AI | Unresolved primary |", "|---|---:|---:|---:|---:|---:|---:|"]
    for volume, values in report["by_volume"].items():
        statuses = values["statuses"]
        lines.append(f"| {volume} | {values['declarations']} | {statuses.get('unreviewed', 0)} | {statuses.get('stale', 0)} | {values['reviewer_kinds'].get('human', 0)} | {values['reviewer_kinds'].get('ai', 0)} | {values['unresolved_primary']} |")
    lines += ["", "Human reconciliation gate: " + ("passed" if report["gate_passed"] else "not passed"), "", report["gate_meaning"], "", "Orphaned decisions: " + (", ".join(report["orphaned_decisions"]) or "none"), "", "Label matches and related-passage links are suggestions only. See the JSON report for every declaration, evidence, and source hash.", ""]
    (folder / f"coverage-audit{suffix}.md").write_text("\n".join(lines), encoding="utf-8")
    return report
