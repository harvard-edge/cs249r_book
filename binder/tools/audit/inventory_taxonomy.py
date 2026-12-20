"""Reconcile the current draft with its review history and named evidence.

Usage: python3 binder/tools/audit/inventory_taxonomy.py OUTPUT.json
The inventory is an editorial aid. A recorded change says nothing about
whether an expert has independently checked the rest of that entry.
"""
from collections import defaultdict
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
import sys

import yaml

ROOT = Path(__file__).resolve().parents[3]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))

from binder.cli.core._taxonomy import _ensure_taxonomy_on_path

_ensure_taxonomy_on_path()

from mlsys_taxonomy.evaluation.warrant import WORD, warrant_evidence


def _assignment_review(root, evidence):
    """Recheck only the historical decisions, including deleted or retagged files."""
    path = root / "taxonomy/reviews/boundary-resolution/assignment-decisions.json"
    if not path.exists():
        return []
    by_path = defaultdict(list)
    for cid, records in evidence.items():
        for question in records["user_proxy"]:
            by_path[question].append(cid)
    rows = []
    for decision in json.loads(path.read_bytes())["records"]:
        key = decision["path"]
        file = root / key
        digest = sha256(file.read_bytes()).hexdigest() if file.is_file() else None
        valid = digest and digest == decision["after_sha256"]
        rows.append(dict(path=key, sha256=digest, concepts=sorted(by_path[key]),
                         disposition=decision["decision"] if valid else "requires-scope-review"))
    return rows


def inventory(root):
    base = root / "taxonomy"
    raw = (base / "taxonomy.yml").read_bytes()
    sidecar = (base / "provenance.yml").read_bytes()
    loader = getattr(yaml, "CSafeLoader", yaml.SafeLoader)
    doc = yaml.load(raw, Loader=loader)
    provenance = yaml.load(sidecar, Loader=loader)
    revision = sha256(raw).hexdigest()
    if provenance["taxonomy_sha256"] != revision:
        raise ValueError("Review history belongs to another taxonomy revision")
    links = yaml.load((base / "mlsysbook-alignment.yml").read_bytes(), Loader=loader)["links"]
    evidence = warrant_evidence(root, doc["concepts"], links)
    changes = defaultdict(set)
    for entry in provenance["applied_campaigns"]:
        if entry["mode"] == "editorial-review":
            for change in entry["replayed_patch"]["changes"]:
                changes[change["collection"], change["id"]].add(entry["campaign_id"])

    def history(collection, key):
        campaigns = sorted(changes[collection, key])
        return dict(id=key, editorial_changes=campaigns,
                    semantic_review="targeted-change-only" if campaigns else "not-attested")

    neighbors, incident = defaultdict(set), defaultdict(list)
    relationships = []
    for edge in doc["relationships"]:
        a, b = edge["source"], edge["target"]
        for key, other in ((a, b), (b, a)):
            neighbors[key].add(other)
            incident[key].append(edge["id"])
        relationships.append(history("relationships", edge["id"]))

    terms = defaultdict(set)
    concepts = []
    for concept in doc["concepts"]:
        cid = concept["id"]
        for term in [concept["label"], *concept.get("aliases", [])]:
            terms[" ".join(WORD.findall(term.casefold()))].add(cid)
        decisions = provenance.get("concepts", {}).get(cid, {}).get("entry_term_decisions", {})
        entries = []
        for term in concept.get("aliases", []):
            decision = decisions.get(term)
            equivalent = decision and decision["kind"] in {"synonym", "acronym"}
            entries.append(dict(term=term, decision=decision,
                                equivalence="source-backed" if equivalent else "not-asserted"))
        concepts.append(dict(
            **history("concepts", cid), home=concept["home"], warrant_records=evidence[cid],
            incident_count=len(incident[cid]), relationship_ids=sorted(incident[cid]),
            neighbors=sorted(neighbors[cid]), entry_terms=entries,
            compound_label_candidate=bool(re.search(r"\band\b|/", concept["label"])),
            definition_present=bool(concept["definition"].strip()),
        ))
    assignments = _assignment_review(root, evidence)
    counts = dict(concepts=len(concepts), relationships=len(relationships),
                  entry_terms=sum(len(c["entry_terms"]) for c in concepts),
                  untyped_terms=sum(t["decision"] is None for c in concepts for t in c["entry_terms"]),
                  sparse_concepts=sum(len(c["neighbors"]) < 2 for c in concepts),
                  affected_assignments=len(assignments))
    return dict(
        status="mechanical-inventory-not-semantic-certification", source_sha256=revision,
        provenance_sha256=sha256(sidecar).hexdigest(), counts=counts,
        lexical_collisions=[dict(normalized=k, concepts=sorted(v)) for k, v in sorted(terms.items()) if len(v) > 1],
        concepts=concepts, relationships=relationships, assignment_review=assignments,
        assignment_scope="Historical boundary decisions only. See warrant_records.user_proxy for current tags.",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    report = inventory(ROOT)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(report["counts"], indent=2))
