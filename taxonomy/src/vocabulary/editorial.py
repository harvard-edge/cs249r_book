"""Source-backed editorial corrections, without model quorum requirements.

Existing-record changes preserve exact baselines and evidence. Relationship
removal is explicit; concept lifecycle and release operations are separate decisions.
"""

import re
from copy import deepcopy
from urllib.parse import urlparse

from ..common import ConceptGraphError


def _require(ok, message):
    if not ok:
        raise ConceptGraphError(f"editorial review: {message}")


def _validate_sources(sources: list, ident: str) -> None:
    _require(isinstance(sources, list) and bool(sources), f"cite evidence for {ident}")
    for source in sources:
        _require(
            isinstance(source, dict) and set(source) == {"url", "locator", "supports"},
            "source needs url, locator, supports",
        )
        _require(
            all(isinstance(v, str) and v.strip() for v in source.values()),
            "empty source field",
        )
        parsed = urlparse(source["url"])
        _require(
            parsed.scheme in {"https", "http"} and bool(parsed.netloc),
            "source URL must be absolute",
        )


def _validate_terms(change: dict, record: dict, fields: dict, collection: str) -> None:
    terms = change.get("terms", {})
    _require(isinstance(terms, dict), "term decisions must be a mapping")
    final_aliases = fields.get("aliases", record.get("aliases", []))
    _require(
        isinstance(final_aliases, list)
        and all(isinstance(a, str) and a.strip() for a in final_aliases),
        "entry terms must be nonempty strings",
    )
    _require(len(final_aliases) == len(set(final_aliases)), "duplicate entry term")
    _require(
        set(terms) <= set(final_aliases),
        "term decision must name an active entry term",
    )
    additions = set(final_aliases) - set(record.get("aliases", []))
    _require(additions <= set(terms), "new aliases need an admission decision")
    for term, decision in terms.items():
        _require(
            collection == "concepts"
            and isinstance(decision, dict)
            and {"kind", "rationale"} <= set(decision) <= {"kind", "rationale", "see_also"},
            "term decision needs kind and rationale",
        )
        _require(
            decision["kind"]
            in {
                "synonym",
                "acronym",
                "narrower",
                "broader",
                "implementation",
                "related",
            },
            "unknown entry-term relationship",
        )
        _require(
            isinstance(decision["rationale"], str)
            and len(decision["rationale"].strip()) >= 15,
            "explain term equivalence or difference",
        )
        if "see_also" in decision:
            targets = decision["see_also"]
            _require(
                decision["kind"] == "related"
                and isinstance(targets, list)
                and bool(targets)
                and all(isinstance(t, str) and t.strip() for t in targets)
                and len(set(targets)) == len(targets)
                and change["id"] not in targets,
                "see_also requires distinct alternative concepts for a related term",
            )


def _validate_impact(change: dict, fields: dict, operation: str) -> None:
    if (
        operation in {"add", "retire"}
        or "home" in fields
        or change.get("impact") is not None
    ):
        impact = change.get("impact")
        _require(
            isinstance(impact, dict)
            and set(impact) == {"classification", "assignments", "relationships"},
            "lifecycle changes need classification, assignments, and relationships impact notes",
        )
        _require(
            all(isinstance(v, str) and len(v.strip()) >= 15 for v in impact.values()),
            "explain lifecycle impact",
        )


def _apply_draft_release(doc: dict, review: dict, result: dict) -> None:
    if "release" in review:
        release = review["release"]
        _require(
            isinstance(release, dict) and set(release) == {"from", "to", "rationale"},
            "release needs from, to, rationale",
        )
        _require(release["from"] == doc["version"], "stale release baseline")
        _require(
            isinstance(release["to"], str)
            and re.fullmatch(r"[0-9]+\.[0-9]+(?:\.[0-9]+)?-draft", release["to"]),
            "editorial release must remain explicitly draft",
        )

        def version_key(value):
            parts = tuple(map(int, value.removesuffix("-draft").split(".")))
            return parts + (0,) * (3 - len(parts))

        _require(
            version_key(release["to"]) > version_key(release["from"]),
            "release version must advance",
        )
        _require(
            isinstance(release["rationale"], str)
            and len(release["rationale"].strip()) >= 15,
            "explain the release",
        )
        result["version"] = release["to"]


def _update_reading_guide(doc: dict, change: dict) -> None:
    """Correct reading pointers and explanations without changing path membership."""
    collection, ident = change["collection"], change["id"]
    _require(
        change.get("operation", "update") == "update"
        and not {"terms", "impact"}.intersection(change)
        and change["incident_relationships"] == [],
        "reading guides only accept updates without concept metadata",
    )
    if collection == "subjects":
        matches = [
            row for area in doc["areas"] for row in area["rows"] if row["id"] == ident
        ]
        allowed = {"book_chapters", "definition", "includes", "excludes"}
    elif collection == "gaps":
        matches = [gap for gap in doc["gaps"] if gap["id"] == ident]
        allowed = {"topic", "reason"}
        _require(isinstance(change["fields"], dict) and "reason" in change["fields"],
                 "narrowing a gap requires an updated reason")
    elif collection == "path_steps":
        path_id, _, subject = ident.partition("/")
        matches = [
            step
            for path in doc["guides"]["learning_paths"]
            if path["id"] == path_id
            for step in path["steps"]
            if step["subject"] == subject
        ]
        allowed = {"why"}
    else:
        allowed = {"symptoms_note"}
        matches = [doc["guides"]] if ident == "symptoms_note" else []

    _require(len(matches) == 1, f"unknown or duplicate reading guide target {ident}")
    record = matches[0]
    fields = change["fields"]
    _require(
        isinstance(fields, dict) and bool(fields) and set(fields) <= allowed,
        f"unsupported reading guide correction for {ident}",
    )
    # Bind the exact fields being changed, including both sides of a scope correction.
    _require(
        fields.keys() <= record.keys()
        and change["before"] == {key: record[key] for key in fields},
        f"stale baseline for {ident}",
    )
    for key, value in fields.items():
        _require(value != record[key], f"unchanged {key} on {ident}")
        if key in {"book_chapters", "includes", "excludes"}:
            _require(
                isinstance(value, list)
                and bool(value)
                and all(isinstance(v, str) and v.strip() for v in value)
                and len(value) == len({v.strip() for v in value}),
                f"expected distinct entries for {key} on {ident}",
            )
            if key == "book_chapters":
                _require(
                    all(re.fullmatch(r"v[1-4]/[0-9]{2}", v) for v in value),
                    "expected book chapter references",
                )
        else:
            _require(isinstance(value, str) and bool(value.strip()), f"empty {key} on {ident}")
    record.update(deepcopy(fields))


def apply_review(doc: dict, review: dict) -> dict:
    """Validate and replay a review on a copy; never partially mutate the input."""

    _require(
        str(doc.get("version", "")).endswith("-draft"), "corrections require a draft"
    )
    _require(
        isinstance(review, dict)
        and {"reviewer", "reviewer_kind", "decision", "changes"}
        <= set(review)
        <= {"reviewer", "reviewer_kind", "decision", "changes", "release"},
        "expected reviewer, reviewer_kind, decision, and changes",
    )
    _require(
        isinstance(review["reviewer"], str) and bool(review["reviewer"].strip()),
        "name the reviewer",
    )
    _require(
        review["reviewer_kind"] in {"human", "model"},
        "identify human or model review honestly",
    )
    _require(review["decision"] == "accept", "only accepted reviews can be applied")
    changes = review["changes"]
    _require(
        isinstance(changes, list) and (bool(changes) or "release" in review),
        "changes must be nonempty unless recording a release",
    )
    result = deepcopy(doc)
    seen = set()
    for change in changes:
        required = {
            "collection",
            "id",
            "before",
            "fields",
            "rationale",
            "sources",
            "incident_relationships",
        }
        _require(
            isinstance(change, dict)
            and required <= set(change) <= required | {"operation", "impact", "terms"},
            "unexpected change fields",
        )
        operation = change.get("operation", "update")
        _require(
            operation in {"update", "remove", "add", "retire", "resolve"}, "unsupported operation"
        )
        collection, ident = change["collection"], change["id"]
        reading = {"subjects", "gaps", "path_steps", "guide_notes"}
        _require(
            collection in {"concepts", "relationships", "field_sources"} | reading and isinstance(ident, str),
            "invalid record selector",
        )
        _require((collection, ident) not in seen, f"duplicate change for {ident}")
        seen.add((collection, ident))
        _require(
            isinstance(change["rationale"], str)
            and len(change["rationale"].strip()) >= 15,
            f"explain {ident}",
        )
        _validate_sources(change["sources"], ident)
        if collection == "field_sources":
            # The full graph validator checks the bibliographic schema and URLs.
            # Here we bind each new reading to its cited evidence at admission.
            fields = change["fields"]
            _require(
                operation == "add" and isinstance(fields, dict)
                and set(fields) == {"id", "title", "kind", "scope", "url"}
                and fields["url"] in {ref["url"] for ref in change["sources"]}
                and not any(ref["url"] == fields["url"] for ref in result[collection]),
                "a new reading requires a unique, cited source URL",
            )
        if operation == "resolve":
            # Keep the gap and its disposition in the replayed review. The
            # public gaps list contains only work still awaiting a decision.
            fields = change["fields"]
            _require(
                collection == "gaps" and isinstance(fields, dict)
                and set(fields) == {"resolved_by"} and isinstance(fields["resolved_by"], str)
                and not {"terms", "impact"}.intersection(change)
                and change["incident_relationships"] == [],
                "a resolution must identify one gap and the concept that covers it",
            )
            matches = [gap for gap in result.get("gaps", []) if gap["id"] == ident]
            _require(len(matches) == 1 and matches[0] == change["before"],
                     f"unknown or stale gap {ident}")
            result["gaps"].remove(matches[0])
            continue
        if collection in reading:
            _update_reading_guide(result, change)
            continue
        matches = [r for r in result[collection] if r["id"] == ident]
        if operation == "add":
            _require(
                not matches and change["before"] is None,
                f"addition requires an absent identity {ident}",
            )
            _require(
                ident not in {r["id"] for r in doc.get("retired", [])},
                "retired identities cannot be reused",
            )
            record = {}
        else:
            _require(len(matches) == 1, f"unknown or duplicate identity {ident}")
            record = matches[0]
        _require(
            operation == "add" or record == change["before"],
            f"stale baseline for {ident}",
        )
        fields = change["fields"]
        allowed = (
            {"label", "definition", "aliases", "home", "family", "scope"}
            if collection == "concepts"
            else {"predicate", "conditions", "relation", "kind", "source", "target"}
        )
        if operation == "add":
            _require(
                isinstance(fields, dict) and fields.get("id") == ident,
                "addition needs the complete record and matching id",
            )
        elif operation == "retire":
            _require(
                collection == "concepts"
                and isinstance(fields, dict)
                and set(fields) == {"replaced_by"},
                "retirement needs one active replacement",
            )
            _require(fields["replaced_by"] != ident, "cannot retire to self")
        elif operation == "remove":
            _require(
                collection == "relationships" and fields == {},
                "only relationships can be removed; fields must be empty",
            )
        else:
            _require(
                isinstance(fields, dict)
                and (bool(fields) or bool(change.get("terms")))
                and set(fields) <= allowed,
                f"unsupported correction on {ident}",
            )
            if collection == "relationships" and (
                "relation" in fields or "kind" in fields
            ):
                relation = fields.get("relation", record.get("relation"))
                kinds = {r["id"]: r["kind"] for r in doc.get("relations", [])}
                _require(
                    relation in kinds
                    and fields.get("kind", record.get("kind")) == kinds[relation],
                    "relation and kind must match the controlled vocabulary",
                )
        expected_edges = (
            sorted(
                e["id"]
                for e in doc["relationships"]
                if e["source"] == ident or e["target"] == ident
            )
            if collection == "concepts"
            else []
        )
        _require(
            change["incident_relationships"] == expected_edges,
            f"record every incident relationship for {ident}",
        )
        _validate_terms(change, record, fields, collection)
        _validate_impact(change, fields, operation)
        if operation == "add":
            result[collection].append(deepcopy(fields))
            continue
        if operation == "retire":
            result["concepts"].remove(record)
            result.setdefault("retired", []).append(
                {
                    "id": ident,
                    "replaced_by": fields["replaced_by"],
                    "version": doc["version"],
                    "reason": change["rationale"],
                }
            )
            continue
        if operation == "remove":
            result[collection].remove(record)
            continue
        for key, value in fields.items():
            _require(value != record.get(key), f"no-op field {key} on {ident}")
            if key == "aliases":
                _require(
                    isinstance(value, list) and all(isinstance(a, str) for a in value),
                    "aliases must be strings",
                )
            else:
                _require(
                    isinstance(value, str) and bool(value.strip()),
                    f"empty {key} on {ident}",
                )
            record[key] = deepcopy(value)
    active = {c["id"] for c in result["concepts"]}
    readings = {
        ref for collection in ("concepts", "relationships")
        for record in result[collection] for ref in record.get("references", [])
    }
    # Fail rather than silently retagging relationships or assignments.
    for change in changes:
        for decision in change.get("terms", {}).values():
            _require(set(decision.get("see_also", [])) <= active,
                     "see_also must point to active concepts")
        if change["collection"] == "field_sources":
            _require(change["id"] in readings, "a new reading needs a reference")
        if change.get("operation") == "resolve":
            # The covering concept can be added later in the same review.
            _require(change["fields"]["resolved_by"] in active,
                     "a resolved gap must point to an active concept")
        if change.get("operation") == "retire":
            _require(
                change["fields"]["replaced_by"] in active,
                "retirement replacement must remain active",
            )
            _require(
                not any(
                    change["id"] in (e["source"], e["target"])
                    for e in result["relationships"]
                ),
                "retirement leaves incident relationships; explicitly remove or rewire them",
            )
    _apply_draft_release(doc, review, result)
    return result


def advance_provenance(state: dict, entry: dict) -> None:
    """Keep correction decisions and removed-entry-term history in the replay."""
    if state["pending_campaign_ids"] or state["pending_pre_evaluation_override"]:
        raise ConceptGraphError(
            "editorial review: resolve pending historical campaigns first"
        )
    for change in entry["replayed_patch"]["changes"]:
        if change["collection"] != "concepts":
            continue
        ident = change["id"]
        if change.get("operation") == "retire":
            old = change["before"]
            state.setdefault("retired_concepts", {})[ident] = {
                "former_label": old["label"],
                "former_aliases": old.get("aliases", []),
                "replaced_by": change["fields"]["replaced_by"],
                "reason": change["rationale"],
                "editorial_review": entry["campaign_id"],
                "previous_provenance": state["concepts"].pop(ident, {}),
            }
            state["grandfathered_draft_alias_exceptions"].pop(ident, None)
            continue
        record = state["concepts"].setdefault(ident, {})
        if change.get("operation") == "add":
            record["editorial_admission"] = {
                "campaign_id": entry["campaign_id"],
                "sources": deepcopy(change["sources"]),
                "rationale": change["rationale"],
                "impact": deepcopy(change["impact"]),
            }
        record.setdefault("editorial_reviews", []).append(entry["campaign_id"])
        for term, decision in change.get("terms", {}).items():
            record.setdefault("entry_term_decisions", {})[term] = {
                **deepcopy(decision),
                "sources": deepcopy(change["sources"]),
                "campaign_id": entry["campaign_id"],
            }
        if "aliases" in change["fields"]:
            removed = set((change["before"] or {}).get("aliases", [])) - set(
                change["fields"]["aliases"]
            )
            for alias in sorted(removed):
                record.setdefault("removed_aliases", {})[alias] = change["rationale"]
                record.get("alias_metadata", {}).pop(alias, None)
                record.get("entry_term_decisions", {}).pop(alias, None)
            exception = state["grandfathered_draft_alias_exceptions"].get(ident)
            if exception:
                exception["aliases"] = [
                    a for a in exception["aliases"] if a not in removed
                ]
                if not exception["aliases"]:
                    del state["grandfathered_draft_alias_exceptions"][ident]
