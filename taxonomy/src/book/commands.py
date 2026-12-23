"""CLI entrypoint for `./taxonomy/taxonomy` (`build`, `check`, `refresh`, `audit`, `coverage`, `agreement`).

Compiles and validates the ML Systems Taxonomy (`taxonomy/taxonomy.yml`) and
chapter concept maps against the LinkML metamodel (`taxonomy/schema/mlsys-taxonomy.linkml.yml`).
"""

import argparse
from hashlib import sha256
import json as _json
import re
import subprocess
import yaml
from pathlib import Path

from .concept_graph import ConceptGraphError, build, refresh

_QMD_CHAPTER_RE = re.compile(r"^books/vol[1-4]/.+\.qmd$")
_CONCEPT_YML_RE = re.compile(r"^books/vol[1-4]/.+_concepts\.ya?ml$")
_FULL_RELEASE_TRIGGERS = (
    "taxonomy/schema/",
    "taxonomy/src/vocabulary/",
    "taxonomy/src/evaluation/warrant.py",
)
_YAML_LOADER = getattr(yaml, "CSafeLoader", yaml.SafeLoader)


def _has_staged_taxonomy_deletions(root: Path) -> bool:
    """Return True if git index stages deletion of any vol1-4 QMD or concept map.

    Fail-safe when *root* is not a git repository or git is unavailable.
    """
    if not (root / ".git").exists():
        return False
    try:
        proc = subprocess.run(
            ["git", "diff", "--cached", "--diff-filter=D", "--name-only", "-z"],
            cwd=root,
            capture_output=True,
            timeout=5,
        )
    except (OSError, subprocess.SubprocessError):
        return False
    if proc.returncode != 0 or not proc.stdout:
        return False
    for entry in proc.stdout.decode("utf-8", errors="surrogateescape").split("\0"):
        if not entry:
            continue
        if _QMD_CHAPTER_RE.fullmatch(entry) or _CONCEPT_YML_RE.fullmatch(entry):
            return True
    return False


def _validate_release_document_fast(root: Path, framework: dict, field: dict) -> None:
    """Construct and LinkML-validate ``TaxonomyReleaseDocument`` without slow corpus/export passes.

    Uses checklist + ``book_links`` counts (the schema's portable ``ReleaseWarrant`` shape)
    and skips Turtle/GraphML/CSV/HTML rendering so LinkML validation stays under ~0.3s.
    """
    from ..field_graph import load_taxonomy_yaml
    from ..vocabulary.exports import (
        AUTHOR,
        LICENSE,
        NAME,
        PAGE_URL,
        SITE_DIR,
        YEAR,
        _outline,
    )
    from ..vocabulary.schema import validate_linkml

    taxonomy_yml = root / SITE_DIR / "taxonomy.yml"
    if not taxonomy_yml.is_file():
        return

    warrant = {c["id"]: {"literary": 0, "organizational": 0} for c in field["concepts"]}
    cov_dir = root / "taxonomy/coverage"
    if cov_dir.is_dir():
        for path in sorted(cov_dir.glob("*.yml")):
            record = load_taxonomy_yaml(path)
            bucket = (
                "organizational"
                if str(record.get("id", "")).startswith("mlsysbook-")
                else "literary"
            )
            for topic in record.get("topics", []):
                if topic.get("status") == "covered":
                    for cid in set(topic.get("concepts", [])):
                        if cid in warrant:
                            warrant[cid][bucket] += 1
    for link in field.get("book_links", []):
        cid = link.get("concept")
        if cid in warrant:
            warrant[cid]["organizational"] += 1

    outline = _outline(framework, field)
    home = {}
    for g in outline["groups"]:
        for a in g["areas"]:
            for s in a["subjects"]:
                for cid in s["concepts"]:
                    home[cid] = (g, a, s)
    code_of = {
        s["id"]: s["code"]
        for g in outline["groups"]
        for a in g["areas"]
        for s in a["subjects"]
    }
    passages: dict[str, list[dict[str, str]]] = {}
    for link in field.get("book_links", []):
        passages.setdefault(link["concept"], []).append(
            {
                "volume": link.get("volume", ""),
                "chapter": link.get("chapter_title", ""),
                "url": link.get("url", ""),
            }
        )
    digest = sha256(taxonomy_yml.read_bytes()).hexdigest()
    revision = f"urn:sha256:{digest}"
    version = framework["version"]
    citation = f"{AUTHOR}. {NAME}, version {version}. Machine Learning Systems, {YEAR}. {revision} {PAGE_URL}"
    status_val = str(framework.get("status", ""))
    is_draft = status_val == "editorial-draft" or str(version).endswith("-draft")
    is_rc = not is_draft and (status_val == "release-candidate" or "-rc" in str(version))
    if is_draft:
        base_note = "Editorial draft for expert review; not a claim of completeness or consensus."
    elif is_rc:
        base_note = "Release candidate under external governance review; not yet a normative release."
    else:
        base_note = "Externally governed normative release of the ML Systems Taxonomy."

    provenance_path = root / "taxonomy/provenance.yml"
    term_records = (
        load_taxonomy_yaml(provenance_path).get("concepts", {})
        if provenance_path.exists()
        else {}
    )
    family_readings = {f["id"]: f["references"] for f in field.get("families", [])}

    def reviewed_terms(concept: dict) -> list[dict]:
        decisions = term_records.get(concept["id"], {}).get("entry_term_decisions", {})
        return [
            {
                "term": term,
                **{k: decisions[term][k] for k in ("kind", "rationale", "see_also") if k in decisions[term]},
            }
            for term in concept.get("aliases", [])
            if term in decisions
        ]

    def reading_fields(concept: dict) -> dict:
        inherited = family_readings.get(concept.get("family"), [])
        scope = "concept" if "references" in concept else "family"
        return {
            "references": concept.get("references", inherited),
            "reading_scope": concept.get("reading_scope", scope),
        }

    document = {
        "name": NAME,
        "version": version,
        "status": framework["status"],
        "url": PAGE_URL,
        "license": LICENSE,
        "citation": citation,
        "content_revision": revision,
        "note": f"{base_note} Source YAML SHA-256: {digest}.",
        "tagging_rules": framework.get("tagging_rules", []),
        "placement_examples": framework.get("placement_examples", []),
        "groups": outline["groups"],
        "readings": field.get("sources", []),
        "concepts": [
            {
                "id": c["id"],
                "label": c["label"],
                "aliases": c.get("aliases", []),
                "definition": c["definition"],
                "reviewed_terms": reviewed_terms(c),
                **reading_fields(c),
                "background": c.get("scope") == "background",
                "home": home[c["id"]][2]["code"] if c["id"] in home else "",
                "home_id": home[c["id"]][2]["id"] if c["id"] in home else "",
                **({"added_in": c["added_in"]} if c.get("added_in") else {}),
                "warrant": warrant[c["id"]],
                "book_passages": passages.get(c["id"], []),
            }
            for c in field["concepts"]
        ],
        "gaps": [
            {
                "id": g["id"],
                "topic": g.get("topic", ""),
                "subject": code_of.get(g.get("subject_row"), ""),
                "status": g.get("status", ""),
                "reason": g["reason"],
            }
            for g in framework.get("gaps", [])
        ],
        "relations": field.get("relations", []),
        "relationships": [
            {
                "source": r["source"],
                "relation": r.get("relation", ""),
                "target": r["target"],
                "statement": r.get("predicate", ""),
                "conditions": r.get("conditions", ""),
            }
            for r in field.get("relationships", [])
        ],
        "retired": field.get("retired", []),
        "guides": framework.get("guides", {"roles": [], "symptoms": [], "learning_paths": []}),
    }
    validate_linkml(document, "TaxonomyReleaseDocument", root, "taxonomy release")


def _normalize_rel_paths(root: Path, files: list[str]) -> list[str] | None:
    """Normalize *files* to repo-relative POSIX strings, or return None if any escapes *root*."""
    resolved_root = root.resolve()
    rels: list[str] = []
    for raw in files:
        p = Path(raw)
        if not p.is_absolute():
            p = (resolved_root / p).resolve()
        else:
            p = p.resolve()
        try:
            rels.append(p.relative_to(resolved_root).as_posix())
        except ValueError:
            return None
    return rels


def _check_qmd_files_fast(root: Path, rel_paths: list[str]) -> tuple[int, int]:
    """Validate chapter-local taxonomy invariants for QMD-only edits.

    Checks all four invariants a chapter `.qmd`-only edit can violate:
      1. Duplicate section anchors in modified `.qmd` files.
      2. Sibling `*_concepts.yml` `learner_graph` concept section anchors and
         relationship evidence section/quote matches.
      3. Sibling `*_concepts.yml` `learner_graph.field_example` section/quote matches.
      4. `taxonomy/coverage-ledger.yml` manuscript evidence section/quote matches.
    """
    from .concept_graph import _required, sections

    unique_rels = sorted(set(rel_paths))
    chapter_sections_by_id: dict[str, dict[str, str]] = {}
    books_root = (root / "books").resolve()

    for rel in unique_rels:
        qmd_path = root / rel
        text = qmd_path.read_text(encoding="utf-8")
        indexed = sections(text)

        for concept_yml in sorted(qmd_path.parent.glob("*_concepts.yml")):
            raw_map = yaml.load(concept_yml.read_text(encoding="utf-8"), Loader=_YAML_LOADER)
            contract = raw_map.get("concept_map") if isinstance(raw_map, dict) else None
            if not isinstance(contract, dict) or contract.get("source") != qmd_path.name:
                continue

            try:
                rel_parts = concept_yml.resolve().relative_to(books_root).parts
            except ValueError:
                continue
            if len(rel_parts) != 3 or not re.fullmatch(r"vol[1-4]", rel_parts[0]):
                continue
            chapter_id = f"{rel_parts[0]}/{rel_parts[1]}"
            chapter_sections_by_id[chapter_id] = indexed

            graph = contract.get("learner_graph")
            if graph is None:
                continue
            if not isinstance(graph, dict) or graph.get("schema_version") != 1:
                raise ConceptGraphError(f"{concept_yml}: unsupported learner_graph schema")

            for node in graph.get("concepts", []):
                if isinstance(node, dict) and isinstance(node.get("section"), str):
                    ident = node.get("id", chapter_id)
                    if node["section"] not in indexed:
                        raise ConceptGraphError(f"{ident}: missing section {node['section']}")

            for relation in graph.get("relationships", []):
                if not isinstance(relation, dict):
                    continue
                rel_id = relation.get("id", chapter_id)
                evidence = relation.get("evidence", {})
                _required(evidence, ("section", "quote"), rel_id)
                section = indexed.get(evidence["section"])
                if section is None:
                    raise ConceptGraphError(f"{rel_id}: missing evidence section")
                if " ".join(evidence["quote"].split()) not in " ".join(section.split()):
                    raise ConceptGraphError(f"{rel_id}: evidence quote changed or is absent")

            if "field_example" in graph:
                fe = graph["field_example"]
                if isinstance(fe, dict) and isinstance(fe.get("links"), list):
                    for link in fe["links"]:
                        if not isinstance(link, dict):
                            continue
                        ident = link.get("relationship", chapter_id)
                        sec_name = link.get("section", "")
                        quote_str = link.get("quote", "")
                        section = indexed.get(sec_name, "")
                        quote_words = quote_str.split() if isinstance(quote_str, str) else []
                        if len(quote_words) < 6 or " ".join(quote_words) not in " ".join(section.split()):
                            raise ConceptGraphError(
                                f"{chapter_id}: {ident} needs a supporting quote in {sec_name}"
                            )

    ledger_path = root / "taxonomy/coverage-ledger.yml"
    if ledger_path.is_file() and chapter_sections_by_id:
        ledger = yaml.load(ledger_path.read_text(encoding="utf-8"), Loader=_YAML_LOADER)
        if isinstance(ledger, dict) and isinstance(ledger.get("decisions"), list):
            broken_ledger: list[str] = []
            for decision in ledger["decisions"]:
                if not isinstance(decision, dict):
                    continue
                chap_id = decision.get("chapter")
                if chap_id not in chapter_sections_by_id:
                    continue
                chap_sections = chapter_sections_by_id[chap_id]
                for ev in decision.get("evidence") or []:
                    if not isinstance(ev, dict):
                        continue
                    sec_text = chap_sections.get(ev.get("section"))
                    quote = ev.get("quote", "")
                    if sec_text is None or " ".join(str(quote).split()) not in " ".join(sec_text.split()):
                        ident = decision.get("inventory_id", chap_id)
                        if ident not in broken_ledger:
                            broken_ledger.append(ident)
                        break
            if broken_ledger:
                raise ConceptGraphError(
                    f"coverage: broken references in coverage-ledger.yml: {', '.join(broken_ledger)}"
                )

    return len(unique_rels), len(chapter_sections_by_id)


def run(root: Path, args: list[str]) -> bool:
    """Execute a `taxonomy` subcommand and return `True` if all checks pass."""
    if not args or args == ["help"]:
        args = ["--help"]
    parser = argparse.ArgumentParser(prog="taxonomy", description=__doc__)
    parser.add_argument("action", choices=("build", "check", "refresh", "audit", "coverage", "agreement"))
    group = parser.add_mutually_exclusive_group()
    for number in range(1, 5):
        group.add_argument(
            f"--vol{number}", action="store_const", const=f"vol{number}", dest="volume"
        )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Fail for stale generated assets (build), unresolved primary declarations (audit), invalid checklist judgments (coverage), or tags citing retired identities (agreement)",
    )
    parser.add_argument(
        "--files",
        nargs="*",
        default=None,
        help="Changed file paths (pre-commit); enables .qmd-only chapter fast path when only books/vol[1-4]/*.qmd changed",
    )
    try:
        options = parser.parse_args(args)
        if options.check and options.action not in {"build", "audit", "coverage", "agreement"}:
            parser.error("--check is only supported with build, audit, coverage, and agreement")
        if options.files is not None and options.action != "check":
            parser.error("--files is only supported with check")
    except SystemExit as exc:
        return exc.code == 0
    volumes = (options.volume,) if options.volume else ()
    try:
        if options.action == "audit":
            from .concept_coverage import write_coverage_report

            report = write_coverage_report(root, volumes)
            for volume, counts in report["by_volume"].items():
                print(f"{volume}: {counts['declarations']} declarations; {counts['unresolved_primary']} unresolved primary; statuses={counts['statuses']}")
            print(f"Orphaned decisions: {len(report['orphaned_decisions'])}")
            print("Human reconciliation gate: " + ("passed" if report["gate_passed"] else "not passed"))
            print(report["gate_meaning"])
            print("Reports: books/_build/concepts/coverage-audit*.json and .md")
            if not volumes and (root / "books/config/taxonomy-scope.yml").is_file():
                print("Compare volumes: books/_build/concepts/curriculum.html")
            return not options.check or report["gate_passed"]
        if options.action == "coverage":
            from ..evaluation.coverage import write_report

            report = write_report(root)
            for c in report["checklists"]:
                s = c["summary"]
                tag = "held out" if c["held_out"] else "design input"
                print(f"{c['title']} [{tag}]: {s['covered_pct']}% covered, {s['homed_pct']}% homed "
                      f"({s['counts']['covered']} covered, {s['counts']['partial']} partial, {s['counts']['missing']} missing of {s['in_scope']} in scope)")
            for error in report["errors"]:
                print(f"  invalid: {error}")
            print("Report: books/_build/concepts/taxonomy-coverage.md")
            return not (options.check and report["errors"])
        if options.action == "agreement":
            from ..evaluation.agreement import write_report as write_agreement

            report = write_agreement(root)
            for record in report["records"]:
                for run in record["runs"]:
                    s = run["scores"]
                    tag = "held out" if run["held_out"] else "rules revised on this sample"
                    print(f"{record['title']} {run['id']} [{tag}]: subject {s['subject_pct']}% (kappa {s['subject_kappa']}), "
                          f"area {s['area_pct']}% (kappa {s['area_kappa']}), primary concept {s['primary_concept_pct']}%, "
                          f"same concept set {s['same_concept_set_pct']}%, Hooper {s['hooper_consistency_pct']}%, Rolling {s['rolling_consistency_pct']}%, compatible {s['compatible_pct']}% of {s['items']}")
            for error in report["errors"]:
                print(f"  invalid: {error}")
            print("Report: books/_build/concepts/taxonomy-agreement.json")
            return not (options.check and report["errors"])
        if options.action == "refresh":
            report = refresh(root, volumes)
            print(
                f"Concept review: {len(report['candidates'])} concept candidates, "
                f"{len(report['changed_evidence'])} changed evidence sections, {len(report['invalid'])} invalid evidence links"
            )
            print(
                "Report: books/_build/concepts/review.json (candidate inventory; authored YAML is unchanged)"
            )
            return not report["invalid"]
        if options.action == "check":
            rel_paths = _normalize_rel_paths(root, options.files) if options.files else None
            if options.files and not volumes:
                if (
                    rel_paths
                    and all(_QMD_CHAPTER_RE.fullmatch(r) for r in rel_paths)
                    and all((root / r).is_file() for r in rel_paths)
                    and not _has_staged_taxonomy_deletions(root)
                ):
                    qmd_count, map_count = _check_qmd_files_fast(root, rel_paths)
                    print(
                        f"Concept graph fast check valid: {qmd_count} chapter QMD(s) checked "
                        f"({map_count} mapped chapter(s))"
                    )
                    return True

            from .concept_graph import load_graph

            graph = load_graph(root, volumes)
            from ..field_graph import load_field
            series = load_graph(root) if volumes else graph
            field = load_field(root, series)
            from .curriculum import SCOPE, load_plans
            chapters = series["chapters"].values()
            if field and ((root / SCOPE).is_file() or any("field_example" in c for c in chapters)):
                load_plans(root, field, {ch["volume"] for ch in chapters})
            print(
                f"Concept graph valid: {len(graph['nodes'])} concepts, {len(graph['edges'])} relationships, {len(graph['maps'])} maps"
            )
            if field:
                summary = field["summary"]
                print(f"Field reference draft valid: {summary['concepts']} concepts, {summary['relationships']} relationships, {summary['book_links']} candidate book links")
                if field.get("framework") and field["framework"].get("version") not in (None, "0.1-draft"):
                    from ..vocabulary.exports import release_artifacts, staffml_labels_payload
                    from ..vocabulary.schema import SCHEMA_REL_PATH, validate_linkml

                    staffml_data_dir = root / "staffml/app/src/data"
                    staffml_json = staffml_data_dir / "mlsys-taxonomy.json"
                    if (root / SCHEMA_REL_PATH).exists():
                        needs_full_release = bool(
                            rel_paths
                            and any(
                                r.startswith(_FULL_RELEASE_TRIGGERS) for r in rel_paths
                            )
                        )
                        if needs_full_release:
                            artifacts = release_artifacts(root, field["framework"], field)
                            if staffml_json in artifacts:
                                expected_bytes = artifacts[staffml_json]
                                if not staffml_json.exists() or staffml_json.read_bytes() != expected_bytes:
                                    raise ConceptGraphError(
                                        "staffml/app/src/data/mlsys-taxonomy.json is missing or out of sync with taxonomy/taxonomy.yml; run './taxonomy/taxonomy build'"
                                    )
                        else:
                            _validate_release_document_fast(root, field["framework"], field)
                            if staffml_data_dir.is_dir():
                                staffml_payload = staffml_labels_payload(field["framework"], field)
                                validate_linkml(staffml_payload, "StaffMLLabelsDocument", root, "staffml taxonomy labels")
                                expected_bytes = (_json.dumps(staffml_payload, indent=1, ensure_ascii=False) + "\n").encode()
                                if not staffml_json.exists() or staffml_json.read_bytes() != expected_bytes:
                                    raise ConceptGraphError(
                                        "staffml/app/src/data/mlsys-taxonomy.json is missing or out of sync with taxonomy/taxonomy.yml; run './taxonomy/taxonomy build'"
                                    )
            if (root / "taxonomy/coverage-ledger.yml").exists() and not volumes:
                from .concept_coverage import coverage_report as ledger_coverage_report
                ledger_rep = ledger_coverage_report(root, graph=graph, field=field)
                if ledger_rep.get("orphaned_decisions"):
                    raise ConceptGraphError(
                        f"coverage: orphaned decisions in coverage-ledger.yml: {', '.join(ledger_rep['orphaned_decisions'])}"
                    )
                broken_ledger = [
                    item["inventory_id"]
                    for item in ledger_rep.get("inventory", [])
                    if any(
                        r in ("field-target-removed", "declaration-mismatch")
                        or r.startswith("manuscript-evidence-changed:")
                        for r in item.get("stale_reasons", [])
                    )
                ]
                if broken_ledger:
                    raise ConceptGraphError(
                        f"coverage: broken references in coverage-ledger.yml: {', '.join(broken_ledger)}"
                    )
            if (root / "taxonomy/coverage").is_dir():
                from ..evaluation.coverage import coverage_report
                cov = coverage_report(root)
                if cov["errors"]:
                    for err in cov["errors"]:
                        print(f"  invalid coverage: {err}")
                    return False
            if (root / "taxonomy/agreement").is_dir():
                from ..evaluation.agreement import agreement_report
                agr = agreement_report(root)
                if agr["errors"]:
                    for err in agr["errors"]:
                        print(f"  invalid agreement: {err}")
                    return False
            return True
        result = build(root, volumes, check=options.check)
        print(
            f"Concept maps: {result['maps']} maps, {result['concepts']} concepts, "
            f"{result['relationships']} relationships; catalog covers {result['chapters']} chapters"
        )
        if result.get("field"):
            summary = result["field"]
            print(f"Field reference draft: {summary['concepts']} concepts, {summary['relationships']} relationships, {summary['book_links']} candidate book links")
        if options.check and result["stale"]:
            print("Generated assets are stale:\n" + "\n".join(result["stale"]))
            return False
        return True
    except (ConceptGraphError, OSError, KeyError, TypeError, ValueError, yaml.YAMLError) as exc:
        print(f"Concept maps: {exc}")
        return False


if __name__ == "__main__":
    import sys

    _repo_root = Path(__file__).resolve().parents[3]
    raise SystemExit(0 if run(_repo_root, sys.argv[1:]) else 1)
