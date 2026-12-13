"""The review packet must describe one exact draft without giving away decisions."""
import csv
from hashlib import sha256
import json
from zipfile import ZipFile

import pytest

from binder.tools.audit import taxonomy_packet
from binder.tools.audit.archive_taxonomy import _blank_forms, _check_inventory, _check_release
from binder.tools.audit.inventory_taxonomy import inventory


def test_inventory_binds_source_and_distinguishes_edges_from_neighbors(tmp_path):
    base = tmp_path / "taxonomy"
    base.mkdir()
    source = base / "taxonomy.yml"
    source.write_text(json.dumps(dict(
        concepts=[dict(id="any", home="evaluation", label="pass@k", definition="One succeeds.", aliases=["best"]),
                  dict(id="all", home="evaluation", label="pass^k", definition="All succeed.")],
        relationships=[dict(id="first", source="any", target="all"),
                       dict(id="second", source="all", target="any")],
    )))
    (base / "mlsysbook-alignment.yml").write_text("links: []")
    change = dict(id="all", collection="subjects")
    campaign = dict(campaign_id="edit", mode="editorial-review", replayed_patch=dict(changes=[change]))
    (base / "provenance.yml").write_text(json.dumps(dict(
        applied_campaigns=[campaign], taxonomy_sha256=sha256(source.read_bytes()).hexdigest())))
    path = base / "reviews/boundary-resolution/assignment-decisions.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(dict(records=[dict(path="deleted.yaml", after_sha256="missing")])))
    report = inventory(tmp_path)
    a, b = report["concepts"]
    assert a["incident_count"] == 2 and a["neighbors"] == ["all"]
    assert report["lexical_collisions"] == []
    assert report["counts"]["untyped_terms"] == 1
    assert b["editorial_changes"] == []
    assert report["assignment_review"][0]["disposition"] == "requires-scope-review"
    source.write_text(source.read_text() + "\n")
    with pytest.raises(ValueError, match="another taxonomy revision"):
        inventory(tmp_path)


def test_review_freeze_rejects_mismatched_counts_and_downloads(tmp_path):
    public = dict(content_revision="urn:sha256:source",
                  concepts=[dict(id="any", warrant=dict(corpus_chapters=1))])
    report = dict(source_sha256="source", concepts=[dict(id="any", warrant_records=dict(corpus_chapters=[]))])
    with pytest.raises(ValueError, match="published counts"):
        _check_inventory(report, public)
    report["concepts"][0]["warrant_records"]["corpus_chapters"].append("lesson.qmd")
    _check_inventory(report, public)
    path = tmp_path / "mlsys-taxonomy.json"
    path.write_text(json.dumps(public))
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps(dict(content_revision=public["content_revision"],
                                        files={path.name: sha256(path.read_bytes()).hexdigest()})))
    bundle = tmp_path / "release.zip"
    with ZipFile(bundle, "w") as archive:
        for item in (manifest, path):
            archive.write(item, item.name)
    assert _check_release(bundle, tmp_path, "source") == public
    with pytest.raises(ValueError, match="another taxonomy revision"):
        _check_release(bundle, tmp_path, "other")
    path.write_text("changed")
    with pytest.raises(ValueError, match="loose copies"):
        _check_release(bundle, tmp_path, "source")


def test_review_rows_do_not_reveal_prior_decisions(tmp_path, monkeypatch):
    declaration = dict(inventory_id="ch:example", source="lesson.qmd", volume=1, chapter="ch",
                       role="primary", label="Timing", decision="withhold", suggestions=["withhold"])
    (tmp_path / "lesson.qmd").write_text("Example lesson.")
    graph = dict(chapters=dict(ch=dict(contract=dict(claims={"Timing": "Measure the delay."}))))
    monkeypatch.setattr(taxonomy_packet, "load_graph", lambda root: graph)
    monkeypatch.setattr(taxonomy_packet, "coverage_report", lambda root, graph: dict(inventory=[declaration]))
    concept = dict(id="a", label="Timing", home_id="s", aliases=["time, in seconds"],
                   definition="Elapsed time.", references=["ref"], reading_scope="family", reviewed_terms=["withhold"])
    other = dict(concept, id="b", label="Latency", aliases=[])
    subject = dict(id="s", label="Time", definition="Time measurements.", includes=[], excludes=[])
    group = dict(label="Systems", areas=[dict(label="Serving", subjects=[subject])])
    public = dict(groups=[group], concepts=[concept, other], readings=[dict(id="ref", title="Study", scope="", url="")],
                  relations=[dict(id="r", forward="affects", inverse="affected by")])
    edge = dict(id="edge", source="a", target="b", predicate="affects", relation="r",
                conditions="At capacity", references=["ref"], basis="withhold")
    for folder in ("first", "second"):
        taxonomy_packet.write_packet(tmp_path / folder, "zip", public, [edge], taxonomy_packet.chapter_rows(tmp_path))
    for p in (tmp_path / "first").glob("*.csv"):
        assert p.read_bytes() == (tmp_path / "second" / p.name).read_bytes()
        assert "withhold" not in p.read_text()
        with p.open() as stream:
            rows = list(csv.DictReader(stream))
        assert rows and all(row["candidate_sha256"] == "zip" for row in rows)
        if p.stem == "terms":
            assert rows[0]["term"] == "time, in seconds"
        if p.stem == "chapters":
            assert rows[0]["claim"] == "Measure the delay."
    with pytest.raises(ValueError, match="Duplicate review"):
        taxonomy_packet._sheet(tmp_path / "bad.csv", "zip", [{"item": "a"}] * 2)


def test_freeze_copies_only_blank_response_templates(tmp_path):
    for name in ("expert", "items", "navigation", "tags", "adjudication"):
        (tmp_path / f"{name}.csv").write_text("candidate_sha256,item\n")
    local = tmp_path / "private.csv"
    local.write_text("coordinator notes")
    assert local not in list(_blank_forms(tmp_path))
    (tmp_path / "expert.csv").write_text("candidate_sha256,item\nrevision,example\n")
    with pytest.raises(ValueError, match="blank review form"):
        list(_blank_forms(tmp_path))
