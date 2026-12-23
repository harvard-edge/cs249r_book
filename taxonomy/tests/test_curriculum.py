"""Field edits must propagate without converting a passage into a teaching claim."""

import json

import pytest
import yaml
from mlsys_taxonomy.book.concept_graph import ConceptGraphError, build
from mlsys_taxonomy.book.curriculum import (
    OUTPUT,
    SCOPE,
    curriculum_artifacts,
    curriculum_data,
    load_plans,
)
from mlsys_taxonomy.book.field_examples import FieldIndex


@pytest.fixture
def syllabus(tmp_path):
    plan = {
        "question": "What limits the service?",
        "subjects": ["serving"],
        "focus": ["mlsys.wait"],
        "support": ["mlsys.batch"],
    }
    path = tmp_path / SCOPE
    path.parent.mkdir(parents=True)
    path.write_text(
        yaml.safe_dump(
            {"schema_version": 1, "status": "proposed", "volumes": {"vol1": plan}}
        )
    )
    row = {
        "id": "serving",
        "label": "Serving",
        "code": "P4.3",
        "concepts": ["mlsys.wait", "mlsys.batch", "mlsys.cost"],
    }
    area = {"id": "deployment", "label": "Deployment", "code": "P4", "rows": [row]}
    field = {
        "concepts": [
            {"id": concept_id, "label": label, "definition": label + " definition."}
            for concept_id, label in zip(row["concepts"], ["Wait", "Batch", "Cost"])
        ],
        "framework": {"version": "draft", "areas": [area]},
        "relationships": [
            {
                "id": "rel.delay",
                "source": "mlsys.batch",
                "target": "mlsys.wait",
                "predicate": "can increase",
                "conditions": "When arrivals are staggered.",
            }
        ],
        "book_links": [
            {
                "concept": "mlsys.wait",
                "book_concept": "vol1.request",
                "chapter": "vol1/01_service",
                "section": "sec-path",
                "label": "Request",
                "status": "draft",
                "depth": "not-assessed",
            }
        ],
    }
    ch = {
        "id": "vol1/01_service",
        "volume": "vol1",
        "title": "Service",
        "url": "https://mlsysbook.ai/vol1/01_service/service.html",
        "source": tmp_path / "service.qmd",
        "sections": {"sec-path": "Early arrivals sometimes wait for later requests."},
        "owned": [],
    }
    ch["source"].write_text(
        "::: {.callout-learning-objectives}\n\n- Count a batch\n- Waiting outside\n\n:::\n- Wait\n"
    )
    index = FieldIndex(tmp_path)
    index._bundle = {"framework": field["framework"], "field": field}
    index._passages = {"vol1.request": ["mlsys.wait", "mlsys.batch"]}
    example = {
        "question": "Why wait?",
        "links": [
            {
                "relationship": "rel.delay",
                "context": "Check arrivals.",
                "section": "sec-path",
                "quote": "Early arrivals sometimes wait for later requests.",
            }
        ],
    }
    return index, field, ch, example


def test_reference_follows_field_changes_but_local_labels_stay_local(syllabus):
    index, field, ch, example = syllabus
    node = {"id": "vol1.request", "label_from": "mlsys.wait"}
    assert index.resolve_label({"label": "Request"}) == {"label": "Request"}
    field["concepts"][0].update(label="Delay", definition="Time until service.")
    field["relationships"][0].update(
        predicate="may lengthen", conditions="When a worker is idle."
    )
    edge = index.example(ch, example)["links"][0]
    assert edge["target"]["label"] == index.resolve_label(node)["label"] == "Delay"
    assert edge["target"]["definition"] == "Time until service."
    assert edge["source"]["id"] == "mlsys.batch"
    assert edge["predicate"] == "may lengthen"
    assert edge["conditions"] == "When a worker is idle."
    assert edge["target"]["subject"]["code"] == "P4.3"


@pytest.mark.parametrize(
    "edit",
    [{"label": "Other"}, {"label_from": "mlsys.cost"}, {"label_from": "retired"}],
)
def test_label_needs_the_selected_passage(syllabus, edit):
    index, _, _, _ = syllabus
    with pytest.raises(ConceptGraphError):
        index.resolve_label({"id": "vol1.request", "label_from": "mlsys.wait", **edit})


@pytest.mark.parametrize(
    "edit",
    [
        {"relationship": "retired"},
        {"section": "sec-gone"},
        {"quote": "A previously cited statement has now disappeared."},
        {"predicate": "author override"},
        {"quote": "arrivals"},
    ],
)
def test_invalid_local_evidence_or_duplicate_authority(syllabus, edit):
    index, _, ch, example = syllabus
    example["links"][0].update(edit)
    with pytest.raises(ConceptGraphError):
        index.example(ch, example)


@pytest.mark.parametrize(
    "edit",
    [
        {"focus": ["mlsys.gone"]},
        {"subjects": ["absent"]},
        {"support": ["mlsys.wait"]},
        {"focus": ["mlsys.wait"] * 2},
    ],
)
def test_volume_plan_fails_closed(tmp_path, syllabus, edit):
    _, field, _, _ = syllabus
    path = tmp_path / SCOPE
    raw = yaml.safe_load(path.read_text())
    raw["volumes"]["vol1"].update(edit)
    path.write_text(yaml.safe_dump(raw))
    with pytest.raises(ConceptGraphError):
        load_plans(tmp_path, field, {"vol1"})


def test_current_stale_passages_and_wording_remain_distinct(tmp_path, syllabus):
    index, field, ch, example = syllabus
    ch["field_example"] = index.example(ch, example)
    graph = {"chapters": {ch["id"]: ch}}
    item = {
        "inventory_id": "one",
        "chapter": ch["id"],
        "label": "Batch delay",
        "role": "primary",
        "status": "current",
        "stale_reasons": [],
        "decision": {
            "field_concepts": ["mlsys.batch", "mlsys.wait"],
            "disposition": "broader-than",
            "reviewer_kind": "ai",
        },
    }
    audit = {"gate_passed": False, "inventory": [item]}
    records = curriculum_data(tmp_path, graph, field, audit)["records"]
    wait, batch, cost = records.values()
    assert wait["goals"] == batch["goals"] and len(batch["goals"]) == 1
    assert wait["passages"] and not batch["passages"]
    assert batch["leads"] and not wait["leads"]
    assert (
        batch["examples"] == wait["examples"]
        and wait["examples"][0]["relationship"] == "rel.delay"
    )
    assert cost["scope"] == {"vol1": "context"} and not cost["goals"]
    item.update(status="stale", stale_reasons=["dependent-field-records-changed"])
    report = curriculum_data(tmp_path, graph, field, audit)
    assert len(report["unassigned"]) == 1 and not report["gate"]
    assert all(not rec["goals"] for rec in report["records"].values())
    assert report["records"]["mlsys.wait"]["scope"] == {"vol1": "focus"}


def test_book_explorer_links_examples_only_to_available_sections(
    tmp_path, syllabus, monkeypatch
):
    index, field, chapter, example = syllabus
    field["framework"]["areas"][0]["rows"][0]["book_chapters"] = []
    field["relationships"].append(
        {
            "id": "rel.cost",
            "source": "mlsys.batch",
            "target": "mlsys.cost",
            "predicate": "can reduce",
            "conditions": "When requests share overhead.",
        }
    )
    example["links"].append(
        {
            "relationship": "rel.cost",
            "context": "Check overhead.",
            "section": "sec-cost",
            "quote": "More requests share the same fixed cost.",
        }
    )
    folder = tmp_path / "books" / chapter["id"]
    folder.mkdir(parents=True)
    source = folder / "service.qmd"
    source.write_text(
        "# Service {#sec-service}\n"
        "## Requests {#sec-path}\nEarly arrivals sometimes wait for later requests.\n"
        "## Cost {#sec-cost}\nMore requests share the same fixed cost.\n"
    )
    contract = {
        "source": source.name,
        "learner_graph": {"schema_version": 1, "field_example": example},
    }
    (folder / "service_concepts.yml").write_text(
        yaml.safe_dump({"concept_map": contract})
    )
    monkeypatch.setattr(FieldIndex, "_bundle", index._bundle)
    site = tmp_path / "taxonomy"
    site.mkdir()
    (site / "index.qmd").write_text("```{=html}\n<div>Viewer</div>\n```\n")
    payload = site / "framework-data.json"
    monkeypatch.setattr(
        "mlsys_taxonomy.field_graph.field_artifacts",
        lambda *args, **kwargs: {payload: json.dumps(field).encode()},
    )

    build(tmp_path)
    local = json.loads(payload.read_bytes())
    links = local.pop("chapter_examples")
    assert local == field
    assert links[0] == {
        "relationship": "rel.delay",
        "source": "mlsys.batch",
        "target": "mlsys.wait",
        "volume": "vol1",
        "chapter": chapter["id"],
        "chapter_title": chapter["title"],
        "question": example["question"],
        "section": "sec-path",
        "url": chapter["url"] + "#sec-path",
    }
    assert [link["relationship"] for link in links] == ["rel.delay", "rel.cost"]

    public = tmp_path / "published"
    page = public / chapter["id"] / "service.html"
    page.parent.mkdir(parents=True)
    page.write_text('<h2 id="sec-path">Requests</h2>')
    build(tmp_path, published_books=public)
    assert json.loads(payload.read_bytes()) == {**field, "chapter_examples": links[:1]}
    report = json.loads((tmp_path / OUTPUT.with_suffix(".json")).read_bytes())
    assert report["records"]["mlsys.cost"]["examples"][0]["relationship"] == "rel.cost"
    page.write_text('<h2 id="sec-path">Requests</h2><h2 id="sec-cost">Cost</h2>')
    build(tmp_path, published_books=public)
    assert json.loads(payload.read_bytes())["chapter_examples"] == links


def test_editor_report_escapes_embedded_data_and_is_deterministic(tmp_path, syllabus):
    _, field, ch, _ = syllabus
    field["concepts"][0]["definition"] = "</script><script>bad()</script>"
    args = (
        tmp_path,
        {"chapters": {ch["id"]: ch}},
        field,
        {"inventory": [], "gate_passed": False},
    )
    articles = curriculum_artifacts(*args)
    assert articles == curriculum_artifacts(*args)
    html = articles[tmp_path / OUTPUT].decode()
    assert "</script><script>bad()" not in html
    embedded = html.split('id="data">', 1)[1].split("</script>", 1)[0]
    assert json.loads(embedded) == json.loads(
        articles[tmp_path / OUTPUT.with_suffix(".json")]
    )


def test_refresh_validates_examples_and_preserves_the_last_valid_baseline(
    tmp_path, syllabus, monkeypatch
):
    from mlsys_taxonomy.book.concept_graph import refresh

    index, field, chapter, example = syllabus
    monkeypatch.setattr(FieldIndex, "_bundle", index._bundle)
    folder = tmp_path / "books" / chapter["id"]
    folder.mkdir(parents=True)
    source = folder / "service.qmd"
    source.write_text("## Requests {#sec-path}\n" + chapter["sections"]["sec-path"])
    contract = {"source": source.name, "learner_graph": {"field_example": example}}
    (folder / "service_concepts.yml").write_text(
        yaml.safe_dump({"concept_map": contract})
    )

    assert not refresh(tmp_path)["invalid"]
    original = source.read_text()
    source.write_text("## Requests {#sec-path}\nUnrelated evidence.")
    assert "supporting quote" in refresh(tmp_path)["invalid"][0]["reason"]
    source.write_text(original + "\nAnother sentence.")
    key = "vol1.example.01_service.rel.delay"
    assert refresh(tmp_path)["changed_evidence"] == [key]
    source.write_text(original)
    assert refresh(tmp_path)["changed_evidence"] == []
    field["relationships"][0]["conditions"] = "When arrivals are synchronized."
    assert refresh(tmp_path)["changed_evidence"] == [key]
