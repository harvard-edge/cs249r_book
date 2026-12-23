"""Portable taxonomy tests. Run with python -m pytest tests from taxonomy/."""

import ast
import csv
import io
import json
import re
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import pytest
from mlsys_taxonomy.common import ConceptGraphError
from mlsys_taxonomy.visualization.explorer import explorer_artifacts
from mlsys_taxonomy.field_graph import load_field, load_taxonomy_yaml
from mlsys_taxonomy.framework import framework_artifacts
from mlsys_taxonomy.standalone import SOURCE, publish, stage_inputs, stale_files
from mlsys_taxonomy.vocabulary.snapshot import deterministic_zip


@pytest.fixture(scope="module")
def edition(tmp_path_factory):
    root = tmp_path_factory.mktemp("independent")
    stage_inputs(SOURCE, root)
    field = load_field(root)
    outputs = framework_artifacts(root, field, field["framework"], portable=True)
    return root / "taxonomy", outputs


def test_only_the_book_adapter_may_import_book_code():
    paths = [SOURCE / "mlsys_taxonomy.py", *(SOURCE / "src").rglob("*.py")]
    for path in paths:
        if "book" in path.relative_to(SOURCE).parts:
            continue
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.Import):
                names = [part.name for part in node.names]
            elif isinstance(node, ast.ImportFrom):
                names = (
                    [node.module] if node.module else [part.name for part in node.names]
                )
            else:
                continue
            for name in names:
                assert name.split(".")[0] not in {
                    "binder",
                    "cli",
                    "core",
                    "books",
                    "staffml",
                }
                assert "book" not in name.split("."), (path, name)


def test_standalone_has_no_book_records(edition):
    site, files = edition
    assert not (site / "mlsysbook-alignment.yml").exists()
    data = json.loads(files[site / "framework-data.json"])
    release = json.loads(files[site / "downloads/mlsys-taxonomy.json"])
    source = load_taxonomy_yaml(SOURCE / "taxonomy.yml")
    assert (
        release["content_revision"]
        == "urn:sha256:" + sha256((SOURCE / "taxonomy.yml").read_bytes()).hexdigest()
    )
    assert not data["book_links"]
    assert not any(c["book_passages"] for c in release["concepts"])
    assert not any(
        row["book_chapters"]
        for area in data["framework"]["areas"]
        for row in area["rows"]
    )
    assert {c["id"]: c["definition"] for c in release["concepts"]} == {
        c["id"]: c["definition"] for c in source["concepts"]
    }
    assert [
        (e["source"], e["statement"], e["target"], e["conditions"])
        for e in release["relationships"]
    ] == [
        (e["source"], e["predicate"], e["target"], e["conditions"])
        for e in source["relationships"]
    ]


def test_unavailable_collections_are_not_counted_as_zero(edition):
    site, files = edition
    downloads = site / "downloads"
    release = json.loads(files[downloads / "mlsys-taxonomy.json"])
    assert "checklists only" in release["note"]
    assert all(
        set(c["warrant"]) == {"literary", "organizational"} for c in release["concepts"]
    )
    rows = list(
        csv.DictReader(
            io.StringIO(files[downloads / "mlsys-taxonomy-concepts.csv"].decode())
        )
    )
    assert len(rows) == len(release["concepts"])
    assert all(
        row["corpus_chapters"] == row["user_warrant_proxy"] == "" for row in rows
    )
    assert b"Related MLSysBook passages" not in files[site / "framework-reference.md"]
    assert b"Blank counts" in explorer_artifacts(SOURCE)[Path("index.html")]


def test_local_redirects_and_canonical_ids(edition):
    site, files = edition
    for path, content in files.items():
        if path.name != "index.html":
            continue
        html = content.decode()
        assert 'rel="canonical" href="https://mlsysbook.ai/taxonomy/' in html
        target = re.search(r'content="0; url=([^"]+)"', html)[1]
        assert target.startswith("../")
        local = (path.parent / target.partition("#")[0]).resolve()
        assert local == site / "index.html" or local in files, path


def test_archive_matches_release_and_checksums(edition):
    site, files = edition
    release = json.loads(files[site / "framework-data.json"])["release"]
    archive = files[site / release["archive"]]
    assert sha256(archive).hexdigest() == release["archive_sha256"]
    with ZipFile(BytesIO(archive)) as z:
        manifest = json.loads(z.read("manifest.json"))
        assert set(z.namelist()) == set(manifest["files"]) | {"manifest.json"}
        for name, checksum in manifest["files"].items():
            assert sha256(z.read(name)).hexdigest() == checksum
            assert z.read(name) == files[site / "downloads" / name]


def test_browser_assets_available_without_site():
    files = explorer_artifacts(SOURCE)
    page = files[Path("index.html")].decode()
    for resource in ("study.js", "study.css", "vendor/cytoscape.min.js"):
        assert resource in page and files[Path(resource)]
    assert files[Path("LICENSE.md")] == (SOURCE / "LICENSE.md").read_bytes()
    assert "volume-maps.html" not in page
    assert not any(p.is_absolute() or ".." in p.parts for p in files)


def test_offline_graph_is_the_same_export_and_cannot_close_the_script(edition):
    site, files = edition
    graph = files[site / "framework-data.json"]
    for data in (graph, b'{"label":"</script><b>sample</b>"}'):
        html = explorer_artifacts(SOURCE, graph=data)[Path("index.html")].decode()
        embedded = html.split('id="bok-data">', 1)[1].split("</script>", 1)[0]
        assert "<" not in embedded
        assert json.loads(embedded) == json.loads(data)


def test_archive_is_independent_of_input_order():
    files = {"b/data": b"B", "a/data": b"A"}
    assert deterministic_zip(files) == deterministic_zip(dict(reversed(files.items())))


def test_rebuild_detects_changes_and_replaces_retired_outputs(tmp_path):
    out = tmp_path / "_build"
    expected = {
        Path("site/index.html"): b"today",
        Path("standalone-site.zip.sha256"): b"x",
    }
    publish(out, expected)
    assert not stale_files(out, expected)
    (out / "site/index.html").write_bytes(b"old")
    (out / "site/retired").touch()
    assert stale_files(out, expected) == [Path("site/index.html"), Path("site/retired")]
    publish(out, expected)
    assert not stale_files(out, expected)


def test_invalid_outputs_preserve_existing_directory(tmp_path):
    out = tmp_path / "_build"
    out.mkdir()
    (out / "notes").write_text("keep")
    with pytest.raises(ConceptGraphError, match="unrecognized"):
        publish(out, {Path("index"): b"content"})
    assert (out / "notes").read_text() == "keep"
    with pytest.raises(ConceptGraphError, match="Invalid output"):
        publish(tmp_path / "empty", {Path("../escaped"): b"bad"})
    assert not (tmp_path / "escaped").exists()


@pytest.mark.parametrize(
    "missing",
    [
        "coverage/production-practices.yml",
        "agreement/staffml-300-heldout-2026-10.yml",
        "provenance.yml",
        "schema/mlsys-taxonomy.linkml.yml",
        "method-study/burned-clusters.json",
    ],
)
def test_evidence_must_travel_with_the_source(tmp_path, missing):
    stage_inputs(SOURCE, tmp_path)
    (tmp_path / "taxonomy" / missing).unlink()
    with pytest.raises(ConceptGraphError, match="Missing"):
        stage_inputs(tmp_path / "taxonomy", tmp_path / "copy")


def test_entry_point_resolves_only_this_checkout():
    """The public module locates its components without adding src to sys.path."""
    import mlsys_taxonomy
    from mlsys_taxonomy.evaluation import agreement
    from mlsys_taxonomy.visualization import explorer
    from mlsys_taxonomy.vocabulary import schema

    assert Path(mlsys_taxonomy.__file__).resolve() == SOURCE / "mlsys_taxonomy.py"
    assert mlsys_taxonomy.__spec__.submodule_search_locations == [str(SOURCE / "src")]
    for package, module in (
        ("vocabulary", schema),
        ("evaluation", agreement),
        ("visualization", explorer),
    ):
        assert Path(module.__file__).resolve().parent == SOURCE / "src" / package
