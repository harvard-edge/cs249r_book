"""Release identities must survive export, packaging and subsequent publication."""
from hashlib import sha256
import importlib.util
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile

import pytest

from mlsys_taxonomy.vocabulary.snapshot import bundle_downloads

ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location("archives", ROOT / "site/scripts/retain_taxonomy_archives.py")
archives = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(archives)


def package(site, version, value, reverse=False):
    out = site / "downloads"
    release = dict(name="Example", version=version, status="editorial-draft",
                   license="CC BY 4.0", citation="Example citation", content_revision=value)
    exports = {out / "mlsys-taxonomy.json": json.dumps(release).encode(),
               site / "provenance.yml": b"private", out / "data.csv": b"contents"}
    if reverse:
        exports = dict(reversed(exports.items()))
    info = bundle_downloads(site, exports, release)
    path = site / info["archive"]
    data = exports[path]
    assert sha256(data).hexdigest() == info["archive_sha256"] == path.stem[-64:]
    with ZipFile(BytesIO(data)) as archive:
        manifest = json.loads(archive.read("manifest.json"))
        assert archive.read("manifest.json") == exports[out / "manifest.json"]
        assert manifest["content_revision"] == value
        assert set(archive.namelist()) == {*manifest["files"], "manifest.json"}
        assert "provenance.yml" not in archive.namelist()
        for name, digest in manifest["files"].items():
            assert sha256(archive.read(name)).hexdigest() == digest
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


def test_frozen_downloads_survive_publication_and_retry(tmp_path):
    live, build = tmp_path / "live", tmp_path / "build"
    old = package(live, "0.4-draft", "first")
    new = package(build, "0.4-draft", "next")
    assert new.name != old.name
    assert new == package(build, "0.4-draft", "next", reverse=True)
    (live / "releases/index.html").write_text("obsolete")
    for _ in range(2):
        archives.retain(live, build)
        assert {p.name for p in new.parent.iterdir()} == {old.name, new.name}
        assert (new.parent / old.name).read_bytes() == old.read_bytes()


def test_publication_rejects_missing_and_changed_archives(tmp_path):
    live, build = tmp_path / "live", tmp_path / "build"
    old = package(live, "0.4-draft", "old")
    with pytest.raises(ValueError):
        archives.retain(live, build)
    package(build, "0.5-draft", "current")
    old.write_bytes(b"changed")
    with pytest.raises(ValueError, match="Unverified"):
        archives.retain(live, build)
    assert not (build / "releases" / old.name).exists()


def test_comparison_preserves_moves_and_changes_to_conditions(tmp_path):
    from binder.tools.audit.archive_taxonomy import compare_releases

    def write(name, area, condition):
        path = tmp_path / name
        subject = {"id": "inference"}
        groups = [{"id": "group", "areas": [{"id": area, "subjects": [subject]}]}]
        relationship = dict(source="first", target="second", relation="uses", conditions=condition)
        doc = dict(version="0.4-draft", groups=groups, relationships=[relationship],
                   concepts=[dict(id="first"), dict(id="second")], retired=[], gaps=[], relations=[])
        path.write_text(json.dumps(doc))
        return path

    previous = write("previous.json", "old", "before")
    current = write("current.json", "new", "after")
    changes = compare_releases(previous, current)
    assert changes["added"] == ["area/new"]
    assert changes["removed"] == ["area/old"]
    assert changes["changed"]["subject/inference"]["after"] == {"parent_id": "new"}
    assert changes["changed"]["relationships/first/second"]["before"] == {"conditions": "before"}
    assert changes["baseline"]["content_revision"] is None
    assert changes["candidate"]["json_sha256"] == sha256(current.read_bytes()).hexdigest()
    assert compare_releases(current, current)["changed"] == {}


def test_comparison_identifies_individual_reading_changes(tmp_path):
    from binder.tools.audit.archive_taxonomy import compare_releases

    old = tmp_path / "old.json"
    new = tmp_path / "new.json"
    doc = dict(version="0.4-draft", groups=[], concepts=[], relationships=[],
               gaps=[], retired=[], relations=[])
    old.write_text(json.dumps(doc))
    doc["readings"] = [dict(id="paper", title="First title")]
    new.write_text(json.dumps(doc))
    changes = compare_releases(old, new)
    assert changes["added"] == ["readings/paper"]
    assert changes["changed"] == {}
    doc["readings"][0]["title"] = "Edited title"
    old.write_text(json.dumps(doc))
    assert compare_releases(new, old)["changed"] == {
        "readings/paper": {"before": {"title": "First title"}, "after": {"title": "Edited title"}}
    }
