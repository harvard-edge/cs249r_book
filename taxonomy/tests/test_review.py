"""Exercise reviewed corrections in a renamed, book-free copy."""

import json
import os
import shutil
import subprocess
import sys

import pytest
import yaml

from mlsys_taxonomy.review import FILES, leading_comments
from mlsys_taxonomy.standalone import SOURCE, stage_inputs
from mlsys_taxonomy.vocabulary.records import compute_implementation_sha256


LOADER = getattr(yaml, "CSafeLoader", yaml.SafeLoader)


def test_header_stops_at_first_yaml_key():
    header = b"# schema_version: can occur in a comment\r\n\r\n  # another line\n"
    assert leading_comments(header + b"title: Systems\nschema_version: 1\n") == header
    assert leading_comments(b"title: Systems\n") == b""


def _run(source, *args):
    # Do not inherit the original checkout on PYTHONPATH.
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    return subprocess.run(
        [sys.executable, "-B", "-m", "mlsys_taxonomy", "review", *args],
        cwd=source,
        env=env,
        capture_output=True,
        text=True,
    )


def _read(folder):
    return {name: (folder / name).read_bytes() for name in FILES}


@pytest.fixture
def review_copy(tmp_path):
    stage_inputs(SOURCE, tmp_path)
    source = (tmp_path / "taxonomy").rename(tmp_path / "field notes")
    shutil.copyfile(SOURCE / "mlsys_taxonomy.py", source / "mlsys_taxonomy.py")
    shutil.copytree(
        SOURCE / "src",
        source / "src",
        ignore=shutil.ignore_patterns("book", "__pycache__"),
    )
    doc = yaml.load((source / "taxonomy.yml").read_bytes(), Loader=LOADER)
    note = doc["guides"]["symptoms_note"]
    review = {
        "reviewer": "Constructed test fixture",
        "reviewer_kind": "model",
        "decision": "accept",
        "changes": [
            {
                "collection": "guide_notes",
                "id": "symptoms_note",
                "before": {"symptoms_note": note},
                "fields": {"symptoms_note": note + " Test fixture."},
                "rationale": "Exercise correction replay in a temporary copy.",
                "sources": [
                    {
                        "url": "https://example.org/fixture",
                        "locator": "Test",
                        "supports": "Fixture only.",
                    }
                ],
                "incident_relationships": [],
            }
        ],
    }
    path = tmp_path / "review.json"
    path.write_text(json.dumps(review), encoding="utf-8")
    return source, path


def test_review_preview_and_apply_in_renamed_copy(review_copy, tmp_path):
    source, review = review_copy
    original = _read(source)
    preview, applied = tmp_path / "preview", tmp_path / "applied"
    result = _run(source, review, preview)
    assert result.returncode == 0, result.stderr
    assert _read(source) == original
    result = _run(source, review, applied, "--apply")
    assert result.returncode == 0, result.stderr
    assert _read(source) == _read(applied) == _read(preview)
    for name in FILES:
        assert original[name] == (preview / ("original-" + name)).read_bytes()
        assert original[name] == (applied / ("original-" + name)).read_bytes()
        assert (source / name).read_bytes() != original[name]
    history = yaml.load((source / "provenance.yml").read_bytes(), Loader=LOADER)
    entry = history["applied_campaigns"][-1]
    assert entry["replayed_patch"] == json.loads(review.read_bytes())
    # An independent canonical layout yields the same implementation digest.
    shutil.copytree(
        source / "src/vocabulary",
        tmp_path / "taxonomy/src/vocabulary",
    )
    assert entry["taxonomy_implementation_sha256"] == compute_implementation_sha256(
        tmp_path
    )
    current = _read(source)
    stale = tmp_path / "stale"
    result = _run(source, review, stale, "--apply")
    assert result.returncode != 0 and "stale baseline" in result.stderr
    assert not stale.exists() and _read(source) == current


def test_review_refuses_damaged_history(review_copy, tmp_path):
    source, review = review_copy
    with (source / "taxonomy.yml").open("ab") as stream:
        stream.write(b"\n# unrecorded edit\n")
    original = _read(source)
    result = _run(source, review, tmp_path / "invalid", "--apply")
    assert result.returncode != 0 and "taxonomy_sha256" in result.stderr
    assert not (tmp_path / "invalid").exists() and _read(source) == original


def test_invalid_candidate_does_not_install(review_copy, tmp_path):
    """A review may pass the editorial checks and still break graph references."""
    source, review = review_copy
    original = _read(source)
    doc = yaml.load(original["taxonomy.yml"], Loader=LOADER)
    row = next(
        row for area in doc["areas"] for row in area["rows"] if row.get("includes")
    )
    proposal = json.loads(review.read_bytes())
    proposal["changes"][0].update(
        collection="subjects",
        id=row["id"],
        before={"includes": row["includes"]},
        fields={"includes": [*row["includes"], "See [[missing-fixture-row]]."]},
    )
    review.write_text(json.dumps(proposal), encoding="utf-8")
    result = _run(source, review, tmp_path / "bad-graph", "--apply")
    assert (
        result.returncode != 0
        and "unknown row or area missing-fixture-row" in result.stderr
    )
    assert not (tmp_path / "bad-graph").exists() and _read(source) == original
