"""Freeze a local versioned draft snapshot; never deploy or certify a release.

Run ./taxonomy/taxonomy build first. Usage: python3 taxonomy/scripts/archive_taxonomy.py OUTPUT_DIR [--compare PREVIOUS_JSON]
The output must not exist. Its manifest pins every included byte, including the
source and provenance; no timestamps or study outcomes are invented.
"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from zipfile import ZipFile

import yaml

_TAXONOMY_DIR = Path(__file__).resolve().parents[1]
ROOT = _TAXONOMY_DIR.parent
if str(_TAXONOMY_DIR) not in sys.path:
    sys.path.insert(0, str(_TAXONOMY_DIR))

if __package__:
    from .inventory_taxonomy import inventory
    from .taxonomy_packet import chapter_rows, write_packet
elif _TAXONOMY_DIR.name == "taxonomy":
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from taxonomy.scripts.inventory_taxonomy import inventory
    from taxonomy.scripts.taxonomy_packet import chapter_rows, write_packet
else:
    from scripts.inventory_taxonomy import inventory
    from scripts.taxonomy_packet import chapter_rows, write_packet


def _records(document):
    """Flatten membership by permanent IDs, avoiding cascades of nested diffs."""
    def add(kind, record, parent=None, children=None):
        key = kind + "/" + record["id"]
        if key in records:
            raise ValueError(f"Duplicate identity {key}")
        records[key] = {k: v for k, v in record.items() if k != children}
        if parent:
            records[key]["parent_id"] = parent

    records = {}
    for group in document["groups"]:
        add("group", group, children="areas")
        for area in group["areas"]:
            add("area", area, group["id"], "subjects")
            for subject in area["subjects"]:
                add("subject", subject, area["id"])
    for reading in document.get("readings", []):
        add("readings", reading)
    for kind in ("concepts", "retired", "gaps", "relations"):
        for record in document[kind]:
            # Older public JSON omitted this optional list. An empty list
            # alone should not flag a change to every existing concept.
            if kind == "concepts" and not record.get("reviewed_terms"):
                record = {k: v for k, v in record.items() if k != "reviewed_terms"}
            add(kind, record)
    for edge in document["relationships"]:
        # Each ordered pair has a single controlled relation in the release.
        key = "relationships/" + edge["source"] + "/" + edge["target"]
        if key in records:
            raise ValueError(f"Duplicate relationship {key}")
        records[key] = edge
    sections = {"groups", "concepts", "retired", "gaps", "relations", "relationships", "readings"}
    records["release"] = {k: v for k, v in document.items() if k not in sections}
    return records


def compare_releases(previous, current):
    """Compare public releases, including older drafts without content_revision."""
    def read(path):
        raw = path.read_bytes()
        doc = json.loads(raw)
        identity = dict(version=doc["version"], content_revision=doc.get("content_revision"),
                        json_sha256=hashlib.sha256(raw).hexdigest())
        return identity, _records(doc)

    baseline, old = read(previous)
    candidate, new = read(current)
    changed = {}
    for key in sorted(set(old) & set(new)):
        if old[key] == new[key]:
            continue
        fields = {field for field in set(old[key]) | set(new[key])
                  if field not in old[key] or field not in new[key] or old[key][field] != new[key][field]}
        changed[key] = {label: {k: row[k] for k in sorted(fields) if k in row}
                        for label, row in (("before", old[key]), ("after", new[key]))}
    return dict(baseline=baseline, candidate=candidate, added=sorted(set(new) - set(old)),
                removed=sorted(set(old) - set(new)), changed=changed)


def _check_release(bundle, downloads, revision):
    """Verify the bytes being distributed, including the public manifest itself."""
    with ZipFile(bundle) as archive:
        manifest = json.loads(archive.read("manifest.json"))
        expected = {*manifest["files"], "manifest.json"}
        if manifest["content_revision"] != "urn:sha256:" + revision:
            raise ValueError("ZIP belongs to another taxonomy revision")
        if sorted(archive.namelist()) != sorted(expected):
            raise ValueError("ZIP contents disagree with public manifest")
        for name in expected:
            if Path(name).name != name:
                raise ValueError("Invalid download name")
            payload = archive.read(name)
            if name != "manifest.json" and hashlib.sha256(payload).hexdigest() != manifest["files"][name]:
                raise ValueError(f"Invalid download hash for {name}")
            if payload != (downloads / name).read_bytes():
                raise ValueError(f"Different ZIP and loose copies of {name}")
        return json.loads(archive.read("mlsys-taxonomy.json"))


def _check_inventory(report, public):
    if public["content_revision"] != "urn:sha256:" + report["source_sha256"]:
        raise ValueError("Inventory belongs to another taxonomy revision")
    counts = {c["id"]: {k: len(v) for k, v in c["warrant_records"].items()} for c in report["concepts"]}
    if counts != {c["id"]: c["warrant"] for c in public["concepts"]}:
        raise ValueError("Inventory evidence disagrees with published counts")


def _blank_forms(folder):
    """Never fold participant data or local draft files into a new snapshot."""
    for name in ("expert", "items", "navigation", "tags", "adjudication"):
        path = folder / f"{name}.csv"
        lines = path.read_text(encoding="utf-8").splitlines()
        if len(lines) != 1 or not lines[0].startswith("candidate_sha256,"):
            raise ValueError(f"Expected a blank review form: {path.name}")
        yield path


def archive(root, output, compare=None):
    output = output.resolve()
    if output.exists():
        raise ValueError("Archive output already exists. Snapshots are immutable.")
    subprocess.run([sys.executable, str(root / "taxonomy/taxonomy"), "build", "--check"], cwd=root, check=True)
    base = root / "taxonomy"
    bundle = json.loads((base / "framework-data.json").read_bytes())["release"]
    paths = [base / name for name in (
        "taxonomy.yml", "provenance.yml", "METHOD.md", "README.md", "CHANGELOG.md",
        "schema/mlsys-taxonomy.linkml.yml", "mlsysbook-alignment.yml", "coverage-ledger.yml",
        "reviews/adoption.md", "reviews/production.md", "reviews/frontier.md", "reviews/standards-check.md",
        "reviews/human-review.md", "reviews/lifecycle.md", "reviews/pilot/README.md",
        "reviews/boundary-resolution/assignment-decisions.json", bundle["archive"],
    )]
    paths += sorted(base.glob("coverage/*.yml"))
    paths += list(_blank_forms(base / "reviews/pilot"))
    downloads = base / "downloads"
    files = json.loads((downloads / "manifest.json").read_bytes())["files"]
    if any(Path(name).name != name for name in files):
        raise ValueError("Invalid download name")
    paths += [downloads / name for name in ("manifest.json", *files)]
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='taxonomy-archive-', dir=output.parent) as temporary:
        stage = Path(temporary)/'snapshot'
        stage.mkdir()
        for path in paths:
            target = stage / path.relative_to(root)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, target)

        frozen = stage / "taxonomy"
        raw = (frozen / "taxonomy.yml").read_bytes()
        source = yaml.load(raw, Loader=getattr(yaml, "CSafeLoader", yaml.SafeLoader))
        version = source["version"]
        if not version.endswith("-draft"):
            raise ValueError("This command archives editorial drafts only")
        revision = hashlib.sha256(raw).hexdigest()
        package = frozen / bundle["archive"]
        candidate = hashlib.sha256(package.read_bytes()).hexdigest()
        if candidate != bundle["archive_sha256"]:
            raise ValueError("Archive failed integrity check")
        public = _check_release(package, frozen / "downloads", revision)
        report = inventory(root)
        _check_inventory(report, public)
        if report["provenance_sha256"] != hashlib.sha256((frozen / "provenance.yml").read_bytes()).hexdigest():
            raise ValueError("Review history changed during freeze")
        report["candidate_sha256"] = candidate
        (stage / "inventory.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        write_packet(stage / "expert", candidate, public, source["relationships"], chapter_rows(root))
        if compare is not None:
            changes = compare_releases(compare, stage / "taxonomy/downloads/mlsys-taxonomy.json")
            target = stage / "changes.json"
            target.write_text(json.dumps(changes, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        hashes = {p.relative_to(stage).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
                  for p in sorted(stage.rglob("*")) if p.is_file()}
        manifest = dict(status="editorial-draft", version=version, revision=revision,
                        candidate_sha256=candidate, files=hashes)
        (stage/'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
        if output.exists():
            raise ValueError('Output was created concurrently; refusing to replace it')
        stage.rename(output)
    return manifest


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--compare', type=Path, help='Previous public mlsys-taxonomy.json')
    args = parser.parse_args()
    result = archive(ROOT, args.output, args.compare)
    print(f"Archived {result['version']} revision {result['revision']} at {args.output}")
