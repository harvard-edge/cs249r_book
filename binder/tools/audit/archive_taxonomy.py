"""Freeze a local versioned draft snapshot; never deploy or certify a release.

Run concepts build first. Usage: archive_taxonomy.py OUTPUT_DIR [--compare PREVIOUS_JSON]
The output must not exist. Its manifest pins every included byte, including the
source and provenance; no timestamps or study outcomes are invented.
"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import yaml

ROOT = Path(__file__).resolve().parents[3]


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


def archive(root, output, compare=None):
    output = output.resolve()
    if output.exists():
        raise ValueError('Archive output already exists; snapshots are immutable')
    subprocess.run([str(root/'binder/binder'), 'concepts', 'build', '--check'], cwd=root, check=True)
    source = root/'taxonomy/taxonomy.yml'
    version = yaml.safe_load(source.read_text())['version']
    if not version.endswith('-draft'):
        raise ValueError('This command archives editorial drafts, not reviewed releases')
    paths = [root/'taxonomy'/name for name in ('taxonomy.yml', 'provenance.yml', 'METHOD.md', 'README.md', 'CHANGELOG.md', 'schema/mlsys-taxonomy.linkml.yml')]
    paths += sorted(p for p in (root/'taxonomy/downloads').iterdir() if p.is_file())
    data = root / "taxonomy/framework-data.json"
    bundle = json.loads(data.read_bytes())["release"]
    path = root / "taxonomy" / bundle["archive"]
    if hashlib.sha256(path.read_bytes()).hexdigest() != bundle["archive_sha256"]:
        raise ValueError("Archive failed integrity check")
    paths.append(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='taxonomy-archive-', dir=output.parent) as temporary:
        stage = Path(temporary)/'snapshot'
        stage.mkdir()
        hashes = {}
        for path in paths:
            relative = path.relative_to(root)
            target = stage/relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, target)
            hashes[str(relative)] = hashlib.sha256(target.read_bytes()).hexdigest()
        if compare is not None:
            changes = compare_releases(compare, stage / "taxonomy/downloads/mlsys-taxonomy.json")
            target = stage / "changes.json"
            target.write_text(json.dumps(changes, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            hashes[target.name] = hashlib.sha256(target.read_bytes()).hexdigest()
        manifest = dict(status='editorial-draft', version=version,
                        revision=hashes['taxonomy/taxonomy.yml'], files=hashes)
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
