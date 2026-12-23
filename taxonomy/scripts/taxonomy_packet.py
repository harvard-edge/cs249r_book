"""Make review inputs from the frozen vocabulary without proposed answers.

Keep the chapter declarations separate from the field vocabulary. These
editorial materials do not constitute a held-out set for a retrieval study.
"""
import csv
from hashlib import sha256
import json
from pathlib import Path
import sys

_TAXONOMY_DIR = Path(__file__).resolve().parents[1]
if str(_TAXONOMY_DIR) not in sys.path:
    sys.path.insert(0, str(_TAXONOMY_DIR))

from mlsys_taxonomy.book.concept_coverage import coverage_report  # noqa: E402
from mlsys_taxonomy.book.concept_graph import load_graph  # noqa: E402


def chapter_rows(root):
    """Select declaration fields explicitly so suggestions cannot leak into the packet."""
    graph = load_graph(root)
    report = coverage_report(root, graph=graph)
    hashes = {}
    for item in report["inventory"]:
        source = item["source"]
        if source not in hashes:
            hashes[source] = sha256((root / source).read_bytes()).hexdigest()
        claims = graph["chapters"][item["chapter"]]["contract"].get("claims", {})
        yield dict(item=item["inventory_id"], volume=item["volume"], chapter=item["chapter"],
                   role=item["role"], label=item["label"], claim=claims.get(item["label"], ""),
                   source=source, source_sha256=hashes[source])


def _sheet(path: Path, digest: str, rows):
    """Reject duplicate keys and accidental changes to the columns within a sheet."""
    keys = set()
    writer = None
    with path.open("w", newline="", encoding="utf-8") as stream:
        for row in rows:
            if row["item"] in keys:
                raise ValueError(f"Duplicate review item in {path.name}: {row['item']}")
            keys.add(row["item"])
            if writer is None:
                writer = csv.DictWriter(stream, ["candidate_sha256", *row], lineterminator="\n")
                writer.writeheader()
            writer.writerow(dict(candidate_sha256=digest, **row))
    if not keys:
        raise ValueError(f"Empty review sheet: {path.name}")


def write_packet(folder, digest, public, relationships, chapters):
    """Supply definitions and reading locators without the editors' classifications."""
    folder.mkdir()
    subjects = []
    for group in public["groups"]:
        for area in group["areas"]:
            for s in area["subjects"]:
                subjects.append(dict(item=s["id"], group=group["label"], area=area["label"],
                                     label=s["label"], definition=s["definition"],
                                     includes=" | ".join(s["includes"]), excludes=" | ".join(s["excludes"])))
    concepts = []
    terms = []
    labels = {}
    for c in public["concepts"]:
        cid = c["id"]
        labels[cid] = c["label"]
        concepts.append(dict(item=cid, label=c["label"], definition=c["definition"],
                             subject=c["home_id"], reading_scope=c["reading_scope"],
                             references=" ".join(c["references"])))
        for term in c["aliases"]:
            identity = json.dumps([cid, term], ensure_ascii=False).encode("utf-8")
            terms.append(dict(item="term-" + sha256(identity).hexdigest(), concept=cid,
                              label=c["label"], definition=c["definition"], term=term))
    relations = {r["id"]: r for r in public["relations"]}
    edges = []
    for e in relationships:
        meaning = relations[e["relation"]]
        edges.append(dict(item=e["id"], source=e["source"], source_label=labels[e["source"]],
                          relation=e["relation"], forward=meaning["forward"], inverse=meaning["inverse"],
                          predicate=e["predicate"], target=e["target"], target_label=labels[e["target"]],
                          conditions=e["conditions"], references=" ".join(e["references"])))
    readings = (dict(item=r["id"], title=r["title"], scope=r["scope"], url=r["url"])
                for r in public["readings"])
    for name, records in (("subjects", subjects), ("concepts", concepts), ("terms", terms),
                          ("relationships", edges), ("readings", readings), ("chapters", chapters)):
        _sheet(folder / f"{name}.csv", digest, records)
