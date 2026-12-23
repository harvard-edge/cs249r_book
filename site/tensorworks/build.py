"""Compile an offline game and its proposed reading paths from the field taxonomy."""

import argparse
import json
import re
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SRC = HERE / "src"
OUT = HERE.parent / "assets/games/copper-valley.html"


def read_yaml(path):
    return yaml.load(
        path.read_text(), Loader=getattr(yaml, "CSafeLoader", yaml.SafeLoader)
    )


def validate(rows, taxonomy):
    concepts = {c["id"]: c for c in taxonomy["concepts"]}
    links = read_yaml(ROOT / "taxonomy/mlsysbook-alignment.yml")["links"]
    related = {
        (link["concept"], link["book_concept"])
        for link in links
        if link["relation"] == "related-passage"
    }
    ids = set()
    levels = []
    paths = set()
    for row in rows:
        key = row["id"]
        if not re.fullmatch("[a-z]+", key) or key in ids:
            raise ValueError(f"Invalid or duplicate mission {key}")
        ids.add(key)
        for field in ("decision", "model", "reversal", "transfer", "evidence", "title"):
            if not row[field].strip():
                raise ValueError(f"{key} needs {field}")
        level = row["level"]
        if not row.get("game"):
            levels.append(level)
        if level != len(levels) or level < 1:
            raise ValueError(f"Unordered mission {key}")
        refs = row["concepts"]
        if not refs or len(set(refs)) != len(refs) or not concepts.keys() >= set(refs):
            raise ValueError(f"Invalid concepts for {key}: {refs}")
        paths.update(refs)
        volume, name = row["chapter"].split("/")
        chapter = f"{volume}/{name}/{name}.qmd"
        config = ROOT / f"books/config/_quarto-html-{volume}.yml"
        if (
            not (ROOT / "books" / chapter).is_file()
            or chapter not in read_yaml(config)["project"]["render"]
        ):
            raise ValueError(f"Missing chapter {chapter}")
        (plan_path,) = (ROOT / "books" / row["chapter"]).glob("*_concepts.yml")
        plan = read_yaml(plan_path)["concept_map"]
        passages = {item["id"]: item for item in plan["learner_graph"]["concepts"]}
        passage = passages.get(row["passage"])
        if not passage or plan["source"] != f"{name}.qmd":
            raise ValueError(f"Missing learner passage for {key}")
        row["section"] = passage["section"]
        row["teaches"] = passage["teaches"]
        if row["teaches"] not in plan["claims"]:
            raise ValueError(f"No chapter claim for {key}")
        if f"#{row['section']}" not in (ROOT / "books" / chapter).read_text():
            raise ValueError(f"Stale section anchor for {key}")
        row["related"] = [ref for ref in refs if (ref, row["passage"]) in related]
    return {
        key: {k: concepts[key][k] for k in ("label", "definition", "home")}
        for key in sorted(paths)
    }


def literal(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":")).replace(
        "<", r"\u003c"
    )


def build():
    rows = read_yaml(HERE / "curriculum.yml")
    taxonomy = read_yaml(ROOT / "taxonomy/taxonomy.yml")
    terms = validate(rows, taxonomy)
    games = {}
    for row in rows:
        if row.get("game"):
            key = row["id"]
            path = (
                OUT.with_name("tensorworks.html")
                if key == "switchyard"
                else SRC / f"{key}.html"
            )
            games[key] = path.read_text()
            if "valley-clear" not in games[key]:
                raise ValueError(f"{key} lacks a finish event")

    def source(name):
        return (SRC / name).read_text()

    js = ["'use strict';", "// ENGINE START", source("core.js"), "// ENGINE END"]
    js.extend(source(f"art/{name}.js") for name in ("hardware", "garage", "valley"))
    js.extend(
        [
            f"const catalog={literal(rows)}, terms={literal(terms)}, "
            f"edition={literal(taxonomy['version'])}, adventures={literal(games)};"
        ]
    )
    js.extend(
        source(f"{name}.js") for name in ("storage", "world", "expeditions", "ui")
    )
    js.append("startMap();")
    code = "\n".join(js)
    if "</script" in code.lower():
        raise ValueError("Unescaped script boundary")
    html = source("shell.html").replace("/* VALLEY_CSS */", source("valley.css"))
    if html.count("<!-- GAME -->") != 1:
        raise ValueError("Missing game insertion point")
    return html.replace("<!-- GAME -->", f"<script>\n{code}\n</script>")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    output = build()
    if args.check:
        if OUT.read_text() != output:
            raise SystemExit(
                "Run python3 site/tensorworks/build.py to refresh Copper Valley."
            )
    else:
        OUT.write_text(output)
