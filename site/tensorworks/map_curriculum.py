"""Print a reading map and show gaps for this campaign only."""

import re
from pathlib import Path

from build import HERE, ROOT, read_yaml, validate


def render():
    rows = read_yaml(HERE / "curriculum.yml")
    taxonomy = read_yaml(ROOT / "taxonomy/taxonomy.yml")
    terms = validate(rows, taxonomy)
    chapters = []
    for config in sorted((ROOT / "books/config").glob("_quarto-html-vol?.yml")):
        for path in read_yaml(config)["project"]["render"]:
            if re.fullmatch(r"vol\d+/\d+_[^/]+/[^/]+\.qmd", path):
                chapters.append(str(Path(path).parent))
    mapped = {r["chapter"] for r in rows}
    if not mapped.issubset(chapters) or len(set(chapters)) != len(chapters):
        raise ValueError("Check the numbered chapter list")
    trips = sum(bool(r.get("game")) for r in rows)
    print("# Copper Valley reading map\n")
    print(
        f"The game has {len(rows) - trips} workshop contracts and {trips} side trips. "
        f"The proposed design uses {len(terms)} field concepts and points to {len(mapped)} "
        f"of {len(chapters)} numbered chapters in the HTML render lists.\n"
    )
    print(
        f"Source · [MLSysBook taxonomy](https://mlsysbook.ai/taxonomy/) {taxonomy['version']} "
        "under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). "
        "A dagger (†) marks a field ID paired with that learner passage in the draft alignment. "
        "Other pairings are game proposals. A link establishes neither chapter coverage nor student mastery.\n"
    )
    print("## What the player changes\n")
    for r in rows:
        kind = "Side trip" if r.get("game") else "Contract"
        slug = r["chapter"].split("/")[-1]
        url = f"https://mlsysbook.ai/{r['chapter']}/{slug}.html#{r['section']}"
        print(f"### {kind} {r['level']} · {r['title']}\n")
        print(f"{r['decision']} {r['reversal']}\n")
        print(f"**Watch for** · {r['evidence']}\n")
        print(f"**Transfer** · {r['transfer']}\n")
        print(f"**Model** · {r['model']}\n")
        print(f"[{r['teaches']}]({url}) · `{r['passage']}`\n")
        for key in r["concepts"]:
            marker = "†" if key in r["related"] else ""
            print(
                f"- {terms[key]['label']} · [`{key}`](https://mlsysbook.ai/taxonomy/#concept={key}){marker}"
            )
        print()
    print("## Chapter inventory\n")
    print(
        "A blank row means this game has no direct reading link. Other MLSysBook materials may address that chapter.\n"
    )
    print("| Numbered chapter | Linked missions |\n|---|---|")
    for chapter in chapters:
        titles = [r["title"] for r in rows if r["chapter"] == chapter]
        print(f"| {chapter} | {', '.join(titles)} |")


if __name__ == "__main__":
    render()
