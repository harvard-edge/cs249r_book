"""Recount both relationship diagrams directly from taxonomy.yml.

Run against a rendered site with Playwright, Chromium and PyYAML installed:
    python3 site/scripts/check_taxonomy_relationships.py http://localhost:8768/taxonomy/ --deep --output observed.json

The default checks every filter, grid cell, margin, curve, summary and ranking.
--deep also selects every cell, area and subject, including empty cells, and
checks each statement and condition in its panel, including collapsed lists.
"""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import re
from urllib.parse import urlsplit

from playwright.sync_api import sync_playwright
import yaml

SOURCE = Path(__file__).resolve().parents[2] / "taxonomy/taxonomy.yml"

# Independent of the explorer's kind-based grouping. The failure kind includes
# both causes and mitigations, which belong on opposite sides of this split.
FAMILIES = {
    "limits": {"limits", "causes"},
    "levers": {
        "implements",
        "enables",
        "produces",
        "reduces",
        "increases",
        "determines",
        "mitigates",
    },
    "structure": {"uses", "requires", "specializes", "part-of"},
    "eval": {"measures", "detects", "alternative-to", "trades-off"},
}


# The SVG is replaced on every click. Re-query each target and read only the
# rendered DOM, including screen-reader labels, without accessing controller data.
OBSERVE = """deep => {
    const stage = document.querySelector('#bok-coupling-stage');
    const panel = document.querySelector('#bok-coupling-panel');
    const read = (root, selector, fn) => Array.from(root.querySelectorAll(selector), fn);
    const text = el => el.textContent.trim();
    const summary = () => read(panel, '.bok-viz-panel-sub', text);
    const svg = stage.querySelector('svg');
    const result = {
        visible: !!svg && svg.checkVisibility({checkOpacity: true, checkVisibilityCSS: true})
          && svg.getBoundingClientRect().width > 0 && svg.getBoundingClientRect().height > 0,
        title: text(panel.querySelector('.bok-viz-panel-title')),
        summary: summary(),
        description: text(stage.querySelector('desc')),
        ranking: read(panel, '[data-select-pair]', e =>
            [e.dataset.selectPair, text(e.querySelector('.bok-code').parentElement), text(e.querySelector('.bok-mono'))]),
        ties: read(panel, '.bok-viz-prop-group > .bok-muted', text),
        labels: read(stage, '[data-dsm-area]', e => [e.dataset.dsmArea, text(e)]),
        cells: read(stage, '.viz-dsm-cell', e => [
            e.dataset.dsmFrom, e.dataset.dsmTo, e.querySelector('text')?.textContent ?? '',
            e.getAttribute('aria-label'), text(e.querySelector('title'))]),
        margins: read(stage, 'rect > title', e => [text(e), text(e.parentElement.nextElementSibling)]),
        areas: read(stage, '[data-wheel-area]', e => [e.dataset.wheelArea, text(e)]),
        subjects: read(stage, '[data-wheel-subj]', e =>
            [e.dataset.wheelSubj, text(e.querySelector('.viz-subj-name')),
             text(e.querySelector('tspan:not(.viz-subj-name)'))]),
        curves: read(stage, '.viz-bundle-edge', e => [e.dataset.u, e.dataset.v, e.getAttribute('stroke-width')])
    };
    if (!deep) return result;

    function inspect(selector) {
        stage.querySelector(selector).dispatchEvent(new MouseEvent('click', {bubbles: true}));
        return {
            summary: summary(),
            title: text(panel.querySelector('.bok-viz-panel-title')),
            link: panel.querySelector('.bok-viz-panel-sub a')?.hash,
            groups: read(panel, '.bok-viz-prop-group', group => ({
                label: text(group.querySelector('.bok-viz-prop-label')),
                items: read(group, 'li', li => [
                    ...read(li, 'a', a => a.hash), ...read(li, 'a', text),
                    ...read(li, '.bok-mono', text), text(li.querySelector('.bok-verb')),
                    li.querySelector('.bok-cond')?.textContent ?? ''
                ])
            }))
        };
    }
    result.panels = {};
    for (const [a,b] of result.cells)
        result.panels[a+'__'+b] = inspect(`[data-dsm-from="${a}"][data-dsm-to="${b}"]`);
    for (const [a] of result.areas) result.panels[a] = inspect(`[data-wheel-area="${a}"]`);
    for (const [s] of result.subjects) result.panels[s] = inspect(`[data-wheel-subj="${s}"]`);
    for (const a of new Set(result.labels.map(([id]) => id)))
        result.panels[a] = inspect(`[data-dsm-area="${a}"]`);
    panel.querySelector('[data-clear-coupling]').click();
    return result;
}"""


def numbers(lines):
    """Read counts without mistaking P1 or P1.2 for counts."""
    text = re.sub(r"\b[A-Z]\d+(?:\.\d+)?\b", "", " ".join(lines))
    return [int(n) for n in re.findall(r"\d+", text.replace(",", ""))]


def display(record):
    return record.get("display_label") or record["label"]


def check_view(source, edges, mode, view, deep):
    """Compute the reference counts from primary homes, ignoring secondary tags."""
    areas = {a["id"]: a for a in source["areas"]}
    subjects = {s["id"]: s for a in areas.values() for s in a["rows"]}
    area_of = {s["id"]: a["id"] for a in areas.values() for s in a["rows"]}
    concepts = {c["id"]: c for c in source["concepts"]}
    cells, curves = Counter(), Counter()
    incoming, outgoing = Counter(), Counter()
    panels = defaultdict(lambda: defaultdict(list))
    for edge in edges:
        u, v = concepts[edge["source"]], concepts[edge["target"]]
        x, y = u["home"], v["home"]
        a, b = area_of[x], area_of[y]
        cells[a, b] += 1
        if a != b:
            outgoing[a] += 1
            incoming[b] += 1
        if x != y:
            curves[x, y] += 1
        if deep:
            item = [
                f"#concept={u['id']}",
                f"#concept={v['id']}",
                u["label"],
                v["label"],
                f"({subjects[x]['code']})",
                f"({subjects[y]['code']})",
                edge["predicate"],
                edge.get("conditions", ""),
            ]
            if a != b:
                panels[f"{a}__{b}"]["forward"].append(item)
                panels[a]["out"].append(item)
                panels[b]["in"].append(item)
            else:
                group = "inside" if x == y else "between"
                panels[f"{a}__{a}"][group].append(item)
                panels[a][group].append(item)
            if x != y:
                panels[x]["out"].append(item)
                panels[y]["in"].append(item)
            else:
                panels[x]["inside"].append(item)

    cross, inter = sum(outgoing.values()), sum(curves.values())
    within = len(edges) - inter
    totals = [len(edges), cross, inter - cross, within]
    note = [cross, len(edges) - cross] if mode == "dsm" else [inter, len(curves), within]
    assert numbers(view["summary"]) == totals + note, (view["summary"], totals + note)

    # Ties may be presented in any order, including at the ten-pair cutoff.
    ranking = view["ranking"]
    scores = sorted((n for (a, b), n in cells.items() if a != b), reverse=True)
    assert [int(n) for _, _, n in ranking] == scores[:10], ranking
    assert len({key for key, _, _ in ranking}) == len(ranking), ranking
    for key, label, n in ranking:
        a, b = key.split("__")
        assert a != b and cells[a, b] == int(n), (key, n)
        codes = f"{areas[a]['code']} → {areas[b]['code']}"
        assert label == f"{codes}{display(areas[a])} → {display(areas[b])}", (key, label)

    if mode == "dsm":
        check_grid(view, areas, cells, outgoing, incoming)
    else:
        check_wheel(view, areas, subjects, curves, len(source["groups"]))

    if deep:
        expected = {f"{a}__{b}" for a in areas for b in areas} if mode == "dsm" else set(subjects)
        assert set(view["panels"]) == expected | set(areas), "missing drill-downs"
        for key, detail in view["panels"].items():
            check_panel(key, detail, panels[key], areas, subjects, cells)

    if ranking:
        cutoff = int(ranking[-1][-1])
        omitted = sum(n >= cutoff for n in scores) - len(ranking)
        assert numbers(view["ties"]) == ([omitted] if omitted else []), (
            "additional tied pairs",
            view["ties"],
            omitted,
        )


def check_grid(view, areas, cells, outgoing, incoming):
    """Compare labels, marginal counts and both visible and accessible cell values."""
    assert numbers([view["description"]]) == [sum(cells.values())]
    labels = [(a, f"{r['code']} {display(r)}") for a, r in areas.items()]
    assert Counter(map(tuple, view["labels"])) == Counter(labels * 2), "axis labels"
    order = [a for a, _ in view["labels"][::2]]
    assert [a for a, _ in view["labels"][1::2]] == order, "axis order"
    assert [(a, b) for a, b, *_ in view["cells"]] == [
        (a, b) for a in order for b in order
    ], "grid order"
    margins = []
    for a in order:
        code = areas[a]["code"]
        margins.append([f"{code} outgoing to other areas: {outgoing[a]}", str(outgoing[a])])
        margins.append([f"{code} incoming from other areas: {incoming[a]}", str(incoming[a])])
    assert view["margins"] == margins, "cross-area margins"
    for a, b, value, aria, title in view["cells"]:
        n = cells[a, b]
        assert value == str(n or ""), (a, b, value, n)
        assert (
            aria == f"{areas[a]['label']} to {areas[b]['label']}: {n} recorded relationships"
        ), aria
        left, right = (f"{areas[k]['code']} ({display(areas[k])})" for k in (a, b))
        assert title == f"{left} → {right}: {n} relationships", title


def check_wheel(view, areas, subjects, curves, group_count):
    """One curve per ordered subject pair, scaled by relationship multiplicity."""
    assert numbers([view["description"]]) == [
        len(areas),
        group_count,
        sum(curves.values()),
        len(curves),
    ]
    assert sorted(view["areas"]) == sorted([a, r["code"]] for a, r in areas.items()), "wheel areas"
    assert sorted(view["subjects"]) == sorted(
        [s, display(r), r["code"]] for s, r in subjects.items()
    ), "wheel subjects"
    assert sorted((u, v) for u, v, _ in view["curves"]) == sorted(curves), "directed curves"
    for u, v, width in view["curves"]:
        assert float(width) == round(min(2.6, 0.55 + curves[u, v] ** 0.5 * 0.52), 2), (
            u,
            v,
            width,
        )


def check_panel(key, detail, lists, areas, subjects, cells):
    """Area panels have distinct outgoing, incoming, cross-subject and internal lists."""
    out, inc, between, inside = (len(lists[k]) for k in ("out", "in", "between", "inside"))
    if "__" in key:
        a, b = key.split("__")
        assert detail["title"].startswith(f"{areas[a]['code']} → {areas[b]['code']} · "), (
            key,
            detail["title"],
        )
        if a == b:
            counts, groups = [between + inside, between, inside], ["between", "inside"]
        else:
            counts, groups = [cells[a, b], cells[b, a]], ["forward"]
    else:
        record = areas[key] if key in areas else subjects[key]
        assert detail["title"] == f"{record['code']} {record['label']}", (key, detail["title"])
        kind = "area" if key in areas else "subject"
        assert detail["link"] == f"#{kind}={key}", (key, detail["link"])
        counts, groups = [out, inc], ["out", "in"]
        if key in areas:
            counts.extend([between + inside, between])
            groups.append("between")
        counts.append(inside)
        if inside:
            groups.append("inside")
    assert numbers(detail["summary"]) == counts, (key, detail["summary"], counts)
    assert len(detail["groups"]) == len(groups), (key, groups)
    for name, group in zip(groups, detail["groups"]):
        assert numbers([group["label"]]) == [len(lists[name])], (key, group["label"])
        assert sorted(group["items"]) == sorted(lists[name]), (key, name, "statements")


def restrict_to_site(page, url):
    """Keep third-party fonts and analytics out of repeatable browser checks."""
    origin = urlsplit(url).netloc

    def handle(route):
        if urlsplit(route.request.url).netloc == origin:
            route.continue_()
        else:
            route.abort()

    page.route("**/*", handle)


def check_relationships(page, deep=False, output=None, source_path=SOURCE):
    """Check a loaded taxonomy home page. Keep browser observations even on failure."""
    if not __debug__:
        raise RuntimeError("Run without -O so Python assertions execute.")
    raw = source_path.read_bytes()
    source = yaml.load(raw, Loader=getattr(yaml, "CSafeLoader", yaml.SafeLoader))
    relations = [rel for family in FAMILIES.values() for rel in family]
    assert sorted(relations) == sorted(r["id"] for r in source["relations"]), "family partition"
    observed = {"source_sha256": sha256(raw).hexdigest(), "views": {}}
    failures = []
    filters = page.locator("[data-coupling-fam]")
    filters.first.wait_for()
    names = filters.evaluate_all("buttons => buttons.map(b => b.dataset.couplingFam)")
    assert sorted(names) == sorted(["all", *FAMILIES]), names
    for family in names:
        edges = [
            e
            for e in source["relationships"]
            if family == "all" or e["relation"] in FAMILIES[family]
        ]
        button = page.locator(f'[data-coupling-fam="{family}"]')
        button.click()
        for mode in ("dsm", "wheel"):
            page.locator(f'[data-coupling-mode="{mode}"]').click()
            key = f"{family}/{mode}"
            view = page.evaluate(OBSERVE, deep)
            observed["views"][key] = view
            try:
                assert view["visible"], "diagram is hidden or has no area"
                assert view["title"] == button.text_content(), view["title"]
                check_view(source, edges, mode, view, deep)
            except AssertionError as exc:
                failures.append(f"{key} {exc or 'diagram description'}")
    page.locator('[data-coupling-fam="all"]').click()
    if output:
        output.write_text(json.dumps(observed, ensure_ascii=False) + "\n", encoding="utf-8")
    if failures:
        raise AssertionError("\n".join(failures))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("url")
    parser.add_argument("--deep", action="store_true")
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch()
        page = browser.new_page(reduced_motion="reduce")
        restrict_to_site(page, args.url)
        page.goto(args.url, wait_until="networkidle")
        check_relationships(page, args.deep, args.output, args.source)
        browser.close()
    print("Relationship grid and wheel checks passed.")
