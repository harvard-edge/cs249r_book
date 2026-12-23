"""Render both field and chapter graphs using a common Graphviz layout."""

import html
import json
import shutil
import subprocess
import textwrap
import xml.etree.ElementTree as ET

from ..common import ConceptGraphError


def svg_map(data: dict, *, pack_components: bool = False, emphasize_first: bool = True, pad_edge_labels: bool = False, horizontal: bool = False) -> tuple[str, bytes]:
    """Place labels and arrows together, retaining stable IDs for interaction."""
    def quote(value: str) -> str:
        return json.dumps(value, ensure_ascii=False)

    lines = [
        "digraph concepts {",
        'graph [rankdir=TB, bgcolor="white", pad="0.35", nodesep="0.45", ranksep="0.85", splines=polyline, outputorder=edgesfirst];',
        'node [shape=box, style="rounded,filled", fillcolor="#f7f7f7", color="#88949d", penwidth=1.15, fontname="Helvetica Neue", fontsize=16, margin="0.18,0.12"];',
        'edge [fontname="Helvetica Neue", fontsize=12, color="#7a858e", fontcolor="#47535d", arrowsize=0.65];',
    ]
    if horizontal:
        lines.append("graph [rankdir=LR];")
    if pack_components:
        lines.append('graph [pack=true, packmode="array_u3"];')
    for i, node in enumerate(data["nodes"]):
        label = quote("\n".join(textwrap.wrap(node["label"], 23)))
        extra = ', fillcolor="#fcebed", color="#a51c30", penwidth=1.8' if i == 0 and emphasize_first else ""
        lines.append(
            f"{quote(node['id'])} [id={quote('concept-' + node['id'])}, label={label}, tooltip={quote(node['summary'])}{extra}];"
        )
    for edge in data["edges"]:
        if pad_edge_labels:
            words = "<BR/>".join(html.escape(line) for line in textwrap.wrap(edge["label"], 28))
            label = '<<TABLE BORDER="0" CELLBORDER="0" CELLSPACING="0" CELLPADDING="5"><TR><TD>' + words + '</TD></TR></TABLE>>'
        else:
            label = quote("\n".join(textwrap.wrap(edge["label"], 23)))
        lines.append(
            f"{quote(edge['source'])} -> {quote(edge['target'])} [id={quote('relation-' + edge['id'])}, label={label}];"
        )
    dot = "\n".join(lines + ["}"]) + "\n"
    if not shutil.which("dot"):
        raise ConceptGraphError("Graphviz 'dot' is required to build maps")
    try:
        raw = subprocess.check_output(
            ["dot", "-Tsvg"], input=dot.encode(), stderr=subprocess.PIPE
        )
    except subprocess.CalledProcessError as exc:
        raise ConceptGraphError(exc.stderr.decode()) from exc
    root = ET.fromstring(raw)
    root.set("font-family", "Helvetica Neue, Helvetica, Arial, sans-serif")
    for text in root.findall(
        ".//{http://www.w3.org/2000/svg}g[@class='edge']/{http://www.w3.org/2000/svg}text"
    ):
        text.set("paint-order", "stroke")
        text.set("stroke", "white")
        text.set("stroke-width", "4")
        text.set("stroke-linejoin", "round")
    root.set("role", "group")
    root.set("aria-label", data["title"])
    ET.register_namespace("", "http://www.w3.org/2000/svg")
    ET.register_namespace("xlink", "http://www.w3.org/1999/xlink")
    return dot, ET.tostring(root, encoding="utf-8", xml_declaration=True)
