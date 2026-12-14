"""Build a static explorer around the same interface used by the Quarto site."""

import json
import re
from pathlib import Path

# Publish only the assets the browser needs, never the source directory.
_ASSETS = (
    "LICENSE.md",
    "study.css",
    "study.js",
    "vendor/cytoscape.min.js",
    "vendor/LICENSE.cytoscape",
)


def explorer_artifacts(
    source: Path, *, graph: bytes | None = None
) -> dict[Path, bytes]:
    """Return public paths relative to the standalone site's document root.

    The engine supplies framework-data.json, downloads and the release archive.
    Keep the shared workspace a single raw HTML block so neither embedding
    depends on a second Markdown renderer or a duplicate copy of the interface.
    """
    source = source.resolve()

    def asset(name: str) -> Path:
        path = source / name
        if path.resolve() != path or not path.is_file():
            raise ValueError(f"Missing or linked explorer asset: {name}")
        return path

    workspace = asset("_workspace.qmd").read_text(encoding="utf-8").strip()
    match = re.fullmatch(r"`{3}\{=html\}\n(.*)\n`{3}", workspace, re.DOTALL)
    if not match or "```" in match[1]:
        raise ValueError("_workspace.qmd must contain one raw HTML block")
    # Reject nested or missing boundaries before stripping a passage. Otherwise
    # one missing end marker could silently remove much of the explorer.
    markers = re.findall(r"<!-- (/?)book-only -->", match[1])
    if markers != ["", "/"] * (len(markers) // 2):
        raise ValueError("Unpaired book-only marker in _workspace.qmd")
    body = re.sub(
        r"<!-- book-only -->.*?<!-- /book-only -->", "", match[1], flags=re.DOTALL
    )

    body = body.replace(
        "<!-- edition-note -->",
        '<p class="bok-cite-meta">This edition counts evidence from checklists. '
        "It omits book passages, chapter counts and StaffML question counts. "
        "Blank counts mean the collection was outside this build.</p>",
    )

    template = asset("src/visualization/templates/index.html").read_text(encoding="utf-8")
    marker = "<!-- workspace -->"
    if template.count(marker) != 1:
        raise ValueError("Expected one workspace placeholder in visualization/templates/index.html")
    # Browsers block fetch() from file URLs. Use the exact compiled JSON for
    # the extracted site. Escaping '<' keeps authored text inside the data block
    # even when a term contains an HTML closing tag. A check-only call omits it.
    if graph is not None:
        payload = json.dumps(
            json.loads(graph), ensure_ascii=False, separators=(",", ":")
        )
        payload = payload.replace("<", r"\u003c")
        body += f'\n<script type="application/json" id="bok-data">{payload}</script>'
    page = template.replace(marker, body)
    result = {Path(name): asset(name).read_bytes() for name in _ASSETS}
    result[Path("index.html")] = page.encode("utf-8")

    # Keep old inbound hashes and subdirectory deployments working alike.
    redirect = asset("src/visualization/templates/redirect.html").read_bytes()
    for alias in ("field.html", "taxonomy-study.html"):
        result[Path(alias)] = redirect
    return result
