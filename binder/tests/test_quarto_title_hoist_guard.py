"""Regression guard against Quarto's website-mode Jupyter `fixupFrontMatter` bug.

In `project.type: website` builds (all four HTML editions), Quarto's
`quartoMdToJupyter` + `fixupFrontMatter` converts a `.qmd` file lacking a
top-level YAML `title:` into notebook cells and steals the heading of the
first Markdown cell after the first `{python}` cell, hoisting it into the
document title block and deleting the heading from the page body.

Any `.qmd` whose first `{python}` code block is immediately followed (after
blank lines only) by a Markdown heading (`# ...`) triggers this bug unless it
declares a top-level YAML `title:`. Keep the first `{python}` block placed
after the heading (immediately before prose) so the next cell starts with prose.
"""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TOP_LEVEL_TITLE_RE = re.compile(r"^title:\s*\S", re.M)
PY_FENCE_OPEN_RE = re.compile(r"^```\{python\b")
HEADING_RE = re.compile(r"^#{1,6}\s+\S")


def _triggers_fixup_front_matter(qmd_path: Path) -> tuple[int, str] | None:
    text = qmd_path.read_text(encoding="utf-8", errors="replace")
    lines = text.splitlines()

    # Check if YAML frontmatter declares a top-level `title:`
    body_start = 0
    if lines and lines[0].strip() == "---":
        for idx in range(1, len(lines)):
            if lines[idx].strip() == "---":
                fm = "\n".join(lines[1:idx])
                if TOP_LEVEL_TITLE_RE.search(fm):
                    return None
                body_start = idx + 1
                break

    # Find the FIRST ```{python} block in the body
    in_py = False
    for idx in range(body_start, len(lines)):
        line = lines[idx]
        if not in_py and PY_FENCE_OPEN_RE.match(line):
            in_py = True
            continue
        if in_py and line.strip() == "```":
            # Inspect the first non-blank line after the first python block
            for nxt in range(idx + 1, len(lines)):
                if lines[nxt].strip():
                    if HEADING_RE.match(lines[nxt]):
                        return (nxt + 1, lines[nxt].strip())
                    return None
            return None
    return None


def test_no_qmd_triggers_quarto_title_hoist():
    offenders: list[str] = []
    for vol in ("vol1", "vol2", "vol3", "vol4"):
        for qmd in sorted((ROOT / "books" / vol).rglob("*.qmd")):
            if qmd.name.startswith("_"):
                continue
            hit = _triggers_fixup_front_matter(qmd)
            if hit is not None:
                line_no, heading = hit
                offenders.append(f"{qmd.relative_to(ROOT)}:{line_no} -> {heading}")
    assert not offenders, (
        "Quarto website fixupFrontMatter will steal these headings after the first "
        "{python} cell (move the {python} cell right after the heading before prose):\n"
        + "\n".join(offenders)
    )
