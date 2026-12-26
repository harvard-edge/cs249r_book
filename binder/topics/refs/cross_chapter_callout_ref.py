r"""``\ref{}`` only points to a callout in the same chapter.

Bad: ``napkin math \ref{nbk-a}`` in a chapter that does not define ``nbk-a``. Each
chapter is its own HTML page, so the reader sees the raw command. Good: cite the
section with ``@sec-``.

Known gaps: with ``--path <file>`` the other chapters are not read, so nothing is
found; and Volume I still has references to definitions in other chapters.
"""

from __future__ import annotations

import re
from typing import Iterator, Sequence

from binder.cli.core.callout_blocks import BLOCKS_FILE, local_numbered_prefixes
from binder.cli.core.project_config import resolve_volume_names
from binder.topics.check import Check, Finding, Page


def _id_pattern() -> str:
    return rf"((?:{'|'.join(local_numbered_prefixes())})-[\w-]+)"


def find_across(pages: Sequence[Page]) -> Iterator[tuple[Page, Finding]]:
    """Report each reference to a callout that another page defines."""
    id_pat = _id_pattern()
    definition_re = re.compile(r"\{#" + id_pat)
    reference_re = re.compile(r"\\ref\{" + id_pat + r"\}")
    vol_re = re.compile(rf"(?:^|/)({'|'.join(map(re.escape, resolve_volume_names()))})/")
    defined_in = {m[1]: page.path for page in pages for m in definition_re.finditer(page.text)}
    for page in pages:
        volume = vol_re.search(page.path)
        if not volume:
            continue
        for number, line in enumerate(page.lines, 1):
            for match in reference_re.finditer(line):
                label = match[1]
                if volume[1] == "vol1" and label.startswith(("dfn-", "thrm-")):
                    continue
                home = defined_in.get(label, page.path)
                if home != page.path:
                    yield page, Finding(
                        number,
                        "cross_chapter_callout_ref",
                        f"\\ref{{{label}}} is defined in {home}; "
                        "cite its section with @sec- instead.",
                        context=line.strip()[:100],
                    )


CHECK = Check(
    group="markup",
    name="cross-chapter-callout-ref",
    report_name="cross-chapter-callout-ref",
    description="Flag cross-chapter \\ref to callout ids",
    find_across=find_across,
    note="\\ref{} to a notebook/war-story/checkpoint defined in another file renders raw in "
    "HTML; point to its section instead",
    rule_file=BLOCKS_FILE,
)
