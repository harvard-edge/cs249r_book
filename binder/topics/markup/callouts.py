"""A callout has a type the book defines, a title, and its default icon.

Bad: ``::: {.callout-tip icon=false}``.
Good: ``::: {.callout-tip title="Why bandwidth binds first"}``.

The types come from ``books/config/shared/base/custom-numbered-blocks.yml``.
Learning objectives are the exception on titles: their label is generated.
"""

from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path
from typing import Iterator

import yaml

from binder.cli.core.project_config import default_repo_root
from binder.cli.core.qmd import lines_outside_code
from binder.topics.check import Check, Finding, Page
from binder.topics.markup.markdown import parse_div_opening

BLOCKS_FILE = "custom-numbered-blocks.yml"
_QUARTO_TYPES = frozenset(
    f"callout-{name}" for name in ("note", "tip", "warning", "caution", "important")
)
_UNTITLED_TYPE = "callout-learning-objectives"
_TITLE = re.compile(r"\btitle\s*=")


@lru_cache(maxsize=None)
def allowed_types(blocks_file: Path) -> frozenset[str]:
    """Return Quarto's callout types and those the book's configuration adds."""
    loader = getattr(yaml, "CSafeLoader", yaml.SafeLoader)
    config = yaml.load(blocks_file.read_text(encoding="utf-8"), Loader=loader)
    names = {
        name for extension in config["filter-metadata"].values() for name in extension["classes"]
    }
    return _QUARTO_TYPES | {name for name in names if name.startswith("callout-")}


def find(page: Page) -> Iterator[Finding]:
    """Report each callout with a wrong type, title, or icon setting."""
    allowed = allowed_types(default_repo_root() / "books/config/shared/base" / BLOCKS_FILE)
    for number, line in lines_outside_code(page.lines):
        text = line.strip()
        div = parse_div_opening(text)
        if div and div.callouts:
            for code, message, severity in _problems(div.attributes, div.callouts, allowed):
                yield Finding(number, code, message, context=text[:160], severity=severity)


def _problems(
    attributes: str, callouts: tuple[str, ...], allowed: frozenset[str]
) -> Iterator[tuple[str, str, str]]:
    """Yield the code, message, and severity of each problem with one callout."""
    if "icon=false" in attributes:
        yield (
            "callout_icon_false",
            "Remove icon=false; callout icons should follow the type default",
            "error",
        )
    titled = _TITLE.search(attributes) is not None
    for name in callouts:
        if name not in allowed:
            yield (
                "unsupported_callout_type",
                f"Unsupported callout type .{name}; use a type from book-prose §4",
                "error",
            )
        if name == _UNTITLED_TYPE and titled:
            yield (
                "learning_objectives_explicit_title",
                "Learning Objectives callouts use the auto-generated label; omit title=",
                "warning",
            )
        elif name != _UNTITLED_TYPE and not titled:
            yield (
                "callout_missing_title",
                f".{name} callout needs an explicit chapter-specific title",
                "error",
            )


CHECK = Check(
    group="markup",
    name="callouts",
    report_name="callouts",
    description="Callout types, required titles, and unsupported attributes",
    find=find,
    note="supported callout types, titles, and attributes",
    rule_file=BLOCKS_FILE,
)
