"""Every ``.json`` file in the book parses.

Bad: ``{"title": "Memory",}``. Good: ``{"title": "Memory"}``.
"""

from __future__ import annotations

import json
from typing import Iterator

from binder.topics.check import Check, Finding, Page


def find(page: Page) -> Iterator[Finding]:
    """Report the first syntax error in the file."""
    try:
        json.loads(page.text)
    except json.JSONDecodeError as error:
        yield Finding(error.lineno, "json-syntax", f"Invalid JSON: {error.msg}")


CHECK = Check(
    group="json",
    name="syntax",
    report_name="json-syntax",
    description="Validate JSON file syntax",
    find=find,
    suffix=".json",
)
