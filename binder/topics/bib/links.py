"""Every ``doi`` and ``url`` in the bibliography opens.

Opt-in, because it contacts thousands of sites. Only a reply of 404 or 410 proves that a
link is dead. Other failures are warnings to check in a browser.
"""

from __future__ import annotations

from typing import Iterator, Optional

from binder.cli.core.bib_parser import Entry
from binder.topics.bib.entries import entries, field
from binder.topics.bib.web import ask_each, bare_doi, status_of
from binder.topics.check import Check, Finding, Page


def find(page: Page) -> Iterator[Finding]:
    """Report links that are dead or that did not answer."""
    links = [
        (entry, kind, f"https://doi.org/{bare_doi(value)}" if kind == "doi" else value)
        for entry in entries(page)
        for kind in ("doi", "url")
        if (value := field(entry, kind))
    ]
    replies = ask_each(lambda link: status_of(link[2]), links)
    for (entry, kind, url), (status, reason) in zip(links, replies):
        found = _problem(entry, kind, url, status, reason)
        if found:
            yield found


def _problem(
    entry: Entry, kind: str, url: str, status: Optional[int], reason: str
) -> Optional[Finding]:
    """Describe a reply that is not a working page."""
    if status in (404, 410):
        code, severity = "bib_dead_locator", "error"
        message = f"@{entry.key} {kind} is dead ({status}): {url}"
        suggestion = "Replace it with a link that opens."
    elif status in (401, 403):
        code, severity = "bib_locator_forbidden", "warning"
        message = f"@{entry.key} {kind} returned {status}: {url}"
        suggestion = "The site probably refuses automated requests; open the link in a browser."
    elif status is None or status >= 500:
        code, severity = "bib_locator_unconfirmed", "warning"
        message = f"@{entry.key} {kind} could not be confirmed ({reason or status}): {url}"
        suggestion = "The site may be slow or down; open the link in a browser."
    else:
        return None
    return Finding(entry.start_line, code, message, f"{kind} = {{{url}}}", suggestion, severity)


CHECK = Check(
    group="bib",
    name="links",
    report_name="bib-links",
    description="Every DOI and URL in the bibliography opens",
    find=find,
    note="every DOI and URL opens (contacts each site)",
    suffix=".bib",
    default=False,
)
