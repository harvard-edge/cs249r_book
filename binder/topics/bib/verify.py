"""Every entry was checked against its source and has not changed since.

``binder bib add`` looks a work up and records it in ``bibs/manifest.json`` with a hash
of the entry. An entry that is not there, or whose text no longer matches its hash, may
describe a paper that does not exist.

Opt-in. For entries that were never recorded, it asks Crossref or DataCite about the DOI;
``--offline`` skips that.
"""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import Any, Iterator, Mapping, Optional

from binder.cli.core.bib_parser import Entry, compute_entry_hash
from binder.cli.core.project_config import resolve_bib_path
from binder.topics.bib.entries import entries, field, label, repo_root
from binder.topics.bib.web import ask_each, bare_doi, why_not_registered
from binder.topics.check import Check, Finding, Page

_RESEAL = "Compare the entry with its source, then run ./binder/binder bib reseal --key {key}."


def find(page: Page) -> Iterator[Finding]:
    """Report entries that the record does not vouch for, asking online about new DOIs."""
    yield from _find(page, online=True)


def find_offline(page: Page) -> Iterator[Finding]:
    """Report entries that the record does not vouch for, without using the network."""
    yield from _find(page, online=False)


def _find(page: Page, *, online: bool) -> Iterator[Finding]:
    path = resolve_bib_path("manifest", repo_root(page))
    if not path.is_file():
        yield Finding(
            line=0,
            code="bib_verify_missing_manifest",
            message=f"{path.name} does not exist, so no entry was checked.",
            suggestion="Restore bibs/manifest.json from git.",
        )
        return
    try:
        records = json.loads(path.read_text(encoding="utf-8"))
    except ValueError as exc:
        yield Finding(
            line=0,
            code="bib_verify_corrupted_manifest",
            message=f"{path.name} is not valid JSON: {exc}",
            suggestion="Restore bibs/manifest.json from git.",
        )
        return

    never_recorded = []
    for entry in entries(page):
        if entry.key not in records:
            never_recorded.append(entry)
        elif problem := _compare(entry, records[entry.key], page.path):
            yield _finding(entry, *problem)
    yield from _new_entries(never_recorded, online=online)


def _compare(
    entry: Entry, record: dict[str, Any], path: str
) -> Optional[tuple[str, str, str, str]]:
    """Return the code, message, fix, and severity for an entry its record does not match."""
    recorded = record.get("entry_hash")
    status = record.get("status")
    if status == "invalid":
        return (
            "bib_invalid_entry",
            "is recorded as a work that does not exist.",
            "Remove the citation, or cite a real source.",
            "error",
        )
    if not recorded:
        return "bib_missing_sha", "has no hash in the record.", _RESEAL, "error"
    if recorded != compute_entry_hash(entry.raw):
        # Two bibliographies may hold the same key; the record describes only one of them.
        if Path(record.get("file") or path).name != Path(path).name:
            return None
        return "bib_verification_drift", "has changed since it was checked.", _RESEAL, "warning"
    if status != "verified":
        return "bib_unverified_status", f"is recorded as '{status}'.", _RESEAL, "error"
    if (record.get("details") or {}).get("source") in (None, "", "unverified", "no_details"):
        return "bib_unauthenticated_source", "has no source in the record.", _RESEAL, "error"
    return None


def _new_entries(new: list[Entry], *, online: bool) -> Iterator[Finding]:
    """Report entries that are not in the record, unless their DOI is registered."""
    with_doi = [entry for entry in new if field(entry, "doi")]
    for entry in new:
        if not field(entry, "doi"):
            yield _finding(
                entry,
                "bib_unverified_entry",
                "has never been checked against its source.",
                "Check it, then add it with ./binder/binder bib add.",
                "warning",
            )
    dois = [bare_doi(field(entry, "doi")) for entry in with_doi]
    reasons = ask_each(why_not_registered, dois) if online else [""] * len(dois)
    for entry, doi, reason in zip(with_doi, dois, reasons):
        if not online:
            yield _finding(
                entry,
                "bib_unverified_doi_offline",
                f"DOI {doi} has not been checked (offline).",
                "Run ./binder/binder check bib --scope verify without --offline.",
                "warning",
            )
        elif reason:
            yield _finding(
                entry,
                "bib_unverified_doi",
                f"DOI {doi} was not found: {reason}",
                "Check the DOI, or open it in a browser.",
                "warning",
            )


def _finding(entry: Entry, code: str, message: str, fix: str, severity: str) -> Finding:
    return Finding(
        line=entry.start_line,
        code=code,
        message=f"{label(entry)} {message}",
        context=label(entry),
        suggestion=fix.format(key=entry.key),
        severity=severity,
    )


def _with_options(options: Mapping[str, Any]) -> Check:
    """Use only the saved records, with ``--offline``."""
    return OFFLINE if options.get("offline") else CHECK


CHECK = Check(
    group="bib",
    name="verify",
    report_name="bib-verify",
    description="Every entry matches the record of its source in bibs/manifest.json",
    find=find,
    note="every entry matches the record made when its source was checked",
    suffix=".bib",
    default=False,
    with_options=_with_options,
)
OFFLINE = replace(CHECK, find=find_offline)
