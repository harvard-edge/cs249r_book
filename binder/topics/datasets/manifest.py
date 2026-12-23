"""``books/datapackage.json``: the recorded state of every dataset.

Someone who checks a dataset against its source seals it, which records a hash of the file.
An edit nobody checked then shows up as a difference. The record follows the Frictionless
Data Package format. ``binder/tools/scripts/seal_datasets.py`` writes it.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterator, Optional, Sequence

from binder.cli.core.project_config import resolve_manifest_path
from binder.topics.check import Finding, Page
from binder.topics.datasets.files import Dataset, datasets, targets

MANIFEST = "datapackage.json"
SEAL = "python3 binder/tools/scripts/seal_datasets.py --seal"
SEAL_DATA = 'python3 binder/tools/scripts/seal_datasets.py --seal-data --reason "<why>"'


def package(books: Path) -> dict[str, Any]:
    """Return what ``books/datapackage.json`` should hold."""
    return {
        "profile": "tabular-data-package",
        "name": "mlsysbook-tier2-series",
        "title": "Machine Learning Systems — Tier-2 Empirical Figure and Table Datasets",
        "description": (
            "Provenance-sealed empirical plot and table CSV datasets across Volumes I-IV "
            "of Machine Learning Systems."
        ),
        "homepage": "https://mlsysbook.ai",
        "version": "1.0.0",
        "resources": [resource(dataset) for dataset in datasets(books)],
    }


def resource(dataset: Dataset) -> dict[str, Any]:
    """Return the record of one dataset."""
    series = dataset.series
    custom = {
        "data_sha256": series.data_sha256,
        "row_count": len(series.raw_rows),
        "figures": targets(dataset),
        "locator": dataset.field("Locator"),
        "verified": dataset.field("Verified"),
        "epistemic": dataset.field("Epistemic"),
        "method": dataset.field("Method"),
    }
    for key in ("generator", "upstream_sha256", "computation", "notes"):
        if value := dataset.field(key):
            custom[key] = value
    path = dataset.page.path
    return {
        "profile": "tabular-data-resource",
        "name": path.removesuffix(".csv").replace("/data/", "-").replace("/", "-").lower(),
        "path": path,
        "format": "csv",
        "mediatype": "text/csv",
        "encoding": "utf-8",
        "hash": f"sha256:{series.file_sha256}",
        "bytes": series.file_bytes,
        "dialect": {"commentChar": "#", "header": True, "lineTerminator": "\n"},
        "licenses": [{"name": dataset.field("License")}],
        "sources": [{"title": dataset.field("Source"), "path": dataset.field("URL")}],
        "schema": {
            "fields": [
                {
                    "name": column.name,
                    "type": column.type,
                    "description": column.description,
                    "custom": {"unit": column.unit},
                }
                for column in series.column_schema
            ]
        },
        "custom": custom,
    }


def sealed(books: Path) -> dict[str, dict[str, Any]]:
    """Return the recorded datasets by path. Raises ValueError if the record is damaged."""
    recorded = json.loads((books / MANIFEST).read_text(encoding="utf-8"))
    try:
        return {entry["path"]: entry for entry in recorded["resources"]}
    except (KeyError, TypeError) as exc:
        raise ValueError(f"no list of resources with paths ({exc!r})") from exc


def data_hash(entry: dict[str, Any]) -> Optional[str]:
    """Return the hash of a recorded dataset's rows, without its header lines."""
    return entry.get("custom", {}).get("data_sha256")


def manifest_problems(
    books: Path, given: Sequence[Dataset], *, whole_book: bool
) -> Iterator[tuple[Page, Finding]]:
    """Report datasets that differ from their record, and records of files that are gone."""
    record_page = Page(MANIFEST, "", books / MANIFEST)
    try:
        records = sealed(books)
    except (OSError, ValueError) as exc:
        yield (
            record_page,
            Finding(
                line=1,
                code="series_manifest_missing",
                message=f"books/{MANIFEST} cannot be read: {exc}",
            ),
        )
        return
    if whole_book:
        for path in records:
            if not (books / path).is_file():
                yield (
                    record_page,
                    Finding(
                        line=1,
                        code="series_manifest_orphan",
                        message=f"books/{MANIFEST} records {path}, which does not exist.",
                        context=path,
                    ),
                )
    for dataset in given:
        if found := _difference(dataset, records.get(dataset.page.path)):
            yield dataset.page, found
    yield from _receipt_problems(books, given)


def _difference(dataset: Dataset, record: Optional[dict[str, Any]]) -> Optional[Finding]:
    """Compare a dataset with its record."""
    if record is None:
        return Finding(
            line=1,
            code="series_manifest_unsealed",
            message=f"{dataset.name} is not recorded in books/{MANIFEST}.",
            suggestion=f"Check it against its source, then run: {SEAL_DATA}",
        )
    now = resource(dataset)
    if now == record:
        return None
    rows_changed = data_hash(now) != data_hash(record)
    parts = ", ".join(_changed(record, now))
    return Finding(
        line=1,
        code="series_manifest_drift",
        message=f"{dataset.name} has changed since it was sealed: {parts}.",
        suggestion=f"Check it against its source, then run: {SEAL_DATA if rows_changed else SEAL}",
    )


def _changed(old: dict[str, Any], new: dict[str, Any]) -> list[str]:
    """Return the names of the parts that differ."""
    keys = [key for key in {**old, **new} if key != "custom" and old.get(key) != new.get(key)]
    before, after = old.get("custom", {}), new["custom"]
    return keys + sorted(k for k in {**before, **after} if before.get(k) != after.get(k))


def _receipt_problems(books: Path, given: Sequence[Dataset]) -> Iterator[tuple[Page, Finding]]:
    """Report output of the Epoch extraction script that was edited by hand."""
    receipt = resolve_manifest_path(books.parent, "epoch_sustainability_manifest")
    if not receipt.is_file():
        return
    outputs = json.loads(receipt.read_text(encoding="utf-8"))["outputs"].values()
    written = {output["repo_relative_path"]: output["sha256"] for output in outputs}
    for dataset in given:
        expected = written.get(f"books/{dataset.page.path}")
        if expected and expected != dataset.series.file_sha256:
            message = f"{dataset.name} is not what its script wrote, according to {receipt.name}."
            yield dataset.page, Finding(line=1, code="series_receipt_mismatch", message=message)
