#!/usr/bin/env python3
"""Record the current state of every dataset in ``books/datapackage.json``.

After editing only the ``#`` lines of a dataset::

    python3 binder/tools/scripts/seal_datasets.py --seal

After adding, removing, or changing rows, once they have been checked against the source::

    python3 binder/tools/scripts/seal_datasets.py --seal-data --reason "Added Table 3 of ..."

Both refuse to write while ``check figures`` reports a problem with a dataset. ``--seal``
also refuses if any rows changed, and ``--seal-data`` checks that each changed dataset's
``# URL:`` opens. ``books/DATA_PROVENANCE.md`` describes the rules.
"""

from __future__ import annotations

import argparse
import json
import ssl
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Callable, Iterator

ROOT = Path(__file__).resolve().parents[3]
for folder in (ROOT, ROOT / "mlsysim"):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

from binder.cli.core.qmd import iter_qmd_files  # noqa: E402
from binder.topics.check import Page  # noqa: E402
from binder.topics.datasets import cell_provenance, data_provenance  # noqa: E402
from binder.topics.datasets.files import (  # noqa: E402
    SUFFIXES,
    placeholder,
    reassurance,
    word_count,
)
from binder.topics.datasets.manifest import MANIFEST, data_hash, package, sealed  # noqa: E402

UrlCheck = Callable[[str], str]


class Refused(Exception):
    """The datasets may not be sealed as they are."""


def seal(books: Path, *, reason: str = "", rows_too: bool = False, check_url: UrlCheck) -> Path:
    """Write ``datapackage.json``, or raise ``Refused``.

    *check_url* returns an empty string for an address that opens, or else what went wrong.
    """
    if problems := list(_problems(books)):
        shown = "\n  ".join(problems[:5])
        raise Refused(f"{len(problems)} problem(s) with the datasets:\n  {shown}")

    new = package(books)
    entries = {entry["path"]: entry for entry in new["resources"]}
    file = books / MANIFEST
    before = sealed(books) if file.is_file() else {}
    removed = sorted(before.keys() - entries.keys())
    changed = sorted(
        path
        for path, entry in entries.items()
        if path not in before or data_hash(before[path]) != data_hash(entry)
    )
    if changed or removed:
        if not rows_too:
            raise Refused(
                "rows were added, changed, or removed, so --seal-data is needed: "
                + ", ".join(changed + removed)
            )
        if word_count(reason) < 5 or placeholder(reason) or reassurance(reason):
            raise Refused("--reason must say where the change came from, in at least 5 words.")
        for path in changed:
            url = entries[path]["sources"][0]["path"]
            if problem := check_url(url):
                raise Refused(f"{url}, the source of {path}, does not open: {problem}")

    file.write_text(json.dumps(new, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return file


def _problems(books: Path) -> Iterator[str]:
    """Yield what the two dataset checks report, apart from differences from the record."""
    chapters = iter_qmd_files(books)
    data = [file for file in books.rglob("*.*") if file.name.endswith(SUFFIXES)]
    pages = [Page(file.relative_to(books).as_posix(), "", file) for file in chapters + data]
    for page, found in data_provenance.find_unsealed(pages):
        yield f"{page.path}:{found.line} [{found.code}] {found.message}"
    for file in chapters:
        text = file.read_text(encoding="utf-8", errors="replace")
        page = Page(file.relative_to(books).as_posix(), text, file)
        for found in cell_provenance.find(page):
            yield f"{page.path}:{found.line} [{found.code}] {found.message}"


def why_not_open(url: str, timeout: float = 12.0) -> str:
    """Return why an address does not open, or an empty string if it does."""
    try:
        import certifi

        context = ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        context = ssl.create_default_context()
    headers = {
        "User-Agent": "Mozilla/5.0 (compatible; MLSysBook-DataProvenance/1.0; +https://mlsysbook.ai)",
        "Accept": "text/html,application/xhtml+xml,application/json,text/csv,*/*;q=0.8",
    }
    problem = ""
    for method in ("HEAD", "GET"):  # some servers answer only GET
        request = urllib.request.Request(url, headers=headers, method=method)
        try:
            with urllib.request.urlopen(request, timeout=timeout, context=context):
                return ""
        except urllib.error.HTTPError as exc:
            if exc.code in (401, 403, 429):  # the page exists, but not for scripts
                return ""
            problem = f"HTTP {exc.code}"
            if exc.code not in (400, 405, 501):
                break
        except (OSError, ValueError) as exc:
            problem = str(exc)
    return problem


def main(argv: list[str] | None = None) -> int:
    """Seal the datasets and return the exit code."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--seal", action="store_true", help="record edits to '#' lines")
    mode.add_argument(
        "--seal-data", action="store_true", help="record new, changed, or removed rows"
    )
    parser.add_argument("--reason", default="", help="where the change came from (5+ words)")
    args = parser.parse_args(argv)
    try:
        file = seal(
            ROOT / "books", reason=args.reason, rows_too=args.seal_data, check_url=why_not_open
        )
    except Refused as exc:
        print(f"Not sealed: {exc}", file=sys.stderr)
        return 1
    print(f"Wrote {file.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
