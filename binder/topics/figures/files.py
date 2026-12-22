"""An image path matches a file on disk, capital letters included.

Bad: ``![](images/svg/Queue.svg)`` when the file is ``queue.svg``. That works on a Mac
and fails on the Linux machines that build the book.
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Iterator, Optional

from binder.topics.check import Check, Finding, Page
from binder.topics.figures.markdown import image_file

_IMAGE = re.compile(r"!\[[^\]]{0,1000}\]\(([^)]+)\)")
_IMAGE_TYPES = {".png", ".jpg", ".jpeg", ".gif", ".svg"}


def find(page: Page) -> Iterator[Finding]:
    """Report each image that is not on disk or whose path has other capitals."""
    for match in _IMAGE.finditer(page.text):
        source = match[1].strip()
        if source.startswith(("http://", "https://")):
            continue
        if Path(source).suffix.lower() not in _IMAGE_TYPES:
            continue
        line = page.text.count("\n", 0, match.start()) + 1
        file = image_file(page, source)
        if not file.exists():
            yield Finding(line, "missing_image", f"Image not found: {source}", source)
        elif wrong := _wrong_capitals(file, source):
            used, actual = wrong
            yield Finding(
                line=line,
                code="image_case_mismatch",
                message=f"Image case mismatch: ref='{used}' disk='{actual}'",
                context=source,
                suggestion=f"{used} → {actual}",
            )


def _wrong_capitals(file: Path, source: str) -> Optional[tuple[str, str]]:
    """Return the first name in ``source`` that differs from the disk, and the name on disk."""
    names = [part for part in Path(source).parts if part not in ("/", ".", "..")]
    for path in (file, *file.parents)[: len(names)]:
        on_disk = os.listdir(path.parent)
        if path.name not in on_disk:
            for name in on_disk:
                if name.lower() == path.name.lower():
                    return path.name, name
    return None


CHECK = Check(
    group="figures",
    name="files",
    report_name="images",
    description="Validate image references exist on disk",
    find=find,
    note="image paths match the disk, capital letters included",
)
