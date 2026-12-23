"""An image path has the same capital letters as the file on disk.

Bad: ``![](images/svg/Queue.svg)`` when the file is ``queue.svg``. That works on a Mac
and fails on the Linux machines that build the book. ``images --scope missing`` reports
an image that is not there at all.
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
    """Report each image whose path has other capitals than the disk."""
    for match in _IMAGE.finditer(page.text):
        source = match[1].strip()
        if source.startswith(("http://", "https://")):
            continue
        if Path(source).suffix.lower() not in _IMAGE_TYPES:
            continue
        line = page.text.count("\n", 0, match.start()) + 1
        file = image_file(page, source)
        if wrong := _wrong_capitals(file, source):
            used, actual = wrong
            yield Finding(
                line=line,
                code="image_case_mismatch",
                message=f"Image case mismatch: ref='{used}' disk='{actual}'",
                context=source,
                suggestion=f"{used} → {actual}",
            )


def _wrong_capitals(file: Path, source: str) -> Optional[tuple[str, str]]:
    """Return the first name in ``source`` that differs from the disk, and the name on disk.

    Names are compared with the folder listing, so macOS and Linux give the same answer.
    Return None when the image is not there under any capitals.
    """
    names = [part for part in Path(source).parts if part not in ("/", ".", "..")]
    folder, wrong = file.parents[len(names) - 1], None
    for name in file.parts[-len(names) :]:
        on_disk = os.listdir(folder) if folder.is_dir() else []
        if name not in on_disk:
            other = next((entry for entry in on_disk if entry.lower() == name.lower()), None)
            if other is None:
                return None
            wrong = wrong or (name, other)
            name = other
        folder = folder / name
    return wrong


CHECK = Check(
    group="figures",
    name="files",
    report_name="images",
    description="Image paths match the disk, capital letters included",
    find=find,
    note="image paths match the disk, capital letters included",
)
