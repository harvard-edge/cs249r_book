"""An image opens, and its contents match its file extension.

Bad: a PNG saved as ``photo.jpg``, which some EPUB readers and LaTeX refuse to show.
"""

from __future__ import annotations

from typing import Iterator

from binder.topics.check import Check, Finding, Page

_FORMATS = {".png": "PNG", ".jpg": "JPEG", ".jpeg": "JPEG", ".gif": "GIF", ".webp": "WEBP"}


def find(page: Page) -> Iterator[Finding]:
    """Report an image that cannot be opened or is of another type."""
    from PIL import Image  # imported here so that other checks run without Pillow

    expected = _FORMATS[page.file.suffix]
    try:
        with Image.open(page.file) as image:
            actual = image.format
    except Exception as exc:  # Pillow raises many types; any of them means a bad file
        yield Finding(line=0, code="image-format", message=f"Unreadable: {exc}")
        return
    if actual != expected:
        yield Finding(
            line=0,
            code="image-format",
            message=f"Format mismatch: actual={actual}, expected={expected}",
        )


CHECK = Check(
    group="images",
    name="formats",
    report_name="image-formats",
    description="Image file format validation (Pillow)",
    find=find,
    note="images open and match their file extension",
    skip=("/_build/", "/.quarto/", "_files/"),
    suffix=tuple(_FORMATS),
    binary=True,
)
