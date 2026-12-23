"""An SVG file is well-formed XML.

Bad: a bare ``&`` in a label, or a missing closing tag. Browsers may forgive it, but
the PDF and EPUB builds fail.
"""

from __future__ import annotations

from typing import Iterator

from binder.topics.check import Check, Finding, Page


def find(page: Page) -> Iterator[Finding]:
    """Report the first XML error in the file."""
    from lxml import etree  # imported here so that other checks run without lxml

    try:
        etree.parse(str(page.file))
    except etree.XMLSyntaxError as exc:
        yield Finding(
            line=exc.lineno or 0,
            code="svg_xml_error",
            message=f"Malformed SVG XML: {exc}",
            context=str(exc)[:120],
        )


CHECK = Check(
    group="images",
    name="svg-xml",
    report_name="svg-xml",
    description="Validate SVG XML well-formedness",
    find=find,
    note="SVG files are well-formed XML",
    skip=("/_build/", "/.quarto/", "_files/"),
    suffix=".svg",
    binary=True,
)
