"""Every volume, in every format, uses the shared bibliography and nothing else."""

import re
from pathlib import Path

import pytest

BOOKS = Path(__file__).resolve().parents[3] / "books"


@pytest.mark.parametrize("volume", ["vol1", "vol2", "vol3", "vol4"])
@pytest.mark.parametrize("format_", ["html", "pdf", "epub"])
def test_the_config_names_the_shared_bibliography(volume, format_):
    config = (BOOKS / "config" / f"_quarto-{format_}-{volume}.yml").read_text(encoding="utf-8")
    setting = re.search(r"^bibliography:(.*?)(?=^\S)", config, re.M | re.S)
    assert setting and re.findall(r"[\w-]+\.bib", setting[1]) == ["references.bib"]


def test_the_shared_bibliography_is_the_one_in_bibs():
    assert (BOOKS / "references.bib").resolve() == BOOKS.parent / "bibs" / "references.bib"
