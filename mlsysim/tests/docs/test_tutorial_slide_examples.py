"""Execute the Python listings exactly as readers see them in the tutorial PDFs."""

import re
from pathlib import Path

import pytest


SLIDES = Path(__file__).resolve().parents[2] / "tutorial" / "slides"
PYTHON_LISTING = re.compile(
    r"\\begin\{lstlisting\}\[(?=[^\n]*\blanguage=Python\b)[^\n]*\]\n"
    r"(.*?)\\end\{lstlisting\}",
    re.DOTALL,
)


@pytest.mark.skipif(not SLIDES.is_dir(), reason="Tutorial sources are distributed with the repository")
@pytest.mark.parametrize("module", (1, 2, 3, 4))
def test_tutorial_slide_examples(module):
    """Every example must run alone using the imports printed on its slide."""
    path = SLIDES / f"tutorial_module{module}.tex"
    source = path.read_text(encoding="utf-8")
    listings = list(PYTHON_LISTING.finditer(source))
    assert listings, f"No Python examples found in {path.name}"
    for listing in listings:
        line = source.count("\n", 0, listing.start(1)) + 1
        exec(compile(listing[1], f"{path.name} (listing at line {line})", "exec"), {})
