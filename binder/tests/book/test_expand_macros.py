"""The EPUB filter must turn every notation macro into plain TeX that Pandoc can convert."""

import os
from pathlib import Path
import shutil
import subprocess

import pytest

FILTER = Path(__file__).resolve().parents[3] / "books/shared/filters/expand_macros.lua"
MACROS = r"""\newcommand{\Operations}{O}
\newcommand{\PeakRate}{R_{\text{peak}}}
\newcommand{\AcceptanceFraction}{\alpha}
\newcommand{\Nested}{\Operations_{\AcceptanceFraction}}
\newcommand{\Glyph}[1]{#1}
"""


@pytest.mark.skipif(not shutil.which("quarto"), reason="requires Quarto's Pandoc")
@pytest.mark.parametrize("source, expected", [
    (r"\frac{\Operations}{\PeakRate}", r"\frac{O}{R_{\text{peak}}}"),
    (r"\Delta\Operations", r"\Delta O"),
    (r"\AcceptanceFraction x", r"\alpha x"),
    (r"\Nested + \Glyph{T}", r"O_{\alpha} + T"),
    (r"\sum_i x_i", r"\sum_i x_i"),
])
def test_macros_expand(tmp_path, source, expected):
    includes = tmp_path / "shared/_includes"
    includes.mkdir(parents=True)
    (includes / "_macros.tex").write_text(MACROS)
    result = subprocess.run(
        ["quarto", "pandoc", "-f", "markdown", "-t", "markdown", "--wrap=none", "-L", str(FILTER)],
        input=f"${source}$\n", text=True, capture_output=True, check=True,
        env={**os.environ, "QUARTO_PROJECT_DIR": str(tmp_path)},
    ).stdout.strip()
    assert result == f"${expected}$"


@pytest.mark.skipif(not shutil.which("quarto"), reason="requires Quarto's Pandoc")
def test_macros_expand_in_a_bare_environment(tmp_path):
    includes = tmp_path / "shared/_includes"
    includes.mkdir(parents=True)
    (includes / "_macros.tex").write_text(MACROS)
    result = subprocess.run(
        ["quarto", "pandoc", "-f", "markdown", "-t", "latex", "-L", str(FILTER)],
        input="\\begin{gather*}\n\\Operations = 2\n\\end{gather*}\n",
        text=True, capture_output=True, check=True,
        env={**os.environ, "QUARTO_PROJECT_DIR": str(tmp_path)},
    ).stdout
    assert "O = 2" in result and "Operations" not in result
