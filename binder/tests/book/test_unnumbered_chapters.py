"""An unnumbered chapter does not restart the numbers of tables and figures."""

import shutil
from pathlib import Path

import pytest


@pytest.mark.skipif(not shutil.which("lualatex"), reason="lualatex is required")
def test_unnumbered_chapter_preserves_objects_and_numbered_chapter_resets_them(tmp_path):
    import subprocess

    helper = Path(__file__).resolve().parents[3] / "books/shared/tex/unnumbered-chapter-counters.tex"
    counts = {"table": 18, "figure": 7, "equation": 4, "algorithm": 3, "codelisting": 2}
    source = (
        r"\documentclass{scrbook}" "\n"
        r"\usepackage{longtable}" "\n"
        r"\newcounter{algorithm}[chapter]\newcounter{codelisting}[chapter]" "\n"
        + r"\input{" + helper.as_posix() + "}\n"
        + r"\begin{document}\chapter{First}" "\n"
    )
    for counter, value in counts.items():
        source += rf"\setcounter{{{counter}}}{{{value}}}" + "\n"
    source += (
        r"\mlsysSaveChapterObjectCounters\chapter*{Principles}\mlsysRestoreChapterObjectCounters" "\n"
    )
    for counter in counts:
        source += rf"\typeout{{PRESERVED-{counter}: \arabic{{{counter}}}}}" + "\n"
    source += (
        r"\begin{longtable}{l}\caption{Continued}\label{tbl-continued}\\Example\\\end{longtable}" "\n"
        r"\chapter{Second}" "\n"
    )
    for counter in counts:
        source += rf"\typeout{{RESET-{counter}: \arabic{{{counter}}}}}" + "\n"
    source += (
        r"\begin{longtable}{l}\caption{New chapter}\label{tbl-new}\\Example\\\end{longtable}" "\n"
        r"\end{document}" "\n"
    )
    (tmp_path / "counter.tex").write_text(source)
    subprocess.run(
        ["lualatex", "-draftmode", "-interaction=nonstopmode", "-halt-on-error", "counter.tex"],
        cwd=tmp_path, capture_output=True, text=True, check=True,
    )
    log = (tmp_path / "counter.log").read_text()
    for counter, value in counts.items():
        assert f"PRESERVED-{counter}: {value}" in log
        assert f"RESET-{counter}: 0" in log
    aux = (tmp_path / "counter.aux").read_text()
    assert r"\newlabel{tbl-continued}{{1." + str(counts["table"] + 1) + "}" in aux
    assert r"\newlabel{tbl-new}{{2.1}" in aux
