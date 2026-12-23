"""Focused regression and parity tests for Binder performance optimizations."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "binder" / "tools") not in sys.path:
    sys.path.insert(0, str(ROOT / "binder" / "tools"))

from binder.cli.core.bib_parser import parse_bib
from binder.cli.core.cell_runner import first_failure
from binder.tools.scripts.content import format_python_in_qmd as fpiq
from taxonomy.src import field_graph
from taxonomy.src.common import ConceptGraphError


# ---------------------------------------------------------------------------
# 3. cell_runner caching, invalidation, and plt.close("all") cleanup
# ---------------------------------------------------------------------------


def test_cell_runner_cache_invalidation_and_plt_close(tmp_path: Path, monkeypatch) -> None:
    cache_dir = tmp_path / "cache"
    monkeypatch.setenv("BINDER_CACHE_DIR", str(cache_dir))
    monkeypatch.delenv("BINDER_NO_CACHE", raising=False)

    marker = tmp_path / "exec_count.txt"
    qmd = tmp_path / "chapter.qmd"
    data_csv = tmp_path / "data" / "vals.csv"
    data_csv.parent.mkdir(parents=True)
    data_csv.write_text("a\n1\n", encoding="utf-8")

    def write_chapter(prose: str, body: str) -> None:
        qmd.write_text(
            f"# Chapter\n\n{prose}\n\n"
            "```{python}\n"
            f"{body}\n"
            "```\n",
            encoding="utf-8",
        )

    plot_body = (
        "import matplotlib.pyplot as plt\n"
        f"from pathlib import Path\n"
        f"p = Path({str(marker)!r})\n"
        "p.write_text(str(int(p.read_text()) + 1 if p.exists() else 1))\n"
        "fig, ax = plt.subplots()\n"
        "ax.plot([1, 2], [3, 4])\n"
    )
    write_chapter("Initial prose.", plot_body)

    # 1. Cold run executes once, closes all matplotlib figures, and caches clean run.
    assert first_failure(qmd, qmd.read_text()) is None
    assert marker.read_text() == "1"
    import matplotlib.pyplot as plt
    assert plt.get_fignums() == []
    assert (cache_dir / "code_exec_v1.json").is_file()

    # 2. Prose-only edit hits cache without executing Python cells.
    write_chapter("Edited prose paragraph with extra words.", plot_body)
    assert first_failure(qmd, qmd.read_text()) is None
    assert marker.read_text() == "1"

    # 3. Editing chapter data/*.csv invalidates cache and re-executes.
    data_csv.write_text("a\n2\n", encoding="utf-8")
    assert first_failure(qmd, qmd.read_text()) is None
    assert marker.read_text() == "2"

    # 4. Editing cell code invalidates cache and re-executes.
    write_chapter("Edited prose paragraph with extra words.", plot_body + "\nx = 99")
    assert first_failure(qmd, qmd.read_text()) is None
    assert marker.read_text() == "3"

    # 5. BINDER_NO_CACHE=1 forces execution even when cached.
    monkeypatch.setenv("BINDER_NO_CACHE", "1")
    assert first_failure(qmd, qmd.read_text()) is None
    assert marker.read_text() == "4"
    monkeypatch.delenv("BINDER_NO_CACHE", raising=False)

    # 6. Failing chapter is never cached and always re-executes.
    fail_body = (
        f"from pathlib import Path\n"
        f"p = Path({str(marker)!r})\n"
        "p.write_text(str(int(p.read_text()) + 1))\n"
        "raise RuntimeError('intentional failure')\n"
    )
    write_chapter("Broken chapter.", fail_body)
    for _ in range(2):
        assert "intentional failure" in first_failure(qmd, qmd.read_text()).message
    assert marker.read_text() == "6"


# ---------------------------------------------------------------------------
# 4. parse_bib: exact line numbers and entry parsing
# ---------------------------------------------------------------------------


def test_parse_bib_exact_lines_and_entries() -> None:
    text = (
        "% header comment\n"
        "% email note: user@example.org should be treated as preamble text\n"
        "@string{acm = {ACM}}\n"
        "\n"
        "@article{smith2024,\n"
        '  author = {M\\"uller, Anna and Smith, Bob},\n'
        "  title  = {{MLSys} Benchmark {Suite}},\n"
        "  year   = 2024,\n"
        "}\n"
        "\n"
        "% spacer\n"
        "@inproceedings{doe2025,\n"
        '  author    = "Doe, Jane",\n'
        "  booktitle = {Proceedings of MLSys},\n"
        "  year      = {2025},\n"
        "}\n"
    )
    entries, preambles = parse_bib(text)
    assert [e.key for e in entries] == ["smith2024", "doe2025"]
    assert [e.entry_type for e in entries] == ["article", "inproceedings"]
    assert [e.start_line for e in entries] == [5, 12]
    assert entries[0].get("title").value == "{MLSys} Benchmark {Suite}"
    assert entries[0].get("year").quote_style == "raw"
    assert entries[1].get("author").quote_style == '"'
    assert any("@string{acm = {ACM}}" in chunk for chunk in preambles)


def test_parse_bib_unbalanced_braces_reports_exact_line() -> None:
    text = "\n\n@article{broken2025,\n  title = {Unclosed\n"
    with pytest.raises(ValueError, match="line 3"):
        parse_bib(text)


# ---------------------------------------------------------------------------
# 6. taxonomy load_taxonomy_yaml under CSafeLoader rejects aliases, dups, NaN/Inf
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("doc", "match"),
    [
        ("a: &x [1, 2]\nb: *x\n", "anchors/aliases"),
        ("a: &x hello\nb: *x\n", "anchors/aliases"),
        ("a: &x {k: 1}\nb: *x\n", "anchors/aliases"),
        ("a: &x {}\nb:\n  <<: *x\n  m: 2\n", "anchors/aliases"),
        ("a:\n  <<: &x {}\nb: *x\n", "anchors/aliases"),
        ("a: *undefined_alias\n", "anchors/aliases"),
        ("a: 1\na: 2\n", "duplicate YAML mapping key"),
        ("nested:\n  k: 1\n  k: 2\n", "duplicate YAML mapping key"),
        ("x: .inf\n", "non-finite YAML float"),
        ("x: -.inf\n", "non-finite YAML float"),
        ("x: .nan\n", "non-finite YAML float"),
        ("x: 1e999\n", "non-finite YAML exponent scalar"),
        ("x: -1e999\n", "non-finite YAML exponent scalar"),
    ],
)
def test_load_taxonomy_yaml_rejects_unsafe_constructs(
    tmp_path: Path, doc: str, match: str
) -> None:
    p = tmp_path / "sample.yml"
    p.write_text(doc, encoding="utf-8")
    with pytest.raises(ConceptGraphError, match=match):
        field_graph.load_taxonomy_yaml(p)


def test_load_taxonomy_yaml_preserves_quoted_overflow_strings(tmp_path: Path) -> None:
    p = tmp_path / "ok.yml"
    p.write_text('a: "1e999"\nb: \'-1e999\'\nc: 1.5\n', encoding="utf-8")
    assert field_graph.load_taxonomy_yaml(p) == {"a": "1e999", "b": "-1e999", "c": 1.5}


# ---------------------------------------------------------------------------
# 7. Supporting micro-optimizations: format_python_in_qmd
# ---------------------------------------------------------------------------


def test_format_python_in_qmd_in_process_black_behavior() -> None:
    assert fpiq.run_black("x=1", 88) == "x = 1"
    assert fpiq.run_black("x = 'keep'", 150, skip_string_normalization=True) == "x = 'keep'"
    assert fpiq.run_black("x = 'norm'", 88, skip_string_normalization=False) == 'x = "norm"'
    with pytest.raises(subprocess.CalledProcessError):
        fpiq.run_black("def broken(:", 88)
