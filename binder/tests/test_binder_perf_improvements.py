"""Focused regression and parity tests for Binder performance optimizations."""

from __future__ import annotations

import hashlib
import os
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "binder" / "tools") not in sys.path:
    sys.path.insert(0, str(ROOT / "binder" / "tools"))

from audit.checks import abbreviation_first_use as afu
from binder.cli.checks import (
    bib_lint,
    code_exec,
    concept_maps,
    figure_data_provenance as fdp,
    figure_print_scale as fps,
    notation_strict,
)
from binder.tools.scripts.content import format_python_in_qmd as fpiq
from taxonomy.src import field_graph
from taxonomy.src.common import ConceptGraphError


# ---------------------------------------------------------------------------
# 1. abbreviation_first_use fast-path parity & prefilter behavior
# ---------------------------------------------------------------------------


def _issue_keys(issues) -> set[str]:
    kind = {afu.CATEGORY: "under", afu.CATEGORY_OVER: "over"}
    return {f"{kind[i.category]}:{i.reason.split(chr(39))[1]}" for i in issues}


def test_abbreviation_first_use_fast_path_parity(monkeypatch) -> None:
    doc = (
        "Plain prose line with no known abbreviations at all.\n"
        "Another plain sentence about hardware and software.\n"
        "Bare ETL appears before any expansion.\n"
        "A directed acyclic graph\\index{Directed Acyclic Graph} (DAG) is built.\n"
        "Later the DAG is scheduled cleanly.\n"
        "Then a directed acyclic graph (DAG) repeats in body prose.\n"
        "Reverse intro RBAC (role-based access control) covers RBAC below.\n"
        "Hyphenated DP-SGD uses clipped gradients.\n"
        "Samples are independent and identically distributed (i.i.d.) here.\n"
        "Using i.i.d. batches preserves the estimator.\n"
    )

    span_calls: list[str] = []
    orig_spans = afu.inline_protected_spans

    def counting_spans(line: str):
        span_calls.append(line)
        return orig_spans(line)

    monkeypatch.setattr(afu, "inline_protected_spans", counting_spans)
    issues, _ = afu.check(Path("vol1/01_test/01_test.qmd"), doc, "test", 0)

    assert _issue_keys(issues) == {"under:ETL", "over:DAG"}
    # Plain prose lines with no abbreviations never invoke inline_protected_spans.
    assert not any("no known abbreviations" in line for line in span_calls)
    assert not any("Another plain sentence" in line for line in span_calls)


def test_abbreviation_first_use_reverse_intro_after_hyphen() -> None:
    doc = (
        "Using -RBAC (role-based access control) defines the term.\n"
        "Subsequent RBAC checks pass.\n"
    )
    issues, _ = afu.check(Path("vol1/02_test/02_test.qmd"), doc, "test", 0)
    assert issues == []


# ---------------------------------------------------------------------------
# 2. figure_print_scale non-figure skip, caching, invalidation, BINDER_NO_CACHE
# ---------------------------------------------------------------------------


def _make_fig_qmd(path: Path, prose: str, figsize_w: float, extra_body: str = "") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        f"# Test Chapter\n\n{prose}\n\n"
        "::: {#fig-sample}\n"
        "```{python}\n"
        "import matplotlib.pyplot as plt\n"
        "from mlsysim.viz import style\n"
        "style.set_book_style()\n"
        f"{extra_body}"
        f"fig, ax = plt.subplots(figsize=({figsize_w}, 2.5))\n"
        "ax.plot([0, 1], [0, 1])\n"
        "ax.set_xlabel('Time (s)')\n"
        "ax.set_ylabel('Value')\n"
        "plt.show()\n"
        "```\n"
        ":::\n",
        encoding="utf-8",
    )


def test_figure_print_scale_skips_non_figure_chapters(tmp_path: Path, monkeypatch) -> None:
    qmd = tmp_path / "books" / "vol1" / "01_ch" / "01_ch.qmd"
    qmd.parent.mkdir(parents=True)
    qmd.write_text(
        "# No Figures\n\n"
        "```{python}\n"
        "x = 2 + 2\n"
        "```\n",
        encoding="utf-8",
    )

    called = False

    def fail_if_called(*_args, **_kwargs):
        nonlocal called
        called = True
        raise AssertionError("worker should not be spawned for non-figure chapters")

    monkeypatch.setattr(fps, "measure_chapter", fail_if_called)
    monkeypatch.setattr(fps, "_can_use_process_pool", lambda: False)
    monkeypatch.setenv("BINDER_CACHE_DIR", str(tmp_path / "cache"))

    assert fps.check_chapters([qmd], tmp_path, workers=2) == []
    assert not called


def test_figure_print_scale_cache_hit_prose_edit_and_invalidation(
    tmp_path: Path, monkeypatch
) -> None:
    (tmp_path / "books").mkdir(parents=True)
    qmd = tmp_path / "books" / "vol1" / "01_ch" / "01_ch.qmd"
    data_csv = qmd.parent / "data" / "series.csv"
    data_csv.parent.mkdir(parents=True)
    data_csv.write_text("x,y\n0,1\n1,2\n", encoding="utf-8")

    # Start with a wide figure (12 in) so it triggers a print-scale finding.
    _make_fig_qmd(qmd, "Short intro line.", figsize_w=12.0)

    cache_dir = tmp_path / "cache"
    monkeypatch.setenv("BINDER_CACHE_DIR", str(cache_dir))
    monkeypatch.delenv("BINDER_NO_CACHE", raising=False)
    # Use deterministic measure_chapter path so we can count worker invocations directly.
    monkeypatch.setattr(fps, "_can_use_process_pool", lambda: False)

    calls = 0
    orig_measure = fps.measure_chapter

    def counting_measure(q: Path, repo_root: Path, timeout: int = 900):
        nonlocal calls
        calls += 1
        return orig_measure(q, repo_root, timeout=timeout)

    monkeypatch.setattr(fps, "measure_chapter", counting_measure)

    # 1. Cold miss executes once and populates print_scale_v1.json.
    first = fps.check_chapters([qmd], tmp_path, workers=1)
    assert calls == 1
    assert (cache_dir / "print_scale_v1.json").is_file()
    scale_findings = [f for f in first if f["code"] == "print-scale"]
    assert len(scale_findings) == 1
    first_line = scale_findings[0]["line"]

    # 2. Prose-only edit shifts figure line number but hits cache without re-running.
    _make_fig_qmd(qmd, "Line 1.\nLine 2.\nLine 3.\nLine 4.", figsize_w=12.0)
    second = fps.check_chapters([qmd], tmp_path, workers=1)
    assert calls == 1
    second_scale = [f for f in second if f["code"] == "print-scale"]
    assert len(second_scale) == 1
    assert second_scale[0]["line"] == first_line + 3

    # 3. Editing the CSV inside chapter data/ invalidates the cache.
    data_csv.write_text("x,y\n0,2\n1,4\n", encoding="utf-8")
    fps.check_chapters([qmd], tmp_path, workers=1)
    assert calls == 2

    # 4. Editing Python cell code invalidates the cache and clears the finding.
    _make_fig_qmd(qmd, "Line 1.\nLine 2.\nLine 3.\nLine 4.", figsize_w=6.5)
    fourth = fps.check_chapters([qmd], tmp_path, workers=1)
    assert calls == 3
    assert [f for f in fourth if f["code"] == "print-scale"] == []

    # 5. BINDER_NO_CACHE=1 bypasses the cache even when content is unchanged.
    monkeypatch.setenv("BINDER_NO_CACHE", "1")
    fps.check_chapters([qmd], tmp_path, workers=1)
    assert calls == 4


# ---------------------------------------------------------------------------
# 3. code_exec caching, invalidation, and plt.close("all") cleanup
# ---------------------------------------------------------------------------


def test_code_exec_cache_invalidation_and_plt_close(tmp_path: Path, monkeypatch) -> None:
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
    assert code_exec.check_code_exec(qmd) == []
    assert marker.read_text() == "1"
    import matplotlib.pyplot as plt
    assert plt.get_fignums() == []
    assert (cache_dir / "code_exec_v1.json").is_file()

    # 2. Prose-only edit hits cache without executing Python cells.
    write_chapter("Edited prose paragraph with extra words.", plot_body)
    assert code_exec.check_code_exec(qmd) == []
    assert marker.read_text() == "1"

    # 3. Editing chapter data/*.csv invalidates cache and re-executes.
    data_csv.write_text("a\n2\n", encoding="utf-8")
    assert code_exec.check_code_exec(qmd) == []
    assert marker.read_text() == "2"

    # 4. Editing cell code invalidates cache and re-executes.
    write_chapter("Edited prose paragraph with extra words.", plot_body + "\nx = 99")
    assert code_exec.check_code_exec(qmd) == []
    assert marker.read_text() == "3"

    # 5. BINDER_NO_CACHE=1 forces execution even when cached.
    monkeypatch.setenv("BINDER_NO_CACHE", "1")
    assert code_exec.check_code_exec(qmd) == []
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
    issues1 = code_exec.check_code_exec(qmd)
    issues2 = code_exec.check_code_exec(qmd)
    assert len(issues1) == 1 and "intentional failure" in issues1[0].message
    assert len(issues2) == 1
    assert marker.read_text() == "6"


# ---------------------------------------------------------------------------
# 4. bib_lint.parse_bib exact line numbers and entry parsing
# ---------------------------------------------------------------------------


def test_bib_lint_parse_bib_exact_lines_and_entries() -> None:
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
    entries, preambles = bib_lint.parse_bib(text)
    assert [e.key for e in entries] == ["smith2024", "doe2025"]
    assert [e.entry_type for e in entries] == ["article", "inproceedings"]
    assert [e.start_line for e in entries] == [5, 12]
    assert entries[0].get("title").value == "{MLSys} Benchmark {Suite}"
    assert entries[0].get("year").quote_style == "raw"
    assert entries[1].get("author").quote_style == '"'
    assert any("@string{acm = {ACM}}" in chunk for chunk in preambles)


def test_bib_lint_parse_bib_unbalanced_braces_reports_exact_line() -> None:
    text = "\n\n@article{broken2025,\n  title = {Unclosed\n"
    with pytest.raises(ValueError, match="line 3"):
        bib_lint.parse_bib(text)


# ---------------------------------------------------------------------------
# 5. concept_maps fast frontmatter + single-read behavior
# ---------------------------------------------------------------------------


def test_concept_maps_frontmatter_reads_only_header(tmp_path: Path) -> None:
    qmd = tmp_path / "chapter.qmd"
    huge_body = "# Heading\n" + ("body line without fences\n" * 5000)
    qmd.write_text(
        "---\n"
        "title: Sample\n"
        "concepts: chapter_concepts.yml\n"
        "---\n"
        + huge_body,
        encoding="utf-8",
    )
    meta = concept_maps._frontmatter(qmd)
    assert meta == {"title": "Sample", "concepts": "chapter_concepts.yml"}

    no_fm = tmp_path / "no_fm.qmd"
    no_fm.write_text("# No frontmatter\nbody\n", encoding="utf-8")
    assert concept_maps._frontmatter(no_fm) == {}

    unclosed = tmp_path / "unclosed.qmd"
    unclosed.write_text("---\ntitle: Unclosed\n", encoding="utf-8")
    assert concept_maps._frontmatter(unclosed) == {}

    bad_yaml = tmp_path / "bad.qmd"
    bad_yaml.write_text("---\ntitle: [unterminated\n---\nbody\n", encoding="utf-8")
    with pytest.raises(yaml.YAMLError):
        concept_maps._frontmatter(bad_yaml)


def test_concept_maps_reads_each_yaml_once(tmp_path: Path, monkeypatch) -> None:
    books = tmp_path / "books"
    ch = books / "vol1" / "01_intro"
    ch.mkdir(parents=True)
    (ch / "01_intro.qmd").write_text("---\nconcepts: 01_intro_concepts.yml\n---\n", encoding="utf-8")
    yml = ch / "01_intro_concepts.yml"
    yml.write_text(
        yaml.safe_dump(
            {
                "concept_map": {
                    "schema_version": 2,
                    "source": "01_intro.qmd",
                    "primary_concepts": ["Roofline"],
                    "secondary_concepts": [],
                    "claims": {"Roofline": "Links compute and bandwidth."},
                }
            }
        ),
        encoding="utf-8",
    )

    read_counts: dict[Path, int] = {}
    orig_read_yaml = concept_maps._read_yaml

    def counting_read_yaml(p: Path):
        rp = p.resolve()
        read_counts[rp] = read_counts.get(rp, 0) + 1
        return orig_read_yaml(p)

    monkeypatch.setattr(concept_maps, "_read_yaml", counting_read_yaml)
    issues = concept_maps.check_concept_maps(books, tmp_path)
    assert issues == []
    assert read_counts == {yml.resolve(): 1}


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
# 7. Supporting micro-optimizations: format_python_in_qmd, notation_strict, fdp
# ---------------------------------------------------------------------------


def test_format_python_in_qmd_in_process_black_behavior() -> None:
    assert fpiq.run_black("x=1", 88) == "x = 1"
    assert fpiq.run_black("x = 'keep'", 150, skip_string_normalization=True) == "x = 'keep'"
    assert fpiq.run_black("x = 'norm'", 88, skip_string_normalization=False) == 'x = "norm"'
    with pytest.raises(subprocess.CalledProcessError):
        fpiq.run_black("def broken(:", 88)


def test_notation_table_macros_cache_invalidates_on_edit(tmp_path: Path) -> None:
    notation_file = tmp_path / "books" / "vol1" / "frontmatter" / "notation.qmd"
    notation_file.parent.mkdir(parents=True)
    notation_file.write_text("| Symbol | Meaning |\n|---|---|\n| $\\Alpha$ | one |\n", encoding="utf-8")
    assert notation_strict.notation_table_macros(tmp_path, "vol1") == {"Alpha"}

    notation_file.write_text("| Symbol | Meaning |\n|---|---|\n| $\\Beta$ | two |\n", encoding="utf-8")
    st = notation_file.stat()
    os.utime(notation_file, ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000))
    assert notation_strict.notation_table_macros(tmp_path, "vol1") == {"Beta"}


def test_fdp_single_walk_stray_discovery_and_indexed_bib_hash(tmp_path: Path) -> None:
    books = tmp_path / "books"
    (books / "vol1" / "01_ch" / "data").mkdir(parents=True)
    (books / "vol1" / "01_ch" / "data" / "ok.csv").write_text("a\n1\n", encoding="utf-8")
    stray_csv = books / "vol1" / "01_ch" / "stray.csv"
    stray_csv.write_text("a\n1\n", encoding="utf-8")
    stray_pq = books / "vol1" / "01_ch" / "dump.parquet"
    stray_pq.write_bytes(b"PAR1")
    # Generated directories must be skipped.
    gen_dir = books / "vol1" / "01_ch" / "_build"
    gen_dir.mkdir(parents=True)
    (gen_dir / "ignored.csv").write_text("a\n1\n", encoding="utf-8")

    strays = fdp.discover_stray_book_datasets(books, tmp_path)
    assert strays == [stray_csv.resolve(), stray_pq.resolve()]

    bib_text = (
        "@article{keyOne,\n  title = {First Paper},\n  year = {2024}\n}\n\n"
        "@inproceedings{keyTwo,\n  title = {Second {Paper}},\n  year = {2025}\n}\n"
    )
    ctx = fdp.BibVerificationContext(
        has_manifest=False,
        manifest={},
        bib_text_by_vol={"vol1": bib_text},
        keys_by_vol={"vol1": {"keyOne", "keyTwo"}},
        entry_hash_cache={},
    )
    h1 = fdp._compute_bib_entry_hash("vol1", "keyTwo", bib_text, ctx)
    expected = hashlib.sha256(
        "@inproceedings{keyTwo, title = {Second {Paper}}, year = {2025} }".encode("utf-8")
    ).hexdigest()
    assert h1 == expected
    assert fdp._compute_bib_entry_hash("vol1", "missingKey", bib_text, ctx) is None
