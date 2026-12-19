"""Unit tests for ``binder.cli.core.qmd`` and ``generated_paths`` re-export."""

from __future__ import annotations

from pathlib import Path

from binder.cli.checks import generated_paths
from binder.cli.core.qmd import (
    GENERATED_DIRS,
    extract_frontmatter,
    fenced_line_mask,
    find_labels,
    find_math_spans,
    find_xrefs,
    is_generated,
    iter_fenced_blocks,
    iter_python_cells,
    iter_qmd_files,
)


def test_generated_paths_reexports_canonical_core_definitions():
    assert generated_paths.GENERATED_DIRS is GENERATED_DIRS
    assert generated_paths.is_generated is is_generated


def test_is_generated_and_iter_qmd_files_skip_generated_trees(tmp_path: Path):
    books = tmp_path / "books"
    valid_paths = [
        books / "vol1" / "01_intro" / "01_intro.qmd",
        books / "vol2" / "01_scale" / "01_scale.qmd",
        books / "vol3" / "01_edge" / "01_edge.qmd",
        books / "vol4" / "01_boundary" / "01_boundary.qmd",
    ]
    ignored_paths = [
        books / "_build" / "pdf-vol1" / "stale.qmd",
        books / ".quarto" / "cache" / "cached.qmd",
        books / "vol1" / "01_intro" / "01_intro_files" / "fig.qmd",
        books / "node_modules" / "pkg" / "readme.qmd",
        books / "__pycache__" / "tmp.qmd",
        books / ".venv" / "lib" / "sample.qmd",
    ]
    for path in [*valid_paths, *ignored_paths]:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("# Chapter\n", encoding="utf-8")

    for path in valid_paths:
        assert is_generated(path, books) is False
    for path in ignored_paths:
        assert is_generated(path, books) is True

    assert iter_qmd_files(books) == sorted(valid_paths)
    assert len(iter_qmd_files(books, exclude_generated=False)) == len(valid_paths) + len(ignored_paths)

    # Single-file root support
    assert iter_qmd_files(valid_paths[0]) == [valid_paths[0]]
    non_qmd = books / "notes.txt"
    non_qmd.write_text("hi", encoding="utf-8")
    assert iter_qmd_files(non_qmd) == []
    assert iter_qmd_files(books / "does-not-exist") == []


def test_extract_frontmatter_path_and_str_edge_cases(tmp_path: Path):
    qmd = tmp_path / "chapter.qmd"
    qmd.write_text(
        "---\n"
        "title: Causal Boundary\n"
        "number-sections: true\n"
        "---\n"
        "\n"
        "# Heading\n"
        "Body text.\n",
        encoding="utf-8",
    )
    meta, body_line = extract_frontmatter(qmd)
    assert meta == {"title": "Causal Boundary", "number-sections": True}
    assert body_line == 5

    # String input
    meta_s, line_s = extract_frontmatter("---\nauthor: Ada\n...\nBody\n")
    assert meta_s == {"author": "Ada"}
    assert line_s == 4

    # Empty frontmatter
    assert extract_frontmatter("---\n---\nBody\n") == ({}, 3)

    # Missing, unclosed, malformed, and non-mapping frontmatter
    assert extract_frontmatter("# No frontmatter\n") == ({}, 1)
    assert extract_frontmatter("---\ntitle: Unclosed\n") == ({}, 1)
    assert extract_frontmatter("---\n: [bad yaml\n---\nBody\n") == ({}, 1)
    assert extract_frontmatter("---\n- a\n- b\n---\nBody\n") == ({}, 1)
    assert extract_frontmatter(tmp_path / "missing.qmd") == ({}, 1)


def test_iter_fenced_blocks_and_fenced_line_mask():
    doc = (
        "Prose line 1\n"
        "```python\n"
        "x = 1\n"
        "```\n"
        "Inline ```not-a-fence``` text\n"
        "````markdown\n"
        "```python\n"
        "nested()\n"
        "```\n"
        "````\n"
        "  ~~~bash\n"
        "  echo ok\n"
        "  ~~~\n"
        "```txt\n"
        "unclosed body\n"
    )
    blocks = list(iter_fenced_blocks(doc))
    assert len(blocks) == 4

    b0, b1, b2, b3 = blocks
    assert (b0.start_line, b0.end_line, b0.fence_char, b0.fence_len, b0.info, b0.closed) == (
        2, 4, "`", 3, "python", True
    )
    assert b0.body == "x = 1"

    assert (b1.start_line, b1.end_line, b1.fence_len, b1.info, b1.closed) == (
        6, 10, 4, "markdown", True
    )
    assert "```python\nnested()\n```" == b1.body

    assert (b2.start_line, b2.end_line, b2.fence_char, b2.info, b2.closed) == (
        11, 13, "~", "bash", True
    )

    assert (b3.start_line, b3.end_line, b3.closed) == (14, 15, False)
    assert b3.body == "unclosed body"

    lines = doc.splitlines()
    mask = fenced_line_mask(lines)
    assert len(mask) == len(lines)
    assert mask[0] is False
    assert mask[1:4] == [True, True, True]
    assert mask[4] is False  # inline backticks must not open a fence
    assert all(mask[5:10])
    assert all(mask[10:13])
    assert all(mask[13:15])


def test_iter_python_cells_parses_options_and_body_line():
    doc = (
        "# Chapter\n"
        "```python\n"
        "# plain non-executable python block\n"
        "```\n"
        "```{python}\n"
        "#| label: fig-roofline\n"
        "#| echo: false\n"
        "#| fig-cap: \"Roofline model\"\n"
        "import math\n"
        "y = math.sqrt(4)\n"
        "```\n"
        "```{python, eval=true}\n"
        "z = 42\n"
        "```\n"
    )
    cells = list(iter_python_cells(doc))
    assert len(cells) == 2

    c0, c1 = cells
    assert c0.start_line == 5
    assert c0.end_line == 11
    assert c0.body_start_line == 9
    assert c0.label == "fig-roofline"
    assert c0.options == {
        "label": "fig-roofline",
        "echo": "false",
        "fig-cap": "Roofline model",
    }
    assert c0.code == "import math\ny = math.sqrt(4)"

    assert c1.start_line == 12
    assert c1.end_line == 14
    assert c1.body_start_line == 13
    assert c1.label is None
    assert c1.code == "z = 42"


def test_find_math_spans_handles_display_inline_escapes_currency_and_code():
    doc = (
        "Inline $x + y$ and escaped \\$5 price.\n"
        "Budget is $5 to $10 or $5-$10 total.\n"
        "Code span `$a + b$` is ignored, while $z^2$ counts.\n"
        "$$\n"
        "E = mc^2\n"
        "$$\n"
        "```python\n"
        "price = '$not_math$'\n"
        "```\n"
    )
    spans = find_math_spans(doc)
    assert [(s.display, s.content.strip(), s.start_line) for s in spans] == [
        (False, "x + y", 1),
        (False, "z^2", 3),
        (True, "E = mc^2", 4),
    ]


def test_find_math_spans_does_not_merge_currency_into_inline_math():
    doc = (
        "Costs $5 and $x = 1$.\n"
        "Costs $5 and $10, where $x$ is the rate.\n"
        "Range $5-$10 with $y = 2$ and $\\text{cost is \\$5}$.\n"
    )
    spans = find_math_spans(doc)
    assert [(s.display, s.content, s.start_line) for s in spans] == [
        (False, "x = 1", 1),
        (False, "x", 2),
        (False, "y = 2", 3),
        (False, r"\text{cost is \$5}", 3),
    ]


def test_find_labels_and_find_xrefs_skip_code_fences_and_inline_code():
    doc = (
        "# Intro {#sec-intro}\n"
        "\n"
        "See @fig-roofline, @tbl-latency, and @sec-intro.\n"
        "Ignore `@fig-inline-code` and email user@fig-example.com.\n"
        "\n"
        "![Roofline](roof.svg){#fig-roofline .wide}\n"
        "\n"
        "```{python}\n"
        "#| label: fig-plot\n"
        "# Comment mentioning @fig-in-code and {#fig-not-attr}\n"
        "print('ok')\n"
        "```\n"
    )
    labels = find_labels(doc)
    assert [(lbl.kind, lbl.label, lbl.line, lbl.source) for lbl in labels] == [
        ("sec", "sec-intro", 1, "attr"),
        ("fig", "fig-roofline", 6, "attr"),
        ("fig", "fig-plot", 9, "cell"),
    ]

    xrefs = find_xrefs(doc)
    assert [(x.kind, x.label, x.line) for x in xrefs] == [
        ("fig", "fig-roofline", 3),
        ("tbl", "tbl-latency", 3),
        ("sec", "sec-intro", 3),
    ]


def test_discovery_and_checks_ignore_generated_build_trees(tmp_path: Path):
    from binder.cli.checks import (
        lego_cell_architecture,
        math_multiplier_style,
        mitpress_terms,
        percent_tables,
    )
    from binder.cli.core.discovery import ChapterDiscovery, qmd_files_under

    books = tmp_path / "books"
    valid = books / "vol1" / "01_intro" / "01_intro.qmd"
    valid.parent.mkdir(parents=True)
    valid.write_text("# Intro\n\nClean prose.\n", encoding="utf-8")

    stale = books / "_build" / "html-vol1" / "vol1" / "01_intro" / "stale.qmd"
    stale.parent.mkdir(parents=True)
    stale.write_text(
        "# Stale\n\n"
        "A tradeoff in wifi.\n\n"
        "| Col |\n|-----|\n| 10 percent |\n",
        encoding="utf-8",
    )

    assert qmd_files_under(books) == [valid]
    disc = ChapterDiscovery(books)
    assert [ch["path"] for ch in disc.get_all_chapters()] == [valid]
    assert disc.find_chapter_file("stale") is None

    assert lego_cell_architecture.qmd_files([books]) == [valid]
    assert math_multiplier_style._qmd_files([books]) == [valid]
    assert percent_tables.iter_target_files([books]) == [valid]
    assert mitpress_terms.audit([books]) == []
