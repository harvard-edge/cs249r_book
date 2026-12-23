"""The layout plan: the source line behind a finding, and the change it suggests."""

from pathlib import Path

from binder.cli.core.margin_geometry import MarginGeometryFinding
from binder.cli.layout import (
    margin_geometry_report,
    plan,
    source_map,
    whitespace,
)
from binder.cli.layout.whitespace import PageReport


def test_source_line_match_normalizes_pdf_hyphenation(tmp_path):
    qmd = tmp_path / "chapter.qmd"
    qmd.write_text(
        "\n".join([
            "# Introduction",
            "",
            "[^fn-wsc]: **Warehouse-Scale Computer (WSC)**: Barroso and "
            "Holzle describe the datacenter as one system.",
        ]),
        encoding="utf-8",
    )

    assert source_map.find_source_line(
        qmd,
        "Ware-house-Scale Com-puter (WSC)",
    ) == 3


def test_source_line_match_strips_rendered_sidenote_number(tmp_path):
    qmd = tmp_path / "chapter.qmd"
    qmd.write_text(
        "\n".join([
            "# System Paradigms",
            "",
            "HIPAA (Health Insurance Portability and Accountability Act) appears "
            "in prose before the rendered sidenote.",
            "",
            "[^fn-hipaa]: **HIPAA (Health Insurance Portability and "
            "Accountability Act)**: This US law translates security measures.",
        ]),
        encoding="utf-8",
    )

    assert source_map.find_source_line(
        qmd,
        "15 HIPAA (Health In- surance Portability and Accountability Act)",
    ) == 5


def test_source_line_match_prefers_footnote_title_over_nearby_mentions(tmp_path):
    qmd = tmp_path / "chapter.qmd"
    qmd.write_text(
        "\n".join([
            "# System Paradigms",
            "",
            "[^fn-inference]: **Inference**: Mentions 2 W edge accelerators.",
            "",
            "[^fn-cloud-elastic-cost]: **Pay-as-You-Go Pricing**: Sustained "
            "workloads drive the total cost of ownership (TCO) analysis later.",
            "",
            "[^fn-tco]: [offset=65mm] **Total Cost of Ownership (TCO)**: "
            "Quantifies the gap between sticker price and true system cost.",
        ]),
        encoding="utf-8",
    )

    assert source_map.find_source_line(
        qmd,
        "16 Total Cost of Ownership (TCO) : Quantifies the gap",
    ) == 7


def test_source_line_match_ignores_short_bold_title_subset(tmp_path):
    qmd = tmp_path / "chapter.qmd"
    qmd.write_text(
        "\n".join([
            "# Neural Computation",
            "",
            "[^fn-inference]: **Inference**: This boundary changes which "
            "hardware is viable, from data center GPUs to 2 W edge accelerators.",
            "",
            "[^fn-edge]: [offset=-65mm] **Edge Inference Accelerators**: "
            "The Edge TPU operates in the mobile tier.",
        ]),
        encoding="utf-8",
    )

    assert source_map.find_source_line(
        qmd,
        "44 Edge Inference Ac- celerators : The Edge TPU",
    ) == 5


def test_source_line_match_allows_short_rendered_labels(tmp_path):
    qmd = tmp_path / "chapter.qmd"
    qmd.write_text(
        "\\node[right=12pt] {Execution\\\\ Opt.};\n",
        encoding="utf-8",
    )

    assert source_map.find_source_line(qmd, "Execution Opt.") == 1


def test_callout_break_suggestion_moves_existing_late_tcbbreak(tmp_path):
    qmd_dir = tmp_path  / "books" / "vol1" / "hw"
    qmd_dir.mkdir(parents=True)
    qmd = qmd_dir / "hw.qmd"
    qmd.write_text(
        "\n".join([
            ":::: {#nbk-throughput .callout-notebook title=\"The throughput ceiling\"}",
            "",
            "**The hardware constraints**",
            "",
            "- Peak compute",
            "",
            "**The workload characteristics**",
            "",
            "- Model",
            "- Data movement",
            "",
            "```{=latex}",
            "\\tcbbreak",
            "```",
            "",
            "**The prediction**",
            "",
            "::::",
        ]),
        encoding="utf-8",
    )

    suggestion = source_map.suggest_callout_break_fix(
        tmp_path,
        "books/vol1/hw/hw.qmd",
        7,
        "The workload characteristics",
    )

    assert "move existing \\tcbbreak from line 13 to before line 7" in suggestion
    assert "The throughput ceiling" in suggestion


def test_callout_break_suggestion_inserts_at_semantic_label(tmp_path):
    qmd_dir = tmp_path  / "books" / "vol1" / "hw"
    qmd_dir.mkdir(parents=True)
    qmd = qmd_dir / "hw.qmd"
    qmd.write_text(
        "\n".join([
            ":::: {#chk-example .callout-checkpoint title=\"Checkpoint\"}",
            "",
            "**First section**",
            "",
            "- Item A",
            "",
            "**Second section**",
            "",
            "- Item B",
            "",
            "::::",
        ]),
        encoding="utf-8",
    )

    suggestion = source_map.suggest_callout_break_fix(
        tmp_path,
        "books/vol1/hw/hw.qmd",
        8,
        "Item B",
    )

    assert "insert \\tcbbreak before line 7" in suggestion
    assert "callout-checkpoint" in suggestion


def test_callout_break_suggestion_moves_whole_callout_near_start(tmp_path):
    qmd_dir = tmp_path  / "books" / "vol1" / "hw"
    qmd_dir.mkdir(parents=True)
    qmd = qmd_dir / "hw.qmd"
    qmd.write_text(
        "\n".join([
            ":::: {#chk-example .callout-checkpoint title=\"Checkpoint\"}",
            "",
            "**First section**",
            "",
            "- Item A",
            "",
            "::::",
        ]),
        encoding="utf-8",
    )

    suggestion = source_map.suggest_callout_break_fix(
        tmp_path,
        "books/vol1/hw/hw.qmd",
        3,
        "First section",
    )

    assert "move the whole callout or its lead-in earlier" in suggestion


def test_layout_strategy_routes_callout_source_context(tmp_path):
    qmd_dir = tmp_path  / "books" / "vol1" / "hw"
    qmd_dir.mkdir(parents=True)
    qmd = qmd_dir / "hw.qmd"
    qmd.write_text(
        "\n".join([
            ":::: {#chk-example .callout-checkpoint title=\"Checkpoint\"}",
            "",
            "**First section**",
            "",
            "- Item A",
            "",
            "**Second section**",
            "",
            "- Item B",
            "",
            "::::",
            "",
            "Some adjacent source-flow block.",
        ]),
        encoding="utf-8",
    )

    report = PageReport(
        sheet=1,
        label="1",
        chapter="Hardware",
        whitespace_pts=160,
        whitespace_frac=0.28,
        body_bottom_y=500,
        usable_bottom_y=660,
        cause="callout/box",
        detail="Second section",
        source_file="books/vol1/hw/hw.qmd",
        source_line=7,
    )

    assert whitespace.strategy_for(tmp_path, report) == "callout-tcbbreak"

    report.source_line = 13
    assert whitespace.strategy_for(tmp_path, report) == "source-flow-callout-adjacent"

    report.source_file = ""
    report.source_line = 0
    assert whitespace.strategy_for(tmp_path, report) == "callout-localize"


def test_margin_geometry_strategy_routes_source_context(tmp_path):
    qmd_dir = tmp_path  / "books" / "vol1" / "hw"
    qmd_dir.mkdir(parents=True)
    qmd = qmd_dir / "hw.qmd"
    qmd.write_text(
        "\n".join([
            "# Hardware",
            "",
            "::: {.column-margin}",
            "![](images/svg/accel.svg){width=\"100%\"}",
            "*Accelerator margin caption.*",
            ":::",
            "",
            "[^fn-chip]: **Chip placement**: The note sits in the margin.",
        ]),
        encoding="utf-8",
    )

    finding = MarginGeometryFinding(
        page=4,
        issue="overflow-bottom",
        side="right",
        detail="text extends to 724pt, 28pt below text box",
        bbox=(420, 680, 520, 724),
        snippet="Chip placement",
    )
    base_row = {
        "finding": finding,
        "source_file": "books/vol1/hw/hw.qmd",
        "source_line": 0,
    }

    row = dict(base_row, source_line=8)
    assert margin_geometry_report.strategy_for(tmp_path, row) == "margin-offset"

    row = dict(base_row, source_line=4)
    assert margin_geometry_report.strategy_for(tmp_path, row) == "margin-vspace"

    row = dict(base_row, source_file="", source_line=0)
    assert margin_geometry_report.strategy_for(tmp_path, row) == "margin-geometry-review"


def test_layout_plan_defers_margin_until_main_flow_is_clean(tmp_path):
    main = PageReport(
        sheet=10,
        label="8",
        chapter="Hardware",
        whitespace_pts=160,
        whitespace_frac=0.28,
        body_bottom_y=500,
        usable_bottom_y=660,
        cause="callout/box",
        detail="Second section",
        source_file="books/vol1/hw/hw.qmd",
        source_line=7,
        layout_strategy="callout-tcbbreak",
    )
    margin_finding = MarginGeometryFinding(
        page=11,
        issue="overflow-bottom",
        side="right",
        detail="text extends to 724pt, 28pt below text box",
        bbox=(420, 680, 520, 724),
        snippet="Chip placement",
    )
    margin_row = {
        "finding": margin_finding,
        "label": "9",
        "chapter": "Hardware",
        "source_file": "books/vol1/hw/hw.qmd",
        "source_line": 8,
        "section": "Accelerators",
    }

    repairs = plan.build_plan(
        tmp_path,
        volume="vol1",
        pdf_path=tmp_path / "vol1.pdf",
        whitespace_rows=[main],
        margin_rows=[margin_row],
        pages_scanned=20,
        page_count=20,
    )

    assert repairs["workflow"]["next_phase"] == "1-main-flow"
    assert repairs["counts"]["ready"] == 1
    assert repairs["counts"]["deferred"] == 1
    main_item, margin_item = repairs["items"]
    assert main_item["phase"] == "1-main-flow"
    assert main_item["ready"] is True
    assert margin_item["phase"] == "2-margin-calibration"
    assert margin_item["deferred"] is True
    assert margin_item["ready"] is False

    margin_only = plan.build_plan(
        tmp_path,
        volume="vol1",
        pdf_path=tmp_path / "vol1.pdf",
        whitespace_rows=[],
        margin_rows=[margin_row],
        pages_scanned=20,
        page_count=20,
    )

    assert margin_only["workflow"]["next_phase"] == "2-margin-calibration"
    assert margin_only["items"][0]["deferred"] is False


def test_source_map_is_scoped_to_pdf_volume(tmp_path):
    root = tmp_path
    vol1 = root  / "books" / "vol1" / "introduction"
    vol2 = root  / "books" / "vol2" / "introduction"
    vol1.mkdir(parents=True)
    vol2.mkdir(parents=True)
    (vol1 / "introduction.qmd").write_text("# Introduction\n", encoding="utf-8")
    (vol2 / "introduction.qmd").write_text("# Introduction\n", encoding="utf-8")
    pdf_dir = root  / "books" / "_build" / "pdf-vol1"
    pdf_dir.mkdir(parents=True)

    sources = source_map.build_source_map(
        pdf_dir / "Machine-Learning-Systems-Vol1.pdf"
    )

    assert sources["Introduction"] == (
        Path("books/vol1/introduction/introduction.qmd")
    )


def test_source_map_ignores_volume_prefixed_generated_files(tmp_path):
    books = tmp_path / 'books'
    chapter = books / 'vol4/01_boundary/01_boundary.qmd'
    chapter.parent.mkdir(parents=True)
    chapter.write_text('# The Causal Boundary\n')
    for name in ('vol4-preface-check.tex', 'vol3.pdf', 'vol2'):
        (books / name).write_text('Generated artifact must not be traversed as a directory.\n')
    unrelated = books / 'vol4-notes/01_boundary'
    unrelated.mkdir(parents=True)
    (unrelated / '01_boundary.qmd').write_text('# Unrelated notes\n')
    # An unscoped PDF exercises fallback discovery; all artifacts are retained.
    result = source_map.build_source_map(books / '_build/proof.pdf')
    assert result == {'The Causal Boundary': Path('books/vol4/01_boundary/01_boundary.qmd')}
    assert (books / 'vol4-preface-check.tex').is_file()


def test_source_map_recognizes_vol3_and_vol4_and_nearest_volume(tmp_path):
    books = tmp_path / 'books'
    for volume in ('vol3', 'vol4'):
        chapter = books / volume / 'introduction/introduction.qmd'
        chapter.parent.mkdir(parents=True)
        chapter.write_text('# Introduction\n')
    for volume in ('vol3', 'vol4'):
        result = source_map.build_source_map(
            books / f'_build/pdf-{volume}/Machine-Learning-Systems-{volume}.pdf')
        assert result['Introduction'] == Path(f'books/{volume}/introduction/introduction.qmd')
    assert source_map.volume_from_pdf_path(
        Path('/tmp/MLSysBook-vol1/books/_build/pdf-vol4/01_boundary.pdf')) == 'vol4'
