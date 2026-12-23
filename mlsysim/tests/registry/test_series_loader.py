"""Tests for the CSV loader behind ``load_series``."""

from pathlib import Path

from mlsysim.core.series_loader import (
    LocalSeries,
    parse_column_schema,
    parse_series_provenance,
)

VALID_V1_CSV = """\
# Figures: vol1:fig-demo-curve
# Source: Demo et al. (2025), Benchmarking Systems (@demo2025paper)
# Locator: Table 2, p. 4
# URL: https://arxiv.org/abs/2501.00001
# License: CC-BY-4.0
# Verified: 2026-10-15
# Epistemic: measured (board-level power meter integrated over run duration)
# Method: transcribed (manual extraction of Table 2 rows)
# Computation: Direct transcription of published median latency and convergence columns across two checkpoints.
# Columns:
#   step: integer [step] — Benchmark iteration index
#   latency_ms: number [ms] — Median request latency
#   model_tag: string [identifier] — Model checkpoint identifier
#   converged: boolean [flag] — Whether run reached target accuracy
#   run_date: date [ISO-8601 date] — Benchmark execution date
# Notes: Single-node baseline measurements on reference hardware.
step,latency_ms,model_tag,converged,run_date
1,12.5,demo-small,True,2026-01-15
2,24.0,demo-large,False,2026-02-20
"""


def test_parses_v1_schema_and_hashes(tmp_path: Path):
    csv_path = tmp_path / "demo.csv"
    csv_path.write_text(VALID_V1_CSV, encoding="utf-8")
    series = LocalSeries(csv_path)

    assert series.provenance["figures"] == "vol1:fig-demo-curve"
    assert series.provenance["locator"] == "Table 2, p. 4"
    assert series.provenance["license"] == "CC-BY-4.0"
    assert series.provenance["method"].startswith("transcribed")
    assert len(series.column_schema) == 5
    assert series.malformed_column_lines == ()
    assert [c.name for c in series.column_schema] == [
        "step",
        "latency_ms",
        "model_tag",
        "converged",
        "run_date",
    ]
    assert series.column_schema[1].type == "number"
    assert series.column_schema[1].unit == "ms"
    assert len(series.file_sha256) == 64
    assert len(series.data_sha256) == 64

    comment_tweaked = tmp_path / "tweaked.csv"
    comment_tweaked.write_text(
        VALID_V1_CSV.replace("Table 2, p. 4", "Table 2, page 4"),
        encoding="utf-8",
    )
    series2 = LocalSeries(comment_tweaked)
    assert series2.file_sha256 != series.file_sha256
    assert series2.data_sha256 == series.data_sha256


def test_backwards_compatible_with_legacy_slide_csv(tmp_path: Path):
    legacy = tmp_path / "legacy_slide.csv"
    legacy.write_text(
        "# Source: Slide Author (2024)\n"
        "#   continued citation line\n"
        "# License: CC-BY-4.0 | Verified: 2026-09-01\n"
        "# Notes: Slide-local series without Columns block.\n"
        "x,y\n"
        "1,2.5\n",
        encoding="utf-8",
    )
    s = LocalSeries(legacy)
    assert s.provenance["source"] == "Slide Author (2024) continued citation line"
    assert s.provenance["verified"] == "2026-09-01"
    assert s.column_schema == ()
    assert s.columns == ("x", "y")
    assert s.entries == ({"x": 1.0, "y": 2.5},)


def test_parse_column_schema_flags_malformed_lines():
    specs, bad = parse_column_schema(
        "year: integer [year] — Publication year\n"
        "broken_line_without_brackets\n"
        "score: number [percent] -- Benchmark score\n"
    )
    assert [s.name for s in specs] == ["year", "score"]
    assert bad == ("broken_line_without_brackets",)


def test_parse_series_provenance_keeps_columns_separate_from_top_keys():
    prov = parse_series_provenance(
        [
            "# Source: Paper (@key)",
            "# Columns:",
            "#   alpha: number [ratio] — Learning rate",
            "#   beta: integer [count] — Step count",
            "# Notes: Trailing note.",
        ]
    )
    assert "alpha" not in prov
    assert "beta" not in prov
    assert prov["notes"] == "Trailing note."
    specs, bad = parse_column_schema(prov["columns"])
    assert bad == ()
    assert [s.name for s in specs] == ["alpha", "beta"]
