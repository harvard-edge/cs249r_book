"""`binder layout release`: which findings stop a release."""

from binder.cli.commands.layout import LayoutCommand
from binder.cli.core.margin_geometry import MarginGeometryFinding, MarginGeometrySummary
from binder.cli.layout import (
    margin_geometry_report,
)


class _Cfg:
    def __init__(self, root):
        self.root_dir = root
        self.book_dir = root  / "books"


def test_release_gate_blocks_body_and_trim_but_not_margin_advisories():
    assert margin_geometry_report.blocks_release("body-overflow-bottom")
    assert margin_geometry_report.blocks_release("trim-overflow-bottom")
    assert not margin_geometry_report.blocks_release("overlap")
    assert not margin_geometry_report.blocks_release("overflow-bottom")
    assert not margin_geometry_report.blocks_release("overflow-top")


def test_margin_geometry_colors_preserve_existing_and_release_policies():
    assert margin_geometry_report.issue_color("overlap") == "red"
    assert margin_geometry_report.issue_color(
        "overlap", release_policy=True
    ) == "yellow"
    assert margin_geometry_report.issue_color(
        "body-overflow-bottom", release_policy=True
    ) == "red"


def test_release_command_executes_reporting_path(monkeypatch, capsys, tmp_path):
    finding = MarginGeometryFinding(
        44,
        "body-overflow-bottom",
        "body",
        "body text extends 11pt below main text frame",
        (144, 572, 532, 704),
        "Bitter Lesson prose",
    )
    row = {
        "finding": finding,
        "label": "10",
        "chapter": "Introduction",
        "source_file": "",
        "source_line": 0,
        "section": "The Bitter Lesson",
    }
    command = LayoutCommand(_Cfg(tmp_path), None)
    monkeypatch.setattr(
        margin_geometry_report,
        "collect_rows",
        lambda *_args, **_kwargs: ([row], 1, 1),
    )

    assert not command._release_layout(tmp_path / "release.pdf")
    output = capsys.readouterr().out
    assert "body-frame" in output
    assert "BLOCKING release geometry" in output


def test_release_command_passes_with_advisory_margin_overlap(
    monkeypatch, capsys, tmp_path
):
    finding = MarginGeometryFinding(
        18,
        "overlap",
        "right",
        "mixed and text boxes intersect by 4pt",
        (470, 130, 540, 150),
        "diagram label",
    )
    row = {
        "finding": finding,
        "label": "18",
        "chapter": "Introduction",
        "source_file": "",
        "source_line": 0,
        "section": "",
    }
    command = LayoutCommand(_Cfg(tmp_path), None)
    monkeypatch.setattr(
        margin_geometry_report,
        "collect_rows",
        lambda *_args, **_kwargs: ([row], 1, 1),
    )

    assert command._release_layout(tmp_path / "release.pdf")
    output = capsys.readouterr().out
    assert "BLOCKING release geometry 0" in output
    assert "ADVISORY margin geometry 1" in output


def test_margin_geometry_summary_separates_trim_crossing_from_text_box_overflow(tmp_path):
    summary = MarginGeometrySummary(
        pdf_path=tmp_path / "book.pdf",
        page_count=2,
        pages_scanned=2,
        findings=[
            MarginGeometryFinding(
                1,
                "overflow-bottom",
                "right",
                "caption below text box but inside trim",
                (470, 660, 555, 700),
            ),
            MarginGeometryFinding(
                2,
                "trim-overflow-bottom",
                "bottom",
                "drawing crosses trim",
                (80, 664, 468, 907),
            ),
        ],
    )

    assert summary.overflows == 2
    assert [finding.page for finding in summary.page_edge_overflows] == [2]
