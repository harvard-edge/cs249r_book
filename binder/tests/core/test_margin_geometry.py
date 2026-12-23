"""Boxes on a page that leave the text area, the margin, or the paper."""

import pymupdf
import pytest

from binder.cli.core.margin_geometry import scan_page


class _Rect:
    def __init__(self, x0, y0, x1, y1):
        self.x0 = x0
        self.y0 = y0
        self.x1 = x1
        self.y1 = y1
        self.width = x1 - x0
        self.height = y1 - y0
        self.is_empty = self.width <= 0 or self.height <= 0


class _FakePage:
    def __init__(self, blocks=None, drawings=None):
        self._blocks = blocks or []
        self._drawings = [{"rect": _Rect(*d)} for d in (drawings or [])]

    def get_text(self, kind):
        assert kind == "dict"
        return {"blocks": self._blocks}

    def get_drawings(self):
        return self._drawings


def _text_block(x0, y0, x1, y1, text="margin text"):
    return {
        "type": 0,
        "bbox": (x0, y0, x1, y1),
        "lines": [{"spans": [{"text": text}]}],
    }


def test_native_margin_geometry_detects_real_graphic_text_overlap():
    page = _FakePage(
        blocks=[_text_block(470, 100, 555, 150, "overlapping margin note")],
        drawings=[(480, 130, 540, 180)],
    )

    findings = scan_page(page, 12)

    assert [f.issue for f in findings] == ["overlap"]
    assert findings[0].page == 12
    assert "overlapping margin note" in findings[0].snippet


def test_native_margin_geometry_merges_adjacent_caption_with_figure():
    page = _FakePage(
        blocks=[_text_block(470, 144, 555, 164, "caption directly below")],
        drawings=[(480, 100, 540, 140)],
    )

    assert scan_page(page, 12) == []


def test_native_margin_geometry_ignores_body_figure_internals_in_margin_band():
    page = _FakePage(
        blocks=[_text_block(70, 700, 105, 716, "axis label")],
        drawings=[
            (63, 680, 450, 730),  # full body/table graphic inside the trim edge
            (74, 704, 82, 714),   # internal icon in the physical margin band
        ],
    )

    assert scan_page(page, 12) == []


def test_native_margin_geometry_flags_true_margin_bottom_overflow():
    page = _FakePage(
        blocks=[_text_block(470, 690, 555, 720, "caption below text box")],
    )

    findings = scan_page(page, 12)

    assert [f.issue for f in findings] == ["overflow-bottom"]
    assert findings[0].side == "right"


def test_native_margin_geometry_flags_body_text_crossing_main_frame():
    page = _FakePage(
        blocks=[_text_block(82, 650, 410, 704, "Bitter Lesson prose")],
    )

    findings = scan_page(page, 44)

    assert [f.issue for f in findings] == ["body-overflow-bottom"]
    assert findings[0].side == "body"
    assert "Bitter Lesson prose" in findings[0].snippet


def test_native_margin_geometry_allows_normal_final_line_glyph_depth():
    page = _FakePage(
        blocks=[_text_block(82, 650, 410, 696, "ordinary final baseline")],
    )

    assert scan_page(page, 43) == []


def test_native_margin_geometry_ignores_narrow_margin_note_below_main_frame():
    page = _FakePage(
        blocks=[_text_block(470, 650, 555, 710, "intentional margin note")],
    )

    findings = scan_page(page, 41)

    assert [f.issue for f in findings] == ["overflow-bottom"]


def test_native_margin_geometry_flags_body_drawing_crossing_trim():
    page = _FakePage(drawings=[(80, 676, 468, 907)])

    findings = scan_page(page, 215)

    assert [f.issue for f in findings] == ["trim-overflow-bottom"]
    assert findings[0].page == 215


def test_native_margin_geometry_ignores_clipped_vector_sentinel_bounds():
    page = _FakePage(drawings=[(105, 299, 333, 60768)])

    assert scan_page(page, 95) == []


def test_native_margin_geometry_ignores_cover_page_label_in_printer_strip():
    page = _FakePage(
        blocks=[_text_block(576, 742, 586, 752, "i")],
    )

    assert scan_page(page, 1) == []


def test_native_margin_geometry_keeps_cover_exemption_out_of_body_pages():
    page = _FakePage(
        blocks=[_text_block(576, 742, 586, 752, "i")],
    )

    findings = scan_page(page, 5)
    assert "trim-overflow-bottom" in [f.issue for f in findings]


def test_native_margin_geometry_flags_body_text_crossing_trim():
    page = _FakePage(
        blocks=[_text_block(144, 713, 532, 761, "section prose beyond trim")],
    )

    findings = scan_page(page, 248)

    assert [f.issue for f in findings] == ["trim-overflow-bottom"]
    assert "section prose beyond trim" in findings[0].snippet


def test_native_margin_geometry_flags_body_text_wholly_below_trim():
    page = _FakePage(
        blocks=[_text_block(90, 748, 468, 761, "paragraph hidden below trim")],
    )

    findings = scan_page(page, 248)

    assert [f.issue for f in findings] == ["trim-overflow-bottom"]
    assert "paragraph hidden below trim" in findings[0].snippet


def test_trim_check_finds_text_omitted_by_normal_extraction():
    with pymupdf.open() as document:
        page = document.new_page(width=576, height=720)
        page.insert_text((100, 745), "Paragraph hidden below the page")
        assert "Paragraph hidden" not in page.get_text()
        findings = scan_page(page, 10)
        assert any(f.issue == "trim-overflow-bottom" and f.bbox[3] > page.rect.height
                   for f in findings)


@pytest.mark.parametrize("printer_marks", [False, True])
def test_trim_check_uses_actual_page_geometry(printer_marks):
    with pymupdf.open() as document:
        page = document.new_page(width=612 if printer_marks else 576,
                                 height=756 if printer_marks else 720)
        if printer_marks:
            page.set_trimbox(pymupdf.Rect(18, 18, 594, 738))
        page.insert_text((100, 730 if printer_marks else 700), "Text inside the trim")
        assert not any(f.issue.startswith("trim-overflow-") for f in scan_page(page, 10))


def test_existing_cover_printer_label_exemption_survives_unclipped_scan():
    with pymupdf.open() as document:
        page = document.new_page(width=612, height=756)
        page.set_trimbox(pymupdf.Rect(18, 18, 594, 738))
        page.insert_text((590, 752), "3")
        assert not any(f.issue.startswith("trim-overflow-") for f in scan_page(page, 1))
