"""`binder layout margins`, `overlaps`, and `collisions`."""

from binder.cli.layout import (
    collisions,
    margin_boxes,
    source_map,
)

PW, PH = 600.0, 800.0   # footer band top = 752


def _img(x0, bottom):
    # Narrow margin figure (~1.25in = 90pt wide).
    return {"x0": x0, "x1": x0 + 90, "bottom": bottom, "top": bottom - 40}


def _char(x0, bottom, text="x", x1=None):
    return {
        "x0": x0,
        "x1": x0 + 6 if x1 is None else x1,
        "bottom": bottom,
        "top": bottom - 8,
        "text": text,
    }


def test_margin_image_past_footer_is_flagged():
    over_c, over_i = margin_boxes.page_overflow(
        PW, PH, chars=[], images=[_img(500, 775)], tol=2.0
    )
    assert len(over_i) == 1 and not over_c


def test_left_margin_content_past_footer_is_flagged():
    over_c, over_i = margin_boxes.page_overflow(
        PW, PH, chars=[_char(40, 775)], images=[_img(30, 775)], tol=2.0
    )
    assert len(over_c) == 1 and len(over_i) == 1


def test_main_column_content_below_footer_is_not_margin_overflow():
    # x0=200 is the main column, not the margin — handled by `collisions`, not here.
    over_c, over_i = margin_boxes.page_overflow(
        PW, PH, chars=[_char(200, 775)], images=[_img(200, 775)], tol=2.0
    )
    assert not over_c and not over_i


def test_margin_content_above_footer_is_clean():
    over_c, over_i = margin_boxes.page_overflow(
        PW, PH, chars=[_char(500, 740)], images=[_img(500, 700)], tol=2.0
    )
    assert not over_c and not over_i


def test_tolerance_respected():
    # bottom=755 is 3pt below the 752 footer line.
    over_tight, _ = margin_boxes.page_overflow(
        PW, PH, chars=[_char(500, 755)], images=[], tol=2.0
    )
    over_loose, _ = margin_boxes.page_overflow(
        PW, PH, chars=[_char(500, 755)], images=[], tol=10.0
    )
    assert len(over_tight) == 1   # 755 > 752+2
    assert len(over_loose) == 0   # 755 < 752+10


def test_full_width_line_is_not_margin_overflow():
    # A code-listing / wide-table line in the main/body column should not be
    # flagged as margin content.
    chars = [_char(200, 775), _char(400, 775)]  # same baseline
    over_c, _ = margin_boxes.page_overflow(PW, PH, chars=chars, images=[], tol=2.0)
    assert not over_c


def test_full_width_image_straddling_margin_is_not_flagged():
    # A figure spanning the text block (x0 left of the margin, wide) is main
    # content even if it dips low; only narrow margin figures count.
    wide = {"x0": 80, "x1": 520, "bottom": 775, "top": 600}
    _, over_i = margin_boxes.page_overflow(PW, PH, chars=[], images=[wide], tol=2.0)
    assert not over_i


def test_narrow_margin_figure_past_footer_still_flagged():
    # A genuine margin figure: starts in the margin, ~1.25in (90pt) wide.
    fig = {"x0": 500, "x1": 590, "bottom": 775, "top": 660}
    _, over_i = margin_boxes.page_overflow(PW, PH, chars=[], images=[fig], tol=2.0)
    assert len(over_i) == 1


def test_text_flung_below_page_edge_is_excluded():
    # Figure-internal label placed off-canvas (bottom well past page height) is
    # not a margin caption clipping at the edge — exclude from the text signal.
    over_c, _ = margin_boxes.page_overflow(
        PW, PH, chars=[_char(500, PH + 120)], images=[], tol=2.0
    )
    assert not over_c


def test_caption_clipping_at_page_edge_is_flagged():
    # A margin caption dipping into the footer band but still on-page → flagged.
    over_c, _ = margin_boxes.page_overflow(
        PW, PH, chars=[_char(500, PH - 5)], images=[], tol=2.0
    )
    assert len(over_c) == 1


def test_chapter_filter_matches_title_slug_and_substring():
    assert source_map.matches_chapter("Inference at Scale", ["Inference at Scale"])
    assert source_map.matches_chapter("Inference at Scale", ["inference-at-scale"])
    assert source_map.matches_chapter("Distributed Training Systems", ["training"])
    assert not source_map.matches_chapter("Inference at Scale", ["Model Training"])


def test_margin_baseline_crowding_uses_baseline_gap_not_bbox_overlap():
    crowded = [
        _char(500, 108, text="first line", x1=555),
        _char(500, 110, text="second line", x1=560),
    ]
    normal = [
        _char(500, 108, text="first line", x1=555),
        _char(500, 116, text="second line", x1=560),
    ]

    assert len(margin_boxes.baseline_crowding(PW, crowded)) == 1
    assert not margin_boxes.baseline_crowding(PW, normal)


def test_margin_image_text_overlap_ignores_tiny_icons_and_flags_big_images():
    chars = [_char(500, 108, text="substantial label", x1=560)]
    tiny_icon = {"x0": 500, "x1": 510, "top": 96, "bottom": 112}
    big_image = {"x0": 490, "x1": 590, "top": 96, "bottom": 130}

    assert not margin_boxes.image_text_overlaps(PW, chars, [tiny_icon])
    assert len(margin_boxes.image_text_overlaps(PW, chars, [big_image])) == 1


def test_left_margin_vector_text_overlap_is_flagged():
    chars = [_char(40, 108, text="substantial label", x1=110)]
    vector_box = {"x0": 30, "x1": 120, "top": 96, "bottom": 130}

    assert len(margin_boxes.image_text_overlaps(PW, chars, [vector_box])) == 1


def test_collision_csv_is_machine_readable(capsys):
    finding = collisions.CollisionFinding(
        sheet=74,
        label="66",
        chapter="Inference at Scale",
        band="footer",
        y=688.4,
        snippet="Bursts starve shared KV cache.",
    )

    collisions.write_csv([finding])

    out = capsys.readouterr().out
    assert "chapter,sheet,label,band,y,snippet" in out
    assert "Inference at Scale,74,66,footer,688.4" in out
