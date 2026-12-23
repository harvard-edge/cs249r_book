"""Guess which block forced a page break, from the top of the page after it."""

from __future__ import annotations

from typing import Tuple

HEADER_FRAC = 0.06  # the top 6% of a page holds the running header


def guess_cause(page) -> Tuple[str, str, str]:
    """Best-effort guess at the block that probably forced the break.

    Inspects the top region of the next page (after the header band)
    and returns (cause, detail, size_hint):
        cause      — one of: table, figure, callout/box, heading,
                     paragraph, delayed-opener, unknown
        detail     — caption / heading / title text (truncated)
        size_hint  — "10 rows", "380pt tall", etc., where extractable
    """
    if page is None:
        return ("end-of-document", "", "")

    page_h = page.height
    page_w = page.width
    header_y = page_h * HEADER_FRAC
    # "Top of next page" = first ~40% of usable height after header.
    zone_bottom = header_y + (page_h - header_y) * 0.40

    # 1. Figure? — any image object whose top is in the zone.
    images = getattr(page, "images", []) or []
    for im in images:
        if header_y < im.get("top", 0) < zone_bottom:
            im_h = im.get("height", 0) or (im.get("bottom", 0) - im.get("top", 0))
            size_hint = f"{int(im_h)}pt tall" if im_h else ""
            detail = _extract_caption(page, prefix_pattern="Figure")
            return ("figure", detail, size_hint)

    chars = [c for c in page.chars if header_y < c["top"] < zone_bottom]

    # 2. Table? — many horizontal lines (rules) clustered in the zone.
    #    Tables in this book are typed with booktabs-style rules.
    lines = getattr(page, "lines", []) or []
    rects = getattr(page, "rects", []) or []
    horiz_lines_full = [
        ln
        for ln in lines
        if header_y < ln.get("top", 0) < zone_bottom and abs(ln.get("height", 0)) < 1.0
    ]
    # booktabs tables typically have >= 3 horizontal rules.
    if len(horiz_lines_full) >= 3:
        # Row estimate: count distinct text-line y-positions BETWEEN the
        # topmost and bottommost rule of the table. Booktabs uses only
        # 3 rules (top / mid / bottom) regardless of row count, so we
        # have to count baselines, not rules.
        rule_ys = sorted(ln.get("top", 0) for ln in horiz_lines_full)
        top_rule_y = rule_ys[0]
        bot_rule_y = rule_ys[-1]
        # Allow the table to extend somewhat below the zone (tables
        # often run further down the page); scan all chars within the
        # rule band.
        table_chars = [c for c in page.chars if top_rule_y - 2 <= c["top"] <= bot_rule_y + 2]
        # Distinct baselines (y rounded to nearest pt).
        ys = {round(c["top"], 0) for c in table_chars}
        rows_est = max(0, len(ys) - 1)  # -1 for header row
        size_hint = f"{rows_est} rows" if rows_est else ""
        detail = _extract_caption(page, prefix_pattern="Table")
        return ("table", detail, size_hint)

    # 3. Callout / box? — a large filled rectangle in the zone.
    #    Heuristic: a rect taller than ~30pt and at least 60% of main
    #    column width counts as a box.
    for r in rects:
        top = r.get("top", 0)
        if not (header_y < top < zone_bottom):
            continue
        height = r.get("height", 0) or (r.get("bottom", 0) - top)
        width = r.get("width", 0) or (r.get("x1", 0) - r.get("x0", 0))
        if height >= 30 and width >= page_w * 0.45:
            # First line of text inside the box = callout title.
            title = _first_line_text(chars, top_y_min=top)
            return ("callout/box", title, "")

    if not chars:
        lower_chars = [c for c in page.chars if c["top"] >= zone_bottom]
        first_lower = _first_line_text(lower_chars)
        if first_lower:
            return ("delayed-opener", first_lower, "")
        return ("unknown", "", "")

    # 4. Heading? — first line's font size is notably above median.
    sizes = [round(c.get("size", 0), 1) for c in chars if c.get("size")]
    if sizes:
        sorted_sizes = sorted(sizes)
        median = sorted_sizes[len(sorted_sizes) // 2]
        # First line: chars sharing the topmost band (within 2pt).
        top_y = min(c["top"] for c in chars)
        first_line_sizes = [
            round(c.get("size", 0), 1)
            for c in chars
            if abs(c["top"] - top_y) < 2.0 and c.get("size")
        ]
        if first_line_sizes:
            first_max = max(first_line_sizes)
            if first_max >= median + 1.5:
                heading = _first_line_text(chars)
                return ("heading", heading, "")

    # 5. Paragraph fallback — return the first ~60 chars so it's
    # easy to grep back to the source.
    first_text = _first_line_text(chars)
    return ("paragraph", first_text, "")


def _first_line_text(chars, top_y_min: float = 0.0) -> str:
    """Reconstruct the topmost text line from a list of page chars."""
    if not chars:
        return ""
    candidates = [c for c in chars if c["top"] >= top_y_min]
    if not candidates:
        return ""
    top_y = min(c["top"] for c in candidates)
    line_chars = [c for c in candidates if abs(c["top"] - top_y) < 2.0]
    line_chars.sort(key=lambda c: c["x0"])
    text = "".join(c.get("text", "") for c in line_chars).strip()
    return _truncate(text, 70)


def _extract_caption(page, prefix_pattern: str) -> str:
    """Find a 'Table X.Y:' or 'Figure X.Y:' caption on a page.

    Captions in this book are rendered by Quarto as:
        Table N.M: Some caption text
    We extract the line beginning with the given prefix and return
    the caption text (truncated). Returns "" if not found.
    """
    try:
        text = page.extract_text() or ""
    except Exception:
        return ""
    for raw in text.splitlines():
        line = raw.strip()
        if not line.startswith(prefix_pattern):
            continue
        # Strip "Table N.M:" / "Figure N.M:" prefix. Allow up to 30
        # chars because pdfplumber sometimes drops spaces, producing
        # e.g. "Table5.3summarizes:" instead of "Table 5.3 summarizes:".
        colon = line.find(":")
        if colon != -1 and colon < 30:
            line = line[colon + 1 :].strip()
        return _truncate(line, 70)
    return ""


def _truncate(s: str, n: int) -> str:
    """Strip soft hyphens and shorten text to ``n`` characters with a trailing ellipsis."""
    s = s.replace("­", "").strip()  # strip soft hyphens
    if len(s) <= n:
        return s
    return s[: n - 1].rstrip() + "…"
