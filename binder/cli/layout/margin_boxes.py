"""Find text and pictures in the margins of a page, and those that run off it or collide.

Coordinates follow pdfplumber: x from the left edge, ``top`` and ``bottom`` down from the top.
"""

from __future__ import annotations

import re
from typing import Dict, List, Tuple

FOOTER_FRAC = 0.06  # the bottom 6% of a page holds the footer and page number
# Margin material is on the left of even pages and on the right of odd pages.
LEFT_MARGIN_RIGHT_FRAC = 0.22
RIGHT_MARGIN_LEFT_FRAC = 0.78


def margin_side(pw, x0, x1) -> str:
    """Return the physical margin side containing an object, if any."""
    if x1 <= pw * LEFT_MARGIN_RIGHT_FRAC:
        return "left"
    if x0 >= pw * RIGHT_MARGIN_LEFT_FRAC:
        return "right"
    return ""


def graphic_objects(pw, images, rects=None, curves=None):
    """Return substantial image/vector boxes that sit in a margin band."""
    objects = list(images or []) + list(rects or []) + list(curves or [])
    margin_max_w = pw * 0.25
    graphics = []
    for obj in objects:
        x0 = obj.get("x0", 0)
        x1 = obj.get("x1", 0)
        top = obj.get("top", 0)
        bottom = obj.get("bottom", 0)
        width = x1 - x0
        height = bottom - top
        if not margin_side(pw, x0, x1):
            continue
        if width <= 0 or height <= 0 or width > margin_max_w:
            continue
        graphics.append(obj)
    return graphics


def page_overflow(pw, ph, chars, images, tol):
    """Pure geometry: true margin-column chars/images whose bottom runs
    below the usable bottom (footer band top + tol). Returns (over_chars,
    over_imgs). Coordinates follow pdfplumber: x0 from left, bottom from
    page top (increasing downward). Unit-tested with dict fixtures.

    A char counts as margin content when it sits in either physical margin
    band. This handles bound PDFs where margin notes alternate left/right.
    Likewise an image/vector box must be narrow and fully in a margin band,
    not a full-text-block figure straddling the body column.
    """
    usable_bottom = ph * (1.0 - FOOTER_FRAC) + tol

    # Text overflow is bounded to the page: a real margin caption clips at
    # the page edge (dips into the footer band, still on-page). Text flung
    # far BELOW the page edge (bottom > ph) is figure-internal label text
    # mispositioned off-canvas, not a margin caption — exclude it. Images
    # (below) stay uncapped: a tall margin figure legitimately runs off.
    over_chars = [line for line in text_lines(pw, chars) if usable_bottom < line["bottom"] <= ph]
    margin_max_w = pw * 0.25
    over_imgs = [
        im
        for im in images
        if margin_side(pw, im.get("x0", 0), im.get("x1", 0))
        and (im.get("x1", 0) - im.get("x0", 0)) <= margin_max_w
        and im["bottom"] > usable_bottom
    ]
    return over_chars, over_imgs


def text_lines(pw, chars) -> List[dict]:
    """Cluster left/right margin chars into logical text-line boxes."""
    raw_lines: Dict[Tuple[str, float], list] = {}
    for c in chars:
        side = margin_side(pw, c["x0"], c["x1"])
        if not side:
            continue
        for key in raw_lines:
            key_side, ly = key
            if key_side == side and abs(c["top"] - ly) < 2.0:
                raw_lines[key].append(c)
                break
        else:
            raw_lines[(side, c["top"])] = [c]

    lines = []
    for key in sorted(raw_lines, key=lambda item: (item[0], item[1])):
        line_chars = sorted(raw_lines[key], key=lambda c: c["x0"])
        text = "".join(ch.get("text", "") for ch in line_chars).strip()
        if not text:
            continue
        lines.append(
            {
                "side": key[0],
                "x0": min(ch["x0"] for ch in line_chars),
                "x1": max(ch["x1"] for ch in line_chars),
                "top": min(ch["top"] for ch in line_chars),
                "bottom": max(ch["bottom"] for ch in line_chars),
                "text": text[:90],
            }
        )
    return lines


def _is_substantial(text: str) -> bool:
    """True when text contains at least six ASCII letters or digits."""
    return len(re.findall(r"[A-Za-z0-9]", text or "")) >= 6


def baseline_crowding(
    pw,
    chars,
    min_gap: float = 3.0,
    min_deficit: float = 1.0,
) -> List[Tuple[dict, dict, float]]:
    """Return adjacent margin text lines whose baselines are implausibly close.

    This intentionally uses baseline/top distance instead of bbox
    intersection. Normal sidenote leading can make adjacent line boxes
    geometrically overlap; truly bad collisions have baselines only a few
    points apart.
    """
    lines = text_lines(pw, chars)
    findings: List[Tuple[dict, dict, float]] = []
    for prev, cur in zip(lines, lines[1:]):
        if prev.get("side") != cur.get("side"):
            continue
        if not (_is_substantial(prev["text"]) and _is_substantial(cur["text"])):
            continue
        baseline_gap = cur["top"] - prev["top"]
        deficit = min_gap - baseline_gap
        if 0 < baseline_gap < min_gap and deficit >= min_deficit:
            findings.append((prev, cur, deficit))
    return findings


def image_text_overlaps(
    pw,
    chars,
    images,
    min_image_edge: float = 20.0,
) -> List[Tuple[dict, dict, float]]:
    """Return substantial margin text lines intersecting substantial images.

    Tiny icons are ignored; those often sit inside callout artwork and are
    expected to share a band with labels.
    """
    lines = text_lines(pw, chars)
    overlaps: List[Tuple[dict, dict, float]] = []
    for im in images or []:
        im_side = margin_side(pw, im.get("x0", 0), im.get("x1", 0))
        if not im_side:
            continue
        width = im.get("x1", 0) - im.get("x0", 0)
        height = im.get("bottom", 0) - im.get("top", 0)
        if width < min_image_edge or height < min_image_edge:
            continue
        for line in lines:
            if line.get("side") != im_side:
                continue
            if not _is_substantial(line["text"]):
                continue
            x_overlap = min(line["x1"], im["x1"]) - max(line["x0"], im["x0"])
            y_overlap = min(line["bottom"], im["bottom"]) - max(line["top"], im["top"])
            if x_overlap > 0 and y_overlap > 1.0:
                overlaps.append((line, im, y_overlap))
    return overlaps
