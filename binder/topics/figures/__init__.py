"""Figures and images: captions, labels, placement, and image files."""

from binder.topics.figures import (
    caption_heads,
    captions,
    div_syntax,
    explore_bindings,
    external,
    files,
    flow,
    formats,
    label_required,
    margin_caption_required,
    missing,
    print_scale,
    svg_xml,
)

CHECKS = (
    captions.CHECK,
    caption_heads.CHECK,
    div_syntax.CHECK,
    label_required.CHECK,
    margin_caption_required.CHECK,
    flow.CHECK,
    files.CHECK,
    missing.CHECK,
    external.CHECK,
    formats.CHECK,
    svg_xml.CHECK,
    print_scale.CHECK,
    explore_bindings.CHECK,
)
