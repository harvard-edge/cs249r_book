"""Tables and code listings: syntax, captions, and column widths."""

from binder.topics.tables import (
    caption_detached,
    caption_orphan,
    caption_position,
    caption_required,
    colwidths_sum,
    grid_content,
    grid_tables,
    listing_caption,
)

CHECKS = (
    grid_tables.CHECK,
    grid_content.CHECK,
    caption_required.CHECK,
    caption_position.CHECK,
    caption_orphan.CHECK,
    caption_detached.CHECK,
    colwidths_sum.CHECK,
    listing_caption.CHECK,
)
