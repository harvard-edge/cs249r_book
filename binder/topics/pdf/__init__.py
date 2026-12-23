"""The built PDF of each volume: references, numbers, layout, and lost text."""

from binder.topics.pdf import (
    compression,
    figure_font_floor,
    numbering,
    purpose_overflow,
    table_spacing,
    verify,
    warnings,
)

CHECKS = (
    verify.CHECK,
    numbering.CHECK,
    table_spacing.CHECK,
    purpose_overflow.CHECK,
    warnings.CHECK,
    figure_font_floor.CHECK,
    compression.CHECK,
)
