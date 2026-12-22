"""Footnotes: where markers go, what definitions look like, and matching the two."""

from binder.topics.footnotes import (
    capitalization,
    cross_chapter,
    definition_shape,
    integrity,
    lead_in_capitalization,
    length,
    physical_units,
    placement,
    silence_rule,
    slug_taxonomy,
)

CHECKS = (
    definition_shape.CHECK,
    placement.CHECK,
    integrity.CHECK,
    cross_chapter.CHECK,
    capitalization.CHECK,
    slug_taxonomy.CHECK,
    silence_rule.CHECK,
    physical_units.CHECK,
    length.CHECK,
    lead_in_capitalization.CHECK,
)
