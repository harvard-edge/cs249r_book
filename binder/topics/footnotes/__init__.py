"""Footnotes: where markers go, what definitions look like, and matching the two."""

from binder.topics.footnotes import (
    capitalization,
    cross_chapter,
    definition_shape,
    integrity,
    lead_in_capitalization,
    physical_units,
    placement,
    sentence_count,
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
    sentence_count.CHECK,
    lead_in_capitalization.CHECK,
)
