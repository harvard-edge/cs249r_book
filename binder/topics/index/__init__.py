"""The back-of-book index: where ``\\index{}`` entries go and what they say."""

from binder.topics.index import (
    anti_patterns,
    bold_definitions,
    encap_conflicts,
    forbidden_contexts,
    placement,
    tag_placement,
    xref_resolves,
)

CHECKS = (
    placement.CHECK,
    anti_patterns.CHECK,
    tag_placement.CHECK,
    xref_resolves.CHECK,
    forbidden_contexts.CHECK,
    encap_conflicts.CHECK,
    bold_definitions.CHECK,
)
