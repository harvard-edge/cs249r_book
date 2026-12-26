"""How chapters, appendices, and volumes are laid out, and their headings."""

from binder.topics.structure import (
    appendix_opening,
    blank_before,
    case,
    contracts,
    h2_landings,
    heading_levels,
    ids,
    number_offset,
    parts,
    pdf_entry_numbering,
    purpose_stack,
    purpose_unnumbered,
    tree,
    unnumbered_target,
)

CHECKS = (
    heading_levels.CHECK,
    h2_landings.CHECK,
    number_offset.CHECK,
    pdf_entry_numbering.CHECK,
    parts.CHECK,
    purpose_unnumbered.CHECK,
    purpose_stack.CHECK,
    appendix_opening.CHECK,
    ids.CHECK,
    case.CHECK,
    blank_before.CHECK,
    unnumbered_target.CHECK,
    tree.CHECK,
    contracts.CHECK,
)
