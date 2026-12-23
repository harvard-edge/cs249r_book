"""The bibliography, and the sources that captions and war stories name."""

from binder.topics.bib import (
    case_studies,
    case_study_provenance,
    duplicate_keys,
    hygiene,
    integrity,
    key_content,
    key_year,
    links,
    orphans,
    source_notes,
    style,
    verify,
)

CHECKS = (
    hygiene.CHECK,
    style.CHECK,
    integrity.CHECK,
    orphans.CHECK,
    key_content.CHECK,
    key_year.CHECK,
    duplicate_keys.CHECK,
    links.CHECK,
    verify.CHECK,
    source_notes.CHECK,
    case_studies.CHECK,
    case_study_provenance.CHECK,
)
