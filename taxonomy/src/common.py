"""Shared errors, source names and identifiers for field and chapter graphs."""

import hashlib

# The ML Systems Taxonomy page: its source folder and its public address.
SITE_URL = "https://mlsysbook.ai"
SITE_DIR = "taxonomy"
PAGE_URL = f"{SITE_URL}/{SITE_DIR}/"


class ConceptGraphError(ValueError):
    """An authored graph or its supporting records failed validation."""


def digest(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()
