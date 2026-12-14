"""Preserve public Python imports during the move to mlsys_taxonomy."""
from .._taxonomy import expose
from mlsys_taxonomy.vocabulary import load_taxonomy, taxonomy_artifacts

__all__ = ["load_taxonomy", "taxonomy_artifacts"]

for _name in (
    "editorial", "exports", "governance", "hierarchy", "history", "legacy_policy",
    "metrics", "provenance", "records", "schema", "snapshot",
):
    globals()[_name] = expose(f"{__name__}.{_name}", f"vocabulary.{_name}")
