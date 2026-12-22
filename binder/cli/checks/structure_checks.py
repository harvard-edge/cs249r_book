"""The two concept-map checks of ``check structure``; the rest are in ``binder/topics/structure``."""

from __future__ import annotations

import re
import time
from pathlib import Path
from typing import Any, List

from binder.cli.core.validation_types import ValidationIssue, ValidationRunResult


def run_concept_order(vc: Any, root: Path) -> ValidationRunResult:
    """Report schema-v2 concepts touched before their owning chapter teaches them."""
    result = vc._run_concept_maps(root, include_order=True)
    result.issues = [i for i in result.issues if "used before it is taught" in i.message]
    result.name = "concept-order"
    result.description = "Concepts used before their owning chapter"
    return result


def run_concept_maps(vc: Any, root: Path, include_order: bool = False) -> ValidationRunResult:
    """Validate concept-map YAML files and QMD frontmatter wiring."""
    start = time.time()
    issues: List[ValidationIssue] = []
    from binder.cli.checks.concept_maps import check_concept_maps

    repo_root = vc.config_manager.root_dir
    book_dir = vc.config_manager.book_dir.resolve()
    resolved_root = root.resolve()
    if resolved_root == book_dir:
        contents_dir = book_dir
    elif book_dir in resolved_root.parents:
        # Always scope concept-map validation to the full volume directory
        # (never a single chapter) so cross-chapter ownership checks resolve.
        rel_parts = resolved_root.relative_to(book_dir).parts
        vol_candidate = book_dir / rel_parts[0]
        contents_dir = (
            vol_candidate
            if rel_parts and re.fullmatch(r"vol[1-4]", rel_parts[0]) and vol_candidate.is_dir()
            else book_dir
        )
    else:
        contents_dir = book_dir
    validate_taxonomy = getattr(vc, "_concept_maps_validate_taxonomy", True)
    findings = check_concept_maps(
        contents_dir,
        repo_root,
        include_order=include_order,
        validate_taxonomy=validate_taxonomy,
    )
    for finding in findings:
        issues.append(
            ValidationIssue(
                file=finding.path,
                line=1,
                code="concept_map_wiring",
                message=finding.message,
                severity=finding.severity,
            )
        )

    map_files = list(contents_dir.glob("**/*_concepts.y*ml"))
    return ValidationRunResult(
        name="concept-maps",
        description="Concept-map YAML files and frontmatter wiring",
        files_checked=len(map_files),
        issues=issues,
        elapsed_ms=int((time.time() - start) * 1000),
    )
