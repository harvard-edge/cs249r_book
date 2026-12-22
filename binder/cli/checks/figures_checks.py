"""Figure validation checks extracted from ``ValidateCommand``.

Covers the ``figures`` checks that run code or audit datasets: explore-bindings,
print-scale, data-provenance, and cell-provenance. The rest are in ``binder/topics/figures``.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any, List, Optional

from binder.cli.core.project_config import resolve_manifest_path
from binder.cli.core.validation_types import ValidationIssue, ValidationRunResult


def provenance_repo_root(root: Path, default_repo_root: Path) -> Path:
    """Resolve the repository root enclosing a ``books/`` subtree."""
    cur = root.resolve()
    for cand in (cur, *cur.parents):
        if cand.name == "books" and cand.parent != cand:
            return cand.parent
    return default_repo_root


def _import_figure_print_scale():
    from binder.cli.checks import figure_print_scale as fps
    return fps


def _import_figure_data_provenance():
    from binder.cli.checks import figure_data_provenance as fdp
    return fdp


def run_explore_bindings(vc: Any, root: Path) -> ValidationRunResult:
    """Report outdated Explore inputs before the book falls back to static figures."""
    from binder.tools.scripts.compile_figure_explore import check_bindings

    start = time.time()
    explicit_targets = getattr(vc, "_target_files", None)
    files_arg = list(explicit_targets) if explicit_targets is not None else None
    try:
        count, problems = check_bindings(
            root.resolve(),
            files=files_arg,
            text_cache=vc._text_cache,
        )
    except (OSError, KeyError, TypeError, ValueError) as exc:
        count = 0
        problems = [("books/_extensions/mlsysbook-ext/figure-explore/figure-registry.json", str(exc))]
    issues = [ValidationIssue(path, 1, "explore-binding", message) for path, message in problems]
    return vc._result("explore-bindings", "Explore chapter and player bindings", count, issues, start)


def run_figure_print_scale(
    vc: Any, root: Path, ns: Optional[argparse.Namespace] = None
) -> ValidationRunResult:
    """figures --scope print-scale: printed size of matplotlib body figures.

    Executes each chapter's python cells in a subprocess and measures every
    figure inside a ``#fig-`` div; see ``cli/checks/figure_print_scale.py``.
    Positional files (pre-commit) narrow the run to those chapters.
    """
    fps = _import_figure_print_scale()

    t0 = time.time()
    repo_root = Path(__file__).resolve().parents[3]
    if ns is not None and getattr(ns, "files", None):
        candidates = [(repo_root / f) if not Path(f).is_absolute() else Path(f) for f in ns.files]
        candidates = [q.resolve() for q in candidates if q.suffix == ".qmd" and q.is_file()]
    else:
        candidates = vc._qmd_files(root)
    cells_fn = getattr(fps, "_cells", None)
    qmds: List[Path] = []
    for q in candidates:
        text = vc._read_text_cached(q)
        if "```{python}" not in text or "{#fig-" not in text:
            continue
        if cells_fn is not None and not any(fid is not None for fid, _ in cells_fn(text)):
            continue
        qmds.append(q)
    issues = [ValidationIssue(**f) for f in fps.check_chapters(qmds, repo_root)] if qmds else []
    return ValidationRunResult(
        name="figure-print-scale",
        description="Matplotlib print scale and font floor (limits from mlsysim.viz.style)",
        files_checked=len(qmds), issues=issues,
        elapsed_ms=int((time.time() - t0) * 1000),
    )


def run_figure_data_provenance(
    vc: Any, root: Path, ns: Optional[argparse.Namespace] = None
) -> ValidationRunResult:
    """figures --scope data-provenance: Tier-2 CSV headers, column schemas, and Frictionless manifest."""
    fdp = _import_figure_data_provenance()

    t0 = time.time()
    repo_root = provenance_repo_root(root, Path(__file__).resolve().parents[3])
    # Never auto-seal books/datapackage.json on --fix: sealing is gated by
    # figure_data_provenance.py --seal (metadata-only) or --seal-data --reason.

    if ns is not None and getattr(ns, "files", None):
        resolved = [(repo_root / f) if not Path(f).is_absolute() else Path(f) for f in ns.files]
        qmds = [p.resolve() for p in resolved if p.suffix == ".qmd" and p.is_file()]
        csvs = [p.resolve() for p in resolved if p.suffix == ".csv" and p.is_file() and fdp._is_book_csv(p, repo_root)]
        manifest_paths = {
            (repo_root / fdp.DATAPACKAGE_REL_PATH).resolve(),
            resolve_manifest_path(repo_root, "epoch_sustainability_manifest").resolve(),
        }
        manifest_staged = any(p.resolve() in manifest_paths for p in resolved)
        checked, violations = fdp.collect_data_provenance(
            qmds,
            scan_root=Path("/nonexistent"),
            repo_root=repo_root,
            verify_manifest=bool(qmds),
        )
        for p in resolved:
            if p.is_file():
                for stray in fdp.discover_stray_book_datasets(p, repo_root=repo_root):
                    checked += 1
                    violations.append(
                        fdp.ProvenanceViolation(
                            file=fdp._rel(stray, repo_root),
                            line=1,
                            code="stray_chapter_dataset",
                            message=(
                                f"Dataset file '{stray.name}' sits outside a chapter 'data/' directory, "
                                "which would bypass Tier-2 provenance and manifest sealing."
                            ),
                            context=fdp._rel(stray, repo_root),
                            suggestion=(
                                "Move empirical datasets to books/volN/<chapter>/data/<name>.csv "
                                "and seal books/datapackage.json."
                            ),
                        )
                    )
        bib_ctx = fdp._load_bib_context(repo_root)
        anchor_cache: dict = {}
        for csv_path in csvs:
            checked += 1
            violations.extend(
                fdp.check_csv_file(
                    csv_path,
                    repo_root=repo_root,
                    bib_cache=bib_ctx,
                    anchor_cache=anchor_cache,
                )
            )
        if csvs or manifest_staged:
            target_csvs = fdp.discover_book_csvs(repo_root) if manifest_staged else csvs
            violations.extend(
                fdp.check_datapackage(
                    target_csvs,
                    repo_root=repo_root,
                    check_orphans=True,
                )
            )
    else:
        qmds = vc._qmd_files(root)
        scan_root = root.parent if (root.is_file() and root.suffix == ".qmd") else root
        checked, violations = fdp.collect_data_provenance(qmds, scan_root=scan_root, repo_root=repo_root)

    issues = [ValidationIssue(**v.to_issue_kwargs()) for v in violations]
    return ValidationRunResult(
        name="figure-data-provenance",
        description="Tier-2 data/*.csv provenance headers, column schemas, and Frictionless manifest",
        files_checked=checked,
        issues=issues,
        elapsed_ms=int((time.time() - t0) * 1000),
    )


def run_figure_cell_provenance(
    vc: Any, root: Path, ns: Optional[argparse.Namespace] = None
) -> ValidationRunResult:
    """figures --scope cell-provenance: #fig-* Python cell header Provenance: block."""
    fdp = _import_figure_data_provenance()

    t0 = time.time()
    repo_root = provenance_repo_root(root, Path(__file__).resolve().parents[3])
    if ns is not None and getattr(ns, "files", None):
        resolved = [(repo_root / f) if not Path(f).is_absolute() else Path(f) for f in ns.files]
        qmds = [p.resolve() for p in resolved if p.suffix == ".qmd" and p.is_file()]
    else:
        qmds = vc._qmd_files(root)
    checked, violations = fdp.collect_cell_provenance(qmds, repo_root=repo_root)
    issues = [ValidationIssue(**v.to_issue_kwargs()) for v in violations]
    return ValidationRunResult(
        name="figure-cell-provenance",
        description="Matplotlib #fig-* cell header Provenance: lineage block",
        files_checked=checked,
        issues=issues,
        elapsed_ms=int((time.time() - t0) * 1000),
    )
