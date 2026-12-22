"""Figure validation checks extracted from ``ValidateCommand``.

Covers the ``figures`` checks that run code: explore-bindings and print-scale. The rest are in
``binder/topics/figures`` and ``binder/topics/datasets``.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any, List, Optional

from binder.cli.core.validation_types import ValidationIssue, ValidationRunResult


def _import_figure_print_scale():
    from binder.cli.checks import figure_print_scale as fps
    return fps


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
