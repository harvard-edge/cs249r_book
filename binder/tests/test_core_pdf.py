"""Unit tests for ``binder.cli.core.pdf`` and the acyclic _pdf_checks boundary."""

from __future__ import annotations

import ast
import os
from pathlib import Path

from binder.cli.core.pdf import (
    LOG_STALENESS_TOLERANCE_S,
    PDF_BY_VOLUME,
    chapter_for_sheet,
    default_log_path,
    default_pdf_path,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
PDF_CHECKS_PATH = REPO_ROOT / "binder" / "cli" / "commands" / "_pdf_checks.py"


def test_pdf_by_volume_covers_four_volumes_tinytorch_and_dynamic_fallback():
    assert PDF_BY_VOLUME["vol1"] == "Machine-Learning-Systems-Vol1.pdf"
    assert PDF_BY_VOLUME["vol2"] == "Machine-Learning-Systems-Vol2.pdf"
    assert PDF_BY_VOLUME["vol3"] == "Machine-Learning-Systems-Vol3.pdf"
    assert PDF_BY_VOLUME["vol4"] == "Machine-Learning-Systems-Vol4.pdf"
    assert PDF_BY_VOLUME["tinytorch"] == "TinyTorch.pdf"
    assert PDF_BY_VOLUME["vol5"] == "Machine-Learning-Systems-Vol5.pdf"
    assert PDF_BY_VOLUME.get("vol6") == "Machine-Learning-Systems-Vol6.pdf"


def test_default_pdf_and_log_path_with_staleness_guard(tmp_path: Path):
    quarto_dir = tmp_path / "books"
    pdf_path = default_pdf_path(quarto_dir, "vol3")
    assert pdf_path == quarto_dir / "_build" / "pdf-vol3" / "Machine-Learning-Systems-Vol3.pdf"

    # No log yet -> None
    assert default_log_path(quarto_dir, "vol3") is None

    # Create PDF + fresh sidecar latex-build.log
    pdf_path.parent.mkdir(parents=True)
    pdf_path.write_bytes(b"%PDF-1.7\n")
    log_path = pdf_path.parent / "latex-build.log"
    log_path.write_text("This is LuaHBTeX", encoding="utf-8")

    now = pdf_path.stat().st_mtime
    os.utime(log_path, (now, now))
    assert default_log_path(quarto_dir, "vol3") == log_path

    # Stale log older than LOG_STALENESS_TOLERANCE_S -> rejected (None)
    stale_time = now - LOG_STALENESS_TOLERANCE_S - 60.0
    os.utime(log_path, (stale_time, stale_time))
    assert default_log_path(quarto_dir, "vol3") is None

    # Newer sibling log in quarto_dir is picked up
    sibling_log = quarto_dir / "Machine-Learning-Systems-Vol3.log"
    sibling_log.write_text("Fresh sibling log", encoding="utf-8")
    os.utime(sibling_log, (now + 1.0, now + 1.0))
    assert default_log_path(quarto_dir, "vol3") == sibling_log


def test_chapter_for_sheet_boundaries():
    starts = [(12, "1 Introduction"), (38, "2 System Paradigms"), (75, "3 ML Lifecycle")]
    assert chapter_for_sheet(1, starts) == "Frontmatter"
    assert chapter_for_sheet(11, starts) == "Frontmatter"
    assert chapter_for_sheet(12, starts) == "1 Introduction"
    assert chapter_for_sheet(37, starts) == "1 Introduction"
    assert chapter_for_sheet(38, starts) == "2 System Paradigms"
    assert chapter_for_sheet(99, starts) == "3 ML Lifecycle"
    assert chapter_for_sheet(1, []) == "(no outline)"


def test_pdf_checks_has_zero_imports_from_layout():
    """AST guard: commands/_pdf_checks.py must never import layout or LayoutCommand."""
    source = PDF_CHECKS_PATH.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(PDF_CHECKS_PATH))
    violations: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if "layout" in alias.name:
                    violations.append(f"line {node.lineno}: import {alias.name}")
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            names = [a.name for a in node.names]
            if "layout" in mod or "LayoutCommand" in names:
                violations.append(f"line {node.lineno}: from {mod} import {', '.join(names)}")
    assert violations == [], f"Circular import detected in _pdf_checks.py: {violations}"
