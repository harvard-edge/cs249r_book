"""Unit tests for ``binder.cli.core.pdf``."""

from __future__ import annotations

import os
from pathlib import Path

from binder.cli.core.pdf import (
    LOG_STALENESS_TOLERANCE_S,
    PDF_BY_VOLUME,
    chapter_for_sheet,
    default_log_path,
    default_pdf_path,
)

REPO_ROOT = Path(__file__).resolve().parents[3]


def test_pdf_by_volume_covers_four_volumes_and_dynamic_fallback():
    assert PDF_BY_VOLUME["vol1"] == "Machine-Learning-Systems-Vol1.pdf"
    assert PDF_BY_VOLUME["vol2"] == "Machine-Learning-Systems-Vol2.pdf"
    assert PDF_BY_VOLUME["vol3"] == "Machine-Learning-Systems-Vol3.pdf"
    assert PDF_BY_VOLUME["vol4"] == "Machine-Learning-Systems-Vol4.pdf"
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


def test_default_log_path_discovers_sibling_log(tmp_path):
    """With latex-clean: false the .log sits beside the .tex in the quarto dir."""
    from binder.cli.core.pdf import default_log_path

    assert default_log_path(tmp_path, "vol1") is None  # nothing built yet
    (tmp_path / "Machine-Learning-Systems-Vol1.log").write_text("ok", encoding="utf-8")
    found = default_log_path(tmp_path, "vol1")
    assert found is not None and found.name == "Machine-Learning-Systems-Vol1.log"
    # vol2 is independent and still absent.
    assert default_log_path(tmp_path, "vol2") is None


def test_default_log_path_discovers_preserved_volume_log_and_rejects_stale(tmp_path):
    import os

    from binder.cli.core.pdf import default_log_path, default_pdf_path

    pdf = default_pdf_path(tmp_path, "vol2")
    pdf.parent.mkdir(parents=True)
    pdf.write_bytes(b"%PDF-1.7\n")
    log = pdf.parent / "latex-build.log"
    log.write_text("Current post-render log")
    os.utime(pdf, (1_700_000_000, 1_700_000_000))
    os.utime(log, (1_700_000_002, 1_700_000_002))
    assert default_log_path(tmp_path, "vol2") == log
    assert default_log_path(tmp_path, "vol1") is None
    os.utime(log, (1_699_996_400, 1_699_996_400))
    assert default_log_path(tmp_path, "vol2") is None


def test_stale_log_is_not_auto_discovered(tmp_path):
    """A log older than the PDF describes a different render; do not trust it."""
    import os

    from binder.cli.core.pdf import default_log_path, default_pdf_path

    log = tmp_path / "Machine-Learning-Systems-Vol1.log"
    log.write_text("ok", encoding="utf-8")
    pdf = default_pdf_path(tmp_path, "vol1")
    pdf.parent.mkdir(parents=True, exist_ok=True)
    pdf.write_bytes(b"%PDF-1.7\n")

    # Log an hour older than the PDF -> refused.
    old = pdf.stat().st_mtime - 3600
    os.utime(log, (old, old))
    assert default_log_path(tmp_path, "vol1") is None

    # Log newer than the PDF (normal, and also the failed-build case) -> used.
    fresh = pdf.stat().st_mtime + 5
    os.utime(log, (fresh, fresh))
    assert default_log_path(tmp_path, "vol1") == log


def test_log_discovered_when_pdf_absent(tmp_path):
    """No PDF to compare against: fall back to using the log rather than skipping."""
    from binder.cli.core.pdf import default_log_path

    log = tmp_path / "Machine-Learning-Systems-Vol1.log"
    log.write_text("ok", encoding="utf-8")
    assert default_log_path(tmp_path, "vol1") == log
