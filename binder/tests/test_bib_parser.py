"""Unit tests for ``binder.cli.core.bib_parser`` and core layer boundaries."""

from __future__ import annotations

import ast
import os
import subprocess
import sys
from pathlib import Path

import pytest

from binder.cli.core.bib_parser import (
    FORBIDDEN_FIELDS,
    JOURNAL_ABBREV_PATTERNS,
    Field,
    compute_entry_hash,
    format_entry,
    load_bib_entries,
    parse_bib,
    verify_entry_against_manifest,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
CORE_DIR = REPO_ROOT / "binder" / "cli" / "core"

SAMPLE_BIB = """\
% Header comment
@string{icml = "ICML"}
@preamble{"\\newcommand{\\noop}[1]{}"}

@inproceedings{schrodinger2024nested,
  author  = {Schr\\"{o}dinger, Erwin and {OpenAI Team}},
  title   = {Scaling {LLM} Systems with {GPU} Kernels},
  booktitle = {Proceedings of the International Conference on Machine Learning},
  year    = 2024,
  address = {Vienna, Austria},
  organization = {ICML},
}

@comment{ignored note}

@article{doe2025quoted,
  author = "Doe, Jane",
  title  = "Latency, Throughput, and Energy",
  journal = {Journal of Machine Learning Research},
  year   = {2025},
}
"""


def test_parse_bib_nested_braces_accents_passthrough_and_lines():
    entries, preamble = parse_bib(SAMPLE_BIB)
    assert len(entries) == 2
    assert any("@string" in chunk for chunk in preamble)
    assert any("@preamble" in chunk for chunk in preamble)
    assert any("@comment" in chunk for chunk in preamble)

    first, second = entries
    assert first.entry_type == "inproceedings"
    assert first.key == "schrodinger2024nested"
    assert first.start_line == 5
    assert first.get("author") is not None
    assert r'Schr\"{o}dinger' in first.get("author").value
    assert first.get("year") == Field(name="year", value="2024", quote_style="raw")
    assert first.has("ADDRESS")

    assert second.entry_type == "article"
    assert second.key == "doe2025quoted"
    assert second.start_line == 16
    assert second.get("author") == Field(name="author", value="Doe, Jane", quote_style='"')
    assert second.get("title").value == "Latency, Throughput, and Energy"


def test_parse_bib_unbalanced_braces_raises_with_line_number():
    bad = "\n\n@article{broken2025,\n  title = {Unclosed\n"
    with pytest.raises(ValueError, match=r"Unbalanced braces starting at line 3"):
        parse_bib(bad)


def test_parse_bib_missing_citekey_raises():
    with pytest.raises(ValueError, match=r"Missing citekey at line 1"):
        parse_bib("@article{, title = {X}}")


def test_format_entry_drops_forbidden_fields_and_preserves_raw_integers():
    entries, _ = parse_bib(SAMPLE_BIB)
    formatted = format_entry(entries[0])
    assert formatted.startswith("@inproceedings{schrodinger2024nested,\n")
    assert formatted.endswith("\n}")
    assert "address" not in formatted
    assert "organization" not in formatted
    assert "  year             = 2024," in formatted
    assert "  title            = {Scaling {LLM} Systems with {GPU} Kernels}," in formatted
    assert "address" in FORBIDDEN_FIELDS
    assert len(JOURNAL_ABBREV_PATTERNS) >= 10


def test_compute_entry_hash_whitespace_invariant_and_drift_sensitive():
    raw_a = "@article{k2025,\n  title = {Alpha},\n  year  = {2025},\n}"
    raw_b = "  @article{k2025,   title = {Alpha}, year = {2025}, }\n"
    raw_c = "@article{k2025,\n  title = {Alphas},\n  year  = {2025},\n}"

    assert compute_entry_hash(raw_a) == compute_entry_hash(raw_b)
    assert compute_entry_hash(raw_a) != compute_entry_hash(raw_c)


def test_load_bib_entries_from_disk(tmp_path: Path):
    bib_file = tmp_path / "refs.bib"
    bib_file.write_text(SAMPLE_BIB, encoding="utf-8")
    entries, _ = load_bib_entries(bib_file)
    assert [e.key for e in entries] == ["schrodinger2024nested", "doe2025quoted"]


def test_verify_entry_against_manifest_cases():
    entries, _ = parse_bib(SAMPLE_BIB)
    entry = entries[1]
    digest = compute_entry_hash(entry.raw)

    flat_manifest = {
        entry.key: {"status": "verified", "entry_hash": digest},
        "pending2025": {"status": "pending", "entry_hash": digest},
    }
    nested_manifest = {"entries": flat_manifest}

    ok, reason = verify_entry_against_manifest(entry.key, entry.raw, flat_manifest)
    assert ok is True and reason == "verified"

    ok_nested, _ = verify_entry_against_manifest(entry.key, entry.raw, nested_manifest)
    assert ok_nested is True

    ok_missing, reason_missing = verify_entry_against_manifest("absent2025", entry.raw, flat_manifest)
    assert ok_missing is False and "missing" in reason_missing

    ok_pending, reason_pending = verify_entry_against_manifest("pending2025", entry.raw, flat_manifest)
    assert ok_pending is False and "unverified" in reason_pending

    drifted = entry.raw.replace("2025", "2024")
    ok_drift, reason_drift = verify_entry_against_manifest(entry.key, drifted, flat_manifest)
    assert ok_drift is False and "hash mismatch" in reason_drift


def test_core_layer_has_zero_upward_imports_from_checks_or_commands():
    """AST guard: no module under binder/cli/core/ may import cli.checks or cli.commands."""
    violations: list[str] = []
    for py_file in sorted(CORE_DIR.glob("*.py")):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if any(
                        token in alias.name
                        for token in ("cli.checks", "cli.commands", "binder.cli.checks", "binder.cli.commands")
                    ):
                        violations.append(f"{py_file.name}:{node.lineno}: import {alias.name}")
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                if any(
                    token in mod
                    for token in ("checks", "commands")
                ):
                    violations.append(f"{py_file.name}:{node.lineno}: from {mod} import ...")
    assert violations == [], f"Upward layer imports found in binder/cli/core/: {violations}"


def test_clean_pythonpath_main_import():
    """Verify entry-point import works without PYTHONPATH."""
    clean_env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    main_proc = subprocess.run(
        [sys.executable, "-c", "from binder.cli.main import main; assert callable(main)"],
        cwd=REPO_ROOT,
        env=clean_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert main_proc.returncode == 0, (
        f"from binder.cli.main import main failed without PYTHONPATH:\n"
        f"{main_proc.stdout}\n{main_proc.stderr}"
    )


def test_standalone_cli_and_three_layout_imports():
    """Verify standalone check CLIs and 3-tier imports work across all sys.path layouts."""
    clean_env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}

    for script in (
        "binder/cli/checks/bib_lint.py",
        "binder/cli/checks/footnote_caps.py",
    ):
        proc = subprocess.run(
            [sys.executable, script, "--help"],
            cwd=REPO_ROOT,
            env=clean_env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, (
            f"Standalone CLI failed: {script} --help\n{proc.stdout}\n{proc.stderr}"
        )

    layout_checks = [
        (REPO_ROOT, "binder.cli.checks.bib_lint"),
        (REPO_ROOT / "binder", "cli.checks.bib_lint"),
        (REPO_ROOT / "binder" / "cli", "checks.bib_lint"),
        (REPO_ROOT, "binder.cli.checks.footnote_caps"),
        (REPO_ROOT / "binder", "cli.checks.footnote_caps"),
        (REPO_ROOT / "binder" / "cli", "checks.footnote_caps"),
        (REPO_ROOT, "binder.cli.layout.table_audit"),
        (REPO_ROOT / "binder", "cli.layout.table_audit"),
        (REPO_ROOT / "binder" / "cli", "layout.table_audit"),
        (REPO_ROOT, "binder.cli.commands._pdf_checks"),
        (REPO_ROOT / "binder", "cli.commands._pdf_checks"),
        (REPO_ROOT / "binder" / "cli", "commands._pdf_checks"),
        (REPO_ROOT, "binder.cli.checks.percent_prose"),
        (REPO_ROOT / "binder", "cli.checks.percent_prose"),
        (REPO_ROOT / "binder" / "cli", "checks.percent_prose"),
        (REPO_ROOT, "binder.cli.commands.info"),
        (REPO_ROOT / "binder", "cli.commands.info"),
        (REPO_ROOT / "binder" / "cli", "commands.info"),
    ]
    for path_entry, mod_name in layout_checks:
        env = dict(clean_env)
        env["PYTHONPATH"] = str(path_entry)
        proc = subprocess.run(
            [sys.executable, "-c", f"import {mod_name}"],
            cwd=REPO_ROOT / "binder" / "tests",
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, (
            f"Import failed under PYTHONPATH={path_entry}: import {mod_name}\n"
            f"{proc.stdout}\n{proc.stderr}"
        )
