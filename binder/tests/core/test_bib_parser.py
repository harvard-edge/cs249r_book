"""Unit tests for ``binder.cli.core.bib_parser`` and core layer boundaries."""

from __future__ import annotations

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

REPO_ROOT = Path(__file__).resolve().parents[3]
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


def test_standalone_cli_and_canonical_imports(tmp_path: Path):
    """Verify standalone check CLIs and canonical binder.cli.* imports work cleanly."""
    clean_env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}

    for script in (
        "binder/tools/scripts/maintenance/bib_lint.py",
        "binder/cli/main.py",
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

    outside_cwd = Path("/tmp") if Path("/tmp").is_dir() else tmp_path
    tmp_main_proc = subprocess.run(
        [sys.executable, str(REPO_ROOT / "binder" / "cli" / "main.py"), "--help"],
        cwd=outside_cwd,
        env=clean_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert tmp_main_proc.returncode == 0, (
        f"Standalone CLI failed from {outside_cwd}: binder/cli/main.py --help\n"
        f"{tmp_main_proc.stdout}\n{tmp_main_proc.stderr}"
    )

    canonical_modules = (
        "binder.tools.scripts.maintenance.bib_lint",
        "binder.topics.registry",
        "binder.cli.layout.table_audit",
        "binder.topics.pdf.verify",
        "binder.cli.core.cell_runner",
        "binder.cli.commands.info",
    )
    env = dict(clean_env)
    env["PYTHONPATH"] = str(REPO_ROOT)
    for mod_name in canonical_modules:
        proc = subprocess.run(
            [sys.executable, "-c", f"import {mod_name}"],
            cwd=REPO_ROOT / "binder" / "tests",
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, (
            f"Canonical import failed under PYTHONPATH={REPO_ROOT}: import {mod_name}\n"
            f"{proc.stdout}\n{proc.stderr}"
        )


def test_parse_bib_exact_lines_and_entries() -> None:
    text = (
        "% header comment\n"
        "% email note: user@example.org should be treated as preamble text\n"
        "@string{acm = {ACM}}\n"
        "\n"
        "@article{smith2024,\n"
        '  author = {M\\"uller, Anna and Smith, Bob},\n'
        "  title  = {{MLSys} Benchmark {Suite}},\n"
        "  year   = 2024,\n"
        "}\n"
        "\n"
        "% spacer\n"
        "@inproceedings{doe2025,\n"
        '  author    = "Doe, Jane",\n'
        "  booktitle = {Proceedings of MLSys},\n"
        "  year      = {2025},\n"
        "}\n"
    )
    entries, preambles = parse_bib(text)
    assert [e.key for e in entries] == ["smith2024", "doe2025"]
    assert [e.entry_type for e in entries] == ["article", "inproceedings"]
    assert [e.start_line for e in entries] == [5, 12]
    assert entries[0].get("title").value == "{MLSys} Benchmark {Suite}"
    assert entries[0].get("year").quote_style == "raw"
    assert entries[1].get("author").quote_style == '"'
    assert any("@string{acm = {ACM}}" in chunk for chunk in preambles)


def test_parse_bib_unbalanced_braces_reports_exact_line() -> None:
    text = "\n\n@article{broken2025,\n  title = {Unclosed\n"
    with pytest.raises(ValueError, match="line 3"):
        parse_bib(text)
