"""Tests for externalized book-owned rule files under books/config/binder/rules/."""

from __future__ import annotations

import json
import re
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from binder.cli.commands import headings
from binder.cli.commands._precommit_runner import SCOPE_SPECS, StagedPartition
from binder.cli.commands.validate import ValidateCommand
from binder.cli.core.project_config import (
    DEFAULT_RULES_DIR,
    DEFAULT_RULE_FILES,
    default_repo_root,
    resolve_rule_path,
)
from binder.cli.core.rule_files import rule_data, rule_terms
from binder.topics.index import anti_patterns

REPO_ROOT = default_repo_root()
RULES_DIR = REPO_ROOT / DEFAULT_RULES_DIR

ALL_TEN_RULE_FILES = (
    "abbreviations.yaml",
    "bib_terms.yaml",
    "concept_terms.yaml",
    "footnote_caps_allowlist.txt",
    "heading_rules.yaml",
    "index_allowlist.yaml",
    "mitpress_terms.yaml",
    "spelling_prose_allowlist.txt",
    "spelling_tikz_allowlist.txt",
    "unit_token_allowlist.txt",
)

NEW_RULE_FILES = (
    "bib_terms.yaml",
    "index_allowlist.yaml",
    "mitpress_terms.yaml",
    "spelling_prose_allowlist.txt",
    "spelling_tikz_allowlist.txt",
)


def _make_validate_cmd(repo_root: Path, book_dir: Path | None = None) -> ValidateCommand:
    bdir = book_dir if book_dir is not None else repo_root / "books"
    return ValidateCommand(SimpleNamespace(root_dir=repo_root, book_dir=bdir), None)


# ---------------------------------------------------------------------------
# 1. Presence & parsing of all 10 rule files
# ---------------------------------------------------------------------------


def test_all_ten_rule_files_registered_and_present_on_disk() -> None:
    assert tuple(sorted(DEFAULT_RULE_FILES)) == ALL_TEN_RULE_FILES
    on_disk = tuple(sorted(p.name for p in RULES_DIR.iterdir() if p.is_file()))
    assert on_disk == ALL_TEN_RULE_FILES


@pytest.mark.parametrize("filename", ALL_TEN_RULE_FILES)
def test_every_rule_file_parses_cleanly(filename: str) -> None:
    path = resolve_rule_path(REPO_ROOT, filename)
    assert path.is_file()
    raw = path.read_text(encoding="utf-8")
    assert raw.strip(), f"Rule file is empty: {filename}"

    if filename.endswith((".yaml", ".yml")):
        parsed = yaml.safe_load(raw)
        assert isinstance(parsed, dict) and parsed, f"Expected non-empty YAML mapping in {filename}"
    else:
        entries = [
            line.split("#", 1)[0].strip()
            for line in raw.splitlines()
            if line.split("#", 1)[0].strip()
        ]
        assert entries, f"Expected non-empty allowlist entries in {filename}"


# ---------------------------------------------------------------------------
# 2. Owning Binder checks load their externalized rule files (and fall back cleanly)
# ---------------------------------------------------------------------------


def test_headings_loads_external_yaml_and_falls_back_empty_without_inline_book_dict(
    tmp_path: Path,
) -> None:
    # Live checkout rules loaded
    assert "PyTorch" in headings.ACRONYMS
    assert ("MLPerf", "Inference") in headings.COMPOUND_NAMES
    assert "Data" in headings.DAM_AXES
    assert "iron law" in headings.CONCEPT_TERMS_LOWER
    assert "1-bit Adam: Compression-aware optimization" in headings.SKIP_HEADINGS

    # Isolated tmp_path without repo fallback yields clean empty defaults
    empty_rules = headings._load_rules(tmp_path, allow_repo_fallback=False)
    assert empty_rules == (set(), set(), set(), set(), set(), set(), set())

    # Isolated tmp_path WITH repo fallback inherits checkout heading_rules.yaml
    inherited = headings._load_rules(tmp_path, allow_repo_fallback=True)
    assert "PyTorch" in inherited[0]


@pytest.mark.parametrize(
    "filename, count, examples",
    [
        ("spelling_prose_allowlist.txt", 197, {"vijay", "covermlsystems", "farmbeats"}),
        ("spelling_tikz_allowlist.txt", 83, {"scalefac", "tikzset", "yshift"}),
    ],
)
def test_spelling_allowlists(filename: str, count: int, examples: set[str]) -> None:
    terms = rule_terms(filename)
    assert len(terms) == count and examples <= terms


def test_mitpress_terms() -> None:
    rules = rule_data("mitpress_terms.yaml")
    assert len(rules["spelling_terms"]) == 13
    assert rules["case_terms"] == ["PyTorch", "TensorFlow", "NumPy", "TinyML", "MLflow", "MATLAB"]
    assert len(rules["exempt_patterns"]) == 1


def test_index_and_prose_checks_share_index_allowlist_yaml() -> None:
    assert len(anti_patterns.allowed("index_generic_bare")) == 15
    assert len(anti_patterns.allowed("index_lowercase_ok")) == 26
    assert anti_patterns.allowed("index_parenthetical_ok") == {"Precision (Metric)"}

    lowercase_ok = rule_data("index_allowlist.yaml")["prose_lowercase_ok"]
    assert len(lowercase_ok) == 30
    assert {"vllm", "bfloat16"} <= set(lowercase_ok)


def test_bib_terms_loaded_from_external_yaml_and_used_in_key_content(tmp_path: Path) -> None:
    corp, std = ValidateCommand._load_bib_terms(REPO_ROOT)
    assert len(corp) == 88
    assert len(std) == 19
    assert "google" in corp
    assert "isoiec" in std
    assert "itut" in std

    assert ValidateCommand._load_bib_terms(tmp_path, allow_repo_fallback=False) == (
        frozenset(),
        frozenset(),
    )

    # Custom bib_terms.yaml overrides tokens for an isolated ValidateCommand
    custom_bib_terms = tmp_path / DEFAULT_RULES_DIR / "bib_terms.yaml"
    custom_bib_terms.parent.mkdir(parents=True)
    custom_bib_terms.write_text(
        "corporate_author_tokens:\n  - acme\nstandards_key_prefixes:\n  - xspec\n",
        encoding="utf-8",
    )
    bib_file = tmp_path / "bibs" / "references.bib"
    bib_file.parent.mkdir(parents=True)
    bib_file.write_text(
        "@misc{project2024report,\n"
        "  author = {Acme},\n"
        "  year = {2024},\n"
        "  title = {Report},\n"
        "}\n"
        "@misc{xspec90012024std,\n"
        "  author = {Jane Doe},\n"
        "  year = {2024},\n"
        "  title = {Standard},\n"
        "}\n",
        encoding="utf-8",
    )
    cmd = _make_validate_cmd(tmp_path)
    res = cmd._run_bib_key_content(bib_file)
    assert res.issues == []


# ---------------------------------------------------------------------------
# 3. StagedPartition & pre-commit escalation on every new rule file
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("filename", "expected_flag"),
    [
        ("mitpress_terms.yaml", "mitpress_terms_rule_changed"),
        ("index_allowlist.yaml", "index_allowlist_changed"),
        ("spelling_prose_allowlist.txt", "spelling_prose_allowlist_changed"),
        ("spelling_tikz_allowlist.txt", "spelling_tikz_allowlist_changed"),
        ("bib_terms.yaml", "bib_terms_rule_changed"),
    ],
)
def test_staged_partition_escalates_on_each_new_rule_file(
    tmp_path: Path, filename: str, expected_flag: str
) -> None:
    books = tmp_path / "books"
    rule_file = books / "config" / "binder" / "rules" / filename
    rule_file.parent.mkdir(parents=True)
    rule_file.write_text("# rule\n", encoding="utf-8")

    part = StagedPartition.from_inputs(tmp_path, books, [rule_file])
    assert part.rules_changed is True
    assert getattr(part, expected_flag) is True


def test_staged_partition_failsafe_escalates_unknown_rule_file_to_full_corpus(
    tmp_path: Path,
) -> None:
    books = tmp_path / "books"
    unknown_rule = books / "config" / "binder" / "rules" / "future_custom_rule.yaml"
    unknown_rule.parent.mkdir(parents=True)
    unknown_rule.write_text("terms: []\n", encoding="utf-8")

    part = StagedPartition.from_inputs(tmp_path, books, [unknown_rule])
    assert part.rules_changed is True
    assert part.full_corpus is True


def test_precommit_runner_escalates_mitpress_and_index_allowlist_end_to_end(
    tmp_path: Path, capsys
) -> None:
    books = tmp_path / "books"
    rules_dir = books / "config" / "binder" / "rules"
    rules_dir.mkdir(parents=True)
    ch = books / "vol1" / "01_intro" / "01_intro.qmd"
    ch.parent.mkdir(parents=True)
    ch.write_text(
        "# Introduction\n\n"
        "A tradeoff appears here. lowercase starts fail.\\index{Algorithm}\n",
        encoding="utf-8",
    )

    mitpress_rule = rules_dir / "mitpress_terms.yaml"
    index_rule = rules_dir / "index_allowlist.yaml"
    mitpress_rule.write_text("# rule\n", encoding="utf-8")
    index_rule.write_text("# rule\n", encoding="utf-8")

    # Staging ONLY mitpress_terms.yaml runs prose:spelling-dict across corpus
    cmd = _make_validate_cmd(tmp_path)
    ok_mp = cmd.run(["pre-commit", "--group", "prose", str(mitpress_rule), "--json"])
    summary_mp = json.loads(capsys.readouterr().out)
    assert ok_mp is False
    by_name_mp = {r["name"]: r for r in summary_mp["runs"]}
    assert "spelling-dict" in by_name_mp
    assert by_name_mp["spelling-dict"]["files_checked"] == 1
    assert len(by_name_mp["spelling-dict"]["issues"]) >= 1

    # Staging ONLY index_allowlist.yaml runs BOTH prose:sentence-start and index:anti-patterns
    ok_idx = cmd.run(
        ["pre-commit", "--group", "prose", "--group", "index", str(index_rule), "--json"]
    )
    summary_idx = json.loads(capsys.readouterr().out)
    assert ok_idx is False
    by_name_idx = {r["name"]: r for r in summary_idx["runs"]}
    assert "sentence-start" in by_name_idx
    assert by_name_idx["sentence-start"]["files_checked"] == 1
    assert "index-anti-patterns" in by_name_idx
    assert by_name_idx["index-anti-patterns"]["files_checked"] == 1


def test_precommit_config_matches_all_new_rules_and_bib_terms_triggers_bib_hook() -> None:
    cfg = yaml.safe_load((REPO_ROOT / ".pre-commit-config.yaml").read_text(encoding="utf-8"))
    hooks_by_id = {
        hook["id"]: hook
        for repo in cfg["repos"]
        for hook in repo["hooks"]
    }

    chk_re = re.compile(hooks_by_id["book-check-all"]["files"])
    for fname in ALL_TEN_RULE_FILES:
        rel = f"books/config/binder/rules/{fname}"
        assert chk_re.search(rel), f"book-check-all missed {rel}"
    assert chk_re.search("books/config/shared/base/custom-numbered-blocks.yml"), (
        "book-check-all missed books/config/shared/base/custom-numbered-blocks.yml"
    )

    bib_re = re.compile(hooks_by_id["book-check-bib"]["files"])
    assert bib_re.search("books/config/binder/rules/bib_terms.yaml")


def test_custom_numbered_blocks_escalates_callout_scopes_end_to_end(
    tmp_path: Path, capsys
) -> None:
    books = tmp_path / "books"
    custom_cfg = books / "config" / "shared" / "base" / "custom-numbered-blocks.yml"
    custom_cfg.parent.mkdir(parents=True)
    custom_cfg.write_text(
        "filter-metadata:\n"
        "  mybook-ext/custom-numbered-blocks:\n"
        "    classes:\n"
        "      callout-principle:\n"
        "        prefix: pri\n"
        "        label: Principle\n",
        encoding="utf-8",
    )

    part = StagedPartition.from_inputs(tmp_path, books, [custom_cfg])
    assert part.custom_numbered_blocks_changed is True
    assert part.full_corpus is False
    assert SCOPE_SPECS[("markup", "callouts")].escalate_on == "custom_numbered_blocks_changed"
    assert SCOPE_SPECS[("refs", "callout-ref-form")].escalate_on == "custom_numbered_blocks_changed"

    ch = books / "vol1" / "01_intro" / "01_intro.qmd"
    ch.parent.mkdir(parents=True)
    ch.write_text(
        "# Introduction\n\n"
        '::: {.callout-removed-class title="Stale callout"}\nBody.\n:::\n\n'
        "See principle @pri-iron-law for details.\n",
        encoding="utf-8",
    )

    cmd = _make_validate_cmd(tmp_path)
    ok = cmd.run(
        ["pre-commit", "--group", "markup", "--group", "refs", str(custom_cfg), "--json"]
    )
    summary = json.loads(capsys.readouterr().out)
    assert ok is False
    by_name = {r["name"]: r for r in summary["runs"]}
    assert set(by_name) == {"callouts", "callout-ref-form"}
    assert by_name["callouts"]["files_checked"] == 1
    assert any(i["code"] == "unsupported_callout_type" for i in by_name["callouts"]["issues"])
    assert by_name["callout-ref-form"]["files_checked"] == 1
    assert len(by_name["callout-ref-form"]["issues"]) == 1
