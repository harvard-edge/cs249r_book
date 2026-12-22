"""Tests for externalized book-owned rule files under books/config/binder/rules/."""

from __future__ import annotations

import json
import re
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from binder.cli.checks import (
    _index_checks,
    mitpress_terms,
    prose_integrity,
    spelling_prose,
    spelling_tikz,
)
from binder.cli.commands import headings
from binder.cli.commands._precommit_runner import SCOPE_SPECS, StagedPartition
from binder.cli.commands.validate import ValidateCommand
from binder.cli.core.project_config import (
    DEFAULT_RULES_DIR,
    DEFAULT_RULE_FILES,
    default_repo_root,
    resolve_rule_path,
)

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


def test_spelling_prose_loads_external_allowlist_and_falls_back_empty(tmp_path: Path) -> None:
    spelling_prose.clear_allowlist_cache()
    terms = spelling_prose.load_ignore_terms(REPO_ROOT)
    assert len(terms) == 197
    for expected in ("vijay", "janapa", "reddi", "covermlsystems", "plantvillage", "farmbeats"):
        assert expected in terms

    assert spelling_prose.load_ignore_terms(tmp_path, allow_repo_fallback=False) == frozenset()

    custom = tmp_path / DEFAULT_RULES_DIR / "spelling_prose_allowlist.txt"
    custom.parent.mkdir(parents=True)
    custom.write_text("# custom\nFooBarTerm  # inline comment\n", encoding="utf-8")
    assert spelling_prose.load_ignore_terms(tmp_path, allow_repo_fallback=False) == frozenset(
        {"foobarterm"}
    )
    spelling_prose.clear_allowlist_cache()


def test_spelling_tikz_loads_external_allowlist_and_falls_back_empty(tmp_path: Path) -> None:
    spelling_tikz.clear_allowlist_cache()
    terms = spelling_tikz.load_ignore_terms(REPO_ROOT)
    assert len(terms) == 83
    for expected in ("scalefac", "tikzset", "mycylinder", "weightgradient", "yshift"):
        assert expected in terms

    assert spelling_tikz.load_ignore_terms(tmp_path, allow_repo_fallback=False) == frozenset()

    custom = tmp_path / DEFAULT_RULES_DIR / "spelling_tikz_allowlist.txt"
    custom.parent.mkdir(parents=True)
    custom.write_text("# custom tikz\nMyCustomNode\n", encoding="utf-8")
    assert spelling_tikz.load_ignore_terms(tmp_path, allow_repo_fallback=False) == frozenset(
        {"mycustomnode"}
    )
    spelling_tikz.clear_allowlist_cache()


def test_mitpress_terms_loads_external_yaml_and_preserves_behavior(tmp_path: Path) -> None:
    assert len(mitpress_terms.SPELLING_TERMS) == 13
    assert mitpress_terms.CASE_TERMS == ["PyTorch", "TensorFlow", "NumPy", "TinyML", "MLflow", "MATLAB"]
    assert len(mitpress_terms._EXEMPT_PATTERNS) == 1

    # End-to-end behavior check (spelling, case, HIPAA exemption)
    hits = mitpress_terms.find_in_text("This tradeoff uses pytorch on a data set.")
    assert [(h.match, h.replacement) for h in hits] == [
        ("tradeoff", "trade-off"),
        ("pytorch", "PyTorch"),
        ("data set", "dataset"),
    ]
    assert mitpress_terms.find_in_text("HIPAA defines a limited data set.") == []

    # Empty fallback when missing and repo fallback disabled
    assert mitpress_terms.load_rules(tmp_path, allow_repo_fallback=False) == ([], [], [], [])


def test_index_and_prose_checks_share_index_allowlist_yaml(tmp_path: Path) -> None:
    assert len(_index_checks.GENERIC_BARE) == 15
    assert len(_index_checks.LOWERCASE_ALLOWLIST) == 26
    assert _index_checks.PARENTHETICAL_ALLOWLIST == {"Precision (Metric)"}
    assert len(prose_integrity._LOWERCASE_OK) == 30

    assert "vLLM" in _index_checks.LOWERCASE_ALLOWLIST
    assert "Algorithm" in _index_checks.GENERIC_BARE
    assert "vllm" in prose_integrity._LOWERCASE_OK
    assert "bfloat16" in prose_integrity._LOWERCASE_OK

    # Sentence-start check uses externalized allowlist
    assert prose_integrity.find_bad_sentence_starts("Done. bfloat16 reduces memory.") == []
    bad = prose_integrity.find_bad_sentence_starts("Done. lowercase starts fail.")
    assert len(bad) == 1 and bad[0].detail == "lowercase"

    # Empty fallbacks when rule file absent and repo fallback disabled
    assert _index_checks.load_allowlists(tmp_path, allow_repo_fallback=False) == (
        set(),
        set(),
        set(),
    )
    assert prose_integrity.load_lowercase_ok(tmp_path, allow_repo_fallback=False) == set()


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
# 3. Dynamic callout classes from custom-numbered-blocks.yml
# ---------------------------------------------------------------------------


def test_callout_classes_loaded_dynamically_from_custom_numbered_blocks(tmp_path: Path) -> None:
    live_cmd = _make_validate_cmd(REPO_ROOT)
    allowed = live_cmd._allowed_callout_classes()

    # Standard Quarto callouts + every historically allowed book callout must be present
    expected_subset = {
        "callout-note",
        "callout-tip",
        "callout-warning",
        "callout-caution",
        "callout-important",
        "callout-chapter-connection",
        "callout-checkpoint",
        "callout-colab",
        "callout-definition",
        "callout-example",
        "callout-learning-objectives",
        "callout-lighthouse",
        "callout-notebook",
        "callout-perspective",
        "callout-principle",
        "callout-research-questions",
        "callout-takeaways",
        "callout-theorem",
        "callout-case-study",
        "callout-war-story",
        # Additional classes declared in custom-numbered-blocks.yml
        "callout-code",
        "callout-quiz-question",
        "callout-resource-slides",
        "callout-resource-videos",
        "callout-resource-exercises",
    }
    assert expected_subset <= allowed

    # Isolated book with its own custom-numbered-blocks.yml picks up custom class dynamically
    custom_cfg = tmp_path / "books" / "config" / "shared" / "base" / "custom-numbered-blocks.yml"
    custom_cfg.parent.mkdir(parents=True)
    custom_cfg.write_text(
        "filter-metadata:\n"
        "  mybook-ext/custom-numbered-blocks:\n"
        "    classes:\n"
        "      callout-lab-guide:\n"
        "        label: Lab Guide\n",
        encoding="utf-8",
    )
    qmd = tmp_path / "books" / "vol1" / "01_intro" / "01_intro.qmd"
    qmd.parent.mkdir(parents=True)
    qmd.write_text(
        "# Intro\n\n"
        '::: {.callout-lab-guide title="Custom callout"}\nBody.\n:::\n\n'
        '::: {.callout-note title="Standard Quarto callout"}\nBody.\n:::\n\n'
        '::: {.callout-nonexistent title="Unknown callout"}\nBody.\n:::\n',
        encoding="utf-8",
    )

    custom_cmd = _make_validate_cmd(tmp_path)
    custom_allowed = custom_cmd._allowed_callout_classes()
    assert "callout-lab-guide" in custom_allowed
    assert "callout-note" in custom_allowed
    assert "callout-war-story" not in custom_allowed

    res = custom_cmd._run_callout_structure(qmd)
    unsupported = [i for i in res.issues if i.code == "unsupported_callout_type"]
    assert len(unsupported) == 1
    assert "callout-nonexistent" in unsupported[0].message


# ---------------------------------------------------------------------------
# 4. StagedPartition & pre-commit escalation on every new rule file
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
