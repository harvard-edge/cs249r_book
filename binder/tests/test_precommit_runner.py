"""Comprehensive tests for single-process batched pre-commit runner, formatters, and taxonomy fast path."""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
for extra in (ROOT / "binder", ROOT / "binder" / "cli"):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

from binder.cli.checks.external_images import ImageDownloader
from binder.cli.commands import _index_checks, _registry_checks
from binder.cli.commands._precommit_runner import (
    Locality,
    PreCommitRunner,
    SCOPE_SPECS,
    StagedPartition,
    _volume_of,
    ordered_consolidated_specs,
    validate_scope_specs,
)
from binder.cli.commands.formatting import FormatCommand
from binder.cli.commands.validate import Scope, ValidateCommand
from taxonomy.src.book import commands as taxonomy_commands


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_validate_cmd(repo_root: Path, book_dir: Path | None = None) -> ValidateCommand:
    bdir = book_dir if book_dir is not None else repo_root / "books"
    return ValidateCommand(SimpleNamespace(root_dir=repo_root, book_dir=bdir), None)


def _run_precommit_json(
    repo_root: Path,
    capsys,
    *args: str,
    book_dir: Path | None = None,
) -> tuple[bool, dict]:
    cmd = _make_validate_cmd(repo_root, book_dir=book_dir)
    ok = cmd.run(["pre-commit", *args, "--json"])
    out = capsys.readouterr().out
    return ok, json.loads(out)


def _run_by_name(summary: dict) -> dict[str, dict]:
    return {r["name"]: r for r in summary["runs"]}


# ---------------------------------------------------------------------------
# 1. SCOPE_SPECS coverage & .pre-commit-config.yaml contract
# ---------------------------------------------------------------------------


def test_scope_specs_covers_every_default_scope_and_optin_precommit_scopes() -> None:
    validate_scope_specs(ValidateCommand.GROUPS)

    live_defaults = {
        (g, sc.name)
        for g, scopes in ValidateCommand.GROUPS.items()
        for sc in scopes
        if sc.default
    }
    opt_in_precommit = {
        ("figures", "print-scale"),
        ("figures", "explore-bindings"),
    }
    assert set(SCOPE_SPECS) == live_defaults | opt_in_precommit
    assert ("cli", "boundary") in SCOPE_SPECS
    assert SCOPE_SPECS[("cli", "boundary")].locality is Locality.SPECIALIZED_HOOK
    for key in opt_in_precommit:
        assert SCOPE_SPECS[key].opt_in_precommit is True

    non_specialized = {
        key
        for key, spec in SCOPE_SPECS.items()
        if spec.locality is not Locality.SPECIALIZED_HOOK
    }
    ordered = ordered_consolidated_specs(ValidateCommand.GROUPS)
    assert {(spec.group, spec.scope) for spec in ordered} == non_specialized
    assert len(ordered) == len(non_specialized)
    assert all(spec.locality is not Locality.SPECIALIZED_HOOK for spec in ordered)


def test_validate_scope_specs_rejects_unregistered_default_scope() -> None:
    augmented = {g: list(scopes) for g, scopes in ValidateCommand.GROUPS.items()}
    augmented["prose"].append(Scope("unregistered-default-check", "_run_noop", default=True))
    with pytest.raises(RuntimeError, match="unregistered-default-check"):
        validate_scope_specs(augmented)


def test_precommit_config_consolidated_hooks_and_wave_a_paths() -> None:
    cfg = yaml.safe_load((ROOT / ".pre-commit-config.yaml").read_text(encoding="utf-8"))
    hooks_by_id = {}
    for repo in cfg["repos"]:
        for hook in repo["hooks"]:
            hooks_by_id.setdefault(hook["id"], hook)

    # Consolidated format hook replaces 6 individual book-format-* hooks
    assert "book-format-all" in hooks_by_id
    fmt = hooks_by_id["book-format-all"]
    assert fmt["entry"] == "./binder/binder format pre-commit"
    assert fmt["pass_filenames"] is True
    assert not fmt.get("require_serial", False)
    for retired_fmt in (
        "book-format-python",
        "book-format-blanks",
        "book-format-lists",
        "book-format-percent-tables",
        "book-format-mitpress-terms",
        "book-format-tables-prettify",
    ):
        assert retired_fmt not in hooks_by_id

    # Consolidated check hook replaces absorbed book-check-* hooks
    assert "book-check-all" in hooks_by_id
    chk = hooks_by_id["book-check-all"]
    assert chk["entry"] == "./binder/binder check pre-commit"
    assert chk["pass_filenames"] is True
    assert chk["require_serial"] is True
    chk_re = re.compile(chk["files"])
    for sample in (
        "books/vol1/01_introduction/01_introduction.qmd",
        "books/vol1/01_introduction/01_introduction_concepts.yml",
        "books/vol1/01_introduction/data/metrics.csv",
        "books/datapackage.json",
        "books/config/binder/binder.yaml",
        "books/config/binder/rules/abbreviations.yaml",
        "books/config/binder/rules/concept_terms.yaml",
        "books/config/binder/rules/heading_rules.yaml",
        "books/config/binder/rules/footnote_caps_allowlist.txt",
        "books/config/binder/rules/unit_token_allowlist.txt",
        "books/config/binder/baselines/captions_baseline.json",
        "books/config/binder/baselines/notation_strict_baseline.json",
        "books/config/binder/baselines/accepted_fps.json",
        "books/config/binder/baselines/registry_migration_manifest.json",
        "books/vol2/15_sustainable_ai/data/epoch_sustainability_manifest.json",
        "books/_extensions/mlsysbook-ext/figure-explore/figure-registry.json",
        "binder/cli/checks/currency_style.py",
        "binder/cli/checks/figure_data_provenance.py",
        "binder/tools/scripts/compile_figure_explore.py",
    ):
        assert chk_re.search(sample), f"book-check-all files regex missed {sample}"
    # Raster & SVG images stay out of book-check-all so --all-files stays in 1 xargs batch
    for img_sample in (
        "books/vol1/01_introduction/images/diagram.svg",
        "books/vol1/01_introduction/images/photo.png",
        "books/vol1/01_introduction/images/photo.jpg",
    ):
        assert not chk_re.search(img_sample), f"book-check-all should not match image {img_sample}"

    # Dedicated book-check-images hook handles formats + svg-xml
    assert "book-check-images" in hooks_by_id
    img_hook = hooks_by_id["book-check-images"]
    assert img_hook["entry"] == "./binder/binder check images --scope formats --scope svg-xml"
    assert img_hook["pass_filenames"] is False
    img_re = re.compile(img_hook["files"])
    for img_sample in (
        "books/vol1/01_introduction/images/diagram.svg",
        "books/vol1/01_introduction/images/photo.png",
        "books/vol1/01_introduction/images/photo.jpg",
        "books/vol1/01_introduction/images/photo.webp",
    ):
        assert img_re.search(img_sample), f"book-check-images missed {img_sample}"

    # Bib baselines trigger book-check-bib
    bib_re = re.compile(hooks_by_id["book-check-bib"]["files"])
    assert bib_re.search("books/config/binder/baselines/bib_lint_baseline.json")
    assert bib_re.search("books/config/binder/baselines/bib_lint_style_baseline.json")

    # No retired hook names left in .pre-commit-config.yaml comments
    raw_cfg_text = (ROOT / ".pre-commit-config.yaml").read_text(encoding="utf-8")
    assert "book-check-refs" not in raw_cfg_text
    assert "book-check-sources" not in raw_cfg_text

    # Taxonomy hook updated for --files fast path
    tax = hooks_by_id["taxonomy-check"]
    assert tax["entry"] == "./binder/binder concepts check --files"
    assert tax["pass_filenames"] is True
    assert tax["require_serial"] is True

    # Registry gates narrowed off normal chapter QMDs while keeping appendices/mlsysim/labs/CSVs
    reg = hooks_by_id["mlsysim-check-registry-gates"]
    reg_re = re.compile(reg["files"])
    assert not reg_re.search("books/vol1/01_introduction/01_introduction.qmd")
    assert reg_re.search("books/vol1/backmatter/appendix_assumptions.qmd")
    assert reg_re.search("mlsysim/mlsysim/core/defaults.py")
    assert reg_re.search("labs/example.py")
    assert reg_re.search("books/vol1/01_introduction/data/series.csv")
    assert reg_re.search("books/datapackage.json")

    # 9 specialized hooks remain distinct
    for keep_id in (
        "bib-apply-mechanical",
        "book-check-bib",
        "book-check-bib-verify",
        "book-check-case-studies",
        "book-check-cli-contract",
        "book-check-images",
        "book-check-figure-print-scale-all",
        "book-check-units-physics",
        "book-check-epub",
    ):
        assert keep_id in hooks_by_id


def test_book_check_all_matched_files_fit_single_xargs_batch() -> None:
    cfg = yaml.safe_load((ROOT / ".pre-commit-config.yaml").read_text(encoding="utf-8"))
    chk = next(
        h
        for repo in cfg["repos"]
        for h in repo["hooks"]
        if h["id"] == "book-check-all"
    )
    chk_re = re.compile(chk["files"])
    tracked = subprocess.run(
        ["git", "ls-files"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.splitlines()
    matched = [f for f in tracked if chk_re.search(f)]
    arg_bytes = sum(len(f.encode("utf-8")) + 1 for f in matched)
    # pre_commit.xargs caps POSIX argument length at 131,072 bytes (2**17)
    assert arg_bytes < 131_072, (
        f"book-check-all matches {len(matched)} files ({arg_bytes} bytes >= 131,072 xargs cap)"
    )


# ---------------------------------------------------------------------------
# 2. StagedPartition partitioning & escalation rules
# ---------------------------------------------------------------------------


def test_staged_partition_distinguishes_chapter_entry_and_volume_buckets(tmp_path: Path) -> None:
    books = tmp_path / "books"
    entry_qmd = books / "index-vol1.qmd"
    vol1_ch = books / "vol1" / "01_intro" / "01_intro.qmd"
    vol4_ch = books / "vol4" / "01_case" / "01_case.qmd"
    vol1_not = books / "vol1" / "frontmatter" / "notation.qmd"
    for p in (entry_qmd, vol1_ch, vol4_ch, vol1_not):
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("# Heading\n", encoding="utf-8")

    part = StagedPartition.from_inputs(tmp_path, books, [entry_qmd, vol1_ch, vol4_ch, vol1_not])
    assert part.full_corpus is False
    assert entry_qmd.resolve() in part.raw_book_qmds
    assert entry_qmd.resolve() not in part.chapter_qmds
    assert vol1_ch.resolve() in part.chapter_qmds
    assert vol1_ch.resolve() in part.vol12_qmds
    assert vol4_ch.resolve() in part.vol4_qmds
    assert vol4_ch.resolve() not in part.vol12_qmds
    assert part.notation_qmds == (vol1_not.resolve(),)
    assert part.notation_qmd_volumes == ("vol1",)
    assert part.touched_volumes == ("vol1", "vol4")


def test_staged_partition_wave_a_escalations(tmp_path: Path) -> None:
    books = tmp_path / "books"
    captions = books / "config" / "binder" / "baselines" / "captions_baseline.json"
    epoch = books / "vol2" / "15_sustainable_ai" / "data" / "epoch_sustainability_manifest.json"
    not_base = books / "config" / "binder" / "baselines" / "notation_strict_baseline.json"
    explore_reg = books / "_extensions" / "mlsysbook-ext" / "figure-explore" / "figure-registry.json"
    currency_py = tmp_path / "binder" / "cli" / "checks" / "currency_style.py"
    for p in (captions, epoch, not_base, explore_reg, currency_py):
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("{}", encoding="utf-8")

    p_cap = StagedPartition.from_inputs(tmp_path, books, [captions])
    assert p_cap.captions_baseline_changed is True
    assert p_cap.book_jsons == ()

    p_ep = StagedPartition.from_inputs(tmp_path, books, [epoch])
    assert p_ep.datapackage_or_manifest is True
    assert p_ep.book_jsons == ()

    p_not = StagedPartition.from_inputs(tmp_path, books, [not_base])
    assert p_not.notation_baseline_changed is True

    p_exp = StagedPartition.from_inputs(tmp_path, books, [explore_reg])
    assert p_exp.explore_runtime_changed is True

    p_cur = StagedPartition.from_inputs(tmp_path, books, [currency_py])
    assert p_cur.currency_checker_changed is True


# ---------------------------------------------------------------------------
# 3. CorpusCache single-read behavior & lazy skip on non-QMD edits
# ---------------------------------------------------------------------------


def test_corpus_cache_reads_each_qmd_at_most_once_across_groups(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    books = tmp_path / "books"
    ch1 = books / "vol1" / "01_intro" / "01_intro.qmd"
    ch2 = books / "vol1" / "02_sys" / "02_sys.qmd"
    for p, title in ((ch1, "Introduction"), (ch2, "Systems")):
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(f"# {title}\n\nClean prose without issues.\n", encoding="utf-8")

    read_counts: dict[Path, int] = {}
    orig_read_text = Path.read_text

    def counting_read_text(self: Path, *args, **kwargs):
        resolved = self.resolve()
        if resolved in (ch1.resolve(), ch2.resolve()):
            read_counts[resolved] = read_counts.get(resolved, 0) + 1
        return orig_read_text(self, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", counting_read_text)
    ok, summary = _run_precommit_json(
        tmp_path,
        capsys,
        "--group", "headers",
        "--group", "labels",
        "--group", "punctuation",
        "--group", "index",
        str(ch1),
    )
    assert ok is True
    # ch1 was read once and served from CorpusCache/text_by_path across headers, labels,
    # punctuation, and index; ch2 was read once for corpus/volume checks.
    assert read_counts.get(ch1.resolve(), 0) == 1
    assert read_counts.get(ch2.resolve(), 0) == 1
    assert len(summary["runs"]) > 5


def test_non_qmd_svg_edit_skips_qmd_scopes_lazily(tmp_path: Path, capsys) -> None:
    books = tmp_path / "books"
    qmd = books / "vol1" / "01_intro" / "01_intro.qmd"
    qmd.parent.mkdir(parents=True)
    # Intentionally contains a contraction; must NOT be scanned when only an SVG is staged.
    qmd.write_text("# Intro\n\nThis can't run when only an SVG changes.\n", encoding="utf-8")

    svg = books / "vol1" / "01_intro" / "images" / "fig.svg"
    svg.parent.mkdir(parents=True)
    svg.write_text('<svg xmlns="http://www.w3.org/2000/svg"><text>OK</text></svg>\n', encoding="utf-8")

    ok, summary = _run_precommit_json(tmp_path, capsys, str(svg))
    assert ok is True
    names = {r["name"] for r in summary["runs"]}
    assert "currency" in names
    assert "svg-xml" not in names  # specialized in book-check-images
    assert "contractions" not in names
    assert "duplicate-labels" not in names


# ---------------------------------------------------------------------------
# 4. Single-process batched format pre-commit pipeline
# ---------------------------------------------------------------------------


def test_format_pre_commit_six_stages_single_write_and_fixed_point(tmp_path: Path) -> None:
    qmd = tmp_path / "books" / "vol1" / "01_intro" / "01_intro.qmd"
    qmd.parent.mkdir(parents=True)
    dirty = (
        "# Introduction\n\n\n\n"
        "A tradeoff is unavoidable:\n"
        "- First item\n\n"
        "- Second item\n\n"
        "| Metric | Gain |\n"
        "|---|---|\n"
        "| Latency | 50 percent |\n\n"
        "```{python}\n"
        "#| echo: false\n"
        "x=1+2\n"
        "```\n"
    )
    qmd.write_text(dirty, encoding="utf-8")

    fmt = FormatCommand(SimpleNamespace(book_dir=tmp_path / "books"), None)

    # Check mode reports modifications needed without writing
    assert fmt.run(["pre-commit", str(qmd), "--check"]) is False
    assert qmd.read_text(encoding="utf-8") == dirty

    # Apply mode returns False (pre-commit mutator exit 1) and fixes all 6 stages
    assert fmt.run(["pre-commit", str(qmd)]) is False
    fixed = qmd.read_text(encoding="utf-8")
    assert "\n\n\n" not in fixed
    assert "trade-off" in fixed
    assert "unavoidable:\n\n- First item\n- Second item" in fixed
    assert "50%" in fixed
    assert "x = 1 + 2" in fixed

    # Second run is a clean fixed point (returns True / exit 0)
    assert fmt.run(["pre-commit", str(qmd)]) is True
    assert qmd.read_text(encoding="utf-8") == fixed


def test_format_pre_commit_skips_mitpress_terms_on_glossary(tmp_path: Path) -> None:
    gloss = tmp_path / "books" / "vol1" / "glossary" / "glossary.qmd"
    gloss.parent.mkdir(parents=True)
    gloss.write_text("# Glossary\n\n\n\nA tradeoff entry.\n", encoding="utf-8")

    fmt = FormatCommand(SimpleNamespace(book_dir=tmp_path / "books"), None)
    assert fmt.run(["pre-commit", str(gloss)]) is False
    after = gloss.read_text(encoding="utf-8")
    assert "\n\n\n" not in after
    assert "tradeoff" in after  # glossary skips mitpress-terms


# ---------------------------------------------------------------------------
# 5. Taxonomy .qmd-only fast path & escalation
# ---------------------------------------------------------------------------


def _build_mini_taxonomy_chapter(tmp_path: Path) -> tuple[Path, Path, Path]:
    ch_dir = tmp_path / "books" / "vol1" / "01_intro"
    ch_dir.mkdir(parents=True)
    qmd = ch_dir / "01_intro.qmd"
    qmd.write_text(
        "# Introduction\n\n"
        "## Overview {#sec-intro-overview}\n\n"
        "Machine learning systems balance latency, throughput, and memory bandwidth carefully.\n\n"
        "## Trade-offs {#sec-intro-tradeoffs}\n\n"
        "Hardware utilization depends on arithmetic intensity and memory hierarchy design.\n",
        encoding="utf-8",
    )
    concept_yml = ch_dir / "01_intro_concepts.yml"
    concept_yml.write_text(
        yaml.safe_dump(
            {
                "concept_map": {
                    "schema_version": 2,
                    "source": "01_intro.qmd",
                    "primary_concepts": ["Arithmetic intensity"],
                    "secondary_concepts": [],
                    "claims": {"Arithmetic intensity": "Arithmetic intensity governs compute vs memory bottlenecks."},
                    "learner_graph": {
                        "schema_version": 1,
                        "concepts": [
                            {
                                "id": "vol1.arithmetic-intensity",
                                "label": "Arithmetic intensity",
                                "teaches": "Arithmetic intensity",
                                "summary": "Ratio of operations to bytes moved.",
                                "section": "sec-intro-tradeoffs",
                            }
                        ],
                        "relationships": [
                            {
                                "id": "vol1.rel-1",
                                "source": "vol1.arithmetic-intensity",
                                "target": "vol1.arithmetic-intensity",
                                "predicate": "depends on",
                                "explanation": "Hardware utilization links to arithmetic intensity.",
                                "conditions": "Memory-bound regimes.",
                                "status": "draft",
                                "evidence": {
                                    "section": "sec-intro-tradeoffs",
                                    "quote": "Hardware utilization depends on arithmetic intensity and memory hierarchy design.",
                                },
                            }
                        ],
                        "field_example": {
                            "question": "What governs hardware utilization?",
                            "links": [
                                {
                                    "relationship": "rel.example",
                                    "context": "Roofline context",
                                    "section": "sec-intro-overview",
                                    "quote": "Machine learning systems balance latency, throughput, and memory bandwidth carefully.",
                                }
                            ],
                        },
                    },
                }
            }
        ),
        encoding="utf-8",
    )
    ledger = tmp_path / "taxonomy" / "coverage-ledger.yml"
    ledger.parent.mkdir(parents=True)
    ledger.write_text(
        yaml.safe_dump(
            {
                "schema_version": 1,
                "decisions": [
                    {
                        "inventory_id": "vol1/01_intro:deadbeef",
                        "chapter": "vol1/01_intro",
                        "label": "Arithmetic intensity",
                        "role": "primary",
                        "evidence": [
                            {
                                "section": "sec-intro-overview",
                                "quote": "Machine learning systems balance latency, throughput, and memory bandwidth carefully.",
                            }
                        ],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    return qmd, concept_yml, ledger


def test_taxonomy_fast_path_checks_anchors_learner_graph_field_example_and_ledger(
    tmp_path: Path, capsys
) -> None:
    qmd, _, _ = _build_mini_taxonomy_chapter(tmp_path)
    rel = "books/vol1/01_intro/01_intro.qmd"

    # Clean chapter passes via fast path without needing taxonomy/taxonomy.yml
    assert taxonomy_commands.run(tmp_path, ["check", "--files", rel]) is True
    assert "fast check valid" in capsys.readouterr().out

    base_text = qmd.read_text(encoding="utf-8")

    # 1. Duplicate section anchor caught
    qmd.write_text(base_text + "\n## Again {#sec-intro-overview}\n", encoding="utf-8")
    assert taxonomy_commands.run(tmp_path, ["check", "--files", rel]) is False
    assert "Duplicate section anchor" in capsys.readouterr().out

    # 2. Missing learner_graph concept section caught
    qmd.write_text(base_text.replace("{#sec-intro-tradeoffs}", "{#sec-renamed}"), encoding="utf-8")
    assert taxonomy_commands.run(tmp_path, ["check", "--files", rel]) is False
    assert "missing section sec-intro-tradeoffs" in capsys.readouterr().out

    # 3. Broken learner_graph relationship quote caught
    qmd.write_text(base_text.replace("memory hierarchy design", "cache coherence"), encoding="utf-8")
    assert taxonomy_commands.run(tmp_path, ["check", "--files", rel]) is False
    assert "evidence quote changed or is absent" in capsys.readouterr().out

    # 4. Broken field_example quote caught
    qmd.write_text(base_text.replace("memory bandwidth carefully", "storage capacity"), encoding="utf-8")
    assert taxonomy_commands.run(tmp_path, ["check", "--files", rel]) is False
    out = capsys.readouterr().out
    assert "needs a supporting quote" in out

    # 5. Broken coverage-ledger.yml quote caught (when field_example matches a different quote)
    qmd.write_text(
        base_text.replace(
            "Machine learning systems balance latency, throughput, and memory bandwidth carefully.",
            "Different sentence entirely.",
        ),
        encoding="utf-8",
    )
    # Remove field_example to isolate coverage-ledger check
    concept_yml = qmd.parent / "01_intro_concepts.yml"
    raw = yaml.safe_load(concept_yml.read_text(encoding="utf-8"))
    raw["concept_map"]["learner_graph"].pop("field_example")
    concept_yml.write_text(yaml.safe_dump(raw), encoding="utf-8")
    assert taxonomy_commands.run(tmp_path, ["check", "--files", rel]) is False
    assert "broken references in coverage-ledger.yml" in capsys.readouterr().out


def test_taxonomy_escalates_to_full_check_when_yaml_changes(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    qmd, concept_yml, _ = _build_mini_taxonomy_chapter(tmp_path)
    full_called = False

    import taxonomy.src.book.concept_graph as cg_mod

    orig_load_graph = cg_mod.load_graph

    def spy_load_graph(*args, **kwargs):
        nonlocal full_called
        full_called = True
        return orig_load_graph(*args, **kwargs)

    monkeypatch.setattr(cg_mod, "load_graph", spy_load_graph)
    taxonomy_commands.run(
        tmp_path,
        [
            "check",
            "--files",
            "books/vol1/01_intro/01_intro.qmd",
            "books/vol1/01_intro/01_intro_concepts.yml",
        ],
    )
    capsys.readouterr()
    assert full_called is True


def test_taxonomy_vocabulary_dir_has_zero_modifications() -> None:
    proc = subprocess.run(
        ["git", "diff", "--name-only", "HEAD", "--", "taxonomy/src/vocabulary/"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    assert proc.stdout.strip() == ""


# ---------------------------------------------------------------------------
# 6. Fault-injection tests across FILE_LOCAL, VOLUME_LOCAL, and CORPUS_GLOBAL
# ---------------------------------------------------------------------------


def test_fault_injection_prose_contractions_and_abbreviation_vol12_parity(
    tmp_path: Path, capsys
) -> None:
    books = tmp_path / "books"
    vol1_ch = books / "vol1" / "01_intro" / "01_intro.qmd"
    vol4_ch = books / "vol4" / "01_case" / "01_case.qmd"
    for p in (vol1_ch, vol4_ch):
        p.parent.mkdir(parents=True, exist_ok=True)

    # Contraction + bare ETL in vol1
    vol1_ch.write_text("# Introduction\n\nThis system can't skip ETL pipelines.\n", encoding="utf-8")
    ok, summary = _run_precommit_json(tmp_path, capsys, "--group", "prose", str(vol1_ch))
    assert ok is False
    by_name = _run_by_name(summary)
    assert by_name["contractions"]["files_checked"] == 1
    assert any(i["code"] == "contractions" for i in by_name["contractions"]["issues"])
    assert by_name["abbreviation-first-use"]["files_checked"] == 1
    assert any(
        i["code"] == "abbreviation-first-use"
        for i in by_name["abbreviation-first-use"]["issues"]
    )

    # Bare ETL in vol4 must preserve scope="both" parity (files_checked == 0)
    vol4_ch.write_text("# Case Study\n\nBare ETL appears here.\n", encoding="utf-8")
    _, summary4 = _run_precommit_json(tmp_path, capsys, "--group", "prose", str(vol4_ch))
    by_name4 = _run_by_name(summary4)
    assert by_name4["abbreviation-first-use"]["files_checked"] == 0
    assert by_name4["abbreviation-first-use"]["issues"] == []


def test_fault_injection_refs_math_code_figures(tmp_path: Path, capsys) -> None:
    books = tmp_path / "books"
    ch = books / "vol1" / "01_intro" / "01_intro.qmd"
    ch.parent.mkdir(parents=True)
    ch.write_text(
        "# Introduction\n\n"
        "See Section 99 and Chapter 99 for background.\n\n"
        "```{=latex}\n"
        "[@foo2024]\n"
        "```\n\n"
        "Broken math $x + 1 without closing dollar.\n\n"
        "![Missing image](images/missing_asset.png){#fig-miss}\n\n"
        "```{python}\n"
        "y = 1 / 0\n"
        "```\n",
        encoding="utf-8",
    )

    ok, summary = _run_precommit_json(
        tmp_path,
        capsys,
        "--group", "refs",
        "--group", "math",
        "--group", "code",
        "--group", "figures",
        str(ch),
    )
    assert ok is False
    by_name = _run_by_name(summary)
    assert by_name["refs"]["passed"] is False
    assert by_name["unlinked-prose-refs"]["passed"] is False
    assert by_name["latex-balance"]["passed"] is False
    assert by_name["python-echo"]["passed"] is False
    assert by_name["exec"]["passed"] is False
    assert by_name["images"]["passed"] is False


def test_fault_injection_pdf_entry_numbering_unfiltered_raw_qmds(tmp_path: Path, capsys) -> None:
    books = tmp_path / "books"
    entry = books / "index-vol1.qmd"
    entry.parent.mkdir(parents=True)
    entry.write_text("---\ntitle: Volume I\nnumber-sections: false\n---\n\nLanding.\n", encoding="utf-8")

    ok, summary = _run_precommit_json(tmp_path, capsys, "--group", "structure", str(entry))
    assert ok is False
    by_name = _run_by_name(summary)
    res = by_name["pdf-entry-numbering"]
    assert res["files_checked"] == 1
    assert any(i["code"] == "pdf_entry_number_sections_off" for i in res["issues"])


def test_fault_injection_corpus_global_labels_duplicates(tmp_path: Path, capsys) -> None:
    books = tmp_path / "books"
    ch1 = books / "vol1" / "01_intro" / "01_intro.qmd"
    ch2 = books / "vol2" / "01_scale" / "01_scale.qmd"
    for p in (ch1, ch2):
        p.parent.mkdir(parents=True, exist_ok=True)
    ch1.write_text("# Ch 1\n\n![Cap](a.png){#fig-dup-id}\n\nSee @fig-dup-id.\n", encoding="utf-8")
    ch2.write_text("# Ch 2\n\n![Cap](b.png){#fig-dup-id}\n\nSee @fig-dup-id.\n", encoding="utf-8")

    # Stage ONLY ch2; CORPUS_GLOBAL labels:duplicates must catch cross-volume collision
    ok, summary = _run_precommit_json(tmp_path, capsys, "--group", "labels", str(ch2))
    assert ok is False
    by_name = _run_by_name(summary)
    assert by_name["duplicate-labels"]["passed"] is False
    assert any(
        "fig-dup-id" in i["message"] or i["code"] == "duplicate_label"
        for i in by_name["duplicate-labels"]["issues"]
    )


def test_fault_injection_volume_local_margin_pointers_and_index_checks(
    tmp_path: Path, capsys
) -> None:
    books = tmp_path / "books"
    ch1 = books / "vol1" / "01_intro" / "01_intro.qmd"
    ch2 = books / "vol1" / "02_arch" / "02_arch.qmd"
    for p in (ch1, ch2):
        p.parent.mkdir(parents=True, exist_ok=True)

    # ch1 deleted {#sec-home} and \index{Roofline}, and introduces plural \index{Kernels}
    ch1.write_text(
        "# Ch 1\n\n"
        "## Renamed {#sec-other}\n\n"
        "Text with \\index{Kernels} and \\index{Kernel}.\n",
        encoding="utf-8",
    )
    ch2.write_text(
        "# Ch 2\n\n"
        "::: {.column-margin .margin-pointer}\n"
        "↩ Concept is established in @sec-home.\n"
        ":::\n\n"
        "Cross-ref \\index{Bound|see{Roofline}}.\n",
        encoding="utf-8",
    )

    # Stage ONLY ch1: VOLUME_LOCAL checks must catch breakages in sibling ch2
    ok, summary = _run_precommit_json(
        tmp_path, capsys, "--group", "refs", "--group", "index", str(ch1)
    )
    assert ok is False
    by_name = _run_by_name(summary)
    assert any(i["code"] == "margin-pointer" for i in by_name["margin-pointers"]["issues"])
    assert any(i["code"] == "xref_unresolved" for i in by_name["index-xref-resolves"]["issues"])
    assert any(i["code"] == "plural_duplicates" for i in by_name["index-anti-patterns"]["issues"])


def test_fault_injection_svg_xml_and_currency_on_svg_only(tmp_path: Path, capsys) -> None:
    books = tmp_path / "books"
    svg = books / "vol1" / "01_intro" / "images" / "bad.svg"
    svg.parent.mkdir(parents=True)
    svg.write_text("<svg><text>Cost is 100 USD</text><unclosed></svg>\n", encoding="utf-8")

    # Currency check inside pre-commit catches literal USD in SVGs
    ok, summary = _run_precommit_json(tmp_path, capsys, str(svg))
    assert ok is False
    by_name = _run_by_name(summary)
    assert any(i["code"] == "currency_usd_literal" for i in by_name["currency"]["issues"])

    # Specialized book-check-images hook catches malformed SVG XML
    cmd = _make_validate_cmd(tmp_path)
    img_ok = cmd.run(["images", "--scope", "formats", "--scope", "svg-xml", "--json"])
    img_summary = json.loads(capsys.readouterr().out)
    assert img_ok is False
    img_by_name = _run_by_name(img_summary)
    assert any(i["code"] == "svg_xml_error" for i in img_by_name["svg-xml"]["issues"])


def test_fault_injection_stray_dataset_file_caught(tmp_path: Path, capsys) -> None:
    books = tmp_path / "books"
    stray = books / "vol1" / "01_intro" / "stray_metrics.csv"
    stray.parent.mkdir(parents=True)
    stray.write_text("x,y\n1,2\n", encoding="utf-8")

    ok, summary = _run_precommit_json(tmp_path, capsys, "--group", "figures", str(stray))
    assert ok is False
    by_name = _run_by_name(summary)
    assert any(
        i["code"] == "stray_chapter_dataset"
        for i in by_name["figure-data-provenance"]["issues"]
    )


def test_fault_injection_notation_forms_and_notation_qmd_escalation(tmp_path: Path, capsys) -> None:
    books = tmp_path / "books"
    vol1_not = books / "vol1" / "frontmatter" / "notation.qmd"
    ch = books / "vol1" / "01_intro" / "01_intro.qmd"
    for p in (vol1_not, ch):
        p.parent.mkdir(parents=True, exist_ok=True)
    vol1_not.write_text("# Notation\n\n| Symbol | Meaning |\n|---|---|\n", encoding="utf-8")
    ch.write_text("# Intro\n\nCompute $X_{\\mathrm{bad}}$ here.\n", encoding="utf-8")

    ok, summary = _run_precommit_json(
        tmp_path, capsys, "--group", "notation", "--scope", "forms", str(ch)
    )
    assert ok is False
    by_name = _run_by_name(summary)
    assert by_name["notation-forms"]["files_checked"] == 1
    assert any(i["code"] == "notation-mathrm-subscript" for i in by_name["notation-forms"]["issues"])

    # Verify notation:strict escalates to include sibling vol1 chapters when notation.qmd changes
    captured_targets: list[Path] = []
    cmd = _make_validate_cmd(tmp_path)
    from binder.cli.commands.validate import ValidationRunResult

    def spy_strict(root: Path):
        if cmd._target_files is not None:
            captured_targets.extend(cmd._target_files)
        return ValidationRunResult(
            name="notation-strict",
            description="stub",
            files_checked=len(captured_targets),
            issues=[],
            elapsed_ms=0,
        )

    cmd._run_notation_strict = spy_strict  # type: ignore[method-assign]
    runner = PreCommitRunner(cmd)
    from argparse import Namespace
    ns = Namespace(
        files=[str(vol1_not)],
        scope=["strict"],
        all_scopes=False,
        citations_in_code=False,
        citations_in_raw=False,
        check_patterns=False,
        check_scope=False,
        include_lightbox=False,
        figures=False,
        tables=False,
        sections=False,
        equations=False,
        listings=False,
        all_types=False,
        vol1=False,
        vol2=False,
        vol3=False,
        vol4=False,
        tinytorch=False,
        path=None,
    )
    runner.run(ns, [vol1_not], selected_groups=["notation"], selected_scopes=["strict"])
    assert ch.resolve() in {p.resolve() for p in captured_targets}


def test_fault_injection_registry_sources_absorbs_legacy_import_and_bad_path(
    tmp_path: Path, capsys
) -> None:
    books = tmp_path / "books"
    ch = books / "vol1" / "01_intro" / "01_intro.qmd"
    ch.parent.mkdir(parents=True)
    ch.write_text(
        "# Introduction\n\n"
        "```{python}\n"
        "#| echo: false\n"
        "from mlsysim.core.constants import H100_TDP, ETHERNET_400G_BW\n"
        "x = Hardware.Cloud.NonExistentChip.tdp\n"
        "```\n",
        encoding="utf-8",
    )

    ok, summary = _run_precommit_json(tmp_path, capsys, "--group", "registry", str(ch))
    assert ok is False
    by_name = _run_by_name(summary)
    codes = {i["code"] for i in by_name["registry-sources"]["issues"]}
    assert "registry_source" in codes
    assert "legacy_constant_import" in codes
    assert "unresolved_registry_path" in codes


def test_iter_qmd_files_skips_build_dir_in_index_registry_and_external_images(tmp_path: Path) -> None:
    books = tmp_path / "books"
    good = books / "vol1" / "01_intro" / "01_intro.qmd"
    bad_build = books / "_build" / "vol1" / "01_intro" / "01_intro.qmd"
    for p in (good, bad_build):
        p.parent.mkdir(parents=True, exist_ok=True)
    good.write_text("# Clean\n\nNormal prose.\n", encoding="utf-8")
    bad_build.write_text(
        "# Built Copy \\index{Heading}\n\n"
        "![External](https://example.org/pic.png){#fig-ext}\n\n"
        "```{python}\n"
        "from mlsysim.core.constants import H100_TDP\n"
        "```\n",
        encoding="utf-8",
    )

    assert _index_checks.check_tag_placement(books) == []
    count, ext_imgs = ImageDownloader(str(books)).validate_external_images()
    assert count == 1
    assert ext_imgs == []
    reg_issues = _registry_checks.check_registry_sources(tmp_path)
    assert reg_issues == []


def test_taxonomy_fix_a_catches_staffml_json_drift(monkeypatch, capsys) -> None:
    staffml_json = (ROOT / "staffml/app/src/data/mlsys-taxonomy.json").resolve()
    orig_read_bytes = Path.read_bytes

    def mutated_read_bytes(self: Path) -> bytes:
        data = orig_read_bytes(self)
        if self.resolve() == staffml_json:
            return data + b" "
        return data

    monkeypatch.setattr(Path, "read_bytes", mutated_read_bytes)
    ok = taxonomy_commands.run(ROOT, ["check", "--files", "staffml/app/src/data/mlsys-taxonomy.json"])
    out = capsys.readouterr().out
    assert ok is False
    assert "mlsys-taxonomy.json is missing or out of sync" in out


def test_notation_strict_and_collisions_share_cached_registry(monkeypatch, capsys) -> None:
    from cli.checks import notation_strict as ns

    load_calls = 0
    orig_load = ns.Registry.load

    def counting_load(cls, repo: Path):
        nonlocal load_calls
        load_calls += 1
        return orig_load(repo)

    monkeypatch.setattr(ns.Registry, "load", classmethod(counting_load))
    target = ROOT / "books" / "vol1" / "01_introduction" / "01_introduction.qmd"
    ok, summary = _run_precommit_json(
        ROOT,
        capsys,
        "--group", "notation",
        "--scope", "strict",
        "--scope", "collisions",
        str(target),
    )
    assert ok is True
    assert load_calls == 1
    by_name = _run_by_name(summary)
    assert by_name["notation-strict"]["files_checked"] == 1
    assert by_name["notation-collisions"]["files_checked"] == 1


# ---------------------------------------------------------------------------
# 7. Validator regression tests (P0-1, P0-3, P1-1..P1-5, P1-8, P2)
# ---------------------------------------------------------------------------


def test_three_tier_imports_succeed_under_all_sys_path_layouts() -> None:
    """P0-1 / P1-1: binder.cli.main and command modules import cleanly under all 3 layouts."""
    cases = [
        (
            str(ROOT),
            "from binder.cli.main import main; "
            "import binder.cli.commands.validate, binder.cli.commands._validation_targets, "
            "binder.cli.commands._precommit_runner, binder.cli.commands.formatting, "
            "binder.cli.commands._index_checks, binder.cli.commands._registry_checks",
        ),
        (
            str(ROOT / "binder"),
            "import cli.commands.validate, cli.commands._validation_targets, "
            "cli.commands._precommit_runner, cli.commands.formatting, "
            "cli.commands._index_checks, cli.commands._registry_checks",
        ),
        (
            str(ROOT / "binder" / "cli"),
            "import commands.validate, commands._validation_targets, "
            "commands._precommit_runner, commands.formatting, "
            "commands._index_checks, commands._registry_checks",
        ),
    ]
    for pypath, stmt in cases:
        proc = subprocess.run(
            [sys.executable, "-I", "-c", f"import sys; sys.path.insert(0, {pypath!r}); {stmt}"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        # Fallback without -I if user site-packages (rich/yaml) are outside stdlib
        if proc.returncode != 0 and "No module named 'rich'" in proc.stderr:
            env = {k: v for k, v in __import__("os").environ.items() if k != "PYTHONPATH"}
            env["PYTHONPATH"] = pypath
            proc = subprocess.run(
                [sys.executable, "-c", stmt],
                cwd=ROOT,
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
        assert proc.returncode == 0, f"Import failed for PYTHONPATH={pypath}:\n{proc.stderr}"


def test_index_xref_resolves_volume_parity_excludes_parts_glossary_appendix() -> None:
    """P0-3: single-volume _iter_qmd_files matches full-corpus filtering identically."""
    books = ROOT / "books"
    full_files = _index_checks._iter_qmd_files(books)
    for vol in ("vol1", "vol2", "vol3", "vol4"):
        vol_dir = books / vol
        full_vol = sorted(p for p in full_files if p.is_relative_to(vol_dir))
        single_vol = sorted(_index_checks._iter_qmd_files(vol_dir))
        assert single_vol == full_vol, (
            f"{vol}: single-volume scan ({len(single_vol)}) diverged from full-corpus ({len(full_vol)})"
        )
        assert not any("/parts/" in p.as_posix() for p in single_vol)
        assert not any("/glossary/" in p.as_posix() for p in single_vol)
        assert not any("/appendix" in p.as_posix() for p in single_vol)


def test_rules_and_binder_yaml_escalate_affected_corpus_scopes(tmp_path: Path, capsys) -> None:
    """P1-1: editing books/config/binder/rules/* or binder.yaml escalates corpus checks."""
    books = tmp_path / "books"
    rules_dir = books / "config" / "binder" / "rules"
    rules_dir.mkdir(parents=True)
    ch = books / "vol1" / "01_intro" / "01_intro.qmd"
    ch.parent.mkdir(parents=True)
    # Chapter with bare ETL (vol1) so abbreviation-first-use flags it when escalated
    ch.write_text("# Introduction\n\nThis chapter uses bare ETL pipelines.\n", encoding="utf-8")

    abbr = rules_dir / "abbreviations.yaml"
    concept = rules_dir / "concept_terms.yaml"
    heading = rules_dir / "heading_rules.yaml"
    fn_caps = rules_dir / "footnote_caps_allowlist.txt"
    unit_tok = rules_dir / "unit_token_allowlist.txt"
    binder_yaml = books / "config" / "binder" / "binder.yaml"
    for f in (abbr, concept, heading, fn_caps, unit_tok, binder_yaml):
        f.write_text("# rule\n", encoding="utf-8")

    p_abbr = StagedPartition.from_inputs(tmp_path, books, [abbr])
    assert p_abbr.abbreviations_rule_changed is True
    assert p_abbr.full_corpus is False

    p_concept = StagedPartition.from_inputs(tmp_path, books, [concept])
    assert p_concept.concept_terms_rule_changed is True

    p_heading = StagedPartition.from_inputs(tmp_path, books, [heading])
    assert p_heading.heading_rules_changed is True

    p_fn = StagedPartition.from_inputs(tmp_path, books, [fn_caps])
    assert p_fn.footnote_caps_allowlist_changed is True

    p_unit = StagedPartition.from_inputs(tmp_path, books, [unit_tok])
    assert p_unit.unit_token_allowlist_changed is True

    p_binder = StagedPartition.from_inputs(tmp_path, books, [binder_yaml])
    assert p_binder.binder_yaml_changed is True
    assert p_binder.full_corpus is True

    # End-to-end: staging ONLY abbreviations.yaml runs abbreviation-first-use across the corpus
    ok, summary = _run_precommit_json(tmp_path, capsys, "--group", "prose", str(abbr))
    assert ok is False
    by_name = _run_by_name(summary)
    assert "abbreviation-first-use" in by_name
    assert by_name["abbreviation-first-use"]["files_checked"] == 1
    assert any(i["code"] == "abbreviation-first-use" for i in by_name["abbreviation-first-use"]["issues"])

    # End-to-end: staging ONLY heading_rules.yaml runs headers:case and markup:callout-title-case
    ok_h, summary_h = _run_precommit_json(
        tmp_path, capsys, "--group", "headers", "--group", "markup", str(heading)
    )
    assert ok_h is True
    names_h = {r["name"] for r in summary_h["runs"]}
    assert "heading-case" in names_h
    assert "callout-title-case" in names_h

    # End-to-end: staging ONLY binder.yaml escalates all scopes across the corpus
    ok_b, summary_b = _run_precommit_json(
        tmp_path, capsys, "--group", "headers", "--group", "labels", str(binder_yaml)
    )
    assert ok_b is True
    assert len(summary_b["runs"]) >= 5


def test_nonexistent_path_fails_exit_1_and_staged_git_rm_escalates(tmp_path: Path, capsys) -> None:
    """P1-2: nonexistent CLI path exits 1; staged git rm escalates corpus checks and taxonomy."""
    books = tmp_path / "books"
    ch1 = books / "vol1" / "01_intro" / "01_intro.qmd"
    ch2 = books / "vol2" / "01_scale" / "01_scale.qmd"
    for p in (ch1, ch2):
        p.parent.mkdir(parents=True, exist_ok=True)
    ch1.write_text("# Ch 1\n\n![Cap](a.png){#fig-home}\n\nSee @fig-home.\n", encoding="utf-8")
    ch2.write_text("# Ch 2\n\nClean chapter prose.\n", encoding="utf-8")

    # 1. Nonexistent explicit path must fail (return False / exit 1), NOT exit 0 with 0 checks
    ok_missing, summary_missing = _run_precommit_json(
        tmp_path, capsys, "books/vol1/does_not_exist.qmd"
    )
    assert ok_missing is False
    assert summary_missing["status"] == "error"
    assert "Path not found" in summary_missing["message"]

    # 2. Initialize git repo and stage a `git rm` of ch1 while editing ch2
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=tmp_path, check=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=tmp_path, check=True)
    subprocess.run(["git", "add", "."], cwd=tmp_path, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=tmp_path, check=True)
    subprocess.run(
        ["git", "rm", "-q", "books/vol1/01_intro/01_intro.qmd"], cwd=tmp_path, check=True
    )

    # Staged deletion under books/ escalates CORPUS_GLOBAL, VOLUME_LOCAL (vol1), and data-provenance
    part = StagedPartition.from_inputs(tmp_path, books, [ch2])
    assert part.has_deleted_book_files is True
    assert ch1.resolve() in part.deleted_book_paths
    assert "vol1" in part.touched_volumes
    assert "vol2" in part.touched_volumes
    assert part.datapackage_or_manifest is True

    # Taxonomy --files fast path must escalate when a vol1 QMD is staged for deletion
    from taxonomy.src.book.commands import _has_staged_taxonomy_deletions

    assert _has_staged_taxonomy_deletions(tmp_path) is True


def test_format_pre_commit_prints_escaped_stage_names(tmp_path: Path, monkeypatch) -> None:
    """P1-4: Rich markup must not swallow [python, blanks, ...] stage names."""
    from rich.console import Console
    import binder.cli.commands.formatting as fmt_mod

    qmd = tmp_path / "books" / "vol1" / "01_intro" / "01_intro.qmd"
    qmd.parent.mkdir(parents=True)
    qmd.write_text("# Intro\n\n\n\nA tradeoff.\n", encoding="utf-8")

    rec_console = Console(record=True, width=200)
    monkeypatch.setattr(fmt_mod, "console", rec_console)

    fmt = FormatCommand(SimpleNamespace(book_dir=tmp_path / "books"), None)
    assert fmt.run(["pre-commit", str(qmd), "--check"]) is False
    rendered = rec_console.export_text()
    assert "[blanks, mitpress-terms]" in rendered


def test_registry_sources_checks_non_chapter_qmds_and_reports_mlsysim_import_error(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    """P1-5: registry:sources scans non-chapter QMDs and reports mlsysim import errors explicitly."""
    books = tmp_path / "books"
    vol_index = books / "vol1" / "index.qmd"
    shared_inc = books / "shared" / "_includes" / "snippet.qmd"
    for p in (vol_index, shared_inc):
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(
            "```{python}\n"
            "#| echo: false\n"
            "from mlsysim.core.constants import H100_TDP, ETHERNET_400G_BW\n"
            "```\n",
            encoding="utf-8",
        )

    ok, summary = _run_precommit_json(
        tmp_path, capsys, "--group", "registry", str(vol_index), str(shared_inc)
    )
    assert ok is False
    by_name = _run_by_name(summary)
    res = by_name["registry-sources"]
    assert res["files_checked"] == 2
    flagged_files = {i["file"] for i in res["issues"] if i["code"] == "legacy_constant_import"}
    assert "vol1/index.qmd" in flagged_files
    assert "shared/_includes/snippet.qmd" in flagged_files

    # When mlsysim import fails, emit explicit mlsysim_import_error (never silently pass)
    ch = books / "vol1" / "01_intro" / "01_intro.qmd"
    ch.parent.mkdir(parents=True, exist_ok=True)
    ch.write_text("```python\nx = Hardware.Cloud.NonExistentChip.tdp\n```\n", encoding="utf-8")
    monkeypatch.setattr(
        _registry_checks,
        "_import_mlsysim",
        lambda _root: (None, "ModuleNotFoundError: No module named 'pint'"),
    )
    issues = _registry_checks.check_registry_sources(tmp_path, paths=[ch])
    assert any(i.code == "mlsysim_import_error" for i in issues)


def test_volume_of_ignores_ancestor_dirs_and_concept_maps_validate_taxonomy_policy(
    tmp_path: Path,
) -> None:
    """P2: _volume_of anchors to books/<vol>; concept-maps enables validate_taxonomy on full/yml."""
    nested_repo = tmp_path / "vol1" / "worktree"
    books = nested_repo / "books"
    shared_qmd = books / "shared" / "frontmatter" / "socratiq.qmd"
    vol2_qmd = books / "vol2" / "01_scale" / "01_scale.qmd"
    for p in (shared_qmd, vol2_qmd):
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("# Doc\n", encoding="utf-8")

    assert _volume_of(shared_qmd, books, nested_repo) is None
    assert _volume_of(vol2_qmd, books, nested_repo) == "vol2"

    # Check structure:concept-maps validate_taxonomy behavior
    observed_flags: list[bool] = []
    cmd = _make_validate_cmd(nested_repo, book_dir=books)
    from binder.cli.commands.validate import ValidationRunResult

    def spy_concept_maps(root: Path, include_order: bool = False):
        observed_flags.append(getattr(cmd, "_concept_maps_validate_taxonomy", True))
        return ValidationRunResult(
            name="concept-maps", description="stub", files_checked=1, issues=[], elapsed_ms=0
        )

    cmd._run_concept_maps = spy_concept_maps  # type: ignore[method-assign]
    runner = PreCommitRunner(cmd)
    from argparse import Namespace

    ns = Namespace(
        files=[], scope=["concept-maps"], all_scopes=False,
        citations_in_code=False, citations_in_raw=False, check_patterns=False,
        check_scope=False, include_lightbox=False, figures=False, tables=False,
        sections=False, equations=False, listings=False, all_types=False,
        vol1=False, vol2=False, vol3=False, vol4=False, tinytorch=False, path=None,
    )

    concept_yml = books / "vol2" / "01_scale" / "01_scale_concepts.yml"
    concept_yml.write_text("concept_map: {}\n", encoding="utf-8")

    # 1. Incremental QMD-only -> validate_taxonomy=False
    runner.run(ns, [vol2_qmd], selected_groups=["structure"], selected_scopes=["concept-maps"])
    # 2. Concept YAML staged -> validate_taxonomy=True
    runner.run(ns, [concept_yml], selected_groups=["structure"], selected_scopes=["concept-maps"])
    # 3. Full corpus (--all-files) -> validate_taxonomy=True
    runner.run(ns, [], force_full=True, selected_groups=["structure"], selected_scopes=["concept-maps"])

    assert observed_flags == [False, True, True]


def test_cross_volume_epub_refs_catches_vol3_and_vol4_targets(
    tmp_path: Path, capsys
) -> None:
    books = tmp_path / "books"
    vol3_ch = books / "vol3" / "01_agents" / "01_agents.qmd"
    vol4_ch = books / "vol4" / "01_boundary" / "01_boundary.qmd"
    for p in (vol3_ch, vol4_ch):
        p.parent.mkdir(parents=True, exist_ok=True)

    vol3_ch.write_text(
        "# Agents\n\n## Overview {#sec-agent-overview}\n\nSee @sec-physical-loop.\n",
        encoding="utf-8",
    )
    vol4_ch.write_text(
        "# Boundary\n\n## Control Loop {#sec-physical-loop}\n\nClean prose.\n",
        encoding="utf-8",
    )

    ok, summary = _run_precommit_json(
        tmp_path,
        capsys,
        "--group", "refs",
        "--scope", "cross-volume-epub-refs",
        str(vol3_ch),
    )
    assert ok is False
    by_name = _run_by_name(summary)
    issues = by_name["cross-volume-epub-refs"]["issues"]
    assert len(issues) == 1
    assert issues[0]["code"] == "cross_volume_epub_ref"
    assert "Volume 3" in issues[0]["message"]
    assert "Volume 4" in issues[0]["message"]

