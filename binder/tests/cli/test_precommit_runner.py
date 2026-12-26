"""`binder check pre-commit`: which checks run for a commit, and on which pages."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from binder.cli.commands._check_groups import Scope
from binder.cli.commands._precommit_runner import (
    SCOPE_SPECS,
    Locality,
    PreCommitRunner,
    StagedPartition,
    _volume_of,
    ordered_consolidated_specs,
    validate_scope_specs,
)
from binder.cli.commands.validate import ValidateCommand
from commit_checks import by_name_of, run_precommit, validate_command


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
    augmented["prose"].append(Scope("unregistered-default-check", default=True))
    with pytest.raises(RuntimeError, match="unregistered-default-check"):
        validate_scope_specs(augmented)


def test_staged_partition_distinguishes_chapter_entry_and_volume_buckets(tmp_path: Path) -> None:
    books = tmp_path / "books"
    entry_qmd = books / "vol1" / "index.qmd"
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
    assert part.notation_qmds == (vol1_not.resolve(),)
    assert part.touched_volumes == ("vol1", "vol4")


def test_staged_partition_escalates_for_rule_and_data_files(tmp_path: Path) -> None:
    books = tmp_path / "books"
    captions = books / "config" / "binder" / "baselines" / "captions_baseline.json"
    epoch = books / "vol2" / "15_sustainable_ai" / "data" / "epoch_sustainability_manifest.json"
    explore_reg = books / "_extensions" / "mlsysbook-ext" / "figure-explore" / "figure-registry.json"
    currency_py = tmp_path / "binder" / "topics" / "math" / "currency.py"
    for p in (captions, epoch, explore_reg, currency_py):
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("{}", encoding="utf-8")

    p_cap = StagedPartition.from_inputs(tmp_path, books, [captions])
    assert p_cap.includes(SCOPE_SPECS["tables", "caption-required"].escalate_on)
    assert p_cap.book_jsons == ()

    p_ep = StagedPartition.from_inputs(tmp_path, books, [epoch])
    assert p_ep.includes(SCOPE_SPECS["figures", "data-provenance"].escalate_on)
    assert p_ep.book_jsons == ()

    p_exp = StagedPartition.from_inputs(tmp_path, books, [explore_reg])
    assert p_exp.includes(SCOPE_SPECS["figures", "explore-bindings"].escalate_on)

    p_cur = StagedPartition.from_inputs(tmp_path, books, [currency_py])
    assert p_cur.includes(SCOPE_SPECS["numbers", "currency"].escalate_on)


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
    ok, summary = run_precommit(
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

    ok, summary = run_precommit(tmp_path, capsys, str(svg))
    assert ok is True
    names = {r["name"] for r in summary["runs"]}
    assert "currency" in names
    assert "svg-xml" not in names  # specialized in book-check-images
    assert "contractions" not in names
    assert "duplicate-labels" not in names


def test_rules_and_binder_yaml_escalate_affected_corpus_scopes(tmp_path: Path, capsys) -> None:
    """Editing books/config/binder/rules/* or binder.yaml escalates corpus checks."""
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
    terms = rules_dir / "terms.yaml"
    prose_rules = rules_dir / "prose_rules.yaml"
    fn_caps = rules_dir / "footnote_allowlist.yaml"
    unit_tok = rules_dir / "unit_allowlist.yaml"
    binder_yaml = books / "config" / "binder" / "binder.yaml"
    for f in (abbr, concept, heading, terms, prose_rules, fn_caps, unit_tok, binder_yaml):
        f.write_text("# rule\n", encoding="utf-8")

    for file, scope in (
        (abbr, ("prose", "abbreviation-first-use")),
        (concept, ("prose", "concept-caps")),
        (heading, ("headers", "case")),
        (terms, ("headers", "case")),
        (terms, ("prose", "spelling-dict")),
        (prose_rules, ("figures", "data-provenance")),
        (prose_rules, ("figures", "cell-provenance")),
        (fn_caps, ("footnotes", "capitalization")),
        (unit_tok, ("numbers", "unit-spacing")),
    ):
        part = StagedPartition.from_inputs(tmp_path, books, [file])
        assert part.includes(SCOPE_SPECS[scope].escalate_on), scope
        assert part.full_corpus is False

    p_binder = StagedPartition.from_inputs(tmp_path, books, [binder_yaml])
    assert p_binder.full_corpus is True

    # End-to-end: staging ONLY abbreviations.yaml runs abbreviation-first-use across the corpus
    ok, summary = run_precommit(tmp_path, capsys, "--group", "prose", str(abbr))
    assert ok is False
    by_name = by_name_of(summary)
    assert "abbreviation-first-use" in by_name
    assert by_name["abbreviation-first-use"]["files_checked"] == 1
    assert any(i["code"] == "abbreviation-first-use" for i in by_name["abbreviation-first-use"]["issues"])

    # End-to-end: staging ONLY heading_rules.yaml runs headers:case and markup:callout-title-case
    ok_h, summary_h = run_precommit(
        tmp_path, capsys, "--group", "headers", "--group", "markup", str(heading)
    )
    assert ok_h is True
    names_h = {r["name"] for r in summary_h["runs"]}
    assert "heading-case" in names_h
    assert "callout-title-case" in names_h

    # End-to-end: staging ONLY binder.yaml escalates all scopes across the corpus
    ok_b, summary_b = run_precommit(
        tmp_path, capsys, "--group", "headers", "--group", "labels", str(binder_yaml)
    )
    assert ok_b is True
    assert len(summary_b["runs"]) >= 5


def test_nonexistent_path_fails_exit_1_and_staged_git_rm_escalates(tmp_path: Path, capsys) -> None:
    """Nonexistent CLI path exits 1; staged git rm escalates corpus checks and taxonomy."""
    books = tmp_path / "books"
    ch1 = books / "vol1" / "01_intro" / "01_intro.qmd"
    ch2 = books / "vol2" / "01_scale" / "01_scale.qmd"
    for p in (ch1, ch2):
        p.parent.mkdir(parents=True, exist_ok=True)
    ch1.write_text("# Ch 1\n\n![Cap](a.png){#fig-home}\n\nSee @fig-home.\n", encoding="utf-8")
    ch2.write_text("# Ch 2\n\nClean chapter prose.\n", encoding="utf-8")

    # 1. Nonexistent explicit path must fail (return False / exit 1), NOT exit 0 with 0 checks
    ok_missing, summary_missing = run_precommit(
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
    assert "<deleted file>" in part.changed
    assert "vol1" in part.touched_volumes
    assert "vol2" in part.touched_volumes
    assert part.includes(SCOPE_SPECS["figures", "data-provenance"].escalate_on)

    # Taxonomy --files fast path must escalate when a vol1 QMD is staged for deletion
    from taxonomy.src.book.commands import _has_staged_taxonomy_deletions

    assert _has_staged_taxonomy_deletions(tmp_path) is True


def test_volume_of_ignores_ancestor_dirs_and_concept_maps_validate_taxonomy_policy(
    tmp_path: Path, monkeypatch
) -> None:
    """_volume_of anchors to books/<vol>; concept-maps enables validate_taxonomy on full/yml."""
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
    cmd = validate_command(nested_repo, book_dir=books)
    from binder.cli.commands import validate
    from binder.topics.concepts import maps

    def spy_run_check(check, files, **_):
        assert check in (maps.CHECK, maps.WITHOUT_TAXONOMY)
        observed_flags.append(check is maps.CHECK)
        return validate.ValidationRunResult(
            name="concept-maps", description="stub", files_checked=1, issues=[], elapsed_ms=0
        )

    monkeypatch.setattr(validate, "run_check", spy_run_check)
    runner = PreCommitRunner(cmd)
    from argparse import Namespace

    ns = Namespace(
        files=[], scope=["concept-maps"], all_scopes=False,
        citations_in_code=False, citations_in_raw=False, check_patterns=False,
        check_scope=False, include_lightbox=False, figures=False, tables=False,
        sections=False, equations=False, listings=False, all_types=False,
        vol1=False, vol2=False, vol3=False, vol4=False, path=None,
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


def test_a_scope_that_this_command_does_not_run_is_an_error(tmp_path: Path, capsys) -> None:
    ok, summary = run_precommit(
        tmp_path, capsys, "--group", "cli", "--scope", "volume-entrypoints"
    )
    assert ok is False and summary["status"] == "error"
    assert "check <group> --scope volume-entrypoints" in summary["message"]
