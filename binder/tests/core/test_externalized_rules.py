"""Tests for externalized book-owned YAML rule files under books/config/binder/rules/."""

from __future__ import annotations

import json
import re
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from binder.cli.commands._precommit_runner import SCOPE_SPECS, StagedPartition
from binder.cli.commands.validate import ValidateCommand
from binder.cli.core import heading_case
from binder.cli.core.callout_blocks import local_numbered_prefixes, numbered_prefixes
from binder.cli.core.project_config import (
    DEFAULT_RULES_DIR,
    DEFAULT_RULE_FILES,
    default_repo_root,
    resolve_approved_table_colwidths,
    resolve_rule_path,
    resolve_volume_transpose,
)
from binder.cli.core.rule_files import (
    aspell_prose_allowlist,
    clear_rule_caches,
    lowercase_initial_terms,
    rule_data,
    rule_terms,
    strict_case_map,
)
from binder.topics.check import Page
from binder.topics.index import anti_patterns
from binder.topics.markup import callout_title_hygiene
from binder.topics.prose import format as prose_format
from binder.topics.prose import sentence_start, spelling_dict, spelling_prose, spelling_tikz
from binder.topics.selfcheck import project_file

REPO_ROOT = default_repo_root()
RULES_DIR = REPO_ROOT / DEFAULT_RULES_DIR

ALL_ELEVEN_RULE_FILES = (
    "abbreviations.yaml",
    "bib_terms.yaml",
    "concept_terms.yaml",
    "footnote_allowlist.yaml",
    "heading_rules.yaml",
    "index_allowlist.yaml",
    "mitpress_terms.yaml",
    "prose_rules.yaml",
    "spelling_allowlist.yaml",
    "terms.yaml",
    "unit_allowlist.yaml",
)


def _make_validate_cmd(repo_root: Path, book_dir: Path | None = None) -> ValidateCommand:
    bdir = book_dir if book_dir is not None else repo_root / "books"
    return ValidateCommand(SimpleNamespace(root_dir=repo_root, book_dir=bdir), None)


# ---------------------------------------------------------------------------
# 1. Presence, uniform .yaml format, and schema_version of all 11 rule files
# ---------------------------------------------------------------------------


def test_all_eleven_yaml_rule_files_registered_and_present_on_disk() -> None:
    assert tuple(sorted(DEFAULT_RULE_FILES)) == ALL_ELEVEN_RULE_FILES
    on_disk = tuple(sorted(p.name for p in RULES_DIR.iterdir() if p.is_file()))
    assert on_disk == ALL_ELEVEN_RULE_FILES
    assert all(f.endswith(".yaml") for f in on_disk)


@pytest.mark.parametrize("filename", ALL_ELEVEN_RULE_FILES)
def test_every_rule_file_parses_cleanly_with_schema_version_and_valid_keys(filename: str) -> None:
    path = resolve_rule_path(REPO_ROOT, filename)
    assert path.is_file()
    raw = path.read_text(encoding="utf-8")
    assert raw.strip(), f"Rule file is empty: {filename}"

    parsed = yaml.safe_load(raw)
    assert isinstance(parsed, dict) and parsed, f"Expected non-empty YAML mapping in {filename}"
    assert parsed.get("schema_version") == 1, f"Missing schema_version: 1 in {filename}"
    allowed = project_file.RULE_SCHEMAS[filename]
    extra = set(parsed) - {"schema_version"} - allowed
    assert not extra, f"Unexpected keys in {filename}: {extra}"


# ---------------------------------------------------------------------------
# 2. Unified terms.yaml derivations & zero-duplication guarantees
# ---------------------------------------------------------------------------


def test_headings_loads_external_yaml_and_falls_back_empty_without_inline_book_dict(
    tmp_path: Path,
) -> None:
    assert "PyTorch" in heading_case.ACRONYMS
    assert ("MLPerf", "Inference") in heading_case.COMPOUND_NAMES
    assert "Data" in heading_case.DAM_AXES
    assert "Purpose" in heading_case.SKIP_HEADINGS

    empty_rules = heading_case._load_rules(tmp_path, allow_repo_fallback=False)
    assert empty_rules == (set(), set(), set(), set(), set(), set())

    inherited = heading_case._load_rules(tmp_path, allow_repo_fallback=True)
    assert "PyTorch" in inherited[0]


def test_strict_case_and_variant_groups_from_terms_yaml() -> None:
    smap = strict_case_map()
    assert smap["pytorch"] == ("PyTorch",)
    assert smap["gelu"] == ("GELU",)
    assert smap["safetensors"] == ("Safetensors",)
    assert smap["sagemaker"] == ("SageMaker",)
    assert smap["pandas"] == ("pandas",)
    assert smap["gpus"] == ("GPUs",)
    assert smap["ssds"] == ("SSDs",)
    assert smap["hdds"] == ("HDDs",)
    assert smap["nvidia-smi"] == ("nvidia-smi",)
    assert smap["nccl-tests"] == ("nccl-tests",)
    # English homographs ALiBi / DAgger stay in heading_preserve_only, never strict_case
    assert "alibi" not in smap
    assert "dagger" not in smap
    assert smap["lora"] == ("LoRA", "LoRa")
    assert smap["soc"] == ("SoC", "SOC")
    assert smap["gan"] == ("GAN", "GaN")


def test_spelling_allowlists_and_auto_derived_terms() -> None:
    prose_allowed = aspell_prose_allowlist()
    assert {"vijay", "covermlsystems", "farmbeats", "pytorch", "safetensors"} <= prose_allowed
    assert "tradeoff" not in prose_allowed
    assert {"scalefac", "tikzset", "yshift"} <= rule_terms("spelling_allowlist.yaml", "tikz")


def test_mitpress_terms_code_fences_hyphenated_subtokens_and_attributes() -> None:
    rules = rule_data("mitpress_terms.yaml")
    assert rules["spelling_terms"] and rules["exempt_patterns"]

    # fix_terms rewrites unambiguous prose spellings, strict_case terms, and hyphenated sub-tokens
    assert prose_format.fix_terms("A tradeoff in pytorch-based or non-pytorch with GeLU.\n") == (
        "A trade-off in PyTorch-based or non-PyTorch with GELU.\n"
    )
    # English homographs ("alibi", "dagger"), CLI tools ("nvidia-smi"), and bullet-initial caps stay intact
    safe_prose = "An alibi and a dagger symbol. Run nvidia-smi.\n- Im2col lowers tiles.\n- Pandas loads frames.\n"
    assert prose_format.fix_terms(safe_prose) == safe_prose

    # Tilde-fenced and 4-space indented code blocks are untouched
    code_doc = (
        "Prose before.\n\n"
        "    import cuda\n"
        "    gpu = 1\n\n"
        "~~~python\n"
        "import pytorch\n"
        "~~~\n"
    )
    assert prose_format.fix_terms(code_doc) == code_doc

    # Multi-variant terms (LoRA / LoRa), attributes, and #| fig-cap: lines are checked by spelling_dict
    assert prose_format.fix_terms("Adapting with lora.\n") == "Adapting with lora.\n"
    page = Page(
        "vol1/01_intro/01_intro.qmd",
        "Adapting with lora.\n"
        '![x](a.png){#fig-x fig-cap="**Pytorch vs tensorflow**: A GeLU plot."}\n'
        "```{python}\n"
        "#| fig-cap: \"**Latency in pytorch**\"\n"
        "x = 1\n"
        "```\n",
    )
    findings = list(spelling_dict.find(page))
    suggestions = [f.suggestion for f in findings]
    assert "lora → LoRA / LoRa" in suggestions
    assert suggestions.count("Pytorch → PyTorch") == 1
    assert "pytorch → PyTorch" in suggestions
    assert "tensorflow → TensorFlow" in suggestions
    assert "GeLU → GELU" in suggestions


def test_sentence_start_preserves_exact_case_and_rejects_miscased_terms() -> None:
    assert {"cuDNN", "gRPC", "vLLM", "eBPF", "iOS", "bfloat16"} <= lowercase_initial_terms()
    assert "Precision (Metric)" in anti_patterns.allowed("index_parenthetical_ok")

    good = Page("vol1/01_intro/01_intro.qmd", "First sentence. eBPF traces kernels. cuDNN fuses ops.\n")
    assert list(sentence_start.find(good)) == []

    bad = Page("vol1/01_intro/01_intro.qmd", "First sentence. cudnn fuses ops. ebpf traces kernels.\n")
    flagged = [f.context for f in sentence_start.find(bad)]
    assert len(flagged) == 2


def test_bib_terms_externalized_publishers_and_journals() -> None:
    terms = rule_data("bib_terms.yaml")
    assert "google" in terms["corporate_author_tokens"]
    assert {"isoiec", "itut"} <= set(terms["standards_key_prefixes"])
    assert "MIT Press" in terms["canonical_publishers"]
    assert len(terms["canonical_publishers"]) == len(set(terms["canonical_publishers"]))
    assert terms["journal_abbrev_patterns"]
    assert "inproceedings" in terms["required_fields"]


def test_heading_case_enforces_h1_h2_headline_and_h3_sentence_without_dropping_chars() -> None:
    fix_s = heading_case.transform_sentence_case
    assert fix_s("Lighthouse models and the Iron Law") == "Lighthouse models and the iron law"
    assert fix_s("The Iron Law of ML systems", is_callout=True) == "The iron law of ML systems"
    assert fix_s("The fleet law") == "The Fleet Law"
    assert fix_s("The Roofline model", is_callout=True) == "The Roofline Model"
    assert fix_s("Scheduled ethernet gates") == "Scheduled Ethernet gates"
    assert fix_s("Using pytorch and cudnn over nvlink with fp16") == (
        "Using PyTorch and cuDNN over NVLink with FP16"
    )
    assert fix_s("Training Resnet on Nvidia gpus with Adamw and GeLU") == (
        "Training ResNet on NVIDIA GPUs with AdamW and GELU"
    )
    assert fix_s("Measuring mAP and k-NN on SQuAD") == "Measuring mAP and k-NN on SQuAD"
    # Total tokenizer & protected spans: snake_case, micro units, U.S., backticks, refs, footnotes
    assert fix_s("Using snake_case names in 5 µs across the U.S.") == (
        "Using snake_case names in 5 µs across the U.S."
    )
    assert fix_s("Calling `the fleet law` in e-commerce [^fn-Big-Note]") == (
        "Calling `the fleet law` in e-commerce [^fn-Big-Note]"
    )

    fix_h = heading_case.transform_headline_case
    assert fix_h("The memory wall in pytorch") == "The Memory Wall in PyTorch"
    assert fix_h("Learning From Data Across Tiers") == "Learning from Data Across Tiers"
    assert fix_h("Results for Group A and Archetype A runs") == (
        "Results for Group A and Archetype A Runs"
    )
    assert fix_h("TPU v4 and v5p (c. 2025)") == "TPU v4 and v5p (c. 2025)"
    assert fix_h("Build-vs.-buy break-even") == "Build-vs.-Buy Break-Even"
    assert fix_h("End-To-End Latency Under Load") == "End-to-End Latency Under Load"
    assert fix_h("Training on GPUs (@sec-gpu-training)") == "Training on GPUs (@sec-gpu-training)"
    assert fix_h("Guide to [pytorch](../tools/pytorch-guide.qmd)") == (
        "Guide to [PyTorch](../tools/pytorch-guide.qmd)"
    )
    assert fix_h("Sub-μW Sensing on x86") == "Sub-μW Sensing on x86"
    assert fix_h("Calling `the fleet law` in snake_case") == (
        "Calling `the fleet law` in snake_case"
    )

    # Tilde fences and 4-backtick fences containing `# comment` are not treated as H1 headings
    fenced_qmd = "~~~python\n# lower comment\n~~~\n````markdown\n# lower comment\n````\n"
    assert heading_case.heading_changes(fenced_qmd) == []


def test_callout_blocks_binder_yaml_isolation_and_cache_clear(tmp_path: Path) -> None:
    assert "dfn" in numbered_prefixes()
    assert "pri" not in local_numbered_prefixes()
    page_ok = Page(
        "vol1/01_intro/01_intro.qmd",
        '::: {.callout-learning-objectives}\n- Key point.\n:::\n\n'
        '::: {.callout-takeaways title="Every byte has a travel cost"}\n- Key point.\n:::\n',
    )
    assert list(callout_title_hygiene.find(page_ok)) == []
    page_bad_takeaway = Page(
        "vol1/01_intro/01_intro.qmd",
        '::: {.callout-takeaways title="See @sec-a."}\n- Key point.\n:::\n',
    )
    assert len(list(callout_title_hygiene.find(page_bad_takeaway))) == 1

    assert resolve_volume_transpose("vol1") == "^T"
    assert resolve_volume_transpose("vol4") == r"^\top"
    assert ("vol1/frontmatter/_conventions.qmd", (17, 85)) in resolve_approved_table_colwidths()
    # Isolated tmp_path without binder.yaml does NOT inherit live repo approved_table_colwidths
    assert resolve_approved_table_colwidths(tmp_path) == frozenset()
    clear_rule_caches()


def test_boundary_rejects_txt_rules_dead_keys_wrong_types_and_unregistered_files(
    tmp_path: Path,
) -> None:
    rules_dir = tmp_path / "books" / "config" / "binder" / "rules"
    rules_dir.mkdir(parents=True)
    (tmp_path / "books" / "config" / "binder" / "baselines").mkdir(parents=True)
    (tmp_path / "books" / "config" / "binder" / "binder.yaml").write_text(
        "schema_version: 1\npaths:\n  rules_dir: books/config/binder/rules\n",
        encoding="utf-8",
    )
    (rules_dir / "legacy.txt").write_text("foo\n", encoding="utf-8")
    (rules_dir / "unregistered.yaml").write_text("schema_version: 1\n", encoding="utf-8")
    (rules_dir / "abbreviations.yaml").write_text(
        "schema_version: 1\nexempt_baselines:\n  - CPU\ncanonical_expansions: {}\n",
        encoding="utf-8",
    )
    (rules_dir / "terms.yaml").write_text(
        'schema_version: 1\nstrict_case: "PyTorch"\n',
        encoding="utf-8",
    )
    (rules_dir / "prose_rules.yaml").write_text(
        "schema_version: 1\ndataset_provenance:\n  typo_key: []\n",
        encoding="utf-8",
    )
    codes = [(p, f.code, f.message) for p, f in project_file.faults(tmp_path.resolve())]
    assert any(c == "BINDER-BOUND-007" and "legacy.txt" in p for p, c, _ in codes)
    assert any(c == "BINDER-BOUND-007" and "Unregistered rule file" in m for _, c, m in codes)
    assert any(c == "BINDER-BOUND-007" and "exempt_baselines" in m for _, c, m in codes)
    assert any(c == "BINDER-BOUND-007" and "must be a list" in m for _, c, m in codes)
    assert any(c == "BINDER-BOUND-007" and "dataset_provenance.typo_key" in m for _, c, m in codes)


# ---------------------------------------------------------------------------
# 3. StagedPartition & pre-commit escalation on every rule file
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("filename", ALL_ELEVEN_RULE_FILES)
def test_staged_partition_escalates_owning_scopes_for_each_rule_file(
    tmp_path: Path, filename: str
) -> None:
    books = tmp_path / "books"
    rule_file = books / "config" / "binder" / "rules" / filename
    rule_file.parent.mkdir(parents=True)
    rule_file.write_text("# rule\n", encoding="utf-8")

    part = StagedPartition.from_inputs(tmp_path, books, [rule_file])
    assert part.changed == {f"books/config/binder/rules/{filename}"}
    assert part.full_corpus is False

    escalated = {key for key, spec in SCOPE_SPECS.items() if part.includes(spec.escalate_on)}
    if filename == "bib_terms.yaml":
        # Specialized hook book-check-bib triggers directly on bib_terms.yaml
        cfg = yaml.safe_load((REPO_ROOT / ".pre-commit-config.yaml").read_text(encoding="utf-8"))
        hooks_by_id = {h["id"]: h for repo in cfg["repos"] for h in repo["hooks"]}
        assert re.search(hooks_by_id["book-check-bib"]["files"], f"books/config/binder/rules/{filename}")
    elif filename == "spelling_allowlist.yaml":
        # Opt-in default=False spelling checks declare spelling_allowlist.yaml
        assert "spelling_allowlist.yaml" in spelling_prose.CHECK.rule_file
        assert spelling_tikz.CHECK.rule_file == "spelling_allowlist.yaml"
    else:
        assert len(escalated) >= 1, f"{filename} did not escalate any default scope in SCOPE_SPECS"
        if filename == "prose_rules.yaml":
            assert {
                ("prose", "coined-nouns"),
                ("prose", "compound-prefix"),
                ("prose", "duplicate-words"),
                ("figures", "data-provenance"),
                ("figures", "cell-provenance"),
                ("sources", "case-studies"),
                ("footnotes", "silence-rule"),
            } <= escalated


def test_staged_partition_failsafe_escalates_unknown_rule_file_to_full_corpus(
    tmp_path: Path,
) -> None:
    books = tmp_path / "books"
    unknown_rule = books / "config" / "binder" / "rules" / "future_custom_rule.yaml"
    unknown_rule.parent.mkdir(parents=True)
    unknown_rule.write_text("schema_version: 1\nterms: []\n", encoding="utf-8")

    part = StagedPartition.from_inputs(tmp_path, books, [unknown_rule])
    assert part.full_corpus is True


def test_precommit_runner_escalates_terms_and_index_allowlist_end_to_end(
    tmp_path: Path, capsys
) -> None:
    books = tmp_path / "books"
    rules_dir = books / "config" / "binder" / "rules"
    rules_dir.mkdir(parents=True)
    ch = books / "vol1" / "01_intro" / "01_intro.qmd"
    ch.parent.mkdir(parents=True)
    ch.write_text(
        "# Introduction\n\n"
        "A tradeoff appears in pytorch. lowercase starts fail.\\index{Algorithm}\n",
        encoding="utf-8",
    )

    terms_rule = rules_dir / "terms.yaml"
    index_rule = rules_dir / "index_allowlist.yaml"
    terms_rule.write_text("# rule\n", encoding="utf-8")
    index_rule.write_text("# rule\n", encoding="utf-8")

    cmd = _make_validate_cmd(tmp_path)
    ok_mp = cmd.run(["pre-commit", "--group", "prose", str(terms_rule), "--json"])
    summary_mp = json.loads(capsys.readouterr().out)
    assert ok_mp is False
    by_name_mp = {r["name"]: r for r in summary_mp["runs"]}
    assert "spelling-dict" in by_name_mp
    assert by_name_mp["spelling-dict"]["files_checked"] == 1
    assert len(by_name_mp["spelling-dict"]["issues"]) >= 1

    ok_idx = cmd.run(
        ["pre-commit", "--group", "prose", "--group", "index", str(index_rule), "--json"]
    )
    summary_idx = json.loads(capsys.readouterr().out)
    assert ok_idx is False
    by_name_idx = {r["name"]: r for r in summary_idx["runs"]}
    assert "sentence-start" in by_name_idx
    assert "index-anti-patterns" in by_name_idx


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
    blocks = "books/config/shared/base/custom-numbered-blocks.yml"
    assert part.changed == {blocks}
    assert part.full_corpus is False
    assert SCOPE_SPECS[("markup", "callouts")].escalate_on == (blocks,)
    assert SCOPE_SPECS[("refs", "callout-ref-form")].escalate_on == (blocks,)
    assert SCOPE_SPECS[("refs", "callout-ref-case")].escalate_on == (blocks,)
    assert SCOPE_SPECS[("refs", "callout-ref-noun")].escalate_on == (blocks,)
    assert blocks in SCOPE_SPECS[("figures", "data-provenance")].escalate_on
    assert blocks in SCOPE_SPECS[("sources", "case-studies")].escalate_on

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
    assert {"callouts", "callout-ref-form"} <= set(by_name)
    assert by_name["callouts"]["files_checked"] == 1
    assert any(i["code"] == "unsupported_callout_type" for i in by_name["callouts"]["issues"])
    assert by_name["callout-ref-form"]["files_checked"] == 1
    assert len(by_name["callout-ref-form"]["issues"]) == 1


def test_precommit_config_matches_all_rule_files_and_bib_terms_triggers_bib_hook() -> None:
    cfg = yaml.safe_load((REPO_ROOT / ".pre-commit-config.yaml").read_text(encoding="utf-8"))
    hooks_by_id = {hook["id"]: hook for repo in cfg["repos"] for hook in repo["hooks"]}

    cli_re = re.compile(hooks_by_id["book-check-cli-contract"]["files"])
    chk_re = re.compile(hooks_by_id["book-check-all"]["files"])
    for fname in ALL_ELEVEN_RULE_FILES:
        rel = f"books/config/binder/rules/{fname}"
        assert cli_re.search(rel), f"book-check-cli-contract missed {rel}"
        if fname not in {"spelling_allowlist.yaml", "bib_terms.yaml"}:
            assert chk_re.search(rel), f"book-check-all missed {rel}"
    assert chk_re.search("books/config/shared/base/custom-numbered-blocks.yml")

    bib_re = re.compile(hooks_by_id["book-check-bib"]["files"])
    assert bib_re.search("books/config/binder/rules/bib_terms.yaml")


def test_round2_review_regressions_scripts_headline_numbers_prefixes_and_schema(
    tmp_path: Path,
) -> None:
    import shutil
    from binder.topics.check import Page
    from binder.topics.prose import compound_prefix, format as prose_format, spelling_dict, spelling_prose
    from binder.cli.core import heading_case

    # 1. Embedded <script> / <style>, URIs, and Unix paths are untouched by fix_terms
    doc = (
        "---\ntitle: Demo\n---\n\n"
        "<script>\nconst gpu = getDevice();\nrender({gpu});\n</script>\n\n"
        "<style>.gpu { color: red; }</style>\n\n"
        "Install /usr/local/cuda/bin and read s3://data/csv/train with JSON/protobuf.\n"
    )
    fixed = prose_format.fix_terms(doc)
    assert "const gpu = getDevice();" in fixed
    assert "render({gpu});" in fixed
    assert ".gpu { color: red; }" in fixed
    assert "/usr/local/cuda/bin" in fixed
    assert "s3://data/csv/train" in fixed
    assert "JSON/Protobuf" in fixed

    # 2. Standalone numbers in H1/H2 headlines count as clause boundaries, and trailing LaTeX commands stay intact
    assert heading_case.transform_headline_case("Scaling from 1 to 8") == "Scaling from 1 to 8"
    assert heading_case.transform_headline_case("Where We Go to") == "Where We Go To"
    assert heading_case.heading_changes("## GPU Training \\index{GPU}") == []
    assert heading_case.heading_changes("## GPU Training \\ref{sec-gpu}") == []
    assert heading_case.heading_changes("## Data and GPU {#sec-gpu} <!-- comment -->") == []
    assert heading_case.heading_changes("## p95 Latency and p50 Tail") == []
    assert heading_case.heading_changes("## k-Anonymity and k-Center in pJ/MAC") == []
    assert heading_case.heading_changes("## Training on [GPU](guides/(v1)/gpu)") == []
    assert heading_case.heading_changes("## GPU Transfer \\index{GPU!{PCIe} bandwidth}") == []
    assert heading_case.heading_changes("<script>\n# pytorch\n</script>\n$$\n# pytorch\n$$") == []
    assert heading_case.heading_changes("## A Look at \\alpha and \\href{gpu}{pytorch}") == []
    assert heading_case.heading_changes('## A Look at <a title="gpu > pytorch">link</a>') == [
        (
            1,
            '## A Look at <a title="gpu > pytorch">link</a>',
            '## A Look at <a title="gpu > pytorch">Link</a>',
        )
    ]
    assert heading_case.heading_changes("### used **GPU** and __cuda__") == [
        (1, "### used **GPU** and __cuda__", "### Used **GPU** and __CUDA__")
    ]
    assert heading_case.heading_changes(
        '## Using <span class="gpu">pytorch</span> on <a href="cuda">cuda</a>'
    ) == [
        (
            1,
            '## Using <span class="gpu">pytorch</span> on <a href="cuda">cuda</a>',
            '## Using <span class="gpu">PyTorch</span> on <a href="cuda">CUDA</a>',
        )
    ]
    assert heading_case.heading_changes(
        "## Using [pytorch examples](<models/gpu examples.md>)"
    ) == [
        (
            1,
            "## Using [pytorch examples](<models/gpu examples.md>)",
            "## Using [PyTorch Examples](<models/gpu examples.md>)",
        )
    ]
    assert heading_case.heading_changes(
        "## A Guide to [gpu-based][gpu] models"
    ) == [
        (
            1,
            "## A Guide to [gpu-based][gpu] models",
            "## A Guide to [GPU-Based][gpu] Models",
        )
    ]
    assert heading_case.heading_changes(
        "## Training on [pytorch](guides/(v1)/gpu)"
    ) == [
        (
            1,
            "## Training on [pytorch](guides/(v1)/gpu)",
            "## Training on [PyTorch](guides/(v1)/gpu)",
        )
    ]
    assert heading_case.heading_changes(
        "## Data From GPU {#sec-gpu} <!-- comment -->"
    ) == [
        (
            1,
            "## Data From GPU {#sec-gpu} <!-- comment -->",
            "## Data from GPU {#sec-gpu} <!-- comment -->",
        )
    ]
    assert heading_case.heading_changes("### Section title \\index{GPU}") == []
    # Ambiguous variant in heading: check flags both legal forms, apply refuses to guess
    assert heading_case.heading_changes("### Using lora for radio links") == [
        (1, "### Using lora for radio links", "### Using <LoRA|LoRa> for radio links")
    ]
    assert heading_case.heading_changes("### Using lora for radio links", for_apply=True) == []
    assert heading_case.heading_changes("### Using LoRa for radio links") == []
    assert heading_case.heading_changes("### Using ``gpu`` in code") == []

    # 2b. Inline `<script>`, multi-backtick & multiline code/math spans, nested list code, braced/single-quoted/multiline captions
    inline_script_doc = (
        "---\ntitle: |\n  ```\n---\n\n"
        "The `<script>` tag, ``gpu`` span, `title=\"gpu\"` literal, and `multi\ngpu` span load code.\n\n"
        "Underscore _pytorch_ and __gpu__ vs snake_case gpu_id.\n\n"
        "$$\n\\gpu + gpu = 1\n$$\n\n"
        "Index cross-ref\\index{gpu|see{GPU}} in pytorch prose.\n"
        'See <a href="#sec-gpu">pytorch</a> and [guide](guides/(v1)/gpu). Inline <script>const gpu = 1;</script>\n'
        "Quote `\\begin{tikzpicture}` and single-line \\begin{tikzpicture}\\node{gpu};\\end{tikzpicture} before pytorch.\n"
        "Wrapped link [Read](gpu/guide.qmd\n) and [guide][ref] before pytorch.\n\n"
        "[ref]: assets/gpu/overview.qmd\n\n"
        "- Example:\n\n"
        "    ~~~python\n"
        "    gpu = get_device()\n"
        "    print(gpu.name)\n"
        "    ~~~\n\n"
        "> ```python\n"
        "> gpu = 2\n"
        "> ```\n\n"
        "- ```python\n"
        "  gpu = 42\n"
        "  print(gpu)\n"
        "  ```\n\n"
        "After list fence: pytorch on [gpu doc](<models/gpu examples.md>).\n\n"
        "```text\n"
        "    ```\n"
        "gpu = 1\n"
        "- ```\n"
        "gpu = 2\n"
        "```\n\n"
        "- ```python\n"
        "  gpu = 3\n\n"
        "Top-level pytorch after unclosed list fence.\n\n"
        "> - Item\n\n"
        "    gpu = 4\n"
        "    print(gpu)\n\n"
        "- item\n"
        "  - example\n\n"
        "      cuda = 1\n\n"
        "- item\n"
        "    - ```python\n"
        "      cuda = 2\n"
        "      ```\n\n"
        "- list\n"
        "  ```\n"
        "  # pytorch\n"
        "  ```\n"
        "      pytorch\n\n"
        '## A Look at <a title="gpu > pytorch">link</a> and \\href{gpu}{pytorch}\n\n'
        "A bert-base-based, u-net-based, and t-sne-based pipeline.\n"
        "- list item\n\n"
        "        gpu = 1\n\n"
        '::: {#fig-multi\n  fig-cap="A\n  gpu plot"}\nBody.\n:::\n\n'
        '![A pytorch diagram](img.svg){fig-cap="Use {x} gpu."}\n'
        '![A pytorch diagram](img.svg){fig-cap="A\n  gpu caption"}\n\n'
        'The "pytorch" and “pytorch” baselines have non-zero weights.\n'
    )
    fixed_multi = prose_format.fix_terms(inline_script_doc)
    assert "``gpu``" in fixed_multi
    assert '`title="gpu"`' in fixed_multi
    assert "`multi\ngpu`" in fixed_multi
    assert "\\gpu + gpu = 1" in fixed_multi
    assert "Index cross-ref\\index{gpu|see{GPU}} in PyTorch prose." in fixed_multi
    assert (
        'See <a href="#sec-gpu">PyTorch</a> and [guide](guides/(v1)/gpu). Inline <script>const gpu = 1;</script>'
        in fixed_multi
    )
    assert (
        "Quote `\\begin{tikzpicture}` and single-line \\begin{tikzpicture}\\node{gpu};\\end{tikzpicture} before PyTorch."
        in fixed_multi
    )
    assert "Wrapped link [Read](gpu/guide.qmd\n) and [guide][ref] before PyTorch." in fixed_multi
    assert "[ref]: assets/gpu/overview.qmd" in fixed_multi
    assert "    gpu = get_device()" in fixed_multi
    assert "> gpu = 2" in fixed_multi
    assert "  gpu = 42\n  print(gpu)" in fixed_multi
    assert "After list fence: PyTorch on [GPU doc](<models/gpu examples.md>)." in fixed_multi
    assert "    ```\ngpu = 1\n- ```\ngpu = 2" in fixed_multi
    assert "  gpu = 3" in fixed_multi
    assert "Top-level PyTorch after unclosed list fence." in fixed_multi
    assert "Underscore _PyTorch_ and __GPU__ vs snake_case gpu_id." in fixed_multi
    assert "    gpu = 4\n    print(gpu)" in fixed_multi
    assert "      cuda = 1" in fixed_multi
    assert "      cuda = 2" in fixed_multi
    assert "  ```\n      pytorch\n" in fixed_multi
    assert '## A Look at <a title="gpu > pytorch">link</a> and \\href{gpu}{pytorch}' in fixed_multi
    assert "A BERT-Base-based, U-Net-based, and t-SNE-based pipeline." in fixed_multi
    assert heading_case.heading_changes("### A bert-base-based and t-sne-based pipeline") == [
        (
            1,
            "### A bert-base-based and t-sne-based pipeline",
            "### A BERT-Base-based and t-SNE-based pipeline",
        )
    ]
    assert heading_case.heading_changes("## A bert-base-based and t-sne-based Pipeline") == [
        (
            1,
            "## A bert-base-based and t-sne-based Pipeline",
            "## A BERT-Base-Based and t-SNE-Based Pipeline",
        )
    ]

    # Sentence-start check accepts canonical dotted/hyphenated/slashed lowercase-initial terms
    from binder.topics.prose import sentence_start as ss_mod

    ss_page = Page(
        "books/vol1/01_intro/01_intro.qmd",
        "It works. jax.grad returns a function. k-Anonymity and k-Center hold. pJ/MAC and p95 latency drop. nn.Module and torch.compile help.\n",
    )
    assert list(ss_mod.find(ss_page)) == []
    assert "        gpu = 1" in fixed_multi
    assert "  gpu plot\"}" in fixed_multi
    assert '![A PyTorch diagram](img.svg){fig-cap="Use {x} gpu."}' in fixed_multi
    assert '![A PyTorch diagram](img.svg){fig-cap="A\n  gpu caption"}' in fixed_multi
    assert 'The "PyTorch" and “PyTorch” baselines have nonzero weights.' in fixed_multi

    # Literal `title="gpu"` in backticks must NOT be flagged by spelling_dict, while single-quoted title='Using pytorch' and multiline #| fig-cap: | ARE flagged
    attr_edge_page = Page(
        "books/vol1/01_intro/01_intro.qmd",
        "Write `title=\"gpu\"` in docs.\n"
        "::: {.callout-note title='Using pytorch'}\nBody.\n:::\n"
        "```{python}\n#| fig-cap: |\n#|   Using pytorch on a gpu.\nplot()\n```\n",
    )
    edge_findings = list(spelling_dict.find(attr_edge_page))
    assert not any(f.line == 1 for f in edge_findings)
    assert any(f.line == 2 and f.suggestion == "pytorch → PyTorch" and "Edit manually" in f.message for f in edge_findings)
    assert any(f.line == 7 and f.suggestion == "pytorch → PyTorch" and "Edit manually" in f.message for f in edge_findings)
    assert any(f.line == 7 and f.suggestion == "gpu → GPU" and "Edit manually" in f.message for f in edge_findings)

    # 2c. Table rows are covered by spelling_dict while compound_prefix checks bold lowercase compounds and skips tables
    tbl_page = Page(
        "books/vol1/01_intro/01_intro.qmd",
        "| Col |\n|---|\n| non-zero weights |\n\nUse **non-zero** weights with **Open Pre-trained Transformer**.\n",
    )
    tbl_cp = [f.message for f in compound_prefix.find(tbl_page)]
    assert tbl_cp == ["non-zero -> nonzero"]
    tbl_sd = [f.suggestion for f in spelling_dict.find(tbl_page)]
    assert tbl_sd.count("non-zero → nonzero") == 2

    # 3. Auto-fix guidance distinguishes single-form prose from variants and attributes
    page = Page(
        "books/vol1/01_intro/01_intro.qmd",
        'Use pytorch and lora.\n::: {#fig-x fig-cap="Run pytorch"}\n:::\n',
    )
    findings = list(spelling_dict.find(page))
    msgs = {(f.line, f.suggestion): f.message for f in findings}
    assert "Auto-fix with" in msgs[(1, "pytorch → PyTorch")]
    assert "Edit manually" in msgs[(1, "lora → LoRA / LoRa")]
    assert "Edit manually" in msgs[(2, "pytorch → PyTorch")]

    # 4. pre-process, pre-processed, and pre-train are caught by compound_prefix
    cp_page = Page(
        "books/vol1/01_intro/01_intro.qmd",
        "We pre-process the data, then pre-processed it before we pre-train.\n",
    )
    cp_msgs = [f.message for f in compound_prefix.find(cp_page)]
    assert "pre-process -> preprocess" in cp_msgs
    assert "pre-processed -> preprocessed" in cp_msgs
    assert "pre-train -> pretrain" in cp_msgs

    # 5. spelling_prose masks \ref{...} label IDs
    passages = [txt for _, txt in spelling_prose._passages(r"See napkin math \ref{nbk-14-order-tradeoff}.")]
    assert all("tradeoff" not in p for p in passages)

    # 6. BINDER-BOUND-007 catches duplicate keys, missing registered files, non-strings, bad regexes, and terms invariants
    rules_dir = tmp_path / "books" / "config" / "binder" / "rules"
    rules_dir.mkdir(parents=True)
    for src in (REPO_ROOT / "books" / "config" / "binder" / "rules").glob("*.yaml"):
        shutil.copy2(src, rules_dir / src.name)
    (tmp_path / "books" / "config" / "binder" / "binder.yaml").write_text(
        "schema_version: 1\npaths:\n  rules_dir: books/config/binder/rules\n",
        encoding="utf-8",
    )
    assert list(project_file.faults(tmp_path.resolve())) == []

    # Delete a non-terms registered file -> caught
    (rules_dir / "prose_rules.yaml").unlink()
    faults_missing = list(project_file.faults(tmp_path.resolve()))
    assert any("prose_rules.yaml' is missing" in f.message for _, f in faults_missing)
    shutil.copy2(REPO_ROOT / "books" / "config" / "binder" / "rules" / "prose_rules.yaml", rules_dir / "prose_rules.yaml")

    # Duplicate YAML key -> caught
    (rules_dir / "spelling_allowlist.yaml").write_text(
        "schema_version: 1\nprose:\n  - alpha\nprose:\n  - beta\ntikz: []\n",
        encoding="utf-8",
    )
    faults_dup = list(project_file.faults(tmp_path.resolve()))
    assert any("duplicate YAML key" in f.message for _, f in faults_dup)

    # Non-string item (YAML 1.1 boolean NO -> False) + invalid regex + terms invariant violations
    (rules_dir / "spelling_allowlist.yaml").write_text(
        "schema_version: 1\nprose:\n  - NO\ntikz: []\n",
        encoding="utf-8",
    )
    (rules_dir / "mitpress_terms.yaml").write_text(
        'schema_version: 1\nspelling_terms:\n'
        '  - pattern: "[unclosed"\n    replacement: "x"\n'
        '  - pattern: "\\\\btradeoff\\\\b"\n    replacement: "trade-off\\\\1"\n'
        "exempt_patterns: []\n",
        encoding="utf-8",
    )
    (rules_dir / "terms.yaml").write_text(
        "schema_version: 1\n"
        "strict_case:\n  - PyTorch\n  - pytorch\n"
        "strict_plural_roots:\n  - MissingRoot\n"
        "variant_groups:\n  - [LoRA, DifferentWord]\n"
        "heading_preserve_only: []\n",
        encoding="utf-8",
    )
    faults_schema = [f.message for _, f in project_file.faults(tmp_path.resolve())]
    assert any("must be a non-empty string (got False)" in m for m in faults_schema)
    assert any("invalid regex" in m for m in faults_schema)
    assert any("invalid backreference" in m for m in faults_schema)
    assert any("Duplicate case-insensitive 'strict_case'" in m for m in faults_schema)
    assert any("absent from 'strict_case'" in m for m in faults_schema)
    assert any("distinct case variants of the same token" in m for m in faults_schema)

    # Unhashable YAML key ([a, b]) produces BINDER-BOUND-007 instead of uncaught TypeError
    (rules_dir / "spelling_allowlist.yaml").write_text(
        "schema_version: 1\n? [a, b]\n: bad\nprose: []\ntikz: []\n",
        encoding="utf-8",
    )
    # Empty schema_version-only registry is rejected by BINDER-BOUND-007
    (rules_dir / "spelling_allowlist.yaml").write_text(
        "schema_version: 1\n",
        encoding="utf-8",
    )
    faults_empty = [f.message for _, f in project_file.faults(tmp_path.resolve())]
    assert any("Missing required top-level key(s)" in m for m in faults_empty)

    # Importing the full topic registry parses zero rule YAML files at import time
    import subprocess
    import sys

    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "import binder.topics.registry, binder.cli.commands.validate; "
            "from binder.cli.core.rule_files import rule_data; "
            "assert rule_data.cache_info().currsize == 0, rule_data.cache_info()",
        ],
        cwd=REPO_ROOT,
        env={**__import__("os").environ, "PYTHONPATH": str(REPO_ROOT)},
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
