"""Contract tests for the Binder VS Code extension (``binder/vscode-ext/``)."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from binder.cli.core.pdf import PDF_BY_VOLUME

REPO_ROOT = Path(__file__).resolve().parents[2]
VSCODE_EXT_DIR = REPO_ROOT / "binder" / "vscode-ext"
PRECOMMIT_CONFIG = REPO_ROOT / ".pre-commit-config.yaml"


def _load_precommit_hooks() -> dict[str, dict]:
    """Return {hook_id_or_alias: hook_dict} for every hook in ``.pre-commit-config.yaml``."""
    raw = yaml.safe_load(PRECOMMIT_CONFIG.read_text(encoding="utf-8"))
    hooks: dict[str, dict] = {}
    for repo in raw.get("repos", []):
        for hook in repo.get("hooks", []):
            hid = hook.get("id")
            alias = hook.get("alias")
            run_id = alias or hid
            if run_id and run_id not in hooks:
                hooks[run_id] = hook
            if hid and hid not in hooks:
                hooks[hid] = hook
    return hooks


def _extract_ts_block(text: str, export_name: str) -> str:
    match = re.search(
        rf"export const {re.escape(export_name)}\b[^=]*=\s*\[(.*?)\];",
        text,
        re.DOTALL,
    )
    assert match is not None, f"Could not find exported array {export_name}"
    return match.group(1)


def test_constants_and_tree_provider_hooks_exist_and_respect_manual_stage():
    live_hooks = _load_precommit_hooks()
    constants_text = (VSCODE_EXT_DIR / "src" / "constants.ts").read_text(encoding="utf-8")
    tree_text = (
        VSCODE_EXT_DIR / "src" / "providers" / "precommitTreeProvider.ts"
    ).read_text(encoding="utf-8")

    for block_name in ("PRECOMMIT_CHECK_HOOKS", "PRECOMMIT_FIXER_HOOKS"):
        block = _extract_ts_block(constants_text, block_name)
        entries = re.findall(
            r"\{\s*id:\s*'([^']+)'[^}]*command:\s*'([^']+)'\s*\}",
            block,
        )
        assert entries, f"{block_name} must not be empty"
        for hook_id, cmd in entries:
            assert hook_id in live_hooks, f"{block_name} references unknown hook id {hook_id!r}"
            stages = live_hooks[hook_id].get("stages") or []
            if stages == ["manual"]:
                assert "--hook-stage manual" in cmd, (
                    f"Manual-stage hook {hook_id!r} command must include '--hook-stage manual': {cmd}"
                )

    qmd_fixers_block = _extract_ts_block(constants_text, "PRECOMMIT_QMD_FILE_FIXERS")
    fixer_hook_ids = re.findall(r"hookId:\s*'([^']+)'", qmd_fixers_block)
    assert fixer_hook_ids
    for hook_id in fixer_hook_ids:
        assert hook_id in live_hooks, f"PRECOMMIT_QMD_FILE_FIXERS references unknown hook id {hook_id!r}"

    # Tree provider current-file formatter button uses consolidated book-format-all fallback
    assert "book-prettify-pipe-tables" not in tree_text
    assert "book-format-tables-prettify" not in tree_text
    assert "'book-format-all'" in tree_text
    assert "book-format-all" in live_hooks


def test_precommit_config_ts_parser_via_node():
    node = shutil.which("node")
    if not node:
        pytest.skip("node not installed")

    script = r"""
const assert = require('assert');
const { loadPrecommitConfig, parsePrecommitConfigYaml } = require('./binder/vscode-ext/src/utils/precommitConfig.ts');

// 1. Live .pre-commit-config.yaml
const live = loadPrecommitConfig('.');
assert(live !== null, 'loadPrecommitConfig returned null');
assert(live.checkHooks.length > 0, 'expected checkHooks');
assert(live.fixerHooks.length > 0, 'expected fixerHooks');
assert(live.qmdFileFixers.length > 0, 'expected qmdFileFixers');
const cleanup = live.fixerHooks.find(h => h.id === 'book-cleanup-artifacts');
assert(cleanup, 'expected book-cleanup-artifacts in fixerHooks');
assert(cleanup.command.includes('--hook-stage manual'), 'manual flag missing on cleanup hook');
const liveBibtexTidy = live.fixerHooks.find(h => h.id === 'bibtex-tidy');
const liveBibtexTidyCitation = live.fixerHooks.find(h => h.id === 'bibtex-tidy-citation');
assert(liveBibtexTidy, 'expected bibtex-tidy in live fixerHooks');
assert.strictEqual(liveBibtexTidy.command, 'pre-commit run bibtex-tidy --all-files');
assert(liveBibtexTidyCitation, 'expected bibtex-tidy-citation alias in live fixerHooks');
assert.strictEqual(liveBibtexTidyCitation.command, 'pre-commit run bibtex-tidy-citation --all-files');
assert(liveBibtexTidyCitation.label.includes('CITATION.bib'), 'expected CITATION.bib label on bibtex-tidy-citation');
assert.strictEqual(
  live.fixerHooks.filter(h => h.id.startsWith('bibtex-tidy')).length,
  2,
  'expected exactly two distinct bibtex-tidy fixer entries in live config',
);

// 2. Synthetic consolidated-hook YAML fixture (matches Design Spec 01 §2.6)
const syntheticYaml = `
repos:
  - repo: https://github.com/FlamingTempura/bibtex-tidy
    rev: v1.14.0
    hooks:
      - id: bibtex-tidy
        name: "Bib: Tidy bibtex files"
      - id: bibtex-tidy
        alias: bibtex-tidy-citation
        name: "Bib: Tidy CITATION.bib"
      - id: bibtex-tidy
        alias: bibtex-tidy-citation
        name: "Bib: Duplicate alias entry should be dropped"
      - id: bibtex-tidy
        name: "Bib: Duplicate unaliased id should be dropped"
  - repo: local
    hooks:
      - id: book-check-all
        name: "Book: run all chapter, figure, notation, code, and style checks"
        pass_filenames: true
        require_serial: true
        files: >-
          ^(books/.*\\.qmd|books/.*_concepts\\.yml)$
          name: fake
          alias: fake-alias
          stages: [manual]
          - id: book-check-fake
      - id: book-format-all
        name: "Book: format QMD (#lst- and pipe tables)"
        pass_filenames: true
        require_serial: true
        files: ^books/.*\\.qmd$
      - id: book-cleanup-artifacts
        name: "Book: Clean artifacts"
        pass_filenames: false
        stages: [manual]
      - id: book-check-rendered-currency
        name: "Book: check rendered currency"
        pass_filenames: false
        stages:
        - manual
`;
const parsed = parsePrecommitConfigYaml(syntheticYaml);
const syntheticBibtexTidy = parsed.fixerHooks.filter(h => h.id.startsWith('bibtex-tidy'));
assert.strictEqual(
  syntheticBibtexTidy.length,
  2,
  'hooks with distinct effective runnable ids (id vs alias) must be preserved while duplicate runnable ids are dropped',
);
assert.deepStrictEqual(
  syntheticBibtexTidy.map(h => h.id),
  ['bibtex-tidy', 'bibtex-tidy-citation'],
);
assert.deepStrictEqual(
  syntheticBibtexTidy.map(h => h.command),
  [
    'pre-commit run bibtex-tidy --all-files',
    'pre-commit run bibtex-tidy-citation --all-files',
  ],
);
assert.deepStrictEqual(
  syntheticBibtexTidy.map(h => h.label),
  ['Bib: Tidy bibtex files', 'Bib: Tidy CITATION.bib'],
);
const batched = parsed.checkHooks.find(h => h.id === 'book-check-all');
assert(batched, 'consolidated book-check-all hook not discovered');
assert.strictEqual(batched.label, 'Book: run all chapter, figure, notation, code, and style checks');
assert.strictEqual(batched.command, 'pre-commit run book-check-all --all-files', 'block-scalar stages line leaked into hook');
assert(!parsed.checkHooks.some(h => h.id === 'book-check-fake'), 'block-scalar - id line spawned bogus hook');
const fmtAll = parsed.fixerHooks.find(h => h.id === 'book-format-all');
assert(fmtAll, 'consolidated book-format-all hook not discovered');
assert.strictEqual(fmtAll.label, 'Book: format QMD (#lst- and pipe tables)', 'hash inside quotes truncated');
assert.strictEqual(parsed.qmdFileFixers.map(f => f.hookId).join(','), 'book-format-all');
const manual = parsed.fixerHooks.find(h => h.id === 'book-cleanup-artifacts');
assert.strictEqual(manual.command, 'pre-commit run --hook-stage manual book-cleanup-artifacts --all-files');
const zeroIndentManual = parsed.checkHooks.find(h => h.id === 'book-check-rendered-currency');
assert(zeroIndentManual, 'book-check-rendered-currency hook missing');
assert.strictEqual(
  zeroIndentManual.command,
  'pre-commit run --hook-stage manual book-check-rendered-currency --all-files',
  'zero-indented stages sequence item not parsed'
);
console.log(JSON.stringify({ ok: true, liveChecks: live.checkHooks.length, liveFixers: live.fixerHooks.length }));
"""
    proc = subprocess.run(
        [node, "-e", script],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Node precommitConfig.ts test failed:\n{proc.stdout}\n{proc.stderr}"
    data = json.loads(proc.stdout.strip().splitlines()[-1])
    assert data["ok"] is True


def test_four_volume_types_and_pdf_filenames_match_core_pdf():
    types_text = (VSCODE_EXT_DIR / "src" / "types.ts").read_text(encoding="utf-8")
    vol_match = re.search(r"export type VolumeId\s*=\s*([^;]+);", types_text)
    assert vol_match is not None
    for vol in ("'vol1'", "'vol2'", "'vol3'", "'vol4'"):
        assert vol in vol_match.group(1)
    assert "export const VOLUME_IDS" in types_text
    assert "export const VOLUME_LABELS" in types_text

    build_cmds_text = (VSCODE_EXT_DIR / "src" / "commands" / "buildCommands.ts").read_text(encoding="utf-8")
    pdf_block = re.search(
        r"const PDF_FILENAMES\s*:\s*Record<VolumeId,\s*string>\s*=\s*\{(.*?)\};",
        build_cmds_text,
        re.DOTALL,
    )
    assert pdf_block is not None
    parsed_map = dict(re.findall(r"(vol[1-4])\s*:\s*'([^']+)'", pdf_block.group(1)))
    assert set(parsed_map.keys()) == {"vol1", "vol2", "vol3", "vol4"}
    for vol, filename in parsed_map.items():
        assert filename == PDF_BY_VOLUME[vol]


def test_check_actions_cover_all_validate_command_groups():
    binder_dir = str(REPO_ROOT / "binder")
    cli_dir = str(REPO_ROOT / "binder" / "cli")
    for p in (binder_dir, cli_dir):
        if p not in sys.path:
            sys.path.insert(0, p)
    from cli.commands.validate import ValidateCommand

    constants_text = (VSCODE_EXT_DIR / "src" / "constants.ts").read_text(encoding="utf-8")
    block = _extract_ts_block(constants_text, "CHECK_ACTIONS")
    commands = set(re.findall(r"command:\s*'([^']+)'", block))

    assert "./binder/binder check all" in commands
    missing = [
        group
        for group in ValidateCommand.GROUPS
        if f"./binder/binder check {group}" not in commands
    ]
    assert missing == [], f"CHECK_ACTIONS missing ValidateCommand.GROUPS: {missing}"


def test_workspace_regex_matches_four_volumes_under_books():
    ws_text = (VSCODE_EXT_DIR / "src" / "utils" / "workspace.ts").read_text(encoding="utf-8")
    assert "contents\\/(vol[12])" not in ws_text
    match = re.search(r"uri\.fsPath\.match\(/(.+?)/([a-z]*)\)", ws_text)
    assert match is not None, "Could not find parseQmdFile regex in workspace.ts"
    pattern = re.compile(match.group(1), re.IGNORECASE if "i" in match.group(2) else 0)
    for vol in ("vol1", "vol2", "vol3", "vol4"):
        sample = f"/repo/books/{vol}/01_chapter/01_chapter.qmd"
        m = pattern.search(sample)
        assert m is not None, f"workspace.ts regex failed on {sample}"
        assert m.group(1).lower() == vol


def test_no_stale_book_paths_and_smoke_script_valid():
    stale_tokens = (
        "book/vscode-ext",
        "contains book/",
        "book-prettify-pipe-tables",
        "./binder/binder ${format} reset",
        "binder/tools/scripts/publish/mit-press-release.sh",
    )
    files_to_scan = [
        *sorted((VSCODE_EXT_DIR / "src").rglob("*.ts")),
        VSCODE_EXT_DIR / "scripts" / "smoke_extension_ux.py",
    ]
    hits: list[str] = []
    for path in files_to_scan:
        content = path.read_text(encoding="utf-8")
        for tok in stale_tokens:
            if tok in content:
                hits.append(f"{path.relative_to(REPO_ROOT)}: {tok}")
    assert hits == [], f"Stale VS Code extension strings found: {hits}"

    constants_text = (VSCODE_EXT_DIR / "src" / "constants.ts").read_text(encoding="utf-8")
    publish_block = _extract_ts_block(constants_text, "PUBLISH_ACTIONS")
    for script_rel in re.findall(r"command:\s*'bash\s+([^\s']+)", publish_block):
        assert (REPO_ROOT / script_rel).is_file(), f"Missing PUBLISH_ACTIONS script: {script_rel}"

    smoke_script = VSCODE_EXT_DIR / "scripts" / "smoke_extension_ux.py"
    smoke_text = smoke_script.read_text(encoding="utf-8")
    compile(smoke_text, str(smoke_script), "exec")

    sample_m = re.search(r'sample_file\s*=\s*"([^"]+)"', smoke_text)
    assert sample_m is not None
    assert (REPO_ROOT / sample_m.group(1)).is_file(), f"Missing smoke sample_file: {sample_m.group(1)}"

    const_m = re.search(r'constants_file\s*=\s*repo_root\s*/\s*"([^"]+)"', smoke_text)
    assert const_m is not None
    assert (REPO_ROOT / const_m.group(1)).is_file(), f"Missing smoke constants_file: {const_m.group(1)}"


def test_section_id_and_xref_commands_use_active_editor_volume():
    ext_text = (VSCODE_EXT_DIR / "src" / "extension.ts").read_text(encoding="utf-8")
    assert "parseQmdFile" in ext_text
    assert "'./binder/binder check headers --vol1'" not in ext_text
    assert "'./binder/binder check labels --scope orphans --vol1'" not in ext_text

    verify_match = re.search(
        r"registerCommand\('mlsysbook\.verifySectionIds'.*?runInVisibleTerminal\((.*?)\);",
        ext_text,
        re.DOTALL,
    )
    assert verify_match is not None
    assert "./binder/binder check headers ${" in verify_match.group(1)

    xref_match = re.search(
        r"registerCommand\('mlsysbook\.validateCrossReferences'.*?runInVisibleTerminal\((.*?)\);",
        ext_text,
        re.DOTALL,
    )
    assert xref_match is not None
    assert "./binder/binder check labels --scope orphans ${" in xref_match.group(1)
