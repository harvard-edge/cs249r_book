"""Every GitHub Actions workflow carries a uniform, human-readable header block
and job stage banners, and its declared triggers, secrets/vars, and related
paths stay in sync with the executable YAML and repository tree.

See docs/WORKFLOWS.md for the canonical template.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[3]
WORKFLOW_DIR = ROOT / ".github" / "workflows"
WORKFLOW_PATHS = sorted(WORKFLOW_DIR.glob("*.yml"))

TOP_RULE = "# " + "=" * 77
SECTIONS = ("# Flow:", "# Triggers:", "# Writes to:", "# Requires:", "# Related:")
UPPER_SNAKE_RE = re.compile(r"\b[A-Z][A-Z0-9]*_[A-Z0-9_]+\b")
WORKFLOW_REF_RE = re.compile(r"\b([a-z0-9_][a-z0-9_-]*\.yml)\b")
SCRIPT_REF_RE = re.compile(r"(\.github/scripts/[A-Za-z0-9_./-]+)")


def _iter_yaml_strings(node: Any):
    """Yield every string value and key inside a parsed YAML tree (comments already stripped)."""
    if isinstance(node, str):
        yield node
    elif isinstance(node, dict):
        for k, v in node.items():
            if isinstance(k, str):
                yield k
            yield from _iter_yaml_strings(v)
    elif isinstance(node, list):
        for item in node:
            yield from _iter_yaml_strings(item)


def _split_top_header(lines: list[str]) -> tuple[list[str], list[str]]:
    """Return (header_comment_lines, remaining_body_lines) after line 1 `name:`."""
    assert len(lines) >= 10, "Workflow file is unexpectedly short"
    assert lines[0].startswith("name:"), f"Line 1 must be `name:`, got: {lines[0]!r}"
    assert lines[1] == "", f"Line 2 must be blank after `name:`, got: {lines[1]!r}"

    idx = 2
    header: list[str] = []
    while idx < len(lines) and lines[idx].startswith("#"):
        header.append(lines[idx])
        idx += 1
    return header, lines[idx:]


def _extract_section_blocks(header: list[str]) -> dict[str, list[str]]:
    """Parse canonical `# <Section>:` blocks inside the top banner."""
    positions: list[tuple[str, int]] = []
    for sec in SECTIONS:
        matches = [i for i, line in enumerate(header) if line.rstrip() == sec]
        assert len(matches) == 1, f"Expected section {sec!r} once in top banner, found {len(matches)}"
        positions.append((sec, matches[0]))

    indices = [pos for _, pos in positions]
    assert indices == sorted(indices), (
        f"Header sections out of canonical order {SECTIONS}: got positions {positions}"
    )

    blocks: dict[str, list[str]] = {}
    for idx_pos, (sec, start) in enumerate(positions):
        end = positions[idx_pos + 1][1] if idx_pos + 1 < len(positions) else len(header) - 1
        blocks[sec] = header[start + 1 : end]
    return blocks


def _extract_requires_subblock(req_lines: list[str], label: str) -> str:
    """Extract text belonging to `- <label>:` inside `# Requires:` (including wrapped lines)."""
    prefix = f"#   - {label}:"
    collected: list[str] = []
    capturing = False
    for line in req_lines:
        stripped = line.rstrip()
        if stripped.startswith(prefix):
            capturing = True
            collected.append(stripped[len(prefix) :])
        elif capturing:
            if stripped.startswith("#   - ") or stripped == "#":
                break
            if stripped.startswith("#    "):
                collected.append(stripped[5:].lstrip())
            else:
                break
    assert capturing, f"`# Requires:` must include a `{prefix}` bullet"
    return " ".join(collected)


@pytest.mark.parametrize("path", WORKFLOW_PATHS, ids=lambda p: p.name)
def test_top_banner_structure_and_sections(path: Path) -> None:
    lines = path.read_text(encoding="utf-8").splitlines()
    header, rest = _split_top_header(lines)

    assert len(header) >= 15, f"{path.name}: missing or incomplete top `# ===...===` header block"
    assert header[0] == TOP_RULE, f"{path.name}: line 3 must be `{TOP_RULE}`"
    assert re.match(r"^# \S.* — \S.*$", header[1]), (
        f"{path.name}: line 4 must be `# <Project/Scope> — <Plain-English role>`, got {header[1]!r}"
    )
    assert header[2] == TOP_RULE, f"{path.name}: line 5 must be `{TOP_RULE}`"
    assert header[-1] == TOP_RULE, f"{path.name}: top header must close with `{TOP_RULE}`"
    assert rest and rest[0] == "", f"{path.name}: leave a blank line after the closing top banner"

    first_section_idx = next(i for i, line in enumerate(header) if line.rstrip() == "# Flow:")
    summary_lines = [
        line for line in header[3:first_section_idx] if line.strip() not in ("#", "")
    ]
    assert summary_lines, f"{path.name}: include a 1-4 line summary paragraph above `# Flow:`"

    blocks = _extract_section_blocks(header)

    # `# Flow:` must start at 1 and number stages sequentially (1, 2, ..., N).
    flow_nums = [
        int(m.group(1))
        for line in blocks["# Flow:"]
        if (m := re.match(r"^#   (\d+)\.\s+\S", line))
    ]
    assert flow_nums, f"{path.name}: `# Flow:` must have numbered stages (`#   1. ...`)"
    assert flow_nums == list(range(1, len(flow_nums) + 1)), (
        f"{path.name}: `# Flow:` stages must be numbered sequentially 1..N, got {flow_nums}"
    )

    for bullet_sec in ("# Triggers:", "# Writes to:", "# Related:"):
        assert any(line.startswith("#   - ") for line in blocks[bullet_sec]), (
            f"{path.name}: `{bullet_sec}` must contain at least one `#   - ...` bullet"
        )

    # `# Requires:` must include Secrets, Vars, and Container bullets.
    for req_label in ("Secrets", "Vars", "Container"):
        val = _extract_requires_subblock(blocks["# Requires:"], req_label).strip()
        assert val, f"{path.name}: `# Requires: -> - {req_label}:` must not be empty"


@pytest.mark.parametrize("path", WORKFLOW_PATHS, ids=lambda p: p.name)
def test_triggers_secrets_vars_and_related_paths_match_yaml(path: Path) -> None:
    text = path.read_text(encoding="utf-8")
    parsed = yaml.safe_load(text) or {}
    lines = text.splitlines()
    header, _ = _split_top_header(lines)
    blocks = _extract_section_blocks(header)

    # 1. Every `on:` event key in YAML is documented in `# Triggers:`.
    raw_on = parsed.get(True) if True in parsed else parsed.get("on")
    if isinstance(raw_on, dict):
        on_keys = set(raw_on.keys())
    elif isinstance(raw_on, list):
        on_keys = set(raw_on)
    elif isinstance(raw_on, str):
        on_keys = {raw_on}
    else:
        on_keys = set()
    triggers_text = "\n".join(blocks["# Triggers:"])
    missing_triggers = [ev for ev in sorted(on_keys) if not re.search(rf"\b{re.escape(str(ev))}\b", triggers_text)]
    assert not missing_triggers, (
        f"{path.name}: `# Triggers:` is missing YAML `on:` event(s): {missing_triggers}"
    )

    # 2. Bidirectional sync of `secrets.<S>` and `vars.<V>` via parsed YAML AST.
    yaml_strings = "\n".join(_iter_yaml_strings(parsed))
    used_secrets = set(re.findall(r"\bsecrets\.([A-Za-z0-9_]+)\b", yaml_strings)) - {"GITHUB_TOKEN"}
    used_vars = set(re.findall(r"\bvars\.([A-Za-z0-9_]+)\b", yaml_strings))

    secrets_doc = _extract_requires_subblock(blocks["# Requires:"], "Secrets")
    vars_doc = _extract_requires_subblock(blocks["# Requires:"], "Vars")

    documented_secrets = set(UPPER_SNAKE_RE.findall(secrets_doc)) - {"GITHUB_TOKEN"}
    documented_vars = set(UPPER_SNAKE_RE.findall(vars_doc))

    assert documented_secrets == used_secrets, (
        f"{path.name}: `# Requires: -> - Secrets:` lists {sorted(documented_secrets)}, "
        f"but YAML references {sorted(used_secrets)}"
    )
    assert documented_vars == used_vars, (
        f"{path.name}: `# Requires: -> - Vars:` lists {sorted(documented_vars)}, "
        f"but YAML references {sorted(used_vars)}"
    )

    # 3. Every workflow `.yml` and `.github/scripts/...` path named in `# Related:` exists.
    related_text = "\n".join(blocks["# Related:"])
    for wf_ref in WORKFLOW_REF_RE.findall(related_text):
        if "*" in wf_ref:
            continue
        assert (WORKFLOW_DIR / wf_ref).exists(), (
            f"{path.name}: `# Related:` references non-existent workflow `{wf_ref}`"
        )
    for script_ref in SCRIPT_REF_RE.findall(related_text):
        cleaned = script_ref.rstrip(".,;:)")
        if "*" in cleaned:
            continue
        assert (ROOT / cleaned).exists(), (
            f"{path.name}: `# Related:` references non-existent path `{cleaned}`"
        )


EXPR_RE = re.compile(r"\$\{\{(.*?)\}\}", re.S)
VAR_FALLBACK_RE = re.compile(r"\bvars\.[A-Za-z0-9_]+\s*\|\|\s*(?:'[^']*'|\"[^\"]*\")")


@pytest.mark.parametrize("path", WORKFLOW_PATHS, ids=lambda p: p.name)
def test_workflow_permissions_timeouts_fallbacks_and_retention(path: Path) -> None:
    text = path.read_text(encoding="utf-8")
    parsed = yaml.safe_load(text) or {}

    # 1. Every workflow must declare explicit top-level `permissions:`.
    assert "permissions" in parsed, (
        f"{path.name}: must declare explicit top-level `permissions:` (least-privilege default)"
    )

    # 2. Every non-reusable job must declare `timeout-minutes:`, and every
    #    `actions/upload-artifact` step with `retention-days` must stay <= 30.
    jobs = parsed.get("jobs") or {}
    for job_id, job_cfg in jobs.items():
        if not isinstance(job_cfg, dict):
            continue
        if "uses" not in job_cfg:
            assert "timeout-minutes" in job_cfg, (
                f"{path.name}: job `{job_id}` must declare explicit `timeout-minutes:`"
            )
        for step in job_cfg.get("steps") or []:
            if not isinstance(step, dict):
                continue
            uses = str(step.get("uses") or "")
            with_cfg = step.get("with") or {}
            if "actions/upload-artifact" in uses and isinstance(with_cfg, dict) and "retention-days" in with_cfg:
                days = int(with_cfg["retention-days"])
                assert 1 <= days <= 30, (
                    f"{path.name}: job `{job_id}` upload-artifact `retention-days: {days}` "
                    f"exceeds repository limit of 30 days"
                )

    # 3. Every `${{ ... vars.NAME ... }}` expression (and any bare `if:` condition)
    #    must provide an explicit `|| 'fallback'` literal.
    for val in _iter_yaml_strings(parsed):
        for match in EXPR_RE.finditer(val):
            expr = match.group(1).strip()
            if "vars." not in expr:
                continue
            var_tokens = re.findall(r"\bvars\.[A-Za-z0-9_]+\b", expr)
            fallback_tokens = VAR_FALLBACK_RE.findall(expr)
            assert len(fallback_tokens) == len(var_tokens), (
                f"{path.name}: `${{{{ {expr} }}}}` uses `vars.*` without an explicit "
                f"`|| 'fallback'` literal (see docs/CI-VARIABLES.md)"
            )
    if_exprs: list[str] = []
    for job_cfg in jobs.values():
        if isinstance(job_cfg, dict):
            if isinstance(job_cfg.get("if"), str):
                if_exprs.append(job_cfg["if"])
            for step in job_cfg.get("steps") or []:
                if isinstance(step, dict) and isinstance(step.get("if"), str):
                    if_exprs.append(step["if"])
    for raw_if in if_exprs:
        unwrapped_if = EXPR_RE.sub("", raw_if)
        if re.search(r"\bvars\.[A-Za-z0-9_]+\b", unwrapped_if):
            var_tokens = re.findall(r"\bvars\.[A-Za-z0-9_]+\b", unwrapped_if)
            fallback_tokens = VAR_FALLBACK_RE.findall(unwrapped_if)
            assert len(fallback_tokens) == len(var_tokens), (
                f"{path.name}: `if: {raw_if.strip()}` uses `vars.*` without an explicit "
                f"`|| 'fallback'` literal (see docs/CI-VARIABLES.md)"
            )


ISSUE_TEMPLATE_DIR = ROOT / ".github" / "ISSUE_TEMPLATE"
ISSUE_FORM_PATHS = sorted(
    p for p in ISSUE_TEMPLATE_DIR.glob("*.yml") if p.name != "config.yml"
)


@pytest.mark.parametrize("path", ISSUE_FORM_PATHS, ids=lambda p: p.name)
def test_issue_form_templates_match_github_schema(path: Path) -> None:
    parsed = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    assert "about" not in parsed, (
        f"{path.name}: GitHub YAML issue forms require `description:`, not `about:`"
    )
    for key in ("name", "description", "body"):
        assert parsed.get(key), f"{path.name}: missing required YAML issue form key `{key}:`"
    assert isinstance(parsed["body"], list) and parsed["body"], (
        f"{path.name}: `body:` must be a non-empty list of form elements"
    )


@pytest.mark.parametrize("path", WORKFLOW_PATHS, ids=lambda p: p.name)
def test_multi_job_workflows_have_stage_banners(path: Path) -> None:
    text = path.read_text(encoding="utf-8")
    parsed = yaml.safe_load(text) or {}
    jobs = list((parsed.get("jobs") or {}).keys())
    if len(jobs) < 2:
        return

    lines = text.splitlines()
    jobs_line_idx = next(i for i, line in enumerate(lines) if line.startswith("jobs:"))
    job_key_indices: dict[str, int] = {}
    for i in range(jobs_line_idx + 1, len(lines)):
        line = lines[i]
        if line and not line.startswith(" ") and not line.startswith("#"):
            break
        m = re.match(r"^  ([A-Za-z0-9_-]+):\s*(?:#.*)?$", line)
        if m and m.group(1) in jobs:
            job_key_indices[m.group(1)] = i

    for job_id in jobs:
        assert job_id in job_key_indices, f"{path.name}: could not locate job `{job_id}:` under `jobs:`"
        idx = job_key_indices[job_id] - 1
        preceding_comments: list[str] = []
        while idx > jobs_line_idx and (lines[idx].strip().startswith("#") or lines[idx].strip() == ""):
            if lines[idx].strip() == "" and preceding_comments:
                break
            if lines[idx].strip().startswith("#"):
                preceding_comments.append(lines[idx])
            idx -= 1
        preceding_comments.reverse()
        rule_lines = [c for c in preceding_comments if re.match(r"^  # ={65,}$", c)]
        stage_title_lines = [c for c in preceding_comments if re.match(r"^  # Stage\s+\S.*$", c)]
        assert len(rule_lines) >= 2 and stage_title_lines, (
            f"{path.name}: job `{job_id}` in multi-job workflow ({len(jobs)} jobs) "
            f"must be preceded by a 3-line `  # ===...===` / `  # Stage ...` / `  # ===...===` banner"
        )
