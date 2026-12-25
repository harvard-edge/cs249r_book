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
RETIRED_TOOLCHAIN_VARS = {"PYTHON_VERSION", "NODE_VERSION"}
OPTIONAL_VARS = {"CLOUDFLARE_ZONE_ID"}
ALLOWED_PYTHON_311_WORKFLOWS = {
    "mlsysim-pypi-publish.yml",
    "tinytorch-publish-live.yml",
    "tinytorch-validate-dev.yml",
}
ALLOWED_NODE_24_WORKFLOWS = {
    "binder-validate-dev.yml",
    "mlsysim-validate-dev.yml",
}
EARLY_PREFLIGHT_JOBS: dict[str, tuple[str, set[str]]] = {
    "book-publish-live.yml": ("validate-inputs", {"PRODUCTION_DOMAIN", "VOL1_DEPLOY_PATH", "VOL2_DEPLOY_PATH"}),
    "tinytorch-publish-live.yml": ("validate-inputs", {"DEV_TINYTORCH_PATH", "PRODUCTION_DOMAIN"}),
    "slides-publish-live.yml": ("build-pdfs", {"DEV_SLIDES_PATH", "PRODUCTION_DOMAIN"}),
    "studysheets-publish-live.yml": ("build", {"DEV_STUDYSHEETS_PATH", "PRODUCTION_DOMAIN"}),
}


def _find_vars_in_node(node: Any) -> set[str]:
    return set(re.findall(r"\bvars\.([A-Za-z0-9_]+)\b", "\n".join(_iter_yaml_strings(node))))


def _non_comment_shell_lines(script: str) -> str:
    return "\n".join(
        line for line in script.splitlines() if not line.lstrip().startswith("#")
    )


@pytest.mark.parametrize("path", WORKFLOW_PATHS, ids=lambda p: p.name)
def test_workflow_permissions_timeouts_vars_and_retention(path: Path) -> None:
    text = path.read_text(encoding="utf-8")
    parsed = yaml.safe_load(text) or {}

    # 1. Every workflow must declare explicit top-level `permissions:`.
    assert "permissions" in parsed, (
        f"{path.name}: must declare explicit top-level `permissions:` (least-privilege default)"
    )

    # 2. Toolchain versions live in Git ('3.12' and '22'), never in `vars.*`,
    #    and `vars.*` expressions must NEVER carry `||` fallbacks, bracket access,
    #    or `toJSON(vars)`.
    for val in _iter_yaml_strings(parsed):
        for match in EXPR_RE.finditer(val):
            expr = match.group(1).strip()
            assert not re.search(r"\bvars\s*\[", expr), (
                f"{path.name}: `${{{{ {expr} }}}}` uses bracket `vars[...]` syntax; use `vars.NAME`"
            )
            assert not re.search(r"\btoJSON\s*\(\s*vars\s*\)", expr, re.I), (
                f"{path.name}: `${{{{ {expr} }}}}` dumps whole `vars` context"
            )
            if "vars." not in expr:
                continue
            used = set(re.findall(r"\bvars\.([A-Za-z0-9_]+)\b", expr))
            retired_hit = used & RETIRED_TOOLCHAIN_VARS
            assert not retired_hit, (
                f"{path.name}: `${{{{ {expr} }}}}` references retired toolchain var(s) "
                f"{sorted(retired_hit)}; pin '3.12' / '22' directly in Git (see docs/CI-VARIABLES.md)"
            )
            assert "||" not in expr, (
                f"{path.name}: `${{{{ {expr} }}}}` uses `||` alongside `vars.*`; "
                f"remove fallbacks and fail fast at job start instead (see docs/CI-VARIABLES.md)"
            )

    top_env = parsed.get("env") if isinstance(parsed.get("env"), dict) else {}
    for env_k, env_v in top_env.items():
        if env_k == "PYTHON_VERSION":
            assert isinstance(env_v, str) and env_v == "3.12", (
                f"{path.name}: top-level `env.PYTHON_VERSION` must be quoted string '3.12', got {env_v!r}"
            )
        elif env_k in ("NODE_VERSION", "WORKER_NODE_VERSION"):
            assert isinstance(env_v, str) and env_v == "22", (
                f"{path.name}: top-level `env.{env_k}` must be quoted string '22', got {env_v!r}"
            )

    top_required_vars = _find_vars_in_node(top_env) - OPTIONAL_VARS

    # 3. Check every non-reusable job: `timeout-minutes:`, `retention-days <= 30`,
    #    no escaped `\"${{` quotes in `run:` scripts, canonical quoted Python/Node
    #    toolchain versions, unwrapped `if:` checks, and Step 0 fail-fast
    #    `: "${VAR:?...}"` + format/subpath verification for required `vars.*`.
    jobs = parsed.get("jobs") or {}
    if_exprs: list[str] = []
    for job_id, job_cfg in jobs.items():
        if not isinstance(job_cfg, dict):
            continue
        if isinstance(job_cfg.get("if"), str):
            job_if = job_cfg["if"]
            if_exprs.append(job_if)
            job_if_vars = set(re.findall(r"\bvars\.([A-Za-z0-9_]+)\b", job_if)) - OPTIONAL_VARS
            assert not job_if_vars, (
                f"{path.name}: job `{job_id}` references required vars {sorted(job_if_vars)} in job `if:`; "
                f"an unset var would silently skip the job before Step 0 runs"
            )
        if "uses" in job_cfg:
            continue

        assert "timeout-minutes" in job_cfg, (
            f"{path.name}: job `{job_id}` must declare explicit `timeout-minutes:`"
        )

        job_env = job_cfg.get("env") if isinstance(job_cfg.get("env"), dict) else {}
        for env_k, env_v in job_env.items():
            if env_k == "PYTHON_VERSION":
                assert isinstance(env_v, str) and env_v == "3.12", (
                    f"{path.name}: job `{job_id}` `env.PYTHON_VERSION` must be quoted string '3.12', got {env_v!r}"
                )
            elif env_k in ("NODE_VERSION", "WORKER_NODE_VERSION"):
                assert isinstance(env_v, str) and env_v == "22", (
                    f"{path.name}: job `{job_id}` `env.{env_k}` must be quoted string '22', got {env_v!r}"
                )

        defined_env_keys = set(top_env.keys()) | set(job_env.keys())

        steps = job_cfg.get("steps") or []
        for step in steps:
            if not isinstance(step, dict):
                continue
            if isinstance(step.get("if"), str):
                if_exprs.append(step["if"])
            if isinstance(step.get("run"), str):
                assert r'\"${{' not in step["run"], (
                    f"{path.name}: job `{job_id}` has literal `\\\"${{{{` in a `run:` block scalar"
                )
            uses = str(step.get("uses") or "")
            with_cfg = step.get("with") if isinstance(step.get("with"), dict) else {}
            step_env = step.get("env") if isinstance(step.get("env"), dict) else {}

            if "actions/upload-artifact" in uses and "retention-days" in with_cfg:
                days = int(with_cfg["retention-days"])
                assert 1 <= days <= 30, (
                    f"{path.name}: job `{job_id}` upload-artifact `retention-days: {days}` "
                    f"exceeds repository limit of 30 days"
                )

            if "actions/setup-python" in uses:
                assert "python-version" in with_cfg and "python-version-file" not in with_cfg, (
                    f"{path.name}: job `{job_id}` setup-python must specify explicit `python-version:`"
                )
                raw_py = with_cfg["python-version"]
                assert isinstance(raw_py, str), (
                    f"{path.name}: job `{job_id}` `python-version` must be a quoted string, got {raw_py!r}"
                )
                py_ver = raw_py.strip()
                allowed_py = {"3.12"}
                if "PYTHON_VERSION" in defined_env_keys and "PYTHON_VERSION" not in step_env:
                    allowed_py.add("${{ env.PYTHON_VERSION }}")
                if path.name in ALLOWED_PYTHON_311_WORKFLOWS:
                    allowed_py.add("3.11")
                if not py_ver.startswith("${{ matrix."):
                    assert py_ver in allowed_py, (
                        f"{path.name}: job `{job_id}` setup-python uses `{py_ver}`; "
                        f"expected canonical '3.12' (or documented '3.11' / matrix)"
                    )

            if "actions/setup-node" in uses:
                assert "node-version" in with_cfg and "node-version-file" not in with_cfg, (
                    f"{path.name}: job `{job_id}` setup-node must specify explicit `node-version:`"
                )
                raw_node = with_cfg["node-version"]
                assert isinstance(raw_node, str), (
                    f"{path.name}: job `{job_id}` `node-version` must be a quoted string, got {raw_node!r}"
                )
                node_ver = raw_node.strip()
                allowed_node = {"22"}
                for nk in ("NODE_VERSION", "WORKER_NODE_VERSION"):
                    if nk in defined_env_keys and nk not in step_env:
                        allowed_node.add(f"${{{{ env.{nk} }}}}")
                if path.name in ALLOWED_NODE_24_WORKFLOWS:
                    allowed_node.add("24")
                if not node_ver.startswith("${{ matrix."):
                    assert node_ver in allowed_node, (
                        f"{path.name}: job `{job_id}` setup-node uses `{node_ver}`; "
                        f"expected canonical '22' (or documented '24' / matrix)"
                    )

        req_vars = (_find_vars_in_node(job_cfg) - OPTIONAL_VARS) | top_required_vars
        if path.name in EARLY_PREFLIGHT_JOBS and str(job_id) == EARLY_PREFLIGHT_JOBS[path.name][0]:
            req_vars |= EARLY_PREFLIGHT_JOBS[path.name][1]
        if req_vars:
            assert steps and isinstance(steps[0], dict), (
                f"{path.name}: job `{job_id}` references vars {sorted(req_vars)} but has no steps"
            )
            step0 = steps[0]
            assert step0.get("if") is None and not step0.get("continue-on-error"), (
                f"{path.name}: job `{job_id}` Step 0 variable check must not set `if:` or `continue-on-error:`"
            )
            step0_env = step0.get("env") if isinstance(step0.get("env"), dict) else {}
            step0_run = _non_comment_shell_lines(str(step0.get("run") or ""))
            for vname in sorted(req_vars):
                assert str(step0_env.get(vname, "")).strip() == f"${{{{ vars.{vname} }}}}", (
                    f"{path.name}: job `{job_id}` must bind `{vname}: ${{{{ vars.{vname} }}}}` "
                    f"in its first step (`🔒 Verify required GitHub variables`)"
                )
                assert f"${{{vname}:?" in step0_run, (
                    f"{path.name}: job `{job_id}` first step must fail fast with "
                    f"`: \"${{{vname}:?...}}\"` before any deploy or checkout step runs"
                )
                if vname.endswith("_PATH"):
                    assert (
                        f'case "${vname}" in' in step0_run
                        and "*[!A-Za-z0-9_/-]*|.*|-*|/*|*/|*//*|*..*)" in step0_run
                        and "exit 1" in step0_run
                    ), (
                        f"{path.name}: job `{job_id}` first step must guard deploy subpath "
                        f"`${vname}` against root, dotfiles, flags, metacharacters, and `..` traversal"
                    )
                elif vname == "PRODUCTION_DOMAIN":
                    assert (
                        'case "$PRODUCTION_DOMAIN" in' in step0_run
                        and "https://*[!/]) ;;" in step0_run
                        and "exit 1" in step0_run
                    ), (
                        f"{path.name}: job `{job_id}` first step must validate `PRODUCTION_DOMAIN` "
                        f"starts with `https://` and has no trailing slash"
                    )

    for raw_if in if_exprs:
        unwrapped_if = EXPR_RE.sub("", raw_if)
        assert not re.search(r"\bvars\s*\[", unwrapped_if), (
            f"{path.name}: `if: {raw_if.strip()}` uses bracket `vars[...]` syntax"
        )
        if re.search(r"\bvars\.[A-Za-z0-9_]+\b", unwrapped_if):
            used = set(re.findall(r"\bvars\.([A-Za-z0-9_]+)\b", unwrapped_if))
            assert not (used & RETIRED_TOOLCHAIN_VARS), (
                f"{path.name}: `if: {raw_if.strip()}` references retired toolchain var(s)"
            )
            assert "||" not in unwrapped_if, (
                f"{path.name}: `if: {raw_if.strip()}` uses `||` alongside `vars.*`"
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
