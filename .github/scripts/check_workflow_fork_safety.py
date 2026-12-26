#!/usr/bin/env python3
"""Verify pull_request workflows (and reusable workflows they call) do not reference vars or custom secrets.

Purpose:
    Prevent silent CI failures on fork PRs by catching ``vars.*`` and
    non-``GITHUB_TOKEN`` ``secrets.*`` references (including multiline
    ``${{ ... }}``, unwrapped ``if:`` expressions, bracket notation, and
    ``toJSON(vars)``/``toJSON(secrets)``) across ``pull_request`` workflows
    and any local ``workflow_call`` workflows they invoke on PR runs.

Called by:
    - .github/workflows/ci-sanity.yml
    - .pre-commit-config.yaml (fork-safety hook)

Inputs / Env:
    - Reads every ``*.yml`` / ``*.yaml`` under ``.github/workflows/`` (relative
      to this script)

Outputs / Exit codes:
    - Prints violation details or a summary line to stdout/stderr
    - 0: All clean
    - 1: At least one fork-unsafe reference found
    - 2: Script error (missing PyYAML, missing directory, parse failure)
"""

from __future__ import annotations

import re
import sys
from pathlib import Path
from typing import Any

try:
    import yaml
except ImportError:
    print("error: PyYAML is required. install with: pip install pyyaml", file=sys.stderr)
    sys.exit(2)

WORKFLOW_DIR = Path(__file__).resolve().parents[1] / "workflows"

EXPR_PATTERN = re.compile(r"\$\{\{(.*?)\}\}", re.S)
DOT_TOKEN_PATTERN = re.compile(r"\b(vars|secrets)\.([A-Za-z0-9_]+)\b")
BRACKET_TOKEN_PATTERN = re.compile(r"\b(vars|secrets)\s*\[")
WHOLE_CONTEXT_PATTERN = re.compile(r"\btoJSON\s*\(\s*(vars|secrets)\s*\)", re.I)

ALWAYS_AVAILABLE_SECRETS = {"GITHUB_TOKEN"}


def triggers_on_pull_request(workflow_yaml: dict[str, Any]) -> bool:
    """True if the workflow's own `on:` section declares a `pull_request` trigger."""
    on_section = workflow_yaml.get("on", workflow_yaml.get(True))
    if on_section is None:
        return False
    if isinstance(on_section, str):
        return on_section == "pull_request"
    if isinstance(on_section, (list, dict)):
        return "pull_request" in on_section
    return False


def _job_excluded_from_pull_request(job_if: str) -> bool:
    """True when a calling job's `if:` explicitly restricts execution away from `pull_request`."""
    return (
        "github.event_name == 'push'" in job_if
        or 'github.event_name == "push"' in job_if
        or "github.event_name != 'pull_request'" in job_if
        or 'github.event_name != "pull_request"' in job_if
    )


def resolve_pr_exposed_workflows(parsed_map: dict[Path, dict[str, Any]]) -> set[Path]:
    """Return direct `pull_request` workflows plus transitive local `workflow_call` callees."""
    by_name = {p.name: p for p in parsed_map}
    exposed = {p for p, d in parsed_map.items() if triggers_on_pull_request(d)}
    changed = True
    while changed:
        changed = False
        for caller in list(exposed):
            jobs = parsed_map[caller].get("jobs") or {}
            if not isinstance(jobs, dict):
                continue
            for job_cfg in jobs.values():
                if not isinstance(job_cfg, dict):
                    continue
                if _job_excluded_from_pull_request(str(job_cfg.get("if") or "")):
                    continue
                uses = str(job_cfg.get("uses") or "")
                if uses.startswith("./.github/workflows/"):
                    callee_name = uses.split("/")[-1]
                    callee_path = by_name.get(callee_name)
                    if callee_path and callee_path not in exposed:
                        exposed.add(callee_path)
                        changed = True
    return exposed


def _iter_yaml_strings(node: Any):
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


def _scan_expression_text(expr: str) -> list[str]:
    tokens: list[str] = []
    for m in DOT_TOKEN_PATTERN.finditer(expr):
        kind, name = m.group(1), m.group(2)
        if kind == "secrets" and name in ALWAYS_AVAILABLE_SECRETS:
            continue
        tokens.append(f"{kind}.{name}")
    for m in BRACKET_TOKEN_PATTERN.finditer(expr):
        tokens.append(f"{m.group(1)}[...]")
    for m in WHOLE_CONTEXT_PATTERN.finditer(expr):
        tokens.append(f"toJSON({m.group(1)})")
    return tokens


def find_violations(parsed: dict[str, Any]) -> list[tuple[str, str]]:
    """Return [(token, context_snippet), ...] across all expressions and `if:` conditions."""
    violations: list[tuple[str, str]] = []

    for val in _iter_yaml_strings(parsed):
        for expr_match in EXPR_PATTERN.finditer(val):
            expr_body = expr_match.group(1)
            for tok in _scan_expression_text(expr_body):
                snippet = " ".join(expr_body.strip().split())
                violations.append((tok, f"${{{{ {snippet} }}}}"))

    # Also scan unwrapped job-level and step-level `if:` conditions
    jobs = parsed.get("jobs") or {}
    if isinstance(jobs, dict):
        for job_cfg in jobs.values():
            if not isinstance(job_cfg, dict):
                continue
            if_candidates: list[str] = []
            if isinstance(job_cfg.get("if"), str):
                if_candidates.append(job_cfg["if"])
            for step in job_cfg.get("steps") or []:
                if isinstance(step, dict) and isinstance(step.get("if"), str):
                    if_candidates.append(step["if"])
            for raw_if in if_candidates:
                unwrapped = EXPR_PATTERN.sub("", raw_if)
                for tok in _scan_expression_text(unwrapped):
                    snippet = " ".join(raw_if.strip().split())
                    violations.append((tok, f"if: {snippet}"))

    return violations


def format_violation(path: Path, token: str, context: str) -> str:
    kind = token.split(".", 1)[0].split("[", 1)[0]
    return (
        f"  {path}\n"
        f"    token:   {token}\n"
        f"    context: {context}\n"
        f"    fix:     pin toolchain/path values in Git instead of {kind}.*.\n"
        f"             see docs/CI-VARIABLES.md and .github/scripts/check_workflow_fork_safety.py.\n"
    )


def main() -> int:
    if not WORKFLOW_DIR.is_dir():
        print(f"error: {WORKFLOW_DIR} not found", file=sys.stderr)
        return 2

    workflow_paths = sorted(list(WORKFLOW_DIR.glob("*.yml")) + list(WORKFLOW_DIR.glob("*.yaml")))
    parsed_map: dict[Path, dict[str, Any]] = {}
    for wp in workflow_paths:
        try:
            data = yaml.safe_load(wp.read_text(encoding="utf-8"))
        except (OSError, yaml.YAMLError) as e:
            print(f"error: could not parse {wp}: {e}", file=sys.stderr)
            return 2
        if isinstance(data, dict):
            parsed_map[wp] = data

    exposed = resolve_pr_exposed_workflows(parsed_map)
    total_violations = 0
    for wp in sorted(exposed):
        violations = find_violations(parsed_map[wp])
        if violations:
            print(f"\nfork-unsafe references in {wp}:")
            for tok, ctx in violations:
                print(format_violation(wp, tok, ctx))
                total_violations += 1

    if total_violations == 0:
        print(
            f"ok: scanned {len(workflow_paths)} workflows; "
            f"{len(exposed)} reachable from pull_request; "
            f"none reference vars.* or (non-GITHUB_TOKEN) secrets.*"
        )
        return 0

    print(
        f"\nfound {total_violations} fork-unsafe reference(s) across "
        f"{len(exposed)} pull_request-reachable workflow(s).",
        file=sys.stderr,
    )
    return 1


if __name__ == "__main__":
    sys.exit(main())
