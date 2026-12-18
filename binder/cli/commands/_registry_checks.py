"""Registry migration gates for `binder check registry`."""

from __future__ import annotations

import importlib.util
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class RegistryIssue:
    """One registry-gate finding; repo-wide findings default to file ``(registry)``, line 0."""

    code: str
    message: str
    file: str = "(registry)"
    line: int = 0
    severity: str = "error"
    suggestion: str = ""


def repo_root_from_here() -> Path:
    """Return the repository root that contains ``binder/``, resolved from this file."""
    return Path(__file__).resolve().parents[3]


def yaml_dir(root: Path) -> Path:
    """Return the directory expected to hold the MLSysIM constants audit YAML files."""
    return root / "binder" / "tools" / "audits" / "mlsysim_constants"


def count_should_change(root: Path) -> int:
    """Count constants marked ``should_change: true`` across the audit YAML files.

    Returns 0 when the YAML directory is missing or holds no ``*.yaml`` files.
    """
    import yaml

    total = 0
    for path in yaml_dir(root).glob("*.yaml"):
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
        for cell in data.get("python_cells") or []:
            for entry in cell.get("constants") or []:
                if entry.get("should_change") is True:
                    total += 1
    return total


def _load_script_module(name: str, script: Path):
    """Import the Python file *script* as module *name* and register it in ``sys.modules``."""
    spec = importlib.util.spec_from_file_location(name, script)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def check_registry_sources(root: Path, paths: list[Path] | None = None) -> list[RegistryIssue]:
    """Scan QMD LEGO cells for banned legacy constant/registry patterns."""
    mod = _load_script_module("book_check_registry_sources", root / "binder" / "tools" / "audit" / "book_check_registry_sources.py")

    if paths is None:
        paths = sorted((root  / "books").rglob("*.qmd"))

    issues: list[RegistryIssue] = []
    for path in paths:
        p = path if path.is_absolute() else root / path
        if not p.exists() or p.suffix != ".qmd":
            continue
        for msg in mod.check_file(p):
            issues.append(RegistryIssue(
                code="registry_source",
                message=msg,
                file=str(p.relative_to(root)),
            ))
    return issues


def check_lego_prose_literals(root: Path, paths: list[Path] | None = None) -> list[RegistryIssue]:
    """Flag hardcoded numeric literals in LEGO walkthrough prose."""
    from cli.checks import lego_prose_literals

    if paths is None:
        paths = sorted((root  / "books").rglob("*.qmd"))

    issues: list[RegistryIssue] = []
    for path in paths:
        p = path if path.is_absolute() else root / path
        if not p.exists() or p.suffix != ".qmd":
            continue
        for lineno, snippet, labels in lego_prose_literals.check_file(p):
            uniq = ", ".join(dict.fromkeys(labels))
            issues.append(RegistryIssue(
                code="lego_prose_literal",
                message=f"{uniq} — {snippet}",
                file=str(p.relative_to(root)),
                line=lineno,
            ))
    return issues


def _load_check_module(name: str, root: Path):
    """Import ``binder/tools/audit/<name>.py`` as a module."""
    return _load_script_module(name, root / "binder" / "tools" / "audit" / f"{name}.py")


def check_lego_prose_units(root: Path, paths: list[Path] | None = None) -> list[RegistryIssue]:
    """Flag unit/currency tokens immediately after {python} *_str refs."""
    from cli.checks import lego_prose_units

    if paths is None:
        paths = sorted((root  / "books").rglob("*.qmd"))
    issues: list[RegistryIssue] = []
    for path in paths:
        p = path if path.is_absolute() else root / path
        if not p.exists() or p.suffix != ".qmd":
            continue
        for lineno, snippet, labels in lego_prose_units.check_file(p):
            uniq = ", ".join(dict.fromkeys(labels))
            issues.append(RegistryIssue(
                code="lego_prose_unit",
                message=f"{uniq} — {snippet}",
                file=str(p.relative_to(root)),
                line=lineno,
            ))
    return issues


def check_rendered_doubled_words(
    root: Path, paths: list[Path] | None = None
) -> list[RegistryIssue]:
    """Flag doubled back-to-back words visible only AFTER value substitution.

    Complements ``lego_prose_units``: that checker classifies exports by
    formatter name, this one reads the rendered value, so it also catches
    label duplication (``1,024 GPUs GPUs``). Executes LEGO cells, so it is
    slower than a source scan; no Quarto build is required.
    """
    from cli.checks import rendered_doubled_words

    if paths is None:
        paths = sorted((root  / "books").rglob("*.qmd"))
    issues: list[RegistryIssue] = []
    for path in paths:
        p = path if path.is_absolute() else root / path
        if not p.exists() or p.suffix != ".qmd":
            continue
        if "```{python}" not in p.read_text(encoding="utf-8"):
            continue  # no substitution can occur
        for lineno, token, context in rendered_doubled_words.check_file(p):
            issues.append(RegistryIssue(
                code="rendered_doubled_word",
                message=f"doubled '{token}' after substitution — {context}",
                file=str(p.relative_to(root)),
                line=lineno,
            ))
    return issues


def check_lego_load_pint(root: Path, paths: list[Path] | None = None) -> list[RegistryIssue]:
    """Static lint: physical *_value must use ureg/registry."""
    mod = _load_check_module("book_check_lego_load_pint", root)
    if paths is None:
        paths = sorted((root  / "books").rglob("*.qmd"))
    issues: list[RegistryIssue] = []
    for path in paths:
        p = path if path.is_absolute() else root / path
        if not p.exists() or p.suffix != ".qmd":
            continue
        for lineno, snippet, labels in mod.check_file(p):
            uniq = ", ".join(dict.fromkeys(labels))
            issues.append(RegistryIssue(
                code="lego_load_pint",
                message=f"{uniq} — {snippet}",
                file=str(p.relative_to(root)),
                line=lineno,
            ))
    return issues


def check_lego_equations(root: Path, paths: list[Path] | None = None) -> list[RegistryIssue]:
    """Verify A/B=C prose lines numerically."""
    mod = _load_check_module("book_check_lego_equations", root)
    if paths is None:
        paths = sorted((root  / "books").rglob("*.qmd"))
    issues: list[RegistryIssue] = []
    for path in paths:
        p = path if path.is_absolute() else root / path
        if not p.exists() or p.suffix != ".qmd":
            continue
        for lineno, snippet, labels in mod.check_file(p):
            uniq = ", ".join(dict.fromkeys(labels))
            issues.append(RegistryIssue(
                code="lego_equation",
                message=f"{uniq} — {snippet}",
                file=str(p.relative_to(root) if p.is_relative_to(root) else p),
                line=lineno,
            ))
    return issues


def registry_test_files(root: Path) -> list[Path]:
    """Return the pytest files that make up the registry gate."""
    mlsysim_root = (root / "mlsysim").resolve()
    return [
        mlsysim_root / "tests" / "registry" / "test_constants_allowlist.py",
        mlsysim_root / "tests" / "registry" / "test_registry_no_duplicate_specs.py",
        mlsysim_root / "tests" / "registry" / "test_provenance_audit.py",
        root / "binder" / "tests" / "test_appendix_constants.py",
        root / "binder" / "tests" / "test_appendix_lineage.py",
        root / "binder" / "tests" / "test_no_legacy_constant_refs.py",
        root / "binder" / "tests" / "test_mlsysim_registry_coverage.py",
    ]


def run_registry_pytest(root: Path) -> list[RegistryIssue]:
    """Run MLSysIM registry gates plus book-owned usage checks."""
    mlsysim_root = (root / "mlsysim").resolve()
    tests = registry_test_files(root)
    proc = subprocess.run(
        [sys.executable, "-m", "pytest", *map(str, tests), "-q", "-o", "addopts="],
        cwd=mlsysim_root,
        capture_output=True,
        text=True,
    )
    if proc.returncode == 0:
        return []
    lines = (proc.stdout + "\n" + proc.stderr).strip().splitlines()
    summary = lines[-1] if lines else f"pytest exited {proc.returncode}"
    failed = [ln for ln in lines if ln.startswith(("FAILED ", "ERROR "))]
    detail = "; ".join(failed[:5]) + (f" (+{len(failed) - 5} more)" if len(failed) > 5 else "")
    rerun = f"cd mlsysim && {Path(sys.executable).name} -m pytest " + " ".join(
        str(t.relative_to(mlsysim_root)) if t.is_relative_to(mlsysim_root)
        else str(Path("..") / t.relative_to(root)) for t in tests
    ) + " -q"
    return [RegistryIssue(
        code="registry_pytest",
        message=f"{summary}" + (f" — {detail}" if detail else ""),
        suggestion=f"Rerun for the full tracebacks: {rerun}",
    )]


def verify_appendix_lego(root: Path) -> list[RegistryIssue]:
    """Verify appendix LEGO cells match registry specs."""
    mod = _load_script_module(
        "generate_appendix_constants",
        root / "binder" / "tools" / "audit" / "generate_appendix_constants.py",
    )

    issues: list[RegistryIssue] = []
    spec_errors = mod.verify_interconnect_spec()
    for err in spec_errors:
        issues.append(RegistryIssue(code="appendix_interconnect", message=err))

    results = mod.verify_all()
    failed = [r for r in results if not r.ok]
    for r in failed:
        issues.append(RegistryIssue(
            code="appendix_lego",
            message=f"{r.class_name or r.label or r.path.name}: {r.error}",
            file=str(r.path.relative_to(root)) if r.path.is_relative_to(root) else str(r.path),
        ))
    return issues


def verify_paper_anchors(root: Path) -> list[RegistryIssue]:
    """Validate paper anchor consistency."""
    script = root / "mlsysim" / "paper" / "scripts" / "validate_anchors.py"
    if not script.exists():
        return [RegistryIssue(code="anchors_missing", message=f"Script not found: {script}")]

    proc = subprocess.run(
        [sys.executable, str(script)],
        cwd=root / "mlsysim",
        capture_output=True,
        text=True,
    )
    if proc.returncode == 0:
        return []
    output = (proc.stdout or proc.stderr or "").strip()
    return [RegistryIssue(
        code="paper_anchors",
        message=output[:500] or f"anchor validation failed (exit {proc.returncode})",
        suggestion=f"Rerun for the full report: cd mlsysim && python3 {script.relative_to(root / 'mlsysim')}",
    )]


def verify_drift_table(root: Path) -> list[RegistryIssue]:
    """Fail when the drift tool's hand-kept CANONICAL table disagrees with the live registry.

    Added 2026-12-17 (SSOT audit L1-14/15): the table carried B200 sparse rates
    under dense registry paths, unnoticed because nothing compared it with MLSysIM.
    """
    import os

    script = root / "binder" / "tools" / "audit" / "audit_mlsysim_drift.py"
    pythonpath = os.pathsep.join(p for p in (str(root / "mlsysim"), os.environ.get("PYTHONPATH", "")) if p)
    proc = subprocess.run([sys.executable, str(script), "--verify-table"], cwd=root,
                          capture_output=True, text=True, env=dict(os.environ, PYTHONPATH=pythonpath))
    if proc.returncode == 0:
        return []
    lines = [ln for ln in (proc.stdout or "").splitlines() if ln.startswith("✗")]
    if lines:
        return [RegistryIssue(code="drift_table", message=ln[2:]) for ln in lines]
    output = (proc.stdout or proc.stderr or "").strip()
    return [RegistryIssue(code="drift_table",
                          message=output[:500] or f"verify-table failed (exit {proc.returncode})")]


def check_registry_pins(root: Path) -> list[RegistryIssue]:
    """Fail when a pinned hand-typed number no longer matches its source, or its quote is gone.

    Added 2026-12-17 (SSOT audit, Phase 5). Pins live beside the content they
    check, in <unit>_pins.yml files; see binder/tools/audit/registry_pins.py.
    """
    script = root / "binder" / "tools" / "audit" / "registry_pins.py"
    proc = subprocess.run([sys.executable, str(script), "--check"], cwd=root,
                          capture_output=True, text=True)
    if proc.returncode == 0:
        return []
    issues = []
    for ln in (proc.stdout or "").splitlines():
        if not ln.startswith("✗ "):
            continue
        rel, _, msg = ln[2:].partition(": ")
        issues.append(RegistryIssue(code="registry_pin", message=msg, file=rel))
    if issues:
        return issues
    output = (proc.stdout or proc.stderr or "").strip()
    return [RegistryIssue(code="registry_pin",
                          message=output[-500:] or f"pin check failed (exit {proc.returncode})")]


def check_yaml_pending(root: Path) -> list[RegistryIssue]:
    """Fail when audit YAML still has should_change=true entries, or when there is no YAML to read."""
    if not any(yaml_dir(root).glob("*.yaml")):
        return [RegistryIssue(
            code="yaml_missing",
            message=f"No audit YAML found in {yaml_dir(root).relative_to(root)}; nothing was checked.",
            suggestion="Regenerate it: python3 binder/tools/audit/refresh_mlsysim_constants_yamls.py",
        )]
    pending = count_should_change(root)
    if pending == 0:
        return []
    return [RegistryIssue(
        code="yaml_should_change",
        message=(
            f"{pending} audit YAML constant(s) still marked should_change=true."
        ),
        suggestion="python3 binder/tools/audit/refresh_mlsysim_constants_yamls.py --finalize",
    )]


def check_lego_cell_architecture(root: Path, paths: list[Path] | None = None) -> list[RegistryIssue]:
    """Check single-class and class-first placement invariants on LEGO cells."""
    from cli.checks import lego_cell_architecture

    if paths is None:
        paths = sorted((root / "books").rglob("*.qmd"))
    issues: list[RegistryIssue] = []
    for path in paths:
        p = path if path.is_absolute() else root / path
        if not p.exists() or p.suffix != ".qmd":
            continue
        for v in lego_cell_architecture.audit_file(p):
            issues.append(RegistryIssue(
                code=v.code,
                message=v.message,
                file=str(p.relative_to(root)),
                line=v.line,
            ))
    return issues


def check_lego_stage4_purity(root: Path, paths: list[Path] | None = None) -> list[RegistryIssue]:
    """Check Stage 4 (OUTPUT) purity and suffix invariants."""
    from cli.checks import lego_stage4_purity

    if paths is None:
        paths = sorted((root / "books").rglob("*.qmd"))
    issues: list[RegistryIssue] = []
    for path in paths:
        p = path if path.is_absolute() else root / path
        if not p.exists() or p.suffix != ".qmd":
            continue
        for v in lego_stage4_purity.audit_file(p):
            issues.append(RegistryIssue(
                code=v.code,
                message=v.message,
                file=str(p.relative_to(root)),
                line=v.line,
            ))
    return issues
