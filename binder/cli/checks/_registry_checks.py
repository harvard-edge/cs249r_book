"""Registry migration gates for `binder check registry`."""

from __future__ import annotations

import ast
import functools
import importlib.util
import json
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

from binder.cli.core.project_config import resolve_baseline_path
from binder.cli.core.qmd import iter_qmd_files

_FROM_CONSTANTS_RE = re.compile(
    r"^\s*from\s+mlsysim\.core\.constants\s+import\s+(.+)$"
)
_VOL_DIRS = frozenset({"vol1", "vol2", "vol3", "vol4"})
_FALLBACK_REGISTRY_ROOTS = (
    "Models",
    "Hardware",
    "Systems",
    "Infrastructure",
    "Platforms",
    "Datasets",
    "Literature",
    "Scenarios",
    "ReferenceStats",
    "Ops",
    "Sensors",
    "Actuators",
    "Embodied",
    "Agents",
    "AgentPlatforms",
    "PhysicalAINumbers",
)
_REGISTRY_ROOTS = _FALLBACK_REGISTRY_ROOTS


def _discover_registry_roots(mlsysim_mod: object | None) -> tuple[str, ...]:
    """Introspect top-level ``Registry`` namespaces from ``mlsysim``, with static fallback."""
    if mlsysim_mod is None:
        return _FALLBACK_REGISTRY_ROOTS
    try:
        from mlsysim.core.registry import Registry
    except Exception:
        return _FALLBACK_REGISTRY_ROOTS
    discovered = tuple(
        sorted(
            name
            for name in getattr(mlsysim_mod, "__all__", ())
            if isinstance((obj := getattr(mlsysim_mod, name, None)), type)
            and issubclass(obj, Registry)
            and obj is not Registry
        )
    )
    return discovered or _FALLBACK_REGISTRY_ROOTS


def _registry_path_regex(roots: tuple[str, ...]) -> re.Pattern[str]:
    return re.compile(
        r"\b(" + "|".join(re.escape(r) for r in roots) + r")(?:\.[A-Za-z_]\w*)+"
    )


_REGISTRY_PATH_RE = _registry_path_regex(_FALLBACK_REGISTRY_ROOTS)
_METHOD_TAILS = frozenset({
    "format_benchmark_table",
    "items",
    "keys",
    "m",
    "m_as",
    "magnitude",
    "to",
    "values",
})
_SHORTHAND_SUFFIXES = frozenset({"{", "*"})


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


def _load_script_module(name: str, script: Path):
    """Import the Python file *script* as module *name* and register it in ``sys.modules``."""
    existing = sys.modules.get(name)
    if existing is not None and getattr(existing, "__file__", None) == str(script):
        return existing
    spec = importlib.util.spec_from_file_location(name, script)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _rel_str(path: Path, root: Path) -> str:
    """Return *path* relative to *root* when inside it, else stringified path."""
    return str(path.relative_to(root)) if path.is_relative_to(root) else str(path)


def _read_cached_text(path: Path, text_cache: dict[Path, str] | None) -> str:
    """Read UTF-8 text from *path*, consulting and populating *text_cache* if given."""
    if text_cache is not None:
        try:
            key = path.resolve()
        except OSError:
            key = path
        cached = text_cache.get(key)
        if cached is not None:
            return cached
        text = path.read_text(encoding="utf-8", errors="ignore")
        text_cache[key] = text
        return text
    return path.read_text(encoding="utf-8", errors="ignore")


@functools.lru_cache(maxsize=8)
def _load_legacy_symbols_cached(
    manifest_str: str, manifest_mtime_ns: int, constants_str: str, constants_mtime_ns: int
) -> frozenset[str]:
    del manifest_mtime_ns, constants_mtime_ns
    manifest_path = Path(manifest_str)
    if not manifest_path.is_file():
        return frozenset()
    defined: set[str] = set()
    constants_path = Path(constants_str)
    if constants_path.is_file():
        source = constants_path.read_text(encoding="utf-8")
        for node in ast.walk(ast.parse(source)):
            if isinstance(node, ast.Assign):
                for target in node.targets:
                    if isinstance(target, ast.Name):
                        defined.add(target.id)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    legacy: set[str] = set()
    for entry in manifest.get("symbols", []):
        if entry.get("action") not in ("migrate", "delete_dead"):
            continue
        if not entry.get("replacement"):
            continue
        name = entry.get("name")
        if name and name not in defined:
            legacy.add(name)
    return frozenset(legacy)


def _legacy_symbols(root: Path) -> frozenset[str]:
    manifest_path = resolve_baseline_path(root, "registry_migration_manifest.json")
    if not manifest_path.is_file():
        fallback_root = repo_root_from_here()
        if fallback_root != root:
            manifest_path = resolve_baseline_path(fallback_root, "registry_migration_manifest.json")
    if not manifest_path.is_file():
        return frozenset()
    constants_path = root / "mlsysim" / "mlsysim" / "core" / "constants.py"
    constants_mtime = constants_path.stat().st_mtime_ns if constants_path.is_file() else 0
    return _load_legacy_symbols_cached(
        str(manifest_path.resolve()),
        manifest_path.stat().st_mtime_ns,
        str(constants_path),
        constants_mtime,
    )


def _parse_imported_names(import_clause: str) -> set[str]:
    names: set[str] = set()
    for part in import_clause.split(","):
        part = part.strip()
        if not part or part == "*":
            continue
        if " as " in part:
            part = part.split(" as ", 1)[0].strip()
        names.add(part)
    return names


def _import_check_module(name: str):
    """Import ``binder.cli.checks.<name>``."""
    import importlib

    return importlib.import_module(f"binder.cli.checks.{name}")


def _mlsysim_package_present(root: Path) -> bool:
    """Return True if an ``mlsysim/mlsysim`` package tree exists under *root* or repo root."""
    return any(
        (candidate / "mlsysim").is_dir()
        for candidate in (root / "mlsysim", repo_root_from_here() / "mlsysim")
    )


def _import_mlsysim(root: Path) -> tuple[object | None, str | None]:
    """Import ``mlsysim``, returning ``(module, None)`` or ``(None, error_detail)``."""
    for candidate in (root / "mlsysim", repo_root_from_here() / "mlsysim"):
        if candidate.is_dir() and str(candidate) not in sys.path:
            sys.path.insert(0, str(candidate))
    try:
        import mlsysim
        return mlsysim, None
    except Exception as exc:
        return None, f"{type(exc).__name__}: {exc}"


def _resolve_registry_ref(mlsysim_mod, ref: str) -> object:
    obj: object = mlsysim_mod
    for part in ref.split("."):
        if part in _METHOD_TAILS:
            break
        obj = getattr(obj, part)
    return obj


def _is_vol14_qmd(path: Path) -> bool:
    parts = path.parts
    return any(part in _VOL_DIRS for part in parts)


def check_registry_sources(
    root: Path,
    paths: list[Path] | None = None,
    *,
    text_cache: dict[Path, str] | None = None,
) -> list[RegistryIssue]:
    """Scan QMD files for banned legacy constant imports and unresolved registry paths."""
    script_path = root / "binder" / "tools" / "audit" / "book_check_registry_sources.py"
    if not script_path.is_file():
        script_path = repo_root_from_here() / "binder" / "tools" / "audit" / "book_check_registry_sources.py"
    mod = _load_script_module("book_check_registry_sources", script_path)

    if paths is None:
        paths = iter_qmd_files(root / "books")

    legacy = _legacy_symbols(root)
    mlsysim_mod = None
    mlsysim_err: str | None = None
    mlsysim_loaded = False
    mlsysim_error_reported = False
    registry_path_re = _REGISTRY_PATH_RE

    issues: list[RegistryIssue] = []
    for path in paths:
        p = path if path.is_absolute() else root / path
        if not p.exists() or p.suffix != ".qmd":
            continue
        rel = _rel_str(p, root)
        for msg in mod.check_file(p):
            issues.append(RegistryIssue(
                code="registry_source",
                message=msg,
                file=rel,
            ))

        text = _read_cached_text(p, text_cache)

        # In-process QMD check mirrored from binder/tests/test_no_legacy_constant_refs.py
        if legacy and "mlsysim.core.constants" in text:
            for lineno, line in enumerate(text.splitlines(), start=1):
                m = _FROM_CONSTANTS_RE.match(line)
                if not m or "*" in m.group(1):
                    continue
                imported = _parse_imported_names(m.group(1))
                bad = sorted(imported & legacy)
                if bad:
                    issues.append(RegistryIssue(
                        code="legacy_constant_import",
                        message=f"Legacy constant import(s): {', '.join(bad)} — use mlsysim registry paths instead",
                        file=rel,
                        line=lineno,
                    ))

        # In-process QMD check mirrored from binder/tests/test_mlsysim_registry_coverage.py
        if _is_vol14_qmd(p):
            if not mlsysim_loaded:
                mlsysim_mod, mlsysim_err = _import_mlsysim(root)
                mlsysim_loaded = True
                registry_path_re = _registry_path_regex(_discover_registry_roots(mlsysim_mod))
            matches = list(registry_path_re.finditer(text))
            if matches:
                if mlsysim_mod is None:
                    if not mlsysim_error_reported and (
                        _mlsysim_package_present(root) or mlsysim_err
                    ):
                        mlsysim_error_reported = True
                        issues.append(RegistryIssue(
                            code="mlsysim_import_error",
                            message=(
                                "Cannot import mlsysim to verify registry paths "
                                f"({mlsysim_err or 'unknown error'}) — unresolved_registry_path checks cannot run"
                            ),
                            file=rel,
                            line=text.count("\n", 0, matches[0].start()) + 1,
                            suggestion="Ensure mlsysim and its dependencies are installed in the active Python environment.",
                        ))
                else:
                    for match in matches:
                        if text[match.end():match.end() + 1] in _SHORTHAND_SUFFIXES:
                            continue
                        ref = match.group(0)
                        try:
                            _resolve_registry_ref(mlsysim_mod, ref)
                        except AttributeError as exc:
                            lineno = text.count("\n", 0, match.start()) + 1
                            issues.append(RegistryIssue(
                                code="unresolved_registry_path",
                                message=f"Unresolved mlsysim registry path '{ref}': {exc}",
                                file=rel,
                                line=lineno,
                            ))
    return issues


def check_lego_prose_literals(root: Path, paths: list[Path] | None = None) -> list[RegistryIssue]:
    """Flag hardcoded numeric literals in LEGO walkthrough prose."""
    lego_prose_literals = _import_check_module("lego_prose_literals")

    if paths is None:
        paths = iter_qmd_files(root / "books")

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
                file=_rel_str(p, root),
                line=lineno,
            ))
    return issues


def _load_check_module(name: str, root: Path):
    """Import ``binder/tools/audit/<name>.py`` as a module."""
    return _load_script_module(name, root / "binder" / "tools" / "audit" / f"{name}.py")


def check_lego_prose_units(root: Path, paths: list[Path] | None = None) -> list[RegistryIssue]:
    """Flag unit/currency tokens immediately after {python} *_str refs."""
    lego_prose_units = _import_check_module("lego_prose_units")

    if paths is None:
        paths = iter_qmd_files(root / "books")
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
                file=_rel_str(p, root),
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
    rendered_doubled_words = _import_check_module("rendered_doubled_words")

    if paths is None:
        paths = iter_qmd_files(root / "books")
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
                file=_rel_str(p, root),
                line=lineno,
            ))
    return issues


def check_lego_load_pint(root: Path, paths: list[Path] | None = None) -> list[RegistryIssue]:
    """Static lint: physical *_value must use ureg/registry."""
    mod = _load_check_module("book_check_lego_load_pint", root)
    if paths is None:
        paths = iter_qmd_files(root / "books")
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
                file=_rel_str(p, root),
                line=lineno,
            ))
    return issues


def check_lego_equations(root: Path, paths: list[Path] | None = None) -> list[RegistryIssue]:
    """Verify A/B=C prose lines numerically."""
    mod = _load_check_module("book_check_lego_equations", root)
    if paths is None:
        paths = iter_qmd_files(root / "books")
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
                file=_rel_str(p, root),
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


def check_lego_cell_architecture(root: Path, paths: list[Path] | None = None) -> list[RegistryIssue]:
    """Check single-class and class-first placement invariants on LEGO cells."""
    lego_cell_architecture = _import_check_module("lego_cell_architecture")

    if paths is None:
        paths = iter_qmd_files(root / "books")
    issues: list[RegistryIssue] = []
    for path in paths:
        p = path if path.is_absolute() else root / path
        if not p.exists() or p.suffix != ".qmd":
            continue
        for v in lego_cell_architecture.audit_file(p):
            issues.append(RegistryIssue(
                code=v.code,
                message=v.message,
                file=_rel_str(p, root),
                line=v.line,
            ))
    return issues


def check_lego_stage4_purity(root: Path, paths: list[Path] | None = None) -> list[RegistryIssue]:
    """Check Stage 4 (OUTPUT) purity and suffix invariants."""
    lego_stage4_purity = _import_check_module("lego_stage4_purity")

    if paths is None:
        paths = iter_qmd_files(root / "books")
    issues: list[RegistryIssue] = []
    for path in paths:
        p = path if path.is_absolute() else root / path
        if not p.exists() or p.suffix != ".qmd":
            continue
        for v in lego_stage4_purity.audit_file(p):
            issues.append(RegistryIssue(
                code=v.code,
                message=v.message,
                file=_rel_str(p, root),
                line=v.line,
            ))
    return issues
