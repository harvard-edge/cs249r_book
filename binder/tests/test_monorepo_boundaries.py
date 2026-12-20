"""AST import boundary guards for Binder and sibling monorepo packages."""

from __future__ import annotations

import ast
from collections.abc import Iterator
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
SELF_PATH = Path(__file__).resolve()

SKIP_DIR_NAMES = frozenset({
    "__pycache__",
    ".venv",
    ".tox",
    ".mypy_cache",
    ".pytest_cache",
    "node_modules",
    "_build",
    "build",
    "dist",
})

# Sibling packages/test suites that must remain independent of Binder.
INDEPENDENT_TREES = (
    "mlsysim/mlsysim",
    "mlsysim/tests",
    "labs",
    "tinytorch",
)

# Top-level import prefixes owned by Binder (including legacy sys.path shorthands).
BANNED_BINDER_ROOTS = frozenset({"binder", "cli", "core"})

# The 12 legacy taxonomy compatibility shims retired from binder/cli/core/.
RETIRED_TAXONOMY_SHIMS = frozenset({
    "taxonomy",
    "taxonomy_schema",
    "taxonomy_editorial",
    "taxonomy_release",
    "taxonomy_agreement",
    "taxonomy_coverage",
    "taxonomy_warrant",
    "concept_coverage",
    "concept_graph",
    "field_graph",
    "framework",
    "framework_figures",
})

_CORE_PREFIXES = (("core",), ("cli", "core"), ("binder", "cli", "core"))
_CLI_LAYER_PREFIXES = ((), ("cli",), ("binder", "cli"))


def _iter_python_files(base: Path) -> list[Path]:
    files: list[Path] = []
    if not base.is_dir():
        return files
    for path in sorted(base.rglob("*.py")):
        if any(part in SKIP_DIR_NAMES for part in path.relative_to(base).parts):
            continue
        files.append(path)
    return files


def _is_type_checking_guard(test: ast.expr) -> bool:
    """Return True for ``TYPE_CHECKING`` or ``<mod>.TYPE_CHECKING`` guards."""
    if isinstance(test, ast.Name) and test.id == "TYPE_CHECKING":
        return True
    if isinstance(test, ast.Attribute) and test.attr == "TYPE_CHECKING":
        return True
    if isinstance(test, ast.BoolOp) and isinstance(test.op, ast.And):
        return any(_is_type_checking_guard(value) for value in test.values)
    return False


def _is_not_type_checking_guard(test: ast.expr) -> bool:
    return (
        isinstance(test, ast.UnaryOp)
        and isinstance(test.op, ast.Not)
        and _is_type_checking_guard(test.operand)
    )


def _iter_runtime_imports(node: ast.AST) -> Iterator[ast.Import | ast.ImportFrom]:
    """Yield runtime import AST nodes, skipping ``if TYPE_CHECKING:`` bodies."""
    if isinstance(node, (ast.Import, ast.ImportFrom)):
        yield node
        return
    if isinstance(node, ast.If):
        if _is_type_checking_guard(node.test):
            for child in node.orelse:
                yield from _iter_runtime_imports(child)
            return
        if _is_not_type_checking_guard(node.test):
            for child in node.body:
                yield from _iter_runtime_imports(child)
            return
    for child in ast.iter_child_nodes(node):
        yield from _iter_runtime_imports(child)


def _resolve_relative_module(path: Path, node: ast.ImportFrom) -> list[str] | None:
    """Resolve a relative ``ImportFrom`` node to repo-root-relative package parts."""
    pkg_parts = list(path.resolve().relative_to(REPO_ROOT).parent.parts)
    up = node.level - 1
    if up > len(pkg_parts):
        return None
    base = pkg_parts[: len(pkg_parts) - up] if up else pkg_parts
    mod_parts = node.module.split(".") if node.module else []
    return base + mod_parts


def _references_retired_shim(parts: list[str]) -> bool:
    for prefix in _CORE_PREFIXES:
        n = len(prefix)
        if len(parts) > n and tuple(parts[:n]) == prefix and parts[n] in RETIRED_TAXONOMY_SHIMS:
            return True
    return False


def _references_cli_layer(parts: list[str], forbidden: frozenset[str]) -> bool:
    for prefix in _CLI_LAYER_PREFIXES:
        n = len(prefix)
        if len(parts) > n and tuple(parts[:n]) == prefix and parts[n] in forbidden:
            return True
    return False


def _find_layer_violations(target_dir: Path, forbidden: frozenset[str]) -> list[str]:
    """Return formatted violations where files under ``target_dir`` import forbidden CLI layers."""
    violations: list[str] = []
    for path in _iter_python_files(target_dir):
        rel = path.relative_to(REPO_ROOT).as_posix()
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=rel)
        for node in _iter_runtime_imports(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if _references_cli_layer(alias.name.split("."), forbidden):
                        violations.append(f"{rel}:{node.lineno}: import {alias.name}")
            elif isinstance(node, ast.ImportFrom):
                if node.level == 0:
                    mod_parts = node.module.split(".") if node.module else []
                    prefix_str = node.module or ""
                else:
                    resolved = _resolve_relative_module(path, node)
                    if resolved is None:
                        continue
                    mod_parts = resolved
                    prefix_str = "." * node.level + (node.module or "")

                if _references_cli_layer(mod_parts, forbidden):
                    violations.append(f"{rel}:{node.lineno}: from {prefix_str} import ...")
                else:
                    for alias in node.names:
                        if _references_cli_layer(mod_parts + [alias.name], forbidden):
                            violations.append(
                                f"{rel}:{node.lineno}: from {prefix_str} import {alias.name}"
                            )
    return violations


def test_independent_packages_never_import_binder() -> None:
    """mlsysim, labs, and tinytorch must never import binder, cli.*, or core.*."""
    violations: list[str] = []
    for rel_tree in INDEPENDENT_TREES:
        for path in _iter_python_files(REPO_ROOT / rel_tree):
            rel = path.relative_to(REPO_ROOT).as_posix()
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=rel)
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        top = alias.name.split(".", 1)[0]
                        if top in BANNED_BINDER_ROOTS:
                            violations.append(f"{rel}:{node.lineno}: import {alias.name}")
                elif isinstance(node, ast.ImportFrom):
                    if node.level == 0 and node.module:
                        top = node.module.split(".", 1)[0]
                        if top in BANNED_BINDER_ROOTS:
                            violations.append(f"{rel}:{node.lineno}: from {node.module} import ...")

    assert not violations, (
        "Independent packages must not depend on Binder:\n" + "\n".join(violations)
    )


def test_binder_never_imports_retired_taxonomy_shims() -> None:
    """All of binder/ must import mlsys_taxonomy.* directly, never retired core shims."""
    core_dir = REPO_ROOT / "binder" / "cli" / "core"
    leftover_files = [
        name
        for name in sorted(RETIRED_TAXONOMY_SHIMS)
        if (core_dir / f"{name}.py").exists() or (core_dir / name).is_dir()
    ]
    assert not leftover_files, (
        f"Retired taxonomy shims still present in binder/cli/core/: {leftover_files}"
    )

    violations: list[str] = []
    binder_dir = REPO_ROOT / "binder"
    for path in _iter_python_files(binder_dir):
        if path.resolve() == SELF_PATH:
            continue
        rel = path.relative_to(REPO_ROOT).as_posix()
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=rel)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if _references_retired_shim(alias.name.split(".")):
                        violations.append(f"{rel}:{node.lineno}: import {alias.name}")
            elif isinstance(node, ast.ImportFrom):
                if node.level == 0:
                    mod_parts = node.module.split(".") if node.module else []
                    prefix_str = node.module or ""
                else:
                    resolved = _resolve_relative_module(path, node)
                    if resolved is None:
                        continue
                    mod_parts = resolved
                    prefix_str = "." * node.level + (node.module or "")

                if _references_retired_shim(mod_parts):
                    violations.append(f"{rel}:{node.lineno}: from {prefix_str} import ...")
                else:
                    for alias in node.names:
                        if _references_retired_shim(mod_parts + [alias.name]):
                            violations.append(
                                f"{rel}:{node.lineno}: from {prefix_str} import {alias.name}"
                            )

    assert not violations, (
        "Retired taxonomy shims must not be imported under binder/:\n"
        + "\n".join(violations)
    )


def test_binder_core_never_imports_checks_or_commands() -> None:
    """binder/cli/core/ must not import checks or commands at runtime."""
    core_dir = REPO_ROOT / "binder" / "cli" / "core"
    violations = _find_layer_violations(core_dir, frozenset({"checks", "commands"}))
    assert not violations, (
        "binder/cli/core/ must not import binder/cli/checks/ or binder/cli/commands/:\n"
        + "\n".join(violations)
    )


def test_binder_checks_never_import_commands() -> None:
    """binder/cli/checks/ must not import commands at runtime."""
    checks_dir = REPO_ROOT / "binder" / "cli" / "checks"
    violations = _find_layer_violations(checks_dir, frozenset({"commands"}))
    assert not violations, (
        "binder/cli/checks/ must not import binder/cli/commands/:\n"
        + "\n".join(violations)
    )
