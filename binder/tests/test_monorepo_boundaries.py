"""AST import boundary guards for Binder and sibling monorepo packages."""

from __future__ import annotations

import ast
import json
import os
import subprocess
import sys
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
    "taxonomy/src",
    "taxonomy/scripts",
)

# Grandfathered binder/cli/ modules that still reference binder/tools/ (direct
# imports, importlib script loaders, or path lookups into binder/tools/).
# Ratchet invariant: this set may ONLY shrink as tools are migrated or retired;
# no new file under binder/cli/ may introduce a dependency on binder/tools/.
GRANDFATHERED_CLI_TO_TOOLS: frozenset[str] = frozenset({
    "binder/cli/commands/audit.py",
    "binder/cli/commands/debug.py",
    "binder/cli/commands/formatting.py",
    "binder/cli/commands/maintenance.py",
    "binder/cli/commands/notation.py",
})

# Checks that run a tool, because the same script also rewrites files when run by hand.
TOPICS_THAT_RUN_TOOLS = frozenset({
    "binder/topics/math/render_audit.py",
    "binder/topics/mlsysim/appendix.py",
    "binder/topics/mlsysim/drift_table.py",
    "binder/topics/mlsysim/pins.py",
})

# Top-level import prefixes owned by Binder (including legacy sys.path shorthands).
BANNED_BINDER_ROOTS = frozenset({"binder", "cli", "core"})

# Legacy non-canonical top-level roots for binder/cli packages.
SHADOW_CLI_ROOTS = frozenset({"cli", "core", "commands", "checks", "layout"})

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
    """mlsysim, labs, tinytorch, taxonomy/src, and taxonomy/scripts must never import binder, cli.*, or core.*."""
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


def _find_cli_to_tools_refs_in_tree(
    tree: ast.AST,
    path: Path | None = None,
) -> list[str]:
    """Return descriptions of every cli->tools import or path/importlib reference in *tree*."""
    refs: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                parts = alias.name.split(".")
                if parts[:2] == ["binder", "tools"] or parts[0] in ("tools", "audit"):
                    refs.append(f"L{node.lineno}: import {alias.name}")
        elif isinstance(node, ast.ImportFrom):
            if node.level == 0:
                parts = node.module.split(".") if node.module else []
                if parts[:2] == ["binder", "tools"] or (parts and parts[0] in ("tools", "audit")):
                    refs.append(f"L{node.lineno}: from {node.module} import ...")
                elif parts == ["binder"] and any(a.name == "tools" for a in node.names):
                    refs.append(f"L{node.lineno}: from binder import tools")
            elif path is not None:
                resolved = _resolve_relative_module(path, node)
                if resolved is not None and (
                    resolved[:2] == ["binder", "tools"]
                    or (resolved == ["binder"] and any(a.name == "tools" for a in node.names))
                ):
                    refs.append(
                        f"L{node.lineno}: from {'.' * node.level}{node.module or ''} import ..."
                    )
        elif isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
            if isinstance(node.right, ast.Constant) and isinstance(node.right.value, str):
                val = node.right.value.strip("/")
                if val == "tools" or val.startswith(("tools/", "binder/tools")):
                    refs.append(f"L{node.lineno}: path / {node.right.value!r}")
        elif isinstance(node, ast.Call):
            func = node.func
            fname = (
                func.attr
                if isinstance(func, ast.Attribute)
                else (func.id if isinstance(func, ast.Name) else "")
            )
            if fname in ("import_module", "spec_from_file_location"):
                for arg in node.args:
                    literal: str | None = None
                    if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                        literal = arg.value
                    elif isinstance(arg, ast.JoinedStr):
                        literal = "".join(
                            part.value
                            for part in arg.values
                            if isinstance(part, ast.Constant) and isinstance(part.value, str)
                        )
                    if literal is not None and (
                        literal.startswith(("binder.tools", "tools.", "audit.", "binder/tools"))
                        or literal in ("tools", "audit")
                    ):
                        refs.append(f"L{node.lineno}: {fname}({literal!r})")
            elif fname == "join":
                for arg in node.args:
                    if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                        val = arg.value.strip("/")
                        if val == "tools" or val.startswith(("tools/", "binder/tools")):
                            refs.append(f"L{node.lineno}: join(..., {arg.value!r})")
    return refs


def test_binder_cli_to_tools_imports_ratcheted() -> None:
    """binder/cli/ dependencies on binder/tools/ are strictly ratcheted and may only shrink."""
    # Self-check: ensure the AST detector catches direct imports, importlib calls, and path joins.
    for sample in (
        "from binder.tools.audit import scan\n",
        "import importlib\nimportlib.import_module('binder.tools.audit.scan')\n",
        "from pathlib import Path\np = Path('.') / 'binder' / 'tools' / 'x.py'\n",
    ):
        assert _find_cli_to_tools_refs_in_tree(ast.parse(sample)), (
            f"AST ratchet detector failed to flag sample: {sample!r}"
        )

    cli_dir = REPO_ROOT / "binder" / "cli"
    offenders: dict[str, list[str]] = {}
    for path in _iter_python_files(cli_dir):
        rel = path.relative_to(REPO_ROOT).as_posix()
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=rel)
        refs = _find_cli_to_tools_refs_in_tree(tree, path=path)
        if refs:
            offenders[rel] = refs

    new_offenders = sorted(set(offenders) - GRANDFATHERED_CLI_TO_TOOLS)
    assert not new_offenders, (
        "New binder/cli/ -> binder/tools/ coupling introduced (ratchet violation):\n"
        + "\n".join(
            f"  {rel}: {', '.join(offenders[rel])}" for rel in new_offenders
        )
    )

    stale_entries = sorted(GRANDFATHERED_CLI_TO_TOOLS - set(offenders))
    assert not stale_entries, (
        "Remove cleaned-up files from GRANDFATHERED_CLI_TO_TOOLS so the ratchet shrinks:\n"
        + "\n".join(f"  {rel}" for rel in stale_entries)
    )


def test_only_listed_topics_use_tools() -> None:
    """A check is complete in its topic folder; the listed ones run a script in binder/tools/."""
    users = set()
    for path in _iter_python_files(REPO_ROOT / "binder" / "topics"):
        rel = path.relative_to(REPO_ROOT).as_posix()
        text = path.read_text(encoding="utf-8")
        tree = ast.parse(text, filename=rel)
        runs_script = '_SCRIPT = "binder/tools/' in text
        if runs_script or _find_cli_to_tools_refs_in_tree(tree, path=path):
            users.add(rel)
    assert users == TOPICS_THAT_RUN_TOOLS


def test_binder_cli_taxonomy_isolation() -> None:
    """binder/cli/ must import taxonomy via public mlsys_taxonomy, never internal taxonomy.src.*."""
    cli_dir = REPO_ROOT / "binder" / "cli"
    violations: list[str] = []
    for path in _iter_python_files(cli_dir):
        rel = path.relative_to(REPO_ROOT).as_posix()
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=rel)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name.split(".", 1)[0] == "taxonomy":
                        violations.append(f"{rel}:{node.lineno}: import {alias.name}")
            elif isinstance(node, ast.ImportFrom):
                if node.level == 0 and node.module and node.module.split(".", 1)[0] == "taxonomy":
                    violations.append(f"{rel}:{node.lineno}: from {node.module} import ...")

    assert not violations, (
        "binder/cli/ must import mlsys_taxonomy.*, never internal taxonomy.* paths:\n"
        + "\n".join(violations)
    )

    concept_maps_path = REPO_ROOT / "binder" / "topics" / "concepts" / "maps.py"
    tree = ast.parse(concept_maps_path.read_text(encoding="utf-8"), filename=str(concept_maps_path))
    imports_mlsys_taxonomy = any(
        (
            isinstance(node, ast.Import)
            and any(a.name.split(".", 1)[0] == "mlsys_taxonomy" for a in node.names)
        )
        or (
            isinstance(node, ast.ImportFrom)
            and node.level == 0
            and bool(node.module)
            and node.module.split(".", 1)[0] == "mlsys_taxonomy"
        )
        for node in ast.walk(tree)
    )
    assert imports_mlsys_taxonomy, (
        "binder/topics/concepts/maps.py must import from mlsys_taxonomy"
    )


def test_binder_checks_never_import_commands() -> None:
    """binder/cli/checks/ must not import commands at runtime."""
    checks_dir = REPO_ROOT / "binder" / "cli" / "checks"
    violations = _find_layer_violations(checks_dir, frozenset({"commands"}))
    assert not violations, (
        "binder/cli/checks/ must not import binder/cli/commands/:\n"
        + "\n".join(violations)
    )


def test_binder_cli_uses_canonical_imports_only() -> None:
    """Every Python file under binder/ (including binder/binder) uses canonical binder.cli.* imports."""
    binder_dir = REPO_ROOT / "binder"
    scanned = _iter_python_files(binder_dir)
    launcher = binder_dir / "binder"
    if launcher.is_file():
        scanned.append(launcher)
    assert len(scanned) > 100, (
        f"Expected >100 Python files under binder/, found {len(scanned)}"
    )

    violations: list[str] = []
    for path in scanned:
        rel = path.relative_to(REPO_ROOT).as_posix()
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=rel)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".", 1)[0]
                    if top in SHADOW_CLI_ROOTS:
                        violations.append(f"{rel}:{node.lineno}: import {alias.name}")
            elif isinstance(node, ast.ImportFrom):
                if node.level == 0 and node.module:
                    top = node.module.split(".", 1)[0]
                    if top in SHADOW_CLI_ROOTS:
                        violations.append(
                            f"{rel}:{node.lineno}: from {node.module} import ..."
                        )

    assert not violations, (
        "Non-canonical imports found under binder/ (use binder.cli.* instead):\n"
        + "\n".join(violations)
    )


def test_binder_cli_no_split_brain_sys_modules(monkeypatch, tmp_path: Path) -> None:
    """Loading Binder CLI entry points and core/check modules creates zero duplicate sys.modules."""
    monkeypatch.chdir(REPO_ROOT)

    import binder.cli.checks.bib_lint  # noqa: F401
    import binder.cli.core.bib_parser  # noqa: F401
    import binder.cli.core.project_config  # noqa: F401
    import binder.cli.core.qmd  # noqa: F401
    import binder.cli.main

    cli = binder.cli.main.MLSysBookCLI()
    _ = cli.validate_command
    _ = cli.build_command
    _ = cli.layout_command

    cli_root = (REPO_ROOT / "binder" / "cli").resolve()
    by_file: dict[Path, list[str]] = {}
    for mod_name, mod in list(sys.modules.items()):
        mod_file = getattr(mod, "__file__", None)
        if not isinstance(mod_file, str):
            continue
        try:
            resolved = Path(mod_file).resolve()
        except OSError:
            continue
        if resolved.is_relative_to(cli_root):
            by_file.setdefault(resolved, []).append(mod_name)

    assert len(by_file) >= 10, (
        f"Expected >=10 loaded modules under binder/cli/, found {len(by_file)}"
    )

    duplicates = {
        path.relative_to(REPO_ROOT).as_posix(): sorted(names)
        for path, names in by_file.items()
        if len(names) > 1
    }
    assert not duplicates, (
        f"Split-brain sys.modules entries under binder/cli/: {duplicates}"
    )

    shadow_modules = sorted(
        name
        for name in sys.modules
        if name.split(".", 1)[0] in SHADOW_CLI_ROOTS
    )
    assert not shadow_modules, (
        f"Shadow top-level CLI modules loaded in sys.modules: {shadow_modules}"
    )

    # Verify the ./binder/binder launcher strips binder/ and never leaves
    # <repo_root>/binder or <repo_root>/binder/cli on sys.path.
    probe_out = tmp_path / "launcher_sys_path.json"
    (tmp_path / "sitecustomize.py").write_text(
        "import atexit, json, sys\n"
        f"_OUT = {str(probe_out)!r}\n"
        "def _dump():\n"
        "    with open(_OUT, 'w', encoding='utf-8') as f:\n"
        "        json.dump({'sys_path': list(sys.path), 'modules': sorted(sys.modules)}, f)\n"
        "atexit.register(_dump)\n",
        encoding="utf-8",
    )
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    env["PYTHONPATH"] = str(tmp_path)
    proc = subprocess.run(
        [sys.executable, str(REPO_ROOT / "binder" / "binder"), "--help"],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, (
        f"binder/binder --help failed:\n{proc.stdout}\n{proc.stderr}"
    )
    probe_data = json.loads(probe_out.read_text(encoding="utf-8"))
    launcher_sys_path = probe_data["sys_path"]
    resolved_root = str(REPO_ROOT.resolve())
    shadow_paths = {
        str((REPO_ROOT / "binder").resolve()),
        str((REPO_ROOT / "binder" / "cli").resolve()),
    }
    assert resolved_root in launcher_sys_path, (
        f"Repository root {resolved_root!r} missing from binder/binder sys.path: {launcher_sys_path}"
    )
    leaked_paths = [p for p in launcher_sys_path if p in shadow_paths]
    assert not leaked_paths, (
        f"binder/binder leaked shadow directories onto sys.path: {leaked_paths}"
    )
    leaked_modules = sorted(
        name
        for name in probe_data["modules"]
        if name.split(".", 1)[0] in SHADOW_CLI_ROOTS
    )
    assert not leaked_modules, (
        f"binder/binder loaded shadow top-level CLI modules: {leaked_modules}"
    )


def test_main_configures_texinputs(monkeypatch) -> None:
    """binder.cli.main:main configures TEXINPUTS with books/assets/tikz// for TeX builds."""
    expected_assets = f"{(REPO_ROOT / 'books' / 'assets' / 'tikz').resolve()}//"
    probe = (
        "import contextlib, io, json, os, sys\n"
        "from binder.cli.main import main\n"
        "sys.argv = ['binder', '--help']\n"
        "with contextlib.redirect_stdout(io.StringIO()):\n"
        "    try:\n"
        "        main()\n"
        "    except SystemExit as exc:\n"
        "        assert exc.code in (0, None), f'Unexpected exit code: {exc.code}'\n"
        "print(json.dumps({'texinputs': os.environ.get('TEXINPUTS', '')}))\n"
    )

    # Case 1: TEXINPUTS initially unset -> prepends assets// and keeps trailing separator.
    env_unset = {k: v for k, v in os.environ.items() if k not in ("TEXINPUTS", "PYTHONPATH")}
    proc_unset = subprocess.run(
        [sys.executable, "-c", probe],
        cwd=REPO_ROOT,
        env=env_unset,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_unset.returncode == 0, (
        f"main(--help) failed with TEXINPUTS unset:\n{proc_unset.stdout}\n{proc_unset.stderr}"
    )
    texinputs_unset = json.loads(proc_unset.stdout.strip().splitlines()[-1])["texinputs"]
    assert texinputs_unset, "TEXINPUTS was not configured by binder.cli.main:main"
    assert texinputs_unset.split(os.pathsep)[0] == expected_assets
    assert texinputs_unset.endswith(os.pathsep), (
        f"TEXINPUTS must retain trailing '{os.pathsep}' so TeX keeps default search paths: "
        f"{texinputs_unset!r}"
    )

    # Case 2: TEXINPUTS preset -> prepends assets// and preserves existing entries.
    env_preset = dict(env_unset)
    env_preset["TEXINPUTS"] = f"/custom/tex//{os.pathsep}"
    proc_preset = subprocess.run(
        [sys.executable, "-c", probe],
        cwd=REPO_ROOT,
        env=env_preset,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_preset.returncode == 0, (
        f"main(--help) failed with TEXINPUTS preset:\n{proc_preset.stdout}\n{proc_preset.stderr}"
    )
    texinputs_preset = json.loads(proc_preset.stdout.strip().splitlines()[-1])["texinputs"]
    parts_preset = texinputs_preset.split(os.pathsep)
    assert parts_preset[0] == expected_assets
    assert "/custom/tex//" in parts_preset

    # Case 3: TEXINPUTS already contains assets// -> idempotent (no duplicate entry).
    env_idem = dict(env_unset)
    env_idem["TEXINPUTS"] = texinputs_preset
    proc_idem = subprocess.run(
        [sys.executable, "-c", probe],
        cwd=REPO_ROOT,
        env=env_idem,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_idem.returncode == 0, (
        f"main(--help) failed on idempotent TEXINPUTS check:\n{proc_idem.stdout}\n{proc_idem.stderr}"
    )
    texinputs_idem = json.loads(proc_idem.stdout.strip().splitlines()[-1])["texinputs"]
    assert texinputs_idem.split(os.pathsep).count(expected_assets) == 1

    # Case 4: Relative repo_root (Path(".")) resolves to an absolute path in TEXINPUTS.
    from binder.cli.main import _configure_texinputs

    monkeypatch.chdir(REPO_ROOT)
    monkeypatch.delenv("TEXINPUTS", raising=False)
    _configure_texinputs(Path("."))
    rel_texinputs = os.environ.get("TEXINPUTS", "")
    first_entry = rel_texinputs.split(os.pathsep)[0]
    assert first_entry == expected_assets
    assert Path(first_entry.removesuffix("//")).is_absolute()
