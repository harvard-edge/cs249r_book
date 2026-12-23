"""The formatters in ``mlsysim.fmt``, and the ones a cell uses before importing them."""

from __future__ import annotations

import ast
import re
from importlib import import_module
from importlib.util import find_spec
from typing import Iterator, NamedTuple, Optional

from binder.topics.math.markdown import Cell

_FORMATTERS = frozenset(
    """
    fmt fmt_acceleration fmt_angle fmt_angular_acceleration fmt_angular_velocity fmt_area
    fmt_arithmetic_intensity fmt_bandwidth fmt_battery_capacity fmt_capacitance
    fmt_carbon_intensity fmt_charge fmt_compute_efficiency fmt_count fmt_count_range
    fmt_current fmt_decibel fmt_density fmt_display_math fmt_emissions fmt_energy
    fmt_energy_per_bit fmt_energy_per_byte fmt_energy_per_flop fmt_energy_per_op fmt_eur
    fmt_flop_rate fmt_flops fmt_flow_rate fmt_force fmt_force_rate fmt_fps fmt_frac
    fmt_frequency fmt_heat_capacity fmt_heat_flux fmt_illuminance fmt_inductance
    fmt_inertia fmt_int fmt_jerk fmt_latency fmt_length fmt_magnitude fmt_mass
    fmt_mass_flow fmt_mass_flow_rate fmt_math fmt_memory fmt_memory_capacity
    fmt_motor_constant fmt_multiple fmt_multiple_range fmt_ops_rate fmt_params fmt_percent
    fmt_percent_range fmt_power fmt_power_rate fmt_pp fmt_qty fmt_qty_int fmt_qty_range
    fmt_range fmt_rate fmt_ratio fmt_resistance fmt_sci fmt_sci_flops fmt_sci_qty
    fmt_specific_heat fmt_stiffness fmt_temperature fmt_temperature_rate fmt_text
    fmt_thermal_resistance fmt_time fmt_time_range fmt_token_rate fmt_tokens fmt_torque
    fmt_torque_constant fmt_torque_rate fmt_unit fmt_usd fmt_usd_range fmt_val
    fmt_velocity fmt_voltage fmt_volume fmt_volumetric_flow fmt_water fmt_water_intensity
    fmt_water_rate fmt_word
    """.split()
)
_HELPERS = frozenset({"MarkdownStr", "assert_qty_close", "check", "sci_latex"})
_NOT_IN_PACKAGE = frozenset({"fmt_word", "sci_latex"})  # exported by mlsysim.fmt, not by mlsysim

_CALL = re.compile(r"\b([A-Za-z_]\w*)\s*\(")
_IMPORT = re.compile(r"\bfrom\s+(mlsysim(?:\.fmt)?)\s+import\s+(\([^)]*\)|[^\n(]+)")


def _exports(module: str, fallback: frozenset[str]) -> frozenset[str]:
    """Return the formatters that ``from module import *`` provides.

    Without an installed ``mlsysim``, return ``fallback``. The repository also has a folder
    of that name around the package. Importing the folder would hide the package from the
    notation checks, which import it later.
    """
    package = find_spec("mlsysim")
    if package is None or package.origin is None:
        return fallback
    try:
        found = import_module(module)
    except Exception:  # a broken install must not stop the check
        return fallback
    names = getattr(found, "__all__", None) or dir(found)
    formatters = frozenset(n for n in names if n.startswith("fmt") or n in _HELPERS)
    return formatters if {"fmt", "check"} <= formatters else fallback


IN_PACKAGE = _exports("mlsysim", (_FORMATTERS | _HELPERS) - _NOT_IN_PACKAGE)
ALL = _FORMATTERS | _HELPERS | IN_PACKAGE | _exports("mlsysim.fmt", frozenset())


def called_helpers(code: str) -> set[str]:
    """Return the formatters and helpers called in a piece of code."""
    return ALL.intersection(_CALL.findall(code))


class Use(NamedTuple):
    """A call to a formatter that no earlier code imported."""

    name: str
    line: int


def uses_before_import(cells: list[Cell]) -> Iterator[Use]:
    """Yield each use once per line. Cells share one namespace, in page order."""
    imported: set[str] = set()
    for cell in cells:
        seen = set()
        for event in _events(cell.tree) if cell.tree else _events_by_line(cell):
            if event.kind == "import":
                imported |= event.names
            elif event.kind == "delete":
                imported -= event.names
            else:
                for name in event.names - imported:
                    use = Use(name, cell.first + event.line - 1)
                    if use not in seen:
                        seen.add(use)
                        yield use


class _Event(NamedTuple):
    """An import, deletion, or call of formatters, in the order Python meets them."""

    kind: str
    names: set[str]
    line: int


class _Scope(NamedTuple):
    """A function or class body, with the formatters it has imported so far."""

    is_function: bool
    imported: set[str]


def _events(tree: ast.Module) -> Iterator[_Event]:
    """Yield what a cell does to the shared namespace, and each formatter it calls.

    An import inside a function or class serves only that body. A call inside a
    function is judged where the function is defined, so an import must come before
    the function that uses it.

    Not handled, because no chapter does it and ``check code --scope exec`` would fail:
    a local import that hides a global one, an import on one branch only, and ``del``
    inside a function.
    """

    def visit(node: ast.AST, scopes: tuple[_Scope, ...]) -> Iterator[_Event]:
        if isinstance(node, ast.ImportFrom) and node.module in ("mlsysim", "mlsysim.fmt"):
            if scopes:
                scopes[-1].imported.update(_bound_by(node))
            else:
                yield _Event("import", _bound_by(node), node.lineno)
            return
        if isinstance(node, ast.Delete) and not scopes:
            names = {target.id for target in node.targets if isinstance(target, ast.Name)}
            yield _Event("delete", names, node.lineno)
            return
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.ClassDef)):
            yield from _visit_definition(node, scopes)
            return
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in ALL:
            if node.func.id not in _visible(scopes):
                yield _Event("call", {node.func.id}, node.lineno)
        for child in ast.iter_child_nodes(node):
            yield from visit(child, scopes)

    def _visit_definition(node: ast.AST, scopes: tuple[_Scope, ...]) -> Iterator[_Event]:
        # Decorators, defaults, and base classes run outside the new body.
        outside = list(getattr(node, "decorator_list", []))
        if isinstance(node, ast.ClassDef):
            outside += [*node.bases, *(keyword.value for keyword in node.keywords)]
        else:
            outside += [*node.args.defaults, *filter(None, node.args.kw_defaults)]
        for child in outside:
            yield from visit(child, scopes)
        body = _Scope(not isinstance(node, ast.ClassDef), set())
        for child in node.body if isinstance(node.body, list) else [node.body]:
            yield from visit(child, (*scopes, body))

    for statement in tree.body:
        yield from visit(statement, ())


def _visible(scopes: tuple[_Scope, ...]) -> set[str]:
    """Return what the enclosing bodies import. Methods do not see their class's imports."""
    names: set[str] = set()
    for scope in scopes:
        if scope.is_function or scope is scopes[-1]:
            names |= scope.imported
    return names


def _bound_by(node: ast.ImportFrom) -> set[str]:
    """Return the formatter names that an import creates."""
    names: set[str] = set()
    for alias in node.names:
        if alias.name == "*":
            names |= ALL if node.module == "mlsysim.fmt" else IN_PACKAGE
        elif node.module == "mlsysim.fmt" or alias.name in IN_PACKAGE:
            names.add(alias.asname or alias.name)
    return names


def _events_by_line(cell: Cell) -> Iterator[_Event]:
    """Read a cell that is not plain Python, such as one with notebook magics."""
    code = "\n".join(_without_comment(line) for line in cell.lines)
    events = []
    for match in _IMPORT.finditer(code):
        if statement := _parsed_import(match):
            line = code.count("\n", 0, match.start()) + 1
            events.append((match.start(), _Event("import", _bound_by(statement), line)))
    for match in _CALL.finditer(_IMPORT.sub(lambda m: re.sub(r"[^\n]", " ", m[0]), code)):
        if match[1] in ALL:
            line = code.count("\n", 0, match.start()) + 1
            events.append((match.start(), _Event("call", {match[1]}, line)))
    for _, event in sorted(events, key=lambda pair: pair[0]):
        yield event


def _parsed_import(match: re.Match[str]) -> Optional[ast.ImportFrom]:
    """Return the import statement in a match, or None if Python cannot read it."""
    try:
        return ast.parse(match[0].strip()).body[0]
    except SyntaxError:
        return None


def _without_comment(line: str) -> str:
    """Remove a comment from a line, but keep a ``#`` that is inside a string."""
    quote = ""
    for i, character in enumerate(line):
        if quote:
            quote = "" if character == quote and line[i - 1] != "\\" else quote
        elif character in "\"'":
            quote = character
        elif character == "#":
            return line[:i]
    return line
