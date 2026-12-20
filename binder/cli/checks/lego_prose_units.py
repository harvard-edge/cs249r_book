#!/usr/bin/env python3
"""Flag redundant unit/currency tokens after closed ``{python} *_str`` prose refs.

Policy
------
Only **closed** exports (domain formatters, ``fmt_qty``, ``fmt_percent`` with
``style='prose'|'symbol'``, ``fmt_count(scale=...)``, ``fmt_multiple``, or
``*_unit_str`` names fed by open ``fmt()`` on a unit-suffixed name) carry their
own unit glyph. Prose must not repeat that unit after the ref.

**Open** exports (``fmt()``, ``fmt_int()`` on bare scalars, ``fmt_percent`` with
``style='number'``) intentionally leave the unit to prose — ``32 GPUs``,
``95 percent``, ``10 ms``, ``295 FLOP/byte`` are valid when the export is open.

Complements ``binder/cli/checks/fmt_prose_contract.py`` (percent/USD/scale/mult glyph rules).
This checker owns **domain-unit** duplication: bandwidth, FLOP rate, arithmetic
intensity, memory, carbon intensity, length, power, latency, etc.

Legacy inline LEGO suppressions are skipped by this checker,
but authored chapters should not introduce them; use source-of-truth values or a
queued ``lego-ok-block`` exception instead.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

try:
    from ..core.qmd import iter_qmd_files
except ImportError:
    try:
        from core.qmd import iter_qmd_files
    except ImportError:
        try:
            from binder.cli.core.qmd import iter_qmd_files
        except ImportError:
            import sys as _sys
            _cli_dir = str(Path(__file__).resolve().parents[1])
            if _cli_dir not in _sys.path:
                _sys.path.insert(0, _cli_dir)
            from core.qmd import iter_qmd_files

REPO_ROOT = Path(__file__).resolve().parents[3]
CONTENTS = REPO_ROOT  / "books"

CELL_START = re.compile(r"^```\{python\}")
CELL_END = re.compile(r"^```\s*$")
FENCE_START = re.compile(r"^```")
CLASS = re.compile(r"^class\s+(\w+)", re.M)

# Closed export assignments in LEGO OUTPUT sections.
CLOSED_DOMAIN_FMT = re.compile(
    r"^\s*(?P<name>\w+_str)\s*=\s*"
    r"(?:fmt_qty|fmt_power|fmt_energy|fmt_bandwidth|fmt_memory|fmt_memory_capacity|fmt_emissions|"
    r"fmt_latency|fmt_percent|fmt_rate|fmt_fps|fmt_usd|fmt_eur|fmt_time|fmt_tokens|fmt_params|"
    r"fmt_area|fmt_heat_flux|fmt_specific_heat|fmt_flop_rate|fmt_flops|fmt_ops_rate|fmt_arithmetic_intensity|"
    r"fmt_energy_per_byte|fmt_energy_per_bit|fmt_energy_per_flop|fmt_energy_per_op|"
    r"fmt_compute_efficiency|fmt_length|fmt_carbon_intensity|fmt_throughput|"
    r"fmt_water|fmt_water_rate|fmt_water_intensity|fmt_token_rate|"
    r"fmt_temperature|fmt_temperature_rate|fmt_decibel|fmt_illuminance|"
    r"fmt_force|fmt_force_rate|fmt_mass|fmt_angular_velocity|fmt_angular_acceleration|"
    r"fmt_torque|fmt_torque_rate|fmt_torque_constant|fmt_motor_constant|fmt_velocity|fmt_acceleration|"
    r"fmt_voltage|fmt_current|fmt_resistance|fmt_jerk|fmt_inertia|fmt_frequency|"
    r"fmt_thermal_resistance|fmt_heat_capacity|fmt_density|fmt_mass_flow|fmt_mass_flow_rate|"
    r"fmt_volumetric_flow|fmt_flow_rate|fmt_charge|fmt_battery_capacity|fmt_angle|fmt_inductance|fmt_capacitance|fmt_power_rate|"
    r"fmt_stiffness|fmt_volume|fmt_sci_qty)\s*\(",
    re.M | re.I,
)
CLOSED_NAME_OPEN_FMT = re.compile(
    r"^\s*(?P<name>\w+_(?:w|kw|mw|j|mj|wh|kwh|mwh|gwh|gb|tb|gib|ms|s|kg|gbps|tflop|tonnes?)_str)\s*=\s*fmt\s*\(",
    re.M | re.I,
)
FMT_SUFFIX = re.compile(
    r"(\w+_str)\s*=\s*fmt(?:_int|_percent|_unit|_val)?\([^)]*suffix\s*=\s*['\"]([^'\"]+)['\"]",
    re.M,
)

# Unit/currency tokens immediately after a closing backtick on a _str ref.
PROSE_UNIT_AFTER_REF = re.compile(
    r"`\{python\}\s+([A-Za-z_][\w.]*_str)`\s*"
    r"((?:"
    r"FLOPs?/byte|flops?/byte|g/kWh|kg/kWh|km/h|"
    r"ms|mW|MW|GW|kW|Wh|kWh|MWh|GWh|"
    r"pJ/byte|pJ/bit|pJ/FLOP|pJ/flop|pJ/op|pJ/operation|pJ|"
    r"GB|MB|KB|GiB|TiB|TB|"
    r"mm²|mm\^2|cm²|cm\^2|m²|m\^2|W/cm²|W/cm\^2|"
    r"seconds?|secs?|minutes?|mins?|hours?|hrs?|weeks?|months?|years?|"
    r"percent|GPUs?|QPS|FPS|FLOPS|TFLOP/?s|PFLOP/?s|GFLOP/?s|"
    r"flights?|tokens?|images?|nodes?|servers?|"
    r"rad/s|N/ms|N/s|kN/s|N·m|m/s|kg|grams?|kilograms?|newtons?|"
    r"USD|x|tonnes?|metric tons?"
    r")\b|\$|%|×)",
    re.I,
)

# Name suffix → prose tokens that duplicate the closed export.
_SUFFIX_UNITS: dict[str, frozenset[str]] = {
    "w": frozenset({"w", "watt", "watts", "mw"}),
    "kw": frozenset({"kw", "kilowatt", "kilowatts"}),
    "mw": frozenset({"mw", "megawatt", "megawatts"}),
    "wh": frozenset({"wh", "watt-hour", "watt-hours"}),
    "kwh": frozenset({"kwh", "kilowatt-hour", "kilowatt-hours"}),
    "mwh": frozenset({"mwh", "megawatt-hour", "megawatt-hours"}),
    "gwh": frozenset({"gwh"}),
    "gb": frozenset({"gb", "gib", "gigabyte", "gigabytes"}),
    "tb": frozenset({"tb", "tib", "terabyte", "terabytes"}),
    "gib": frozenset({"gib", "gb"}),
    "ms": frozenset({"ms", "millisecond", "milliseconds"}),
    "s": frozenset({"s", "sec", "secs", "second", "seconds"}),
    "kg": frozenset({"kg", "kilogram", "kilograms"}),
    "tonnes": frozenset({"t", "tonne", "tonnes", "metric ton", "metric tons"}),
    "tonne": frozenset({"t", "tonne", "tonnes", "metric ton", "metric tons"}),
    "gbps": frozenset({"gbps", "gb/s", "gib/s"}),
    "m": frozenset({"m", "meter", "meters", "metre", "metres"}),
    "km": frozenset({"km", "kilometer", "kilometers", "kilometre", "kilometres"}),
    "tflop": frozenset({"tflop", "tflops", "tflop/s", "tflops/s"}),
    "mm2": frozenset({"mm²", "mm^2", "square millimeter", "square millimeters"}),
    "cm2": frozenset({"cm²", "cm^2", "square centimeter", "square centimeters"}),
    "m2": frozenset({"m²", "m^2", "square meter", "square meters"}),
    "w_per_cm2": frozenset({"w/cm²", "w/cm^2", "w per square centimeter"}),
}

_FMT_UNITS: dict[str, frozenset[str]] = {
    "fmt_percent": frozenset({"percent", "%"}),
    "fmt_usd": frozenset({"$", "usd"}),
    "fmt_eur": frozenset({"eur"}),
    "fmt_rate": frozenset({"qps", "fps", "tflop/s", "tflops/s", "gb/s", "tb/s", "km/h"}),
    "fmt_fps": frozenset({"fps"}),
    "fmt_flop_rate": frozenset({"flop/s", "flops/s", "tflop/s", "tflops/s", "pflop/s", "pflops/s", "gflop/s"}),
    "fmt_flops": frozenset({"flop", "flops", "kflop", "mflop", "gflop", "tflop", "pflop"}),
    "fmt_ops_rate": frozenset({"ops/s", "tops", "tops/s"}),
    "fmt_arithmetic_intensity": frozenset({"flop/byte", "flops/byte"}),
    "fmt_energy_per_byte": frozenset({"pj/byte"}),
    "fmt_energy_per_bit": frozenset({"pj/bit"}),
    "fmt_energy_per_flop": frozenset({"pj/flop", "pj/flops", "pj"}),
    "fmt_energy_per_op": frozenset({"pj/op", "pj/operation", "pj"}),
    "fmt_length": frozenset({"m", "meter", "meters", "metre", "metres", "km", "kilometer", "kilometers"}),
    "fmt_compute_efficiency": frozenset({"tflop/s/w", "tflops/s/w"}),
    "fmt_carbon_intensity": frozenset({"g/kwh", "kg/kwh"}),
    "fmt_bandwidth": frozenset({"gb/s", "tb/s", "gib/s", "tib/s", "mb/s", "kb/s"}),
    "fmt_emissions": frozenset({"t", "tonne", "tonnes", "metric ton", "metric tons", "kg", "g"}),
    "fmt_latency": frozenset({"ns", "us", "µs", "ms", "s", "sec", "secs", "second", "seconds",
                               "minute", "minutes", "hour", "hours"}),
    "fmt_time": frozenset({"ns", "us", "µs", "ms", "s", "sec", "secs", "second", "seconds",
                           "minute", "minutes", "hour", "hours"}),
    "fmt_power": frozenset({"w", "kw", "mw", "gw", "watt", "watts", "kilowatt", "megawatt"}),
    "fmt_energy": frozenset({"wh", "kwh", "mwh", "gwh", "j", "kj", "mj"}),
    "fmt_area": frozenset({"mm²", "mm^2", "cm²", "cm^2", "m²", "m^2", "square millimeter",
                           "square millimeters", "square centimeter", "square centimeters",
                           "square meter", "square meters"}),
    "fmt_heat_flux": frozenset({"w/cm²", "w/cm^2", "w per square centimeter"}),
    "fmt_memory": frozenset({"b", "kb", "mb", "gb", "tb", "gib", "tib"}),
    "fmt_mass": frozenset({"kg", "kilogram", "kilograms", "g", "gram", "grams", "t", "tonne", "tonnes", "mg"}),
    "fmt_force": frozenset({"n", "newton", "newtons", "kn", "kilonewton", "kilonewtons"}),
    "fmt_force_rate": frozenset({"n/s", "n/ms", "kn/s"}),
    "fmt_angular_velocity": frozenset({"rad/s", "deg/s", "rpm"}),
    "fmt_angular_acceleration": frozenset({"rad/s²", "rad/s^2", "deg/s²", "deg/s^2"}),
    "fmt_torque": frozenset({"n·m", "n*m", "nm", "newton-meter", "newton-meters"}),
    "fmt_torque_rate": frozenset({"n·m/s", "n*m/s", "nm/s"}),
    "fmt_velocity": frozenset({"m/s", "km/h", "mm/s"}),
    "fmt_qty": frozenset(),  # resolved from name suffix when present
}


def _name_suffix_units(name: str) -> frozenset[str]:
    """Return the unit tokens implied by an export name's unit suffix (e.g. ``_gb_str``), or an empty set."""
    m = re.search(
        r"_(w|kw|mw|j|mj|wh|kwh|mwh|gwh|gb|tb|gib|ms|s|kg|gbps|m|km|mm2|cm2|m2|w_per_cm2|tflop|tonnes?|tonne)_str$",
        name,
        re.I,
    )
    if not m:
        return frozenset()
    key = m.group(1).lower()
    if key.endswith("s") and key not in _SUFFIX_UNITS and key[:-1] in _SUFFIX_UNITS:
        key = key[:-1]
    return _SUFFIX_UNITS.get(key, frozenset())


def _closed_units_from_code(code: str, cls: str) -> dict[str, frozenset[str]]:
    """Map ``Class.export_str`` → normalized unit tokens the export already carries."""
    out: dict[str, frozenset[str]] = {}

    for m in CLOSED_DOMAIN_FMT.finditer(code):
        name = m.group("name")
        fmt_name = re.search(
            r"=\s*(fmt_\w+)", m.group(0), re.I
        ).group(1).lower()
        units = set(_FMT_UNITS.get(fmt_name, frozenset()))
        units |= _name_suffix_units(name)
        out[f"{cls}.{name}"] = frozenset(u.lower() for u in units)

    for m in CLOSED_NAME_OPEN_FMT.finditer(code):
        name = m.group("name")
        out[f"{cls}.{name}"] = _name_suffix_units(name)

    for attr, suffix in FMT_SUFFIX.findall(code):
        norm = suffix.strip().lower().lstrip("~")
        tokens = {norm}
        if norm in {"%", "percent"}:
            tokens |= {"percent", "%"}
        out[f"{cls}.{attr}"] = frozenset(tokens)

    return out


def _closed_map_from_cells(lines: list[str]) -> dict[str, frozenset[str]]:
    """Build the ``Class.export_str`` to carried-unit map from every Python cell in a file.

    Each cell is attributed to the first class it defines; cells without a
    class are ignored.
    """
    out: dict[str, frozenset[str]] = {}
    in_cell = False
    buf: list[str] = []
    for line in lines:
        if CELL_START.match(line):
            in_cell = True
            buf = []
            continue
        if in_cell and CELL_END.match(line):
            in_cell = False
            code = "\n".join(buf)
            cls_m = CLASS.search(code)
            if cls_m:
                out.update(_closed_units_from_code(code, cls_m.group(1)))
            continue
        if in_cell:
            buf.append(line)
    return out


def _normalize_unit(token: str) -> str:
    """Lowercase a prose unit token and fold equivalent spellings (``USD``/``$``, ``%``/percent, ``×``/x, FLOPs/FLOP)."""
    t = token.strip().lower()
    if t in {"$", "usd"}:
        return "$"
    if t in {"%", "percent"}:
        return "percent"
    if t in {"x", "×"}:
        return "x"
    if t.startswith("metric ton"):
        return "metric tons" if t.endswith("s") else "metric ton"
    # Normalize slash compounds (FLOP/byte, g/kWh, TFLOP/s, …).
    t = t.replace("flops/", "flop/").replace("tflops/", "tflop/").replace("gflops/", "gflop/")
    return t


def _unit_duplicates_closed(token: str, closed_units: frozenset[str]) -> bool:
    """Return True if a prose unit token repeats a unit the closed export already carries.

    Matches when the normalized token equals, contains, or is contained in a
    carried unit, or, for tokens of four characters or fewer, shares a
    suffix with one. An empty ``closed_units`` never matches.
    """
    if not closed_units:
        return False
    norm = _normalize_unit(token)
    for cu in closed_units:
        if norm == cu:
            return True
        if norm in cu or cu in norm:
            return True
        # ms ↔ millisecond style loose match for short tokens only
        if len(norm) <= 4 and (norm.endswith(cu) or cu.endswith(norm)):
            return True
    return False


def _line_hits(line: str, closed_map: dict[str, frozenset[str]]) -> list[str]:
    """Return a message for each closed ``_str`` ref on a prose line that is followed by a duplicate unit.

    Lines containing ``<!-- lego-ok`` are skipped, and a ``$`` that is
    evidently a math delimiter is not treated as currency.
    """
    if "<!-- lego-ok" in line:
        return []
    hits: list[str] = []
    for m in PROSE_UNIT_AFTER_REF.finditer(line):
        ref = m.group(1)
        unit_token = m.group(2)
        after = line[m.end() :].lstrip()
        # LaTeX math delimiter ($\times$, $\approx$, …) — not a duplicate USD glyph.
        if unit_token == "$" and after.startswith("\\"):
            continue
        # LaTeX math close delimiter, not currency.
        if unit_token == "$" and (after.startswith(")") or after.startswith("**") or after.startswith("|")):
            continue
        closed_units = closed_map.get(ref, frozenset())
        if not _unit_duplicates_closed(unit_token, closed_units):
            continue
        hits.append(
            f"duplicate unit '{unit_token}' after closed export {ref.split('.')[-1]}"
        )
    return hits


def check_file(path: Path) -> list[tuple[int, str, list[str]]]:
    """Return ``(lineno, snippet, messages)`` for prose lines that repeat a closed export's unit.

    Lines inside Python cells and other fenced blocks are skipped; snippets
    are truncated to 120 characters.
    """
    lines = path.read_text(encoding="utf-8").splitlines()
    closed_map = _closed_map_from_cells(lines)
    issues: list[tuple[int, str, list[str]]] = []

    in_python = False
    in_fence = False
    for lineno, raw in enumerate(lines, start=1):
        line = raw.rstrip()
        if CELL_START.match(line):
            in_python = True
            continue
        if in_python:
            if CELL_END.match(line):
                in_python = False
            continue
        if FENCE_START.match(line) and not line.startswith("```{python}"):
            in_fence = not in_fence
            continue
        if in_fence:
            continue

        hits = _line_hits(line, closed_map)
        if hits:
            issues.append((lineno, line.strip()[:120], hits))

    return issues


def main() -> int:
    """Check the given QMD files or directories (default: all of ``books/``) and print violations per file.

    Relative paths resolve against the repository root. Returns 1 if any
    file has a violation, otherwise 0.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="*", type=Path, help="QMD files (default: all contents)")
    args = parser.parse_args()
    if args.paths:
        expanded: list[Path] = []
        for path in args.paths:
            p = path if path.is_absolute() else REPO_ROOT / path
            if p.is_dir():
                expanded.extend(iter_qmd_files(p))
            elif p.suffix == ".qmd":
                expanded.append(p)
        paths = expanded
    else:
        paths = iter_qmd_files(CONTENTS)
    failures = 0
    total = 0
    for path in paths:
        p = path if path.is_absolute() else REPO_ROOT / path
        if not p.exists() or p.suffix != ".qmd":
            continue
        issues = check_file(p)
        total += 1
        if not issues:
            continue
        failures += 1
        print(f"\n{p.relative_to(REPO_ROOT)}")
        for lineno, snippet, labels in issues:
            uniq = ", ".join(dict.fromkeys(labels))
            print(f"  L{lineno}: {uniq}")
            print(f"    {snippet}")
    if failures:
        print(f"\n{failures} file(s) with LEGO prose unit violations")
        return 1
    print(f"OK LEGO prose units ({total} QMD files checked)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
