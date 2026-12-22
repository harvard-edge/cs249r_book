"""Prose does not repeat a unit that the value already shows.

Bad, because the reader sees "700 W W":

    power_str = fmt_power(tdp, unit=watt)
    The board draws `{python} Board.power_str` W.

Good, since plain ``fmt()`` leaves the unit to the prose:

    power_str = fmt(watts)
    The board draws `{python} Board.power_str` W.

`rendered_doubled_words.py` finds the same mistake by running the cells.
`math/prose_contract.py` covers percent signs, dollar signs, and multipliers.
"""

from __future__ import annotations

import re
from typing import Iterator

from binder.cli.core.qmd import lines_outside_code
from binder.topics.check import Check, Finding, Page
from binder.topics.code.cells import Cell, cells

_CLASS = re.compile(r"^class\s+(\w+)", re.MULTILINE)
# Formatters that print the unit.
_WITH_UNIT = re.compile(
    r"^\s*(\w+_str)\s*=\s*(fmt_(?:"
    r"acceleration|angle|angular_acceleration|angular_velocity|area|arithmetic_intensity|"
    r"bandwidth|battery_capacity|capacitance|carbon_intensity|charge|compute_efficiency|"
    r"current|decibel|density|emissions|energy|energy_per_bit|energy_per_byte|"
    r"energy_per_flop|energy_per_op|eur|flop_rate|flops|flow_rate|force|force_rate|"
    r"fps|frequency|heat_capacity|heat_flux|illuminance|inductance|inertia|jerk|"
    r"latency|length|mass|mass_flow|mass_flow_rate|memory|memory_capacity|"
    r"motor_constant|ops_rate|params|percent|power|power_rate|qty|rate|resistance|"
    r"sci_qty|specific_heat|stiffness|temperature|temperature_rate|thermal_resistance|"
    r"throughput|time|token_rate|tokens|torque|torque_constant|torque_rate|usd|"
    r"velocity|voltage|volume|volumetric_flow|water|water_intensity|water_rate"
    r"))\s*\(",
    re.MULTILINE | re.IGNORECASE,
)
# "energy_kwh_str = fmt(...)" names a unit, so its value should have one.
_NAMED_WITH_UNIT = re.compile(
    r"^\s*(\w+_(?:w|kw|mw|j|mj|wh|kwh|mwh|gwh|gb|tb|gib|ms|s|kg|gbps|tflop|tonnes?)_str)"
    r"\s*=\s*fmt\s*\(",
    re.MULTILINE | re.IGNORECASE,
)
_WITH_SUFFIX = re.compile(
    r"(\w+_str)\s*=\s*fmt(?:_int|_percent|_unit|_val)?\([^)]*suffix\s*=\s*['\"]([^'\"]+)['\"]"
)
_UNIT_AFTER_VALUE = re.compile(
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
# What a name ending in "_gb_str" and so on already shows.
_UNITS_BY_SUFFIX = {
    "w": {"w", "watt", "watts", "mw"},
    "kw": {"kw", "kilowatt", "kilowatts"},
    "mw": {"mw", "megawatt", "megawatts"},
    "wh": {"wh", "watt-hour", "watt-hours"},
    "kwh": {"kwh", "kilowatt-hour", "kilowatt-hours"},
    "mwh": {"mwh", "megawatt-hour", "megawatt-hours"},
    "gwh": {"gwh"},
    "gb": {"gb", "gib", "gigabyte", "gigabytes"},
    "tb": {"tb", "tib", "terabyte", "terabytes"},
    "gib": {"gib", "gb"},
    "ms": {"ms", "millisecond", "milliseconds"},
    "s": {"s", "sec", "secs", "second", "seconds"},
    "kg": {"kg", "kilogram", "kilograms"},
    "tonnes": {"t", "tonne", "tonnes", "metric ton", "metric tons"},
    "tonne": {"t", "tonne", "tonnes", "metric ton", "metric tons"},
    "gbps": {"gbps", "gb/s", "gib/s"},
    "m": {"m", "meter", "meters", "metre", "metres"},
    "km": {"km", "kilometer", "kilometers", "kilometre", "kilometres"},
    "tflop": {"tflop", "tflops", "tflop/s", "tflops/s"},
    "mm2": {"mm²", "mm^2", "square millimeter", "square millimeters"},
    "cm2": {"cm²", "cm^2", "square centimeter", "square centimeters"},
    "m2": {"m²", "m^2", "square meter", "square meters"},
    "w_per_cm2": {"w/cm²", "w/cm^2", "w per square centimeter"},
}
# What each formatter prints. fmt_qty prints any unit, so only the name tells.
_UNITS_BY_FORMATTER = {
    "fmt_percent": {"percent", "%"},
    "fmt_usd": {"$", "usd"},
    "fmt_eur": {"eur"},
    "fmt_rate": {"qps", "fps", "tflop/s", "tflops/s", "gb/s", "tb/s", "km/h"},
    "fmt_fps": {"fps"},
    "fmt_flop_rate": {"flop/s", "flops/s", "tflop/s", "tflops/s", "pflop/s", "pflops/s", "gflop/s"},
    "fmt_flops": {"flop", "flops", "kflop", "mflop", "gflop", "tflop", "pflop"},
    "fmt_ops_rate": {"ops/s", "tops", "tops/s"},
    "fmt_arithmetic_intensity": {"flop/byte", "flops/byte"},
    "fmt_energy_per_byte": {"pj/byte"},
    "fmt_energy_per_bit": {"pj/bit"},
    "fmt_energy_per_flop": {"pj/flop", "pj/flops", "pj"},
    "fmt_energy_per_op": {"pj/op", "pj/operation", "pj"},
    "fmt_length": {"m", "meter", "meters", "metre", "metres", "km", "kilometer", "kilometers"},
    "fmt_compute_efficiency": {"tflop/s/w", "tflops/s/w"},
    "fmt_carbon_intensity": {"g/kwh", "kg/kwh"},
    "fmt_bandwidth": {"gb/s", "tb/s", "gib/s", "tib/s", "mb/s", "kb/s"},
    "fmt_emissions": {"t", "tonne", "tonnes", "metric ton", "metric tons", "kg", "g"},
    "fmt_latency": {
        "ns",
        "us",
        "µs",
        "ms",
        "s",
        "sec",
        "secs",
        "second",
        "seconds",
        "minute",
        "minutes",
        "hour",
        "hours",
    },
    "fmt_time": {
        "ns",
        "us",
        "µs",
        "ms",
        "s",
        "sec",
        "secs",
        "second",
        "seconds",
        "minute",
        "minutes",
        "hour",
        "hours",
    },
    "fmt_power": {"w", "kw", "mw", "gw", "watt", "watts", "kilowatt", "megawatt"},
    "fmt_energy": {"wh", "kwh", "mwh", "gwh", "j", "kj", "mj"},
    "fmt_area": {
        "mm²",
        "mm^2",
        "cm²",
        "cm^2",
        "m²",
        "m^2",
        "square millimeter",
        "square millimeters",
        "square centimeter",
        "square centimeters",
        "square meter",
        "square meters",
    },
    "fmt_heat_flux": {"w/cm²", "w/cm^2", "w per square centimeter"},
    "fmt_memory": {"b", "kb", "mb", "gb", "tb", "gib", "tib"},
    "fmt_mass": {"kg", "kilogram", "kilograms", "g", "gram", "grams", "t", "tonne", "tonnes", "mg"},
    "fmt_force": {"n", "newton", "newtons", "kn", "kilonewton", "kilonewtons"},
    "fmt_force_rate": {"n/s", "n/ms", "kn/s"},
    "fmt_angular_velocity": {"rad/s", "deg/s", "rpm"},
    "fmt_angular_acceleration": {"rad/s²", "rad/s^2", "deg/s²", "deg/s^2"},
    "fmt_torque": {"n·m", "n*m", "nm", "newton-meter", "newton-meters"},
    "fmt_torque_rate": {"n·m/s", "n*m/s", "nm/s"},
    "fmt_velocity": {"m/s", "km/h", "mm/s"},
    "fmt_qty": set(),  # resolved from name suffix when present
}
_NAME_SUFFIX = re.compile(
    r"_(w|kw|mw|j|mj|wh|kwh|mwh|gwh|gb|tb|gib|ms|s|kg|gbps|m|km|mm2|cm2|m2|w_per_cm2|tflop|tonnes?)"
    r"_str$",
    re.IGNORECASE,
)


def _units_in_name(name: str) -> set[str]:
    """Return the units that a name such as ``power_kw_str`` stands for."""
    match = _NAME_SUFFIX.search(name)
    return _UNITS_BY_SUFFIX.get(match[1].lower(), set()) if match else set()


def _shown_units(cell: Cell) -> dict[str, set[str]]:
    """Map each ``Class.name_str`` that a cell defines to the units its value shows."""
    owner = _CLASS.search(cell.source)
    if not owner:
        return {}
    found = {}
    for name, formatter in _WITH_UNIT.findall(cell.source):
        found[name] = _UNITS_BY_FORMATTER.get(formatter.lower(), set()) | _units_in_name(name)
    for name in _NAMED_WITH_UNIT.findall(cell.source):
        found[name] = _units_in_name(name)
    for name, suffix in _WITH_SUFFIX.findall(cell.source):
        unit = suffix.strip().lower().lstrip("~")
        found[name] = {"percent", "%"} if unit in ("percent", "%") else {unit}
    return {f"{owner[1]}.{name}": units for name, units in found.items()}


def _normalized(unit: str) -> str:
    """Return one spelling for units that are written several ways."""
    unit = unit.strip().lower()
    unit = {"usd": "$", "%": "percent", "×": "x"}.get(unit, unit)
    return unit.replace("flops/", "flop/")


def _repeats(unit: str, shown: set[str]) -> bool:
    """Return True if one unit contains the other, as "FLOP/s" does "TFLOP/s"."""
    unit = _normalized(unit)
    return any(unit in other or other in unit for other in shown)


def _is_math_delimiter(unit: str, after: str) -> bool:
    """Return True for a dollar sign that opens or closes math rather than naming a price."""
    return unit == "$" and after.lstrip().startswith(("\\", ")", "**", "|"))


def find(page: Page) -> Iterator[Finding]:
    """Report a unit in prose straight after a value that shows it."""
    shown = {}
    for cell in cells(page):
        shown |= _shown_units(cell)
    for number, line in lines_outside_code(page.lines):
        for match in _UNIT_AFTER_VALUE.finditer(line):
            name, unit = match.groups()
            if _is_math_delimiter(unit, line[match.end() :]):
                continue
            if _repeats(unit, shown.get(name, set())):
                yield Finding(
                    line=number,
                    code="lego_prose_unit",
                    message=f"duplicate unit '{unit}' after {name.split('.')[-1]}",
                    context=line.strip()[:120],
                )


CHECK = Check(
    group="code",
    name="lego-prose-units",
    report_name="lego-prose-units",
    description="LEGO prose unit-after-_str scan",
    find=find,
    note="unit/currency tokens after {python} *_str refs",
    default=False,
)
