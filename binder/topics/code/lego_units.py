"""Cells keep the unit attached to the number, from input to displayed string.

Bad, because the unit is stripped off and typed back on:

    power_str = fmt(tdp.m_as("watt"), suffix=" W")

Good:

    power_str = fmt_power(tdp, unit=watt)

Each rule has a number, which is the code of its findings. Only L019 is an error.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Iterator

from binder.topics.check import Check, Finding, Page
from binder.topics.code.cells import cells

_UNITS_FILE = Path(__file__).resolve().parents[3] / "mlsysim" / "mlsysim" / "core" / "units.py"


def _ureg_units_with_an_alias() -> str:
    """Return a pattern for the units that MLSysIM exports by name, such as ``watt``."""
    source = _UNITS_FILE.read_text(encoding="utf-8")
    names = re.findall(r"^[A-Za-z_]\w* = ureg\.([A-Za-z_]\w*)\s*(?:#.*)?$", source, re.MULTILINE)
    return "|".join(sorted(set(names), key=len, reverse=True))


# Rules that one pattern on one line decides: (code, pattern, message).
_LINE_RULES = (
    (
        "L001",
        re.compile(r"fmt_qty\s*\(\s*\w+\.(?:m_as\s*\(|to\([^)]+\)\.magnitude)"),
        "fmt_qty requires Quantity, not .m_as(...) or .to(...).magnitude.",
    ),
    (
        "L002",
        # A leading space marks a unit, so suffix="K" for thousands passes.
        re.compile(
            r"fmt\s*\([^)]*suffix\s*=\s*['\"]\s*(?:GB|TB|MB|kWh|MWh|TFLOP|W|MW|ms|s)\b"
            r"|\bfmt(?:_int)?\s*\([^\n]*suffix\s*=\s*['\"]\s+(?:mV|V|mA|A|hours?|minutes?|"
            r"seconds?|days?|weeks?|years?|[kMG]?b/s|[KMGT]B/s|N/mm|N·m|N|rad/s²|rad/s\^2|rad/s|"
            r"deg/s|[kMG]?Hz|°C|K|mm|cm|km|m/s|m|kg|g|Mt|t|[kMGT]?Wh|L|mL|lux|dB)['\"]"
        ),
        "Use fmt_qty or domain formatter for physical units.",
    ),
    (
        "L003",
        re.compile(r"(?=.*=\s*\w+\.(?:m_as|to)\().*\*\s*(?:GB|TB|watt|MW|joule|second)\b"),
        "Avoid reattaching units after scalar extraction.",
    ),
    (
        "L004",
        re.compile(r"(?:energy_mwh|carbon|tonnes)\s*=.*(?:/\s*THOUSAND|\*\s*THOUSAND)", re.I),
        "Use energy_from_power/carbon_from_energy helpers.",
    ),
    (
        "L007",
        re.compile(r"\.to\((?:US|NS|MS)\)|^(?!.*_fmt_unit_factor\((?:NS|US|MS)\b).*\b(?:MS|NS)\b"),
        "Prefer ms, microsecond, or nanosecond over MS, US, or NS.",
    ),
    (
        "L008",
        re.compile(r"=\s*\d+(?:\.\d+)?\s*\*\s*(?:TB|GB|TFLOP|MB)\s*/\s*second\b[^(=]*$"),
        "Prefer parenthesized rate: 1.9 * (TB / second).",
    ),
    (
        "L009",
        re.compile(rf"\bureg\.(?:{_ureg_units_with_an_alias()})\b(?!\s*\()"),
        "Prefer exported unit alias over ureg.*.",
    ),
    (
        "L011",
        re.compile(
            r"\.magnitude\s*/[^*\n]*\.magnitude\)\s*\*\s*(?:TFLOP|GB|TB|PFLOP)\s*/\s*second", re.I
        ),
        "Keep rate dimensions through division (e.g. flops/tdp → TFLOP/s/W).",
    ),
    (
        "L014",
        re.compile(
            r"^\s*\w+_(?:w|kw|mw|j|mj|wh|kwh|mwh|gwh|gb|tb|gib|ms|s|kg|gbps|tflop|tonnes?)_str"
            r"\s*=\s*fmt\s*\(",
            re.IGNORECASE,
        ),
        "The name promises a unit, but fmt() prints none; use fmt_qty or a domain formatter.",
    ),
    (
        "L016",
        re.compile(
            r"^\s*\w+_(?:w|kw|mw|j|wh|kwh|mwh|gb|tb|ms|s|kg|tonnes?)_str\s*=.*\.m_as\s*\(", re.I
        ),
        "The name promises a unit, but .m_as() removes it.",
    ),
    (
        "L019",
        re.compile(r"\.m_as\s*\("),
        "Use .to(unit).magnitude instead of .m_as() in LEGO cells.",
    ),
)
_UNIT_LABEL = re.compile(r"""unit_label\s*=(?:\s*['"]([^'"]+)['"])?""")
_ALLOWED_LABELS = {
    "GB", "Gb", "Gb/s", "Tb/s", "TFLOP/s", "PFLOP/s", "TFLOP/s per W", "FLOP/byte", "FLOPs",
    "tons", "tons CO₂", "Wh", "MW", "MB", "KB", "pJ", "lux", "TB", "kJ per hour", "Mb/s", "dB",
    "billion FLOPs", "trillion FLOPs", "TOPS peak", "TOPS derated", "°C", "°C/s", "GB per day",
    "KB of detection summaries", "bytes",
}  # fmt: skip
# Units that have a formatter of their own. "GB * second" is not a memory size, so it passes.
_DOMAIN_UNIT = re.compile(
    r"\bfmt_qty\s*\([^;\n]+?,\s*(?:unit\s*=\s*)?(?:"
    r"[TGKM]B\s*/\s*(?:second|s)|[TGKM]bps|[PEGT]FLOPs?\s*/\s*(?:second|s)|flops_per_second|"
    r"(?<![/\w])(?:W|kW|MW|GW|watt|kilowatt|megawatt)(?!\s*/\s*s)(?![a-zA-Z0-9_])|"
    r"(?<![/\w])(?:GB|MB|KB|TB|gigabyte|terabyte|megabyte|kilobyte)"
    r"(?!\s*[/*]\s*s)(?![a-zA-Z0-9_])|"
    r"(?<![/\w])(?:newton|kilonewton)(?!\s*/)(?![a-zA-Z0-9_])|"
    r"newton\s*/\s*(?:second|millisecond|s|ms)|"
    r"(?<![/\w])(?:kilogram|gram|metric_ton)(?!\s*/)(?![a-zA-Z0-9_])|"
    r"(?:radian|deg)\s*/\s*(?:second|s)|(?<![/\w])rpm(?![a-zA-Z0-9_]))\b"
)
_PER_BYTE = re.compile(r"/\s*(?:[TGKM]B|byte)")
_REPEATED_IN_PROSE = re.compile(
    r"\{python\}\s*[\w.]+\.(\w+_(?:w|kw|mw|wh|kwh|mwh|gb|tb|ms|s|kg)_str)`\s+"
    r"(?:W|MW|kWh|MWh|GB|TB|ms|s|kg)\b",
    re.IGNORECASE,
)


def _problems(line: str) -> Iterator[tuple[str, str]]:
    """Yield (rule number, message) for each rule that one line of a cell breaks."""
    for code, pattern, message in _LINE_RULES:
        if pattern.search(line):
            yield code, message
    label = _UNIT_LABEL.search(line)
    if label and label[1] not in _ALLOWED_LABELS:
        yield "L006", "Prefer domain formatter over unit_label=."
    if _DOMAIN_UNIT.search(line) and not _PER_BYTE.search(line.rsplit("fmt_qty", 1)[-1]):
        yield (
            "L020",
            (
                "Prefer the unit's own formatter, such as fmt_bandwidth, fmt_memory, fmt_power, "
                "fmt_flop_rate, fmt_force, or fmt_mass, over fmt_qty."
            ),
        )


def find(page: Page) -> Iterator[Finding]:
    """Report lines that drop, retype, or bypass units."""
    for cell in cells(page):
        for number, line in cell.numbered():
            if line.lstrip().startswith("#"):
                continue
            for code, message in _problems(line):
                severity = "error" if code == "L019" else "warning"
                yield Finding(number, code, message, line.strip()[:120], severity=severity)
    for number, line in enumerate(page.lines, 1):
        for match in _REPEATED_IN_PROSE.finditer(line):
            message = f"Prose repeats unit after closed export {match[1]}."
            yield Finding(number, "L015", message, line.strip()[:120], severity="warning")


CHECK = Check(
    group="code",
    name="lego-units",
    report_name="lego-units",
    description="LEGO unit discipline lint",
    find=find,
    note="LEGO unit discipline",
)
