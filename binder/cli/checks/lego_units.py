#!/usr/bin/env python3
"""LEGO unit discipline linter for QMD cells (warnings + blocking errors)."""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from dataclasses import dataclass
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
            _cli_dir = str(Path(__file__).resolve().parents[1])
            if _cli_dir not in sys.path:
                sys.path.insert(0, _cli_dir)
            from core.qmd import iter_qmd_files


@dataclass(frozen=True)
class LintIssue:
    """One unit-discipline finding; ``severity`` is ``"warning"`` or ``"error"``."""

    rule: str
    file: str
    line: int
    message: str
    severity: str = "warning"


RULES = (
    "L001", "L002", "L003", "L004", "L006", "L007", "L008", "L009",
    "L011", "L014", "L015", "L016", "L019", "L020",
)

L014_CLOSED_FMT = re.compile(
    r"^\s*(?P<name>\w+_(?:w|kw|mw|j|mj|wh|kwh|mwh|gwh|gb|tb|gib|ms|s|kg|gbps|tflop|tonnes?)_str)\s*=\s*fmt\s*\(",
    re.M | re.I,
)
OPEN_FMT_ON_SCALAR = re.compile(
    r"^\s*(?P<name>\w+_str)\s*=\s*fmt\s*\(",
    re.M,
)
FMT_QTY_ASSIGN = re.compile(
    r"^\s*(?P<name>\w+_str)\s*=\s*fmt_qty\s*\(",
    re.M,
)
DOMAIN_FMT_ASSIGN = re.compile(
    r"^\s*(?P<name>\w+_str)\s*=\s*(?:fmt_power|fmt_energy|fmt_bandwidth|fmt_memory|fmt_memory_capacity|fmt_emissions|"
    r"fmt_latency|fmt_area|fmt_heat_flux|fmt_specific_heat|fmt_flop_rate|fmt_flops|fmt_ops_rate|fmt_arithmetic_intensity|"
    r"fmt_energy_per_byte|fmt_energy_per_bit|fmt_energy_per_flop|fmt_energy_per_op|"
    r"fmt_compute_efficiency|fmt_length|fmt_carbon_intensity|fmt_water|fmt_water_rate|fmt_water_intensity|"
    r"fmt_force|fmt_force_rate|fmt_mass|fmt_angular_velocity|fmt_angular_acceleration|"
    r"fmt_velocity|fmt_acceleration|fmt_voltage|fmt_current|fmt_resistance|fmt_torque|fmt_torque_rate|fmt_torque_constant|fmt_motor_constant|"
    r"fmt_temperature|fmt_temperature_rate|fmt_decibel|fmt_illuminance|fmt_jerk|fmt_inertia|fmt_frequency|fmt_token_rate|"
    r"fmt_thermal_resistance|fmt_heat_capacity|fmt_density|fmt_mass_flow|fmt_mass_flow_rate|"
    r"fmt_volumetric_flow|fmt_flow_rate|fmt_charge|fmt_battery_capacity|fmt_angle|fmt_inductance|fmt_capacitance|fmt_power_rate|"
    r"fmt_stiffness|fmt_volume)\s*\(",
    re.M,
)
MASG_TO_CLOSED = re.compile(
    r"^\s*(?P<name>\w+_(?:w|kw|mw|j|wh|kwh|mwh|gb|tb|ms|s|kg|tonnes?)_str)\s*=.*\.m_as\s*\(",
    re.M | re.I,
)
FMT_QTY_SCALAR = re.compile(
    r"fmt_qty\s*\(\s*\w+\.(?:m_as\s*\(|to\([^)]+\)\.magnitude)"
)
FMT_QTY_DOMAIN_UNIT = re.compile(
    r"\bfmt_qty\s*\([^;\n]+?,\s*(?:unit\s*=\s*)?(?:"
    r"[TGKM]B\s*/\s*(?:second|s)|[TGKM]bps|[PEGT]FLOPs?\s*/\s*(?:second|s)|flops_per_second|"
    r"(?<![/\w])(?:W|kW|MW|GW|watt|kilowatt|megawatt)(?!\s*/\s*s)(?![a-zA-Z0-9_])|"
    # 2026-09-28: a memory unit multiplied by time (e.g. GB * second, a capacity-occupancy
    # product) is not a memory quantity, so no domain formatter applies.
    r"(?<![/\w])(?:GB|MB|KB|TB|gigabyte|terabyte|megabyte|kilobyte)(?!\s*[/*]\s*s)(?![a-zA-Z0-9_])|"
    r"(?<![/\w])(?:newton|kilonewton)(?!\s*/)(?![a-zA-Z0-9_])|"
    r"newton\s*/\s*(?:second|millisecond|s|ms)|"
    r"(?<![/\w])(?:kilogram|gram|metric_ton)(?!\s*/)(?![a-zA-Z0-9_])|"
    r"(?:radian|deg)\s*/\s*(?:second|s)|(?<![/\w])rpm(?![a-zA-Z0-9_]))\b"
)
RAW_FMT_SUFFIX = re.compile(
    r"fmt\s*\([^)]*suffix\s*=\s*['\"]\s*(?:GB|TB|MB|kWh|MWh|TFLOP|W|MW|ms|s)\b"
    # 2026-10-13: a physical unit glued on as text (suffix=" V", " hours",
    # " Mb/s", " N/mm", " rad/s²") bypasses the Quantity; use the domain
    # formatter. A leading space marks a unit, so suffix="K" (thousands) passes.
    r"|\bfmt(?:_int)?\s*\([^\n]*suffix\s*=\s*['\"]\s+(?:"
    r"mV|V|mA|A|hours?|minutes?|seconds?|days?|weeks?|years?|[kMG]?b/s|[KMGT]B/s|N/mm|N·m|N|"
    r"rad/s²|rad/s\^2|rad/s|deg/s|[kMG]?Hz|°C|K|mm|cm|km|m/s|m|kg|g|Mt|t|[kMGT]?Wh|L|mL|lux|dB"
    r")['\"]"
)
ALLOWED_UNIT_LABELS = frozenset({
    "GB", "Gb", "Gb/s", "Tb/s", "TFLOP/s", "PFLOP/s", "TFLOP/s per W",
    "FLOP/byte", "FLOPs", "tons", "tons CO₂", "Wh", "MW", "MB", "KB", "pJ",
    "lux", "TB", "kJ per hour", "Mb/s", "dB",
    "billion FLOPs", "trillion FLOPs",
    "TOPS peak", "TOPS derated",
    "°C", "°C/s",
    "GB per day", "KB of detection summaries",
    "bytes",
})
UNIT_LABEL = re.compile(r"unit_label\s*=")
UNIT_LABEL_VALUE = re.compile(r"""unit_label\s*=\s*['"]([^'"]+)['"]""")
UPPER_TIME = re.compile(r"\b(MS|US|NS)\b")
def _exported_ureg_units() -> set[str]:
    """Pint unit names that mlsysim.core.units re-exports as an alias (``name = ureg.<unit>``).

    2026-10-13: L009 used a hand-kept list of ten units, so ~1,350 inline
    ``ureg.millimeter``/``ureg.second``/... uses across the books went unflagged.
    Reading units.py keeps the rule in step with every alias it exports.
    """
    units_py = Path(__file__).resolve().parents[3] / "mlsysim" / "mlsysim" / "core" / "units.py"
    try:
        text = units_py.read_text(encoding="utf-8")
    except OSError:
        return set()
    return set(re.findall(r"^[A-Za-z_]\w* = ureg\.([A-Za-z_]\w*)\s*(?:#.*)?$", text, re.M))


_LEGACY_UREG_ALIAS = {
    "millijoule", "megawatt", "joule", "kilowatt_hour", "megawatt_hour", "kilogram",
    "millisecond", "microsecond", "minute", "watt_hour",
}
UREG_ALIAS = re.compile(
    r"\bureg\.(" + "|".join(sorted(_LEGACY_UREG_ALIAS | _exported_ureg_units(), key=len, reverse=True))
    + r")\b(?!\s*\()"
)
PROSE_DUP_UNIT = re.compile(
    r"\{python\}\s*[\w.]+\.(?P<name>\w+_(?:w|kw|mw|wh|kwh|mwh|gb|tb|ms|s|kg)_str)\`\s+(?:W|MW|kWh|MWh|GB|TB|ms|s|kg)\b",
    re.I,
)
# 2026-05-31: magnitude ratio reattached as rate without preserved denominator (e.g. /W).
MAG_RATIO_RATE = re.compile(
    r"\.magnitude\s*/[^*\n]*\.magnitude\)\s*\*\s*(?:TFLOP|GB|TB|PFLOP)\s*/\s*second",
    re.I,
)


def _scan_python_blocks(text: str) -> list[tuple[int, str]]:
    """Return ``(fence_line, body)`` for each ```` ```{python} ```` block, with 1-based fence lines."""
    blocks: list[tuple[int, str]] = []
    for match in re.finditer(r"```\{python\}(.*?)```", text, re.S):
        start = text[: match.start()].count("\n") + 1
        blocks.append((start, match.group(1)))
    return blocks


def lint_file(path: Path, root: Path) -> list[LintIssue]:
    """Apply the LEGO unit rules to one QMD file.

    Line rules (L001-L004, L006-L009, L011, L019) run on each non-comment line
    of every Python cell; L014 and L016 run on whole cell bodies; L015 scans
    the full file for prose that repeats a unit after a closed export. Only
    L019 is reported as an error; the rest are warnings.

    Returns:
        Issues with ``file`` relative to *root* when possible.
    """
    path = path.resolve()
    root = root.resolve()
    try:
        rel = str(path.relative_to(root))
    except ValueError:
        rel = str(path)
    text = path.read_text(encoding="utf-8")
    issues: list[LintIssue] = []

    for base_line, block in _scan_python_blocks(text):
        for i, line in enumerate(block.splitlines(), start=1):
            lineno = base_line + i
            stripped = line.lstrip()
            if stripped.startswith("#"):
                continue
            if FMT_QTY_SCALAR.search(line):
                issues.append(LintIssue(
                    "L001", rel, lineno,
                    "fmt_qty requires Quantity, not .m_as(...) or .to(...).magnitude.",
                ))
            if RAW_FMT_SUFFIX.search(line):
                issues.append(LintIssue("L002", rel, lineno, "Use fmt_qty or domain formatter for physical units."))
            if re.search(r"=\s*\w+\.(?:m_as|to)\(", line) and re.search(
                r"\*\s*(?:GB|TB|watt|MW|joule|second)\b", line
            ):
                issues.append(LintIssue("L003", rel, lineno, "Avoid reattaching units after scalar extraction."))
            if MAG_RATIO_RATE.search(line):
                issues.append(LintIssue(
                    "L011", rel, lineno,
                    "Keep rate dimensions through division (e.g. flops/tdp → TFLOP/s/W).",
                ))
            if re.search(r"(energy_mwh|carbon|tonnes)\s*=.*(?:/\s*THOUSAND|\*\s*THOUSAND)", line, re.I):
                issues.append(LintIssue("L004", rel, lineno, "Use energy_from_power/carbon_from_energy helpers."))
            if UNIT_LABEL.search(line):
                m = UNIT_LABEL_VALUE.search(line)
                label = m.group(1) if m else ""
                if label not in ALLOWED_UNIT_LABELS:
                    issues.append(LintIssue("L006", rel, lineno, "Prefer domain formatter over unit_label=."))
            if re.search(r"\.to\((?:US|NS|MS)\)", line):
                issues.append(LintIssue(
                    "L007", rel, lineno,
                    "Prefer microsecond/nanosecond/ms over US/NS/MS in .to().",
                ))
            elif re.search(r"\b(?:MS|NS)\b", line) and not re.search(
                r"_fmt_unit_factor\((?:NS|US|MS)\b", line
            ):
                issues.append(LintIssue("L007", rel, lineno, "Prefer ms/nanosecond over MS/NS."))
            if re.search(r"=\s*\d+(?:\.\d+)?\s*\*\s*(TB|GB|TFLOP|MB)\s*/\s*second\b", line) and "(" not in line.split("=")[-1]:
                issues.append(LintIssue("L008", rel, lineno, "Prefer parenthesized rate: 1.9 * (TB / second)."))
            if UREG_ALIAS.search(line):
                issues.append(LintIssue("L009", rel, lineno, "Prefer exported unit alias over ureg.*."))
            if re.search(r"\.m_as\s*\(", line):
                issues.append(LintIssue(
                    "L019", rel, lineno,
                    "Use .to(unit).magnitude instead of .m_as() in LEGO cells.",
                    severity="error",
                ))
            if FMT_QTY_DOMAIN_UNIT.search(line):
                if not re.search(r"/\s*(?:[TGKM]B|byte)", line.split("fmt_qty")[-1]):
                    issues.append(LintIssue(
                        "L020", rel, lineno,
                        "Prefer domain formatter (fmt_bandwidth, fmt_memory, fmt_power, fmt_flop_rate, fmt_force, fmt_force_rate, fmt_mass, fmt_angular_velocity) over fmt_qty.",
                    ))

        for match in L014_CLOSED_FMT.finditer(block):
            lineno = base_line + block[: match.start()].count("\n")
            issues.append(LintIssue(
                "L014", rel, lineno,
                f"Closed name {match.group('name')} uses open fmt() — use fmt_qty/domain formatter.",
            ))
        for match in MASG_TO_CLOSED.finditer(block):
            lineno = base_line + block[: match.start()].count("\n")
            issues.append(LintIssue(
                "L016", rel, lineno,
                f"{match.group('name')} assigned from .m_as() scalar.",
            ))
        # L017 retired: fmt_qty closed-auto names (e.g. throughput_str) are valid per lego-units.md.

    for match in PROSE_DUP_UNIT.finditer(text):
        lineno = text[: match.start()].count("\n") + 1
        issues.append(LintIssue(
            "L015", rel, lineno,
            f"Prose repeats unit after closed export {match.group('name')}.",
        ))
    return issues


def _staged_qmd_paths(root: Path) -> list[Path]:
    """Return staged .qmd paths relative to repo root (pre-commit scope)."""
    proc = subprocess.run(
        ["git", "diff", "--cached", "--name-only", "--diff-filter=ACM"],
        cwd=root,
        capture_output=True,
        text=True,
        check=False,
    )
    paths: list[Path] = []
    for rel in proc.stdout.splitlines():
        if rel.endswith(".qmd"):
            p = (root / rel).resolve()
            if p.exists():
                paths.append(p)
    return paths


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for the LEGO unit linter.

    Target selection: explicit paths (resolved against the repository root);
    otherwise git-staged ``.qmd`` files when ``--staged-only`` is set or
    ``PRE_COMMIT=1``; otherwise every ``.qmd`` under ``books/``.
    ``--write-baseline`` writes all warning-severity issues to a JSON file and
    returns 0. Otherwise issues matching a ``--baseline`` entry (by rule,
    file, and message) are ignored, and the rest fail if they are errors or
    if ``--fail-on warning`` is set.

    Returns:
        1 if any failing issue remains, otherwise 0.
    """
    parser = argparse.ArgumentParser(description="Lint LEGO unit discipline in QMD files.")
    parser.add_argument("paths", nargs="*", help="QMD files or directories")
    parser.add_argument("--fail-on", choices=("error", "warning"), default="error")
    parser.add_argument("--format", choices=("text", "json"), default="text")
    parser.add_argument("--baseline", type=Path, help="JSON baseline of allowed warnings")
    parser.add_argument(
        "--staged-only",
        action="store_true",
        help="Lint only git-staged .qmd files (pre-commit default when PRE_COMMIT=1).",
    )
    parser.add_argument(
        "--write-baseline",
        type=Path,
        help="Write all warning-severity issues to JSON baseline and exit 0.",
    )
    args = parser.parse_args(argv)

    root = Path(__file__).resolve().parents[3]
    staged_only = args.staged_only or (
        os.environ.get("PRE_COMMIT") == "1" and not args.paths
    )
    qmd_paths: list[Path] = []
    if args.paths:
        for p in args.paths:
            path = (root / p).resolve() if not Path(p).is_absolute() else Path(p).resolve()
            if path.is_dir():
                qmd_paths.extend(iter_qmd_files(path))
            elif path.suffix == ".qmd" and path.exists():
                qmd_paths.append(path)
    elif staged_only:
        qmd_paths = _staged_qmd_paths(root)
        if not qmd_paths:
            return 0
    else:
        contents = root / "books"
        qmd_paths = iter_qmd_files(contents)

    staged_rels: set[str] = set()
    if staged_only:
        staged_rels = {str(p.relative_to(root)) for p in qmd_paths}

    issues: list[LintIssue] = []
    for path in qmd_paths:
        issues.extend(lint_file(path, root))

    if args.write_baseline:
        warnings_only = [issue for issue in issues if issue.severity == "warning"]
        args.write_baseline.parent.mkdir(parents=True, exist_ok=True)
        args.write_baseline.write_text(
            json.dumps([issue.__dict__ for issue in warnings_only], indent=2) + "\n",
            encoding="utf-8",
        )
        print(f"Wrote {len(warnings_only)} warning baseline entries to {args.write_baseline}")
        return 0

    allowed: set[tuple[str, str, str]] = set()
    if args.baseline and args.baseline.exists():
        for entry in json.loads(args.baseline.read_text(encoding="utf-8")):
            key = (entry["rule"], entry["file"], entry["message"])
            if staged_only:
                if entry["file"] in staged_rels:
                    allowed.add(key)
            else:
                allowed.add(key)

    failures: list[LintIssue] = []
    for issue in issues:
        key = (issue.rule, issue.file, issue.message)
        if key in allowed:
            continue
        if args.fail_on == "warning" or issue.severity == "error":
            failures.append(issue)

    if args.format == "json":
        print(json.dumps([issue.__dict__ for issue in failures], indent=2))
    else:
        for issue in failures:
            print(f"{issue.file}:{issue.line}: [{issue.rule}] {issue.message}")

    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
