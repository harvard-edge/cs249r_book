#!/usr/bin/env python3
"""
Math canonical check — fmt-family and suffix discipline for LEGO cells.

Enforces the canonical math-rendering convention (see the project math rules):

  1. Every ``*_str`` / ``*_math`` / ``*_eq`` / ``*_frac`` assignment in a
     ``{python}`` cell must use ``mlsysim.fmt`` helpers or ``MarkdownStr``.
  2. Every inline ``{python} X`` reference must use a name ending in one of
     those suffixes.
  3. ``fmt()``/``fmt_int()`` outputs must use helper-level
     ``prefix=``/``suffix=`` instead of manual string concatenation.

Invoked by::

    ./binder/binder check math --scope canonical

Also runnable directly via ``python3 binder/cli/checks/math_canonical.py`` for
ad-hoc runs.
"""

from __future__ import annotations

import argparse
import ast
import json
import io
import re
import sys
import tokenize
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

if __package__ in (None, ""):
    _repo_root = str(Path(__file__).resolve().parents[3])
    if _repo_root not in sys.path:
        sys.path.insert(0, _repo_root)

from binder.cli.core.qmd import iter_qmd_files

ALLOWED_SUFFIXES = ("_str", "_math", "_eq", "_frac")

# Pattern: inline {python} ref in prose
INLINE_REF = re.compile(r"`\{python\}\s+([A-Za-z_][\w.]*)`")

# Pattern: variable assignment to f-string, e.g.  `xxx_str = f"..."`
# The capture group is the variable name (no class-attribute access here —
# assignments inside cells are bare names).
FSTRING_ASSIGN = re.compile(
    r"^(\s*)([A-Za-z_]\w*)\s*=\s*f[\"']"
)

# Pattern: assignment of any kind (used as a sanity catch)
PLAIN_ASSIGN = re.compile(r"^\s*([A-Za-z_]\w*)\s*=\s*([^=].*)$")

# Pattern: matches calls to canonical formatter helpers on the RHS.
CANONICAL_STR_CALL = re.compile(
    r"\b(fmt|fmt_qty|fmt_qty_int|fmt_int|fmt_usd|fmt_eur|fmt_percent|fmt_pp|fmt_multiple|fmt_count"
    r"|fmt_ratio|fmt_range|fmt_qty_range|fmt_time_range|fmt_count_range"
    r"|fmt_usd_range|fmt_time|fmt_rate|fmt_fps|fmt_val|fmt_unit|fmt_sci|fmt_sci_qty"
    r"|fmt_magnitude|fmt_text|fmt_display_math|fmt_word"  # fmt_word added 2026-12-20
    r"|fmt_percent_range|fmt_multiple_range"
    r"|fmt_power|fmt_energy|fmt_emissions|fmt_bandwidth|fmt_memory|fmt_latency|fmt_area|fmt_heat_flux|fmt_specific_heat"
    r"|fmt_memory_capacity"
    r"|fmt_params|fmt_tokens|fmt_token_rate|fmt_flop_rate|fmt_flops|fmt_ops_rate"
    r"|fmt_sci_flops|fmt_energy_per_flop|fmt_energy_per_op|fmt_energy_per_byte|fmt_energy_per_bit"
    r"|fmt_decibel|fmt_illuminance|fmt_temperature|fmt_temperature_rate"
    r"|fmt_arithmetic_intensity|fmt_compute_efficiency|fmt_length"
    r"|fmt_carbon_intensity|fmt_water|fmt_water_rate|fmt_water_intensity"
    r"|fmt_frequency|fmt_acceleration|fmt_angular_acceleration|fmt_velocity|fmt_torque|fmt_torque_rate|fmt_torque_constant|fmt_motor_constant|fmt_force|fmt_force_rate|fmt_mass|fmt_angular_velocity|fmt_jerk"
    r"|fmt_inertia|fmt_voltage|fmt_current|fmt_resistance"
    r"|fmt_thermal_resistance|fmt_heat_capacity|fmt_density|fmt_mass_flow|fmt_mass_flow_rate"
    r"|fmt_volumetric_flow|fmt_flow_rate|fmt_charge|fmt_battery_capacity|fmt_angle|fmt_inductance|fmt_capacitance|fmt_power_rate"
    r"|fmt_stiffness|fmt_volume"
    r"|MarkdownStr)\s*\("
)
CANONICAL_MATH_CALL = re.compile(
    r"\b(fmt_math|fmt_display_math|MarkdownStr)\s*\("
)
CANONICAL_FRAC_CALL = re.compile(r"\b(fmt_frac|MarkdownStr)\s*\(")

# Quarto cell delimiters
CELL_START = re.compile(r"^```\{python\}")
CELL_END = re.compile(r"^```\s*$")

# Pattern: a numeric formatter whose first positional arg is itself an
# already-formatted value. The numeric formatters (fmt, fmt_percent, fmt_sci,
# fmt_val, fmt_unit) expect a Number/Quantity; passing a MarkdownStr or str
# from another helper fails at render time with ValueError.
#
# NOTE: fmt_math() and fmt_frac() are EXCLUDED from the outer set because
# they legitimately accept LaTeX strings (e.g., the canonical pattern
# `fmt_math(sci_latex(x))` embeds Unicode scientific notation in inline math).
#
# Caught shapes (all numeric outer):
#   fmt(fmt(x, precision=0), precision=0, prefix="$")           # MarkdownStr
#   fmt(sci_latex(P, precision=1), precision=0, prefix="$")     # plain str
#   fmt(MarkdownStr(label), precision=0)                        # MarkdownStr
#   fmt(gpt3_params_b_str, precision=0, suffix=" billion")      # MarkdownStr
DOUBLE_WRAP_CALL = re.compile(
    r"\b(?:fmt|fmt_usd|fmt_percent|fmt_sci|fmt_val|fmt_unit)\(\s*(?:"
    r"fmt[a-z_]*\(|"          # fmt(fmt_*(...))
    r"sci_latex\(|"           # fmt(sci_latex(...))
    r"MarkdownStr\(|"         # fmt(MarkdownStr(...))
    r"[A-Za-z_]\w*_(?:str|math|eq|frac)\b"  # fmt(VAR_str/math/eq/frac, ...)
    r")"
)

# Pattern: any non-integer literal float assignment, e.g. `devops_fte = 0.1`,
# `edge_inf_cost = 0.001`, `weight_int4_shard_gb = 8.75`. Captures
# (variable, literal value text). The audit function parses the literal
# and flags when the value has a non-zero fractional part AND is later
# formatted with precision=0 — both sub-classes (rounds-to-zero → crash
# at runtime; rounds-to-nonzero-integer → silently wrong arithmetic in
# prose) are real bugs.
NONINT_FLOAT_ASSIGN = re.compile(
    r"^\s*([A-Za-z_]\w*)\s*=\s*(\d+\.\d+(?:e-?\d+)?)\b"
)

# Pattern: fmt() call with precision=0 (only fmt itself; fmt_int and fmt_percent
# have their own semantics). Captures the variable being formatted.
PRECISION_ZERO_CALL = re.compile(
    r"\bfmt\(\s*([A-Za-z_][\w.]*)\s*,[^)]*\bprecision\s*=\s*0\b"
)

# Pattern: fmt(..., precision=N) with N>=1 on an integer literal first arg.
SPURIOUS_DECIMAL_FMT = re.compile(
    r"\bfmt\(\s*(\d+)\s*,[^)]*\bprecision\s*=\s*([1-9]\d*)\b"
)

# Pattern: fmt(round/int(...), precision=0) — prefer fmt_int(...) at call site.
IMPLICIT_INT_CAST_FMT = re.compile(
    r"\bfmt\(\s*(?:round|int)\("
)

# Pattern: fmt-family helper names used as calls in a cell body. Any of these
# requires a matching `from mlsysim.fmt import ...` line in the file.
FMT_FAMILY_USE = re.compile(
    r"\b(fmt|fmt_qty|fmt_qty_int|fmt_int|fmt_usd|fmt_eur|fmt_math|fmt_percent|fmt_pp|fmt_multiple"
    r"|fmt_count|fmt_ratio|fmt_range|fmt_qty_range|fmt_time_range"
    r"|fmt_count_range|fmt_usd_range|fmt_time|fmt_rate|fmt_fps|fmt_val|fmt_unit"
    r"|fmt_magnitude|fmt_text|fmt_display_math|fmt_word"
    r"|fmt_power|fmt_energy|fmt_emissions|fmt_bandwidth|fmt_memory|fmt_latency|fmt_area|fmt_heat_flux|fmt_specific_heat"
    r"|fmt_memory_capacity"
    r"|fmt_params|fmt_tokens|fmt_token_rate|fmt_flop_rate|fmt_flops|fmt_ops_rate"
    r"|fmt_sci_flops|fmt_energy_per_flop|fmt_energy_per_op|fmt_energy_per_byte|fmt_energy_per_bit"
    r"|fmt_decibel|fmt_illuminance|fmt_temperature|fmt_temperature_rate"
    r"|fmt_arithmetic_intensity|fmt_compute_efficiency|fmt_length"
    r"|fmt_carbon_intensity|fmt_water|fmt_water_rate|fmt_water_intensity"
    r"|fmt_frequency|fmt_acceleration|fmt_angular_acceleration|fmt_velocity|fmt_torque|fmt_torque_rate|fmt_torque_constant|fmt_motor_constant|fmt_force|fmt_force_rate|fmt_mass|fmt_angular_velocity|fmt_jerk"
    r"|fmt_inertia|fmt_voltage|fmt_current|fmt_resistance"
    r"|fmt_thermal_resistance|fmt_heat_capacity|fmt_density|fmt_mass_flow|fmt_mass_flow_rate"
    r"|fmt_volumetric_flow|fmt_flow_rate|fmt_charge|fmt_battery_capacity|fmt_angle|fmt_inductance|fmt_capacitance|fmt_power_rate"
    r"|fmt_stiffness|fmt_volume"
    r"|fmt_sci|fmt_frac|sci_latex|MarkdownStr|check)\s*\("
)

# Pattern: `from mlsysim.fmt import ...` block (possibly multi-line in parens
# — we collapse parens before matching, so this single-line form is enough).
FMT_IMPORT_LINE = re.compile(
    r"\bfrom\s+mlsysim\.fmt\s+import\s+([^#\n]+)"
)

MLSYSIM_STAR_IMPORT = re.compile(r"\bfrom\s+mlsysim\s+import\s+\*")

# Names exported by `from mlsysim import *` that belong to the fmt family.
#
# 2026-08-13: this set is now DERIVED from the package at runtime rather than
# hand-maintained. The hand-maintained version had drifted: it claimed 64 names,
# 16 of which mlsysim does not actually export (fmt_memory_capacity, fmt_qty_int,
# fmt_math, fmt_sci, fmt_val, fmt_unit, fmt_frac, sci_latex, fmt_decibel,
# fmt_illuminance, fmt_temperature, fmt_temperature_rate, fmt_energy_per_bit,
# fmt_energy_per_byte, fmt_energy_per_flop, fmt_sci_flops). Because a star import
# marked all 64 as available, a cell using one of those 16 with only
# `from mlsysim import *` passed this check and then raised NameError at render.
# That is exactly how the model_compression fmt_memory_capacity bug shipped.
# Deriving the set makes the drift impossible.
#
# _FALLBACK is used only when mlsysim cannot be imported (so the check still
# runs in a bare environment); it lists the names verified as really exported.
_MLSYSIM_STAR_FALLBACK = frozenset({
    "MarkdownStr", "assert_qty_close", "check", "fmt", "fmt_acceleration", "fmt_angle",
    "fmt_angular_velocity", "fmt_angular_acceleration", "fmt_area", "fmt_arithmetic_intensity", "fmt_bandwidth",
    "fmt_battery_capacity", "fmt_capacitance", "fmt_carbon_intensity", "fmt_charge",
    "fmt_compute_efficiency", "fmt_count", "fmt_count_range", "fmt_current", "fmt_decibel",
    "fmt_density", "fmt_display_math", "fmt_emissions", "fmt_energy", "fmt_energy_per_bit",
    "fmt_energy_per_byte", "fmt_energy_per_flop", "fmt_energy_per_op", "fmt_eur",
    "fmt_flop_rate", "fmt_flops", "fmt_flow_rate", "fmt_force", "fmt_force_rate", "fmt_fps",
    "fmt_frac", "fmt_frequency", "fmt_heat_capacity", "fmt_heat_flux", "fmt_illuminance",
    "fmt_inductance", "fmt_inertia", "fmt_int", "fmt_jerk", "fmt_latency", "fmt_length",
    "fmt_magnitude", "fmt_mass", "fmt_mass_flow", "fmt_mass_flow_rate", "fmt_math",
    "fmt_memory", "fmt_memory_capacity", "fmt_multiple", "fmt_multiple_range", "fmt_ops_rate",
    "fmt_params", "fmt_percent", "fmt_percent_range", "fmt_power", "fmt_power_rate",
    "fmt_pp", "fmt_qty", "fmt_qty_int", "fmt_qty_range", "fmt_range", "fmt_rate", "fmt_ratio",
    "fmt_resistance", "fmt_sci", "fmt_sci_flops", "fmt_sci_qty", "fmt_specific_heat",
    "fmt_stiffness", "fmt_temperature", "fmt_temperature_rate", "fmt_text",
    "fmt_thermal_resistance", "fmt_time", "fmt_time_range", "fmt_token_rate", "fmt_tokens",
    "fmt_motor_constant", "fmt_torque", "fmt_torque_constant", "fmt_torque_rate", "fmt_unit", "fmt_usd",
    "fmt_usd_range", "fmt_val", "fmt_velocity", "fmt_voltage", "fmt_volume",
    "fmt_volumetric_flow", "fmt_water", "fmt_water_intensity", "fmt_water_rate",
})


def _derive_mlsysim_star_fmt_names() -> frozenset[str]:
    """What `from mlsysim import *` really puts in the namespace, fmt-family only.

    Honors __all__ when the package defines one, which is what a star import
    actually obeys. Falls back to the verified static set if mlsysim is not
    importable, so the check degrades to "correct as of the last audit" rather
    than silently excusing every helper.
    """
    try:
        import mlsysim  # noqa: PLC0415
    except Exception:
        return _MLSYSIM_STAR_FALLBACK
    exported = getattr(mlsysim, "__all__", None) or [
        n for n in dir(mlsysim) if not n.startswith("_")
    ]
    derived = frozenset(
        n for n in exported
        if n.startswith("fmt") or n in ("sci_latex", "MarkdownStr", "check")
    )
    # Sanity gate. From the repo root, `import mlsysim` resolves to the outer
    # PACKAGE DIRECTORY as an empty namespace package: the import succeeds but
    # exports nothing. Without this gate the derivation returns an empty set and
    # the check flags every fmt call in the book as a missing import. Require the
    # two names that must be present in any real mlsysim before trusting it.
    if not {"fmt", "check"} <= derived:
        return _MLSYSIM_STAR_FALLBACK
    return derived


MLSYSIM_STAR_FMT_NAMES = _derive_mlsysim_star_fmt_names()

def _derive_all_fmt_family() -> frozenset[str]:
    """Every fmt-family name: the call pattern's names, the package star
    exports, and the fmt-prefixed exports of mlsysim.fmt (2026-12-20: three
    exported formatters were missing from the call pattern)."""
    names = set(re.findall(r"[A-Za-z_]\w*", FMT_FAMILY_USE.pattern.split("(", 1)[1].split(")", 1)[0]))
    names |= MLSYSIM_STAR_FMT_NAMES
    try:
        import mlsysim.fmt as fmt_module  # noqa: PLC0415
        names |= {n for n in getattr(fmt_module, "__all__", ()) if n.startswith("fmt")}
    except Exception:
        pass
    return frozenset(names)


# Every fmt-family name, for `from mlsysim.fmt import *` and call recognition.
ALL_FMT_FAMILY = _derive_all_fmt_family()

# Pattern: fmt_percent(..., suffix=...) — fmt_percent does not accept suffix=.
# This would raise a TypeError at render time.
FMT_PERCENT_SUFFIX = re.compile(
    r"\bfmt_percent\([^)]*\bsuffix\s*="
)

# Pattern: manual string assembly around formatter helpers that already support
# prefix=/suffix=. These are line-local on purpose; the `str(fmt(...))` branch
# catches the multi-line bug class where a separate line does
# `"\\$" + str(fmt(...))`.
DECORATABLE_FMT_CALL = r"(?:fmt|fmt_int)"
MANUAL_FMT_STR_WRAP = re.compile(
    rf"\bstr\s*\(\s*{DECORATABLE_FMT_CALL}\s*\("
)
MANUAL_FMT_SUFFIX_CONCAT = re.compile(
    rf"\b{DECORATABLE_FMT_CALL}\s*\([^#\n]*\)\s*\+\s*(?:[rRuUbBfF]*)?[\"']"
)
MANUAL_FMT_PREFIX_CONCAT = re.compile(
    rf"(?:[rRuUbBfF]*)?[\"'][^#\n]*[\"']\s*\+\s*(?:str\s*\(\s*)?{DECORATABLE_FMT_CALL}\s*\("
)


@dataclass
class Violation:
    """One canonical-formatter violation at a file line."""

    file: str
    line: int
    code: str
    message: str
    context: str


def _suffix_of(ref: str) -> str:
    """Return the suffix of the last component of a dotted ref."""
    last = ref.split(".")[-1]
    for s in ALLOWED_SUFFIXES:
        if last.endswith(s):
            return s
    return ""


def _audit_python_cells(qmd_path: Path, lines: list[str] | None = None) -> list[Violation]:
    """Find _str/_math/_eq/_frac assignments inside Python cells that don't
    use the canonical formatter family."""
    out: list[Violation] = []
    if lines is None:
        lines = qmd_path.read_text(encoding="utf-8").splitlines()
    rel = str(qmd_path)
    in_cell = False
    for i, line in enumerate(lines, 1):
        if not in_cell:
            if line.startswith("```{python}"):
                in_cell = True
            continue
        if line.startswith("```") and CELL_END.match(line):
            in_cell = False
            continue

        # We only check assignments where the variable name has an approved suffix.
        m = PLAIN_ASSIGN.match(line)
        if not m:
            continue
        varname, rhs = m.group(1), m.group(2)
        suffix = _suffix_of(varname)
        if not suffix:
            continue  # name doesn't carry our convention; not our concern

        # Skip "type-hint" reassignment patterns or augmented assignments.
        if "==" in line[:line.index("=") + 2]:
            continue

        # Skip when RHS itself is a function call to a canonical helper.
        if suffix == "_str":
            if CANONICAL_STR_CALL.search(rhs) or CANONICAL_MATH_CALL.search(rhs):
                continue
        elif suffix in ("_math", "_eq"):
            if CANONICAL_MATH_CALL.search(rhs):
                continue
        elif suffix == "_frac":
            if CANONICAL_FRAC_CALL.search(rhs):
                continue

        # Skip when RHS is just another variable (e.g., `x_str = y_str`).
        # That's a re-binding, not a fresh format; the original assignment
        # is what we want to catch.
        if re.match(r"^\s*[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*\s*$", rhs):
            continue

        # Flag: a bare f-string is the most common violation, but ANY
        # non-canonical RHS for a _str-family variable is a violation.
        is_fstring = bool(re.match(r"^\s*f[\"']", rhs))
        code = "noncanonical_fstring_assign" if is_fstring else "noncanonical_str_assign"
        out.append(
            Violation(
                file=rel,
                line=i,
                code=code,
                message=(
                    f"`{varname}` (suffix `{suffix}`) is not built via the "
                    f"canonical helper family (fmt/fmt_int/fmt_usd/fmt_percent/"
                    f"fmt_pp/fmt_multiple/fmt_count/fmt_ratio/fmt_range/fmt_qty/fmt_qty_int/"
                    f"fmt_*_range/fmt_time/fmt_rate/domain fmt helpers/fmt_math/fmt_frac/"
                    f"MarkdownStr). "
                    f"Use the appropriate helper from mlsysim.fmt so the value "
                    f"renders correctly inside math mode."
                ),
                context=line.strip()[:160],
            )
        )

    return out


def _audit_inline_refs(qmd_path: Path, lines: list[str] | None = None) -> list[Violation]:
    """Find `{python} X` references in prose where X (or its last
    component) doesn't end in an approved suffix."""
    out: list[Violation] = []
    if lines is None:
        lines = qmd_path.read_text(encoding="utf-8").splitlines()
    rel = str(qmd_path)
    in_cell = False
    for i, line in enumerate(lines, 1):
        if in_cell:
            if line.startswith("```") and CELL_END.match(line):
                in_cell = False
            continue
        if line.startswith("```{python}"):
            in_cell = True
            continue
        if "`{python}" not in line:
            continue

        for m in INLINE_REF.finditer(line):
            ref = m.group(1)
            if not _suffix_of(ref):
                out.append(
                    Violation(
                        file=rel,
                        line=i,
                        code="inline_ref_no_canonical_suffix",
                        message=(
                            f"`{{python}} {ref}` does not end in an approved "
                            f"suffix ({', '.join(ALLOWED_SUFFIXES)}). Rename the "
                            f"underlying attribute so the type-of-value is "
                            f"declared by the suffix."
                        ),
                        context=line.strip()[:160],
                    )
                )

    return out


def _audit_double_wrap(qmd_path: Path, lines: list[str] | None = None) -> list[Violation]:
    """Find fmt-family calls whose first positional arg is itself a fmt-family
    call or a _str/_math/_eq/_frac variable.

    Both shapes pass a MarkdownStr into fmt(), which fails at render time
    with ``ValueError: Unknown format code 'f' for object of type 'MarkdownStr'``.
    Seen in 2026-05 codemod artifacts.
    """
    out: list[Violation] = []
    if lines is None:
        lines = qmd_path.read_text(encoding="utf-8").splitlines()
    rel = str(qmd_path)
    in_cell = False
    for i, line in enumerate(lines, 1):
        if not in_cell:
            if line.startswith("```{python}"):
                in_cell = True
            continue
        if line.startswith("```") and CELL_END.match(line):
            in_cell = False
            continue
        m = DOUBLE_WRAP_CALL.search(line)
        if not m:
            continue
        out.append(
            Violation(
                file=rel,
                line=i,
                code="double_wrap_fmt",
                message=(
                    "Double-wrap detected: a fmt-family call receives a "
                    "MarkdownStr (either another fmt(...) call or a "
                    "_str/_math/_eq/_frac variable) as its first arg. The "
                    "outer fmt() will raise ValueError at render time. "
                    "Pass the underlying numeric value directly, and use "
                    "prefix=/suffix= to compose the final string."
                ),
                context=line.strip()[:160],
            )
        )
    return out


def _audit_precision_loss_on_small_floats(qmd_path: Path, lines: list[str] | None = None) -> list[Violation]:
    """Find fmt(VAR, precision=0, ...) calls where VAR is assigned a non-
    integer literal float — i.e., a value with a meaningful fractional
    part where precision=0 silently discards the author's intent.

    Two sub-classes:
    (a) value rounds to '0' at precision=0 → trips fmt()'s runtime guard
        (loud failure — ValueError at render time). Examples: 0.001, 0.4.
    (b) value rounds to a non-zero integer → guard does NOT fire (silent
        failure — the rendered prose carries the wrong number, which is
        worse). Examples:
          • `util_peak = 0.85` → "1" → prose `1 × 312 = 265` is false
          • `weight_int4_shard_gb = 8.75` → "9" → prose `80 - 9 = 71.25`
            visibly contradicts itself.

    Both sub-classes are real bugs. The author wrote a non-integer literal
    intending to display its fractional value; rounding it to integer
    discards that intent regardless of which integer it lands on.
    """
    out: list[Violation] = []
    if lines is None:
        lines = qmd_path.read_text(encoding="utf-8").splitlines()
    rel = str(qmd_path)
    in_cell = False
    cell_assignments: dict[str, tuple[int, float]] = {}
    for i, line in enumerate(lines, 1):
        if not in_cell:
            if line.startswith("```{python}"):
                in_cell = True
                cell_assignments = {}
            continue
        if line.startswith("```") and CELL_END.match(line):
            in_cell = False
            continue

        # Record any non-integer literal-float assignment. Skip values that
        # parse to an integer (e.g., 100.0) — formatting those at
        # precision=0 produces the right display and is not a bug.
        m_assign = NONINT_FLOAT_ASSIGN.match(line)
        if m_assign:
            varname = m_assign.group(1)
            try:
                value = float(m_assign.group(2))
            except ValueError:
                continue
            if value != int(value):
                cell_assignments[varname] = (i, value)
            continue

        # Check fmt(VAR, precision=0, ...) calls.
        m_call = PRECISION_ZERO_CALL.search(line)
        if not m_call:
            continue
        var = m_call.group(1).split(".")[-1]
        if var not in cell_assignments:
            continue
        assign_line, value = cell_assignments[var]
        rounded = f"{value:.0f}"
        if rounded == "0":
            kind = (
                f"Rounding `{value}` to integer produces '0', which trips "
                f"fmt()'s precision-loss guard at render time (loud "
                f"failure — ValueError)."
            )
        else:
            kind = (
                f"Rounding `{value}` to integer produces '{rounded}', "
                f"which does NOT trip fmt()'s guard but silently displays "
                f"the wrong value. If the prose uses this in arithmetic "
                f"(e.g., `{var} × X = Y`), the rendered equation becomes "
                f"nonsense (`{rounded} × X = Y` is false unless Y matches)."
            )
        out.append(
            Violation(
                file=rel,
                line=i,
                code="precision_zero_on_small_float",
                message=(
                    f"`{var}` was assigned `{value}` at line {assign_line} "
                    f"and is formatted with `precision=0`. {kind} Fix "
                    f"options: (a) bump precision to preserve the value "
                    f"(e.g., `precision=2` for `{value}`), (b) use "
                    f"`fmt_int({var})` if integer rounding to `{rounded}` "
                    f"is genuinely intentional, or (c) use "
                    f"`MarkdownStr(f\"{{x}}\")` for value ranges that "
                    f"span orders of magnitude."
                ),
                context=line.strip()[:160],
            )
        )
    return out


def _audit_spurious_decimal_precision(qmd_path: Path, lines: list[str] | None = None) -> list[Violation]:
    """Find fmt(INTEGER_LITERAL, precision>=1) — produces spurious .0 at runtime."""
    out: list[Violation] = []
    if lines is None:
        lines = qmd_path.read_text(encoding="utf-8").splitlines()
    rel = str(qmd_path)
    in_cell = False
    for i, line in enumerate(lines, 1):
        if not in_cell:
            if line.startswith("```{python}"):
                in_cell = True
            continue
        if line.startswith("```") and CELL_END.match(line):
            in_cell = False
            continue

        m = SPURIOUS_DECIMAL_FMT.search(line)
        if not m:
            continue
        literal, prec = m.group(1), m.group(2)
        out.append(
            Violation(
                file=rel,
                line=i,
                code="spurious_decimal_precision",
                message=(
                    f"Integer literal `{literal}` is formatted with "
                    f"`precision={prec}`, which produces spurious trailing "
                    f"zeros (e.g. `{literal}.{'0' * int(prec)}`). Use "
                    f"`precision=0` or `fmt_int({literal})` instead."
                ),
                context=line.strip()[:160],
            )
        )
    return out


def _audit_implicit_int_cast_precision_zero(qmd_path: Path, lines: list[str] | None = None) -> list[Violation]:
    """Prefer fmt_int(...) over fmt(round/int(...), precision=0) for explicit intent."""
    out: list[Violation] = []
    if lines is None:
        lines = qmd_path.read_text(encoding="utf-8").splitlines()
    rel = str(qmd_path)
    in_cell = False
    for i, line in enumerate(lines, 1):
        if not in_cell:
            if line.startswith("```{python}"):
                in_cell = True
            continue
        if line.startswith("```") and CELL_END.match(line):
            in_cell = False
            continue
        if not IMPLICIT_INT_CAST_FMT.search(line):
            continue
        if "precision=0" not in line:
            continue
        cast = "int(...)" if re.search(r"\bfmt\(\s*int\(", line) else "round(...)"
        out.append(
            Violation(
                file=rel,
                line=i,
                code="prefer_fmt_int",
                message=(
                    f"Use `fmt_int(...)` instead of `fmt({cast}, precision=0)` "
                    f"so integer display intent is explicit at the call site."
                ),
                context=line.strip()[:160],
            )
        )
    return out


def _without_comment(line: str) -> str:
    """``line`` with any trailing comment removed, keeping ``#`` in strings.

    Uses the tokenizer so ``color = "#fff"`` keeps its code. A line the
    tokenizer cannot read alone (inside a multi-line string or bracket) is
    returned unchanged.
    """
    try:
        for tok in tokenize.generate_tokens(io.StringIO(line).readline):
            if tok.type == tokenize.COMMENT:
                return line[: tok.start[1]]
    except (tokenize.TokenError, IndentationError, SyntaxError):
        pass
    return line


def _fmt_bound_names(names_blob: str) -> set[str]:
    """Names an import of ``names_blob`` from mlsysim.fmt binds.

    Parsed with ast so comments and the original side of ``x as y`` do not
    count as imports (2026-12-20: a word scan counted ``fmt`` in a comment
    and in ``fmt as render`` as an import of fmt).
    """
    try:
        tree = ast.parse("from mlsysim.fmt import " + names_blob.strip())
    except SyntaxError:
        return set()
    return {
        alias.asname or alias.name
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom)
        for alias in node.names
    }


def _is_fmt_family(name: str) -> bool:
    return name in ALL_FMT_FAMILY


def _missing_import(rel: str, line_no: int, name: str, context: str) -> Violation:
    return Violation(
        file=rel,
        line=line_no,
        code="missing_fmt_import",
        message=(
            f"`{name}(...)` is used here but `{name}` has not yet "
            f"been imported from `mlsysim.fmt` in any prior cell. "
            f"Quarto evaluates cells in document order; add "
            f"`{name}` to this cell's import block (or an earlier "
            f"cell's) so the call resolves at exec time."
        ),
        context=context.strip()[:160],
    )


def _bound_by(node: ast.ImportFrom) -> set[str]:
    bound: set[str] = set()
    for alias in node.names:
        if alias.name == "*":
            bound |= ALL_FMT_FAMILY if node.module == "mlsysim.fmt" else MLSYSIM_STAR_FMT_NAMES
        elif node.module == "mlsysim.fmt" or alias.name in MLSYSIM_STAR_FMT_NAMES:
            bound.add(alias.asname or alias.name)
    return bound


def _fmt_events(tree: ast.AST) -> list[tuple]:
    """Scope-aware fmt-family imports, deletions and bare-name calls.

    Returns events in source order: module-level ``("import", names)`` and
    ``("del", names)``, and ``("call", name, line, visible)`` for every
    bare-name call. ``visible`` is a snapshot of the enclosing scopes' own
    imports at that point: every enclosing function body, plus a class body
    only for calls made directly in it (Python does not search a class
    namespace from a method). Imports inside a function or class never bind
    module names.

    Calls inside a function body are judged when the function is defined,
    not when it runs. That is conservative: a helper defined above the
    import it relies on is flagged even if it is first called after the
    import; move the import above the helper.

    Known limits, accepted because no chapter cell does these and executing
    the cells, as ``binder check code`` does, is the authoritative test: a
    function-local import that shadows a module import, an import on one
    branch only, ``del`` of a tuple or inside a function, and a class-body
    comprehension that uses a class-body import (2026-12-20, seven gate
    rounds; reports in the pins-to-lego campaign's gate folder).
    """
    events: list[tuple] = []

    def visible(scopes: tuple) -> set[str]:
        names: set[str] = set()
        for i, (kind, bound) in enumerate(scopes):
            if kind == "function" or i == len(scopes) - 1:
                names |= bound
        return names

    def visit(node: ast.AST, scopes: tuple) -> None:
        # scopes: innermost-last tuple of (kind, names imported so far) for
        # enclosing class and function bodies; empty at module level.
        if isinstance(node, ast.ImportFrom) and node.module in ("mlsysim.fmt", "mlsysim"):
            if scopes:
                scopes[-1][1].update(_bound_by(node))
            else:
                events.append(("import", _bound_by(node)))
            return
        if isinstance(node, ast.Delete) and not scopes:
            events.append(("del", {t.id for t in node.targets if isinstance(t, ast.Name)}))
            return
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            for expr in [*getattr(node, "decorator_list", []), *node.args.defaults, *[d for d in node.args.kw_defaults if d]]:
                visit(expr, scopes)
            inner = (*scopes, ("function", set()))
            for stmt in node.body if isinstance(node.body, list) else [node.body]:
                visit(stmt, inner)
            return
        if isinstance(node, ast.ClassDef):
            for expr in [*node.decorator_list, *node.bases, *[k.value for k in node.keywords]]:
                visit(expr, scopes)
            inner = (*scopes, ("class", set()))
            for stmt in node.body:
                visit(stmt, inner)
            return
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and _is_fmt_family(node.func.id):
            events.append(("call", node.func.id, node.lineno, visible(scopes)))
        for child in ast.iter_child_nodes(node):
            visit(child, scopes)

    for stmt in tree.body:
        visit(stmt, ())
    return events


def _audit_missing_fmt_imports(qmd_path: Path) -> list[Violation]:
    """Find files where a fmt-family helper is called in a cell before any
    cell imports it from mlsysim.fmt.

    Quarto cells share a Jupyter kernel namespace, so an import in an
    earlier cell satisfies later uses, but a use in cell N that imports
    only in cell N+1 fails at execution time. Cells are read in document
    order with a cumulative set of imported names.

    Each cell is parsed with ast and its imports, deletions and bare-name
    calls are processed in execution order with scope (``_fmt_events``), so
    comments and string literals can neither bind nor use a name (2026-12-20:
    five gate rounds found line-scan and scope cases). A conditional import
    at module level counts as bound. A cell Python cannot parse, such as one
    with notebook magics, falls back to the line scan in ``_scan_cell_lines``.
    """
    out: list[Violation] = []
    # Split on physical newlines only: splitlines() also breaks at form feeds
    # and U+2028, which would turn part of a comment into code.
    lines = [ln.rstrip("\r") for ln in qmd_path.read_text(encoding="utf-8").split("\n")]
    rel = str(qmd_path)
    imported: set[str] = set()  # cumulative across cells in document order
    flagged: set[tuple[str, int]] = set()  # dedupe per (name, line)

    cells: list[tuple[int, list[str]]] = []  # (qmd line of first code line, lines)
    in_cell = False
    for i, line in enumerate(lines, 1):
        if CELL_START.match(line):
            in_cell, first, body = True, i + 1, []
            continue
        if in_cell and CELL_END.match(line):
            in_cell = False
            cells.append((first, body))
            continue
        if in_cell:
            body.append(line)

    for first, body in cells:
        try:
            tree = ast.parse("\n".join(body))
        except SyntaxError:
            _scan_cell_lines(body, first, rel, imported, flagged, out)
            continue
        for event in _fmt_events(tree):
            if event[0] == "import":
                imported |= event[1]
            elif event[0] == "del":
                imported -= event[1]
            else:
                _, name, line_no, local = event
                qmd_line = first + line_no - 1
                if name in imported or name in local or (name, qmd_line) in flagged:
                    continue
                flagged.add((name, qmd_line))
                out.append(_missing_import(rel, qmd_line, name, lines[qmd_line - 1]))
    return out


def _scan_cell_lines(
    body: list[str],
    first: int,
    rel: str,
    imported: set[str],
    flagged: set[tuple[str, int]],
    out: list[Violation],
) -> None:
    """Line-scan fallback for a cell that does not parse as Python."""
    pending_import_buffer: list[str] = []
    in_paren_import = False
    for i, line in enumerate(body, first):
        # Imports and calls are read from the code with comments removed, so
        # a commented-out import binds nothing, a `)` in a comment does not end
        # a parenthesized import, and a name in a comment is not a call
        # (2026-12-20 re-gates).
        code = _without_comment(line)

        # Multi-line paren import handling.
        if in_paren_import:
            pending_import_buffer.append(code)
            if ")" in code:
                imported.update(_fmt_bound_names("\n".join(pending_import_buffer)))
                in_paren_import = False
                pending_import_buffer = []
            continue

        # Single-line `from mlsysim.fmt import ...` (with or without parens).
        m_imp = FMT_IMPORT_LINE.search(code)
        if m_imp:
            blob = m_imp.group(1)
            if "(" in blob and ")" not in blob:
                pending_import_buffer = [blob]
                in_paren_import = True
                continue
            imported.update(_fmt_bound_names(blob))
            continue

        if MLSYSIM_STAR_IMPORT.search(code):
            imported.update(MLSYSIM_STAR_FMT_NAMES)
            continue

        # Skip comment lines.
        if line.strip().startswith("#"):
            continue

        # Check fmt-family uses.
        for m in FMT_FAMILY_USE.finditer(code):
            name = m.group(1)
            if name in imported:
                continue
            if (name, i) in flagged:
                continue
            flagged.add((name, i))
            out.append(_missing_import(rel, i, name, line))


def _audit_fmt_percent_suffix(qmd_path: Path, lines: list[str] | None = None) -> list[Violation]:
    """Flag ``fmt_percent(..., suffix=...)`` calls.

    ``fmt_percent()`` does not accept a ``suffix=`` keyword argument.  The
    percent glyph is owned by the formatter via ``style=`` (``'prose'`` →
    "85 percent", ``'symbol'`` → "85%", ``'number'`` → "85").  Passing
    ``suffix=`` raises ``TypeError`` at render time.
    """
    out: list[Violation] = []
    if lines is None:
        lines = qmd_path.read_text(encoding="utf-8").splitlines()
    rel = str(qmd_path)
    in_cell = False
    for i, line in enumerate(lines, 1):
        if not in_cell:
            if line.startswith("```{python}"):
                in_cell = True
            continue
        if line.startswith("```") and CELL_END.match(line):
            in_cell = False
            continue
        if FMT_PERCENT_SUFFIX.search(line):
            out.append(
                Violation(
                    file=rel,
                    line=i,
                    code="fmt_percent_suffix",
                    message=(
                        "fmt_percent() does not accept suffix=. The percent "
                        "glyph is owned by the formatter: pass style='prose' "
                        "(\"85 percent\") or style='symbol' (\"85%\") instead "
                        "of a suffix."
                    ),
                    context=line.strip()[:160],
                )
            )
    return out


def _audit_manual_fmt_string_assembly(qmd_path: Path, lines: list[str] | None = None) -> list[Violation]:
    """Flag manual prefix/suffix assembly around fmt-family outputs.

    `fmt()` and `fmt_int()` return MarkdownStr and already support
    `prefix=`/`suffix=`. Manually wrapping them with `str(...)` or
    concatenating literal strings recreates the old escape-hatch style and is
    easy to break in Quarto math/prose contexts.
    """
    out: list[Violation] = []
    if lines is None:
        lines = qmd_path.read_text(encoding="utf-8").splitlines()
    rel = str(qmd_path)
    in_cell = False
    for i, line in enumerate(lines, 1):
        if not in_cell:
            if line.startswith("```{python}"):
                in_cell = True
            continue
        if line.startswith("```") and CELL_END.match(line):
            in_cell = False
            continue
        if line.strip().startswith("#"):
            continue

        if MANUAL_FMT_STR_WRAP.search(line):
            reason = "str(fmt(...))"
        elif MANUAL_FMT_SUFFIX_CONCAT.search(line):
            reason = "fmt(...) + literal"
        elif MANUAL_FMT_PREFIX_CONCAT.search(line):
            reason = "literal + fmt(...)"
        else:
            continue

        out.append(
            Violation(
                file=rel,
                line=i,
                code="manual_fmt_string_assembly",
                message=(
                    f"Manual formatter string assembly detected ({reason}). "
                    "Use `prefix=` and/or `suffix=` on fmt()/fmt_int() "
                    "instead of concatenating or coercing the formatter output."
                ),
                context=line.strip()[:160],
            )
        )
    return out


def _extract_python_cells(lines: list[str]):
    """Yield ``(fence_line, source)`` for each Python cell in a QMD file."""
    in_cell = False
    start = 0
    body: list[str] = []
    for i, line in enumerate(lines, 1):
        if not in_cell:
            if line.startswith("```{python}"):
                in_cell = True
                start = i
                body = []
            continue
        if line.startswith("```") and CELL_END.match(line):
            yield start, "\n".join(body)
            in_cell = False
            body = []
            continue
        body.append(line)


def _call_name(node: ast.AST) -> str:
    """Return the bare name of a call target (``f`` or ``obj.f``), or ``""`` otherwise."""
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    return ""


def _string_template(node: ast.AST) -> str:
    """Return literal text with formatted slots replaced by ``{}``."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.JoinedStr):
        parts: list[str] = []
        for value in node.values:
            if isinstance(value, ast.Constant) and isinstance(value.value, str):
                parts.append(value.value)
            else:
                parts.append("{}")
        return "".join(parts)
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        return _string_template(node.left) + _string_template(node.right)
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
        # Preserve the common MarkdownStr((rf"$...$").replace(...)) shape.
        return _string_template(node.func.value)
    return ""


def _audit_manual_markdown_math(qmd_path: Path, lines: list[str] | None = None) -> list[Violation]:
    """Flag MarkdownStr("$...$") and MarkdownStr("$$...$$") math wrappers."""
    out: list[Violation] = []
    if lines is None:
        lines = qmd_path.read_text(encoding="utf-8").splitlines()
    rel = str(qmd_path)
    for fence_line, src in _extract_python_cells(lines):
        if "MarkdownStr" not in src:
            continue
        try:
            tree = ast.parse(src)
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call) or _call_name(node.func) != "MarkdownStr" or not node.args:
                continue
            template = _string_template(node.args[0]).strip()
            if not (template.startswith("$") and template.endswith("$")):
                continue
            helper = "fmt_display_math" if template.startswith("$$") else "fmt_math"
            out.append(
                Violation(
                    file=rel,
                    line=fence_line + node.lineno,
                    code="manual_markdownstr_math",
                    message=(
                        f"Manual MarkdownStr math wrapper detected. Use `{helper}(...)` "
                        "so math rendering goes through the canonical formatter API."
                    ),
                    context=(ast.get_source_segment(src, node) or "").replace("\n", " ")[:160],
                )
            )
    return out


def audit(paths: list[Path]) -> list[Violation]:
    """Run every canonical-formatter audit over each file, or each ``.qmd`` under a directory."""
    all_violations: list[Violation] = []
    for p in paths:
        if p.is_file():
            files = [p]
        else:
            files = iter_qmd_files(p)
        for f in files:
            text = f.read_text(encoding="utf-8")
            has_cell = "```{python}" in text
            has_inline = "`{python}" in text
            if not has_cell and not has_inline:
                continue
            lines = text.splitlines()
            if has_cell:
                all_violations.extend(_audit_python_cells(f, lines=lines))
            if has_inline:
                all_violations.extend(_audit_inline_refs(f, lines=lines))
            if has_cell:
                all_violations.extend(_audit_double_wrap(f, lines=lines))
                all_violations.extend(_audit_precision_loss_on_small_floats(f, lines=lines))
                all_violations.extend(_audit_spurious_decimal_precision(f, lines=lines))
                all_violations.extend(_audit_implicit_int_cast_precision_zero(f, lines=lines))
                all_violations.extend(_audit_missing_fmt_imports(f))
                all_violations.extend(_audit_fmt_percent_suffix(f, lines=lines))
                all_violations.extend(_audit_manual_fmt_string_assembly(f, lines=lines))
                all_violations.extend(_audit_manual_markdown_math(f, lines=lines))
    return all_violations


def main() -> int:
    """CLI entry point: audit the given paths (default ``books``) and print the result.

    Output is a per-violation report by default, a JSON list with ``--json``,
    or a per-file table of counts by code with ``--by-file``.
    Returns 1 if any violation was found, otherwise 0.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "paths",
        nargs="*",
        type=Path,
        help="QMD files or directories. Defaults to books/.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit machine-readable JSON instead of human report.",
    )
    parser.add_argument(
        "--by-file",
        action="store_true",
        help="Aggregate counts by file; suppress per-violation detail.",
    )
    args = parser.parse_args()

    targets = args.paths or [Path("books")]
    violations = audit(targets)

    if args.json:
        out = [
            {
                "file": v.file,
                "line": v.line,
                "code": v.code,
                "message": v.message,
                "context": v.context,
            }
            for v in violations
        ]
        print(json.dumps(out, indent=2))
        return 1 if violations else 0

    if args.by_file:
        by_file: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
        for v in violations:
            by_file[v.file][v.code] += 1
        codes = sorted({v.code for v in violations})
        header = f"{'file':<70s}" + "".join(f"  {c:<28s}" for c in codes) + "  total"
        print(header)
        print("-" * len(header))
        for f in sorted(by_file):
            row = f"{f:<70s}"
            total = 0
            for c in codes:
                n = by_file[f][c]
                total += n
                row += f"  {n:<28d}"
            row += f"  {total}"
            print(row)
        print(f"\nTotal violations: {len(violations)} across {len(by_file)} files")
        return 1 if violations else 0

    # Default: detailed per-violation report.
    for v in violations:
        print(f"{v.file}:{v.line}  [{v.code}]  {v.message}")
        print(f"  {v.context}")
        print()
    print(f"Total violations: {len(violations)}")
    return 1 if violations else 0


if __name__ == "__main__":
    sys.exit(main())
