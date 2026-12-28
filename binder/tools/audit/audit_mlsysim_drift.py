#!/usr/bin/env python3
"""
audit_mlsysim_drift.py — find hand-coded values in chapter QMDs that should
come from mlsysim's canonical constants.

Approach:
  1. Use the hand-curated CANONICAL table of Rows (name fragment, numeric
     value, fractional tolerance, registry expression, unit, rounding rule)
     mirroring mlsysim registry values.
  2. Walk every chapter QMD's Python cells. For each numeric literal
     assignment, check if (a) the variable name resembles a canonical name
     fragment AND (b) the literal matches the canonical value (within
     tolerance to allow for unit conversions and rounding).
  3. Report drift.

This is a one-time audit (a recurring lint can be added separately to
`check math --scope canonical` if drift is significant).
"""

from __future__ import annotations

import math
import re
import sys
from pathlib import Path
from typing import NamedTuple

class Row(NamedTuple):
    """One canonical value: how a chapter would hand-type it and how to recompute it.

    ``fragment``, ``value`` and ``tol`` drive the chapter drift scan (``tol`` is
    the fractional slack for a hand-typed literal). ``expr`` is one executable
    expression over the ``mlsysim`` namespace, ``unit`` the unit ``value`` is
    stated in (``""`` for a plain count or ratio, which must not carry units),
    and ``rounding`` how ``value`` was rounded from the registry: ``"dp:N"`` for
    N decimal places or ``"sf:N"`` for N significant figures. --verify-table
    accepts a row only when the registry value, converted to ``unit``, rounds
    to ``value`` (2026-12-18, Codex final audit finding 17).
    """

    fragment: str
    value: float
    tol: float
    expr: str
    unit: str
    rounding: str
    note: str = ""

    @property
    def path(self) -> str:
        """Human-readable source for reports: expression, unit and note."""
        unit = f" ({self.unit})" if self.unit else ""
        note = f"; {self.note}" if self.note else ""
        return f"{self.expr}{unit}{note}"


_H100_REGISTER_TOTAL = "Hardware.Cloud.H100.compute.sm_count * Hardware.Cloud.H100.memory.register_file_per_sm"

# Hand-curated registry of canonical values. Names are *fragments* — we
# substring-match against variable identifiers in QMDs.
CANONICAL = [
    # GPU compute (TFLOP/s and TOPS) — registry paths for drift hints
    Row("v100_fp16",      125,   0.02, "Hardware.Cloud.V100.compute.peak_flops", "TFLOPs/s", "dp:0"),
    Row("v100_tflops",    125,   0.02, "Hardware.Cloud.V100.compute.peak_flops", "TFLOPs/s", "dp:0"),
    Row("v100_fp32",      15.7,  0.05, 'Hardware.Cloud.V100.compute.precision_flops["fp32"]', "TFLOPs/s", "dp:1"),
    Row("a100_fp16",      312,   0.02, "Hardware.Cloud.A100.compute.peak_flops", "TFLOPs/s", "dp:0"),
    Row("a100_tflops",    312,   0.02, "Hardware.Cloud.A100.compute.peak_flops", "TFLOPs/s", "dp:0"),
    Row("a100_tf32",      156,   0.02, 'Hardware.Cloud.A100.compute.precision_flops["tf32"]', "TFLOPs/s", "dp:0"),
    Row("a100_fp32",      19.5,  0.05, 'Hardware.Cloud.A100.compute.precision_flops["fp32"]', "TFLOPs/s", "dp:1"),
    Row("a100_int8",      624,   0.02, 'Hardware.Cloud.A100.compute.precision_flops["int8"]', "TOPS", "dp:0"),
    Row("a100_sparse",    624,   0.02, 'Hardware.Cloud.A100.compute.precision_flops["fp16_sparse"]',
        "TFLOPs/s", "dp:0"),
    Row("h100_fp16",      989,   0.02, "Hardware.Cloud.H100.compute.peak_flops", "TFLOPs/s", "dp:0"),
    Row("h100_tflops",    989,   0.02, "Hardware.Cloud.H100.compute.peak_flops", "TFLOPs/s", "dp:0"),
    Row("h100_fp8",       1979,  0.02, 'Hardware.Cloud.H100.compute.precision_flops["fp8"]', "TFLOPs/s", "dp:0"),
    Row("h100_tf32",      494,   0.02, 'Hardware.Cloud.H100.compute.precision_flops["tf32"]', "TFLOPs/s", "dp:0",
        "registry 494.5 = 989 / 2; 494 is its whole-number rounding"),
    Row("h100_int8",      1979,  0.02, 'Hardware.Cloud.H100.compute.precision_flops["int8"]', "TOPS", "dp:0"),
    Row("b200_fp16",      2250,  0.02, "Hardware.Cloud.B200.compute.peak_flops", "TFLOPs/s", "dp:0",
        "dense; 4500 is the sparse rate"),
    Row("b200_fp8",       4500,  0.02, 'Hardware.Cloud.B200.compute.precision_flops["fp8"]', "TFLOPs/s", "dp:0",
        "dense; 9000 is the sparse rate"),
    Row("mi300x_fp16",    1307,  0.02, "Hardware.Cloud.MI300X.compute.peak_flops", "TFLOPs/s", "dp:0"),

    # GPU memory (GiB, GB/s, TB/s). Capacities are binary GiB; the vendor
    # label prints the same number with "GB".
    Row("v100_mem_gb",    32,    0.05, "Hardware.Cloud.V100.memory.capacity", "GiB", "dp:0"),
    Row("v100_mem_bw",    900,   0.02, "Hardware.Cloud.V100.memory.bandwidth", "GB/s", "dp:0"),
    Row("a100_mem_gb",    80,    0.05, "Hardware.Cloud.A100.memory.capacity", "GiB", "dp:0"),
    Row("a100_mem_bw",    2039,  0.02, "Hardware.Cloud.A100.memory.bandwidth", "GB/s", "dp:0"),
    Row("a100_mem_tbs",   2.04,  0.02, "Hardware.Cloud.A100.memory.bandwidth", "TB/s", "dp:2"),
    Row("h100_mem_gb",    80,    0.05, "Hardware.Cloud.H100.memory.capacity", "GiB", "dp:0"),
    Row("h100_mem_bw",    3350,  0.02, "Hardware.Cloud.H100.memory.bandwidth", "GB/s", "dp:0"),
    Row("h100_mem_tbs",   3.35,  0.02, "Hardware.Cloud.H100.memory.bandwidth", "TB/s", "dp:2"),

    # GPU on-chip memory hierarchy + microarchitecture (MiB / KiB / count)
    Row("l2_cache",       50,    0.05, "Hardware.Cloud.H100.memory.l2_cache", "MiB", "dp:0"),
    Row("h100_l2",        50,    0.05, "Hardware.Cloud.H100.memory.l2_cache", "MiB", "dp:0"),
    Row("register_total", 33,    0.05, _H100_REGISTER_TOTAL, "MiB", "dp:0", "132 SMs x 256 KiB"),
    Row("register_file",  256,   0.02, "Hardware.Cloud.H100.memory.register_file_per_sm", "KiB", "dp:0"),
    Row("reg_per_sm",     256,   0.02, "Hardware.Cloud.H100.memory.register_file_per_sm", "KiB", "dp:0"),
    Row("shared_mem",     228,   0.02, "Hardware.Cloud.H100.memory.shared_memory_per_sm", "KiB", "dp:0"),
    Row("shared_per_sm",  228,   0.02, "Hardware.Cloud.H100.memory.shared_memory_per_sm", "KiB", "dp:0"),
    Row("sm_count",       132,   0.02, "Hardware.Cloud.H100.compute.sm_count", "", "dp:0"),

    # On-chip / off-chip latency + access energy (ns / pJ) — Hardware.Tech / core/units.py
    Row("hbm_latency",    272.82, 0.05, "Hardware.Tech.Memory.HopperGlobalMemory.latency", "ns", "dp:2"),
    Row("dram_latency",   100,   0.05, "Hardware.Tech.Memory.HostDram_Latency2009.latency", "ns", "dp:0"),
    Row("hbm_energy",     640,   0.05, "Hardware.Tech.Memory.DRAM.energy_per_access", "pJ", "dp:0"),
    Row("hbm_access",     640,   0.05, "Hardware.Tech.Memory.DRAM.energy_per_access", "pJ", "dp:0"),
    Row("h200_mem_gb",    141,   0.05, "Hardware.Cloud.H200.memory.capacity", "GiB", "dp:0"),
    Row("h200_mem_tbs",   4.8,   0.02, "Hardware.Cloud.H200.memory.bandwidth", "TB/s", "dp:1"),
    Row("b200_mem_gb",    180,   0.05, "Hardware.Cloud.B200.memory.capacity", "GiB", "dp:0"),
    Row("b200_mem_tbs",   8,     0.05, "Hardware.Cloud.B200.memory.bandwidth", "TB/s", "dp:0"),

    # GPU power (W)
    Row("v100_tdp",       300,   0.05, "Hardware.Cloud.V100.tdp", "W", "dp:0"),
    Row("a100_tdp",       400,   0.05, "Hardware.Cloud.A100.tdp", "W", "dp:0"),
    Row("h100_tdp",       700,   0.05, "Hardware.Cloud.H100.tdp", "W", "dp:0"),
    Row("h200_tdp",       700,   0.05, "Hardware.Cloud.H200.tdp", "W", "dp:0"),
    Row("b200_tdp",       1000,  0.05, "Hardware.Cloud.B200.tdp", "W", "dp:0"),

    # Model parameters (count)
    Row("gpt3_params_b",  175,   0.02, "Models.Language.GPT3.parameters", "Gparam", "dp:0"),
    Row("gpt3_params_billion", 175, 0.02, "Models.Language.GPT3.parameters", "Gparam", "dp:0"),
    Row("llama2_70b_params_b", 70, 0.02, "Models.Language.Llama2_70B.parameters", "Gparam", "dp:0"),
    Row("llama2_70b_layers",   80, 0.05, "Models.Language.Llama2_70B.layers", "", "dp:0"),
    Row("llama2_70b_hidden",   8192, 0.02, "Models.Language.Llama2_70B.hidden_dim", "", "dp:0"),
    Row("llama2_70b_heads",    64, 0.05, "Models.Language.Llama2_70B.heads", "", "dp:0"),
    Row("llama2_70b_kv_heads", 8,  0.05, "Models.Language.Llama2_70B.kv_heads", "", "dp:0"),
    Row("gpt2_params_m",       1500, 0.05, "Models.Language.GPT2.parameters", "Mparam", "dp:0"),
    # GPT-2 Small (2026-06-10 audit add — Radford 2019; guarded in
    # mlsysim/tests/registry/test_physics_bounds.py::test_transformer_curated_specs)
    Row("gpt2_small_params_m", 124, 0.02, "Models.Language.GPT2_Small.parameters", "Mparam", "dp:0"),
    Row("gpt2_small_params",   124000000, 0.001, "Models.Language.GPT2_Small.parameters", "param", "dp:0"),
    Row("gpt2_small_layers",   12,  0.001, "Models.Language.GPT2_Small.layers", "", "dp:0"),
    Row("gpt2_small_hidden",   768, 0.001, "Models.Language.GPT2_Small.hidden_dim", "", "dp:0"),
    Row("gpt2_small_heads",    12,  0.001, "Models.Language.GPT2_Small.heads", "", "dp:0"),
    Row("mobilenetv2_alpha10_params", 3504872, 0.001, "Models.Vision.MobileNetV2.parameters", "param", "dp:0"),
    Row("mobilenetv2_alpha05_total_params", 1968680, 0.001,
        "Models.Vision.MobileNetV2_Alpha0_5.parameters", "param", "dp:0"),
    Row("mobilenetv2_alpha05_feature_params", 687680, 0.001,
        "Models.Vision.MobileNetV2_Alpha0_5FeatureExtractor.parameters", "param", "dp:0"),

    # Case-study reference anchors
    Row("accel_only_accuracy", 0.57, 0.001, "ReferenceStats.OuraSleepStudy.AccelOnlyAccuracy", "", "dp:2"),
    Row("enhanced_accuracy",   0.79, 0.001, "ReferenceStats.OuraSleepStudy.EnhancedAccuracy", "", "dp:2"),
    Row("scorer_agreement_low", 0.82, 0.001, "ReferenceStats.OuraSleepStudy.PsgScorerAgreementLow", "", "dp:2"),
    Row("scorer_agreement_high", 0.83, 0.001, "ReferenceStats.OuraSleepStudy.PsgScorerAgreementHigh", "", "dp:2"),

    # GPT-3 training (energy + ops)
    Row("gpt3_train_energy_mwh", 1287, 0.05, "Models.Language.GPT3.training_energy_mwh", "MWh", "dp:0"),
    Row("gpt3_train_ops",       3.14e23, 0.05, "Models.Language.GPT3.training_ops", "flop", "sf:3"),

    # GPT-2 training anchors (2026-06-07: moved out of training.qmd literals)
    Row("gpt2_total_flops",     1.5e21, 0.05, "Models.Language.GPT2.training_ops", "flop", "sf:2"),
    Row("gpt2_fwd_flops",       3.0e9,  0.02, "Models.Language.GPT2.inference_flops", "flop", "sf:2"),
    Row("gpt2_cost_2019",       50000,  0.05, "ReferenceStats.TrainingCostAnchors.Gpt2Cost2019", "USD", "dp:0"),
    Row("gpt4_cost_est",        100e6,  0.05, "ReferenceStats.TrainingCostAnchors.Gpt4CostEstimate", "USD", "sf:3"),

    # Interconnect bandwidth (GB/s)
    Row("pcie_gen4_gb",   32,    0.05, "Hardware.Cloud.A100.interconnect.bandwidth", "GB/s", "dp:0", "x16"),
    Row("pcie_gen5_gb",   64,    0.05, "Hardware.Cloud.H100.interconnect.bandwidth", "GB/s", "dp:0", "x16"),
    Row("nvlink_h100",    900,   0.02, "Hardware.Cloud.H100.nvlink.bandwidth", "GB/s", "dp:0",
        "BIDIRECTIONAL total; per-direction is 450"),
    Row("nvlink_a100",    600,   0.02, "Hardware.Cloud.A100.nvlink.bandwidth", "GB/s", "dp:0",
        "BIDIRECTIONAL total; per-direction is 300"),
    # 2026-06-10 direction-convention fix: per-direction NVLink rates are the
    # beta for one-way collective math (bandwidth_per_direction accessor).
    Row("nvlink_per_dir_h100", 450, 0.02, "Hardware.Cloud.H100.nvlink.bandwidth_per_direction", "GB/s", "dp:0"),
    Row("nvlink_per_dir_a100", 300, 0.02, "Hardware.Cloud.A100.nvlink.bandwidth_per_direction", "GB/s", "dp:0"),
    Row("intra_node_bw",  450,   0.02, "Systems.Nodes.DGX_H100.intra_node_bw", "GB/s", "dp:0",
        "per-direction since 2026-06-10"),

    # 2026-06-10 overnight audit — every entry below is a class of literal the
    # audit actually caught in a chapter, contradicting (or shadowing) the
    # registry. They stay here so the pattern cannot quietly return.
    Row("nvme_latency_us", 100,  0.05, "Hardware.Tech.Storage.NvmeGen4.latency", "us", "dp:0",
        "'~10 µs' device claims are Optane-class, not NVMe canon"),
    Row("nvme_bw_gb",     7,     0.05, "Hardware.Tech.Storage.NvmeGen4.bandwidth", "GB/s", "dp:0"),
    Row("optics_w",       10,    0.05, "Systems.SwitchFabric.OpticsPluggable400G", "W", "dp:0",
        "per module; a link has two"),
    Row("optic_power",    10,    0.05, "Systems.SwitchFabric.OpticsPluggable400G", "W", "dp:0"),
    Row("gpu_mttf",       50000, 0.02, "Systems.Reliability.Gpu.mttf_hours", "", "dp:0",
        "hours as a plain number; a 100,000 h figure was a competing constant"),
    Row("mtbf_component", 50000, 0.02, "Systems.Reliability.Gpu.mttf_hours", "", "dp:0",
        "hours as a plain number"),
    Row("gddr6x",         760,   0.02, "Hardware.Tech.Memory.GDDR6X.bandwidth", "GB/s", "dp:0",
        "'500-700' ranges contradicted canon"),
    Row("tpu_v5p_bw",     2760,  0.02, "Hardware.Cloud.TPUv5p.memory.bandwidth", "GB/s", "dp:0",
        "chapter had 2,765"),
    Row("tpu_v5p_vmem_mib", 128, 0.02, "Hardware.Cloud.TPUv5p.memory.sram_capacity", "MiB", "dp:0",
        "per chip"),
    Row("ds_cnn_params",  200000, 0.02, "Models.Tiny.DS_CNN.parameters", "param", "dp:0",
        "'500 KB model' matched no precision"),
    Row("gpt4_params_t",  1.76,  0.05, "Models.Language.GPT4.parameters", "Tparam", "dp:2",
        "'hundreds of billions' understated it"),
    Row("lenet_1_params", 10000, 0.02, "Models.Vision.LeNet1.parameters", "param", "dp:0",
        "'~9.8K' was a chapter-local competing value"),
    Row("h100_gpu_price", 30000, 0.05, "Infrastructure.Pricing.Capital.H100GpuPurchaseUsd.rate", "USD", "dp:0",
        "'3 GPUs from $282K' implied ~$94K"),
]

# Python LEGO cells are fenced ```{python} ... ```
CELL_OPEN_RE = re.compile(r"^```\s*\{python\b[^}]*\}\s*$")
CELL_CLOSE_RE = re.compile(r"^```\s*$")

# Match `var = LITERAL` where LITERAL is a number (possibly with _N or scientific)
ASSIGN_RE = re.compile(
    r"^\s*([a-zA-Z_][a-zA-Z0-9_]*)\s*=\s*([0-9][0-9_]*(?:\.[0-9_]+)?(?:[eE][+\-]?[0-9]+)?)\b"
)

def python_cells(qmd_text: str):
    """Yield (start_line, line) for each line inside a {python} fence."""
    in_cell = False
    for i, line in enumerate(qmd_text.splitlines(), start=1):
        if not in_cell and CELL_OPEN_RE.match(line):
            in_cell = True
            continue
        if in_cell and CELL_CLOSE_RE.match(line):
            in_cell = False
            continue
        if in_cell:
            yield i, line

def parse_literal(s: str) -> float | None:
    """Parse a numeric literal, ignoring `_` separators; return None if it is not a number."""
    try:
        return float(s.replace("_", ""))
    except ValueError:
        return None

def matches_canonical(var_name: str, value: float):
    """Return list of canonical matches for this (var, value) pair."""
    matches = []
    lower = var_name.lower()
    for row in CANONICAL:
        if row.fragment not in lower:
            continue
        # Magnitude tolerance check
        if row.value == 0:
            continue
        rel_error = abs(value - row.value) / row.value
        if rel_error <= row.tol:
            matches.append((row.fragment, row.value, row.path))
    return matches

def audit_file(path: Path) -> list:
    """Return drift findings for numeric literal assignments in one QMD's Python cells.

    Each finding is `(path, lineno, line, var, value, canonical_matches)`.
    Comment lines and assignments whose value is not a plain number are
    skipped.
    """
    text =path.read_text(encoding="utf-8", errors="ignore")
    findings = []
    for lineno, line in python_cells(text):
        # Skip comments (a bare assignment in a comment shouldn't fire)
        if line.lstrip().startswith("#"):
            continue
        m = ASSIGN_RE.match(line)
        if not m:
            continue
        var, lit = m.group(1), m.group(2)
        val = parse_literal(lit)
        if val is None:
            continue
        canon = matches_canonical(var, val)
        if canon:
            findings.append((path, lineno, line.rstrip(), var, val, canon))
    return findings

# 2026-12-17 (SSOT audit L1-14/15): two CANONICAL rows stored B200 sparse rates
# under dense registry paths and nothing noticed, because the table was never
# compared with the registry. --verify-table evaluates each row's expression.
# 2026-12-18 (Codex final audit finding 17): the check used to accept a match
# in any of 18 units at any of five powers of 1,000 and skipped rows it could
# not resolve, so 33 -> 999 MiB registers, 3.35 -> 3,350 TB/s and 80 GiB ->
# 85.9 all passed. Each row now names one expression, unit and rounding rule,
# and an unresolved row fails.


def _rounding_half_width(value: float, rounding: str) -> float:
    """Half a unit in the last place that ``rounding`` keeps for ``value``."""
    kind, _, digits = rounding.partition(":")
    n = int(digits)
    if kind == "dp":
        return 0.5 * 10.0 ** -n
    if kind == "sf" and value != 0:
        return 0.5 * 10.0 ** (math.floor(math.log10(abs(value))) - n + 1)
    raise ValueError(f"rounding {rounding!r} must be 'dp:N' or 'sf:N' with a nonzero value")


def _round_by_rule(value: float, rounding: str) -> float:
    """Round ``value`` as a ``dp:N`` or ``sf:N`` rule would display it."""
    kind, _, digits = rounding.partition(":")
    n = int(digits)
    return round(value, n) if kind == "dp" else float(f"{value:.{n}g}")


def _on_rounding_grid(value: float, rounding: str) -> bool:
    """True when ``value`` is a number ``rounding`` could have produced.

    80.49 cannot be a ``dp:0`` rounding of anything, so it is rejected before
    its distance from the registry is measured (2026-12-18, Codex re-audit N3).
    """
    kind, _, digits = rounding.partition(":")
    n = int(digits)
    grid = round(value, n) if kind == "dp" else float(f"{value:.{n}g}")
    return math.isclose(value, grid, rel_tol=1e-12, abs_tol=1e-12)


def resolve_row(row: Row, ns: dict) -> float:
    """Evaluate a row's expression and return its magnitude in the row's unit.

    Raises ValueError when the expression fails, when a unit is named but the
    result carries none (or the wrong dimension), or when ``unit`` is empty but
    the result carries units.
    """
    try:
        value = eval(row.expr, ns)  # registry expression, repo-authored
    except Exception as err:
        raise ValueError(f"expression failed: {type(err).__name__}: {err}") from None
    has_units = hasattr(value, "m_as")
    if row.unit:
        if not has_units:
            raise ValueError(f"expected a quantity in {row.unit}, got {type(value).__name__} {value!r}")
        try:
            return float(value.m_as(row.unit))
        except Exception as err:
            raise ValueError(f"cannot express {value} in {row.unit}: {err}") from None
    if has_units or isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"expected a plain number, got {type(value).__name__} {value!r}")
    return float(value)


def verify_table() -> int:
    """Compare every CANONICAL row with the live registry; return mismatched plus unresolved rows."""
    import mlsysim  # noqa: F401  (registries resolve against this namespace)
    ns = {name: getattr(mlsysim, name) for name in dir(mlsysim) if not name.startswith("_")}
    bad = unresolved = 0
    for row in CANONICAL:
        try:
            magnitude = resolve_row(row, ns)
            # NaN compares false with everything, so it would pass the distance
            # test; reject nonfinite values on both sides (Codex re-audit N3).
            if not (math.isfinite(magnitude) and math.isfinite(row.value)):
                raise ValueError(f"nonfinite value: table {row.value}, registry {magnitude}")
            if not _on_rounding_grid(row.value, row.rounding):
                raise ValueError(f"table value {row.value} is not a {row.rounding} rounding")
        except ValueError as err:
            unresolved += 1
            print(f"✗ {row.fragment}: unresolved ({row.expr}): {err}")
            continue
        # Round the registry value by the row's rule and compare: the grid is
        # set by the registry magnitude, so 0.996e8 at sf:3 is 9.96e7, not
        # 1.00e8 (2026-12-18, Codex second re-audit F5). An exact tie, such as
        # 494.5 -> 494 or 495, accepts either neighbor.
        expected = _round_by_rule(magnitude, row.rounding)
        tie = magnitude != 0 and math.isclose(
            abs(magnitude - row.value), _rounding_half_width(magnitude, row.rounding), rel_tol=1e-9
        )
        if not (math.isclose(row.value, expected, rel_tol=1e-12, abs_tol=1e-12) or tie):
            bad += 1
            print(f"✗ {row.fragment}: table {row.value} {row.unit}, registry {row.expr} = "
                  f"{magnitude:.6g} {row.unit} (rounding {row.rounding})")
    print(f"verify-table: {len(CANONICAL)} rows, {bad} mismatched, {unresolved} unresolved")
    return bad + unresolved


def main():
    """Audit every `*.qmd` under `books/` and print drift candidates grouped by file.

    Must be run from the repo root; exits with status 2 if `books/` is not
    found. Returns 0 when nothing matches, 1 when drift candidates exist.
    """
    if "--verify-table" in sys.argv:
        return 1 if verify_table() else 0
    root = Path("books")
    if not root.exists():
        print(f"ERROR: run from MLSysBook root (expected {root})", file=sys.stderr)
        sys.exit(2)
    qmds = sorted(root.rglob("*.qmd"))
    all_findings = []
    for q in qmds:
        all_findings.extend(audit_file(q))
    if not all_findings:
        print("✓ no hand-coded canonical-constant drift detected")
        return 0
    # Group by file
    print(f"Found {len(all_findings)} potential drift sites:\n")
    last_file = None
    for path, lineno, line, var, val, canon in all_findings:
        if path != last_file:
            print(f"\n📄 {path}")
            last_file = path
        canon_str = ", ".join(f"{p}" for _, _, p in canon)
        print(f"  L{lineno}: {var} = {val}")
        print(f"           → matches mlsysim.{canon_str}")
        print(f"           {line.strip()}")
    print(f"\nTotal: {len(all_findings)} drift candidates")
    return 1

if __name__ == "__main__":
    sys.exit(main())
