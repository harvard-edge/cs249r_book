#!/usr/bin/env python3
"""
audit_mlsysim_drift.py — find hand-coded values in chapter QMDs that should
come from mlsysim's canonical constants.

Approach:
  1. Use the hand-curated CANONICAL table of (name_fragment, numeric_value,
     fractional_tolerance, mlsysim_path) mirroring mlsysim registry values.
  2. Walk every chapter QMD's Python cells. For each numeric literal
     assignment, check if (a) the variable name resembles a canonical name
     fragment AND (b) the literal matches the canonical value (within
     tolerance to allow for unit conversions and rounding).
  3. Report drift.

This is a one-time audit (a recurring lint can be added separately to
audit_math_canonical if drift is significant).
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

# Hand-curated registry of canonical (name fragment, value, tolerance, mlsysim path).
# Tolerance is fractional (0.02 = 2%) to allow for rounding and unit conversions.
# Names are *fragments* — we substring-match against variable identifiers in QMDs.
CANONICAL = [
    # GPU compute (TFLOP/s and TOPS) — registry paths for drift hints
    ("v100_fp16",      125,   0.02, "Hardware.Cloud.V100.compute.peak_flops"),
    ("v100_tflops",    125,   0.02, "Hardware.Cloud.V100.compute.peak_flops"),
    ("v100_fp32",      15.7,  0.05, 'Hardware.Cloud.V100.compute.precision_flops["fp32"]'),
    ("a100_fp16",      312,   0.02, "Hardware.Cloud.A100.compute.peak_flops"),
    ("a100_tflops",    312,   0.02, "Hardware.Cloud.A100.compute.peak_flops"),
    ("a100_tf32",      156,   0.02, 'Hardware.Cloud.A100.compute.precision_flops["tf32"]'),
    ("a100_fp32",      19.5,  0.05, 'Hardware.Cloud.A100.compute.precision_flops["fp32"]'),
    ("a100_int8",      624,   0.02, 'Hardware.Cloud.A100.compute.precision_flops["int8"]'),
    ("a100_sparse",    624,   0.02, 'Hardware.Cloud.A100.compute.precision_flops["fp16_sparse"]'),
    ("h100_fp16",      989,   0.02, "Hardware.Cloud.H100.compute.peak_flops"),
    ("h100_tflops",    989,   0.02, "Hardware.Cloud.H100.compute.peak_flops"),
    ("h100_fp8",       1979,  0.02, 'Hardware.Cloud.H100.compute.precision_flops["fp8"]'),
    ("h100_tf32",      494,   0.02, 'Hardware.Cloud.H100.compute.precision_flops["tf32"]'),
    ("h100_int8",      1979,  0.02, 'Hardware.Cloud.H100.compute.precision_flops["int8"]'),
    ("b200_fp16",      2250,  0.02, "Hardware.Cloud.B200.compute.peak_flops"),  # dense; 4500 is the sparse rate
    ("b200_fp8",       4500,  0.02, 'Hardware.Cloud.B200.compute.precision_flops["fp8"]'),  # dense; 9000 is the sparse rate
    ("mi300x_fp16",    1307,  0.02, "Hardware.Cloud.MI300X.compute.peak_flops"),

    # GPU memory (GiB, GB/s, TB/s)
    ("v100_mem_gb",    32,    0.05, "Hardware.Cloud.V100.memory.capacity"),
    ("v100_mem_bw",    900,   0.02, "Hardware.Cloud.V100.memory.bandwidth"),
    ("a100_mem_gb",    80,    0.05, "Hardware.Cloud.A100.memory.capacity"),
    ("a100_mem_bw",    2039,  0.02, "Hardware.Cloud.A100.memory.bandwidth"),
    ("a100_mem_tbs",   2.04,  0.02, "Hardware.Cloud.A100.memory.bandwidth (TB/s)"),
    ("h100_mem_gb",    80,    0.05, "Hardware.Cloud.H100.memory.capacity"),
    ("h100_mem_bw",    3350,  0.02, "Hardware.Cloud.H100.memory.bandwidth (GB/s)"),
    ("h100_mem_tbs",   3.35,  0.02, "Hardware.Cloud.H100.memory.bandwidth (TB/s)"),

    # GPU on-chip memory hierarchy + microarchitecture (MB / KiB / count)
    ("l2_cache",       50,    0.05, "Hardware.Cloud.H100.memory.l2_cache (MB)"),
    ("h100_l2",        50,    0.05, "Hardware.Cloud.H100.memory.l2_cache (MB)"),
    ("register_total", 33,    0.05, "Hardware.Cloud.H100 register file total = sm_count * register_file_per_sm (MiB)"),
    ("register_file",  256,   0.02, "Hardware.Cloud.H100.memory.register_file_per_sm (KiB)"),
    ("reg_per_sm",     256,   0.02, "Hardware.Cloud.H100.memory.register_file_per_sm (KiB)"),
    ("shared_mem",     228,   0.02, "Hardware.Cloud.H100.memory.shared_memory_per_sm (KiB)"),
    ("shared_per_sm",  228,   0.02, "Hardware.Cloud.H100.memory.shared_memory_per_sm (KiB)"),
    ("sm_count",       132,   0.02, "Hardware.Cloud.H100.compute.sm_count"),

    # On-chip / off-chip latency + access energy (ns / pJ) — Hardware.Tech / core/units.py
    ("hbm_latency",    272.82, 0.05, "Hardware.Tech.Memory.HopperGlobalMemory.latency (ns)"),
    ("dram_latency",   100,   0.05, "Hardware.Tech.Memory.HostDram_Latency2009.latency (ns)"),
    ("hbm_energy",     640,   0.05, "Hardware.Tech.Memory.DRAM.energy_per_access (pJ)"),
    ("hbm_access",     640,   0.05, "Hardware.Tech.Memory.DRAM.energy_per_access (pJ)"),
    ("h200_mem_gb",    141,   0.05, "Hardware.Cloud.H200.memory.capacity"),
    ("h200_mem_tbs",   4.8,   0.02, "Hardware.Cloud.H200.memory.bandwidth (TB/s)"),
    ("b200_mem_gb",    180,   0.05, "Hardware.Cloud.B200.memory.capacity"),
    ("b200_mem_tbs",   8,     0.05, "Hardware.Cloud.B200.memory.bandwidth (TB/s)"),

    # GPU power (W)
    ("v100_tdp",       300,   0.05, "Hardware.Cloud.V100.tdp"),
    ("a100_tdp",       400,   0.05, "Hardware.Cloud.A100.tdp"),
    ("h100_tdp",       700,   0.05, "Hardware.Cloud.H100.tdp"),
    ("h200_tdp",       700,   0.05, "Hardware.Cloud.H200.tdp"),
    ("b200_tdp",       1000,  0.05, "Hardware.Cloud.B200.tdp"),

    # Model parameters (count)
    ("gpt3_params_b",  175,   0.02, "Models.Language.GPT3.parameters (in B)"),
    ("gpt3_params_billion", 175, 0.02, "Models.Language.GPT3.parameters (in B)"),
    ("llama2_70b_params_b", 70, 0.02, "Models.Language.Llama2_70B.parameters (in B)"),
    ("llama2_70b_layers",   80, 0.05, "Models.Language.Llama2_70B.layers"),
    ("llama2_70b_hidden",   8192, 0.02, "Models.Language.Llama2_70B.hidden_dim"),
    ("llama2_70b_heads",    64, 0.05, "Models.Language.Llama2_70B.heads"),
    ("llama2_70b_kv_heads", 8,  0.05, "Models.Language.Llama2_70B.kv_heads"),
    ("gpt2_params_m",       1500, 0.05, "Models.Language.GPT2.parameters (in M)"),
    # GPT-2 Small (2026-06-10 audit add — Radford 2019; guarded in
    # mlsysim/tests/registry/test_physics_bounds.py::test_transformer_curated_specs)
    ("gpt2_small_params_m", 124, 0.02, "Models.Language.GPT2_Small.parameters (in M)"),
    ("gpt2_small_params",   124000000, 0.001, "Models.Language.GPT2_Small.parameters"),
    ("gpt2_small_layers",   12,  0.001, "Models.Language.GPT2_Small.layers"),
    ("gpt2_small_hidden",   768, 0.001, "Models.Language.GPT2_Small.hidden_dim"),
    ("gpt2_small_heads",    12,  0.001, "Models.Language.GPT2_Small.heads"),
    ("mobilenetv2_alpha10_params", 3504872, 0.001, "Models.Vision.MobileNetV2.parameters"),
    ("mobilenetv2_alpha05_total_params", 1968680, 0.001, "Models.Vision.MobileNetV2_Alpha0_5.parameters"),
    ("mobilenetv2_alpha05_feature_params", 687680, 0.001, "Models.Vision.MobileNetV2_Alpha0_5FeatureExtractor.parameters"),

    # Case-study reference anchors
    ("accel_only_accuracy", 0.57, 0.001, "ReferenceStats.OuraSleepStudy.AccelOnlyAccuracy"),
    ("enhanced_accuracy",   0.79, 0.001, "ReferenceStats.OuraSleepStudy.EnhancedAccuracy"),
    ("scorer_agreement_low", 0.82, 0.001, "ReferenceStats.OuraSleepStudy.PsgScorerAgreementLow"),
    ("scorer_agreement_high", 0.83, 0.001, "ReferenceStats.OuraSleepStudy.PsgScorerAgreementHigh"),

    # GPT-3 training (energy + ops)
    ("gpt3_train_energy_mwh", 1287, 0.05, "Models.Language.GPT3.training_energy_mwh"),
    ("gpt3_train_ops",       3.14e23, 0.05, "Models.Language.GPT3.training_ops"),

    # GPT-2 training anchors (2026-06-07: moved out of training.qmd literals)
    ("gpt2_total_flops",     1.5e21, 0.05, "Models.Language.GPT2.training_ops"),
    ("gpt2_fwd_flops",       3e9,    0.02, "Models.Language.GPT2.inference_flops"),
    ("gpt2_cost_2019",       50000,  0.05, "ReferenceStats.TrainingCostAnchors.Gpt2Cost2019"),
    ("gpt4_cost_est",        100e6,  0.05, "ReferenceStats.TrainingCostAnchors.Gpt4CostEstimate"),

    # Interconnect bandwidth (GB/s)
    ("pcie_gen4_gb",   32,    0.05, "Hardware.Cloud.A100.interconnect.bandwidth (x16)"),
    ("pcie_gen5_gb",   64,    0.05, "Hardware.Cloud.H100.interconnect.bandwidth (x16)"),
    ("nvlink_h100",    900,   0.02, "Hardware.Cloud.H100.nvlink.bandwidth (BIDIRECTIONAL total; per-direction is 450)"),
    ("nvlink_a100",    600,   0.02, "Hardware.Cloud.A100.nvlink.bandwidth (BIDIRECTIONAL total; per-direction is 300)"),
    # 2026-06-10 direction-convention fix: per-direction NVLink rates are the
    # beta for one-way collective math (bandwidth_per_direction accessor).
    ("nvlink_per_dir_h100", 450, 0.02, "Hardware.Cloud.H100.nvlink.bandwidth_per_direction"),
    ("nvlink_per_dir_a100", 300, 0.02, "Hardware.Cloud.A100.nvlink.bandwidth_per_direction"),
    ("intra_node_bw",  450,   0.02, "Systems.Nodes.DGX_H100.intra_node_bw (per-direction since 2026-06-10)"),

    # 2026-06-10 overnight audit — every entry below is a class of literal the
    # audit actually caught in a chapter, contradicting (or shadowing) the
    # registry. They stay here so the pattern cannot quietly return.
    ("nvme_latency_us", 100,  0.05, "Hardware.Tech.Storage.NvmeGen4.latency (µs; '~10 µs' device claims are Optane-class, not NVMe canon)"),
    ("nvme_bw_gb",     7,     0.05, "Hardware.Tech.Storage.NvmeGen4.bandwidth (GB/s)"),
    ("optics_w",       20,    0.05, "Systems.SwitchFabric.OpticsPluggable400G (W; 10 W is the CPO value)"),
    ("optic_power",    20,    0.05, "Systems.SwitchFabric.OpticsPluggable400G (W)"),
    ("gpu_mttf",       50000, 0.02, "Systems.Reliability.Gpu.mttf_hours (a 100,000 h figure was a competing constant)"),
    ("mtbf_component", 50000, 0.02, "Systems.Reliability.Gpu.mttf_hours"),
    ("gddr6x",         760,   0.02, "Hardware.Tech.Memory.GDDR6X.bandwidth (GB/s; '500-700' ranges contradicted canon)"),
    ("tpu_v5p_bw",     2760,  0.02, "Hardware.Cloud.TPUv5p.memory.bandwidth (GB/s; chapter had 2,765)"),
    ("tpu_v5p_vmem_mib", 128, 0.02, "Hardware.Cloud.TPUv5p.memory.sram_capacity (MiB per chip)"),
    ("ds_cnn_params",  200000, 0.02, "Models.Tiny.DS_CNN.parameters ('500 KB model' matched no precision)"),
    ("gpt4_params_t",  1.76,  0.05, "Models.Language.GPT4.parameters (in T; 'hundreds of billions' understated it)"),
    ("lenet_1_params", 10000, 0.02, "Models.Vision.LeNet1.parameters ('~9.8K' was a chapter-local competing value)"),
    ("h100_gpu_price", 30000, 0.05, "Infrastructure.Pricing.Capital.H100GpuPurchaseUsd ('3 GPUs from $282K' implied ~$94K)"),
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
    for fragment, canon_value, tol, path in CANONICAL:
        if fragment not in lower:
            continue
        # Magnitude tolerance check
        if canon_value == 0:
            continue
        rel_error = abs(value - canon_value) / canon_value
        if rel_error <= tol:
            matches.append((fragment, canon_value, path))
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
# compared with the registry. --verify-table evaluates each row's leading
# registry path and accepts the row when the value matches in one of the units
# below (rows name units in prose, so the check tries each candidate).
_CANDIDATE_UNITS = ["TFLOPs/s", "PFLOPs/s", "GiB", "GB", "MB", "MiB", "KiB", "GB/s", "TB/s",
                    "W", "ns", "us", "pJ", "flop", "Gflop", "hour", "MWh", "USD"]
_SCALES = [1, 1e-3, 1e-6, 1e-9, 1e-12]
_PATH_RE = re.compile(r"^([A-Za-z_][A-Za-z0-9_.]*(?:\[\"[A-Za-z0-9_]+\"\])?)")


def _magnitudes(value):
    """Return candidate magnitudes of a registry value across plausible display units."""
    if hasattr(value, "magnitude") and hasattr(value, "to"):
        out = []
        for unit in _CANDIDATE_UNITS:
            try:
                out.append(float(value.to(unit).magnitude))
            except Exception:
                continue
        out.append(float(value.magnitude))
    else:
        out = [float(value)]
    return [m * k for m in out for k in _SCALES]


def verify_table() -> int:
    """Compare every CANONICAL row with the live registry; return the number of mismatches."""
    import mlsysim  # noqa: F401  (registries resolve against this namespace)
    ns = {name: getattr(mlsysim, name) for name in dir(mlsysim) if not name.startswith("_")}
    bad = unresolved = 0
    for fragment, canon, tol, path in CANONICAL:
        m = _PATH_RE.match(path)
        try:
            value = eval(m.group(1), ns) if m else None  # registry path expression, repo-authored
            if hasattr(value, "rate"):
                value = value.rate
        except Exception:
            value = None
        if value is None or not (hasattr(value, "magnitude") or isinstance(value, (int, float))):
            unresolved += 1
            continue
        if not any(abs(mag - canon) <= tol * abs(canon) for mag in _magnitudes(value)):
            bad += 1
            print(f"✗ {fragment}: table {canon}, registry {path.split(' ')[0]} = {value}")
    print(f"verify-table: {len(CANONICAL)} rows, {bad} mismatched, {unresolved} not resolvable to a value")
    return bad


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
