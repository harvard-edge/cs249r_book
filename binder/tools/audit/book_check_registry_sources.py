#!/usr/bin/env python3
"""Scan chapter QMD LEGO cells for banned legacy registry/constant patterns."""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
CONTENTS = REPO_ROOT  / "books"

CELL_START = re.compile(r"^```\{python\}")
CELL_END = re.compile(r"^```\s*$")

ALIAS_BANNED = re.compile(
    r"Systems\.Tiers\b|"
    r"\bHardware\.(H100|A100|V100|B200|ESP32|Jetson|iPhone)\b|"
    r"\bInfra\.|"
    r"\bdefaults\.|"
    r"\bGPUS_PER_HOST\b(?!_)|"
    r"\bALLREDUCE_FACTOR\b(?!_)"
)

# Re-exporting registry scalars under legacy flat names (use registry paths inline).
REGISTRY_REEXPORT = re.compile(
    r"^[A-Z][A-Z0-9_]+ = (Systems|Infrastructure|Literature|Ops|calibration)\.",
    re.M,
)

FROM_CONSTANTS = re.compile(r"^\s*from\s+mlsysim\.core\.constants\s+import\s+(.+)$", re.M)

# Assignment targets in class bodies or module scope (including *_str / *_val_str).
ASSIGN_TARGET = re.compile(
    r"^\s*(?:class\s+\w+.*)?"
    r"([A-Za-z_][A-Za-z0-9_]*(?:_str|_val_str|_unit_str)?)\s*="
    r"(?!=)",
    re.M,
)

CONSTANTS_SPEC_ACCESS = re.compile(r"\bconstants\.([A-Za-z_][A-Za-z0-9_]*)")

# Legacy flat symbols that must not be imported by name from constants anymore.
LEGACY_IMPORT_NAMES = frozenset(
    {
        sym
        for sym in (
            "H100_FLOPS_FP16_TENSOR",
            "H100_MEM_BW",
            "H100_MEM_CAPACITY",
            "H100_TDP",
            "A100_FLOPS_FP16_TENSOR",
            "A100_TDP",
            "NVLINK_H100_BW",
            "NVLINK_A100_BW",
            "INFINIBAND_NDR_BW",
            "GPT3_PARAMS",
            "GPT3_TRAINING_TOKENS",
            "GPU_MTTF_HOURS",
            "CLUSTER_LARGE_GPUS",
            "IMAGENET_IMAGES",
            "RESNET50_FLOPs",
            "CLOUD_LATENCY_RANGE_MS",
            "CLOUD_MEM_GIB",
            "EDGE_LATENCY_RANGE_MS",
            "MOBILE_LATENCY_RANGE_MS",
            "TINY_LATENCY_RANGE_MS",
            "MOBILE_RAM_RANGE_GB",
            "MOBILE_STORAGE_RANGE",
            "MOBILE_TDP_RANGE_W",
            "SMARTPHONE_RAM_GB",
            "MCU_RAM_KIB",
            "MOBILE_MEM_GIB",
            "TINY_MEM_KIB",
            "MOBILE_TDP_W",
        )
    }
)

# Mirror mlsysim/tests/registry/test_constants_allowlist.py — names belong in registries.
FORBIDDEN_NAME_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"^(H100|A100|V100|B200|H200|MI300X|T4|TPU|JETSON|ESP32|DGX)_"),
    re.compile(r"^NVLINK_"),
    re.compile(r"^PCIE_GEN\d"),
    re.compile(r"^INFINIBAND_"),
    re.compile(r"^(H100|A100|V100|B200|H200|MI300X|T4|TPU).*(FLOPS|TOPS)"),
    re.compile(r"^(RESNET|BERT|MOBILENET|ALEXNET|YOLO|DLRM|GPT|LLAMA|STABLE_DIFFUSION).*(FLOPS|PARAMS|PARAM)"),
    re.compile(r"^GPT\d"),
    re.compile(r"^LLAMA"),
    re.compile(r"^IMAGENET"),
    re.compile(r"^MNIST"),
    re.compile(r"^CIFAR"),
    re.compile(r"^GPU_MTTF"),
    re.compile(r"^CLUSTER_"),
    re.compile(r"^GPUS_PER_HOST"),
    re.compile(r"^ALLREDUCE_FACTOR"),
    re.compile(r"^PUE_"),
    re.compile(r"^WUE_"),
    re.compile(r"^RACK_POWER_"),
    re.compile(r"^CARBON_"),
    re.compile(r"^OVERHEAD_"),
    re.compile(r"^MFU_"),
    re.compile(r"^SCALING_EFF_"),
    re.compile(r"^NIC_MTTF"),
    re.compile(r"^PSU_MTTF"),
    re.compile(r"^PCIE_SWITCH_MTTF"),
    re.compile(r"^CABLE_MTTF"),
    re.compile(r"^TOR_SWITCH_MTTF"),
    re.compile(r"^NODE_MTTF"),
    re.compile(r"^CLOUD_(EGRESS|ELECTRICITY|GPU_)"),
    re.compile(r"^FLEET_"),
    re.compile(r"^STORAGE_COST"),
    re.compile(r"^LABELING_COST"),
    re.compile(r"^TPU_POD_"),
)

# Physics-only symbols allowed via constants.* in LEGO cells.
CONSTANTS_PHYSICS_ALLOWLIST = frozenset(
    {
        "THOUSAND", "MILLION", "BILLION", "TRILLION",
        "HOURS_PER_DAY", "DAYS_PER_YEAR", "HOURS_PER_YEAR", "SECONDS_PER_HOUR",
        "BYTES_FP16", "BYTES_FP32", "BYTES_FP8", "BYTES_ADAM_STATE", "BYTES_FP32",
        "GB", "GiB", "TB", "MB", "KB", "KiB", "byte", "second", "watt", "USD",
        "TFLOPs", "PFLOPs", "Gbps", "Gparam", "Bparam", "param", "count",
        "ureg", "kilowatt",
    }
)

# Hardcoded grid/carbon literals that should use Infrastructure.Grids.*
HARDCODED_GRID = re.compile(
    r"(?:grid_ci|carbon_intensity|carbon_kg_per_kwh)\w*\s*=\s*(?:0\.429|0\.4|400\.0|0\.02)\b",
    re.I,
)

# Canonical dataset sizes belong in Datasets.*, not inline literals.
HARDCODED_DATASET = re.compile(
    r"\b(?:mnist_train_examples|training_examples)\s*=\s*60_000\b|"
    r"\bcifar10_full_labels\s*=\s*50_?000\b|"
    r"\bcifar10_num_classes\s*=\s*10\b|"
    r"\b(?:imagenet|mnist|cifar).*(?:size|examples|labels)\s*=\s*(?:1_?281_?167|1281167|50_?000|60_?000)\b",
    re.I,
)

# Hardcoded hardware-spec literals that belong in Hardware.Cloud.* (the registry
# is the single source of truth). Each entry is a name+value pair caught in a real
# drift incident; banning it keeps the rendered prose pinned to the registry so a
# spec update propagates instead of silently diverging. Add a new alternation here
# whenever a hardcoded hardware spec is found in a LEGO cell.
#   2026-05-29 (no-constant-specs reconciliation): H100 L2 / register file /
#   shared memory / SM count / HBM access latency + energy.
HARDCODED_HARDWARE = re.compile(
    r"\bl2_cache(?:_mb)?\s*=\s*50\b|"
    r"\bregister_total_mb\s*=\s*33\b|"
    r"\bsm_count\s*=\s*132\b|"
    r"\b(?:reg(?:ister)?_(?:file_)?per_sm)(?:_kib|_kb)?\s*=\s*256\b|"
    r"\b(?:shared_mem(?:ory)?)(?:_per_sm)?(?:_kib|_kb)?\s*=\s*228\b|"
    r"\bhbm_latency(?:_ns)?\s*=\s*300\b|"
    r"\bhbm_(?:access_)?energy(?:_pj)?\s*=\s*640\b",
    re.I,
)

# Hardcoded literature/infrastructure scalars that belong in registries.
#   2026-06-03 (Oura/MobileNetV2 source-of-truth audit): Oura case-study
#   accuracy anchors belong in ReferenceStats.OuraSleepStudy; MobileNetV2 alpha
#   profile parameter counts belong in Models.Vision.*.
#   2026-06-07 (LEGO verify hardening audit): GPT-2/GPT-4 training anchors were
#   chapter-local literals in training.qmd; they now live in
#   Models.Language.GPT2 (training_ops, inference_flops, layers) and
#   ReferenceStats.TrainingCostAnchors (Gpt2Cost2019, Gpt4CostEstimate).
#   2026-06-10 (audit campaign): GPT-2 Small specs live in
#   Models.Language.GPT2_Small (parameters/layers/hidden_dim/heads); the registry
#   value itself is guarded in test_physics_bounds.py::test_transformer_*.
HARDCODED_REGISTRY = re.compile(
    r"\bgpt2_small_params\s*=\s*124_?000_?000\b|"
    r"\bgpt2_small_hidden(?:_dim)?\s*=\s*768\b|"
    r"\bgpt2_small_heads\s*=\s*12\b|"
    r"\bgpt2_small_layers\s*=\s*12\b|"
    r"\b(?:scaling_factor|cf_scaling_factor|training_flops_per_token_param)\s*=\s*6\b|"
    r"\bgpt2_total_flops\s*=\s*1e\d+\b|"
    r"\bgpt2_fwd_flops\s*=\s*3e9\b|"
    r"\bgpt2_cost_2019\s*=\s*50_?000\b|"
    r"\bgpt4_cost_est\s*=\s*100\s*\*\s*MILLION|"
    r"\bckpt_layers\s*=\s*48\b|"
    r"\b(?:psi_threshold)\s*=\s*0\.2\b|"
    r"\b(?:pue)\s*=\s*1\.2\b|"
    r"\b(?:mfu|case2_mfu)\s*=\s*0\.45\b|"
    r"\b(?:utilization)\s*=\s*0\.50\b(?!\d)|"
    r"\bcloud_(?:gpu_hour_usd|h100_hourly)\s*=\s*4\.0|"
    r"\belectricity_rate\s*=\s*0\.07|"
    r"\b(?:params|cf_params|gpt3_params)\s*=\s*\d+\s*\*\s*BILLION|"
    r"\bparams_b\s*=\s*(?:7|70|8)\b|"
    r"\bn_tokens\s*=\s*300\s*\*\s*BILLION|"
    r"\btokens\s*=\s*300e9\b|"
    r"\b(?:node_price_usd|dgx_h100_price)\s*=\s*350_?000\b|"
    r"\b(?:rental_rate)\s*=\s*3\b|"
    r"\bpurchase_price\s*=\s*30_?000\b|"
    r"\b(?:num_gpus|n_gpus|cf_num_gpus|cluster_gpus|n_total_gpus|full_retrain_gpus|fleet|debug_cluster|gpus)\s*=\s*(?:1000|1_000|1024|10_000|10000)\b|"
    r"\b(?:nodes|ckpt_node_count)\s*=\s*1024\b|"
    r"\bgpu_cost_per_hour\s*=\s*3\b|"
    r"\bn_gpus\s*=\s*8192\b|"
    r"\bmoe_(?:total|active)_params_b\s*=\s*(?:671|37)\b|"
    r"\bsmartphone_ram_gb\s*=\s*8\b|"
    r"\bmobilenetv2_alpha10_params\s*=\s*3_?504_?872\b|"
    r"\bmobilenetv2_alpha05_total_params\s*=\s*1_?968_?680\b|"
    r"\bmobilenetv2_alpha05_feature_params\s*=\s*687_?680\b|"
    r"\baccel_only_accuracy\s*=\s*0\.57\b|"
    r"\benhanced_accuracy\s*=\s*0\.79\b|"
    r"\bscorer_agreement_low\s*=\s*0\.82\b|"
    r"\bscorer_agreement_high\s*=\s*0\.83\b",
    re.I,
)


def _parse_imported_names(import_clause: str) -> set[str]:
    """Return the names in a ``from ... import`` clause, dropping ``as`` aliases and ``*``."""
    names: set[str] = set()
    for part in import_clause.split(","):
        part = part.strip()
        if not part or part == "*":
            continue
        if " as " in part:
            part = part.split(" as ", 1)[0].strip()
        names.add(part)
    return names


def _strip_export_suffix(name: str) -> str:
    """Remove one trailing ``_val_str``, ``_unit_str``, or ``_str`` suffix from a name."""
    for suffix in ("_val_str", "_unit_str", "_str"):
        if name.endswith(suffix):
            return name[: -len(suffix)]
    return name


def _is_legacy_export_name(name: str) -> bool:
    """Return True if the name, minus any export suffix, is a legacy constant or matches a forbidden pattern."""
    base = _strip_export_suffix(name)
    if base in LEGACY_IMPORT_NAMES:
        return True
    return any(p.search(base) for p in FORBIDDEN_NAME_PATTERNS)


def python_cells(path: Path) -> list[str]:
    """Return the source of every ``{python}`` cell in the file, in order.

    An unterminated cell runs to end of file.
    """
    lines = path.read_text(encoding="utf-8").splitlines()
    blocks: list[str] = []
    i = 0
    while i < len(lines):
        if CELL_START.match(lines[i]):
            j = i + 1
            while j < len(lines) and not CELL_END.match(lines[j]):
                j += 1
            blocks.append("\n".join(lines[i + 1 : j]))
            i = j + 1
        else:
            i += 1
    return blocks


def check_file(path: Path) -> list[str]:
    """Return violation messages for one QMD file, each prefixed with its 1-based cell number.

    Every Python cell is checked, not only LEGO cells. Flags banned legacy
    aliases, registry scalars re-exported under flat uppercase names, legacy
    symbols imported from ``mlsysim.core.constants`` (star imports skipped),
    assignments to legacy export names, ``constants.<SYM>`` access to
    non-physics legacy symbols, and hardcoded hardware, grid carbon, dataset,
    and registry literals. The alias, re-export, and hardcoded-literal checks
    report at most once per cell; the others report each occurrence.
    """
    issues: list[str] = []
    for idx, block in enumerate(python_cells(path), start=1):
        if ALIAS_BANNED.search(block):
            issues.append(f"cell {idx}: banned legacy alias (use registry paths)")
        if REGISTRY_REEXPORT.search(block):
            issues.append(
                f"cell {idx}: registry re-export alias — use Systems.* / Infrastructure.* / Literature.* inline"
            )
        for m in FROM_CONSTANTS.finditer(block):
            imported = _parse_imported_names(m.group(1))
            if "*" in m.group(1):
                continue
            bad = sorted(imported & LEGACY_IMPORT_NAMES)
            if bad:
                issues.append(
                    f"cell {idx}: legacy symbol import from constants: {', '.join(bad)}"
                )
        for m in ASSIGN_TARGET.finditer(block):
            name = m.group(1)
            if name.startswith("_") or name in {"def", "class", "return", "if", "for"}:
                continue
            if _is_legacy_export_name(name):
                issues.append(
                    f"cell {idx}: legacy export name {name!r} — use descriptive registry-backed name"
                )
        for m in CONSTANTS_SPEC_ACCESS.finditer(block):
            sym = m.group(1)
            if sym not in CONSTANTS_PHYSICS_ALLOWLIST and (
                sym in LEGACY_IMPORT_NAMES or any(p.search(sym) for p in FORBIDDEN_NAME_PATTERNS)
            ):
                issues.append(
                    f"cell {idx}: forbidden constants.{sym} — use registry path"
                )
        if HARDCODED_HARDWARE.search(block):
            issues.append(
                f"cell {idx}: hardcoded hardware spec literal — use Hardware.Cloud.* "
                f"(registry is the single source of truth; keeps prose pinned to it)"
            )
        if HARDCODED_GRID.search(block):
            issues.append(
                f"cell {idx}: hardcoded grid carbon intensity — use Infrastructure.Grids.*"
            )
        if HARDCODED_DATASET.search(block):
            issues.append(
                f"cell {idx}: hardcoded dataset size — use Datasets.ImageNet/CIFAR10/MNIST.*"
            )
        if HARDCODED_REGISTRY.search(block):
            issues.append(
                f"cell {idx}: hardcoded registry scalar — use Literature.* / Infrastructure.* / Monitoring.*"
            )
    return issues


def main() -> int:
    """Command-line entry point.

    Scans the given QMD files or directories (all of ``books/`` by default),
    prints violations grouped by file, and returns 1 if any file has
    violations, otherwise 0.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "paths",
        nargs="*",
        type=Path,
        help="QMD files (default: all chapter contents)",
    )
    args = parser.parse_args()
    paths: list[Path] = []
    if args.paths:
        for path in args.paths:
            p = path if path.is_absolute() else REPO_ROOT / path
            if p.is_dir():
                paths.extend(sorted(p.rglob("*.qmd")))
            elif p.suffix == ".qmd":
                paths.append(p)
    else:
        paths = sorted(CONTENTS.rglob("*.qmd"))
    failures = 0
    checked = 0
    for path in paths:
        p = path if path.is_absolute() else REPO_ROOT / path
        if not p.exists() or p.suffix != ".qmd":
            continue
        checked += 1
        issues = check_file(p)
        if issues:
            failures += 1
            print(f"\n{p.relative_to(REPO_ROOT)}")
            for issue in issues:
                print(f"  {issue}")
    if failures:
        print(f"\n{failures} file(s) with registry source violations")
        return 1
    print(f"OK registry sources ({checked} QMD files checked)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
