"""Cells read numbers from MLSysIM's registry instead of repeating them.

Bad:

    from mlsysim.core.constants import H100_TDP
    H100_TDP = Hardware.Cloud.H100.tdp
    params = 175 * BILLION

Good:

    power = Hardware.Cloud.H100.tdp

A typed number is reported if it has slipped into a chapter before; each pattern below comes
from such a case, so add one when you find another. Registry paths must also exist,
wherever a chapter names them.
"""

from __future__ import annotations

import ast
import re
import sys
from functools import lru_cache
from pathlib import Path
from typing import Iterator, Optional

from binder.cli.core.qmd import iter_fenced_blocks
from binder.topics.check import Check, Finding, Page

_ALIAS = re.compile(
    r"Systems\.Tiers\b|\bHardware\.(?:H100|A100|V100|B200|ESP32|Jetson|iPhone)\b|\bInfra\.|"
    r"\bdefaults\.|\bGPUS_PER_HOST\b|\bALLREDUCE_FACTOR\b"
)
_RENAMED = re.compile(r"[A-Z][A-Z0-9_]+ = (?:Systems|Infrastructure|Literature|Ops|calibration)\.")
_ASSIGNMENT = re.compile(r"\s*([A-Za-z]\w*)\s*=(?!=)")
_CONSTANT = re.compile(r"\bconstants\.(\w+)")
# Names that once were constants. mlsysim/tests/registry/test_constants_allowlist.py has
# the same patterns, except those for ranges and capacities.
_OLD_NAME = re.compile(
    r"(?:H100|A100|V100|B200|H200|MI300X|T4|TPU|JETSON|ESP32|DGX)_|"
    r"(?:H100|A100|V100|B200|H200|MI300X|T4|TPU).*(?:FLOPS|TOPS)|"
    r"(?:RESNET|BERT|MOBILENET|ALEXNET|YOLO|DLRM|GPT|LLAMA|STABLE_DIFFUSION).*(?:FLOPS|PARAM)|"
    r"GPT\d|LLAMA|RESNET50_FLOPs|IMAGENET|MNIST|CIFAR|"
    r"(?:GPU|NIC|PSU|PCIE_SWITCH|CABLE|TOR_SWITCH|NODE)_MTTF|"
    r"NVLINK_|PCIE_GEN\d|INFINIBAND_|CLUSTER_|GPUS_PER_HOST|ALLREDUCE_FACTOR|TPU_POD_|FLEET_|"
    r"PUE_|WUE_|RACK_POWER_|CARBON_|OVERHEAD_|MFU_|SCALING_EFF_|STORAGE_COST|LABELING_COST|"
    r"CLOUD_(?:EGRESS|ELECTRICITY|GPU_)|"
    r"(?:CLOUD|EDGE|MOBILE|TINY)_LATENCY_RANGE_MS|(?:CLOUD|MOBILE)_MEM_GIB|TINY_MEM_KIB|"
    r"MOBILE_(?:RAM_RANGE_GB|STORAGE_RANGE|TDP_RANGE_W|TDP_W)|SMARTPHONE_RAM_GB|MCU_RAM_KIB"
)
# (pattern, what it is, where the value is)
_TYPED = (
    (
        re.compile(
            r"\bl2_cache(?:_mb)?\s*=\s*50\b|\bregister_total_mb\s*=\s*33\b|"
            r"\bsm_count\s*=\s*132\b|\breg(?:ister)?_(?:file_)?per_sm(?:_kib|_kb)?\s*=\s*256\b|"
            r"\bshared_mem(?:ory)?(?:_per_sm)?(?:_kib|_kb)?\s*=\s*228\b|"
            r"\bhbm_latency(?:_ns)?\s*=\s*300\b|"
            r"\bhbm_(?:access_)?energy(?:_pj)?\s*=\s*640\b",
            re.IGNORECASE,
        ),
        "hardware specification",
        "Hardware.Cloud",
    ),
    (
        re.compile(
            r"(?:grid_ci|carbon_intensity|carbon_kg_per_kwh)\w*\s*=\s*"
            r"(?:0\.429|0\.4|400\.0|0\.02)\b",
            re.IGNORECASE,
        ),
        "grid carbon intensity",
        "Infrastructure.Grids",
    ),
    (
        re.compile(
            r"\b(?:mnist_train_examples|training_examples)\s*=\s*60_000\b|"
            r"\bcifar10_full_labels\s*=\s*50_?000\b|\bcifar10_num_classes\s*=\s*10\b|"
            r"\b(?:imagenet|mnist|cifar).*(?:size|examples|labels)\s*=\s*"
            r"(?:1_?281_?167|50_?000|60_?000)\b",
            re.IGNORECASE,
        ),
        "dataset size",
        "Datasets",
    ),
    (
        re.compile(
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
            re.IGNORECASE,
        ),
        "model, cost, or fleet value",
        "Models, Literature, ReferenceStats, or Infrastructure",
    ),
)
# "Hardware.Cloud.H100.tdp.to(watt)" names the registry entry before ".to".
_METHODS = {"format_benchmark_table", "items", "keys", "m", "m_as", "magnitude", "to", "values"}
_SHORTHAND = ("{", "*")  # "Hardware.Cloud.{H100,A100}" in a comment


@lru_cache(maxsize=None)
def _registry_paths() -> re.Pattern[str]:
    """Return a pattern for dotted names that start at one of MLSysIM's registries."""
    folder = str(Path(__file__).resolve().parents[3] / "mlsysim")
    if folder not in sys.path:
        sys.path.insert(0, folder)
    from mlsysim.core.registry import Registry

    import mlsysim

    roots = [
        name
        for name in mlsysim.__all__
        if isinstance(value := getattr(mlsysim, name, None), type)
        and issubclass(value, Registry)
        and value is not Registry
    ]
    return re.compile(rf"\b(?:{'|'.join(sorted(roots))})(?:\.[A-Za-z_]\w*)+")


@lru_cache(maxsize=None)
def _missing(path: str) -> str:
    """Return why a registry path does not resolve, or an empty string."""
    import mlsysim

    found: object = mlsysim
    for part in path.split("."):
        if part in _METHODS:
            break
        try:
            found = getattr(found, part)
        except AttributeError as exc:
            return str(exc)
    return ""


def _problem(line: str) -> Optional[str]:
    """Return what one line of a cell repeats, or None."""
    if _ALIAS.search(line):
        return "banned legacy alias; use the full registry path"
    if _RENAMED.match(line):
        return "registry value under a constant's name; use the registry path where it is needed"
    if (name := _ASSIGNMENT.match(line)) and _OLD_NAME.match(name[1]):
        return f"legacy export name {name[1]!r}; use a name that describes the value"
    if (name := _CONSTANT.search(line)) and _OLD_NAME.match(name[1]):
        return f"constants.{name[1]} is a specification; use its registry path"
    for pattern, what, where in _TYPED:
        if pattern.search(line):
            return f"typed {what}; read it from {where}"
    return None


def _old_imports(source: str) -> Iterator[int]:
    """Yield the lines that import from the constants module, which no longer exists."""
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return  # python-syntax reports it
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module == "mlsysim.core.constants":
            yield node.lineno


def find(page: Page) -> Iterator[Finding]:
    """Report repeated values, old names, and registry paths that do not exist."""
    for block in iter_fenced_blocks(page.text):
        if not block.info.startswith("{python}"):
            continue
        for number in _old_imports(block.body):
            yield Finding(
                line=block.start_line + number,
                code="legacy_constant_import",
                message="mlsysim.core.constants no longer exists; use registry paths",
                context=page.lines[block.start_line + number - 1].strip()[:120],
            )
        for number, line in enumerate(block.body.splitlines(), block.start_line + 1):
            if problem := _problem(line):
                yield Finding(number, "registry_source", problem, line.strip()[:120])
    if not page.path.startswith("vol"):
        return
    for number, line in enumerate(page.lines, 1):
        for match in _registry_paths().finditer(line):
            if line.startswith(_SHORTHAND, match.end()):
                continue
            if reason := _missing(match[0]):
                yield Finding(
                    line=number,
                    code="unresolved_registry_path",
                    message=f"Unresolved mlsysim registry path '{match[0]}': {reason}",
                    context=line.strip()[:120],
                )


CHECK = Check(
    group="registry",
    name="sources",
    report_name="registry-sources",
    description="QMD registry source scan",
    find=find,
    note="QMD LEGO cells: banned legacy constant/registry imports",
)
