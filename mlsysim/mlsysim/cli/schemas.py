import difflib

from pydantic import BaseModel, BeforeValidator, ConfigDict, Field, PrivateAttr, field_validator, model_validator
from typing import Annotated, Optional, Any, List
from pathlib import Path
from collections.abc import Iterator

from mlsysim.core.units import Q_, ureg, normalize_precision
from mlsysim.core.types import Quantity, require_unit_family
from mlsysim.core.loader import _load_mapping, _instantiate, load_yaml_entry
from mlsysim.models.registry import Models, _WORKLOAD_TYPES
from mlsysim.hardware.registry import Hardware
from mlsysim.infrastructure.registry import Infrastructure
from mlsysim.core.registry import Registry
from mlsysim.hardware.types import HardwareNode
from mlsysim.models.types import (
    CNNWorkload,
    DiffusionWorkload,
    EmbodiedWorkload,
    SparseTransformerWorkload,
    SSMWorkload,
    TransformerWorkload,
    Workload,
)

def _registry_entries(registry: type[Registry], path: tuple[str, ...] = ()) -> Iterator[tuple[tuple[str, ...], Any]]:
    """Yield public registry paths and their entries, including key aliases."""
    for key, value in vars(registry).items():
        if key.startswith("_") or key in registry.__registry_list_exclude__:
            continue
        entry_path = (*path, key)
        if isinstance(value, type) and issubclass(value, Registry):
            yield from _registry_entries(value, entry_path)
        elif not callable(value):
            yield entry_path, value


def _find_flat(reg: type[Registry], name: str) -> Any:
    """Resolve the CLI key or exact display name, giving keys precedence."""
    display_match = None
    for path, entry in _registry_entries(reg):
        if path[-1] == name:
            return entry
        if getattr(entry, "name", None) == name:
            display_match = entry
    return display_match


def _decompose_bundled_hardware(hw: HardwareNode) -> HardwareNode:
    """Scale a multi-accelerator rack/appliance HardwareNode down to per-accelerator supply."""
    bundle_count = hw.accelerator_count or 1
    if bundle_count <= 1:
        return hw
    compute_updates: dict[str, Any] = {
        "peak_flops": hw.compute.peak_flops / bundle_count,
        "precision_flops": {k: v / bundle_count for k, v in hw.compute.precision_flops.items()},
    }
    mem_updates: dict[str, Any] = {
        "capacity": hw.memory.capacity / bundle_count,
        "bandwidth": hw.memory.bandwidth / bundle_count,
    }
    if hw.memory.sram_capacity is not None:
        mem_updates["sram_capacity"] = hw.memory.sram_capacity / bundle_count
    hw_updates: dict[str, Any] = {
        "compute": hw.compute.model_copy(update=compute_updates),
        "memory": hw.memory.model_copy(update=mem_updates),
        "accelerator_count": 1,
    }
    if hw.nvlink is not None:
        hw_updates["nvlink"] = hw.nvlink.model_copy(
            update={"bandwidth": hw.nvlink.bandwidth / bundle_count}
        )
    if hw.interconnect is not None:
        hw_updates["interconnect"] = hw.interconnect.model_copy(
            update={"bandwidth": hw.interconnect.bandwidth / bundle_count}
        )
    if hw.tdp is not None:
        hw_updates["tdp"] = hw.tdp / bundle_count
    if hw.unit_cost is not None:
        hw_updates["unit_cost"] = hw.unit_cost / bundle_count
    if hw.embodied_carbon_kg is not None:
        hw_updates["embodied_carbon_kg"] = hw.embodied_carbon_kg / bundle_count
    return hw.model_copy(update=hw_updates)


def _not_found(kind: str, name: str, registry: Any, entry_type: type) -> str:
    """Say what to try next: a near match, the listing, or a file of your own."""
    known = {path[-1] for path, entry in _registry_entries(registry) if isinstance(entry, entry_type)}
    lowered = {key.lower(): key for key in known}
    close = [lowered[key] for key in difflib.get_close_matches(name.lower(), lowered, n=3)]
    guess = f" Did you mean {', '.join(close)}?" if close else ""
    listing, schema = ("hardware", "hardware") if kind == "Hardware" else ("models", "workload")
    return (
        f"{kind} '{name}' not found in the MLSysZoo.{guess} List the names with 'mlsysim zoo {listing}', "
        f"or pass a YAML file that describes your own ('mlsysim schema --type {schema}' prints its fields)."
    )


def _resolve_hardware(name_or_path: str) -> HardwareNode:
    """Resolves a hardware node from the Zoo or a local YAML file."""
    if name_or_path.endswith((".yaml", ".yml")):
        p = Path(name_or_path)
        if not p.exists():
            raise ValueError(f"Hardware YAML not found: {p}")
        return load_yaml_entry(p, model_cls=HardwareNode, tech_root=Hardware.Tech)

    h_obj = _find_flat(Hardware, name_or_path)
    if not isinstance(h_obj, HardwareNode):
        raise ValueError(_not_found("Hardware", name_or_path, Hardware, HardwareNode))
    return h_obj


def _resolve_model(name_or_path: str) -> Workload:
    """Resolves a model from the Zoo, a local YAML file, or the Hugging Face Hub (hf://)."""
    if name_or_path.startswith("hf://"):
        from mlsysim.models.importer import import_hf_model
        model_id = name_or_path[5:]  # Strip hf://
        return import_hf_model(model_id)

    if name_or_path.endswith((".yaml", ".yml")):
        p = Path(name_or_path)
        if not p.exists():
            raise ValueError(f"Model YAML not found: {p}")
        data = _load_mapping(p)
        data.pop("__key__", None)
        if "__type__" in data:
            return _instantiate(data, model_cls=None, type_map=_WORKLOAD_TYPES, tech_root=Hardware.Tech)

        arch = str(data.get("architecture", "")).lower()
        if "moe" in arch or "sparse" in arch or "num_experts" in data:
            cls = SparseTransformerWorkload
        elif "transformer" in arch:
            cls = TransformerWorkload
        elif "cnn" in arch:
            cls = CNNWorkload
        elif "ssm" in arch or "mamba" in arch:
            cls = SSMWorkload
        elif "diffusion" in arch:
            cls = DiffusionWorkload
        elif "embodied" in arch or "vla" in arch:
            cls = EmbodiedWorkload
        else:
            cls = Workload
        return _instantiate(data, model_cls=cls, type_map=_WORKLOAD_TYPES, tech_root=Hardware.Tech)

    m_obj = _find_flat(Models, name_or_path)
    if not isinstance(m_obj, Workload):
        raise ValueError(_not_found("Model", name_or_path, Models, Workload))
    return m_obj

def _reject_bool(value: Any) -> Any:
    """YAML reads yes, no, true, and on as booleans, which Python would count as 1 and 0."""
    if isinstance(value, bool):
        raise ValueError("expected a number, got true/false")
    return value


_Count = Annotated[int, BeforeValidator(_reject_bool)]
_Number = Annotated[float, BeforeValidator(_reject_bool)]


class EvalNodeSchema(BaseModel):
    """Schema for evaluating a single node (Gate 1: Schema Validation)."""
    model_config = ConfigDict(arbitrary_types_allowed=True, extra="forbid")
    
    model_name: str = Field(..., description="The name of the workload (e.g. Llama3_8B) or path to YAML")
    hardware_name: str = Field(..., description="The name of the hardware (e.g. H100) or path to YAML")
    batch_size: _Count = Field(default=1, gt=0)
    precision: str = Field(default="fp16")
    efficiency: _Number = Field(default=0.5, gt=0.0, le=1.0)
    
    # Resolved objects are runtime-only and must not appear in public schemas.
    _model_obj: Any = PrivateAttr(default=None)
    _hardware_obj: Any = PrivateAttr(default=None)

    @property
    def model_obj(self) -> Any:
        return self._model_obj

    @property
    def hardware_obj(self) -> Any:
        return self._hardware_obj

    @field_validator("precision", mode="after")
    @classmethod
    def _validate_precision(cls, v):
        return normalize_precision(v)

    @model_validator(mode='after')
    def resolve_and_validate(self) -> 'EvalNodeSchema':
        """Gate 2: Registry Resolution."""
        self._model_obj = _resolve_model(self.model_name)
        self._hardware_obj = _resolve_hardware(self.hardware_name)
        return self


class WorkloadConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    batch_size: _Count = Field(default=1, gt=0)
    seq_len: _Count = Field(default=2048, gt=0)

class HardwareConfig(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True, extra="forbid")

    name: str
    accelerators: Optional[_Count] = Field(default=None, gt=0)
    node_count: Optional[_Count] = Field(default=None, gt=0)
    accelerators_per_node: Optional[_Count] = Field(default=None, gt=0)
    intra_node_bw: Optional[Quantity] = None
    fabric_bandwidth: Quantity = Field(default_factory=lambda: Q_("50 GB/s"))
    precision: str = "fp16"
    efficiency: _Number = Field(default=0.5, gt=0.0, le=1.0)

    @field_validator("precision", mode="after")
    @classmethod
    def _validate_precision(cls, v):
        return normalize_precision(v)

    @field_validator("intra_node_bw", "fabric_bandwidth", mode="after")
    @classmethod
    def _validate_bandwidth_fields(cls, v, info):
        v = require_unit_family(v, ureg.bit / ureg.second, info.field_name, "data")
        if v is not None and not v.magnitude > 0:
            raise ValueError(f"hardware.{info.field_name} must be above zero")
        return v

    @property
    def total_accelerators(self) -> int:
        if self.node_count is not None and self.accelerators_per_node is not None:
            return self.node_count * self.accelerators_per_node
        if self.accelerators is not None:
            return self.accelerators
        return 1

    @model_validator(mode="after")
    def _validate_topology_consistency(self) -> "HardwareConfig":
        if self.node_count is not None and self.accelerators_per_node is None:
            raise ValueError("hardware.node_count requires hardware.accelerators_per_node")
        if self.accelerators_per_node is not None and self.node_count is None and self.accelerators is None:
            raise ValueError(
                "hardware.accelerators_per_node requires hardware.node_count or hardware.accelerators"
            )

        derived_total = None
        if self.node_count is not None and self.accelerators_per_node is not None:
            derived_total = self.node_count * self.accelerators_per_node

        explicit_total = self.accelerators
        if derived_total is not None and explicit_total is not None and derived_total != explicit_total:
            raise ValueError("hardware.node_count * hardware.accelerators_per_node must equal hardware.accelerators")
        if explicit_total is not None and explicit_total % (self.accelerators_per_node or 1):
            raise ValueError(
                "hardware total accelerators must be divisible by hardware.accelerators_per_node "
                f"(got {explicit_total} and {self.accelerators_per_node})"
            )
        return self

class OpsConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    region: str = "US_Avg"
    duration_days: _Number = Field(default=30.0, ge=0.0, allow_inf_nan=False)

class AssertionConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    metric: str
    max: Optional[_Number] = None
    min: Optional[_Number] = None

    @model_validator(mode="after")
    def validate_bounds(self) -> "AssertionConfig":
        if self.min is None and self.max is None:
            raise ValueError("A metric assertion requires a min or max bound")
        if self.min is not None and self.max is not None and self.min > self.max:
            raise ValueError("A metric assertion requires min <= max")
        return self

class ConstraintsConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    asserts: List[AssertionConfig] = Field(default_factory=list, alias="assert")

    def violations(self, metrics: dict[str, float]) -> list[str]:
        """Describe each bound that ``metrics`` breaks. A metric that is
        missing or not a number breaks its bound."""
        failures = []
        for bound in self.asserts:
            value = metrics.get(bound.metric)
            if value is None or value != value:  # NaN is not equal to itself
                failures.append(f"{bound.metric} is not available in evaluation metrics")
                continue
            if bound.max is not None and value > bound.max:
                failures.append(f"{bound.metric} ({value}) exceeds max ({bound.max})")
            if bound.min is not None and value < bound.min:
                failures.append(f"{bound.metric} ({value}) is below min ({bound.min})")
        return failures

class MlsysPlanSchema(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True, extra="forbid")

    version: str
    name: str
    workload: WorkloadConfig
    hardware: HardwareConfig
    ops: Optional[OpsConfig] = None
    constraints: Optional[ConstraintsConfig] = None
    
    # Resolved objects are runtime-only and must not appear in public schemas.
    _model_obj: Any = PrivateAttr(default=None)
    _hardware_obj: Any = PrivateAttr(default=None)
    _fleet_obj: Any = PrivateAttr(default=None)
    _total_accelerators: int = PrivateAttr(default=1)

    @property
    def model_obj(self) -> Any:
        return self._model_obj

    @property
    def hardware_obj(self) -> Any:
        return self._hardware_obj

    @property
    def fleet_obj(self) -> Any:
        return self._fleet_obj

    @property
    def total_accelerators(self) -> int:
        return self._total_accelerators

    @model_validator(mode='after')
    def resolve_and_validate(self) -> 'MlsysPlanSchema':
        self._model_obj = _resolve_model(self.workload.name)
        raw_hw = _resolve_hardware(self.hardware.name)
        bundle_count = raw_hw.accelerator_count or 1

        if self.hardware.node_count is not None and self.hardware.accelerators_per_node is not None:
            total_accelerators = self.hardware.node_count * self.hardware.accelerators_per_node
        elif self.hardware.accelerators is not None:
            total_accelerators = self.hardware.accelerators
        else:
            total_accelerators = bundle_count
        self._total_accelerators = total_accelerators

        per_accel_hw = _decompose_bundled_hardware(raw_hw) if bundle_count > 1 else raw_hw
        self._hardware_obj = per_accel_hw

        grid_obj = None
        if self.ops is not None:
            grid_obj = getattr(Infrastructure.Grids, self.ops.region, None) or _find_flat(
                Infrastructure.Grids, self.ops.region
            )
            if grid_obj is None:
                valid = ", ".join(
                    sorted(
                        k
                        for k, v in vars(Infrastructure.Grids).items()
                        if not k.startswith("_") and not isinstance(v, type)
                    )
                )
                raise ValueError(f"Unknown ops.region '{self.ops.region}'. Valid regions: {valid}")

        # Build Fleet whenever distributed (total_accelerators > 1) or ops economics are requested.
        if total_accelerators > 1 or self.ops is not None:
            from mlsysim.systems.types import Fleet, Node, NetworkFabric

            accelerators_per_node = (
                self.hardware.accelerators_per_node
                or (bundle_count if total_accelerators >= bundle_count else None)
                or 1
            )
            if total_accelerators % accelerators_per_node != 0:
                raise ValueError(
                    "hardware total accelerators must be divisible by hardware.accelerators_per_node "
                    f"(got {total_accelerators} and {accelerators_per_node})"
                )
            intra_node_bw = (
                self.hardware.intra_node_bw
                or (per_accel_hw.nvlink.bandwidth_per_direction if per_accel_hw.nvlink else None)
                or (per_accel_hw.interconnect.bandwidth_per_direction if per_accel_hw.interconnect else None)
                or self.hardware.fabric_bandwidth
            )
            self._fleet_obj = Fleet(
                name=f"{self.hardware.name} Fleet",
                node=Node(
                    name=f"{self.hardware.name} Node",
                    accelerator=per_accel_hw,
                    accelerators_per_node=accelerators_per_node,
                    intra_node_bw=intra_node_bw,
                ),
                count=total_accelerators // accelerators_per_node,
                fabric=NetworkFabric(name="Default Fabric", bandwidth=self.hardware.fabric_bandwidth),
                region=grid_obj,
            )

        return self
