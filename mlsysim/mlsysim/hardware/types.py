import contextlib
import math
import re
import warnings

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator
from typing import Optional, Dict, List, Literal
from ..core.units import Q_, ureg
from ..core.types import Quantity, Metadata, require_dimensionality, require_unit_family

# Compute-rate formats a device can quote. One key set, shared by the
# ComputeCore validator, HardwareNode.peak_for_precision and the registry tests
# (2026-12-18, Codex final audit finding 9: the validator accepted spellings
# the strict resolver could not find).
COMPUTE_FORMATS = frozenset(
    {"fp32", "tf32", "bf16", "fp16", "fp8", "fp4", "int16", "int8", "int4", "mxint8", "mxint4"}
)
_COMPUTE_FORMAT_ALIASES = {"float16": "fp16", "bfloat16": "bf16"}


def normalize_compute_key(name: str) -> str:
    """Spell a compute-rate key one way: lowercase, short format name, no ``_dense``.

    Vendors quote dense rates unless they say sparse, so ``fp16_dense`` and
    ``fp16`` name the same rate; ``_sparse`` stays part of the key. Unknown
    names pass through unchanged (the resolver's fallback handles them).

    Examples
    --------
    >>> normalize_compute_key("FP16_dense"), normalize_compute_key("bfloat16")
    ('fp16', 'bf16')
    """
    base, suffix = _split_compute_key(name)
    if base not in COMPUTE_FORMATS:
        # Unknown or compound ("fp16_sparse_dense"): leave it unmatched rather
        # than strip a suffix into a valid key (2026-12-18, Codex re-audit N10).
        return name.lower()
    return base + suffix


def _split_compute_key(name: str) -> tuple[str, str]:
    """Split a key into its aliased base format and one optional suffix.

    Returns ``(base, "_sparse")`` or ``(base, "")``; ``_dense`` is dropped.
    Only one suffix is parsed, so a compound name keeps the rest in ``base``.

    Examples
    --------
    >>> _split_compute_key("bfloat16_sparse"), _split_compute_key("fp16_sparse_dense")
    (('bf16', '_sparse'), ('fp16_sparse', ''))
    """
    key = name.lower()
    suffix = ""
    for tail in ("_sparse", "_dense"):
        if key.endswith(tail):
            key, suffix = key[: -len(tail)], ("_sparse" if tail == "_sparse" else "")
            break
    return _COMPUTE_FORMAT_ALIASES.get(key, key), suffix


def compute_format_of(key: str) -> str:
    """The format a normalized key runs in, without its sparsity suffix.

    The ComputeCore validator and the resolver both test supported_precisions
    with this predicate (2026-12-18, Codex re-audit N9).

    Examples
    --------
    >>> compute_format_of("fp16_sparse")
    'fp16'
    """
    return key.removesuffix("_sparse")


def _require_positive_rate(q, label: str):
    """Reject a zero, negative or nonfinite compute rate (Codex re-audit N11)."""
    magnitude = q.magnitude
    if not (math.isfinite(magnitude) and magnitude > 0):
        raise ValueError(f"{label} must be a finite positive rate; got {q:~P}")
    return q


def canonical_compute_key(name: str) -> str:
    """Return ``normalize_compute_key(name)``, rejecting a name outside COMPUTE_FORMATS.

    Examples
    --------
    >>> canonical_compute_key("fp16_sparse")
    'fp16_sparse'
    """
    key = normalize_compute_key(name)
    if compute_format_of(key) not in COMPUTE_FORMATS:
        raise ValueError(
            f"{name!r} is not a known compute format: use one of {', '.join(sorted(COMPUTE_FORMATS))}, "
            "optionally with '_sparse' (or '_dense', which is the same rate as the bare name)"
        )
    return key


class ComputeCore(BaseModel):
    """
    Represents the processing units of a hardware accelerator.
    
    Contains the theoretical peak throughput capabilities of the silicon,
    differentiated by numerical precision.
    """
    model_config = ConfigDict(arbitrary_types_allowed=True, extra="forbid", frozen=True)
    peak_flops: Quantity
    precision_flops: Dict[str, Quantity] = Field(default_factory=dict)
    # Numeric format the headline peak_flops is quoted in (added 2026-12-17,
    # SSOT audit decision D2): "fp16", "bf16", "fp8", "int8", "fp32", ... and a
    # "_sparse" suffix when the vendor publishes only a sparse rate
    # (Cerebras CS-3, whose datasheet does not name the sparsity pattern). Dense unless suffixed. Before this field, consumers had
    # to guess, and sparse or INT8 TOPS headlines were taught as dense FP16.
    # tests/registry/test_peak_precision.py requires it on every device.
    peak_precision: Optional[str] = None
    # True when the vendor quotes the headline rate without naming its format,
    # so peak_precision is an MLSysIM assumption (Apple's "35 TOPS" for the
    # A17 Pro). Tables mark such rows (added 2026-12-17, SSOT audit B05).
    peak_precision_assumed: bool = False
    # Numeric formats the silicon can execute, set only where the source states
    # them (added 2026-12-10). When present, asking for any other precision
    # raises instead of treating peak_flops as that precision's rate: TPU v1 has
    # 8-bit integer MACs only, and FP16 used to run silently at its 92 TOPS.
    supported_precisions: Optional[List[str]] = None
    # Streaming-multiprocessor count. Present for GPUs; absent (None) for device
    # classes that have no SM concept (MCUs, TPUs). Pairs with the per-SM memory
    # fields below to derive chip-level totals (e.g. register file across the die).
    sm_count: Optional[int] = None
    # Core clock frequency. Lets cycle arithmetic (e.g. an MCU task's cycle
    # count) come from the registry instead of from a FLOP-per-cycle assumption
    # on peak_flops. Populated where a device's clock is stated; absent (None)
    # for entries whose source gives only aggregate throughput.
    clock_rate: Optional[Quantity] = None
    # Count of programmable compute cores for architectures that publish one
    # (e.g. a wafer-scale engine's processing elements). Absent (None) where the
    # vendor does not state a core count or where sm_count is the unit.
    core_count: Optional[int] = None
    # Per-SM execution units of a GPU (added 2026-10-15): FP32 (CUDA) cores and
    # Tensor Cores per streaming multiprocessor. Absent (None) for device classes
    # without SMs. Chip totals are derived (fp32_core_count, tensor_core_count),
    # so a total can never disagree with sm_count.
    fp32_cores_per_sm: Optional[int] = None
    tensor_cores_per_sm: Optional[int] = None
    # Matrix unit built as a square systolic array (added 2026-10-20): the
    # array is systolic_array_dim x systolic_array_dim multiply-accumulate
    # cells. None for devices whose matrix unit is not a published square array.
    systolic_array_dim: Optional[int] = None
    # Per-SM thread limits of a GPU (added 2026-10-20): resident threads per SM,
    # registers per thread, and threads per warp. Together with
    # register_file_per_sm they set how many threads a kernel's register use
    # leaves resident (occupancy). None for device classes without SMs.
    max_threads_per_sm: Optional[int] = None
    max_registers_per_thread: Optional[int] = None
    warp_size: Optional[int] = None

    @property
    def systolic_macs_per_cycle(self) -> Optional[int]:
        """Count the peak MACs in one square systolic array.

        Returns
        -------
        int or None
            Multiply-accumulate operations per clock cycle, or None when the array dimension is unknown.

        Notes
        -----
        Equation: MACs_per_cycle = systolic_array_dim ** 2.

        Assumptions: each cell performs one MAC each cycle after the array is filled; one square array is described.

        Excludes: pipeline fill/drain, operand starvation, utilization, multiple arrays, clock frequency, and conversion from MACs to FLOPs.

        References
        ----------
        Derivation: a square array with dimension d contains ``d*d`` independent MAC cells. Peak cell count is not sustained throughput.

        Examples
        --------
        >>> from mlsysim.hardware.types import ComputeCore
        >>> from mlsysim.core.units import Q_
        >>> core = ComputeCore(peak_flops=Q_('1 TFLOP/s'), systolic_array_dim=8)
        >>> core.systolic_macs_per_cycle == core.systolic_array_dim ** 2
        True
        """
        if self.systolic_array_dim is None:
            return None
        return self.systolic_array_dim * self.systolic_array_dim

    @property
    def fp32_core_count(self) -> Optional[int]:
        """Count the chip-wide FP32 execution units.

        Returns
        -------
        int or None
            FP32 core count, or None if either per-SM count or SM count is absent.

        Notes
        -----
        Equation: N_FP32 = sm_count * fp32_cores_per_sm.

        Assumptions: all listed SMs have the same declared FP32-unit count.

        Excludes: operating frequency, issue width, instructions per cycle, disabled units, and achieved utilization.

        References
        ----------
        Derivation: sum an equal per-SM unit count over all registered SMs; this inventory multiplication is not a FLOP/s estimate.

        Examples
        --------
        >>> from mlsysim.hardware.types import ComputeCore
        >>> from mlsysim.core.units import Q_
        >>> core = ComputeCore(peak_flops=Q_('1 TFLOP/s'), sm_count=2, fp32_cores_per_sm=8)
        >>> core.fp32_core_count == core.sm_count * core.fp32_cores_per_sm
        True
        """
        if self.sm_count is None or self.fp32_cores_per_sm is None:
            return None
        return self.sm_count * self.fp32_cores_per_sm

    @property
    def tensor_core_count(self) -> Optional[int]:
        """Count the chip-wide matrix execution units.

        Returns
        -------
        int or None
            Tensor Core count, or None when either constituent count is absent.

        Notes
        -----
        Equation: N_tensor = sm_count * tensor_cores_per_sm.

        Assumptions: all registered SMs contain the same number of Tensor Cores.

        Excludes: matrix shape, precision support, sparsity modes, clock frequency, and utilization; cores from different generations need not have equal throughput.

        References
        ----------
        Derivation: multiply equal per-SM inventories by the SM count. The result counts hardware units rather than their arithmetic work.

        Examples
        --------
        >>> from mlsysim.hardware.types import ComputeCore
        >>> from mlsysim.core.units import Q_
        >>> core = ComputeCore(peak_flops=Q_('1 TFLOP/s'), sm_count=2, tensor_cores_per_sm=4)
        >>> core.tensor_core_count == core.sm_count * core.tensor_cores_per_sm
        True
        """
        if self.sm_count is None or self.tensor_cores_per_sm is None:
            return None
        return self.sm_count * self.tensor_cores_per_sm

    @field_validator("peak_flops", mode="after")
    @classmethod
    def _validate_peak_flops(cls, v):
        q = require_unit_family(v, ureg.flop / ureg.second, "peak_flops", "operation")
        return _require_positive_rate(q, "peak_flops")

    @field_validator("peak_precision", mode="after")
    @classmethod
    def _validate_peak_precision(cls, v):
        # A typo here would silently mislabel every table and lookup that names
        # the headline format (2026-12-17, Codex WP3 audit partial 12). Stored
        # in its canonical spelling, so "fp16_dense" is the "fp16" that the
        # strict resolver looks up (2026-12-18, Codex final audit finding 9).
        if v is None:
            return None
        try:
            return canonical_compute_key(v)
        except ValueError as err:
            raise ValueError(f"peak_precision: {err}") from None

    @field_validator("precision_flops", mode="after")
    @classmethod
    def _validate_precision_flops(cls, v):
        return {
            key: _require_positive_rate(
                require_unit_family(val, ureg.flop / ureg.second, f"precision_flops[{key!r}]", "operation"),
                f"precision_flops[{key!r}]",
            )
            for key, val in v.items()
        }

    @model_validator(mode="after")
    def _validate_rates_agree(self):
        # Cross-field checks (2026-12-18, Codex final audit finding 9): each
        # precision_flops key is a known format named once, the headline rate
        # agrees with any entry for its own format, and declared formats lie
        # inside supported_precisions when the device lists them.
        seen = {}
        for name in self.precision_flops:
            try:
                key = canonical_compute_key(name)
            except ValueError as err:
                raise ValueError(f"precision_flops[{name!r}]: {err}") from None
            if key in seen:
                raise ValueError(
                    f"precision_flops names the {key} rate twice ({seen[key]!r} and {name!r}); keep one key"
                )
            seen[key] = name
        headline_key = seen.get(self.peak_precision) if self.peak_precision else None
        if headline_key is not None:
            listed = self.precision_flops[headline_key].to(self.peak_flops.units).magnitude
            if not math.isclose(listed, self.peak_flops.magnitude, rel_tol=1e-6):
                raise ValueError(
                    f"peak_flops {self.peak_flops:~P} is declared as the {self.peak_precision} rate, but "
                    f"precision_flops[{headline_key!r}] is {self.precision_flops[headline_key]:~P}"
                )
        if self.supported_precisions is not None:
            try:
                supported = {canonical_compute_key(name) for name in self.supported_precisions}
            except ValueError as err:
                raise ValueError(f"supported_precisions: {err}") from None
            declared = set(seen) | ({self.peak_precision} if self.peak_precision else set())
            outside = sorted(k for k in declared if compute_format_of(k) not in supported)
            if outside:
                raise ValueError(
                    f"rates are declared for {', '.join(outside)}, outside supported_precisions "
                    f"{list(self.supported_precisions)}"
                )
        return self

    @field_validator("clock_rate", mode="after")
    @classmethod
    def _validate_clock_rate(cls, v):
        q = require_dimensionality(v, 1 / ureg.second, "clock_rate")
        if q is None:
            return None
        # FLOP/s shares the 1/time dimension; require an explicit hertz unit.
        if not any("hertz" in name for name in q.units._units):
            raise ValueError(f"clock_rate must use hertz units; got {q.units}")
        return q

class MemoryHierarchy(BaseModel):
    """
    Represents the memory subsystem of a hardware accelerator.
    
    Captures capacity and bandwidth across different levels of the memory
    hierarchy, from primary HBM/DRAM down to on-chip SRAM or Flash storage.
    """
    model_config = ConfigDict(arbitrary_types_allowed=True, extra="forbid", frozen=True)
    # Model-holding memory: HBM/DRAM for accelerators and SoCs, on-chip flash
    # for MCUs (weights execute in place). An MCU's working SRAM is
    # sram_capacity (clarified 2026-12-17; STM32F4 had stored SRAM here).
    capacity: Quantity
    bandwidth: Quantity          # Primary memory bandwidth
    latency: Optional[Quantity] = None
    # On-chip SRAM (optional — for modeling FlashAttention tiling on GPUs,
    # or the fast scratchpad on microcontrollers)
    sram_capacity: Optional[Quantity] = None
    sram_bandwidth: Optional[Quantity] = None
    # Flash storage (optional — for TinyML devices where weights live in flash)
    flash_capacity: Optional[Quantity] = None
    flash_bandwidth: Optional[Quantity] = None
    l2_cache: Optional[Quantity] = None
    # Per-SM on-chip memory. Present for GPUs; absent (None) for device classes
    # without SMs. Multiply by ComputeCore.sm_count to derive chip-level totals.
    register_file_per_sm: Optional[Quantity] = None
    shared_memory_per_sm: Optional[Quantity] = None
    # DRAM interface: total data-bus width and per-pin data rate (bit/s per pin,
    # one bit per transfer, so 6.4 Gb/s is 6400 MT/s). bandwidth = width x rate / 8.
    bus_width: Optional[Quantity] = None
    pin_data_rate: Optional[Quantity] = None
    # Number of active HBM stacks on the package (HBM devices only). Per-stack
    # bandwidth/capacity = bandwidth / hbm_stacks, capacity / hbm_stacks.
    hbm_stacks: Optional[int] = None

    @property
    def labeled_capacity(self) -> Quantity:
        """Return the primary capacity as the vendor label prints it.

        Returns
        -------
        Quantity
            The label's number in the decimal unit: 80 GB for an 80 GiB HBM capacity.

        Notes
        -----
        Equation: labeled = magnitude of capacity in its largest binary unit at least one, in the matching decimal unit.

        Assumptions: the vendor label uses the binary magnitude with a decimal-looking unit.

        Excludes: usable capacity after ECC, firmware reservations, or runtime overhead.

        References
        ----------
        Derivation: delegates to ``mlsysim.core.units.labeled_capacity``; a share shown against the label divides by this value.

        Examples
        --------
        >>> from mlsysim import Hardware
        >>> str(Hardware.Cloud.H100.memory.labeled_capacity)
        '80 GB'
        """
        from mlsysim.core.units import labeled_capacity
        return labeled_capacity(self.capacity)

    @field_validator("capacity", "sram_capacity", "flash_capacity", "l2_cache", "register_file_per_sm", "shared_memory_per_sm", mode="after")
    @classmethod
    def _validate_capacity_fields(cls, v, info):
        return require_unit_family(v, ureg.byte, info.field_name, "data")

    @field_validator("bus_width", mode="after")
    @classmethod
    def _validate_bus_width(cls, v):
        if v is None:
            return v
        return require_unit_family(v, ureg.bit, "bus_width", "data")

    @field_validator("bandwidth", "sram_bandwidth", "flash_bandwidth", "pin_data_rate", mode="after")
    @classmethod
    def _validate_bandwidth_fields(cls, v, info):
        return require_unit_family(v, ureg.byte / ureg.second, info.field_name, "data")

    @field_validator("latency", mode="after")
    @classmethod
    def _validate_latency(cls, v):
        return require_dimensionality(v, ureg.second, "latency")

class StorageHierarchy(BaseModel):
    """
    Represents the persistent storage subsystem connected to the hardware.
    
    Crucial for analyzing checkpointing overheads and the Data Wall (data
    ingestion rates for training).
    """
    model_config = ConfigDict(arbitrary_types_allowed=True, extra="forbid", frozen=True)
    capacity: Quantity
    bandwidth: Quantity
    latency: Optional[Quantity] = None

    @field_validator("capacity", mode="after")
    @classmethod
    def _validate_capacity(cls, v):
        return require_unit_family(v, ureg.byte, "capacity", "data")

    @field_validator("bandwidth", mode="after")
    @classmethod
    def _validate_bandwidth(cls, v):
        return require_unit_family(v, ureg.byte / ureg.second, "bandwidth", "data")

    @field_validator("latency", mode="after")
    @classmethod
    def _validate_latency(cls, v):
        return require_dimensionality(v, ureg.second, "latency")

class IOInterconnect(BaseModel):
    """
    Represents a point-to-point interconnect link.

    Used to model PCIe links (host to device) or NVLink/ICI connections
    (device to device within a node).

    Direction convention (2026-06-10 audit). ``bandwidth`` stores the figure
    exactly as the vendor datasheet quotes it, and ``direction`` declares
    which convention that figure uses:

    - ``per_direction`` (default): the one-way deliverable rate. PCIe entries
      (64 GB/s Gen5 x16) and Ethernet/RoCE entries use this.
    - ``bidirectional_total``: send + receive summed. NVIDIA quotes NVLink
      this way (H100 "900 GB/s" = 450 GB/s each direction), and so do the
      TPU v5p and v6e ICI entries. The TPU v3 and v4 ICI entries store a
      per-direction figure; read each entry's ``direction``, never assume.

    Formulas that divide bytes by a link rate (transfer time, ring-collective
    beta terms) need the ONE-WAY rate: always consume
    ``bandwidth_per_direction``, never raw ``bandwidth``. Feeding the
    bidirectional total into a beta term renders every intra-node collective
    ~2x optimistic — the exact bug this field exists to prevent.
    """
    model_config = ConfigDict(arbitrary_types_allowed=True, extra="forbid", frozen=True)
    name: str # e.g., "PCIe Gen4 x16"
    bandwidth: Quantity
    latency: Optional[Quantity] = None
    direction: Literal["per_direction", "bidirectional_total"] = "per_direction"

    @property
    def bandwidth_per_direction(self) -> Quantity:
        """Normalize the advertised link rate to one direction.

        Returns
        -------
        Quantity
            One-way data rate in the same compatible units as bandwidth.

        Notes
        -----
        Equation: BW_oneway = bandwidth / 2 for bidirectional_total, otherwise bandwidth.

        Assumptions: a bidirectional total sums equal transmit and receive capacities. The direction field correctly describes the vendor specification.

        Excludes: protocol overhead, contention, payload efficiency, and asymmetric transmit/receive rates.

        References
        ----------
        Derivation: a symmetric full-duplex total is the sum of two equal directional rates, so dividing by two recovers the transfer-time denominator.

        Examples
        --------
        >>> from mlsysim.hardware.types import IOInterconnect
        >>> from mlsysim.core.units import Q_
        >>> link = IOInterconnect(name='Duplex', bandwidth=Q_('100 GB/s'), direction='bidirectional_total')
        >>> 2 * link.bandwidth_per_direction == link.bandwidth
        True
        """
        if self.direction == "bidirectional_total":
            return self.bandwidth / 2
        return self.bandwidth

    @field_validator("bandwidth", mode="after")
    @classmethod
    def _validate_bandwidth(cls, v):
        return require_unit_family(v, ureg.bit / ureg.second, "bandwidth", "data")

    @field_validator("latency", mode="after")
    @classmethod
    def _validate_latency(cls, v):
        return require_dimensionality(v, ureg.second, "latency")

class MigProfile(BaseModel):
    """A single NVIDIA Multi-Instance GPU partition profile (e.g. ``1g.10gb``).

    MIG carves one physical GPU into hardware-isolated instances, each with a fixed
    slice of HBM and a fixed number of streaming multiprocessors. The profiles are a
    frozen per-product spec (NVIDIA MIG User Guide), so they live on the device node.
    """
    model_config = ConfigDict(arbitrary_types_allowed=True, extra="forbid", frozen=True)
    name: str                     # NVIDIA profile name, e.g. "1g.10gb"
    gpu_memory: Quantity          # dedicated HBM per instance
    sm_count: int                 # streaming multiprocessors per instance
    typical_workload: str = ""

    @field_validator("gpu_memory", mode="after")
    @classmethod
    def _validate_gpu_memory(cls, v):
        return require_unit_family(v, ureg.byte, "gpu_memory", "data")


class _SilencedFallback(contextlib.AbstractContextManager):
    """Silence one rate-fallback warning inside a block; ``as`` gives the declared rate.

    A plain class rather than a generator: numpydoc requires a Yields section
    for a generator and quartodoc cannot render one (2026-12-20).
    """

    def __init__(self, message: str, rate: Quantity):
        self._message = message
        self._rate = rate
        self._caught = None

    def __enter__(self) -> Quantity:
        self._caught = warnings.catch_warnings()
        self._caught.__enter__()
        warnings.filterwarnings("ignore", message=self._message, category=UserWarning)
        return self._rate

    def __exit__(self, *exc_info):
        return self._caught.__exit__(*exc_info)


class HardwareNode(BaseModel):
    """
    Layer B (Hardware Supply): Represents a complete hardware accelerator.
    
    This is the primary object that solvers evaluate against. It encapsulates
    the compute, memory, IO, and power constraints of a single physical device 
    (e.g., an NVIDIA H100 GPU or a Jetson Orin Nano).
    """
    model_config = ConfigDict(arbitrary_types_allowed=True, extra="forbid", frozen=True)
    name: str
    release_year: int
    compute: ComputeCore
    memory: MemoryHierarchy
    storage: Optional[StorageHierarchy] = None
    interconnect: Optional[IOInterconnect] = None  # Host I/O (e.g., PCIe)
    nvlink: Optional[IOInterconnect] = None        # Intra-node GPU-GPU (NVLink/ICI)
    tdp: Optional[Quantity] = None
    tdp_min: Optional[Quantity] = None
    tdp_max: Optional[Quantity] = None
    die_area: Optional[Quantity] = None
    # Transistors on the die, as the vendor states it (added 2026-10-20).
    transistor_count: Optional[float] = None
    # Compute dies in the package (added 2026-12-22); None where not recorded.
    compute_die_count: Optional[int] = None
    # Package-internal link joining the compute dies of a multi-die (chiplet)
    # accelerator, stored as the vendor quotes it. None for monolithic dies.
    # Vendors do not state a per-direction convention for this figure, so it
    # is not an IOInterconnect; do not feed it into beta terms as a one-way rate.
    die_to_die_bandwidth: Optional[Quantity] = None
    battery_capacity: Optional[Quantity] = None
    unit_cost: Optional[Quantity] = None
    unit_cost_max: Optional[Quantity] = None
    accelerator_count: Optional[int] = None
    embodied_carbon_kg: Optional[float] = Field(
        default=None,
        description="Embodied CO2e in kg from manufacturing, packaging, and transport (Gupta et al. 2022)."
    )
    dispatch_tax: Quantity = Field(default_factory=lambda: Q_("0.01 ms"))
    # Multi-Instance GPU partition profiles, when the device supports MIG (A100+).
    # None for devices without MIG. Frozen per-product spec (NVIDIA MIG User Guide).
    mig_profiles: Optional[tuple[MigProfile, ...]] = None
    metadata: Metadata = Field(default_factory=Metadata)

    @field_validator("tdp", "tdp_min", "tdp_max", mode="after")
    @classmethod
    def _validate_power_fields(cls, v, info):
        return require_dimensionality(v, ureg.watt, info.field_name)

    @field_validator("die_area", mode="after")
    @classmethod
    def _validate_die_area(cls, v):
        return require_dimensionality(v, ureg.meter**2, "die_area")

    @field_validator("die_to_die_bandwidth", mode="after")
    @classmethod
    def _validate_die_to_die_bandwidth(cls, v):
        return require_unit_family(v, ureg.byte / ureg.second, "die_to_die_bandwidth", "data")

    @field_validator("battery_capacity", mode="after")
    @classmethod
    def _validate_battery_capacity(cls, v):
        return require_dimensionality(v, ureg.joule, "battery_capacity")

    @field_validator("unit_cost", "unit_cost_max", mode="after")
    @classmethod
    def _validate_cost_fields(cls, v, info):
        return require_unit_family(v, ureg.dollar, info.field_name, "currency")

    @field_validator("dispatch_tax", mode="after")
    @classmethod
    def _validate_dispatch_tax(cls, v):
        return require_dimensionality(v, ureg.second, "dispatch_tax")

    @property
    def embodied_carbon(self) -> Optional[Quantity]:
        """Attach mass units to the stored manufacturing-carbon estimate.

        Returns
        -------
        Quantity or None
            Kilograms of CO2-equivalent emissions, or None when no estimate is supplied.

        Notes
        -----
        Equation: carbon = embodied_carbon_kg * kg.

        Assumptions: the field already represents the intended manufacturing, packaging, and transport boundary. The registry source determines that boundary.

        Excludes: operational energy emissions, service-life amortization, and a new life-cycle assessment.

        References
        ----------
        Derivation: this property adds the declared kilogram unit to a stored scalar; it does not derive or validate the underlying emissions estimate.

        Examples
        --------
        >>> from mlsysim import Hardware
        >>> hw = Hardware.Cloud.H100.model_copy(update={'embodied_carbon_kg': 100.0})
        >>> hw.embodied_carbon.m_as('kg') == hw.embodied_carbon_kg
        True
        """
        if self.embodied_carbon_kg is None:
            return None
        return Q_(self.embodied_carbon_kg, "kg")

    def ridge_point(self, precision: Optional[str] = None) -> Quantity:
        """Calculate the peak Roofline arithmetic-intensity crossover.

        Parameters
        ----------
        precision : str, optional
            Precision key for compute.precision_flops, matched case-insensitively.
            None selects peak_flops. Float16 and bfloat16 map to fp16 and bf16.
            Each prefers its own rate, then tries fp16_dense, fp16, and bf16 in
            order. If no candidate rate exists, the method warns and uses peak_flops.

        Returns
        -------
        Quantity
            Peak compute throughput divided by primary-memory bandwidth, in
            FLOP/byte. This is not derated by a solver's efficiency input.

        Notes
        -----
        Equation: I_ridge = F_peak / BW_primary. At this intensity, the ideal
        compute and memory-time bounds coincide.

        Assumptions: positive primary-memory bandwidth and the declared peak
        compute rate; peak compute and bandwidth can be compared for the same
        workload precision and memory traffic boundary.

        Excludes: dispatch overhead, SRAM/flash/offload paths, achieved bandwidth,
        and compute efficiency. A solver's effective ridge may differ.

        References
        ----------
        Williams et al. (2009), "Roofline: An Insightful Visual Performance Model
        for Multicore Architectures."
        https://doi.org/10.1145/1498765.1498785 (bibliography key: williams2009).

        Examples
        --------
        >>> from mlsysim import Hardware
        >>> hw = Hardware.Cloud.H100
        >>> hw.ridge_point() == (hw.compute.peak_flops / hw.memory.bandwidth).to('flop/byte')
        True
        """
        peak = self.peak_for_precision(precision, warn_on_fallback=True)
        return (peak / self.memory.bandwidth).to('flop/byte')

    def registered_rate(self, precision: str) -> Quantity:
        """The rate this device's entry records for a format, with no substitute.

        Accepts a key of ``compute.precision_flops``, such as ``fp16_dense``, or the
        plain name of the format. The dense rate and the headline rate count when the
        entry quotes them in that format.

        Parameters
        ----------
        precision : str
            Number format, such as ``"fp16"`` or ``"fp16_dense"``.

        Returns
        -------
        Quantity
            Peak operations per second in that format.

        Raises
        ------
        ValueError
            If the entry records no rate for the format.

        Notes
        -----
        Equation: the entry's own key, else its dense or headline rate in that format.

        Assumptions: The recorded rate is a peak.

        Excludes: Rates of other formats, and the share of peak that software reaches.

        References
        ----------
        Derivation: A lookup in the registry entry, whose ``metadata.provenance`` gives
        the source of each rate.

        Examples
        --------
        >>> from mlsysim import Hardware
        >>> Hardware.Cloud.H200.registered_rate("fp16_dense").m_as("TFLOPs/s")
        989.0
        """
        rate = self.compute.precision_flops.get(precision)
        if rate is None:
            rate = self.peak_for_precision(precision.removesuffix("_dense"), strict=True)
        if rate is None:
            raise ValueError(f"{self.name} has no registered rate for {precision!r}")
        return rate

    def peak_for_precision(self, precision: Optional[str], *, warn_on_fallback: bool = False, strict: bool = False) -> Optional[Quantity]:
        """Return the registry compute ceiling used by Roofline solvers.

        Parameters
        ----------
        precision : str or None
            Case-insensitive device rate key. FP16 and BF16 look for their own
            key first, then the dense 16-bit rate and the other 16-bit format.
            None selects the device's generic peak.
        warn_on_fallback : bool, optional
            Emit a warning when the requested format has no matching rate.
        strict : bool, optional
            Return only a rate registered for the requested format (its own key,
            its ``_dense`` alias, or the headline rate when quoted in that
            format); otherwise return None, including for a format the device
            does not execute. No proxy, fallback, or exception (added 2026-12-17,
            WP1 audit; semantics tightened after the WP3 audit), so a caller can
            report the rate as unavailable rather than substitute.

        Returns
        -------
        Quantity
            Peak throughput in the registered operation/time unit.

        Raises
        ------
        ValueError
            If the device declares ``compute.supported_precisions`` and the
            requested format is not among them (TPU v1 executes INT8 only),
            unless ``strict`` is set.

        Notes
        -----
        Equation: select the first matching ceiling, with the generic peak as fallback.
        Assumptions: a registered dense 16-bit rate can proxy a missing FP16
        or BF16 rate. Other absent formats use the generic device ceiling.
        Native support is checked only when the device declares
        ``supported_precisions``.
        Excludes: activation precision conversion,
        structured sparsity unless explicitly selected, and achieved throughput.

        References
        ----------
        Derivation: select a precision-specific device specification before
        applying workload efficiency and the memory bandwidth bound.

        Examples
        --------
        >>> from mlsysim import Hardware
        >>> gpu = Hardware.Cloud.H100
        >>> gpu.peak_for_precision('FP16') == gpu.compute.precision_flops['fp16_dense']
        True
        """
        if precision is None:
            return self.compute.peak_flops
        # "<fmt>_dense" names the same rate as "<fmt>" (vendors quote dense
        # unless they say sparse), so it must not warn when only "<fmt>" is
        # registered (2026-12-17, WP1 audit finding 11). Requests, registered
        # keys and the headline all pass through the one normalization the
        # ComputeCore validator uses (2026-12-18, Codex final audit finding 9).
        base = normalize_compute_key(precision)
        supported = self.compute.supported_precisions
        if supported is not None and compute_format_of(base) not in {normalize_compute_key(s) for s in supported}:
            if strict:
                return None
            raise ValueError(
                f"{self.name} does not execute {precision}; it supports {', '.join(supported)}."
            )
        rates = {normalize_compute_key(name): rate for name, rate in self.compute.precision_flops.items()}
        headline = normalize_compute_key(self.compute.peak_precision or "")
        # 1. The requested format itself, under its own key or its dense alias.
        #    This runs before any proxy, so bf16_dense finds a registered bf16
        #    rate rather than the fp16 one (2026-12-17, Codex WP3 audit B01).
        if base in rates:
            return rates[base]
        if headline == base:
            return self.compute.peak_flops
        # 2. strict=True answers only with a rate registered for the requested
        #    format: no 16-bit proxy, no headline fallback, no exception for an
        #    unsupported format (2026-12-17, Codex WP3 audit B02).
        if strict:
            return None
        # 3. Documented proxy: the other 16-bit format's dense rate stands in
        #    for a missing FP16 or BF16 rate (equal on most tensor units).
        if base in ("fp16", "bf16"):
            other = "bf16" if base == "fp16" else "fp16"
            proxy = rates.get(other)
            if proxy is None and headline == other:
                proxy = self.compute.peak_flops
            if proxy is not None:
                if warn_on_fallback:
                    warnings.warn(
                        f"Precision '{precision}' not found in hardware '{self.name}'; using its "
                        f"{other} rate as a proxy.",
                        stacklevel=2,
                    )
                return proxy
        # 4. Any other request falls back to the headline rate and always warns
        #    when the headline format is declared, because the answer is then a
        #    different format's rate (INT8 TOPS for an FP16 ask).
        if warn_on_fallback or headline:
            returned = headline or "undeclared format"
            warnings.warn(
                f"Precision '{precision}' not found in hardware '{self.name}'; using the "
                f"headline peak_flops, which is the {returned} rate.",
                stacklevel=2,
            )
        return self.compute.peak_flops

    def substituted_rate(self, precision: Optional[str], uses: Optional[str]) -> contextlib.AbstractContextManager:
        """Declare that ``precision`` runs at the registered ``uses`` rate on this device.

        Parameters
        ----------
        precision : str or None
            The format a calculation requests, which the device registers no
            rate for (INT4 weights on an H100, FP16 on an INT8-rated phone NPU).
        uses : str or None
            The format whose registered rate stands in. None declares nothing:
            the block runs unchanged, so a scenario can pass its optional field.

        Returns
        -------
        contextlib.AbstractContextManager
            A context whose ``as`` target is the substituted rate (a Quantity),
            or None when ``uses`` is None.

        Raises
        ------
        ValueError
            If the device registers its own ``precision`` rate (nothing is
            substituted), registers no ``uses`` rate, or would fall back to a
            rate other than the declared one.

        Notes
        -----
        Equation: inside the block, ``peak_for_precision(precision)`` must equal
        ``peak_for_precision(uses, strict=True)``; this is checked when called.
        Assumptions: only the fallback warning for this device and ``precision``
        is silenced, so any other substitution inside the block still warns.
        Excludes: thread safety (``warnings.catch_warnings`` is process-global).
        Added 2026-12-20: the always-on fallback warning printed into rendered
        book pages where a chapter makes the substitution on purpose.

        References
        ----------
        Derivation: a declared substitution replaces a silent one; the rate the
        caller gets is the one it names.

        Examples
        --------
        >>> from mlsysim import Hardware
        >>> h100 = Hardware.Cloud.H100
        >>> with h100.substituted_rate("int4", uses="fp16") as rate:
        ...     rate == h100.peak_for_precision("int4")
        True
        """
        if uses is None:
            return contextlib.nullcontext()
        if self.peak_for_precision(precision, strict=True) is not None:
            raise ValueError(f"{self.name} registers its own {precision} rate; nothing is substituted")
        declared = self.peak_for_precision(uses, strict=True)
        if declared is None:
            raise ValueError(f"{self.name} registers no {uses} rate to stand in for {precision}")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            fallback = self.peak_for_precision(precision)
        if fallback != declared:
            raise ValueError(
                f"{self.name} would run {precision} at {fallback:~P}, not the declared {uses} rate {declared:~P}"
            )
        # filterwarnings matches the message prefix, case-insensitively.
        return _SilencedFallback(re.escape(f"Precision '{precision}' not found in hardware '{self.name}';"), declared)

    def __repr__(self):
        return f"HardwareNode({self.name}, {self.release_year})"
