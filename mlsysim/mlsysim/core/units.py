# units.py
# Measurement infrastructure for the ML Systems simulator.
# This module owns the pint unit registry and defines all unit aliases.
# It contains ONLY measurement plumbing — no domain knowledge or tuneable defaults.

from pathlib import Path

import pint

__all__ = [
    # Registry and Quantity constructor
    "ureg", "Q_",
    # Dimensionless scalars
    "QUADRILLION", "TRILLION", "BILLION", "MILLION", "THOUSAND", "HUNDRED",
    # Base units
    "byte", "bit", "second", "joule", "watt", "kilowatt", "milliwatt", "meter", "liter", "L", "hour", "day", "count",
    "kelvin", "K",
    # Data scale units
    "KB", "MB", "GB", "TB", "PB", "KiB", "MiB", "GiB", "TiB", "labeled_capacity",
    # Precision sizes
    "BYTES_FP32", "BYTES_INT32", "BYTES_INT64", "BYTES_INT16", "BYTES_FP16", "BYTES_INT8", "BYTES_INT4",
    "BYTES_ADAM_STATE", "BYTES_ADAM_MOMENTS", "BYTES_ADAM_TOTAL", "BYTES_TRAINING_STATE_MIXED_PRECISION",
    # Interconnect standards
    "NVLINK3_BANDWIDTH_UNIDIRECTIONAL", "NVLINK3_BANDWIDTH_BIDIRECTIONAL",
    "NVLINK4_BANDWIDTH_UNIDIRECTIONAL", "NVLINK4_BANDWIDTH_BIDIRECTIONAL",
    "NVLINK5_BANDWIDTH_UNIDIRECTIONAL", "NVLINK5_BANDWIDTH_BIDIRECTIONAL",
    # Bit widths, precision map, encoding/format facts
    "FP32_BITS", "INT8_BITS", "SIMD_REGISTER_BITS", "PRECISION_MAP",
    "FLOAT_FORMAT_BITS", "INT16_BITS",  # number-format layouts (added 2026-10-20)
    "FP8_FORMAT_BITS", "INT4_BITS",  # quantization formats (added 2026-10-20)
    "FP4_FORMAT_BITS", "FLOAT_SIGN_BITS", "float_format_width", "BYTES_FP64",  # (added 2026-12-20)
    "normalize_precision", "resolve_precision",
    "COLOR_DEPTH_8BIT", "IMAGE_CHANNELS_RGB", "VIDEO_BYTES_PER_PIXEL_RGB",
    "VIDEO_1080P_WIDTH", "VIDEO_1080P_HEIGHT",
    "VIDEO_4K_WIDTH", "VIDEO_4K_HEIGHT", "VIDEO_FPS_STANDARD",
    # Time units
    "MS", "US", "NS", "ms", "MILLISECOND", "MICROSECOND", "NANOSECOND",
    "microsecond", "millisecond", "nanosecond", "minute", "week", "year",
    # Time scalars
    "SECONDS_PER_MINUTE", "MINUTES_PER_HOUR", "SEC_PER_HOUR", "HOURS_PER_DAY",
    "SEC_PER_DAY", "DAYS_PER_MONTH", "DAYS_PER_YEAR", "SEC_PER_YEAR", "SEC_PER_YEAR_LEAP",
    "HOURS_PER_YEAR", "MS_PER_SEC", "US_PER_MS", "NS_PER_US", "NS_PER_MS", "NS_PER_SEC",
    # Data size scalars
    "BITS_PER_BYTE", "KIB_TO_BYTES", "MIB_TO_BYTES", "GIB_TO_BYTES",
    # FLOPs and operation-rate units
    "flop", "KFLOP", "KFLOPs", "MFLOP", "MFLOPs", "GFLOP", "GFLOPs", "TFLOP", "TFLOPs",
    "PFLOP", "PFLOPs", "EFLOP", "EFLOPs", "ZFLOP", "ZFLOPs",
    "OPS", "KOPS", "MOPS", "GOPS", "TOPS",
    # Network
    "Gbps", "megabit", "gigabit", "terabit",
    # Currency
    "USD", "EUR",
    # Model parameters
    "param", "Kparam", "Mparam", "Bparam", "Tparam",
    # Tokens
    "token", "Ktoken", "Mtoken", "Btoken", "Ttoken",
    # Energy and power aliases
    "J", "kJ", "MJ", "mJ", "uJ", "pJ", "Wh", "kWh", "MWh", "GWh",
    "GW", "MW", "kW", "mW", "uW",
    "kilojoule", "microjoule", "gigawatt", "megawatt", "microwatt",
    # Mass and length
    "gram", "kilogram", "kg", "metric_ton", "tonne", "kilometer", "km", "millimeter", "mm", "foot", "feet",
    # Electrical and kinematic (Physical AI / Embodied)
    "volt", "V", "millivolt", "mV", "ampere", "A", "milliampere", "mA",
    "ohm", "milliohm", "newton", "N", "radian", "rad", "hertz", "Hz",
    # Further aliases (2026-10-13 unit sweep)
    "dimensionless", "terawatt_hour", "TWh", "megatonne", "Mt", "month", "picosecond",
    "centimeter", "cm", "nanometer", "pound", "mph", "rpm", "degree", "milliradian",
    "degC", "delta_degC", "kilohertz", "kHz", "megahertz", "MHz", "gigahertz", "GHz",
    "kilobyte", "megabyte", "gigabyte", "kilonewton", "farad", "microfarad",
    "millihenry", "picohenry", "mAh", "decibel", "lux", "ppm", "standard_gravity",
]

ureg = pint.UnitRegistry()
ureg.formatter.default_format = "~P"           # compact Pretty: "312 TFLOP/s" not "312.0 teraFLOPs / second"
pint.set_application_registry(ureg)  # canonical registry for the whole mlsysim package
Q_ = ureg.Quantity

# Custom MLSysIM units — single reviewable vocabulary file.
ureg.load_definitions(str(Path(__file__).with_name("mlsysim_units.txt")))

# --- Dimensionless Scalars (Helpers) ---
QUADRILLION = 1e15
TRILLION = 1e12
BILLION = 1e9
MILLION = 1e6
THOUSAND = 1e3
HUNDRED = 100

# --- Units ---
byte = ureg.byte
bit = ureg.bit
second = ureg.second
joule = ureg.joule
watt = ureg.watt
kilowatt = ureg.kilowatt
milliwatt = ureg.milliwatt
meter = ureg.meter
liter = ureg.liter
L = ureg.liter
hour = ureg.hour
day = ureg.day
count = ureg.count
kelvin = ureg.kelvin
K = ureg.kelvin

# --- Exported aliases from loaded/custom registry ---
KB = ureg.KB
MB = ureg.MB
GB = ureg.GB
TB = ureg.TB
PB = ureg.PB

# Common precision sizes
BYTES_FP64 = 8 * byte  # IEEE 754 binary64 (added 2026-12-20)
BYTES_FP32 = 4 * byte
BYTES_INT32 = 4 * byte
BYTES_INT64 = 8 * byte  # integer class labels, indices (added 2026-10-20)
BYTES_INT16 = 2 * byte  # 16-bit sparse-format indices (added 2026-10-20)
BYTES_FP16 = 2 * byte
BYTES_INT8 = 1 * byte
BYTES_INT4 = 0.5 * byte
# Adam FP32 first + second moments ONLY (4 + 4). EXCLUDES the FP32 master
# copy of the weights — mixed-precision accountings that keep the master add
# +4 B/param (engine/calibration.py: TRAINING_OPTIMIZER_BYTES_ADAM = 12,
# CHECKPOINT_BYTES_PER_PARAM_ADAM = 14 include it). Pick deliberately.
BYTES_ADAM_STATE = 8 * byte
BYTES_ADAM_MOMENTS = 8 * byte  # Explicit alias for moments only (4B momentum + 4B variance)
BYTES_ADAM_TOTAL = 12 * byte   # FP32 master weight (4B) + two FP32 moments (8B)
BYTES_TRAINING_STATE_MIXED_PRECISION = 16 * byte  # FP16 weights (2B) + FP16 grads (2B) + FP32 master (4B) + FP32 moments (8B)

# Interconnect standards (explicit unidirectional link vs bidirectional total)
NVLINK3_BANDWIDTH_UNIDIRECTIONAL = 300 * GB / second
NVLINK3_BANDWIDTH_BIDIRECTIONAL = 600 * GB / second
NVLINK4_BANDWIDTH_UNIDIRECTIONAL = 450 * GB / second
NVLINK4_BANDWIDTH_BIDIRECTIONAL = 900 * GB / second
NVLINK5_BANDWIDTH_UNIDIRECTIONAL = 900 * GB / second
NVLINK5_BANDWIDTH_BIDIRECTIONAL = 1800 * GB / second

# Bit widths (companion to the byte widths above)
FP32_BITS = 32
INT8_BITS = 8
SIMD_REGISTER_BITS = 512
INT16_BITS = 16

# Binary floating-point layouts, (exponent bits, fraction bits): IEEE 754-2019
# binary32 and binary16, and bfloat16 (FP32's exponent with a 7-bit fraction).
# physics.numerics.calc_float_range derives each format's range from these.
# (added 2026-10-20)
FLOAT_FORMAT_BITS = {
    "fp64": (11, 52),  # IEEE 754-2019 binary64 (added 2026-12-20)
    "fp32": (8, 23),
    "tf32": (8, 10),   # NVIDIA A100 Tensor Core whitepaper (2020): FP32 range, FP16 precision (added 2026-12-20)
    "bf16": (8, 7),
    "fp16": (5, 10),
}
FLOAT_SIGN_BITS = 1  # one sign bit in every layout above (added 2026-12-20)
# FP8 layouts (Micikevicius et al. 2022, Table 1). E5M2 follows IEEE 754
# conventions; E4M3 keeps its top exponent for normal values (one NaN pattern,
# no infinities), so its values come from
# physics.numerics.calc_float_values(4, 3, ieee=False) (added 2026-10-20).
FP8_FORMAT_BITS = {
    "e4m3": (4, 3),
    "e5m2": (5, 2),
}
INT4_BITS = 4  # (added 2026-10-20)
# FP4 element layout (OCP Microscaling Formats specification v1.0, 2023, Table 1):
# E2M1, the MXFP4 element and the NVFP4 element (added 2026-12-20).
FP4_FORMAT_BITS = {
    "e2m1": (2, 1),
}


def float_format_width(layout: tuple) -> int:
    """Total bits of a binary floating-point layout ``(exponent, fraction)``.

    Adds the sign bit: ``float_format_width(FLOAT_FORMAT_BITS["tf32"])`` is 19,
    ``float_format_width(FP4_FORMAT_BITS["e2m1"])`` is 4. Storage width can exceed
    this (TF32 occupies 32-bit registers), so byte widths stay in PRECISION_MAP.
    """
    exponent_bits, fraction_bits = layout
    return FLOAT_SIGN_BITS + exponent_bits + fraction_bits

# Precision string -> byte width. Shared by Engine, ServingModel, SynthesisSolver.
PRECISION_MAP = {
    "fp32": BYTES_FP32,   # 4 bytes
    "tf32": BYTES_FP32,   # 4 bytes storage, TF32 compute
    "bf16": BYTES_FP16,   # 2 bytes
    "fp16": BYTES_FP16,   # 2 bytes
    "fp8":  BYTES_INT8,   # 1 byte
    "int8": BYTES_INT8,   # 1 byte
    "int4": BYTES_INT4,   # 0.5 bytes
}


def normalize_precision(precision: str) -> str:
    """Normalize a supported precision name to its canonical lookup key.

    Parameters
    ----------
    precision : str
        Case-insensitive key in ``PRECISION_MAP``: fp32, tf32, bf16,
        fp16, fp8, int8, or int4. Whitespace and aliases are not accepted.

    Returns
    -------
    str
        Lowercase supported precision key; no units are attached.

    Raises
    ------
    TypeError
        If precision is not a string.
    ValueError
        If the lowercase key does not appear in ``PRECISION_MAP``.

    Notes
    -----
    The lookup lowercases the input and validates membership in
    ``PRECISION_MAP``. It does not check hardware capabilities.

    Callers must choose a storage precision supported by the shared table.
    Alias expansion and mixed-precision policy selection remain the caller's
    responsibility.

    Examples
    --------
    >>> normalize_precision("BF16")
    'bf16'
    """
    if not isinstance(precision, str):
        raise TypeError(f"precision must be a string, got {type(precision).__name__}")
    key = precision.lower()
    if key not in PRECISION_MAP:
        supported = ", ".join(sorted(PRECISION_MAP))
        raise ValueError(f"precision '{precision}' is not supported. Supported precision values: {supported}")
    return key


def resolve_precision(precision: str):
    """Resolve a precision name into its canonical key and storage width.

    Parameters
    ----------
    precision : str
        Case-insensitive supported precision key, validated by
        ``normalize_precision``.

    Returns
    -------
    tuple of str and Quantity
        Canonical lowercase key and bytes per stored element, with Pint
        byte units. This width describes storage, not arithmetic throughput.

    Raises
    ------
    TypeError
        If precision is not a string.
    ValueError
        If the precision is unsupported.

    Notes
    -----
    The function normalizes the key and looks up ``PRECISION_MAP[key]``.
    It does not derive device performance from the bit width.

    Elements use the packed representation declared by the
    shared precision table. TF32 retains FP32 storage width; INT4 uses
    fractional bytes per element in bulk accounting.

    Storage widths exclude quantization scales, padding, alignment, and
    metadata. Hardware support for a compute format is checked separately.

    Examples
    --------
    >>> key, width = resolve_precision("FP16")
    >>> key, width.m_as("byte")
    ('fp16', 2)
    """
    key = normalize_precision(precision)
    return key, PRECISION_MAP[key]

# Color / image / video encoding + format facts
COLOR_DEPTH_8BIT = 256
IMAGE_CHANNELS_RGB = 3
VIDEO_BYTES_PER_PIXEL_RGB = 3 * byte
VIDEO_1080P_WIDTH = 1920
VIDEO_1080P_HEIGHT = 1080
VIDEO_4K_WIDTH = 3840   # UHD 4K (2160p) horizontal resolution
VIDEO_4K_HEIGHT = 2160  # UHD 4K (2160p) vertical resolution
VIDEO_FPS_STANDARD = Q_(30, 'Hz')

KiB = ureg.KiB
MiB = ureg.MiB
GiB = ureg.GiB
TiB = ureg.TiB


def labeled_capacity(capacity):
    """The size a vendor label prints for a binary capacity, as a decimal quantity.

    Memory is sold under decimal-looking labels for binary sizes: an "80 GB" H100 holds
    80 GiB (85.9 GB), and a "512 KB" microcontroller SRAM holds 512 KiB. This returns the
    label's number in the matching decimal unit (80 GiB -> 80 GB, 512 KiB -> 512 KB), using
    the largest binary prefix at which the capacity is at least one.

    A share or multiple of a labeled device that the prose shows as ``size / "80 GB"``
    divides by this, so the printed result is the one the reader computes. The physical
    share divides by the capacity itself; prose that uses it should print the decimal size
    (85.9 GB) beside the label. Added 2026-11-20 after three Vol I chapters divided decimal
    sizes by the physical capacity while printing the label.
    """
    for binary, decimal in ((TiB, TB), (GiB, GB), (MiB, MB), (KiB, KB)):
        magnitude = capacity.to(binary).magnitude
        if magnitude >= 1:
            return Q_(magnitude, decimal)
    return capacity.to(byte)

# --- Time (legacy uppercase MS/US/NS loaded from mlsysim_units.txt) ---
MS = ureg.MS
ms = ureg.ms          # pint built-in millisecond (alias for convenience)
US = ureg.US
NS = ureg.NS
MILLISECOND = MS
MICROSECOND = US
NANOSECOND = NS
# SI lowercase aliases (consumed by interactive examples and notebooks)
microsecond = ureg.microsecond
millisecond = ureg.millisecond
nanosecond = ureg.nanosecond
minute = ureg.minute
week = ureg.week
year = ureg.year

# Common time conversions (unitless scalars)
SECONDS_PER_MINUTE = 60
MINUTES_PER_HOUR = 60
SEC_PER_HOUR = SECONDS_PER_MINUTE * MINUTES_PER_HOUR
HOURS_PER_DAY = 24
SEC_PER_DAY = SEC_PER_HOUR * HOURS_PER_DAY
DAYS_PER_MONTH = 30
DAYS_PER_YEAR = 365
SEC_PER_YEAR = SEC_PER_DAY * DAYS_PER_YEAR
SEC_PER_YEAR_LEAP = int(365.25 * SEC_PER_DAY)
HOURS_PER_YEAR = 8760

# Data size scalars
BITS_PER_BYTE = 8
KIB_TO_BYTES = 1024
MIB_TO_BYTES = 1024 * 1024
GIB_TO_BYTES = 1024 * 1024 * 1024

# Time scalars
MS_PER_SEC = 1000
US_PER_MS = 1000
NS_PER_US = 1000
NS_PER_MS = NS_PER_US * US_PER_MS
NS_PER_SEC = NS_PER_MS * MS_PER_SEC

# --- FLOPs and operation rates (loaded from mlsysim_units.txt) ---
flop = ureg.flop
KFLOP = ureg.KFLOP
KFLOPs = ureg.KFLOPs
MFLOP = ureg.MFLOP
MFLOPs = ureg.MFLOPs
GFLOP = ureg.GFLOP
GFLOPs = ureg.GFLOPs
TFLOP = ureg.TFLOP
TFLOPs = ureg.TFLOPs
PFLOPs = ureg.PFLOPs
PFLOP = ureg.PFLOP
EFLOP = ureg.EFLOP
EFLOPs = ureg.EFLOPs
ZFLOP = ureg.ZFLOP
ZFLOPs = ureg.ZFLOPs

OPS = ureg.OPS
KOPS = ureg.KOPS
MOPS = ureg.MOPS
GOPS = ureg.GOPS
TOPS = ureg.TOPS

Gbps = ureg.Gbps

USD = ureg.dollar
EUR = ureg.EUR

param = ureg.param
Kparam = ureg.Kparam
Mparam = ureg.Mparam
Bparam = ureg.Bparam
Tparam = ureg.Tparam

token = ureg.token
Ktoken = ureg.Ktoken
Mtoken = ureg.Mtoken
Btoken = ureg.Btoken
Ttoken = ureg.Ttoken

# --- Convenience aliases (prefer these over ureg.* in authored examples) ---
J = joule
kJ = ureg.kilojoule
MJ = ureg.megajoule
mJ = ureg.millijoule
uJ = ureg.microjoule
pJ = ureg.picojoule
Wh = ureg.watt_hour
kWh = ureg.kilowatt_hour
MWh = ureg.megawatt_hour
GWh = ureg.gigawatt_hour
GW = ureg.gigawatt
MW = ureg.megawatt
kW = kilowatt
mW = milliwatt
uW = ureg.microwatt
kilojoule = ureg.kilojoule
microjoule = ureg.microjoule
gigawatt = ureg.gigawatt
megawatt = ureg.megawatt
microwatt = ureg.microwatt
gram = ureg.gram
kilogram = ureg.kilogram
kg = ureg.kilogram
metric_ton = ureg.metric_ton
tonne = ureg.metric_ton
kilometer = ureg.kilometer
km = ureg.kilometer
millimeter = ureg.millimeter
mm = ureg.millimeter
foot = ureg.foot
feet = ureg.foot
megabit = ureg.megabit
gigabit = ureg.gigabit
terabit = ureg.terabit

# --- Electrical & Kinematic Units (Physical AI / Embodied) ---
volt = ureg.volt
V = ureg.volt
millivolt = ureg.millivolt
mV = ureg.millivolt
ampere = ureg.ampere
A = ureg.ampere
milliampere = ureg.milliampere
mA = ureg.milliampere
ohm = ureg.ohm
milliohm = ureg.milliohm
newton = ureg.newton
N = ureg.newton
radian = ureg.radian
rad = ureg.radian
hertz = ureg.hertz
Hz = ureg.hertz

# --- Further aliases (2026-10-13 unit sweep) ---
# Every unit the books use gets an exported alias here, so LEGO cells import
# it instead of writing ureg.<unit> or defining a local `_X = ureg.<unit>`.
# Single-letter symbols are deliberately not added (W, N, K, ... collide with
# cell variables); use the full name.
dimensionless = ureg.dimensionless
terawatt_hour = ureg.terawatt_hour
TWh = ureg.terawatt_hour
megatonne = ureg.megametric_ton
Mt = ureg.megametric_ton
month = ureg.month
picosecond = ureg.picosecond
centimeter = ureg.centimeter
cm = ureg.centimeter
nanometer = ureg.nanometer
pound = ureg.pound
mph = ureg.mph
rpm = ureg.rpm
degree = ureg.degree
milliradian = ureg.milliradian
degC = ureg.degC
delta_degC = ureg.delta_degC
kilohertz = ureg.kilohertz
kHz = ureg.kilohertz
megahertz = ureg.megahertz
MHz = ureg.megahertz
gigahertz = ureg.gigahertz
GHz = ureg.gigahertz
kilobyte = ureg.kilobyte
megabyte = ureg.megabyte
gigabyte = ureg.gigabyte
kilonewton = ureg.kilonewton
farad = ureg.farad
microfarad = ureg.microfarad
millihenry = ureg.millihenry
picohenry = ureg.picohenry
mAh = ureg.milliampere_hour
decibel = ureg.decibel
lux = ureg.lux
ppm = ureg.ppm
standard_gravity = ureg.standard_gravity

