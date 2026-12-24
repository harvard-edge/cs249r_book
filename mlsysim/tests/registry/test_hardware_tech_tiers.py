"""Technology tiers are immutable and give an exact ridge point."""

import io
import json
import math
import ssl
import urllib.error
import warnings
from unittest.mock import patch
import pytest
from pydantic import ValidationError
from typer.testing import CliRunner
import mlsysim
from mlsysim import Hardware, Infrastructure, Models, Sensors, Systems
from mlsysim.cli.main import app
from mlsysim.cli.schemas import MlsysPlanSchema, _resolve_hardware
from mlsysim.core.optimization.exhaustive_backend import ExhaustiveBackend
from mlsysim.core.optimization.scipy_backend import ScipyBackend
from mlsysim.core.types import require_unit_family
from mlsysim.core.units import Q_, ureg
from mlsysim.engine import results as engine_results
from mlsysim.engine import solvers as engine_solvers
from mlsysim.fmt import (
    fmt_eur,
    fmt_inertia,
    fmt_memory,
    fmt_params,
    fmt_power_rate,
    fmt_pp,
    fmt_specific_heat,
    fmt_stiffness,
    fmt_tokens,
    fmt_torque,
    fmt_usd_range,
    fmt_volume,
)
from mlsysim.models.importer import import_hf_model
from mlsysim.models.types import SparseTransformerWorkload, TransformerWorkload
from mlsysim.physics import (
    calc_activation_memory,
    calc_binomial_tail,
    calc_bottleneck,
    calc_coolant_mass_flow,
    calc_fleet_tco,
    calc_float_spacing,
    calc_littles_law_occupancy,
    calc_poisson_tail,
    calc_queue_latency_mmc,
    calc_ring_attention_min_chunk,
    calc_sigmoid,
    calc_thermal_expansion,
)
from mlsysim.solvers import SamplingModel, StoppingBudgetModel


def test_hardware_tech_frozen_and_ridge_point_precision():
    with pytest.raises(ValidationError):
        Hardware.Tech.Memory.HBM3.bandwidth = Q_(1.0, "TB/s")

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        rp_h100 = Hardware.Cloud.H100.ridge_point("fp16")
    assert len(caught) == 0
    assert rp_h100.m_as("flop/byte") > 250.0

    # JetsonAGXOrin has peak_flops=43 TFLOP/s (dense FP16) and int8_sparse=275 TOPS;
    # bf16 must match fp16 (~210.8 flop/byte), not sparse INT8 (~1348 flop/byte)
    rp_orin_bf16 = Hardware.Edge.JetsonAGXOrin.ridge_point("bf16")
    rp_orin_fp16 = Hardware.Edge.JetsonAGXOrin.ridge_point("fp16")
    assert math.isclose(rp_orin_bf16.m_as("flop/byte"), rp_orin_fp16.m_as("flop/byte"), rel_tol=1e-9)
    assert rp_orin_bf16.m_as("flop/byte") < 300.0

    assert hasattr(Sensors, "SafetyLightCurtain")
    assert "SafetyLightCurtain" in mlsysim.sensors.__all__
    assert "SafetyLaserScanner" in mlsysim.sensors.__all__
    assert all(k in mlsysim.actuators.__all__ for k in ("FramelessMotor", "SafetyRelay", "WheelHubMotor"))
