"""CLI answers for tech tiers, racks, regions, and models that do not fit."""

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


def test_cli_rejects_tech_tiers_decomposes_nvl72_and_wires_region():
    with pytest.raises(ValueError, match="not found"):
        _resolve_hardware("HBM3")

    plan = MlsysPlanSchema.model_validate(
        {
            "version": "1.0",
            "name": "NVL72 rack plan",
            "workload": {"name": "Llama3_70B", "batch_size": 64},
            "hardware": {"name": "GB200_NVL72", "accelerators": 72},
            "ops": {"region": "Quebec", "duration_days": 7.0},
        }
    )
    assert plan.total_accelerators == 72
    assert plan.fleet_obj.total_accelerators == 72
    assert plan.fleet_obj.count == 1
    assert plan.fleet_obj.node.accelerators_per_node == 72
    assert math.isclose(
        plan.fleet_obj.node.accelerator.compute.peak_flops.m_as("PFLOPs/s"), 2.5, rel_tol=1e-9
    )
    assert math.isclose(plan.fleet_obj.node.accelerator.tdp.m_as("kW"), 120.0 / 72.0, rel_tol=1e-9)
    assert plan.fleet_obj.region == Infrastructure.Grids.Quebec

    with pytest.raises(ValidationError, match="Unknown ops.region"):
        MlsysPlanSchema.model_validate(
            {
                "version": "1.0",
                "name": "Bad region",
                "workload": {"name": "Llama3_8B"},
                "hardware": {"name": "H100"},
                "ops": {"region": "Atlantis", "duration_days": 1.0},
            }
        )


def test_cli_eval_and_serve_exit_physics_fail_on_oom():
    runner = CliRunner()
    res_eval = runner.invoke(app, ["eval", "Llama3_405B", "T4", "-o", "json"])
    assert res_eval.exit_code == 2
    payload = json.loads(res_eval.stdout)
    assert payload["f_status"] == "FAIL"

    res_serve = runner.invoke(app, ["serve", "Llama3_405B", "T4", "-o", "json"])
    assert res_serve.exit_code == 2
    serve_payload = json.loads(res_serve.stdout)
    assert serve_payload["feasible"] is False
