"""Plot helpers draw on the axes they are given."""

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


def test_viz_timing_strip_ax_and_distributed_roofline():
    import matplotlib.pyplot as plt
    from mlsysim.viz import plot_distributed_roofline, plot_roofline
    from mlsysim.viz.timing_strip import Span, TimingStrip, plot_timing_strip

    fig_in, ax_in = plt.subplots()
    strip = TimingStrip(
        lanes=["Sensor", "Policy"],
        spans=[Span(0, 0.0, 5.0, "capture"), Span(1, 5.0, 12.0, "infer")],
    )
    fig_out, ax_out, axd_out = plot_timing_strip(strip, ax=ax_in)
    assert fig_out is fig_in
    assert ax_out is ax_in
    assert axd_out is None
    plt.close(fig_in)

    fig_fp32, ax_fp32 = plot_roofline(Hardware.Cloud.H100, precision="fp32")
    texts_fp32 = " ".join(t.get_text() for t in ax_fp32.texts)
    assert "67 TFLOP/s" in texts_fp32
    plt.close(fig_fp32)

    fleet = Systems.Clusters.Frontier_8K
    fig_dist, ax_dist = plot_distributed_roofline(fleet, workloads=[Models.Language.Llama3_70B])
    assert "8192x" in ax_dist.get_title()
    texts_dist = " ".join(t.get_text() for t in ax_dist.texts)
    assert "204800 GB/s" in texts_dist
    plt.close(fig_dist)
