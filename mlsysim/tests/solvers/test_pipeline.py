"""
Unit tests for mlsysim.engine.pipeline — the Pipeline composer.

Tests construction, validation, explain(), run(), and repr.
"""

import pytest

from mlsysim.engine.pipeline import Pipeline, CompositionError
from mlsysim.engine.solvers import SingleNodeModel
from mlsysim.hardware.registry import Hardware
from mlsysim.models.registry import Models


class TestPipelineConstruction:
    """Verify Pipeline construction and validation."""

    def test_empty_pipeline_raises(self):
        with pytest.raises(ValueError):
            Pipeline([])

    def test_single_resolver_has_len_1(self):
        pipe = Pipeline([SingleNodeModel()])
        assert len(pipe) == 1

    def test_multiple_resolvers(self, single_node_solver, serving_solver):
        pipe = Pipeline([single_node_solver, serving_solver])
        assert len(pipe) == 2


class TestPipelineExplain:
    """Verify explain() output."""

    def test_explain_returns_nonempty_string(self, single_node_solver):
        pipe = Pipeline([single_node_solver])
        result = pipe.explain()
        assert isinstance(result, str)
        assert len(result) > 0

    def test_explain_contains_resolver_name(self, single_node_solver):
        pipe = Pipeline([single_node_solver])
        result = pipe.explain()
        assert "SingleNodeModel" in result


class TestPipelineRun:
    """Verify run() execution."""

    def test_run_single_node_returns_dict_with_key(self):
        pipe = Pipeline([SingleNodeModel()])
        resnet = Models.Vision.ResNet50
        a100 = Hardware.Cloud.A100
        result = pipe.run(model=resnet, hardware=a100, batch_size=32)
        assert "SingleNodeModel" in result

    def test_run_result_contains_performance(self):
        pipe = Pipeline([SingleNodeModel()])
        resnet = Models.Vision.ResNet50
        a100 = Hardware.Cloud.A100
        result = pipe.run(model=resnet, hardware=a100, batch_size=32)
        perf = result["SingleNodeModel"]
        assert perf.feasible is True


class TestPipelineRepr:
    """Verify __repr__ output."""

    def test_repr_contains_resolver_names(self, single_node_solver, serving_solver):
        pipe = Pipeline([single_node_solver, serving_solver])
        r = repr(pipe)
        assert "SingleNodeModel" in r
        assert "ServingModel" in r

    def test_repr_starts_with_pipeline(self, single_node_solver):
        pipe = Pipeline([single_node_solver])
        assert repr(pipe).startswith("Pipeline(")


def test_scaling_stage_supplies_a_dense_workload_to_the_next_stage():
    from mlsysim import Q_
    from mlsysim.solvers import ScalingModel

    result = Pipeline([ScalingModel(), SingleNodeModel()]).run(
        compute_budget=Q_(120, "TFLOP"), hardware=Hardware.Cloud.A100, efficiency=1.0
    )
    parameters = result["ScalingModel"].optimal_parameters.m_as("param")
    node = result["SingleNodeModel"]
    assert (node.latency_compute * node.peak_flops_actual).m_as("flop") == pytest.approx(2 * parameters)
    assert node.memory_footprint.m_as("byte") == pytest.approx(2 * parameters)


def test_single_node_training_in_pipeline_matches_a_direct_call():
    options = dict(model=Models.Language.Llama3_8B, hardware=Hardware.Cloud.H100,
                   is_training=True, seq_len=128, activation_recomputation=True)
    solver = SingleNodeModel()
    assert Pipeline([solver]).run(**options)["SingleNodeModel"] == solver.solve(**options)


def test_fleet_pipeline_prices_energy_at_achieved_mfu():
    from mlsysim import Systems
    from mlsysim.solvers import DistributedModel, EconomicsModel

    fleet = Systems.Clusters.Frontier_8K
    pipeline = Pipeline([DistributedModel(), EconomicsModel()])
    costs = []
    for efficiency in (0.25, 0.5):
        results = pipeline.run(
            model=Models.Language.Llama3_8B, fleet=fleet, batch_size=fleet.total_accelerators,
            efficiency=efficiency, duration_days=30,
        )
        distributed = results["DistributedModel"]
        mfu = distributed.node_profile.mfu * distributed.scaling_efficiency
        expected = EconomicsModel().solve(fleet, duration_days=30, mfu=mfu)
        cost = results["EconomicsModel"].opex_energy_usd
        assert cost == pytest.approx(expected.opex_energy_usd)
        costs.append(cost)
    assert costs[0] < costs[1]
