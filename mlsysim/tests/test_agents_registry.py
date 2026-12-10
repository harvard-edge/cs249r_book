"""Unit tests for mlsysim.agents registry and AgentArchitecture models."""

from __future__ import annotations

from decimal import Decimal, localcontext

import pytest
from mlsysim import Agents
from mlsysim.agents.types import AgentArchitecture


def test_agents_registry_architectures_exist():
    assert Agents.Coding.SWE_Bench_Runner.name == "SWE-bench Coding Agent Harness"
    assert Agents.Deliberation.TreeSearch.name == "Deliberative MCTS Reasoning Agent"
    assert Agents.MultiAgent.SupervisorWorker.name == "Supervisor-Worker Multi-Agent Fleet"
    assert Agents.Interactive.StreamingVoice.name == "Real-Time Streaming Voice Agent"


def test_agents_registry_units():
    swe = Agents.Coding.SWE_Bench_Runner
    assert swe.context_window.to("token").magnitude == pytest.approx(128_000)
    assert swe.sandbox_startup_latency.to("ms").magnitude == pytest.approx(5.0)

    tree = Agents.Deliberation.TreeSearch
    assert tree.deliberation_branches == 8
    assert tree.verifier_cost_ratio == 0.15

    multi = Agents.MultiAgent.SupervisorWorker
    assert multi.coordination_overhead_beta == 0.03


def test_agents_registry_provenance():
    for agent in [
        Agents.Coding.SWE_Bench_Runner,
        Agents.Coding.SWE_Bench_Workstation,
        Agents.Deliberation.TreeSearch,
        Agents.MultiAgent.SupervisorWorker,
        Agents.Interactive.StreamingVoice,
    ]:
        assert isinstance(agent, AgentArchitecture)
        assert agent.metadata.provenance is not None
        assert agent.metadata.provenance.ref != ""


def test_agent_platforms_hierarchy():
    from mlsysim import AgentPlatforms, Systems, Hardware, Models

    cloud = AgentPlatforms.Cloud_DGX_H100
    assert cloud is Agents.Coding.SWE_Bench_Runner
    assert cloud.serving_node is Systems.Nodes.HGX_H100_EPYC
    assert cloud.serving_node.accelerator is Hardware.Cloud.H100
    assert cloud.serving_node.host_cpu == "Dual AMD EPYC 9654"
    assert cloud.serving_node.host_cpu_cores == 192
    assert cloud.sandbox_startup_latency.to("ms").magnitude == pytest.approx(5.0)
    assert cloud.sandbox_snapshot_restore_latency.to("ms").magnitude == pytest.approx(15.0)
    assert cloud.sandbox_memory_footprint.to("MiB").magnitude == pytest.approx(512.0)
    assert cloud.max_trajectory_steps == 30
    assert cloud.reference_model is Models.Language.Llama3_70B

    ws = AgentPlatforms.Workstation_Apple
    assert ws is Agents.Coding.SWE_Bench_Workstation
    assert ws.serving_node is Systems.Nodes.Workstation_M3Max
    assert ws.serving_node.accelerator is Hardware.Workstation.MacBookM3Max
    assert ws.serving_node.host_cpu == "Apple M3 Max 16-Core"
    assert ws.serving_node.host_cpu_cores == 16
    assert ws.reference_model is Models.Language.Llama3_8B
    assert ws.sandbox_startup_latency.to("ms").magnitude == pytest.approx(25.0)


def test_calc_kv_cache_bytes_per_token():
    from mlsysim import Models
    from mlsysim.physics import calc_kv_cache_bytes_per_token
    from mlsysim.core.units import ureg

    # From Llama 3 70B reference model: 80 layers, 8 KV heads, head_dim 128, 2 bytes/elem
    # 2 * 80 * 8 * 128 * 2 = 327,680 bytes = 320 KiB
    m_token = calc_kv_cache_bytes_per_token(model=Models.Language.Llama3_70B)
    assert m_token.to("byte").magnitude == pytest.approx(327_680)
    assert m_token.to("KiB").magnitude == pytest.approx(320.0)

    # From CodingAgents.SWE_Bench_Runner architecture
    swe_token = calc_kv_cache_bytes_per_token(model=Agents.Coding.SWE_Bench_Runner)
    assert swe_token.to("KiB").magnitude == pytest.approx(320.0)

    # Explicit parameters
    expl_token = calc_kv_cache_bytes_per_token(n_layers=80, n_kv_heads=8, head_dim=128, bytes_per_elem=2)
    assert expl_token.to("KiB").magnitude == pytest.approx(320.0)


def test_catalog_cache_geometry_reaches_agent_and_admission_models():
    from mlsysim import Models, Q_
    from mlsysim.physics import calc_kv_cache_bytes_per_token
    from mlsysim.solvers import KvAdmissionModel, PrecisionDividendModel

    palm = Models.Language.PaLM_540B
    # Count stored elements from the registered tensor shapes, independently
    # of the model methods: MQA, full MHA and compressed MLA respectively.
    for model, elements in (
        (palm, 118 * 2 * 1 * 256),
        (Models.Language.OPT_13B, 40 * 2 * 40 * 128),
        (Models.Language.DeepSeek_V3, 61 * (512 + 64)),
    ):
        expected = elements * Q_("2 byte")
        assert calc_kv_cache_bytes_per_token(model) == expected
        admission = KvAdmissionModel().solve(model, 1, Q_("2 TB"), Q_("2 byte"), Q_("0 GB"), 128, Q_("2 byte"))
        assert admission.kv_per_token == expected
        assert admission.kv_per_request.to("byte").magnitude == pytest.approx(128 * expected.magnitude)

    assert calc_kv_cache_bytes_per_token(palm, n_layers=1) == 2 * 256 * Q_("2 byte")
    assert calc_kv_cache_bytes_per_token(palm, head_dim=64) == 118 * 2 * 64 * Q_("2 byte")
    dividend = PrecisionDividendModel().solve(
        palm, 1, Q_("2 TB"), 128, 1, Q_("2 byte"), Q_("1 byte"), Q_("2 byte"), Q_("1 byte")
    )
    assert dividend.kv_per_request == 128 * 118 * 2 * 256 * Q_("2 byte")


def test_small_independent_probabilities_survive_accumulation_and_inversion():
    from mlsysim import Scenarios
    from mlsysim.physics.agents import calc_independent_miss, calc_independent_success, calc_step_error_for_target

    with localcontext() as ctx:
        ctx.prec = 80
        p = Decimal("1e-20")
        n = 10**20
        miss = (1 - p) ** n
        assert calc_independent_success(float(p), n) == pytest.approx(float(1 - miss))
        assert calc_independent_miss(float(p), n) == pytest.approx(float(miss))
        target, horizon = Decimal("0.9"), 10**16
        expected_error = 1 - target ** (1 / Decimal(horizon))
        assert calc_step_error_for_target(float(target), horizon) == pytest.approx(float(expected_error), rel=1e-14, abs=0)
        sampled = Scenarios.RareFailureUnderHeadSampling.variant(retention_probability=0.5, occurrences=60)
        assert sampled.miss == pytest.approx(float(Decimal("0.5") ** 60), rel=1e-14, abs=0)

    for p, n, success, miss in [(0, 5, 0, 1), (1, 5, 1, 0), (1, 0, 0, 1)]:
        assert calc_independent_success(p, n) == success
        assert calc_independent_miss(p, n) == miss
    assert calc_step_error_for_target(0, 1) == 1
    assert calc_step_error_for_target(1, 1) == 0


@pytest.mark.parametrize("unit", ["byte", "GB", "GiB"])
@pytest.mark.parametrize("per_device_delta", [-1, -0.5, 0, 0.5, 1])
def test_catalog_admission_counts_at_the_last_byte(unit, per_device_delta):
    from mlsysim import Models, Q_
    from mlsysim.solvers import KvAdmissionModel, PrecisionDividendModel

    for model, devices, cache_elements in (
        (Models.Language.Llama3_8B, 1, 2 * 32 * 8 * 128),
        (Models.Language.PaLM_540B, 3, 2 * 118 * 1 * 256),
    ):
        params = int(model.parameters.m_as("count"))
        context = 80
        kv_elements = context * cache_elements
        reserve = 9 * devices
        for bytes_per_weight, bytes_per_element in ((2, 2), (0.5, 1)):
            exact_bytes = params * bytes_per_weight + 3 * kv_elements * bytes_per_element
            assert exact_bytes % devices == 0
            per_device = exact_bytes // devices + per_device_delta
            capacity = Q_(per_device + reserve // devices, "byte").to(unit)
            result = KvAdmissionModel().solve(
                model, devices, capacity, Q_(bytes_per_weight, "byte"), Q_(reserve, "byte").to("GiB"),
                context, Q_(bytes_per_element, "byte"),
            )
            assert result.max_requests == (2 if per_device_delta < 0 else 3)
            dividend = PrecisionDividendModel().solve(
                model, devices, Q_(per_device, "byte").to(unit), context, model.kv_heads,
                Q_("2 byte"), Q_("0.5 byte"), Q_("2 byte"), Q_("1 byte"),
            )
            total_bytes = per_device * devices
            assert dividend.max_batch == max(0, (total_bytes - 2 * params) // (kv_elements * 2))
            assert dividend.max_batch_low == max(0, (total_bytes - 0.5 * params) // kv_elements)


def test_lighthouse_workload_profiles():
    """Research, remediation, and support workloads carry one book-wide set of inputs."""
    from mlsysim.agents.types import RemediationWorkload, ResearchWorkload, SupportWorkload

    research = Agents.Research.OrchestratorWorker
    assert isinstance(research, ResearchWorkload)
    assert research.fanout_token_multiple == 15  # anthropic2025multiagent
    assert research.agent_token_multiple == 4  # anthropic2025multiagent
    assert research.chat_input_tokens.to("token").magnitude == pytest.approx(16_000)
    assert research.untrusted_reads_per_task == 100

    remediation = Agents.Remediation.OnCall
    assert isinstance(remediation, RemediationWorkload)
    assert remediation.approval_decision_time.to("minute").magnitude == pytest.approx(15)
    assert remediation.approval_request_rate.to("1/hour").magnitude == pytest.approx(2)
    # Reviewer effort is part of, and shorter than, the elapsed decision time.
    assert remediation.approver_review_time < remediation.approval_decision_time
    assert remediation.approval_cost_per_attempt.to("USD").magnitude == pytest.approx(20.0)

    support = Agents.Support.CustomerOps
    assert isinstance(support, SupportWorkload)
    assert support.shared_prefix < support.session_context
    assert support.session_context.to("token").magnitude == pytest.approx(8_192)
    assert support.customer_reply_time > support.generation_residence

    for workload in (research, remediation, support):
        assert 0 < workload.acceptance_probability <= 1
        assert workload.metadata.provenance is not None
        assert workload.metadata.provenance.notes


def test_workload_rejects_wrong_units():
    from pydantic import ValidationError
    from mlsysim.agents.types import SupportWorkload
    from mlsysim.core.units import ureg

    base = Agents.Support.CustomerOps.model_dump()
    kwargs = {k: getattr(Agents.Support.CustomerOps, k) for k in base}
    kwargs["handoff_cost"] = 4 * ureg.second
    with pytest.raises(ValidationError):
        SupportWorkload(**kwargs)
    kwargs["handoff_cost"] = 4 * ureg.USD
    kwargs["shared_prefix"] = 9_000 * ureg.token
    with pytest.raises(ValidationError):
        SupportWorkload(**kwargs)
