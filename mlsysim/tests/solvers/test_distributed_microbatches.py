"""What splitting a batch into microbatches costs in memory traffic."""

import pytest

from mlsysim import Engine, Hardware, Models, Scenarios, Systems
from mlsysim.solvers import CheckpointModel, DistributedModel, ParallelismOptimizer, ServingModel


@pytest.mark.parametrize("split", [{"microbatch_count": 16}, {"microbatch_count": 8, "gradient_accumulation_steps": 2}])
def test_every_microbatch_reads_the_weights_again(split):
    # Eight stages each hold 8.03e9 / 8 parameters of 2 bytes and read them at 3.35 TB/s.
    fleet = Systems.Clusters.Lab_64_H100.model_copy(update={"count": 1})
    solve = lambda **k: DistributedModel().solve(  # noqa: E731
        Models.Language.Llama3_8B, fleet, batch_size=16, pp_size=8, seq_len=16, **k
    ).node_profile.latency_memory.m_as("ms")
    one_read = 8.03e9 / 8 * 2 / 3.35e12 * 1e3
    assert solve(**split) - solve() == pytest.approx(15 * one_read, rel=1e-6)
    # Sixteen samples fill sixteen slots. The other sixteen slots read nothing.
    assert solve(microbatch_count=32) == pytest.approx(solve(microbatch_count=16))


def test_prefill_on_another_device_does_not_stall_decode():
    result = ServingModel().solve(
        Models.Language.GPT2, Hardware.Cloud.H100, seq_len=512, batch_size=4,
        decode_hardware=Hardware.Cloud.A100, prefill_chunk_tokens=256,
    )
    assert result.prefill_chunk_time.magnitude > 0
    assert result.decode_stall_bound.magnitude == 0


@pytest.mark.parametrize("model", [Models.Vision.ResNet50, Models.Language.GPT2])
@pytest.mark.parametrize("is_lora", [False, True])
def test_accumulating_costs_the_same_traffic_as_separate_steps(model, is_lora):
    fleet = Systems.Clusters.Lab_64_H100.model_copy(update={"count": 1})

    def memory_ms(batch, steps):
        profile = DistributedModel().solve(
            model, fleet, batch_size=batch, seq_len=16, gradient_accumulation_steps=steps, is_lora=is_lora
        ).node_profile
        return profile.latency_memory.m_as("ms")

    assert memory_ms(256, 4) == pytest.approx(4 * memory_ms(64, 1))


def test_lora_reads_its_adapters():
    # GPT-2 XL: two rank-16 matrices for each of four 1600-wide projections in 48 layers, at 2 bytes.
    adapters = 2 * 16 * 1600 * 4 * 48 * 2
    solve = lambda lora: Engine.solve(  # noqa: E731
        Models.Language.GPT2, Hardware.Cloud.H100, batch_size=1, seq_len=16, is_training=True, is_lora=lora
    ).latency_memory.m_as("ms")
    assert solve(True) - solve(False) == pytest.approx(adapters / 3.35e12 * 1e3, rel=1e-6)


def test_lora_costs_do_not_depend_on_the_layout():
    fleet = Systems.Clusters.Lab_64_H100.model_copy(update={"count": 1})
    model = Models.Vision.ResNet50

    def profile(stages, lora):
        return DistributedModel().solve(model, fleet, batch_size=8, pp_size=stages, is_lora=lora).node_profile

    weights = 25_557_032 * 2
    for stages in (1, 2):
        # Adapters are 1% of the weights. Their training state gets 10%.
        extra = profile(stages, True).latency_memory - profile(stages, False).latency_memory
        assert extra.m_as("ms") == pytest.approx(0.01 * weights / stages / 3.35e12 * 1e3, rel=1e-6)
        # Eight devices in replicas of `stages` leave `stages` images per replica. Each keeps one
        # FP16 copy of its feature maps for the backward pass, shared over the replica's devices.
        feature_maps = model.feature_map_elements.m_as("count") * 2
        assert profile(stages, True).memory_footprint.m_as("byte") == pytest.approx(
            1.1 * weights / stages + stages * feature_maps / stages
        )


@pytest.mark.parametrize("stages", [1, 2])
@pytest.mark.parametrize(
    "is_lora, percent_of_weights",
    # Full training: weights 100, gradients 100, Adam 600 at two bytes a weight.
    # LoRA: frozen weights 100, adapters 1, their gradients 1, their optimizer state 8.
    [(False, (800, 100 + 100 + 600 / 4, 100 + 700 / 4, 800 / 4)), (True, (110, 102 + 8 / 4, 101 + 9 / 4, 110 / 4))],
)
def test_zero_splits_the_state_of_image_models(stages, is_lora, percent_of_weights):
    # Two devices share each replica's weights, so eight devices hold four replicas.
    fleet = Systems.Clusters.Lab_64_H100.model_copy(update={"count": 1})
    for stage, percent in enumerate(percent_of_weights):
        footprint = DistributedModel().solve(
            Models.Vision.ResNet50, fleet, batch_size=8, pp_size=stages, tp_size=2 // stages,
            zero_stage=stage, is_lora=is_lora,
        ).node_profile.memory_footprint.m_as("byte")
        # Each replica trains two images on two devices, so a device also keeps
        # one image's FP16 feature maps for the backward pass.
        feature_maps = Models.Vision.ResNet50.feature_map_elements.m_as("count") * 2
        assert footprint == pytest.approx(percent / 100 * 25_557_032 * 2 / 2 + 2 * feature_maps / 2)


@pytest.mark.parametrize("tp_size", [1, 2])
def test_recommender_optimizer_state_follows_its_table_entries(tp_size):
    # 25e9 entries, each with two bytes of weight, two of gradient and 12 of Adam state.
    fleet = Systems.Clusters.Lab_64_H100.model_copy(update={"count": 1})
    profile = DistributedModel().solve(
        Models.Recommendation.DLRM, fleet, batch_size=8, tp_size=tp_size, zero_stage=3
    ).node_profile
    assert profile.memory_footprint.m_as("GB") == pytest.approx(25 * (2 + 2 + 12) / 8)
    assert profile.feasible
    assert any("saved activations" in line for line in profile.constraint_trace)


def test_layout_search_keeps_a_recommender_layout_that_fits():
    # Split eight ways, DLRM's 400 GB of state takes 50 GB, under 90% of an H100's 85.9 GB.
    best = ParallelismOptimizer().solve(
        Models.Recommendation.DLRM, Systems.Clusters.Lab_64_H100, batch_size=64, max_pp=1
    )
    assert best.best_config["tp"] == 8


def test_tensor_parallel_groups_that_span_nodes_use_the_fabric():
    # Three 8-accelerator nodes hold three whole groups of 6. The fourth spans nodes, so its
    # ring crosses a 200 Gb/s fabric: 4 x 12 AllReduces of 10 rounds, each moving a sixth.
    fleet = Systems.Clusters.Lab_64_H100.model_copy(update={"count": 3})
    solve = lambda tp: DistributedModel().solve(  # noqa: E731
        Models.Language.BERT_Base, fleet, batch_size=32, tp_size=tp, seq_len=512
    ).tp_communication_latency.m_as("s")
    payload = 8 * 512 * 768 * 2
    transfer = 4 * 12 * 10 * payload / 6 / (200e9 / 8)
    startup = 4 * 12 * 10 * 7e-6
    assert solve(6) == pytest.approx(transfer + startup, rel=1e-6)
    assert solve(4) < transfer / 5  # groups of 4 stay in a node


def test_layout_search_breaks_ties_by_step_time():
    result = ParallelismOptimizer().solve(
        Models.Recommendation.DLRM, Systems.Clusters.Lab_64_H100, batch_size=64, max_pp=4, seq_len=128
    )
    steps = [row["step_time"].m_as("ms") for row in result.top_candidates]
    assert result.best_step_time.m_as("ms") == steps[0] == min(steps)


def test_a_recommender_checkpoint_holds_its_table_entries():
    result = CheckpointModel().solve(Models.Recommendation.DLRM, Hardware.Cloud.H100, optimizer="none")
    assert result.checkpoint_size.m_as("GB") == pytest.approx(25 * 4)


def test_pretraining_scenario_leaves_spare_nodes_idle():
    step = Scenarios.DenseLLMPretrainingStep

    def on(nodes):
        fleet = step.fleet.model_copy(update={"count": nodes})
        return step.model_copy(update={"fleet": fleet, "replica": step.replica.model_copy(update={"fleet": fleet})})

    # One replica of 8 x 8 accelerators fills 8 nodes, so a ninth adds nothing.
    assert on(9).data_parallel == on(8).data_parallel == 1
    assert on(9).step_time == on(8).step_time


def test_a_search_that_meets_no_limit_reports_the_shortest_step():
    from mlsysim.core.exceptions import SLAViolation
    from mlsysim.solvers import ParallelismOptimizer

    steps = []

    def reject(candidate):
        steps.append(candidate["step_time"].m_as("ms"))
        return False

    with pytest.raises(SLAViolation) as caught:
        ParallelismOptimizer().solve(
            Models.Language.Llama3_8B, Systems.Clusters.Lab_64_H100, batch_size=64, max_pp=1, accept=reject)
    assert f"takes {min(steps):.4g} ms" in str(caught.value)
