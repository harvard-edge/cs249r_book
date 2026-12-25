"""Shared fixtures for the mlsysim test suite.

Only fixtures that tests actually request live here. Most tests build their
hardware, model, and fleet objects inline from the registries, which keeps
each test readable on its own. Add a fixture here only once two or more test
files would share it. (2026-12-10: 32 unused fixtures were removed.)
"""

from pathlib import Path

import pytest

from mlsysim.engine.solvers import ServingModel, SingleNodeModel

# Only these integration cases read assets outside the standalone package.
# Keep the other cases in mixed modules runnable without the curriculum.
_SIBLING_DEPENDENCIES = {
    "labs/vol1/test_v1_02_experiments.py": {
        "test_actual_notebook_capture_shape_replays_after_json_roundtrip": ("labs",),
    },
    "registry/test_literature_scaling_laws.py": {
        "test_epoch_compute_history_joins_without_overlap": ("books",),
        "test_robot_trajectory_series_agrees_with_scalar_registries": ("books",),
        "test_models_scale_by_domain_agrees_with_vla_and_token_series": ("books",),
        "test_epoch_training_energy_series_agrees_with_runs_and_registries": ("books",),
        "test_epoch_sustainability_provenance_headers_and_manifest_receipt": ("books",),
    },
    "registry/test_waymo_series_agree.py": {
        "test_cumulative_miles_agree_at_shared_cuts": ("books",),
        "test_latest_cut_rates_agree": ("books",),
    },
    "scenarios/test_deployment_journeys.py": {
        "test_authored_focus_matches_each_chapters_primary_concept_map": ("books",),
    },
    "scenarios/test_calculation_scenarios.py": {
        "test_series_lookups": ("books",),
        "test_on_device_learning_literature": ("slides",),
        "test_responsible_ai_literature_series": ("books", "slides"),
        "test_openai_sycophancy_timeline_and_dapper": ("slides",),
        "test_model_compression_scenarios": ("slides",),
        "test_supervisory_intervention_takeover_budgets": ("slides",),
        "test_verification_literature": ("books", "slides"),
        "test_release_scenarios_and_records": ("slides",),
        "test_responsibility_groups_and_records": ("slides",),
        "test_ml_operations_part1_scenarios": ("slides",),
        "test_ml_operations_part2_scenarios": ("slides",),
        "test_swe_bench_verified_leaderboard_one_attempt": ("books",),
    },
}


def pytest_collection_modifyitems(items):
    tests = Path(__file__).resolve().parent
    siblings = tests.parent.parent
    for item in items:
        if not item.path.is_relative_to(tests):
            continue  # a test collected from outside this package
        module = item.path.relative_to(tests).as_posix()
        dependencies = _SIBLING_DEPENDENCIES.get(module, {}).get(item.originalname, ())
        missing = [name for name in dependencies if not (siblings / name).is_dir()]
        if missing:
            item.add_marker(pytest.mark.skip(reason=f"Requires sibling directories: {', '.join(missing)}"))

# Solvers are stateless, so session scope is safe.


@pytest.fixture(scope="session")
def single_node_solver():
    return SingleNodeModel()


@pytest.fixture(scope="session")
def serving_solver():
    return ServingModel()
