"""Registry and loader behavior checks with hand-checked or cited expected values."""

import pytest

from mlsysim.core.registry import plugin_manager
from mlsysim.core.series_loader import LocalSeries
from mlsysim.literature.registry import KaplanScalingLaws


@pytest.mark.parametrize(
    "name, source",
    [
        ("hardware_registry", plugin_manager.hardware_registry),
        ("model_registry", plugin_manager.model_registry),
        ("constants_registry", plugin_manager.constants_registry),
        ("PluginRegistry", plugin_manager.Registry),
    ],
)
def test_core_registry_star_import_exposes_the_runtime_registries(name, source):
    """A star import from mlsysim.core.registry gives the run-time registries its docstring promises."""
    namespace = {}
    exec("from mlsysim.core.registry import *", namespace)
    assert namespace[name] is source


def test_core_registry_star_import_exposes_the_registry_tree_class():
    """A star import from mlsysim.core.registry includes the Registry tree class."""
    import mlsysim.core.registry as core_registry

    namespace = {}
    exec("from mlsysim.core.registry import *", namespace)
    assert namespace["Registry"] is core_registry.Registry


def test_plugin_registry_returns_a_registered_item_and_rejects_unknown_names():
    """get() returns the registered object itself and raises KeyError for a name never registered."""
    registry = plugin_manager.Registry("mlsysim.example_group_without_plugins")
    item = object()
    registry.register("known", item)
    assert registry.get("known") is item
    with pytest.raises(KeyError):
        registry.get("unknown")


def test_local_series_numeric_columns_parse_numbers_and_blank_cells(tmp_path):
    """A declared numeric column turns '2.5' into 2.5 and a blank cell into None; other columns stay text."""
    path = tmp_path / "series.csv"
    path.write_text("id,value\n007,2.5\n008,\n", encoding="utf-8")
    entries = LocalSeries(path, numeric=("value",)).entries
    assert entries == ({"id": "007", "value": 2.5}, {"id": "008", "value": None})


def test_kaplan_default_run_batch_is_two_to_the_nineteen_tokens():
    """Kaplan et al. (2020), Section 2.2: batches of 512 sequences of 1024 tokens."""
    # "Scaling Laws for Neural Language Models", arXiv:2001.08361, Section 2.2:
    # models train for 2.5e5 steps with a batch of 512 sequences of 1024 tokens.
    assert KaplanScalingLaws.default_batch_sequences == 512
    assert KaplanScalingLaws.default_context_tokens == 1024
    # 512 * 1024 = 2**9 * 2**10 = 2**19 = 524,288 tokens per batch.
    assert KaplanScalingLaws.default_batch_sequences * KaplanScalingLaws.default_context_tokens == 2 ** 19
