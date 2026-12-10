"""Smoke tests for all runnable scripts in mlsysim/examples/."""

from pathlib import Path
import runpy
import pytest

EXAMPLES_DIR = Path(__file__).resolve().parent.parent / "examples"
HF_EXAMPLE = EXAMPLES_DIR / "05_huggingface_import.py"
EXAMPLE_SCRIPTS = sorted(path for path in EXAMPLES_DIR.glob("*.py") if path != HF_EXAMPLE)


@pytest.mark.parametrize("script_path", EXAMPLE_SCRIPTS, ids=lambda p: p.name)
def test_example_script_runs(script_path: Path, capsys):
    """Every script in examples/*.py should execute cleanly under __main__."""
    runpy.run_path(str(script_path), run_name="__main__")
    captured = capsys.readouterr()
    assert captured.out.strip(), f"{script_path.name} produced no stdout"


def test_huggingface_example_runs_without_network(monkeypatch, capsys):
    """Exercise import and evaluation with a small, constructed configuration."""
    from mlsysim.models import importer

    def fetch_config(model_id):
        assert model_id == "mistralai/Mistral-7B-v0.1"
        return {
            "num_hidden_layers": 2, "hidden_size": 32, "intermediate_size": 64,
            "num_attention_heads": 4, "num_key_value_heads": 2, "vocab_size": 64,
            "model_type": "mistral",
        }

    monkeypatch.setattr(importer, "fetch_hf_config", fetch_config)
    runpy.run_path(str(HF_EXAMPLE), run_name="__main__")
    assert "Bottleneck:" in capsys.readouterr().out
