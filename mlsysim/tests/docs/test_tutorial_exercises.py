"""Each workshop answer key must quote numbers that its exercise prints."""

import re
import warnings
from pathlib import Path

import pytest

PAGE = Path(__file__).resolve().parents[2] / "tutorial" / "exercises.md"
SECTIONS = re.split(r"^(?=## Exercise)", PAGE.read_text(encoding="utf-8"), flags=re.MULTILINE)[1:]
QUOTED = {
    1: ["0.210 ms", "0.205 ms", "13.456 ms", "11.544 ms"],
    2: ["84.78", "64.00"],  # the key also derives these in GB and GiB
    3: ["74.2%", "3.88x", "1.21 ms", "4.80 ms"],
    4: ["0.364", "19268.1 ms", "0.340"],
    5: ["83,814", "79,324", "35,956", "1,586", "134,701", "95.6%"],
    6: ["$39.98", "$57.71", "$97.94"],
    7: ["521.33 ms"],
    8: ["8.60 requests/s", "117 GPUs", "65.9t", "134.9t"],
}


@pytest.mark.parametrize("number", QUOTED)
def test_answer_key_matches_the_exercise(number, capsys):
    section = next(s for s in SECTIONS if s.startswith(f"## Exercise {number}:"))
    space = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for code in re.findall(r"^```python\n(.*?)^```", section, re.MULTILINE | re.DOTALL):
            exec(code, space)
    printed = capsys.readouterr().out
    key = re.search(r"<details>(.*?)</details>", section, re.DOTALL)[1]
    for value in QUOTED[number]:
        assert value in key
        if number != 2:
            assert value in printed


def test_serving_capacity_key():
    """Weights plus 128 caches fit in 80 GiB; 131 do not."""
    from mlsysim import Hardware, Models
    from mlsysim.solvers import ServingModel

    def solve(batch):
        return ServingModel().solve(Models.Language.Llama3_8B, Hardware.Cloud.H100, seq_len=4096,
                                    batch_size=batch, precision="fp16", efficiency=0.5)

    assert round(solve(128).total_memory_required.m_as("GB"), 2) == 84.78
    assert round(solve(128).kv_cache_size.m_as("GiB"), 2) == 64.00
    assert solve(130).feasible and not solve(131).feasible
