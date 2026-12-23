#!/usr/bin/env python3
"""Check Copper Valley's modeled steady-state rates against local MLSysIM.

From the repository root, run with Node and MLSysIM's Python dependencies:
    PYTHONPATH=mlsysim python3 site/tensorworks/tests/reference_check.py

Constructed, fully powered layouts isolate the three shared stages. One game
batch maps to one pipeline sample. Bytes and FLOPs are normalized counters for
the two-ceiling analogy only. No hardware calibration or timing is implied.
"""

import itertools
import json
import math
import subprocess
from pathlib import Path

import mlsysim
from mlsysim import Q_
from mlsysim.labs.experiments.v1_04_experiments import evaluate_pipeline
from mlsysim.physics.performance import calc_bottleneck

GAME = Path(__file__).resolve().parents[1]
STAGES = {"read": "data", "decode": "cpu", "transform": "gpu"}
# Independent fixture inputs: level, planner, read slots, decode work, GPU work,
# reserved GPU slots. Fleet support stages have slack in the selected layouts.
PROFILES = [
    (2, "steady", 1, 1, 1, 0),
    (6, "steady", 2, 1, 1, 1),
    (6, "batch", 2, 1.5, 1, 1),
    (6, "cache", 1, 1, 1.25, 1),
]

# No adjacency bonuses. Check the pace gate with the volume already shipped.
DRIVER = """
const results = cases.map(([level, planner, data, cpu, gpu]) => {
  const built = [
    {k:'data', rank:data, i:0, j:0}, {k:'cpu', rank:cpu, i:2, j:0},
    {k:'gpu', rank:gpu, i:4, j:0}, {k:'power', rank:3, i:0, j:4},
  ];
  if (level === 6) built.push(
    {k:'net', rank:3, i:4, j:1}, {k:'agent', rank:1, i:2, j:3},
    {k:'bot', rank:2, i:4, j:3}, {k:'power', rank:3, i:6, j:4},
  );
  const goal = order(level);
  const s = {...fresh(), level, planner, built, shipped:goal.units};
  const line = workshop(s);
  step(s, 0.1, line);
  return {line, pace:goal.pace, prize:s.prize};
});
console.log(JSON.stringify({parts, results}));
"""


def check(case, parts, result):
    (_, _, reads, decode, ops, reserved), ranks = case
    # Share only the game's declared equipment rates and order requirements.
    # Neither calculated capacities nor the game's demand vector feed the oracle.
    storage, cpu, gpu = (parts[k]["rate"] * r for k, r in zip(STAGES.values(), ranks, strict=True))
    gpu -= reserved
    bandwidth = Q_(storage, "byte/s")
    sample = Q_(reads, "byte")
    pipeline = evaluate_pipeline(
        sample_size=sample,
        compression_ratio=1,
        read_bandwidth=bandwidth,
        base_decode_rate_per_second=cpu,
        compression_decode_work=decode,
        transform_rate_per_second=gpu / ops,
        required_rate_per_second=result["pace"],
    )
    line = result["line"]
    speeds = dict(line["speeds"])
    expected = STAGES[pipeline.bottleneck_stage]
    if line["limit"] != expected or result["prize"] != pipeline.meets_required_rate:
        raise AssertionError(
            f"{case}: expected {expected}, pace met={pipeline.meets_required_rate}, "
            f"got {line['limit']}, prize={result['prize']}"
        )

    def compare(name, observed, reference):
        if not math.isclose(observed, reference, rel_tol=1e-12):
            raise AssertionError(f"{case}: {name} game={observed}, reference={reference}")

    compare("power", line["power"], 1)
    compare("output", line["rate"], pipeline.service_rate_per_second)
    compare("CPU", speeds["cpu"], pipeline.decode_rate_per_second)
    # Check the data and compute ceilings separately, even when CPU wins.
    # Tie labels differ between MLSysIM's roofline and its pipeline evaluator.
    roof = calc_bottleneck(Q_(ops, "flop"), sample, Q_(gpu, "flop/s"), bandwidth)
    for stage, time in (("gpu", "compute_ms"), ("data", "memory_ms")):
        compare(stage, speeds[stage], 1 / Q_(roof[time], "ms").m_as("s"))


def main():
    local = GAME.parents[1] / "mlsysim" / "mlsysim" / "__init__.py"
    if Path(mlsysim.__file__).resolve() != local:
        raise RuntimeError("Use PYTHONPATH=mlsysim from the repository root")
    cases = [(PROFILES[0], ranks) for ranks in itertools.product((1, 2, 3), repeat=3)]
    cases.extend((profile, (1, 1, 2)) for profile in PROFILES[1:])
    inputs = [[level, planner, *ranks] for (level, planner, *_), ranks in cases]
    core = (GAME / "src" / "core.js").read_text(encoding="utf-8")
    script = core + "\nconst cases = " + json.dumps(inputs) + ";\n" + DRIVER
    output = json.loads(subprocess.check_output(["node", "-"], input=script, text=True))
    for case, result in zip(cases, output["results"], strict=True):
        check(case, output["parts"], result)
    print(f"MLSysIM pipeline and normalized ceilings agree on {len(cases)} constructed layouts.")


if __name__ == "__main__":
    main()
