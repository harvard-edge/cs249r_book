import { describe, expect, test } from "vitest";
import { FORMULAS, HARDWARE_SPECS, INTERCONNECTS, MODEL_CONFIGS, intraNodeLinkFor } from "../hardware";
import { simulate, bubbleRemedy, formatDuration, formatInterval, SimConfig, USABLE_MEMORY_FRACTION } from "../simulator";

// Regression cases from the 2026-12-18 final audit. Expected values are
// rebuilt here from the configuration by plain arithmetic, not read back
// from simulate().
const h100 = HARDWARE_SPECS.find(h => h.name === "NVIDIA H100 SXM")!;
const llama7b = MODEL_CONFIGS.find(m => m.name === "Llama-2-7B")!;

function config(over: Partial<SimConfig>): SimConfig {
  return {
    model: llama7b,
    hardware: h100,
    numGpus: 8,
    gpusPerNode: 8,
    intraConnect: intraNodeLinkFor(h100)!,
    interConnect: INTERCONNECTS.find(i => i.name === "InfiniBand NDR")!,
    batchSize: 64,
    seqLen: 4096,
    precision: 2,
    mfu: 0.4,
    tpDegree: 1,
    ppDegree: 1,
    ...over,
  };
}

describe("simulate: training memory counts resident gradients", () => {
  test("Llama-2-7B, 8 x H100, TP 4: weights + gradients + Adam no longer fit", () => {
    const r = simulate(config({ tpDegree: 4 }));
    const dp = 8 / 4;
    const statesGb = (7 * (2 + 2 + 12)) / 4; // 16 bytes/param over TP x PP = 4
    const activationGb = (10 * 32 * (64 / dp) * 4096 * 4096) / (4 * 1e9);
    expect(r.memoryPerGpu).toBeCloseTo(statesGb + activationGb, 9);
    expect(r.usableMemoryGb).toBeCloseTo((h100.memory_bytes / 1e9) * USABLE_MEMORY_FRACTION, 9);
    expect(r.fitsInMemory).toBe(false);
  });
});

describe("simulate: pipeline parallelism", () => {
  const r = simulate(config({ numGpus: 64, tpDegree: 2, ppDegree: 2, seqLen: 512 }));

  test("each data-parallel rank reduces only its TP x PP gradient shard", () => {
    expect(r.gradientSizeGb).toBeCloseTo((7 * 2) / (2 * 2), 12);
  });

  test("the bubble is its stated share of pipeline elapsed time", () => {
    // DP 16, 2 microbatches, 2 stages: bubble = 1 / (2 + 2 - 1) of pipeline time.
    expect(r.pipelineBubblePct).toBeCloseTo(100 / 3, 9);
    expect(r.bubbleTimeMs / (r.computeTimeMs + r.bubbleTimeMs)).toBeCloseTo(1 / 3, 12);
  });
});

// Codex re-audit 2026-12-18, N2 and N14. Expected values rebuilt by hand.
describe("simulate: communication cannot hide behind more compute than exists", () => {
  test("256 x H100, TP 4: the iteration is never shorter than its AllReduce", () => {
    const r = simulate(config({ model: MODEL_CONFIGS[1], numGpus: 256, tpDegree: 4, batchSize: 64, seqLen: 512 }));
    expect(r.allreduceTimeMs).toBeGreaterThan(r.computeTimeMs); // the case Codex built
    const hidden = Math.min(0.3 * r.allreduceTimeMs, (2 / 3) * r.computeTimeMs);
    expect(r.exposedCommMs).toBeCloseTo(r.allreduceTimeMs - hidden, 9);
    expect(r.iterTimeMs).toBeCloseTo(r.computeTimeMs + r.allreduceTimeMs - hidden, 9);
    expect(r.iterTimeMs).toBeGreaterThanOrEqual(Math.max(r.computeTimeMs, r.allreduceTimeMs));
  });
});

describe("simulate: each data-parallel rank needs whole samples", () => {
  test("64 sequences over DP = 512 has no schedule", () => {
    const r = simulate(config({ model: MODEL_CONFIGS[1], numGpus: 2048, tpDegree: 4, batchSize: 64, seqLen: 512 }));
    expect(r.dpDegree).toBe(512);
    expect(r.batchSplitsEvenly).toBe(false);
  });
  test("64 sequences over DP = 2 splits evenly", () => {
    expect(simulate(config({ tpDegree: 4 })).batchSplitsEvenly).toBe(true);
  });
});

describe("simulate: GPUs must divide into TP x PP groups (second re-audit F4)", () => {
  test("8 GPUs at TP 8 x PP 2 has no estimate", () => {
    const r = simulate(config({ model: MODEL_CONFIGS[1], numGpus: 8, tpDegree: 8, ppDegree: 2, batchSize: 64, seqLen: 512 }));
    expect(r.topologyValid).toBe(false);
    expect(r.estimateValid).toBe(false);
  });
});

describe("simulate: third re-audit N3/N4", () => {
  test("a model that does not fit has no estimate (70B on 64 GPUs, TP 8)", () => {
    const r = simulate(config({ model: MODEL_CONFIGS[2], numGpus: 64, tpDegree: 8, ppDegree: 1, batchSize: 1024, seqLen: 2048 }));
    expect(r.fitsInMemory).toBe(false);
    expect(r.estimateValid).toBe(false);
  });

  test("the page default (70B, 256 GPUs, TP 8 x PP 4, batch 128) fits and has an estimate", () => {
    const r = simulate(config({ model: MODEL_CONFIGS[2], numGpus: 256, tpDegree: 8, ppDegree: 4, batchSize: 128, seqLen: 2048 }));
    expect(r.fitsInMemory).toBe(true);
    expect(r.estimateValid).toBe(true);
  });

  test("microbatch count is the per-rank sample count below PP and about PP above it", () => {
    const small = simulate(config({ numGpus: 2048, tpDegree: 1, ppDegree: 16, batchSize: 256, seqLen: 512 }));
    expect(small.numMicrobatches).toBe(2);
    const large = simulate(config({ numGpus: 64, tpDegree: 1, ppDegree: 4, batchSize: 256, seqLen: 512 }));
    expect(large.numMicrobatches).toBe(4);
  });
});

describe("bubbleRemedy: advice only to valid configurations (fourth re-audit G3)", () => {
  test("the page default has no valid lower-bubble change (fewer stages overflow memory)", () => {
    const c = config({ model: MODEL_CONFIGS[2], numGpus: 256, tpDegree: 8, ppDegree: 4, batchSize: 128, seqLen: 2048 });
    expect(bubbleRemedy(c, simulate(c))).toBeNull();
  });

  test("7B at 32K tokens on PP 16: a larger batch overflows, so no batch advice", () => {
    const c = config({ model: MODEL_CONFIGS[1], numGpus: 2048, tpDegree: 1, ppDegree: 16, batchSize: 128, seqLen: 32768 });
    const r = bubbleRemedy(c, simulate(c));
    if (r) {
      expect(r.change).toBe("pp");
      expect(simulate({ ...c, ppDegree: r.value }).estimateValid).toBe(true);
    }
  });

  test("any remedy returned is valid and lowers the bubble", () => {
    const c = config({ numGpus: 64, tpDegree: 1, ppDegree: 8, batchSize: 64, seqLen: 2048 });
    const cur = simulate(c);
    const r = bubbleRemedy(c, cur);
    expect(r).not.toBeNull();
    const next = simulate(r!.change === "pp" ? { ...c, ppDegree: r!.value } : { ...c, batchSize: r!.value });
    expect(next.estimateValid).toBe(true);
    expect(next.pipelineBubblePct).toBeLessThan(cur.pipelineBubblePct);
  });
});

describe("whole-branch audit 2026-12-18: TP across nodes, sub-day durations", () => {
  test("a TP group wider than a node has no estimate, even at DP = 1", () => {
    // TP 4 x PP 2 on 8 GPUs is DP 1; with 1 GPU per node the TP group spans 4 nodes.
    const spanning = simulate(config({ numGpus: 8, gpusPerNode: 1, tpDegree: 4, ppDegree: 2, batchSize: 8, seqLen: 512 }));
    expect(spanning.dpDegree).toBe(1);
    expect(spanning.tpCrossesNodes).toBe(true);
    expect(spanning.estimateValid).toBe(false);
    const inside = simulate(config({ numGpus: 8, gpusPerNode: 8, tpDegree: 4, ppDegree: 2, batchSize: 8, seqLen: 512 }));
    expect(inside.tpCrossesNodes).toBe(false);
    expect(inside.estimateValid).toBe(true);
  });

  test("durations below a day read in hours or minutes", () => {
    expect(formatDuration(0.026)).toBe("37 min"); // 0.026 * 1440 = 37.44
    expect(formatDuration(0.5)).toBe("12.0 hours");
    expect(formatDuration(2.5)).toBe("2.5 days");
    expect(formatDuration(42)).toBe("42 days");
    expect(formatDuration(730)).toBe("2.0 yrs");
    expect(formatDuration(0.0001)).toBe("<1 min");
  });

  test("NapkinCalc's short training run reads in minutes, not 0.0 days", () => {
    // H100, 1B params, 1T tokens, 4,096 GPUs, 50% MFU: 6e21 / (989e12 x 4096 x 0.5) s = 49.4 min.
    const h100 = HARDWARE_SPECS.find(h => h.name.includes("H100"))!;
    const days = FORMULAS.training_time_days(FORMULAS.training_flops(1, 1000), h100.compute_tflops, 4096, 0.5);
    expect(days * 1440).toBeCloseTo(6e21 / (h100.compute_tflops * 1e12 * 4096 * 0.5) / 60, 6);
    expect(formatDuration(days)).toBe("49 min");
  });

  test("checkpoint intervals below a minute read in seconds", () => {
    expect(formatInterval(0.35)).toBe("21 s"); // 0.35 * 60 = 21
    expect(formatInterval(4.25)).toBe("4.3 min");
    expect(formatInterval(45)).toBe("45 min");
    expect(formatInterval(150)).toBe("2.5 hours");
  });
});
