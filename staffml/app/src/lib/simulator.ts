import {
  FORMULAS, ModelConfig, HardwareSpec, InterconnectSpec, GPU_MTBF_HOURS, CHECKPOINT_STORAGE
} from "./hardware";

// Share of device memory the simulator treats as available to the job; the
// rest is left for the framework, allocator fragmentation, and buffers.
export const USABLE_MEMORY_FRACTION = 0.8;

export interface SimConfig {
  model: ModelConfig;
  hardware: HardwareSpec;
  numGpus: number;
  gpusPerNode: number;
  intraConnect: InterconnectSpec; // within node: the selected device's own NVLink
  interConnect: InterconnectSpec; // between nodes (InfiniBand)
  batchSize: number;
  seqLen: number;
  precision: number; // bytes per param: 2=FP16, 4=FP32
  mfu: number; // model FLOP utilization 0-1
  tpDegree: number; // tensor parallelism
  ppDegree: number; // pipeline parallelism
}

export interface SimResult {
  // Memory
  modelMemoryGb: number;
  memoryPerGpu: number; // total: params + optimizer + activations (decimal GB)
  usableMemoryGb: number; // USABLE_MEMORY_FRACTION of device capacity (decimal GB)
  fitsInMemory: boolean;
  tpCrossesNodes: boolean;
  // Compute
  flopsPerIter: number;
  computeTimeMs: number;
  // Communication
  dpDegree: number;
  gradientSizeGb: number;
  allreduceTimeMs: number;
  commOverheadPct: number;
  // Pipeline
  pipelineBubblePct: number; // idle share of pipeline elapsed time
  bubbleTimeMs: number; // elapsed time the bubble adds to an iteration
  exposedCommMs: number; // AllReduce time not hidden behind backward compute
  batchSplitsEvenly: boolean; // every DP rank gets a whole, nonzero number of samples
  topologyValid: boolean; // numGpus is a whole multiple of TP x PP
  estimateValid: boolean; // batch split, topology, memory and TP-within-a-node all hold, so timing describes a real run
  numMicrobatches: number; // microbatches per step in this model's 1F1B schedule
  // Throughput
  iterTimeMs: number;
  tokensPerSec: number;
  mfuEffective: number;
  // Reliability
  clusterMtbfHours: number;
  checkpointSizeGb: number;
  checkpointWriteGbs: number;
  checkpointIntervalMin: number;
  // Time to train
  trainingTimeDays: number;
}

/**
 * Distributed training simulation based on MLSysIM principles.
 * Canonical equations for compute, communication, and memory tradeoffs.
 */
export function simulate(config: SimConfig): SimResult {
  const { model, hardware, numGpus, gpusPerNode, batchSize, seqLen, precision, mfu, tpDegree, ppDegree, intraConnect, interConnect } = config;

  // Constraint validation
  const dpDegree = Math.max(1, Math.floor(numGpus / (tpDegree * ppDegree)));
  const numNodes = Math.ceil(numGpus / gpusPerNode);
  const tpCrossesNodes = tpDegree > gpusPerNode;

  // Memory: model weights (precision bytes/param) + gradients (same width,
  // resident until the optimizer step) + optimizer states (12 bytes/param for
  // mixed-precision Adam: fp32 master copy + momentum + variance) + activation
  // memory (approximate selective-recompute formula 10 * L * B * S * H). This
  // is MLSysIM's 16 bytes/param mixed-precision accounting; gradients were
  // omitted before the 2026-12-18 audit, which let a 70.9 GB config "fit" 68.7 GB.
  const modelMemoryGb = FORMULAS.model_memory_gb(model.params_b, precision);
  const gradientMemoryGb = FORMULAS.model_memory_gb(model.params_b, precision);
  const optimizerMemoryGb = FORMULAS.model_memory_gb(model.params_b, 12); // 12 bytes for Adam states (fp32 master + momentum + variance)
  const activationMemoryGb = (10 * model.layers * (batchSize / dpDegree) * seqLen * model.hidden_dim) / (tpDegree * 1e9);
  const totalMemoryPerGpu = (modelMemoryGb + gradientMemoryGb + optimizerMemoryGb) / (tpDegree * ppDegree) + activationMemoryGb;
  const memoryPerGpu = totalMemoryPerGpu;
  // Compare in decimal GB: memory_gb carries the vendor's GiB label, so use the
  // exact byte count.
  const usableMemoryGb = (hardware.memory_bytes / 1e9) * USABLE_MEMORY_FRACTION;
  const fitsInMemory = memoryPerGpu < usableMemoryGb;

  // Compute (forward + backward)
  const tokensPerIter = batchSize * seqLen;
  const flopsPerIter = model.flops_per_token * tokensPerIter; 
  const computeTimeMs = FORMULAS.compute_time_ms(flopsPerIter, hardware.compute_tflops, numGpus, mfu);

  // Communication — AllReduce for data parallelism
  // Each data-parallel rank reduces only its own shard: tensor and pipeline
  // parallelism split the gradients TP x PP ways.
  const gradientSizeGb = FORMULAS.model_memory_gb(model.params_b, precision) / (tpDegree * ppDegree);
  // Hierarchical AllReduce: bottleneck is the inter-node link, but an intra-node
  // reduce shrinks the message by gpusPerNode before it crosses the network —
  // modeled here as a bandwidth multiplier. When TP > 1 the intra-node links are
  // already saturated by tensor-parallel traffic, so no DP reduction benefit is
  // available and the multiplier collapses to 1. (Equivalent to the prior
  // `Math.min(gpusPerNode, tpDegree>1?1:gpusPerNode)`, which always reduced to
  // this ternary since gpusPerNode >= 1.)
  const dpReductionFactor = tpDegree > 1 ? 1 : gpusPerNode;
  const effectiveBandwidth = numNodes > 1
    ? interConnect.bandwidth_gbs * dpReductionFactor
    : intraConnect.bandwidth_gbs;
  // Tensor-parallel traffic itself (activation AllReduces inside every layer)
  // is not modeled, so a TP group that spans nodes has no estimate (see
  // estimateValid). Before the 2026-12-18 whole-branch audit a 1.5x factor on
  // the DP AllReduce stood in for it, which vanished at DP = 1: TP 4 x PP 2 on
  // 8 GPUs gave the same time at 1 and at 8 GPUs per node.
  const allreduceTimeMs = dpDegree > 1
    ? FORMULAS.allreduce_time_ms(gradientSizeGb, effectiveBandwidth, dpDegree)
    : 0;

  // Pipeline bubble — microbatches = global_batch / (DP * micro_batch_size)
  // Approximate micro_batch_size as batch / (DP * PP) to fill pipeline. The
  // count is then about PP once each rank holds at least PP samples, and the
  // per-rank sample count below that (one sample per microbatch); the page
  // reports the count and advises from it (third re-audit N4).
  const microBatchSize = Math.max(1, Math.floor(batchSize / (dpDegree * ppDegree)));
  const numMicrobatches = Math.max(1, Math.floor(batchSize / (dpDegree * microBatchSize)));
  const pipelineBubblePct = ppDegree > 1
    ? FORMULAS.pipeline_bubble_pct(ppDegree, numMicrobatches)
    : 0;

  // Total iteration time (with partial compute-comm overlap: ~30% overlap for well-optimized systems)
  const overlapFactor = 0.7; // 30% of AllReduce overlaps with backward compute
  // Communication can hide only behind backward compute (about 2/3 of a
  // training step's FLOPs), so the hidden share is capped by it; before the
  // 2026-12-18 re-audit (N2) a 138 ms AllReduce "finished" in a 110 ms step.
  const backwardShare = 2 / 3;
  const hiddenCommMs = Math.min(allreduceTimeMs * (1 - overlapFactor), computeTimeMs * backwardShare);
  const exposedCommMs = allreduceTimeMs - hiddenCommMs;
  // The bubble is a share b of pipeline elapsed time, so useful compute is the
  // other (1 - b): the idle time it adds is compute * b / (1 - b).
  const bubbleFraction = pipelineBubblePct / 100;
  const bubbleOverhead = computeTimeMs * bubbleFraction / (1 - bubbleFraction);
  const iterTimeMs = computeTimeMs + exposedCommMs + bubbleOverhead;
  // Communication overhead as a fraction of iteration time: the exposed
  // (non-hidden) AllReduce time that actually lands in iterTimeMs.
  const commOverheadPct = iterTimeMs > 0 ? (exposedCommMs / iterTimeMs) * 100 : 0;
  // A rank cannot hold a fraction of a sample; 64 sequences over DP=512 has no
  // schedule (2026-12-18 re-audit N14), so the page withholds the estimate.
  const batchSplitsEvenly = batchSize >= dpDegree && batchSize % dpDegree === 0;
  // dpDegree above is clamped to at least 1, so 8 GPUs at TP 8 x PP 2 would
  // otherwise model a 16-GPU schedule on 8 (2026-12-18 second re-audit F4).
  const topologyValid = numGpus % (tpDegree * ppDegree) === 0;
  // A model that does not fit has no sustained rate to report either (2026-12-18
  // third re-audit N3: the 70B default showed 60K tok/s at 354.7 GB/GPU).
  const estimateValid = batchSplitsEvenly && topologyValid && fitsInMemory && !tpCrossesNodes;

  // Throughput
  const tokensPerSec = tokensPerIter / (iterTimeMs / 1000);
  const peakFlops = hardware.compute_tflops * 1e12 * numGpus;
  const actualFlops = flopsPerIter / (iterTimeMs / 1000);
  const mfuEffective = (actualFlops / peakFlops) * 100;

  // Reliability: per-GPU MTBF from MLSysIM (Scenarios.GpuFailureLadder).
  const clusterMtbfHours = FORMULAS.cluster_mtbf_hours(numGpus, GPU_MTBF_HOURS);
  const checkpointSizeGb = FORMULAS.checkpoint_size_gb(model.params_b);
  // A checkpoint goes to storage, not across the training fabric: every node
  // writes its shard to local NVMe staging, and the durable store caps the
  // fleet-wide rate (Systems.Storage.Production2KCheckpointPath).
  const checkpointWriteGbs = Math.min(
    numNodes * CHECKPOINT_STORAGE.local_stage_per_node_gbs,
    CHECKPOINT_STORAGE.durable_write_gbs,
  );
  const checkpointTimeMins = (checkpointSizeGb / checkpointWriteGbs) / 60;
  const checkpointIntervalMin = FORMULAS.young_daly_checkpoint_interval_min(
    checkpointTimeMins, clusterMtbfHours * 60
  );

  // Training time (assume 1T tokens). training_flops() takes tokens_b in
  // billions, so 1T tokens is 1000, not 1 -- passing 1 silently computed
  // the time for 1B tokens (1/1000th of the labeled target), which rounds
  // to "0 days" for any realistic throughput.
  const totalFlops = FORMULAS.training_flops(model.params_b, 1000);
  const trainingTimeDays = totalFlops / (actualFlops * 86400);

  return {
    modelMemoryGb, memoryPerGpu, usableMemoryGb, fitsInMemory, tpCrossesNodes,
    flopsPerIter, computeTimeMs,
    dpDegree, gradientSizeGb, allreduceTimeMs, commOverheadPct,
    pipelineBubblePct, bubbleTimeMs: bubbleOverhead, exposedCommMs, batchSplitsEvenly, topologyValid, estimateValid, numMicrobatches,
    iterTimeMs, tokensPerSec, mfuEffective,
    clusterMtbfHours, checkpointSizeGb, checkpointWriteGbs, checkpointIntervalMin,
    trainingTimeDays,
  };
}

// Training time for display. Below a day it reads in hours or minutes:
// "0 days" for a 37-minute BERT-Large run hid the answer (2026-12-18
// whole-branch audit).
export function formatDuration(days: number): string {
  if (!Number.isFinite(days) || days < 0) return '—';
  if (days >= 365) return `${(days / 365).toFixed(1)} yrs`;
  if (days >= 10) return `${days.toFixed(0)} days`;
  if (days >= 1) return `${days.toFixed(1)} days`;
  const hours = days * 24;
  if (hours >= 1) return `${hours.toFixed(1)} hours`;
  const minutes = hours * 60;
  return minutes >= 1 ? `${minutes.toFixed(0)} min` : '<1 min';
}

// A checkpoint interval for display: "every 0 min" hid a 20-second
// Young-Daly interval on small models (2026-12-18 whole-branch audit).
export function formatInterval(minutes: number): string {
  if (!Number.isFinite(minutes) || minutes < 0) return '—';
  if (minutes >= 60) return `${(minutes / 60).toFixed(1)} hours`;
  if (minutes >= 10) return `${minutes.toFixed(0)} min`;
  if (minutes >= 1) return `${minutes.toFixed(1)} min`;
  const seconds = minutes * 60;
  return seconds >= 1 ? `${seconds.toFixed(0)} s` : '<1 s';
}

// Choices the simulator page offers; the bubble advice searches the same lists.
export const PP_OPTIONS = [1, 2, 4, 8, 16];
export const BATCH_OPTIONS = [64, 128, 256, 512, 1024, 2048, 4096];

export interface BubbleRemedy {
  change: 'pp' | 'batch';
  value: number; // the new PP degree or global batch
  bubblePct: number;
}

/**
 * The single change to PP (fewer stages) or global batch (larger) that most
 * cuts the pipeline bubble while the estimate stays valid (batch split,
 * topology, memory), or null when no offered change does. Added 2026-12-18
 * (fourth re-audit G3): advice to "reduce stages" or "raise the batch" had
 * pointed at configurations that do not fit.
 */
export function bubbleRemedy(config: SimConfig, current: SimResult): BubbleRemedy | null {
  const candidates: BubbleRemedy[] = [];
  for (const pp of PP_OPTIONS.filter(p => p < config.ppDegree)) {
    const r = simulate({ ...config, ppDegree: pp });
    if (r.estimateValid) candidates.push({ change: 'pp', value: pp, bubblePct: r.pipelineBubblePct });
  }
  for (const batch of BATCH_OPTIONS.filter(b => b > config.batchSize)) {
    const r = simulate({ ...config, batchSize: batch });
    if (r.estimateValid) candidates.push({ change: 'batch', value: batch, bubblePct: r.pipelineBubblePct });
  }
  const better = candidates.filter(c => c.bubblePct < current.pipelineBubblePct - 0.5);
  if (better.length === 0) return null;
  return better.reduce((best, c) => (c.bubblePct < best.bubblePct ? c : best));
}
