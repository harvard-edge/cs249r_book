"use client";

import { useState, useEffect, useMemo } from "react";
import { Server, Terminal, AlertTriangle } from "lucide-react";
import clsx from "clsx";
import {
  HARDWARE_SPECS, INTERCONNECTS, MODEL_CONFIGS, intraNodeLinkFor
} from "@/lib/hardware";
import { simulate, bubbleRemedy, formatDuration, formatInterval, SimConfig, PP_OPTIONS, BATCH_OPTIONS } from "@/lib/simulator";

// A segment label is drawn only when the segment is wide enough to hold it at
// phone width; the tooltip and the line under the bar still give every value
// (2026-12-18: "AllReduce" ran into "Bubble" at a 5% segment).
const labelFits = (pct: number) => pct >= 18;

export default function SimulatorPage() {
  const [mounted, setMounted] = useState(false);
  // The simulator models an NVLink node, so it offers only accelerators whose
  // own NVLink MLSysIM records; it never borrows another device's link.
  const cloudGpus = HARDWARE_SPECS.filter(h => h.tier === 'cloud' && intraNodeLinkFor(h));
  const defaultGpu = cloudGpus.find(h => h.name.includes('H100')) || cloudGpus[0];

  const [config, setConfig] = useState<SimConfig>({
    // Default: Llama-2-70B on 256 H100s at TP 8 x PP 4, which fits in memory
    // (61.8 GB of 68.7 GB usable) and shows a pipeline bubble to reason about;
    // the earlier 64-GPU default did not fit (third re-audit N3).
    model: MODEL_CONFIGS[2], // Llama-70B
    hardware: defaultGpu,
    numGpus: 256,
    gpusPerNode: 8,
    intraConnect: intraNodeLinkFor(defaultGpu)!,
    interConnect: INTERCONNECTS.find(i => i.name.includes('InfiniBand NDR'))!,
    batchSize: 128,
    seqLen: 2048,
    precision: 2,
    mfu: 0.4,
    tpDegree: 8,
    ppDegree: 4,
  });

  useEffect(() => { setMounted(true); }, []);

  const result = useMemo(() => simulate(config), [config]);
  const remedy = useMemo(
    () => (result.estimateValid && result.pipelineBubblePct > 15 ? bubbleRemedy(config, result) : null),
    [config, result],
  );
  const numNodes = Math.ceil(config.numGpus / config.gpusPerNode);

  const update = (patch: Partial<SimConfig>) => setConfig(prev => ({ ...prev, ...patch }));

  if (!mounted) return <div className="flex-1 flex items-center justify-center"><Terminal className="w-6 h-6 text-textTertiary animate-pulse" /></div>;

  return (
    <div className="flex-1 flex flex-col px-6 py-8 overflow-y-auto">
      <div className="max-w-6xl mx-auto w-full">
        {/* Header */}
        <div className="flex items-center gap-3 mb-6">
          <Server className="w-8 h-8 text-accentBlue" />
          <div>
            <h1 className="text-2xl font-extrabold text-textPrimary tracking-tight">Distributed Training Simulator</h1>
            <p className="text-sm text-textSecondary">Configure a cluster, see compute/communication/bubble breakdown</p>
          </div>
        </div>

        <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
          {/* Left: Configuration */}
          <div className="lg:col-span-1 space-y-5">
            {/* Model */}
            <div>
              <label className="text-[10px] font-mono text-textTertiary uppercase tracking-widest block mb-2">Model</label>
              <select
                value={config.model.name}
                onChange={(e) => update({ model: MODEL_CONFIGS.find(m => m.name === e.target.value)! })}
                className="w-full bg-background border border-border rounded-lg px-3 py-2 text-sm text-textPrimary font-mono focus:outline-none focus:border-accentBlue/50"
              >
                {MODEL_CONFIGS.map(m => <option key={m.name} value={m.name}>{m.name}</option>)}
              </select>
            </div>

            {/* Hardware */}
            <div>
              <label className="text-[10px] font-mono text-textTertiary uppercase tracking-widest block mb-2">Accelerator</label>
              <select
                value={config.hardware.name}
                onChange={(e) => {
                  const hw = cloudGpus.find(h => h.name === e.target.value)!;
                  // Bind the device's own NVLink by registry reference.
                  update({ hardware: hw, intraConnect: intraNodeLinkFor(hw)! });
                }}
                className="w-full bg-background border border-border rounded-lg px-3 py-2 text-sm text-textPrimary font-mono focus:outline-none focus:border-accentBlue/50"
              >
                {cloudGpus.map(h => <option key={h.name} value={h.name}>{h.name}</option>)}
              </select>
            </div>

            {/* Cluster size */}
            <div className="grid grid-cols-2 gap-3">
              <div>
                <label className="text-[10px] font-mono text-textTertiary uppercase block mb-2">Total GPUs</label>
                <select value={config.numGpus} onChange={(e) => update({ numGpus: Number(e.target.value) })}
                  className="w-full bg-background border border-border rounded-lg px-3 py-2 text-sm font-mono text-textPrimary focus:outline-none focus:border-accentBlue/50">
                  {[8, 16, 32, 64, 128, 256, 512, 1024, 2048].map(n => <option key={n} value={n}>{n}</option>)}
                </select>
              </div>
              <div>
                <label className="text-[10px] font-mono text-textTertiary uppercase block mb-2">GPUs/Node</label>
                <select value={config.gpusPerNode} onChange={(e) => update({ gpusPerNode: Number(e.target.value) })}
                  className="w-full bg-background border border-border rounded-lg px-3 py-2 text-sm font-mono text-textPrimary focus:outline-none focus:border-accentBlue/50">
                  {[1, 2, 4, 8].map(n => <option key={n} value={n}>{n}</option>)}
                </select>
              </div>
            </div>

            {/* Parallelism */}
            <div className="grid grid-cols-2 gap-3">
              <div>
                <label className="text-[10px] font-mono text-textTertiary uppercase block mb-2">Tensor Parallel</label>
                <select value={config.tpDegree} onChange={(e) => update({ tpDegree: Number(e.target.value) })}
                  className="w-full bg-background border border-border rounded-lg px-3 py-2 text-sm font-mono text-textPrimary focus:outline-none focus:border-accentBlue/50">
                  {[1, 2, 4, 8].map(n => <option key={n} value={n}>{n}</option>)}
                </select>
              </div>
              <div>
                <label className="text-[10px] font-mono text-textTertiary uppercase block mb-2">Pipeline Parallel</label>
                <select value={config.ppDegree} onChange={(e) => update({ ppDegree: Number(e.target.value) })}
                  className="w-full bg-background border border-border rounded-lg px-3 py-2 text-sm font-mono text-textPrimary focus:outline-none focus:border-accentBlue/50">
                  {PP_OPTIONS.map(n => <option key={n} value={n}>{n}</option>)}
                </select>
              </div>
            </div>

            {/* Batch + Seq */}
            <div className="grid grid-cols-2 gap-3">
              <div>
                <label className="text-[10px] font-mono text-textTertiary uppercase block mb-2">Global Batch</label>
                <select value={config.batchSize} onChange={(e) => update({ batchSize: Number(e.target.value) })}
                  className="w-full bg-background border border-border rounded-lg px-3 py-2 text-sm font-mono text-textPrimary focus:outline-none focus:border-accentBlue/50">
                  {BATCH_OPTIONS.map(n => <option key={n} value={n}>{n}</option>)}
                </select>
              </div>
              <div>
                <label className="text-[10px] font-mono text-textTertiary uppercase block mb-2">Seq Length</label>
                <select value={config.seqLen} onChange={(e) => update({ seqLen: Number(e.target.value) })}
                  className="w-full bg-background border border-border rounded-lg px-3 py-2 text-sm font-mono text-textPrimary focus:outline-none focus:border-accentBlue/50">
                  {[512, 1024, 2048, 4096, 8192, 32768].map(n => <option key={n} value={n}>{n}</option>)}
                </select>
              </div>
            </div>

            {/* MFU slider */}
            <div>
              <label className="text-[10px] font-mono text-textTertiary uppercase block mb-2">
                Target MFU: {(config.mfu * 100).toFixed(0)}%
              </label>
              <input
                type="range" min="10" max="70" value={config.mfu * 100}
                onChange={(e) => update({ mfu: Number(e.target.value) / 100 })}
                className="w-full accent-accentBlue"
              />
            </div>

            {/* Cluster summary */}
            <div className="p-3 rounded-lg border border-border bg-surface/50 text-[10px] font-mono text-textTertiary space-y-1">
              <div>{numNodes} nodes × {config.gpusPerNode} GPUs = {config.numGpus} total</div>
              {result.topologyValid
                ? <div>DP={result.dpDegree} × TP={config.tpDegree} × PP={config.ppDegree} = {result.dpDegree * config.tpDegree * config.ppDegree}</div>
                : <div>DP: none (TP × PP = {config.tpDegree * config.ppDegree} does not divide {config.numGpus})</div>}
              <div>Intra: {config.intraConnect.name} | Inter: {config.interConnect.name}</div>
            </div>
          </div>

          {/* Right: Results */}
          <div className="lg:col-span-2 space-y-4">
            {/* Warnings */}
            {result.topologyValid && !result.fitsInMemory && (
              <div className="p-3 rounded-lg border border-accentRed/30 bg-accentRed/5 flex items-center gap-2 text-sm text-accentRed">
                <AlertTriangle className="w-4 h-4 shrink-0" />
                OOM: {result.memoryPerGpu.toFixed(1)} GB/GPU exceeds {result.usableMemoryGb.toFixed(1)} GB usable, so there is no timing estimate
              </div>
            )}
            {result.topologyValid && result.tpCrossesNodes && (
              <div className="p-3 rounded-lg border border-accentRed/30 bg-accentRed/5 flex items-center gap-2 text-sm text-accentRed">
                <AlertTriangle className="w-4 h-4 shrink-0" />
                No estimate: TP={config.tpDegree} is wider than a node ({config.gpusPerNode} GPU{config.gpusPerNode === 1 ? '' : 's'} per node), and this simulator does not model cross-node tensor-parallel traffic. Keep TP at or below GPUs/node.
              </div>
            )}
            {!(result.topologyValid && result.batchSplitsEvenly) && (
              <div className="p-3 rounded-lg border border-accentRed/30 bg-accentRed/5 flex items-center gap-2 text-sm text-accentRed">
                <AlertTriangle className="w-4 h-4 shrink-0" />
                {result.topologyValid
                  ? `No estimate: a global batch of ${config.batchSize} does not split into whole samples over DP=${result.dpDegree}. Raise the batch to a multiple of ${result.dpDegree} or lower the DP degree.`
                  : `No estimate: ${config.numGpus} GPUs do not divide into TP=${config.tpDegree} × PP=${config.ppDegree} groups.`}
              </div>
            )}

            {result.estimateValid && (<>
            {/* Time breakdown bar */}
            <div className="p-5 rounded-xl border border-border bg-surface/80">
              <h3 className="text-xs font-mono text-textTertiary uppercase mb-4">Iteration Time Breakdown</h3>
              <div className="flex h-10 rounded-lg overflow-hidden mb-3">
                <div
                  className="bg-accentBlue/60 flex items-center justify-center overflow-hidden whitespace-nowrap text-[10px] font-mono text-textPrimary"
                  style={{ width: `${Math.max(5, (result.computeTimeMs / result.iterTimeMs) * 100)}%` }}
                  title={`Compute: ${result.computeTimeMs.toFixed(1)}ms`}
                >
                  {labelFits((result.computeTimeMs / result.iterTimeMs) * 100) && 'Compute'}
                </div>
                {result.allreduceTimeMs > 0 && (
                  <div
                    className="bg-accentAmber/60 flex items-center justify-center overflow-hidden whitespace-nowrap text-[10px] font-mono text-textPrimary"
                    style={{ width: `${Math.max(5, result.commOverheadPct)}%` }}
                    title={`AllReduce: ${result.allreduceTimeMs.toFixed(1)}ms`}
                  >
                    {labelFits(result.commOverheadPct) && 'AllReduce'}
                  </div>
                )}
                {result.pipelineBubblePct > 0 && (
                  <div
                    className="bg-accentRed/40 flex items-center justify-center overflow-hidden whitespace-nowrap text-[10px] font-mono text-textPrimary"
                    style={{ width: `${Math.max(5, (result.bubbleTimeMs / result.iterTimeMs) * 100)}%` }}
                    title={`Pipeline bubble: ${result.pipelineBubblePct.toFixed(1)}%`}
                  >
                    {labelFits((result.bubbleTimeMs / result.iterTimeMs) * 100) && 'Bubble'}
                  </div>
                )}
              </div>
              <div className="text-xs font-mono text-textTertiary">
                Total: {result.iterTimeMs.toFixed(1)} ms/iter | Compute: {result.computeTimeMs.toFixed(1)} ms | Comm: {result.allreduceTimeMs.toFixed(1)} ms raw, {result.exposedCommMs.toFixed(1)} ms exposed
                {result.pipelineBubblePct > 0 && ` | Bubble: ${result.bubbleTimeMs.toFixed(1)} ms (${result.pipelineBubblePct.toFixed(1)}% of pipeline time)`}
              </div>
            </div>

            {/* Key metrics grid */}
            <div className="grid grid-cols-2 sm:grid-cols-4 gap-3">
              {[
                {
                  label: 'Throughput',
                  value: result.tokensPerSec > 1e6
                    ? `${(result.tokensPerSec / 1e6).toFixed(1)}M`
                    : result.tokensPerSec > 1e3
                    ? `${(result.tokensPerSec / 1e3).toFixed(0)}K`
                    : result.tokensPerSec.toFixed(0),
                  unit: 'tok/s',
                  color: 'text-accentGreen',
                },
                {
                  label: 'Effective MFU',
                  value: `${result.mfuEffective.toFixed(1)}`,
                  unit: '%',
                  color: result.mfuEffective > 40 ? 'text-accentGreen' : result.mfuEffective > 20 ? 'text-accentAmber' : 'text-accentRed',
                },
                {
                  label: 'Comm Overhead',
                  value: `${result.commOverheadPct.toFixed(0)}`,
                  unit: '%',
                  color: result.commOverheadPct < 20 ? 'text-accentGreen' : result.commOverheadPct < 40 ? 'text-accentAmber' : 'text-accentRed',
                },
                {
                  label: 'Memory/GPU',
                  value: `${result.memoryPerGpu.toFixed(1)}`,
                  unit: `/ ${result.usableMemoryGb.toFixed(1)} GB usable`,
                  color: result.fitsInMemory ? 'text-accentGreen' : 'text-accentRed',
                },
              ].map(m => (
                <div key={m.label} className="p-4 rounded-xl border border-border bg-surface/50 text-center">
                  <div className={clsx("text-2xl font-bold font-mono", m.color)}>{m.value}</div>
                  <div className="text-[10px] text-textTertiary">{m.unit}</div>
                  <div className="text-[10px] text-textTertiary uppercase mt-1">{m.label}</div>
                </div>
              ))}
            </div>

            {/* Reliability + Training time */}
            <div className="grid grid-cols-1 sm:grid-cols-3 gap-3">
              <div className="p-4 rounded-xl border border-border bg-surface/50">
                <div className="text-[10px] font-mono text-textTertiary uppercase mb-2">Cluster MTBF</div>
                <div className={clsx("text-lg font-bold font-mono",
                  result.clusterMtbfHours > 24 ? "text-accentGreen" : result.clusterMtbfHours > 4 ? "text-accentAmber" : "text-accentRed"
                )}>
                  {result.clusterMtbfHours.toFixed(1)} hrs
                </div>
                <div className="text-[10px] text-textTertiary mt-1">
                  Checkpoint every {formatInterval(result.checkpointIntervalMin)} ({result.checkpointSizeGb.toFixed(0)} GB)
                </div>
              </div>
              <div className="p-4 rounded-xl border border-border bg-surface/50">
                <div className="text-[10px] font-mono text-textTertiary uppercase mb-2">Gradient AllReduce</div>
                <div className="text-lg font-bold font-mono text-textPrimary">
                  {result.gradientSizeGb.toFixed(1)} GB
                </div>
                <div className="text-[10px] text-textTertiary mt-1">
                  via {numNodes > 1 ? config.interConnect.name : config.intraConnect.name} ({result.allreduceTimeMs.toFixed(1)} ms)
                </div>
              </div>
              <div className="p-4 rounded-xl border border-border bg-surface/50">
                <div className="text-[10px] font-mono text-textTertiary uppercase mb-2">Training Time (1T tokens)</div>
                <div className="text-lg font-bold font-mono text-textPrimary">
                  {formatDuration(result.trainingTimeDays)}
                </div>
                <div className="text-[10px] text-textTertiary mt-1">
                  {result.tokensPerSec.toFixed(0)} tok/s sustained
                </div>
              </div>
            </div>

            </>)}

            {/* What-if insights */}
            <div className="p-4 rounded-xl border border-border bg-surface/50">
              <h3 className="text-xs font-mono text-textTertiary uppercase mb-3">Diagnosis</h3>
              <div className="space-y-2 text-sm text-textSecondary">
                {/* Constraint violations */}
                {result.tpCrossesNodes && (
                  <p className="flex items-start gap-2">
                    <span className="text-accentRed font-bold shrink-0">!!</span>
                    TP={config.tpDegree} exceeds GPUs/node={config.gpusPerNode}. Tensor parallelism across nodes
                    puts each layer's activation collectives on the inter-node fabric, a cost this simulator does not model. Keep TP within one node.
                  </p>
                )}
                {config.numGpus % (config.tpDegree * config.ppDegree) !== 0 && (
                  <p className="flex items-start gap-2">
                    <span className="text-accentRed font-bold shrink-0">!!</span>
                    Invalid config: {config.numGpus} GPUs is not divisible by TP={config.tpDegree} × PP={config.ppDegree} = {config.tpDegree * config.ppDegree}.
                    DP degree would be fractional.
                  </p>
                )}
                {result.estimateValid && result.commOverheadPct > 30 && (
                  <p className="flex items-start gap-2">
                    <span className="text-accentRed font-bold shrink-0">!</span>
                    Communication-bound: AllReduce takes {result.commOverheadPct.toFixed(0)}% of iteration time.
                    Try increasing TP degree (reduces DP degree and gradient size) or use gradient compression.
                  </p>
                )}
                {result.estimateValid && result.pipelineBubblePct > 15 && (
                  <p className="flex items-start gap-2">
                    <span className="text-accentAmber font-bold shrink-0">!</span>
                    Pipeline bubble at {result.pipelineBubblePct.toFixed(0)}%: {result.numMicrobatches} microbatch{result.numMicrobatches === 1 ? '' : 'es'} over {config.ppDegree} stages.
                    {remedy
                      ? ` ${remedy.change === 'pp' ? `PP=${remedy.value}` : `A global batch of ${remedy.value}`} still fits and cuts it to ${remedy.bubblePct.toFixed(0)}%.`
                      : ` No smaller PP or larger batch offered here keeps a valid estimate (batch split, topology and memory), so changing PP or the batch alone does not lower it here; real schedulers also add microbatches (interleaved 1F1B).`}
                  </p>
                )}
                {result.topologyValid && !result.fitsInMemory && (
                  <p className="flex items-start gap-2">
                    <span className="text-accentRed font-bold shrink-0">!</span>
                    Model does not fit. Increase TP degree, enable activation recomputation, or use ZeRO-3.
                  </p>
                )}
                {result.estimateValid && result.mfuEffective < 30 && result.commOverheadPct < 20 && (
                  <p className="flex items-start gap-2">
                    <span className="text-accentAmber font-bold shrink-0">!</span>
                    Low MFU ({result.mfuEffective.toFixed(0)}%) despite low comm overhead. Check batch size, kernel efficiency, or data loading pipeline.
                  </p>
                )}
                {result.estimateValid && result.commOverheadPct <= 30 && result.pipelineBubblePct <= 15 && result.fitsInMemory && result.mfuEffective >= 30 && (
                  <p className="flex items-start gap-2">
                    <span className="text-accentGreen font-bold shrink-0">✓</span>
                    Configuration looks healthy. MFU: {result.mfuEffective.toFixed(1)}%, Comm: {result.commOverheadPct.toFixed(0)}%, Memory: {result.memoryPerGpu.toFixed(1)}/{result.usableMemoryGb.toFixed(1)} GB usable.
                  </p>
                )}
                {result.clusterMtbfHours < 4 && (
                  <p className="flex items-start gap-2">
                    <span className="text-accentAmber font-bold shrink-0">!</span>
                    MTBF is only {result.clusterMtbfHours.toFixed(1)} hours. Expect ~{Math.ceil(24 / result.clusterMtbfHours)} failures/day. Checkpoint aggressively (every {formatInterval(result.checkpointIntervalMin)}).
                  </p>
                )}
              </div>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
