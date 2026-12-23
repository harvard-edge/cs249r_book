/**
 * Single-source-of-truth contracts for the simulator and napkin calculator.
 *
 * 2026-12-17 (SSOT audit L1-1, L1-2, L1-3, L1-4, L5-A01, L5-A02, L5-A05,
 * L5-A07): the export carried NVLink's bidirectional total (H100: 900 GB/s)
 * into a ring formula that needs the one-way rate, the simulator kept the
 * previous device's link when the accelerator changed, the GPU MTBF was a
 * hand-typed 10,000 h, checkpoints were timed across the training network,
 * OOM compared decimal GB against a GiB label, the OOM text named a 70 percent
 * limit while the check applied 80 percent, and the KV-cache calculator
 * multiplied by query heads instead of KV heads.
 */
import { describe, it, expect } from 'vitest';
import { render, screen, fireEvent } from '@testing-library/react';
import NapkinCalc from '@/components/NapkinCalc';
import {
  CHECKPOINT_STORAGE, FORMULAS, GPU_MTBF_HOURS, HARDWARE_SPECS, INTERCONNECTS,
  MODEL_CONFIGS, intraNodeLinkFor,
} from '@/lib/hardware';
import { simulate, SimConfig, USABLE_MEMORY_FRACTION } from '@/lib/simulator';

const llama70b = MODEL_CONFIGS.find(m => m.name === 'Llama-2-70B')!;
const h100 = HARDWARE_SPECS.find(h => h.mlsysim === 'Hardware.Cloud.H100')!;
const ib = INTERCONNECTS.find(i => i.name === 'InfiniBand NDR')!;

const base: SimConfig = {
  model: llama70b,
  hardware: h100,
  numGpus: 64,
  gpusPerNode: 8,
  intraConnect: intraNodeLinkFor(h100)!,
  interConnect: ib,
  batchSize: 1024,
  seqLen: 2048,
  precision: 2,
  mfu: 0.4,
  tpDegree: 8,
  ppDegree: 1,
};

describe('interconnect direction', () => {
  it('exports the one-way rate, halving a bidirectional total', () => {
    for (const ic of INTERCONNECTS) {
      const expected = ic.quoted_as === 'bidirectional_total' ? ic.quoted_gbs / 2 : ic.quoted_gbs;
      expect(ic.bandwidth_gbs, ic.name).toBe(expected);
    }
    expect(INTERCONNECTS.find(i => i.name === 'NVLink H100')!.bandwidth_gbs).toBe(450);
  });

  it('binds each accelerator to its own NVLink entry by registry reference', () => {
    for (const hw of HARDWARE_SPECS) {
      const link = intraNodeLinkFor(hw);
      if (link) expect(link.mlsysim, hw.name).toBe(hw.mlsysim);
    }
    // Devices without a recorded NVLink get none, never a borrowed one.
    expect(intraNodeLinkFor(HARDWARE_SPECS.find(h => h.mlsysim === 'Hardware.Cloud.MI300X')!)).toBeUndefined();
    expect(intraNodeLinkFor(HARDWARE_SPECS.find(h => h.mlsysim === 'Hardware.Cloud.TPUv5p')!)).toBeUndefined();
  });

  it('times a single-node ring AllReduce at the one-way NVLink rate', () => {
    const r = simulate({ ...base, numGpus: 8, tpDegree: 1, ppDegree: 1 });
    const grad = FORMULAS.model_memory_gb(llama70b.params_b, 2);
    expect(r.allreduceTimeMs).toBeCloseTo(FORMULAS.allreduce_time_ms(grad, 450, 8), 6);
    expect(r.allreduceTimeMs).toBeCloseTo(544.44, 2);
  });
});

describe('memory fit', () => {
  it('compares decimal GB against the exact capacity and reports the limit it applies', () => {
    const r = simulate(base);
    expect(r.usableMemoryGb).toBeCloseTo((h100.memory_bytes / 1e9) * USABLE_MEMORY_FRACTION, 9);
    expect(r.fitsInMemory).toBe(r.memoryPerGpu < r.usableMemoryGb);
  });
});

describe('reliability and checkpoints', () => {
  it('takes per-GPU MTBF from MLSysIM', () => {
    expect(GPU_MTBF_HOURS).toBe(50000);
    expect(simulate(base).clusterMtbfHours).toBeCloseTo(50000 / 64, 9);
  });

  it('writes checkpoints to storage, not across the training fabric', () => {
    const r = simulate(base);
    const nodes = Math.ceil(base.numGpus / base.gpusPerNode);
    const rate = Math.min(nodes * CHECKPOINT_STORAGE.local_stage_per_node_gbs, CHECKPOINT_STORAGE.durable_write_gbs);
    expect(r.checkpointWriteGbs).toBe(rate);
    const writeMin = r.checkpointSizeGb / rate / 60;
    expect(r.checkpointIntervalMin).toBeCloseTo(Math.sqrt(2 * writeMin * r.clusterMtbfHours * 60), 9);
    // Changing the network leaves the checkpoint interval unchanged.
    const slowNet = simulate({ ...base, interConnect: INTERCONNECTS.find(i => i.name === 'Ethernet 100GbE')! });
    expect(slowNet.checkpointIntervalMin).toBe(r.checkpointIntervalMin);
  });
});

describe('KV cache', () => {
  it('sizes the cache by KV heads from the registry model', () => {
    expect(llama70b.kv_heads).toBe(8);
    render(<NapkinCalc defaultOpen />);
    fireEvent.click(screen.getByRole('button', { name: 'KV Cache Size' }));
    const headDim = llama70b.hidden_dim / llama70b.heads;
    const mb = FORMULAS.kv_cache_mb(llama70b.layers, llama70b.kv_heads, headDim, 2048, 1, 2);
    expect(screen.getByText(`${mb.toFixed(0)} MB`)).toBeTruthy();
  });
});
