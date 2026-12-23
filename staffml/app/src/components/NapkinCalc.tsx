"use client";

import { useState } from "react";
import { Calculator, ChevronDown, ChevronRight } from "lucide-react";
import clsx from "clsx";
import { HARDWARE_SPECS, INTERCONNECTS, FORMULAS, MODEL_CONFIGS, intraNodeLinkFor } from "@/lib/hardware";
import { GITHUB_REPO_URL } from "@/lib/env";
import { formatDuration } from "@/lib/simulator";

// AllReduce crosses the interconnect, not the GPU's own HBM. Node size and
// link choice follow the simulator's convention (8 GPUs/node, the selected
// device's own NVLink within a node, InfiniBand between nodes). A device
// whose intra-node link MLSysIM does not record gets no AllReduce estimate
// rather than a borrowed link (final audit 2026-12-18).
//
// Deliberately simpler than lib/simulator.ts, which also applies a
// hierarchical-AllReduce bandwidth multiplier (an intra-node reduce shrinks
// the message by gpusPerNode before it crosses the network). A napkin
// estimate uses the raw link rate, so this reads ~8x slower than /simulator
// for the same multi-node config -- an upper bound, not a contradiction.
const GPUS_PER_NODE = 8;
// bandwidth_gbs is the one-way rate, which is what each rank's ring transfer sees.
const INTER_NODE_LINK = INTERCONNECTS.find(i => i.name === 'InfiniBand NDR')!;

// KV-cache defaults come from the 70B reference model in MLSysIM. Its
// grouped-query attention stores K and V for kv_heads, not for every query head.
const KV_DEFAULT_MODEL = MODEL_CONFIGS.find(m => m.name === 'Llama-2-70B') ?? MODEL_CONFIGS[0];

type CalcMode = 'model_memory' | 'training_time' | 'allreduce' | 'ridge_point' | 'kv_cache';

const CALC_MODES: { id: CalcMode; label: string; desc: string }[] = [
  { id: 'model_memory', label: 'Model Memory', desc: 'How much memory does the model need?' },
  { id: 'training_time', label: 'Training Time', desc: 'How long to train on N GPUs?' },
  { id: 'allreduce', label: 'AllReduce Time', desc: 'Communication overhead for gradients' },
  { id: 'ridge_point', label: 'Ridge Point', desc: 'Where compute meets bandwidth' },
  { id: 'kv_cache', label: 'KV Cache Size', desc: 'Inference memory for attention' },
];

export default function NapkinCalc({ defaultOpen = false }: { defaultOpen?: boolean }) {
  const [open, setOpen] = useState(defaultOpen);
  const [mode, setMode] = useState<CalcMode>('model_memory');

  // Inputs
  const [paramsB, setParamsB] = useState('70');
  const bytesPerParam = '2';
  const [tokensT, setTokensT] = useState('1');
  const [numGpus, setNumGpus] = useState('64');
  const [mfu, setMfu] = useState('0.4');
  const [hwIdx, setHwIdx] = useState(0);
  const [layers, setLayers] = useState(String(KV_DEFAULT_MODEL.layers));
  const [kvHeads, setKvHeads] = useState(String(KV_DEFAULT_MODEL.kv_heads));
  const [headDim, setHeadDim] = useState(String(KV_DEFAULT_MODEL.hidden_dim / KV_DEFAULT_MODEL.heads));
  const [seqLen, setSeqLen] = useState('2048');
  const batch = '1';

  const hw = HARDWARE_SPECS.filter(h => h.tier === 'cloud')[hwIdx] || HARDWARE_SPECS[0];
  const cloudGpus = HARDWARE_SPECS.filter(h => h.tier === 'cloud');

  const COUNT_FIELDS = ['GPUs', 'layers', 'KV heads', 'head dim', 'seq len', 'batch'];
  const compute = () => {
    // Parse each field whole: parseInt("1.5") gave 1 and `|| 1` turned 0 into
    // 1, so invalid inputs printed numbers (2026-12-18, Codex re-audit N7).
    // A field that is empty, nonfinite, or out of range yields null and the
    // mode that needs it shows no estimate.
    const num = (v: string, min = 0, max = Infinity) => {
      const x = Number(v.trim());
      return v.trim() !== '' && Number.isFinite(x) && x > min && x <= max ? x : null;
    };
    // A count must be written as a whole number ("64", "1e2", "1.5e1"):
    // checking only Number(v) let "1.00000000000000001" round to 1 first
    // (2026-12-18 second re-audit F12).
    const whole = (v: string) => {
      const m = v.trim().match(/^(\d+)(?:\.(\d+))?(?:e\+?(\d+))?$/i);
      if (!m || (m[2] && m[2].length > Number(m[3] ?? 0))) return null;
      const x = num(v);
      return x !== null && Number.isSafeInteger(x) ? x : null;
    };
    const p = num(paramsB);
    const bpp = num(bytesPerParam);
    const t = num(tokensT); // trillions, per the "Tokens (T)" label
    const g = whole(numGpus);
    const m = num(mfu, 0, 1);
    const l = whole(layers);
    const h = whole(kvHeads);
    const hd = whole(headDim);
    const s = whole(seqLen);
    const b = whole(batch);
    const invalid = (fields: Record<string, number | null>) => {
      const bad = Object.entries(fields).filter(([, v]) => v === null).map(([k]) => k);
      if (!bad.length) return null;
      const notes = [
        bad.some(k => COUNT_FIELDS.includes(k)) ? 'counts are whole numbers' : '',
        bad.includes('MFU') ? 'MFU is at most 1' : '',
      ].filter(Boolean);
      return {
        result: 'check inputs',
        detail: `Enter a positive value for ${bad.join(', ')}${notes.length ? ` (${notes.join('; ')})` : ''}`,
      };
    };

    switch (mode) {
      case 'model_memory': {
        const bad = invalid({ params: p, 'bytes/param': bpp });
        if (bad || p === null || bpp === null) return bad!;
        const mem = FORMULAS.model_memory_gb(p, bpp);
        return { result: `${mem.toFixed(1)} GB`, detail: `${p}B params × ${bpp} bytes = ${mem.toFixed(1)} GB` };
      }
      case 'training_time': {
        const bad = invalid({ params: p, tokens: t, GPUs: g, MFU: m });
        if (bad || p === null || t === null || g === null || m === null) return bad!;
        // training_flops() takes tokens_b in BILLIONS; this input is trillions.
        const flops = FORMULAS.training_flops(p, t * 1000);
        const days = FORMULAS.training_time_days(flops, hw.compute_tflops, g, m);
        return {
          // Shared with the simulator: one decimal day showed a 49-minute run
          // as "0.0 days" (2026-12-18 final whole-branch audit).
          result: formatDuration(days),
          detail: `6 × ${p}B × ${t}T = ${(flops / 1e21).toFixed(1)}e21 FLOP | ${g}× ${hw.name.split(' ')[1]} @ ${(m * 100).toFixed(0)}% MFU`,
        };
      }
      case 'allreduce': {
        const bad = invalid({ params: p, 'bytes/param': bpp, GPUs: g });
        if (bad || p === null || bpp === null || g === null) return bad!;
        const gradSize = FORMULAS.model_memory_gb(p, bpp);
        const intraLink = intraNodeLinkFor(hw);
        if (!intraLink) {
          return {
            result: 'not modeled',
            detail: `MLSysIM records no NVLink-class node link for ${hw.name}, so this estimate would borrow another device's interconnect`,
          };
        }
        const link = g > GPUS_PER_NODE ? INTER_NODE_LINK : intraLink;
        const time = FORMULAS.allreduce_time_ms(gradSize, link.bandwidth_gbs, g);
        return {
          result: `${time.toFixed(1)} ms`,
          detail: `${gradSize.toFixed(1)} GB gradients across ${g} GPUs via ring AllReduce | ${link.name} @ ${link.bandwidth_gbs} GB/s`,
        };
      }
      case 'ridge_point': {
        const ridge = FORMULAS.ridge_point(hw.compute_tflops, hw.bandwidth_tbs);
        return {
          result: `${ridge.toFixed(0)} Ops/Byte`,
          detail: `${hw.compute_tflops} TFLOPS / ${hw.bandwidth_tbs} TB/s on ${hw.name}`,
        };
      }
      case 'kv_cache': {
        const bad = invalid({ layers: l, 'KV heads': h, 'head dim': hd, 'seq len': s, batch: b, 'bytes/param': bpp });
        if (bad || l === null || h === null || hd === null || s === null || b === null || bpp === null) return bad!;
        const cache = FORMULAS.kv_cache_mb(l, h, hd, s, b, bpp);
        return {
          result: `${cache.toFixed(0)} MB`,
          detail: `2 × ${l} layers × ${h} KV heads × ${hd}d × ${s} seq × ${b} batch × ${bpp}B`,
        };
      }
    }
  };

  // Finite inputs can still overflow (1e308 B params); show no estimate rather
  // than "Infinity ms" (2026-12-18 second re-audit F12).
  const raw = compute();
  const output = raw && /Infinity|NaN/.test(`${raw.result} ${raw.detail}`)
    ? { result: 'check inputs', detail: 'These inputs overflow the estimate; use realistic magnitudes' }
    : raw;

  return (
    <div className="border-t border-border">
      <button
        onClick={() => setOpen(!open)}
        className="w-full flex items-center justify-between px-4 py-2 text-[10px] font-mono text-textTertiary uppercase tracking-widest hover:text-textSecondary transition-colors"
      >
        <span className="flex items-center gap-1.5">
          <Calculator className="w-3 h-3" /> Napkin Calculator
        </span>
        {open ? <ChevronDown className="w-3 h-3" /> : <ChevronRight className="w-3 h-3" />}
      </button>

      {open && (
        <div className="px-4 pb-4">
          {/* Mode tabs */}
          <div className="flex flex-wrap gap-1 mb-3">
            {CALC_MODES.map(c => (
              <button
                key={c.id}
                onClick={() => setMode(c.id)}
                className={clsx(
                  "px-2 py-1 rounded text-[9px] font-mono transition-all",
                  mode === c.id ? "bg-accentBlue/10 text-accentBlue" : "text-textTertiary hover:text-textSecondary"
                )}
              >
                {c.label}
              </button>
            ))}
          </div>

          {/* Inputs */}
          <div className="space-y-2 mb-3">
            {(mode === 'model_memory' || mode === 'training_time' || mode === 'allreduce') && (
              <div className="flex items-center gap-2">
                <label className="text-[9px] text-textTertiary w-16">Params (B)</label>
                <input value={paramsB} onChange={e => setParamsB(e.target.value)}
                  className="flex-1 bg-background border border-border rounded px-2 py-1 text-xs font-mono text-textPrimary focus:outline-none focus:border-accentBlue/50" />
              </div>
            )}
            {(mode === 'training_time' || mode === 'allreduce' || mode === 'ridge_point') && (
              <div className="flex items-center gap-2">
                <label className="text-[9px] text-textTertiary w-16">Hardware</label>
                <select value={hwIdx} onChange={e => setHwIdx(Number(e.target.value))}
                  className="flex-1 bg-background border border-border rounded px-2 py-1 text-xs font-mono text-textPrimary focus:outline-none">
                  {cloudGpus.map((h, i) => <option key={h.name} value={i}>{h.name.replace('NVIDIA ', '')}</option>)}
                </select>
              </div>
            )}
            {(mode === 'training_time' || mode === 'allreduce') && (
              <div className="flex items-center gap-2">
                <label className="text-[9px] text-textTertiary w-16">GPUs</label>
                <input value={numGpus} onChange={e => setNumGpus(e.target.value)}
                  className="flex-1 bg-background border border-border rounded px-2 py-1 text-xs font-mono text-textPrimary focus:outline-none focus:border-accentBlue/50" />
              </div>
            )}
            {mode === 'training_time' && (
              <>
                <div className="flex items-center gap-2">
                  <label className="text-[9px] text-textTertiary w-16">Tokens (T)</label>
                  <input value={tokensT} onChange={e => setTokensT(e.target.value)}
                    className="flex-1 bg-background border border-border rounded px-2 py-1 text-xs font-mono text-textPrimary focus:outline-none focus:border-accentBlue/50" />
                </div>
                <div className="flex items-center gap-2">
                  <label className="text-[9px] text-textTertiary w-16">MFU</label>
                  <input value={mfu} onChange={e => setMfu(e.target.value)}
                    className="flex-1 bg-background border border-border rounded px-2 py-1 text-xs font-mono text-textPrimary focus:outline-none focus:border-accentBlue/50" />
                </div>
              </>
            )}
            {mode === 'kv_cache' && (
              <>
                <div className="flex items-center gap-2">
                  <label className="text-[9px] text-textTertiary w-16">Layers</label>
                  <input value={layers} onChange={e => setLayers(e.target.value)}
                    className="flex-1 bg-background border border-border rounded px-2 py-1 text-xs font-mono text-textPrimary focus:outline-none focus:border-accentBlue/50" />
                </div>
                <div className="flex items-center gap-2">
                  <label className="text-[9px] text-textTertiary w-16">KV heads</label>
                  <input value={kvHeads} onChange={e => setKvHeads(e.target.value)}
                    className="flex-1 bg-background border border-border rounded px-2 py-1 text-xs font-mono text-textPrimary focus:outline-none focus:border-accentBlue/50" />
                </div>
                <div className="flex items-center gap-2">
                  <label className="text-[9px] text-textTertiary w-16">Head dim</label>
                  <input value={headDim} onChange={e => setHeadDim(e.target.value)}
                    className="flex-1 bg-background border border-border rounded px-2 py-1 text-xs font-mono text-textPrimary focus:outline-none focus:border-accentBlue/50" />
                </div>
                <div className="flex items-center gap-2">
                  <label className="text-[9px] text-textTertiary w-16">Seq len</label>
                  <input value={seqLen} onChange={e => setSeqLen(e.target.value)}
                    className="flex-1 bg-background border border-border rounded px-2 py-1 text-xs font-mono text-textPrimary focus:outline-none focus:border-accentBlue/50" />
                </div>
              </>
            )}
          </div>

          {/* Result */}
          <div className="p-3 rounded-lg bg-background border border-accentBlue/20">
            <div className="text-lg font-bold font-mono text-accentBlue">{output.result}</div>
            <div className="text-[10px] font-mono text-textTertiary mt-1">{output.detail}</div>
          </div>

          <div className="mt-2 text-[9px] text-textTertiary/60 italic">
            Formulas from{" "}
            <a
              href={`${GITHUB_REPO_URL}/blob/dev/mlsysim/docs/laws-explained.qmd`}
              target="_blank"
              rel="noopener noreferrer"
              className="underline decoration-dotted underline-offset-2 hover:text-textSecondary"
            >
              mlsysim
            </a>
            {/* TODO: swap to https://mlsysbook.ai/mlsysim/laws-explained.html
                once the mlsysim Quarto site is deployed to production.
                GitHub source is the durable fallback — always live. */}
          </div>
        </div>
      )}
    </div>
  );
}
