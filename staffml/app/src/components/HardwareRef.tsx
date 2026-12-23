"use client";

import { useState } from "react";
import { ChevronDown, ChevronRight, Cpu } from "lucide-react";
import clsx from "clsx";
import { HARDWARE_SPECS, INTERCONNECTS, LATENCY_HIERARCHY } from "@/lib/hardware";

export default function HardwareRef({ defaultOpen = false }: { defaultOpen?: boolean }) {
  const [open, setOpen] = useState(defaultOpen);
  const [activeTab, setActiveTab] = useState<'specs' | 'latency' | 'interconnects'>('specs');

  return (
    <div className="border-t border-border">
      <button
        onClick={() => setOpen(!open)}
        className="w-full flex items-center justify-between px-4 py-2 text-[10px] font-mono text-textTertiary uppercase tracking-widest hover:text-textSecondary transition-colors"
      >
        <span className="flex items-center gap-1.5">
          <Cpu className="w-3 h-3" /> Hardware Reference
        </span>
        {open ? <ChevronDown className="w-3 h-3" /> : <ChevronRight className="w-3 h-3" />}
      </button>

      {open && (
        <div className="px-4 pb-4">
          {/* Tabs */}
          <div className="flex items-center gap-1 mb-3">
            {(['specs', 'latency', 'interconnects'] as const).map(tab => (
              <button
                key={tab}
                onClick={() => setActiveTab(tab)}
                className={clsx(
                  "px-2 py-1 rounded text-[10px] font-mono capitalize transition-all",
                  activeTab === tab
                    ? "bg-accentBlue/10 text-accentBlue"
                    : "text-textTertiary hover:text-textSecondary"
                )}
              >
                {tab}
              </button>
            ))}
          </div>

          {activeTab === 'specs' && (
            <div className="space-y-1 max-h-48 overflow-y-auto">
              {HARDWARE_SPECS.map(hw => (
                <div key={hw.name} className="flex flex-wrap items-center justify-between gap-x-2 text-[11px] font-mono py-1 border-b border-border/50 last:border-0">
                  {/* Wrap the specs under the name on narrow panels rather than truncate the name. */}
                  <span className="text-textPrimary whitespace-nowrap">{hw.name}</span>
                  <div className="flex items-center gap-3 text-textSecondary shrink-0 ml-auto">
                    <span title={hw.compute_basis === 'listed' ? undefined : `MLSysIM ${hw.compute_basis}`}>
                      {formatRate(hw.compute_tflops, hw.compute_unit)} {hw.compute_unit}
                      {hw.compute_basis !== 'listed' && <span className="text-textTertiary">{hw.compute_basis === 'estimate' ? ' est.' : ' assumed'}</span>}
                    </span>
                    <span>{formatBandwidth(hw.bandwidth_tbs)}</span>
                    <span>{formatMemory(hw.memory_gb)}</span>
                    <span>{hw.tdp_w}W</span>
                  </div>
                </div>
              ))}
            </div>
          )}

          {activeTab === 'latency' && (
            <div className="space-y-1">
              {LATENCY_HIERARCHY.map(l => (
                <div key={l.operation} className="flex items-center justify-between text-[11px] font-mono py-1 border-b border-border/50 last:border-0">
                  <span className="text-textPrimary">{l.operation}</span>
                  <div className="flex items-center gap-3 text-textSecondary">
                    <span>{formatLatency(l.latency_ns)}</span>
                    <span className="text-textTertiary w-24 whitespace-nowrap text-right">{l.human_scale}</span>
                  </div>
                </div>
              ))}
            </div>
          )}

          {activeTab === 'interconnects' && (
            <div className="space-y-1">
              {INTERCONNECTS.map(ic => (
                <div key={ic.name} className="flex items-center justify-between text-[11px] font-mono py-1 border-b border-border/50 last:border-0">
                  <span className="text-textPrimary">{ic.name}</span>
                  <div className="flex items-center gap-3 text-textSecondary">
                    <span title={ic.quoted_as === 'bidirectional_total' ? `${ic.quoted_gbs} GB/s both directions combined` : undefined}>
                      {ic.bandwidth_gbs} GB/s each way
                    </span>
                    <span>{ic.latency_us} µs</span>
                  </div>
                </div>
              ))}
            </div>
          )}

          <div className="mt-2 text-[10px] text-textTertiary italic">
            Source: MLSysIM hardware, systems, and model registries
          </div>
        </div>
      )}
    </div>
  );
}

// Integer formats count operations (TOPS); floating-point formats count
// FLOPs (TFLOP/s). A bare "T" named neither (2026-12-18, Codex re-audit N19).
export function formatRate(tera: number, format: string): string {
  const unit = /^(MX)?INT/i.test(format) ? 'OPS' : 'FLOP/s';
  if (tera >= 1) return `${tera} T${unit}`;
  if (tera >= 0.001) return `${+(tera * 1000).toPrecision(3)} G${unit}`;
  return `${+(tera * 1e6).toPrecision(3)} M${unit}`;
}

function formatBandwidth(tbs: number): string {
  if (tbs >= 1) return `${tbs} TB/s`;
  if (tbs >= 0.001) return `${Math.round(tbs * 1000)} GB/s`;
  return `${Math.round(tbs * 1e6)} MB/s`;
}

function formatMemory(gb: number): string {
  if (gb >= 1) return `${gb} GB`;
  if (gb >= 0.001) return `${Math.round(gb * 1000)} MB`;
  return `${Math.round(gb * 1e6)} KB`;
}

function formatLatency(ns: number): string {
  if (ns >= 1e6) return `${(ns / 1e6).toFixed(0)} ms`;
  if (ns >= 1e3) return `${(ns / 1e3).toFixed(0)} µs`;
  return `${Number(ns.toPrecision(3))} ns`;
}
