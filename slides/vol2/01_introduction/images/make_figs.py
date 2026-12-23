#!/usr/bin/env python3
"""Data plots and diagrams for Volume II, Lecture 1 (Introduction).

Every value is from the rendered chapter (Volume II, Introduction) unless noted:
  - Hook, scale-out bars, and synthesis (Sec. 1.5.5, Example 1.1): the 175B
    reference job on 1,024 and 8,192 H100s, read from the MLSysIM scenarios
    the chapter uses. Modeled step 8.93 s and 1.79 s; compute 7.25 and
    0.906 s; exposed exchanges 1.09 and 0.28 s; pipeline bubble 0.60 s at both.
  - Growth decomposition (Sec. 1.1, figure 1b): fitted here from MLSysIM's
    copy of Epoch AI's notable-model records (132 standalone runs, 2012
    through September 2026, that report count and duration): compute 4.0x
    per year = count 1.7x x duration 1.4x x delivered rate per accelerator
    1.7x; count and duration give 60 percent of the exponent.
  - Scaling law (Sec. 1.3.3, theorem 1.1): the parameter term A / N^alpha of
    the Hoffmann et al. (2022) parametric fit, A = 406.4, alpha = 0.34, read
    from MLSysIM's Chinchilla registry. Halving it needs 2^(1/0.34) = 7.7x
    the parameters (derived).
  - IsoFLOP curves (Sec. 1.3.2, figure 9a): the same fit,
    L(N, D) = E + A/N^alpha + B/D^beta with E = 1.69, B = 410.7, beta = 0.28,
    D = C / (6N), for budgets 6e18 and 3e21 FLOPs (the paper's range) and one
    between.
  - Bandwidth (Sec. 1.2): NVLink 450 GB/s and InfiniBand NDR 50 GB/s per
    direction per accelerator, about 9x.
  - Ring traffic (Sec. 1.2.3 figure): FP32 gradient 700 GB; ring traffic
    about 2 times (FP32), about 1 times the FP32 size in FP16.
  - Communication intensity (Sec. 1.2.4): the same job per GPU, 10.3 GB and
    3.2e15 FLOPs on 1,024 GPUs (3.2e-6 B/FLOP), 10.9 GB and 4.0e14 FLOPs on
    8,192 (2.7e-5 B/FLOP); H100 with one 400 Gb/s port: 50e9 / 989e12 = 5.1e-5.
  - Llama 3 405B, Dubey et al. 2024, Table 4: 8,192 GPUs at 430 TFLOP/s per
    GPU (43 percent BF16 MFU) and 16,384 GPUs at 400 (41 percent), 16M tokens
    per batch in both.
  - Fleet Law timeline (Sec. 1.5.4, figure 15): schematic, redrawn.
  - Efficiency measures (Sec. 1.5.4): GPT-3 about 20 percent of peak, run
    average (Patterson et al. 2021); Megatron-LM 52 percent of peak on 3,072
    A100s (Narayanan et al. 2021); Llama 3 405B 41 percent MFU on 16,384 GPUs
    (Dubey et al. 2024, Table 4); Llama 3 more than 90 percent effective
    training time (Dubey et al. 2024, Sec. 3.3.4).
  - Reliability gap (Sec. 1.4.1, equation 2, figure 13): a^N; 0.999^1,000 =
    36.8 percent, 0.999^10,000 = 0.0045 percent, 0.9999^10,000 = 36.8 percent.

Run from this folder: python3 make_figs.py
"""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / 'assets' / 'kit'))
import slideplot as sp
from matplotlib.patches import FancyBboxPatch, Rectangle, Circle
plt = sp.plt
C = sp.C
out = Path(__file__).parent
C1, C1L, C1T = ('#1F407A', '#EAF1F8', '#14294E')
C2, C2L, C2T = ('#d97706', '#fef3c7', '#b45309')
C3, C3L, C3T = ('#7c3aed', '#f3e8ff', '#6d28d9')
RED, REDL = ('#dc2626', '#fee2e2')
GRAY = '#64748b'

from mlsysim import Scenarios

def _step(scn):
    """(compute, exposed exchanges, pipeline bubble, step) in modeled seconds."""
    r = scn.result
    comp, bub, step = (q.to('s').magnitude for q in (r.node_profile.latency, r.pipeline_bubble_latency, r.step_latency_total))
    return comp, step - comp - bub, bub, step
S1K, S8K = _step(Scenarios.DenseLLMPretrainingStep), _step(Scenarios.DenseLLMPretrainingStep8K)
assert [round(v, 2) for v in S1K] == [7.25, 1.09, 0.60, 8.93], 'slide text quotes Example 1.1'
assert [round(v, 2) for v in S8K] == [0.91, 0.28, 0.60, 1.79], 'slide text quotes Example 1.1'

def hook(path, k):
    fig, ax = plt.subplots(figsize=(3.6, 1.55))
    for y, lab, (comp, exch, bub, step) in [(1, '1,024 GPUs', S1K), (0, '8,192 GPUs', S8K)]:
        ax.text(-0.15, y, lab, ha='right', va='center', fontsize=12, fontweight='bold', color=C['text'])
        if y == 0 and k == 1:
            ax.text(0.15, y, '?', va='center', fontsize=17, fontweight='bold', color=C2T)
            continue
        ax.barh(y, comp, color=C1, height=0.5)
        ax.barh(y, step - comp, left=comp, color=C2, height=0.5)
        ax.text(step + 0.15, y, f'{step:.1f} s', va='center', fontsize=12, fontweight='bold', color=C['text'])
    ax.text(S1K[0] / 2, 1, 'compute', ha='center', va='center', fontsize=12, fontweight='bold', color='white')
    ax.text(S1K[3], 1.36, 'exchange and idle', ha='right', va='bottom', fontsize=11, fontweight='bold', color=C2T)
    ax.set_xlim(0, 10.6)
    ax.set_ylim(-0.45, 1.75)
    ax.set_yticks([])
    ax.set_xticks([0, 2, 4, 6, 8])
    ax.spines['left'].set_visible(False)
    ax.set_xlabel('seconds per step (modeled)', fontsize=11)
    ax.tick_params(labelsize=11)
    sp.save(fig, path)
hook(out / 'hook_step1.svg', 1)
hook(out / 'hook_step2.svg', 2)

def hook_synth(path):
    """The 8,192-GPU step alone, for the closing retrieval slide."""
    comp, exch, bub, step = S8K
    fig, ax = plt.subplots(figsize=(3.1, 1.45))
    ax.barh(0, comp, color=C1, height=0.6)
    ax.barh(0, exch, left=comp, color=C2, height=0.6)
    ax.barh(0, bub, left=comp + exch, color=C3, height=0.6)
    ax.text(comp / 2, 0.42, 'compute', ha='center', va='bottom', fontsize=15, fontweight='bold', color=C1T)
    ax.text(comp + exch / 2, -0.42, 'exchange', ha='center', va='top', fontsize=15, fontweight='bold', color=C2T)
    ax.text(comp + exch + bub / 2, 0.42, 'idle', ha='center', va='bottom', fontsize=15, fontweight='bold', color=C3T)
    ax.set_xlim(0, step)
    ax.set_ylim(-0.95, 0.95)
    ax.axis('off')
    sp.save(fig, path)
hook_synth(out / 'hook_synth.svg')
# Same fit as the chapter's TrainingComputeGrowth cell: standalone runs
# (standalone_hw_valid == 1) carrying compute, count, and hours, 2012 through
# the end of the Epoch snapshot; log-linear OLS slope per factor.
import datetime as _dt
from mlsysim.core.series_loader import load_series
def _dec_year(s):
    d = _dt.date.fromisoformat(s)
    return d.year + (d.timetuple().tm_yday - 1) / 365.25
_runs = [r for r in load_series('vol2/01_introduction/data/notable_model_training_runs.csv').entries
         if r['training_compute_flop'] and '2012' <= r['date'][:4] <= '2026'
         and r['hardware_quantity'] and r['training_time_hours'] and r['standalone_hw_valid'] == 1]
def _annual(value):
    return float(10 ** np.polyfit([_dec_year(r['date']) for r in _runs], np.log10([value(r) for r in _runs]), 1)[0])
g_compute = _annual(lambda r: r['training_compute_flop'])
g_count = _annual(lambda r: r['hardware_quantity'])
g_dur = _annual(lambda r: r['training_time_hours'])
g_rate = _annual(lambda r: r['training_compute_flop'] / (r['hardware_quantity'] * r['training_time_hours'] * 3600))
fleet_share = (np.log(g_count) + np.log(g_dur)) / np.log(g_compute)
assert len(_runs) == 132 and abs(g_count * g_dur * g_rate / g_compute - 1) < 1e-6, 'slide text quotes 132 runs'
fig, ax = plt.subplots(figsize=(4.4, 2.1))
rows = [('Training compute', g_compute, C['neutral']), ('Accelerator count', g_count, C1), ('Training duration', g_dur, C1), ('Rate per accelerator', g_rate, C['compute'])]
for i, (lab, v, col) in enumerate(rows):
    y = len(rows) - 1 - i
    ax.barh(y, np.log10(v), color=col, height=0.6)
    ax.text(-0.005, y, lab, ha='right', va='center', fontsize=13, fontweight='bold', color=C['text'])
    ax.text(np.log10(v) + 0.01, y, f'{v:.1f}× per year', va='center', fontsize=13, fontweight='bold', color=col)
ax.text(0, -0.95, f'blue bars together give {round(fleet_share * 100)}% of the growth', color=C1, fontsize=12, fontweight='bold', ha='left', va='center')
ax.set_xlim(0, 0.95)
ax.set_ylim(-1.4, 3.5)
ax.set_yticks([])
ax.set_xticks([])
ax.spines['left'].set_visible(False)
ax.spines['bottom'].set_visible(False)
sp.save(fig, out / 'growth_bars.svg')
A, alpha = (406.4, 0.34)
mult = 7.680373495
fig, ax = plt.subplots(figsize=(3.7, 2.05))
ns = np.geomspace(100000000.0, 1000000000000.0, 200)
ax.plot(ns, A / ns ** alpha, color=C1, lw=3)
n0 = 100000000.0
for i in range(4):
    n1 = n0 * mult
    y0, y1 = (A / n0 ** alpha, A / n1 ** alpha)
    ax.plot([n0, n1], [y0, y0], color=C['compute'], lw=1.8, ls='--')
    ax.plot([n1, n1], [y0, y1], color=C['compute'], lw=1.8, ls='--')
    ax.plot([n0], [y0], 'o', color=C1, ms=8)
    ax.text(np.sqrt(n0 * n1), y0 * 1.06, '×7.7', ha='center', va='bottom', fontsize=11, fontweight='bold', color=C['compute'])
    n0 = n1
ax.plot([n0], [A / n0 ** alpha], 'o', color=C1, ms=8)
ax.set_xscale('log')
ax.set_yscale('log')
ax.set_xlabel('parameters N', fontsize=11)
ax.set_ylabel('A/N$^{\\alpha}$ (reducible loss)', fontsize=11)
ax.tick_params(labelsize=10)
ax.text(120000000.0, 0.016, 'each halving costs\n7.7× the parameters', fontsize=11, color=C1, fontweight='bold', va='bottom')
ax.set_ylim(0.012, 0.8)
ax.minorticks_off()
sp.save(fig, out / 'powerlaw.svg')
E, B, beta = (1.69, 410.7, 0.28)
K = 6.0
lo, hi = (float(6e+18), float(3e+21))
mid = np.sqrt(lo * hi)

def _sci(x):
    e = int(np.floor(np.log10(x)))
    return f'{x / 10 ** e:.1f}'.rstrip('0').rstrip('.') + '×10$^{' + str(e) + '}$'
fig, ax = plt.subplots(figsize=(5.8, 2.0))
params = np.geomspace(10000000.0, 100000000000.0, 400)
for budget, shade, lab in [(lo, C1L, _sci(lo) + ' FLOPs'), (mid, '#93b0d6', _sci(mid)), (hi, C1, _sci(hi))]:
    loss = E + A / params ** alpha + B / (budget / (K * params)) ** beta
    col = shade if shade != C1L else '#7aa0cc'
    ax.plot(params, loss, color=col, lw=3)
    i = loss.argmin()
    ax.plot([params[i]], [loss[i]], 'o', color=C['compute'], ms=9, zorder=5)
    ax.text(params[i], loss[i] + 0.07, lab, ha='center', va='bottom', fontsize=11, fontweight='bold', color=C1T)
ax.set_xscale('log')
ax.set_ylim(1.8, 4.0)
ax.set_xlim(10000000.0, 100000000000.0)
ax.set_xlabel('parameters N (budget fixed per curve, D = C / 6N)')
ax.set_ylabel('training loss')
ax.text(13000000.0, 1.85, 'orange dot: the optimal model size for that budget', fontsize=11, color=C['compute'], fontweight='bold', va='bottom')
ax.minorticks_off()
sp.save(fig, out / 'isoflop.svg')
fig, ax = plt.subplots(figsize=(3.4, 1.5))
for y, lab, v, col in [(1, 'NVLink', int(450.0), C1), (0, 'InfiniBand', int(50.0), C2)]:
    ax.barh(y, v, color=col, height=0.55)
    ax.text(-8, y, lab, ha='right', va='center', fontsize=12, fontweight='bold', color=C['text'])
    ax.text(v + 8, y, f'{v} GB/s', va='center', fontsize=12, fontweight='bold', color=col)
ax.text(300, 0.0, 'about 9× less', fontsize=12, fontweight='bold', color=RED, va='center')
ax.set_xlim(0, 560)
ax.set_ylim(-0.6, 1.6)
ax.set_yticks([])
ax.spines['left'].set_visible(False)
ax.set_xlabel('GB/s per accelerator, each direction', fontsize=10)
ax.tick_params(labelsize=10)
sp.save(fig, out / 'node_bw.svg')

def rbox(ax, x, y, w, h, fc, ec, lw=1.5, ls='-', r=0.08):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f'round,pad=0,rounding_size={r}', fc=fc, ec=ec, lw=lw, ls=ls))

def node(ax, x, y, w=2.25, h=0.85, state='ok'):
    ec = {'ok': '#94a3b8', 'slow': RED, 'failed': RED}[state]
    fc = {'ok': 'white', 'slow': 'white', 'failed': REDL}[state]
    rbox(ax, x, y, w, h, fc, ec, lw=2.0 if state != 'ok' else 1.3, ls='--' if state == 'slow' else '-')
    if state == 'ok':
        for j in range(4):
            ax.add_patch(Rectangle((x + 0.22 + j * 0.49, y + 0.25), 0.34, 0.34, fc=C1, ec=C1))
    else:
        ax.text(x + w / 2, y + h / 2, state, ha='center', va='center', fontsize=12, color=RED, fontweight='bold')

def discontinuity(path, k):
    fig, ax = plt.subplots(figsize=(5.9, 2.3))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 6.0)
    ax.axis('off')
    ax.text(1.9, 5.72, 'One node', ha='center', fontsize=14, fontweight='bold', color=C['text'])
    rbox(ax, 0.2, 0.2, 3.4, 5.1, '#f8fafc', '#94a3b8')
    for j in range(4):
        ax.add_patch(Rectangle((0.5 + j * 0.78, 4.4), 0.5, 0.5, fc=C1, ec=C1))
        ax.plot([0.75 + j * 0.78] * 2, [4.4, 2.3], color=C1, lw=2.5)
        for m in range(3):
            ax.add_patch(Rectangle((0.48 + j * 0.78, 1.7 + m * 0.2), 0.54, 0.14, fc='white', ec=C1, lw=1))
    ax.text(1.9, 3.4, 'memory wall', ha='center', va='center', fontsize=13, color=RED, fontweight='bold', bbox=dict(fc=REDL, ec=RED, ls='--', lw=1.2, boxstyle='square,pad=0.35'))
    ax.text(1.9, 0.85, 'no peers to\nwait for', ha='center', va='center', fontsize=11, color=GRAY)
    if k >= 2:
        ax.plot([4.05, 4.05], [0.2, 5.8], color='#cbd5e1', lw=1, ls='--')
        ax.text(8.2, 5.72, 'A fleet', ha='center', fontsize=14, fontweight='bold', color=C['text'])
        rbox(ax, 5.5, 4.55, 5.4, 0.7, C3L, C3, lw=1.6)
        ax.text(8.2, 4.9, 'scheduler and recovery', ha='center', va='center', fontsize=12, color=C3T, fontweight='bold')
        ax.text(8.2, 2.85, 'network fabric: the network wall', ha='center', va='center', fontsize=12, color=C2T, fontweight='bold', bbox=dict(fc=C2L, ec=C2, lw=1.4, boxstyle='round,pad=0.3'))
        states_top = ['ok', 'ok', 'failed']
        states_bot = ['ok', 'slow', 'ok']
        for j in range(3):
            x = 4.4 + j * 2.6
            node(ax, x, 3.45, state=states_top[j])
            node(ax, x, 1.4, state=states_bot[j])
            ax.plot([x + 1.12] * 2, [3.45, 3.15], color=C2, lw=1.4)
            ax.plot([x + 1.12] * 2, [2.25, 2.55], color=C2, lw=1.4)
        ax.text(8.2, 0.7, 'the other nodes wait for it', ha='center', va='center', fontsize=12, color=RED, fontweight='bold')
    sp.save(fig, path)
discontinuity(out / 'discontinuity_step1.svg', 1)
discontinuity(out / 'discontinuity_step2.svg', 2)

def lane(ax, y, x0, x1, fc, ec, text='', tc=C['text'], ls='-', lw=1.4):
    rbox(ax, x0, y - 0.3, x1 - x0, 0.6, fc, ec, lw=lw, ls=ls, r=0.06)
    if text:
        ax.text((x0 + x1) / 2, y, text, ha='center', va='center', fontsize=12, color=tc, fontweight='bold')

def coupling(path, k):
    fig, ax = plt.subplots(figsize=(5.9, 2.3))
    ax.set_xlim(0, 12.2)
    ax.set_ylim(-0.3, 5.2)
    ax.axis('off')
    ax.text(2.9, 4.85, 'MapReduce', ha='center', fontsize=14, fontweight='bold')
    for i, lab in enumerate(['map 1', 'map 2', 'map 3']):
        y = 3.95 - i * 0.98
        ax.text(0.9, y, lab, ha='right', va='center', fontsize=12, color=GRAY)
        if i < 2:
            lane(ax, y, 1.05, 3.3 + 0.35 * i, C1L, C1)
            ax.text(3.45 + 0.35 * i, y, 'done', va='center', fontsize=12, color=C['data'], fontweight='bold')
        else:
            lane(ax, y, 1.05, 2.55, REDL, RED, 'failed', RED)
            lane(ax, y, 2.7, 4.3, C1L, C1, 're-run', C1T)
    ax.text(0.9, 1.05, 'reduce', ha='right', va='center', fontsize=12, color=GRAY)
    lane(ax, 1.05, 3.6, 5.3, C1L, C1)
    ax.text(2.9, 0.1, 'the others do not wait', ha='center', fontsize=12, color=C['data'], fontweight='bold')
    if k >= 2:
        ax.plot([5.75, 5.75], [-0.2, 5.1], color='#cbd5e1', lw=1, ls='--')
        ax.text(9.2, 4.85, 'Synchronous training', ha='center', fontsize=14, fontweight='bold')
        for i, lab in enumerate(['GPU 0', 'GPU 1', 'GPU 2']):
            y = 3.95 - i * 0.98
            ax.text(7.3, y, lab, ha='right', va='center', fontsize=12, color=GRAY)
            if k == 2:
                lane(ax, y, 7.45, 8.85 + 0.12 * (i % 2), C1L, C1)
            else:
                if i < 2:
                    lane(ax, y, 7.45, 8.6 + 0.3 * i, C1L, C1)
                    lane(ax, y, 8.6 + 0.3 * i, 10.7, '#e2e8f0', '#94a3b8', 'wait', GRAY, ls='--', lw=1)
                else:
                    lane(ax, y, 7.45, 10.7, REDL, RED, 'slow', RED, ls='--')
        ar_x = 9.05 if k == 2 else 10.8
        rbox(ax, ar_x, 1.65, 0.75, 2.6, C2L, C2, lw=1.6, r=0.05)
        ax.text(ar_x + 0.375, 2.95, 'AllReduce', rotation=90, ha='center', va='center', fontsize=12, color=C2T, fontweight='bold')
        ax.text(7.3, 1.05, 'update', ha='right', va='center', fontsize=12, color=GRAY)
        lane(ax, 1.05, ar_x, ar_x + 1.2, C1L, C1)
        if k == 2:
            ax.text(9.1, 0.1, 'balanced step: AllReduce', ha='center', fontsize=12, color=C1T, fontweight='bold')
        else:
            ax.text(9.2, 0.1, 'all wait for the slowest', ha='center', fontsize=12, color=RED, fontweight='bold')
    sp.save(fig, path)
coupling(out / 'coupling_step1.svg', 1)
coupling(out / 'coupling_step2.svg', 2)
coupling(out / 'coupling_step3.svg', 3)
fig, ax = plt.subplots(figsize=(3.8, 1.45))
for y, lab, v, col, txt in [(2, 'FP32 gradient', 700.0, C['memory'], '700 GB'), (1, 'ring, FP32', 1400.0, C['network'], '1,400 GB'), (0, 'ring, FP16', 700.0, C['network'], '700 GB')]:
    ax.barh(y, v, color=col, height=0.6)
    ax.text(-20, y, lab, ha='right', va='center', fontsize=11, fontweight='bold')
    ax.text(v + 20, y, txt, va='center', fontsize=11, fontweight='bold', color=col)
ax.set_xlim(0, 1900)
ax.set_ylim(-0.5, 2.5)
ax.set_yticks([])
ax.spines['left'].set_visible(False)
ax.set_xlabel('GB sent per worker per step', fontsize=10)
ax.tick_params(labelsize=10)
sp.save(fig, out / 'ring_bars.svg')

def scaleout(path, k):
    """Each modeled step drawn at full width, so the parts read as shares."""
    fig, ax = plt.subplots(figsize=(3.9, 1.9))
    for i, (lab, (comp, exch, bub, step)) in enumerate([('1,024 GPUs: 8.9 s step', S1K), ('8,192 GPUs: 1.8 s step', S8K)]):
        y = 1.35 * (1 - i)
        a = 1.0 if i < k else 0.0
        ax.text(0, y + 0.36, lab, va='bottom', fontsize=12, fontweight='bold', color=C['text'], alpha=a)
        left = 0
        for v, col in [(comp, C1), (exch, C2), (bub, C3)]:
            share = 100 * v / step
            ax.barh(y, share, left=left, color=col, height=0.6, alpha=a)
            if share < 10:   # too narrow for its number: print it beside the bar
                ax.text(101.5, y, f'{share:.0f}%', va='center', fontsize=11, fontweight='bold', color=C3T, alpha=a)
            else:
                ax.text(left + share / 2, y, f'{share:.0f}%', ha='center', va='center', fontsize=11, fontweight='bold', color='white', alpha=a)
            left += share
    for x, lab, col in [(0, 'compute', C1T), (45, 'exchange', C2T), (84, 'idle', C3T)]:
        ax.text(x, -0.45, lab, va='top', fontsize=12, fontweight='bold', color=col)
    ax.set_xlim(0, 110)
    ax.set_ylim(-0.95, 2.1)
    ax.axis('off')
    sp.save(fig, path)
scaleout(out / 'scaleout_step1.svg', 1)
scaleout(out / 'scaleout_step2.svg', 2)
BAL = 50e9 / 989e12
_flops = lambda seqs: 6 * 175e9 * seqs * 2048 / 64          # per GPU, 64 GPUs per replica
_ring = lambda m: 2 * (m - 1) / m * 175e9 * 2 / 64          # 16-bit ring bytes per GPU, m replicas
CI1K, CI8K = _ring(16) / _flops(96), _ring(128) / _flops(12)
assert (round(100 * CI1K / BAL), round(100 * CI8K / BAL)) == (6, 53), 'slide text quotes Sec. 1.2.4'

def ci(path, k):
    fig, ax = plt.subplots(figsize=(3.9, 2.0))
    x = np.geomspace(1e-08, 0.01, 300)
    y = np.maximum(1.0, x / BAL)
    ax.plot(x, y, color=C['text'], lw=3)
    ax.axvline(BAL, color=RED, lw=1.6, ls='--')
    ax.text(BAL / 1.4, 165, 'fabric balance\n5.1×10$^{-5}$ B/FLOP\n(H100, 400 Gb/s)', color=RED, fontsize=10, fontweight='bold', va='top', ha='right')
    ax.text(6e-07, 0.45, 'compute sets the step', color=C1, fontsize=10.5, fontweight='bold', ha='center', va='center')
    ax.text(0.0014, 1.8, 'network\nsets the\nstep', color=C2T, fontsize=10.5, fontweight='bold', ha='left')
    if k >= 2:
        ax.plot([CI1K], [1], 'o', ms=11, color=C2, mec='white', mew=1.5, zorder=5)
        ax.text(CI1K / 1.6, 1.5, '1,024 GPUs\n3.2×10$^{-6}$', fontsize=10, fontweight='bold', color=C2T, ha='right', va='bottom')
    if k >= 3:
        ax.plot([CI8K], [1], 's', ms=10, color=C3, mec='white', mew=1.5, zorder=5)
        ax.plot([CI8K, CI8K], [1.3, 4.6], color=C3T, lw=1.1)
        ax.text(CI8K * 1.25, 5, '8,192 GPUs\n2.7×10$^{-5}$', fontsize=10, fontweight='bold', color=C3T, ha='right', va='bottom')
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_ylim(0.26, 200)
    ax.set_yticks([])
    ax.minorticks_off()
    ax.set_xlabel('bytes sent per local FLOP', fontsize=10)
    ax.set_ylabel('step time', fontsize=10)
    ax.set_xticks([1e-08, 1e-06, 0.0001, 0.01])
    ax.tick_params(labelsize=10)
    sp.save(fig, path)
for k in (1, 2, 3):
    ci(out / f'ci_step{k}.svg', k)
fig, ax = plt.subplots(figsize=(3.4, 1.55))
for y, lab, v, mfu in [(1, '8,192', int(430.0), '43% MFU'), (0, '16,384', int(400.0), '41% MFU')]:
    ax.barh(y, v, color=C1, height=0.55)
    ax.text(-10, y, lab, ha='right', va='center', fontsize=12, fontweight='bold')
    ax.text(v + 8, y, f'{v}, {mfu}', va='center', fontsize=11, fontweight='bold', color=C1)
ax.set_xlim(0, 700)
ax.set_ylim(-0.6, 1.6)
ax.set_yticks([])
ax.spines['left'].set_visible(False)
ax.set_xlabel('BF16 TFLOP/s per GPU', fontsize=10)
ax.tick_params(labelsize=10)
ax.text(-10, 1.55, 'GPUs', ha='right', va='bottom', fontsize=10, color=C['neutral'])
sp.save(fig, out / 'llama_mfu.svg')

def c3(path, k):
    fig, ax = plt.subplots(figsize=(5.9, 1.95))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 4.0)
    ax.axis('off')
    cols = [('Compute', '$C_1$:  T$_{compute}$/N', 'kernel time, MFU,\nmemory counters', C1L, C1, C1T), ('Communication', '$C_2$:  T$_{comm}$(N)', 'link utilization,\ncollective timing', C2L, C2, C2T), ('Coordination', '$C_3$:  T$_{sync}$(N)', 'barrier waits,\nrecovery records', C3L, C3, C3T)]
    for i, (name, term, ev, fc, ec, tc) in enumerate(cols):
        x = 0.05 + i * 4.0
        a = 1.0 if i < k else 0.0
        p = FancyBboxPatch((x, 0.1), 3.9, 3.8, boxstyle='round,pad=0,rounding_size=0.12', fc=fc, ec=ec, lw=2.0, alpha=a)
        ax.add_patch(p)
        ax.text(x + 1.95, 3.4, name, ha='center', va='center', fontsize=12, fontweight='bold', color=tc, alpha=a)
        ax.text(x + 1.95, 2.7, term, ha='center', va='center', fontsize=12, color=tc, alpha=a)
        ax.plot([x + 0.3, x + 3.6], [2.25, 2.25], color=ec, lw=1, alpha=a)
        ax.text(x + 1.95, 1.85, 'evidence', ha='center', va='center', fontsize=10, color=GRAY, alpha=a)
        ax.text(x + 1.95, 1.0, ev, ha='center', va='center', fontsize=11.5, color=tc, fontweight='bold', alpha=a)
    sp.save(fig, path)
for k in (1, 2, 3):
    c3(out / f'c3_step{k}.svg', k)

def fl_bar(ax, x0, x1, y, fc, ec, text, tc):
    rbox(ax, x0, y - 0.4, x1 - x0, 0.8, fc, ec, lw=1.6, r=0.05)
    ax.text((x0 + x1) / 2, y - 0.09, text, ha='center', va='center', fontsize=12.5, color=tc, fontweight='bold')

def fleetlaw(path, k):
    fig, ax = plt.subplots(figsize=(5.9, 2.2))
    ax.set_xlim(-0.2, 13.0)
    ax.set_ylim(0.2, 6.0)
    ax.axis('off')
    ax.text(0, 5.6, 'N devices', fontsize=13, fontweight='bold', va='center')
    ax.add_patch(Rectangle((4.6, 3.5), 1.4, 1.7, fc='#e2e8f0', ec='none'))
    fl_bar(ax, 0, 6.0, 4.8, C1L, C1, 'T$_{compute}$/N', C1T)
    fl_bar(ax, 4.6, 8.6, 3.9, C2L, C2, 'T$_{comm}$(N)', C2T)
    fl_bar(ax, 8.6, 10.0, 3.9, C3L, C3, 'T$_{sync}$', C3T)
    ax.text(5.3, 5.25, 'overlap', ha='center', va='bottom', fontsize=11, color=GRAY)
    ax.text(10.2, 3.9, 'step = 10', fontsize=12, fontweight='bold', va='center')
    if k >= 2:
        ax.text(0, 2.75, '2N devices', fontsize=13, fontweight='bold', va='center')
        ax.add_patch(Rectangle((2.5, 0.65), 0.5, 1.7, fc='#e2e8f0', ec='none'))
        fl_bar(ax, 0, 3.0, 1.95, C1L, C1, 'T$_{comp}$/2N', C1T)
        fl_bar(ax, 2.5, 6.6, 1.05, C2L, C2, 'T$_{comm}$(2N)', C2T)
        fl_bar(ax, 6.6, 8.0, 1.05, C3L, C3, 'T$_{sync}$', C3T)
        ax.plot([5.0, 5.0], [1.45, 2.45], color=RED, lw=1.6, ls='--')
        ax.text(5.15, 2.1, 'ideal: 5', fontsize=12, color=RED, fontweight='bold', va='center')
        ax.text(8.2, 1.05, 'step = 8', fontsize=12, color=RED, fontweight='bold', va='center')
    sp.save(fig, path)
fleetlaw(out / 'fleetlaw_step1.svg', 1)
fleetlaw(out / 'fleetlaw_step2.svg', 2)
meas = [('GPT-3 run', int(20.0), '% of peak, run average', C['neutral'], 1), ('Megatron-LM', int(52.0), '% of peak, 3,072 A100s', C['neutral'], 1), ('Llama 3 405B', int(41.0), '% MFU, 16,384 H100s', C1, 1), ('Llama 3 405B', int(90.0), '%+ effective training time', C['data'], 2)]
for k in (1, 2):
    fig, ax = plt.subplots(figsize=(5.8, 1.85))
    for i, (lab, v, m, col, first) in enumerate(meas):
        y = len(meas) - 1 - i
        a = 1.0 if k >= first else 0.0
        ax.barh(y, v, color=col, height=0.6, alpha=a)
        ax.text(-1.5, y, lab, ha='right', va='center', fontsize=13, fontweight='bold', alpha=a)
        ax.text(v + 1.5, y, f'{v}{m}', va='center', fontsize=12.5, fontweight='bold', color=col, alpha=a)
    ax.set_xlim(0, 155)
    ax.set_ylim(-0.6, 3.6)
    ax.set_yticks([])
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.spines['left'].set_visible(False)
    ax.set_xlabel('percent')
    sp.save(fig, out / f'measures_step{k}.svg')

def anplot(path, k):
    fig, ax = plt.subplots(figsize=(3.9, 2.05))
    n = np.geomspace(1, 300000.0, 400)
    a1, n1, n2 = (0.999, 1000.0, 10000.0)
    ax.plot(n, 100 * a1 ** n, color=C1, lw=3)
    ax.text(4, 62, 'a = 99.9%', color=C1, fontsize=11, fontweight='bold')
    ax.plot([n1], [36.8], 'o', color=C1, ms=8)
    ax.text(n1 * 0.75, 30, '36.8% at 1,000', ha='right', va='top', fontsize=11, color=C1, fontweight='bold')
    ax.plot([n2], [0.0045], 'o', color=RED, ms=8)
    ax.annotate('0.0045% at 10,000', (n2, 0.0045), xytext=(2, 10), textcoords='data', fontsize=11, color=RED, fontweight='bold', va='center', arrowprops=dict(arrowstyle='-', color=RED, lw=1))
    if k >= 2:
        ax.plot(n, 100 * 0.9999 ** n, color=C['compute'], lw=3)
        ax.plot([n2], [36.8], 'o', color=C['compute'], ms=8)
        ax.text(14000.0, 86, 'a = 99.99%', fontsize=11, color=C['compute'], fontweight='bold')
        ax.text(14000.0, 48, '36.8% at\n10,000', fontsize=11, color=C['compute'], fontweight='bold', va='center')
    ax.set_xscale('log')
    ax.set_xlim(1, 300000.0)
    ax.set_ylim(-3, 105)
    ax.set_xticks([1, 10, 100, 1000.0, 10000.0, 100000.0])
    ax.set_xlabel('components needed at once, N', fontsize=10)
    ax.set_ylabel('all up at once (%)', fontsize=10)
    ax.tick_params(labelsize=10)
    ax.minorticks_off()
    sp.save(fig, path)
anplot(out / 'an_step1.svg', 1)
anplot(out / 'an_step2.svg', 2)

# Visual anchor for F3 Recall (C3 chips + 3.05 h failure interval)
def _recall_c3_mttf():
    fig, ax = plt.subplots(figsize=(4.2, 1.65))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 4.4)
    ax.axis('off')
    chips = [
        ('Compute', 'C1', 0.1, C1L, C1, C1T),
        ('Comm.', 'C2', 3.4, C2L, C2, C2T),
        ('Coord.', 'C3', 6.7, C3L, C3, C3T),
    ]
    for name, tag, x, fc, ec, tc in chips:
        rbox(ax, x, 2.55, 3.15, 1.55, fc, ec, lw=2.0, r=0.18)
        ax.text(x + 1.575, 3.62, tag, ha='center', va='center', fontsize=15, fontweight='bold', color=tc)
        ax.text(x + 1.575, 2.95, name, ha='center', va='center', fontsize=13.5, fontweight='bold', color=tc)
    rbox(ax, 0.1, 0.15, 9.75, 1.95, REDL, RED, lw=1.8, r=0.16)
    ax.text(4.975, 1.48, '1 GPU: a failure every 50,000 h', ha='center', va='center', fontsize=13.0, fontweight='bold', color='#b91c1c')
    ax.text(4.975, 0.68, '16,384 GPUs: every 3.05 h', ha='center', va='center', fontsize=13.0, fontweight='bold', color='#b91c1c')
    sp.save(fig, out / 'recall_c3_mttf.svg')

# Visual anchor for F15 CAP partition vote
def _cap_partition():
    fig, ax = plt.subplots(figsize=(3.5, 2.4))
    ax.set_xlim(0, 8.2)
    ax.set_ylim(0, 5.6)
    ax.axis('off')
    for i, (wx, wy) in enumerate([(1.3, 4.3), (1.3, 2.8), (1.3, 1.3)]):
        rbox(ax, wx - 0.9, wy - 0.45, 1.8, 0.9, C1L, C1, lw=2.0, r=0.12)
        ax.text(wx, wy, f'W{i}', ha='center', va='center', fontsize=13, fontweight='bold', color=C1T)
    ax.plot([1.3, 1.3], [3.85, 3.25], color=C1, lw=2.2)
    ax.plot([1.3, 1.3], [2.35, 1.75], color=C1, lw=2.2)
    ax.plot([3.65, 3.65], [0.55, 5.1], color=RED, lw=2.6, ls='--')
    ax.text(3.65, 5.35, 'partition', ha='center', va='center', fontsize=12.5, fontweight='bold', color=RED)
    rbox(ax, 4.85, 2.35, 2.9, 0.95, REDL, RED, lw=2.2, ls='--', r=0.12)
    ax.text(6.3, 2.82, 'W3 silent', ha='center', va='center', fontsize=13, fontweight='bold', color='#b91c1c')
    ax.plot([2.25, 4.8], [2.82, 2.82], color=GRAY, lw=1.8, ls=':')
    rbox(ax, 4.45, 3.9, 3.5, 0.9, C3L, C3, lw=1.6, r=0.12)
    ax.text(6.2, 4.35, 'A: halt', ha='center', va='center', fontsize=11, fontweight='bold', color=C3T)
    rbox(ax, 4.45, 0.75, 3.5, 0.9, C2L, C2, lw=1.6, r=0.12)
    ax.text(6.2, 1.2, 'B: continue', ha='center', va='center', fontsize=11, fontweight='bold', color=C2T)
    sp.save(fig, out / 'cap_partition.svg')

# Visual anchor for F24 PyTorch step timeline strip
def _pytorch_step_strip():
    fig, ax = plt.subplots(figsize=(3.1, 1.15))
    ax.set_xlim(0, 10)
    ax.set_ylim(-0.45, 2.65)
    ax.axis('off')
    segs = [
        (0.1, 3.4, C1L, C1, C1T, 'C1', 'fwd+bwd'),
        (3.65, 3.9, C2L, C2, C2T, 'C2', 'AllReduce'),
        (7.7, 2.2, C3L, C3, C3T, 'C3', 'barrier'),
    ]
    for x, w, fc, ec, tc, top, bot in segs:
        rbox(ax, x, 0.52, w, 1.8, fc, ec, lw=2.0, r=0.14)
        ax.text(x + w / 2, 1.75, top, ha='center', va='center', fontsize=15, fontweight='bold', color=tc)
        ax.text(x + w / 2, 1.0, bot, ha='center', va='center', fontsize=10, fontweight='bold', color=tc)
    ax.text(5.0, -0.05, 'one sync step (no overlap)', ha='center', va='center', fontsize=12, color=GRAY, fontweight='bold')
    sp.save(fig, out / 'pytorch_step_strip.svg')

# Visual anchor for F27 Diagnose step profile bar
def _diagnose_profile():
    fig, ax = plt.subplots(figsize=(3.4, 1.55))
    ax.barh(0, 0.8, color=C1, height=0.55)
    ax.barh(0, 1.0, left=0.8, color=C2, height=0.55)
    ax.barh(0, 0.2, left=1.8, color=C3, height=0.55)
    ax.text(0.4, 0, '0.8 s', ha='center', va='center', fontsize=14, fontweight='bold', color='white')
    ax.text(1.3, 0, '1.0 s', ha='center', va='center', fontsize=14, fontweight='bold', color='white')
    ax.text(0.4, 0.44, 'compute', ha='center', va='bottom', fontsize=13.5, fontweight='bold', color=C1T)
    ax.text(1.3, 0.44, 'comm', ha='center', va='bottom', fontsize=13.5, fontweight='bold', color=C2T)
    ax.text(1.9, 0.44, 'sync\n0.2 s', ha='center', va='bottom', fontsize=13, fontweight='bold', color=C3T, linespacing=0.95)
    ax.text(1.0, -0.58, 'total = 2.0 s  (overlap = 0)', ha='center', va='top', fontsize=13.5, fontweight='bold', color=C['text'])
    ax.set_xlim(0, 2.2)
    ax.set_ylim(-0.95, 1.0)
    ax.set_yticks([])
    ax.set_xticks([0, 1, 2])
    ax.spines['left'].set_visible(False)
    ax.set_xlabel('seconds per step', fontsize=13)
    ax.tick_params(labelsize=12.5)
    sp.save(fig, out / 'diagnose_profile.svg')

_recall_c3_mttf()
_cap_partition()
_pytorch_step_strip()
_diagnose_profile()
print('figures written to', out)
