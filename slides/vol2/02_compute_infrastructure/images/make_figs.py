#!/usr/bin/env python3
"""Data plots and diagrams for Volume II, Lecture 2 (Compute Infrastructure).

Every value is from the rendered chapter (Compute Infrastructure, dev build of
18 October 2026) unless marked derived or illustrative:
  - Hook: Llama-3 70B batch-1 decode, 1.4e11 FLOPs at 989 TFLOP/s = 0.14 ms;
    141.2 GB of FP16 weights at 3.35 TB/s = 42.1 ms (Napkin Math 2.1).
  - Walls ladder: HBM 3.35 TB/s against 989 TFLOP/s FP16, ridge 295 FLOP/byte
    (Sec. 2.3); NVLink 450 GB/s against InfiniBand 50 GB/s per direction, 9x
    (Sec. 2.5.1); 47 kW four-node DGX H100 rack against 12 kW (Sec. 2.6);
    10,000 GPUs at a per-GPU MTTF of 50,000 h, about 5 h between GPU failures
    (Sec. 2.7.1, Sec. 2.11).
  - Two tests: 141.2 GB of 70B FP16 weights against one H100's 80 GB; decode
    floors 69.2, 42.1, 17.6 ms at 2.04, 3.35, 8 TB/s (Sec. 2.3.1).
  - Roofline: H100 FP16 989 TFLOP/s, 3.35 TB/s, ridge 295.2 FLOP/byte;
    decode 1 FLOP/byte (0.34 percent of peak), batch 64 (about 22 percent),
    training with 2,048 local tokens (Sec. 2.3.2, table 7 and Figure 8; batch 64 in the paragraph following Figure 8).
  - H200 against H100: same peak, 1.4x bandwidth, 1.8x labeled capacity, modeled
    decode speedup 1.4x (Napkin Math 2.2).
  - Instruction control: 16 multiply-adds per CPU vector instruction, 32 threads
    per GPU warp instruction, up to 65,536 MAC units per cycle on TPU v1,
    and hardwired dataflow on a custom ASIC (Sec. 2.2, figure 2).
  - Arithmetic per watt: Epoch AI Machine Learning Hardware, 64 devices with a
    dense FP16/BF16 rate and a TDP (via MLSysIM local CSV series), fit about 1.2x
    per year; V100 0.42, A100 0.78, H100 1.41, B200 2.25 TFLOP/s/W (table 2).
  - Node state: 175B with mixed-precision Adam, 350 + 350 + 700 + 700 + 700 GB
    plus 100-400 GB activations (table 9); DGX H100 640 GB. Per GPU under
    TP-8 without ZeRO: optimizer 175, master 87.5, weights and gradients 87.5,
    total 375 GB; offloading optimizer and master leaves 112.5 GB (Example 2.3).
    The example assumes 20 GB for activations and 5 GB for workspace per GPU.
  - Staircase: 10 GB at 3,350, 450, 50 GB/s: 3.0, 22.2, 200 ms (Napkin 2.3).
  - Tensor-parallel AllReduce: 384 per microbatch, 75.2 ms over NVLink, 528 ms
    over PCIe Gen5 at 64 GB/s, against 604 ms of modeled compute (Sec.
    2.5.3, Example 2.4).
  - Rack power: 12 kW traditional, 47 kW four-node DGX H100 scenario,
    100 kW liquid class (Sec. 2.6.2 figure), GB200 NVL72 120 kW (Sec. 2.6.2).
  - Package and system power: MLSysIM vol2/02_compute_infrastructure/data/accelerator_power_ratings.csv
    (14 parts, vendor conventions) and AISupercomputers (Epoch AI Data on AI
    Supercomputers; Pilz et al. 2025), as in the chapter's figure 13.
  - Cooling: 100 kW of air at 15 K needs 6.6 kg/s, 5.5 m^3/s (Sec. 2.6.2);
    water at 15 K: 100,000 / (4,180 x 15) = 1.6 kg/s, about 1.6 L/s (derived).
  - Pod chain: 3.15e23 FLOPs on 8,192 H100s at 989 TFLOP/s FP16 and 45
    percent local efficiency, 24.0 h; / 0.51 = 47.1; x 1.03 = 48.5; x 1.10 =
    53.3; x 1.05 = 56.0 h (Napkin Math 2.4). At 100 percent of the FP16 peak,
    10.8 h (derived).
  - Delivered share of peak: batch-1 decode bound 0.34 percent (FP16, Figure
    8); assumed local efficiency 45 percent (FP16, Napkin Math 2.4); 8,192-GPU
    scenario 10.8 / 56.0 = 19 percent (derived).

Run from this folder: python3 make_figs.py
"""
from mlsysim.core.series_loader import load_series
import mlsysim
import sys
from datetime import date
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / 'assets' / 'kit'))
import slideplot as sp
from mlsysim.core.series_loader import load_series
plt = sp.plt
C = sp.C
plt.rcParams.update({'font.size': 15, 'axes.labelsize': 14.5, 'axes.titlesize': 15, 'xtick.labelsize': 13.5, 'ytick.labelsize': 13.5})
out = Path(__file__).parent
MLSYSIM = Path(__file__).resolve().parents[4] / 'mlsysim'
V2 = {'c1_fill': '#EAF1F8', 'c1': '#1F407A', 'c1_text': '#14294E', 'c2_fill': '#fef3c7', 'c2': '#d97706', 'c2_text': '#b45309', 'red_fill': '#fee2e2', 'red': '#dc2626', 'red_text': '#b91c1c', 'frame_fill': '#f8fafc', 'frame': '#94a3b8', 'ink': '#0f172a', 'green_fill': '#dcfce7', 'green': '#16a34a'}
FONT = 'Helvetica, Arial, sans-serif'

def svg_write(path, body, w=900, h=500):
    path.write_text(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" font-family="{FONT}">\n<rect width="{w}" height="{h}" fill="white"/>\n{body}</svg>\n')

def text(x, y, s, size=24, color=V2['ink'], weight='normal', anchor='middle', op=1.0):
    return f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" font-weight="{weight}" text-anchor="{anchor}" opacity="{op}">{s}</text>\n'

def rect(x, y, w, h, fill, stroke, sw=2, rx=6, op=1.0, dash=None):
    d = f' stroke-dasharray="{dash}"' if dash else ''
    return f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}" opacity="{op}"{d}/>\n'

def label(ax, x, y, s, color, shown=True, **kw):
    """Drawn in every step (invisible until shown) so the bounding box and
    the slide position stay fixed between steps."""
    kw.setdefault('fontsize', 12)
    kw.setdefault('fontweight', 'bold')
    return ax.text(x, y, s, color=color, alpha=1.0 if shown else 0.0, **kw)
sp.hbars(out / 'hook_decode.svg', [('Arithmetic', 0.14, 'compute', '0.14 ms'), ('Weights', 42.1, 'memory', '42.1 ms')], 'ms', log=True, xlabel='ms per token (log)', size=(3.6, 1.45))
walls = [('Accelerator', '1 GPU', ('Memory', 'wall'), '3.35 TB/s', ('HBM feeding', '989 TFLOP/s'), 'c1'), ('Node', '8 GPUs', ('Communication', 'wall'), '450 → 50', ('GB/s per GPU:', 'a 9× drop'), 'c2'), ('Rack', '32 GPUs', ('Power', 'wall'), '47 kW', ('per rack, against', '12 kW for servers'), 'frame'), ('Pod', '10,000 GPUs', ('Reliability', 'wall'), 'about 5 h', ('between GPU', 'failures'), 'red')]
for k in range(1, 5):
    b = ''
    b += '<line x1="40" y1="34" x2="850" y2="34" stroke="#64748b" stroke-width="3"/>\n'
    b += '<polygon points="860,34 842,25 842,43" fill="#64748b"/>\n'
    b += text(40, 22, 'Smaller physical scale', 21, '#475569', anchor='start')
    b += text(860, 22, 'Larger physical scale', 21, '#475569', anchor='end')
    for i, (scale, n, wall, big, small, role) in enumerate(walls):
        op = 1.0 if i < k else 0.0
        x = 8 + i * 224
        cx = x + 106
        fill = {'c1': V2['c1_fill'], 'c2': V2['c2_fill'], 'frame': '#eef2f7', 'red': V2['red_fill']}[role]
        stroke = {'c1': V2['c1'], 'c2': V2['c2'], 'frame': '#475569', 'red': V2['red']}[role]
        tcol = {'c1': V2['c1_text'], 'c2': V2['c2_text'], 'frame': V2['ink'], 'red': V2['red_text']}[role]
        b += text(cx, 92, scale, 32, V2['ink'], 'bold', op=op)
        b += text(cx, 126, n, 27, '#475569', op=op)
        b += f'<line x1="{cx}" y1="138" x2="{cx}" y2="166" stroke="#64748b" stroke-width="2.5" opacity="{op}"/>\n'
        b += f'<polygon points="{cx},176 {cx - 8},162 {cx + 8},162" fill="#64748b" opacity="{op}"/>\n'
        b += rect(x, 184, 212, 290, fill, stroke, 2.5, 8, op)
        b += text(cx, 228, wall[0], 25 if len(wall[0]) > 11 else 30, tcol, 'bold', op=op)
        b += text(cx, 264, wall[1], 30, tcol, 'bold', op=op)
        b += f'<line x1="{x + 18}" y1="284" x2="{x + 194}" y2="284" stroke="{stroke}" stroke-width="1.2" opacity="{op}"/>\n'
        b += text(cx, 340, big, 33, V2['ink'], 'bold', op=op)
        b += text(cx, 404, small[0], 24, '#334155', op=op)
        b += text(cx, 438, small[1], 24, '#334155', op=op)
    svg_write(out / f'walls_step{k}.svg', b, h=478)
for k in (1, 2):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.0, 2.75), gridspec_kw={'width_ratios': [1, 1.7], 'wspace': 0.42})
    a1.bar([0], [141.2], 0.55, color=C['memory'])
    a1.axhline(80.0, color=C['danger'], lw=2, ls='--')
    a1.text(0.34, 84, 'one H100\n80 GB', color=C['danger'], fontsize=13.5, fontweight='bold', va='bottom', ha='left', linespacing=1.0)
    a1.text(0.12, 146, '141.2 GB', ha='center', fontsize=14.5, fontweight='bold', color=C['memory'])
    a1.set_xticks([0], ['70B FP16\nweights'], fontsize=13.5)
    a1.set_xlim(-0.9, 1.6)
    a1.set_ylim(0, 175)
    a1.set_ylabel('GB')
    a1.set_title('Capacity: does it fit?', fontsize=14.5, fontweight='bold', color=C['text'])
    names = ['A100\n2.04 TB/s', 'H100\n3.35 TB/s', 'B200\n8 TB/s']
    vals = [69.2, 42.1, 17.6]
    shown = k >= 2
    a2.bar(range(3), vals, 0.6, color=C['memory'], alpha=1.0 if shown else 0.0)
    for i, v in enumerate(vals):
        label(a2, i, v + 3, f'{v:g} ms', C['memory'], shown, ha='center', fontsize=14.5)
    a2.set_xticks(range(3), names, fontsize=11.5)
    a2.set_ylim(0, 82)
    a2.set_xlim(-0.65, 2.5)
    a2.set_ylabel('ms per token')
    a2.set_title('Bandwidth: how fast?', fontsize=14.5, fontweight='bold', color=C['text'], alpha=1.0 if shown else 0.0)
    for s in ('left', 'bottom'):
        a2.spines[s].set_alpha(1.0 if shown else 0.0)
    a2.tick_params(colors=C['text'] if shown else 'white')
    a2.yaxis.label.set_alpha(1.0 if shown else 0.0)
    sp.save(fig, out / f'two_tests_step{k}.svg')
PEAK, BW = (989.0, 3.35)
RIDGE = PEAK / BW
pts = [('Decode, batch 1\n1 FLOP/byte: 0.34%', 1, 'memory', (14, -6), 'left'), ('Decode, batch 64\n64 FLOP/byte: 22%', 64, 'memory', (-14, 26), 'right'), ('Training, 2,048\nlocal tokens', 2048.0, 'compute', (0, -48), 'center')]
for k in range(1, 4):
    fig, ax = plt.subplots(figsize=(5.8, 2.7))
    xs = np.logspace(-0.3, 4, 400)
    roof = np.minimum(PEAK, BW * xs)
    ax.plot(xs[xs <= RIDGE], roof[xs <= RIDGE], color=C['memory'], lw=3)
    ax.plot(xs[xs >= RIDGE], roof[xs >= RIDGE], color=C['compute'], lw=3)
    ax.axvline(RIDGE, color=C['neutral'], lw=1, ls='--')
    ax.text(RIDGE * 1.1, 0.32, 'ridge\n295 FLOP/byte', color=C['neutral'], fontsize=13.5, fontweight='bold', va='bottom')
    ax.text(5000, PEAK * 1.25, '989 TFLOP/s', color=C['compute'], fontsize=13.5, fontweight='bold', ha='right', va='bottom')
    for i, (lab, x, ck, off, ha) in enumerate(pts):
        shown = i < k
        y = min(PEAK, BW * x)
        ax.plot([x], [y], 'o', ms=10, color=C[ck], mec='white', mew=1.5, zorder=5, alpha=1.0 if shown else 0.0)
        ax.annotate(lab, (x, y), xytext=off, textcoords='offset points', ha=ha, fontsize=13, fontweight='bold', color=C[ck], va='top', alpha=1.0 if shown else 0.0, linespacing=1.05)
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xlim(0.5, 10000)
    ax.set_ylim(0.25, 4000)
    ax.set_xticks([1, 10, 100, 1000, 10000], ['1', '10', '100', '1,000', '10,000'])
    ax.set_yticks([1, 10, 100, 1000], ['1', '10', '100', '1,000'])
    ax.minorticks_off()
    ax.set_xlabel('Arithmetic intensity, FLOP per byte from HBM')
    ax.set_ylabel('TFLOP/s (FP16)')
    # Drawn after the axes are scaled, so the label runs parallel to the slope
    _p = ax.transData.transform([(1, BW), (100, 100 * BW)])
    _ang = np.degrees(np.arctan2(_p[1][1] - _p[0][1], _p[1][0] - _p[0][0]))
    ax.annotate('3.35 TB/s', (13, BW * 13), xytext=(5, -12), textcoords='offset points', color=C['memory'], fontsize=13.5, fontweight='bold', rotation=_ang, rotation_mode='anchor', ha='center', va='center')
    sp.save(fig, out / f'roofline_step{k}.svg')
fig, ax = plt.subplots(figsize=(3.9, 2.1))
rows = [('FP16 peak', 1.0, 'compute'), ('HBM bandwidth', 1.4, 'memory'), ('HBM capacity', 1.8, 'memory'), ('Decode speed', 1.4, 'data')]
for i, (lab, v, ck) in enumerate(rows):
    y = len(rows) - 1 - i
    ax.barh(y, v, 0.6, color=C[ck])
    ax.text(v + 0.03, y, f'{v:.1f}×', va='center', fontsize=15.5, fontweight='bold', color=C[ck])
    ax.text(-0.03, y, lab, ha='right', va='center', fontsize=14.5, fontweight='bold', color=C['text'])
ax.axvline(1.0, color=C['neutral'], lw=1.2, ls='--')
ax.set_yticks([])
ax.set_xlim(0, 1.95)
ax.spines['left'].set_visible(False)
ax.set_xlabel('H200 / H100')
sp.save(fig, out / 'h200_ratio.svg')
fig, ax = plt.subplots(figsize=(5.4, 2.6))
rows = [('CPU', 16, '16 multiply-adds (512-bit vector)'), ('GPU', 32, '32 threads (warp)'), ('TPU v1', 65536, '65,536 MAC units'), ('Custom ASIC', None, 'hardwired dataflow')]
for i, (lab, v, s) in enumerate(rows):
    y = len(rows) - 1 - i
    if v:
        ax.barh(y, np.log2(v), 0.6, color=C['compute'])
    inside = v == 65536
    ax.text(0.5 if inside or not v else np.log2(v) + 0.4, y, s, va='center', fontsize=13.5, fontweight='bold', color='white' if inside else C['compute'])
    ax.text(-0.4, y, lab, ha='right', va='center', fontsize=16.5, fontweight='bold', color=C['text'])
ax.set_yticks([])
ax.set_xlim(0, 17)
ax.set_ylim(-0.5, 3.5)
ax.set_xticks([0, 4, 8, 12, 16], ['1', '16', '256', '4,096', '65,536'])
ax.spines['left'].set_visible(False)
ax.set_xlabel('Operations under one instruction (log scale)', fontsize=14)
ax.tick_params(labelsize=12)
sp.save(fig, out / 'die_share.svg')
sys.path.insert(0, str(MLSYSIM))
from mlsysim import Literature

def dyear(s):
    d = date.fromisoformat(s[:10])
    return d.year + (d.timetuple().tm_yday - 1) / 365.25
rows = load_series('vol2/02_compute_infrastructure/data/accelerator_flops_per_watt.csv').entries
xs = np.array([dyear(r['release_date']) for r in rows])
ys = np.array([r['flops_per_w'] / 1000000000000.0 for r in rows])
kfit, bfit = np.polyfit(xs, np.log10(ys), 1)
annual = 10 ** kfit
fig, ax = plt.subplots(figsize=(5.8, 2.6))
nv = np.array(['NVIDIA' in r['manufacturer'] for r in rows])
ax.scatter(xs[~nv], ys[~nv], s=26, color=C['neutral_l'], edgecolor=C['neutral'], lw=0.6, zorder=3)
ax.scatter(xs[nv], ys[nv], s=26, color=C['data'], zorder=3)
xx = np.linspace(2017, 2026.3, 50)
ax.plot(xx, 10 ** (kfit * xx + bfit), '--', color=C['text'], lw=1.4, zorder=2)
ax.text(2026.4, 0.118, f'dashed fit: {annual:.1f}× per year', fontsize=13.5, fontweight='bold', ha='right', color=C['text'])
for lab, name, off in (('V100 0.42', 'NVIDIA Tesla V100 SXM2', (44, 17)), ('A100 0.78', 'NVIDIA A100 SXM4 40 GB', (-4, 14)), ('H100 1.41', 'NVIDIA H100 SXM5 80GB', (-8, 14)), ('B200 2.25', 'NVIDIA B200', (-8, 12))):
    r = next((r for r in rows if r['device'] == name))
    p = (dyear(r['release_date']), r['flops_per_w'] / 1000000000000.0)
    ax.scatter([p[0]], [p[1]], s=110, facecolors='none', edgecolors=C['data'], lw=1.6, zorder=4)
    ax.annotate(lab, p, xytext=off, textcoords='offset points', ha='right', fontsize=13.5, fontweight='bold', color=C['data'])
ax.text(2016.8, 2.9, 'NVIDIA', fontsize=13.5, color=C['data'], fontweight='bold')
ax.text(2016.8, 1.9, 'Other vendors', fontsize=13.5, color=C['neutral'], fontweight='bold')
ax.set_yscale('log')
ax.set_xlim(2016.6, 2026.6)
ax.set_ylim(0.1, 4.5)
ax.set_yticks([0.2, 0.5, 1, 2], ['0.2', '0.5', '1', '2'])
ax.minorticks_off()
ax.set_xlabel('Release date')
ax.set_ylabel('Dense FP16/BF16\nTFLOP/s per W', fontsize=12.5)
sp.save(fig, out / 'perwatt.svg')
print(f'perwatt: {len(rows)} devices, fit {annual:.2f}x per year')
# Whole model against one node, and one GPU's share against its HBM. The lower
# row is one eighth of the upper, so one line marks 640 GB / 8 = 80 GB for both.
for k in (1, 2):
    fig, ax = plt.subplots(figsize=(6.4, 2.3))
    whole = [('weights,\ngradients', 700.0, C['memory']), ('master\ncopy', 700.0, C['neutral']), ('Adam m', 700.0, C['compute']), ('Adam v', 700.0, '#B85A0B')]
    share = [('weights,\ngradients', 87.5, C['memory']), ('master\ncopy', 87.5, C['neutral']), ('Adam m, v', 175.0, C['compute'])]
    for y, name, parts, act, scale, total, shown in ((1, 'Whole model', whole, 250.0, 1.0, '2.8 TB + act.', True), (0, 'One GPU\nof eight', share, 25.0, 8.0, '375 GB', k >= 2)):
        al = 1.0 if shown else 0.0
        left = 0
        for lab, v, col in parts:
            ax.barh(y, v * scale, 0.56, left=left, color=col, edgecolor='white', alpha=al)
            label(ax, left + v * scale / 2 - (55 if left == 0 else 0), y, lab, 'white', shown, ha='center', va='center', fontsize=10 if left == 0 else 11, linespacing=1.0)
            left += v * scale
        ax.barh(y, act * scale, 0.56, left=left, color=C['data_l'], edgecolor=C['data'], hatch='//', alpha=al)
        label(ax, left + act * scale / 2, y + 0.33, 'activations' if y == 1 else 'activations, buffers', C['data'], shown, ha='center', va='bottom', fontsize=11.5)
        label(ax, left + act * scale + 40, y, total, C['text'], shown, va='center', fontsize=14)
        label(ax, -50, y, name, C['text'], shown, ha='right', va='center', fontsize=14, linespacing=1.0)
        lim = 'one node holds 640 GB' if y == 1 else 'one H100 holds 80 GB'
        ax.plot([640.0, 640.0], [y - 0.36, y + 0.42], color=C['danger'], lw=2.4, ls='--', alpha=al)
        label(ax, 670, y + 0.33, lim, C['danger'], shown, va='bottom', fontsize=12.5)
    ax.set_xlim(0, 3900)
    ax.set_ylim(-0.4, 1.65)
    ax.axis('off')
    sp.save(fig, out / f'node_state_step{k}.svg')
sp.hbars_steps(str(out / 'staircase'), [('HBM, 3,350 GB/s', 3.0, 'memory', '3.0 ms'), ('NVLink, 450 GB/s', 22.2, 'compute', '22.2 ms'), ('InfiniBand, 50 GB/s', 200.0, 'network', '200 ms')], 'ms', log=True, xlabel='Time to move 10 GB, ms (log)', size=(4.3, 2.9))
lanes = [('Tensor parallel', 'Inside one node: NVLink, 450 GB/s', '50 MB, 384 times per microbatch', 'compute waits', 'c1'), ('Pipeline parallel', 'Between nodes: InfiniBand, 50 GB/s', '50 MB each way per microbatch', 'partly overlaps compute', 'c2'), ('Data parallel', 'Across the cluster: InfiniBand, 50 GB/s', '5.47 GB per GPU, once per step', 'overlaps the backward pass', 'green')]
for k in range(1, 4):
    b = ''
    for i, (name, where, size, overlap, role) in enumerate(lanes):
        op = 1.0 if i < k else 0.0
        y = 6 + i * 148
        fill = {'c1': V2['c1_fill'], 'c2': V2['c2_fill'], 'green': V2['green_fill']}[role]
        stroke = {'c1': V2['c1'], 'c2': V2['c2'], 'green': V2['green']}[role]
        b += rect(6, y, 888, 138, fill, stroke, 2.5, 8, op)
        b += text(24, y + 42, name, 34, stroke, 'bold', 'start', op)
        b += text(24, y + 84, where, 28, V2['ink'], 'bold', 'start', op)
        b += text(24, y + 122, size + '; ' + overlap, 26, '#334155', 'normal', 'start', op)
    svg_write(out / f'placement_step{k}.svg', b, h=450)
fig, ax = plt.subplots(figsize=(5.8, 2.0))
for y, comm, lab, pct, step in ((1, 75.2, 'NVLink', 'compute 89%', '679'), (0, 528.0, 'PCIe Gen5', 'compute 53%', '1,132')):
    ax.barh(y, 604.0, 0.6, color=C['compute'])
    ax.barh(y, comm, 0.6, left=604.0, color=C['network'])
    ax.text(-15, y, lab, ha='right', va='center', fontsize=15.5, fontweight='bold', color=C['text'])
    ax.text(604.0 + comm + 20, y, f'{step} ms\n{pct}', va='center', fontsize=14, fontweight='bold', color=C['text'], linespacing=1.0)
ax.text(604.0 / 2, 1.48, 'compute 604 ms (modeled)', ha='center', fontsize=13, fontweight='bold', color=C['compute'])
ax.text(868, 0, '384 AllReduces', ha='center', va='center', fontsize=13.5, fontweight='bold', color='white')
ax.set_yticks([])
ax.set_xlim(0, 1550)
ax.set_ylim(-0.5, 1.75)
ax.spines['left'].set_visible(False)
ax.set_xlabel('ms per microbatch, no overlap')
sp.save(fig, out / 'tp_links.svg')
sp.hbars(out / 'rack_power.svg', [('Server rack', 12.0, 'neutral', '12 kW'), ('4 DGX H100', 47.0, 'compute', '47 kW'), ('Liquid class', 100.0, 'danger', '100 kW'), ('GB200 NVL72', 120.0, 'danger', '120 kW')], 'kW', log=False, xlabel='kW per rack', size=(4.2, 2.2))
chips = load_series('vol2/02_compute_infrastructure/data/accelerator_power_ratings.csv').entries
systems = [r for r in load_series('vol2/02_compute_infrastructure/data/ai_supercomputers.csv').entries if r['power_mw']]
cx = [r['release_year'] for r in chips]
cy = [r['power_w'] for r in chips]
sx = np.array([dyear(r['first_operational_date']) for r in systems])
syv = np.array([r['power_mw'] for r in systems])
o = np.argsort(sx)
run = np.maximum.accumulate(syv[o])
for k in (1, 2):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(5.8, 2.6), gridspec_kw={'wspace': 0.45})
    a1.scatter(cx, cy, s=30, color=C['compute'], zorder=3)
    for r in chips:
        if r['label'] in ('H100', 'B300'):
            a1.annotate(f"{r['label']} {r['power_w']:,.0f} W", (r['release_year'], r['power_w']), xytext=(-6, 8), textcoords='offset points', ha='right', fontsize=12.5, fontweight='bold', color=C['compute'])
    a1.set_ylim(0, 1650)
    a1.set_xlim(2011, 2026.5)
    a1.set_xticks([2013, 2017, 2021, 2025])
    a1.set_ylabel('W per package')
    a1.set_title('One accelerator: 2×', fontsize=14.5, fontweight='bold', color=C['text'])
    shown = k >= 2
    al = 1.0 if shown else 0.0
    a2.scatter(sx, syv, s=8, color=C['neutral_l'], zorder=2, alpha=al)
    a2.step(sx[o], run, where='post', color=C['danger'], lw=2.2, zorder=3, alpha=al)
    a2.annotate('Frontier 40 MW', (2022.4, 40.0), xytext=(2013.0, 150), textcoords='data', ha='left', fontsize=12.5, fontweight='bold', color=C['danger'], alpha=al, arrowprops=dict(arrowstyle='-', color=C['danger'], lw=1, alpha=al))
    a2.annotate('352 MW', (2025.5, 352.0), xytext=(-4, 8), textcoords='offset points', ha='right', fontsize=12.5, fontweight='bold', color=C['danger'], alpha=al)
    a2.set_yscale('log')
    a2.set_xlim(2011, 2026.5)
    a2.set_ylim(0.3, 1500)
    a2.set_xticks([2013, 2017, 2021, 2025])
    a2.set_yticks([1, 10, 100, 1000], ['1', '10', '100', '1,000'])
    a2.minorticks_off()
    a2.set_ylabel('MW per system', alpha=al)
    a2.set_title('Largest AI system: 9×', fontsize=14.5, fontweight='bold', color=C['text'], alpha=al)
    for s in ('left', 'bottom'):
        a2.spines[s].set_alpha(al)
    a2.tick_params(colors=C['text'] if shown else 'white')
    sp.save(fig, out / f'power_trend_step{k}.svg')
print(f'power_trend: {len(chips)} packages, {len(systems)} systems')
fig, ax = plt.subplots(figsize=(3.8, 1.5))
air_ls = 5.5 * 1000
for y, lab, v, ck, txt in ((1, 'Air', air_ls, 'neutral', f'{air_ls:,.0f} L/s'), (0, 'Water', 1.6, 'memory', '1.6 L/s')):
    ax.barh(y, v, 0.6, color=C[ck])
    ax.text(v * 1.3, y, txt, va='center', fontsize=15, fontweight='bold', color=C[ck])
    ax.text(0.55, y, lab + ' ', ha='right', va='center', fontsize=15, fontweight='bold', color=C['text'])
ax.set_xscale('log')
ax.set_xlim(0.6, 300000.0)
ax.set_ylim(-0.5, 1.5)
ax.set_yticks([])
ax.spines['left'].set_visible(False)
ax.set_xticks([1, 100, 10000], ['1', '100', '10,000'])
ax.minorticks_off()
ax.set_xlabel('L/s for 100 kW, 15 K rise')
sp.save(fig, out / 'cooling_flow.svg')
doms = [('Building', 'fire, utility feed', 3), ('Hall, row', 'row power, coolant', 2), ('Rack', 'power shelf, switch', 2), ('Node', 'one GPU of 8', 1), ('GPU', 'an HBM error', 1)]
for k in (1, 2, 3):
    b = ''
    for i, (nm, what, first) in enumerate(doms):
        op = 1.0 if k >= first else 0.0
        x, y = (6 + i * 22, 6 + i * 84)
        w, h = (508 - i * 44, 458 - i * 84)
        shade = ['#f8fafc', '#f1f5f9', '#e2e8f0', '#EAF1F8', '#d6e2f0'][i]
        stroke = V2['red'] if i == 0 else '#64748b' if i < 3 else V2['c1']
        b += rect(x, y, w, h, shade, stroke, 2.5, 8, op)
        b += text(x + 12, y + 36, nm, 31, V2['red_text'] if i == 0 else stroke, 'bold', 'start', op)
        b += text(x + w - 12, y + 36, what, 27, '#334155', 'normal', 'end', op)
    svg_write(out / f'failure_domains_step{k}.svg', b, w=520, h=470)
chain = [('Full\npeak', 10.8, 'neutral'), ('Local\n45%', 24.0, 'compute'), ('Scaling\n0.51', 47.1, 'network'), ('Checkpoint\n+3%', 48.5, 'memory'), ('Failures\n+10%', 53.3, 'danger'), ('Upkeep\n+5%', 56.0, 'neutral')]
for k, upto in ((1, 2), (2, 3), (3, 6)):
    fig, ax = plt.subplots(figsize=(6.6, 2.5))
    prev = 0
    for i, (lab, v, ck) in enumerate(chain):
        shown = i < upto
        a = 1.0 if shown else 0.0
        if i == 0 or i == 1:
            ax.bar(i, v, 0.62, color=C[ck], alpha=a)
        else:
            ax.bar(i, prev, 0.62, color=C['neutral_l'], alpha=a)
            ax.bar(i, v - prev, 0.62, bottom=prev, color=C[ck], alpha=a)
        label(ax, i, v + 1.7, f'{v:.1f} h', C['text'], shown, ha='center', fontsize=14.5)
        prev = v
    ax.set_xticks(range(len(chain)), [c[0] for c in chain], fontsize=12)
    ax.set_ylim(0, 66)
    ax.set_ylabel('Hours of wall clock')
    ax.text(0, 20.5, 'derived', ha='center', fontsize=12.5, color=C['neutral'], fontweight='bold')
    sp.save(fig, out / f'pod_chain_step{k}.svg')
sp.hbars(out / 'delivered.svg', [('Decode, batch 1\n(FP16)', 0.34, 'memory', '0.34%, a bound'), ('Local training\n(FP16)', 45.0, 'compute', '45%, assumed'), ('Llama 3 405B\n(BF16)', 41.0, 'data', '41% MFU, measured'), ('8,192-GPU scenario\n(FP16)', 19.0, 'network', '19%, derived')], '%', log=False, xlabel='Share of peak that becomes progress, %', size=(4.3, 2.9))
# State per GPU as pipeline stages are added: 2,800 GB / (8 GPUs x stages) (Sec. 2.5.1)
_pipe = [(1, 350.0), (2, 175.0), (4, 87.5), (8, 43.8)]
for k in (1, 2):
    fig, ax = plt.subplots(figsize=(4.4, 2.6))
    for i, (n, v) in enumerate(_pipe):
        a = 1.0 if (k >= 2 or i == 0) else 0.0
        ck = 'data' if v < 80 else 'neutral'
        ax.bar(i, v, 0.62, color=C[ck], alpha=a)
        small = v < 80  # inside the bar, clear of the 80 GB line
        label(ax, i, v / 2 if small else v + 8, f'{v:g}', 'white' if small else C[ck], a > 0, ha='center', va='center' if small else 'bottom', fontsize=12.5 if small else 14.5)
    ax.axhline(80.0, color=C['danger'], lw=2, ls='--')
    ax.text(3.55, 98, '80 GB\nper H100', color=C['danger'], fontsize=13, fontweight='bold', ha='right', va='bottom', linespacing=1.0)
    ax.set_xticks(range(4), [str(n) for n, _ in _pipe])
    ax.set_xlim(-0.55, 3.6)
    ax.set_ylim(0, 400)
    ax.set_yticks([0, 100, 200, 300])
    ax.set_xlabel('Nodes sharing one copy of the model')
    ax.set_ylabel('GB of state per GPU')
    sp.save(fig, out / f'replica_mem_step{k}.svg')
_lo, _hi = (400.0, 700.0)
_ts, _tf = (1.0, 100.0 / 10 ** 3)
_ds, _df = (18.75, 187.5)
_t0 = 0.5
for k in (1, 2):
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(4.3, 3.0), sharex=True, gridspec_kw={'hspace': 0.3})
    a1.plot([0, _t0, _t0 + _ts, 2.2], [_lo, _lo, _hi, _hi], color=C['memory'], lw=2.2)
    a1.plot([0, _t0, _t0 + _tf, 2.2], [_lo, _lo, _hi, _hi], color=C['danger'], lw=2.2, alpha=1.0 if k >= 2 else 0.0)
    a1.set_ylim(_lo - 80, _hi + 130)
    a1.set_yticks([_lo, _hi])
    a1.set_ylabel('Power, W', fontsize=13)
    a1.text(_t0 + _ts - 0.28, _hi - 215, '1 µs edge', color=C['memory'], fontsize=13.5, fontweight='bold')
    a1.text(_t0 + _tf + 0.04, _hi + 25, '100 ns edge', color=C['danger'], fontsize=13.5, fontweight='bold', va='bottom', alpha=1.0 if k >= 2 else 0.0)
    a2.plot([0, _t0, _t0, _t0 + _ts, _t0 + _ts, 2.2], [0, 0, -_ds, -_ds, 0, 0], color=C['memory'], lw=2.2)
    a2.plot([0, _t0, _t0, _t0 + _tf, _t0 + _tf, 2.2], [0, 0, -_df, -_df, 0, 0], color=C['danger'], lw=2.2, alpha=1.0 if k >= 2 else 0.0)
    a2.text(_t0 + _ts - 0.3, -_ds - 12, '−19 mV (2.3%)', color=C['memory'], fontsize=13.5, fontweight='bold', va='top')
    a2.text(_t0 + _tf + 0.06, -_df + 10, '−188 mV (23%)', color=C['danger'], fontsize=13.5, fontweight='bold', va='bottom', alpha=1.0 if k >= 2 else 0.0)
    a2.set_ylim(-_df - 30, 30)
    a2.set_yticks([0, -round(_df, -2)])
    a2.set_ylabel('Dip, mV', fontsize=13)
    a2.set_xlim(0, 2.2)
    a2.set_xlabel('Time, µs', fontsize=13)
    for a in (a1, a2):
        a.tick_params(labelsize=12)
    sp.save(fig, out / f'droop_step{k}.svg')

# Eta GPU-hours bar (replaces inline TikZ on peak-vs-sustained slide)
for k in (1, 2):
    fig, ax = plt.subplots(figsize=(5.8, 1.55))
    ax.barh(1, 1000, 0.56, color=C['compute'])
    ax.text(-35, 1, 'Plan from peak', ha='right', va='center', fontsize=13.5, fontweight='bold', color=C['text'])
    ax.text(1040, 1, '1,000 GPU-hours', va='center', fontsize=13.5, fontweight='bold', color=C['compute'])
    al = 1.0 if k >= 2 else 0.0
    ax.barh(0, 1000, 0.56, color=C['compute'], alpha=al)
    ax.barh(0, 1500, 0.56, left=1000, color=C['compute_l'], edgecolor=C['compute'], lw=1.4, alpha=al)
    ax.text(-35, 0, 'At 40% of peak', ha='right', va='center', fontsize=13.5, fontweight='bold', color=C['text'], alpha=al)
    ax.text(1750, 0, 'lost time', ha='center', va='center', fontsize=12.5, fontweight='bold', color=C['text'], alpha=al)
    ax.text(2540, 0, '2,500', va='center', fontsize=13.5, fontweight='bold', color=C['compute'], alpha=al)
    ax.set_xlim(0, 2950)
    ax.set_ylim(-0.55, 1.55)
    ax.set_yticks([])
    ax.set_xticks([])
    for s in ('left', 'bottom'):
        ax.spines[s].set_visible(False)
    sp.save(fig, out / f'eta_hours_step{k}.svg')

# Explore figure: vol2:fig-node-pcie-numa (4-step NUMA/PCIe/NVSwitch topology)
def _node_numa(step):
    b = ''
    # NUMA domain frames
    b += rect(16, 12, 410, 304, V2['frame_fill'], V2['frame'], 2, 10, dash='7 5')
    b += rect(494, 12, 410, 304, V2['frame_fill'], V2['frame'], 2, 10, dash='7 5')
    b += text(221, 39, 'Socket 0 (NUMA 0)', 26, '#334155', 'bold')
    b += text(699, 39, 'Socket 1 (NUMA 1)', 26, '#334155', 'bold')
    # Static grey topology links
    g_x0 = [76, 172, 268, 364]
    g_x1 = [554, 650, 746, 842]
    b += '<line x1="184" y1="84" x2="224" y2="84" stroke="#94a3b8" stroke-width="3"/>\n'
    b += '<line x1="406" y1="84" x2="514" y2="84" stroke="#94a3b8" stroke-width="3" stroke-dasharray="6 4"/>\n'
    b += '<line x1="696" y1="84" x2="736" y2="84" stroke="#94a3b8" stroke-width="3"/>\n'
    b += '<line x1="315" y1="110" x2="315" y2="146" stroke="#94a3b8" stroke-width="3"/>\n'
    b += '<line x1="605" y1="110" x2="605" y2="146" stroke="#94a3b8" stroke-width="3"/>\n'
    b += '<line x1="184" y1="170" x2="224" y2="170" stroke="#94a3b8" stroke-width="3"/>\n'
    b += '<line x1="696" y1="170" x2="736" y2="170" stroke="#94a3b8" stroke-width="3"/>\n'
    for gx in g_x0:
        b += f'<line x1="315" y1="194" x2="{gx}" y2="238" stroke="#cbd5e1" stroke-width="2.5"/>\n'
        b += f'<line x1="{gx}" y1="296" x2="{gx}" y2="344" stroke="#94a3b8" stroke-width="3"/>\n'
    for gx in g_x1:
        b += f'<line x1="605" y1="194" x2="{gx}" y2="238" stroke="#cbd5e1" stroke-width="2.5"/>\n'
        b += f'<line x1="{gx}" y1="296" x2="{gx}" y2="344" stroke="#94a3b8" stroke-width="3"/>\n'
    b += text(460, 62, 'link', 25, V2['red_text'] if step == 4 else '#475569', 'bold')

    # Highlighted step paths (drawn over base wires, under boxes)
    if step == 1:
        b += f'<line x1="76" y1="296" x2="76" y2="344" stroke="{V2["c1"]}" stroke-width="7"/>\n'
        b += f'<line x1="746" y1="296" x2="746" y2="344" stroke="{V2["c1"]}" stroke-width="7"/>\n'
    elif step == 2:
        b += f'<line x1="184" y1="84" x2="224" y2="84" stroke="{V2["green"]}" stroke-width="6.5"/>\n'
        b += f'<line x1="315" y1="110" x2="315" y2="146" stroke="{V2["green"]}" stroke-width="6.5"/>\n'
        b += f'<line x1="315" y1="194" x2="76" y2="238" stroke="{V2["green"]}" stroke-width="6.5"/>\n'
    elif step == 3:
        b += f'<line x1="184" y1="170" x2="224" y2="170" stroke="{V2["c2"]}" stroke-width="6.5"/>\n'
        b += f'<line x1="315" y1="194" x2="76" y2="238" stroke="{V2["c2"]}" stroke-width="6.5"/>\n'
    elif step == 4:
        b += f'<line x1="696" y1="84" x2="736" y2="84" stroke="{V2["red"]}" stroke-width="6.5" stroke-dasharray="10 5"/>\n'
        b += f'<line x1="406" y1="84" x2="514" y2="84" stroke="{V2["red"]}" stroke-width="6.5" stroke-dasharray="10 5"/>\n'
        b += f'<line x1="315" y1="110" x2="315" y2="146" stroke="{V2["red"]}" stroke-width="6.5" stroke-dasharray="10 5"/>\n'
        b += f'<line x1="315" y1="194" x2="76" y2="238" stroke="{V2["red"]}" stroke-width="6.5" stroke-dasharray="10 5"/>\n'

    def box_style(active, role):
        if not active:
            return ('white', '#94a3b8', '#475569')
        return {
            'c1': (V2['c1_fill'], V2['c1'], V2['c1_text']),
            'green': (V2['green_fill'], V2['green'], '#15803d'),
            'c2': (V2['c2_fill'], V2['c2'], V2['c2_text']),
            'red': (V2['red_fill'], V2['red'], V2['red_text']),
        }[role]

    role = {1: 'c1', 2: 'green', 3: 'c2', 4: 'red'}[step]
    # Row 1: DRAM / CPU
    for name, x, y, w, h, act in [
        ('DRAM 0', 34, 58, 150, 52, step == 2),
        ('CPU 0', 224, 58, 182, 52, step in (2, 4)),
        ('CPU 1', 514, 58, 182, 52, step == 4),
        ('DRAM 1', 736, 58, 150, 52, step == 4),
    ]:
        fc, ec, tc = box_style(act, role)
        b += rect(x, y, w, h, fc, ec, 3 if act else 2, 6)
        b += text(x + w / 2, y + 35, name, 26, tc, 'bold')
    # Row 2: NIC / PCIe switch
    for name, x, y, w, h, act in [
        ('NIC N0-3', 34, 146, 150, 48, step == 3),
        ('PCIe sw 0', 224, 146, 182, 48, step in (2, 3, 4)),
        ('PCIe sw 1', 514, 146, 182, 48, False),
        ('NIC N4-7', 736, 146, 150, 48, False),
    ]:
        fc, ec, tc = box_style(act, role)
        b += rect(x, y, w, h, fc, ec, 3 if act else 2, 6)
        b += text(x + w / 2, y + 33, name, 25, tc, 'bold')
    # Row 3: 8 GPUs
    for idx, gx in enumerate(g_x0 + g_x1):
        act = (idx == 0) or (step == 1 and idx == 6)
        fc, ec, tc = box_style(act, role)
        b += rect(gx - 42, 238, 84, 58, fc, ec, 3.5 if act else 2, 6)
        b += text(gx, 276, f'G{idx}', 27, tc, 'bold')
    # Row 4: NVSwitch bar
    fc, ec, tc = box_style(step == 1, 'c1')
    b += rect(34, 344, 852, 52, fc, ec, 3.5 if step == 1 else 2, 8)
    b += text(460, 379, 'NVSwitch fabric (450 GB/s per GPU, any-to-any)', 26, tc, 'bold')
    # Caption banner
    caps = {
        1: ('NVSwitch G0 ↔ G6: 450 GB/s, zero PCIe or socket hops', V2['c1_text']),
        2: ('Fast path from local memory: DRAM 0 → CPU 0 → PCIe sw 0 → G0', '#15803d'),
        3: ('GPUDirect RDMA: NIC N0 → PCIe sw 0 → G0 (skips CPU and DRAM)', V2['c2_text']),
        4: ('Slow path across sockets: DRAM 1 → CPU 1 → CPU 0 → PCIe sw 0 → G0', V2['red_text']),
    }
    cap, ccol = caps[step]
    b += text(460, 434, cap, 26, ccol, 'bold')
    svg_write(out / f'node_numa_step{step}.svg', b, w=920, h=452)

for k in range(1, 5):
    _node_numa(k)
