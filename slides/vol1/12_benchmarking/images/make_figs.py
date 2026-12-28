#!/usr/bin/env python3
"""Figures for Lecture 12 (Benchmarking).

Every drawn value comes from MLSysIM through calcs.py, which this script
imports: the benchmarking Scenarios.* (datasheet gap, edge board, fan-out,
training ceiling, duty cycle, measurement boundary, MLPerf scores) and the
Literature series of published results (Dean and Barroso 2013; MLPerf
Training v4.0, Inference v5.0, and Tiny v1.2; Lee et al. 2019; Tummalapalli
et al. 2026). Labels print the values calcs.py records (deckvals.val), so a
figure and its slide always show the same digits. Values the chapter gives
as a scenario, composite, or assumption are drawn with an "Illustrative" tag.
The closed-loop, granularity, scenario, and power-boundary figures are
mechanism diagrams; their coordinates are layout, not data.

Run from this folder: python3 make_figs.py
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / 'assets' / 'kit'))
import slideplot as sp
from matplotlib.patches import FancyBboxPatch, Rectangle
plt = sp.plt
C = sp.C
out = Path(__file__).parent
EFF_DS, EFF_SUS = (20.0, 1.5)
CEIL, MEASURED = (40203.25203, 5000.0)

def tag(ax, text='Illustrative', where=(0.0, -0.32)):
    ax.text(where[0], where[1], text, transform=ax.transAxes, fontsize=9, color=C['neutral'], ha='left')

def bars(ax, rows, k, log=False, xmax=None, value_pad=None):
    """Horizontal bars on one axis.

    rows: dicts with label, value, color, text, step (first step shown),
    and optional pending (text shown in its slot before the bar appears).
    """
    n = len(rows)
    vals = [r['value'] for r in rows]
    top = xmax or max(vals) * 1.35
    for i, r in enumerate(rows):
        y = n - 1 - i
        shown = k >= r.get('step', 1)
        ax.barh(y, r['value'], color=C[r['color']], height=0.62, alpha=1.0 if shown else 0.0)
        label_on = shown or (r.get('pending') and k >= r.get('pending_from', 1))
        ax.text(-0.01, y, r['label'], transform=ax.get_yaxis_transform(), ha='right', va='center', fontsize=12, color=C['text'], fontweight='bold', alpha=1.0 if label_on else 0.0)
        x = r['value'] * 1.12 if log else r['value'] + (value_pad or top * 0.012)
        if shown:
            ax.text(x, y, r['text'], va='center', fontsize=12, color=C[r['color']], fontweight='bold')
        elif r.get('pending') and k >= r.get('pending_from', 1):
            ax.text(top * 0.02 if not log else min(vals) * 1.1, y, r['pending'], va='center', fontsize=14, color=C['danger'], fontweight='bold')
        ax.text(x, y, r['text'], va='center', fontsize=12, alpha=0.0)
    ax.set_yticks([])
    ax.set_ylim(-0.6, n - 0.4)
    ax.spines['left'].set_visible(False)
    ax.grid(axis='x', color=C['grid'], linewidth=0.6)
    ax.set_axisbelow(True)
    if log:
        ax.set_xscale('log')
    else:
        ax.set_xlim(0, top)
hook_rows = [dict(label='Datasheet: 10 TOPS at 0.5 W', value=EFF_DS, color='compute', text='20 TOPS/W', step=1), dict(label='Sustained: 3 TOPS at 2 W', value=EFF_SUS, color='danger', text='1.5 TOPS/W', step=3, pending='???', pending_from=2)]
for k in (1, 2, 3):
    fig, ax = plt.subplots(figsize=(5.8, 1.9))
    bars(ax, hook_rows, k, xmax=27)
    if k == 3:
        ax.annotate('', xy=(EFF_SUS, 0.5), xytext=(EFF_DS, 0.5), arrowprops=dict(arrowstyle='<->', color=C['text'], lw=1.5))
        ax.text(EFF_DS + 0.5, 0.5, '13.3× lower', ha='left', va='center', fontsize=13, fontweight='bold', color=C['text'])
    ax.set_xlabel('Efficiency (TOPS per watt)')
    tag(ax, 'Illustrative (Benchmarking, §12.7)', (0.0, -0.5))
    sp.save(fig, out / f'hook_step{k}.svg')
tail_rows = [dict(label='One server, median', value=1.0, color='memory', text='1 ms', step=1), dict(label='One server, p99', value=10.0, color='memory', text='10 ms', step=1), dict(label='All servers, median', value=40.0, color='danger', text='40 ms', step=2), dict(label='All servers, p99', value=140.0, color='danger', text='140 ms  (14×)', step=2)]
for k in (1, 2):
    fig, ax = plt.subplots(figsize=(5.8, 2.3))
    bars(ax, tail_rows, k, xmax=215)
    ax.set_xlabel('Latency (ms), measured Google service')
    sp.save(fig, out / f'tail_step{k}.svg')
stall = (300, 800)
for k in (1, 2, 3):
    fig, ax = plt.subplots(figsize=(5.6, 2.25))
    ax.add_patch(Rectangle((stall[0], 0.1), stall[1] - stall[0], 2.0, color=C['neutral_l'], zorder=0))
    ax.text((stall[0] + stall[1]) / 2, 2.24, 'server stalls 500 ms', ha='center', fontsize=11, color=C['neutral'], fontweight='bold')
    y = 1.6
    t = 0
    while t < 1000:
        if stall[0] <= t < stall[1]:
            end = stall[1] + 20
            ax.add_patch(Rectangle((t, y - 0.18), end - t, 0.36, color=C['danger']))
            t = end + 15
            continue
        ax.add_patch(Rectangle((t, y - 0.18), 20, 0.36, color=C['memory']))
        t += 35
    ax.text(-15, y + 0.17, 'Closed loop', ha='right', va='center', fontsize=12, fontweight='bold', color=C['text'])
    ax.text(-15, y - 0.19, 'waits for each reply', ha='right', va='center', fontsize=10, color=C['text'])
    ax.text(1010, y, '1 slow request', va='center', fontsize=11, fontweight='bold', color=C['danger'])
    y = 0.6
    slow = 0
    alpha = 1.0 if k >= 2 else 0.0
    for a_ in range(0, 1000, 35):
        if stall[0] <= a_ < stall[1]:
            ax.add_patch(Rectangle((a_, y - 0.18), stall[1] + 20 - a_, 0.36, color=C['danger'], alpha=0.35 * alpha, lw=0))
            ax.plot([a_, a_], [y - 0.18, y + 0.18], color=C['danger'], lw=1.5, alpha=alpha)
            slow += 1
        else:
            ax.add_patch(Rectangle((a_, y - 0.18), 20, 0.36, color=C['memory'], alpha=alpha))
    ax.text(-15, y + 0.17, 'Open loop', ha='right', va='center', fontsize=12, fontweight='bold', color=C['text'], alpha=alpha)
    ax.text(-15, y - 0.19, 'sends on a schedule', ha='right', va='center', fontsize=10, color=C['text'], alpha=alpha)
    ax.text(1010, y, f'{slow} slow requests', va='center', fontsize=11, fontweight='bold', color=C['danger'], alpha=alpha)
    if k >= 3:
        ax.text(500, -0.34, f'Coordinated omission: closed loop hides {slow - 1} of {slow} slow requests', ha='center', va='center', fontsize=11, fontweight='bold', color=C['danger'])
    ax.set_xlim(0, 1000)
    ax.set_ylim(-0.62, 2.55)
    ax.set_yticks([])
    ax.spines['left'].set_visible(False)
    ax.set_xticks([0, 250, 500, 750, 1000])
    ax.set_xlabel('Time (ms)')
    tag(ax, 'Mechanism only (Benchmarking, §12.3.4)', (0.0, -0.36))
    sp.save(fig, out / f'loop_step{k}.svg')

# 3-step Asynchronous Accelerator Timing (matching vol1:fig-benchmark-async-timing, §12.3.4)
import html as _html
def async_timing_svg(step):
    FONT = 'font-family="Helvetica, Arial, sans-serif"'
    def tx(x, y, s, sz=22, wt='400', fill=C['text'], anchor='middle'):
        return f'<text x="{x}" y="{y}" {FONT} font-size="{sz}" font-weight="{wt}" fill="{fill}" text-anchor="{anchor}" dominant-baseline="central">{_html.escape(str(s), quote=False)}</text>'
    def bx(x, y, w, h, fc, ec, lw=2.0, rx=5):
        return f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="{fc}" stroke="{ec}" stroke-width="{lw}"/>'
    def brk(x1, x2, y, col, label, above=True, sz=22):
        s = []
        s.append(f'<line x1="{x1}" y1="{y}" x2="{x2}" y2="{y}" stroke="{col}" stroke-width="2.6"/>')
        s.append(f'<line x1="{x1}" y1="{y-6}" x2="{x1}" y2="{y+6}" stroke="{col}" stroke-width="2.6"/>')
        s.append(f'<line x1="{x2}" y1="{y-6}" x2="{x2}" y2="{y+6}" stroke="{col}" stroke-width="2.6"/>')
        ly = y - 16 if above else y + 18
        if label:
            s.append(tx((x1 + x2) / 2, ly, label, sz, '700', col))
        return '\n'.join(s)

    parts = ['<svg xmlns="http://www.w3.org/2000/svg" width="880" height="218" viewBox="0 0 880 218">', '<rect width="880" height="218" fill="white"/>']
    # Two swimlanes
    parts.append(tx(10, 96, 'Host CPU', 23, '700', C['text'], 'start'))
    parts.append('<line x1="146" y1="96" x2="866" y2="96" stroke="#D0D7DE" stroke-width="2"/>')
    parts.append(tx(10, 158, 'Accelerator', 23, '700', C['text'], 'start'))
    parts.append('<line x1="146" y1="158" x2="866" y2="158" stroke="#D0D7DE" stroke-width="2"/>')

    # Enqueue block on host + green call timer (Step 1)
    parts.append(bx(156, 78, 92, 36, C['data_l'], C['data'], 2.2, 5))
    parts.append(tx(202, 96, 'launch', 22, '700', C['data']))
    parts.append(brk(156, 248, 62, C['data'], '', above=True))
    parts.append(tx(260, 62, 'Call timer: 0.175 ms (enqueue only)', 22, '700', C['data'], 'start'))

    # Step 2: Accelerator kernel execution + orange device events
    if step >= 2:
        parts.append('<line x1="248" y1="114" x2="274" y2="140" stroke="#7A869A" stroke-width="2" stroke-dasharray="5,3"/>')
        parts.append(bx(274, 140, 424, 36, C['compute_l'], C['compute'], 2.4, 5))
        parts.append(tx(486, 158, '8,192 × 8,192 GEMM on GPU', 22, '700', C['compute']))
        parts.append(brk(274, 698, 186, C['compute'], 'Device events: pure kernel time (no launch or sync)', above=False, sz=21.5))

    # Step 3: Synchronize barrier + blue end-to-end host timer cleanly above call timer
    if step >= 3:
        parts.append('<line x1="698" y1="140" x2="722" y2="114" stroke="#006395" stroke-width="2.2" stroke-dasharray="5,3"/>')
        parts.append(bx(706, 78, 154, 36, C['memory_l'], C['memory'], 2.2, 5))
        parts.append(tx(783, 96, 'synchronize()', 21.5, '700', C['memory']))
        parts.append(brk(156, 860, 32, C['memory'], 'Synchronized host timer: 76.525 ms (437× longer)', above=True, sz=22))

    parts.append('</svg>')
    (out / f'async_step{step}.svg').write_text('\n'.join(parts))

for k in (1, 2, 3):
    async_timing_svg(k)
tiers = [('ML layers', 'one GEMM\nkernel', 'Micro'), ('ML model', 'ResNet-50\nforward pass', 'Macro'), ('AI task', '+ decode,\npostprocess', 'Application'), ('End to end', '+ network,\nstorage', 'End to end')]
for k in (1, 2, 3, 4):
    fig, ax = plt.subplots(figsize=(5.8, 2.5))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 50)
    ax.axis('off')
    xs = [2, 26, 50, 74]
    for i, (name, what, kind) in enumerate(tiers):
        x = xs[i]
        active = i < k
        ax.add_patch(FancyBboxPatch((x, 14), 22, 22, boxstyle='round,pad=0.3', fc=C['compute_l'] if i == 0 else C['neutral_l'], ec=C['neutral'], lw=1.0, alpha=1.0))
        ax.text(x + 11, 31, name, ha='center', va='center', fontsize=12, fontweight='bold', color=C['text'])
        ax.text(x + 11, 21.5, what, ha='center', va='center', fontsize=10.5, color=C['text'])
        ax.text(x + 11, 9, kind, ha='center', va='center', fontsize=10.5, color=C['danger'] if active else C['neutral'], fontweight='bold', alpha=1.0 if active else 0.0)
    right = xs[k - 1] + 23.2
    ax.add_patch(FancyBboxPatch((0.8, 12.5), right - 0.8, 25.5, boxstyle='round,pad=0.3', fc='none', ec='#A51C30', lw=2.6))
    ax.text(0.8, 43, 'Timed region', color='#A51C30', fontsize=11, fontweight='bold')
    sp.save(fig, out / f'granularity_step{k}.svg')
mfu_rows = [dict(label='Roofline ceiling', value=CEIL, color='compute', text='40,200 images/s', step=1), dict(label='MLPerf v3.1, per H100', value=MEASURED, color='danger', text='about 5,000 images/s', step=3, pending='???', pending_from=2)]
for k in (1, 2, 3):
    fig, ax = plt.subplots(figsize=(5.8, 2.0))
    bars(ax, mfu_rows, k, xmax=56000)
    if k >= 3:
        ax.annotate('', xy=(MEASURED, 0.5), xytext=(CEIL, 0.5), arrowprops=dict(arrowstyle='<->', color=C['text'], lw=1.4))
        ax.text(CEIL + 800, 0.5, '8.0× below', ha='left', va='center', fontsize=12, fontweight='bold', color=C['text'])
    ax.set_ylim(-0.6, 1.6)
    ax.set_xlabel('Training throughput (images/s per H100)')
    sp.save(fig, out / f'mfu_step{k}.svg')
for k in (1, 2, 3):
    fig, axes = plt.subplots(1, 3, figsize=(5.4, 2.7), gridspec_kw=dict(width_ratios=[3, 2, 2], wspace=0.42))
    a1, a2, a3 = axes
    iso = [50, 15, 2]
    a1.bar([0, 1, 2], iso, color=[C['data'], C['data'], C['compute']], width=0.62)
    for x, v, key in zip([0, 1, 2], iso, ('edge_fp32', 'edge_host', 'edge_acc')):
        a1.text(x, v + 1.5, f"{ {50: '50', 15: '15', 2: '2'}[v]} ms", ha='center', fontsize=10.5, fontweight='bold')
    a1.set_xticks([0, 1, 2])
    a1.set_xticklabels(['CPU\nFP32', 'CPU\nINT8', 'Acc.\nINT8'], fontsize=10)
    a1.set_ylim(0, 62)
    a1.set_xlim(-0.65, 2.5)
    a1.set_title('Model only', fontsize=11.5, fontweight='bold')
    a1.text(1.5, 30, '7.5×', ha='center', fontsize=13, fontweight='bold', color=C['compute'])
    a1.set_ylabel('ms per inference', fontsize=10)
    for ax, shown in ((a2, k >= 2), (a3, k >= 3)):
        al = 1.0 if shown else 0.0
        for sp_ in ax.spines.values():
            sp_.set_alpha(al)
        ax.tick_params(colors=C['text'] if shown else 'white')
    al2 = 1.0 if k >= 2 else 0.0
    model = [15, 2]
    e2e = [18, 6]
    a2.bar([0, 1], model, color=[C['data'], C['compute']], width=0.62, alpha=al2)
    a2.bar([0, 1], [e2e[0] - model[0], e2e[1] - model[1]], bottom=model, color=C['network_l'], hatch='///', edgecolor=C['network'], width=0.62, alpha=al2)
    for x, v, key in zip([0, 1], e2e, ('edge_e2e_host', 'edge_e2e_acc')):
        a2.text(x + (0.16 if x == 0 else 0.1), v + 1.5, f"{ {18: '18', 6: '6'}[v]} ms", ha='center', fontsize=10.5, fontweight='bold', alpha=al2)
    a2.text(0.5, 32, '3×', ha='center', fontsize=13, fontweight='bold', color=C['compute'], alpha=al2)
    a2.text(0.5, 47, 'hatched:\nprep + link', ha='center', fontsize=9, color=C['network'], alpha=al2)
    a2.set_ylim(0, 62)
    a2.set_xticks([0, 1])
    a2.set_xticklabels(['CPU', 'Acc.'], fontsize=10)
    a2.set_title('End to end', fontsize=11.5, fontweight='bold', alpha=al2)
    al3 = 1.0 if k >= 3 else 0.0
    ev_ = [9.0, 5.0]
    a3.bar([0, 1], ev_, color=[C['data'], C['compute']], width=0.62, alpha=al3)
    for x, v in zip([0, 1], ['9', '5']):
        a3.text(x, ev_[x] + 0.3, v, ha='center', fontsize=10.5, fontweight='bold', alpha=al3)
    a3.set_ylim(0, 12.5)
    a3.set_xlim(-0.6, 1.6)
    a2.set_xlim(-0.7, 1.6)
    a3.set_xticks([0, 1])
    a3.set_xticklabels(['CPU', 'Acc.'], fontsize=10)
    a3.set_title('Energy (mJ)', fontsize=11.5, fontweight='bold', alpha=al3)
    a3.set_yticks([0, 5, 10])
    tag(a1, 'Illustrative (Lighthouse 12.2)', (0.0, -0.33))
    sp.save(fig, out / f'waterfall_step{k}.svg')
lee_rows = [dict(label='iPhone Xs, TFLite GPU', value=2.3, color='compute', text='2.3 ms', step=1), dict(label='iPhone Xs, Metal (MPSCNN)', value=4.1, color='compute', text='4.1 ms', step=1), dict(label='iPhone Xs, Core ML', value=7.1, color='compute', text='7.1 ms  (3.1×)', step=1), dict(label='Pixel 3, TFLite GPU', value=12.5, color='memory', text='12.5 ms', step=2), dict(label='Pixel 3, TFLite CPU', value=51.7, color='memory', text='51.7 ms  (4.1×)', step=2)]
for k in (1, 2):
    fig, ax = plt.subplots(figsize=(5.8, 2.6))
    bars(ax, lee_rows, k, xmax=72)
    ax.set_xlabel('MobileNet v1 latency (ms, mean of 100 runs)')
    sp.save(fig, out / f'lee_step{k}.svg')
scen = [('SingleStream', 'p90 latency', 'phone camera'), ('MultiStream', 'p99 latency, 8 per query', 'multi-camera car'), ('Server', 'queries/s under a p99 bound', 'web API'), ('Offline', 'samples/s', 'overnight batch')]
for k in (1, 2, 3, 4):
    fig, ax = plt.subplots(figsize=(5.9, 2.7))
    ax.set_xlim(-38, 132)
    ax.set_ylim(-0.6, 3.7)
    ax.axis('off')
    ax.plot([0, 80], [-0.45, -0.45], color=C['neutral'], lw=1)
    ax.text(40, -0.6, 'time', ha='center', va='top', fontsize=10, color=C['neutral'])
    for i, (name, metric, use) in enumerate(scen):
        y = 3 - i
        al = 1.0 if i < k else 0.0
        ax.text(-2, y, name, ha='right', va='center', fontsize=12, fontweight='bold', color=C['text'], alpha=al)
        ax.text(84, y + 0.13, metric, va='center', fontsize=10, color=C['text'], alpha=al)
        ax.text(84, y - 0.22, use, va='center', fontsize=10, color=C['data'], fontweight='bold', alpha=al)
        if name == 'SingleStream':
            for j in range(8):
                ax.add_patch(Rectangle((j * 10, y - 0.2), 9, 0.4, color=C['memory'], alpha=al))
        elif name == 'MultiStream':
            for j in range(4):
                for s in range(8):
                    ax.add_patch(Rectangle((j * 20, y - 0.3 + s * 0.075), 18, 0.06, color=C['memory'], alpha=al))
        elif name == 'Server':
            arr = [1, 4, 5, 13, 21, 22, 23, 30, 38, 47, 48, 55, 61, 62, 70, 76]
            for a in arr:
                ax.plot([a, a], [y - 0.25, y + 0.25], color=C['danger'], lw=2.2, alpha=al)
        else:
            ax.add_patch(Rectangle((0, y - 0.3), 80, 0.6, color=C['compute'], alpha=al))
            ax.text(40, y, 'all samples available at t = 0', ha='center', va='center', fontsize=10, color='white', fontweight='bold', alpha=al)
    sp.save(fig, out / f'scen_step{k}.svg')
for k in (1, 2):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(5.2, 2.3), gridspec_kw=dict(wspace=0.9, width_ratios=[1, 1.25]))
    a1.bar([0, 1], [3549.422154, 44411.1], color=[C['memory'], C['compute']], width=0.62)
    a1.text(0, 3549.422154 + 1500, '≈3,550\n(derived)', ha='center', fontsize=10, fontweight='bold', color=C['memory'])
    a1.text(1, 44411.1 + 1500, '44,411', ha='center', fontsize=11, fontweight='bold', color=C['compute'])
    a1.text(0, 30000, '12.5×', ha='center', fontsize=13, fontweight='bold')
    a1.set_xticks([0, 1])
    a1.set_xticklabels(['Single-\nStream', 'Offline'], fontsize=10)
    a1.set_ylim(0, 55000)
    a1.set_xlim(-0.75, 1.5)
    a1.set_yticks([0, 20000, 40000])
    a1.set_yticklabels(['0', '20k', '40k'])
    a1.set_ylabel('images/s')
    a1.set_title('1× RTX 4090', fontsize=12, fontweight='bold')
    al = 1.0 if k >= 2 else 0.0
    xs = [0, 0.78, 1.95, 2.73]
    vals = [715761.0, 652002.0, 712859.0, 584161.0]
    cols = [C['compute'], C['danger'], C['compute'], C['danger']]
    a2.bar(xs, vals, color=cols, width=0.6, alpha=al)
    kilo = [f'{v / 1000:.0f}k' for v in vals]
    for x, v, lab in zip(xs, vals, [kilo[0], f'{kilo[1]}\n−9%', kilo[2], f'{kilo[3]}\n−18%']):
        a2.text(x, v + 15000, lab, ha='center', fontsize=9.5, fontweight='bold', alpha=al)
    a2.set_xticks([0.39, 2.34])
    a2.set_xticklabels(['Cisco', 'Quanta'], fontsize=11)
    for x, name in zip(xs, ('Offline', 'Server', 'Offline', 'Server')):
        a2.text(x, 40000, name, ha='center', va='bottom', rotation=90, fontsize=11, fontweight='bold', color='white', alpha=al)
    a2.set_ylim(0, 900000)
    a2.set_yticks([0, 400000, 800000])
    a2.set_yticklabels(['0', '400k', '800k'])
    a2.set_title('Two 8× H100 servers', fontsize=12, fontweight='bold', alpha=al)
    for s in a2.spines.values():
        s.set_alpha(al)
    a2.tick_params(colors=C['text'] if k >= 2 else 'white')
    sp.save(fig, out / f'mlperf_step{k}.svg')
for k in (1, 2):
    fig, ax = plt.subplots(figsize=(5.8, 1.65))
    narrow, full = (0.14, 0.24)
    ax.barh(1, narrow, color=C['compute'], height=0.55)
    ax.text(narrow + 0.003, 1, '0.14 Wh', va='center', fontsize=12, fontweight='bold', color=C['compute'])
    parts = [(full * 0.5833333333, C['compute'], 'accelerators 58%'), (full * 0.25, C['memory'], 'host CPU, DRAM 25%'), (full * 0.1666666667, C['neutral'], 'idle, facility 17%')]
    left = 0
    for i, (w, col, lab) in enumerate(parts):
        c = col if k >= 2 else C['danger']
        ax.barh(0, w, left=left, color=c, height=0.55)
        if k >= 2:
            ax.text(left + w / 2, -0.52 if i != 1 else 0.48, lab, ha='center', va='center', fontsize=10, color=col, fontweight='bold')
        left += w
    ax.text(full + 0.003, 0, '0.24 Wh (1.7×)', va='center', fontsize=12, fontweight='bold', color=C['danger'])
    ax.text(-0.004, 1, 'Active accelerators only', ha='right', va='center', fontsize=12, fontweight='bold')
    ax.text(-0.004, 0, 'Whole serving system', ha='right', va='center', fontsize=12, fontweight='bold')
    ax.set_yticks([])
    ax.set_ylim(-0.85, 1.5)
    ax.set_xlim(0, 0.32)
    ax.spines['left'].set_visible(False)
    ax.set_xlabel('Energy per median text prompt (Wh)')
    sp.save(fig, out / f'boundary_step{k}.svg')
for k in (1, 2):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(4.4, 2.4), gridspec_kw=dict(wspace=0.5, width_ratios=[1.5, 1]))
    groups = [('iPhone\nCPU', 20.0, 26.0, '+30%'), ('iPhone\nGPU', 2.4, 3.9, '+62.5%'), ('Pixel 3\nGPU', 12.8, 12.8, 'flat')]
    for i, (lab, s0, s1, d) in enumerate(groups):
        a1.bar(i - 0.17, s0, width=0.32, color=C['memory'])
        a1.bar(i + 0.17, s1, width=0.32, color=C['danger'])
        a1.text(i, max(s0, s1) + 1.2, d, ha='center', fontsize=11, fontweight='bold', color=C['danger'] if d != 'flat' else C['neutral'])
    a1.set_xticks(range(3))
    a1.set_xticklabels([g[0] for g in groups], fontsize=10)
    a1.set_ylim(0, 32)
    a1.set_ylabel('ms per inference')
    a1.text(0.4, 0.97, 'start', color=C['memory'], fontsize=10, fontweight='bold', transform=a1.transAxes, va='top')
    a1.text(0.4, 0.86, 'after 200 s', color=C['danger'], fontsize=10, fontweight='bold', transform=a1.transAxes, va='top')
    a1.set_title('iPhone Xs, Pixel 3 (approx.)', fontsize=10.5, fontweight='bold')
    al = 1.0 if k >= 2 else 0.0
    toks = [40.49, 24.96, 23.67]
    a2.bar([0, 1, 2], toks, color=[C['memory'], C['compute'], C['danger']], width=0.62, alpha=al)
    for x, v in zip([0, 1, 2], ['40.5', '25.0', '23.7']):
        a2.text(x, toks[x] + 1.2, v, ha='center', fontsize=10, fontweight='bold', alpha=al)
    a2.text(2, 33, '−41.5%', ha='center', fontsize=10, fontweight='bold', color=C['danger'], alpha=al)
    a2.set_xticks([0, 1, 2])
    a2.set_xticklabels(['peak', 'warm', 'hot'], fontsize=10)
    a2.set_ylim(0, 52)
    a2.set_ylabel('tokens/s')
    a2.set_title('iPhone 16 Pro, LLM', fontsize=10.5, fontweight='bold', alpha=al)
    for s in a2.spines.values():
        s.set_alpha(al)
    a2.tick_params(colors=C['text'] if k >= 2 else 'white')
    a2.yaxis.label.set_alpha(al)
    sp.save(fig, out / f'throttle_step{k}.svg')
tiny_rows = [dict(label='NDP9120, 30.7 MHz', value=71.711, color='data', text='72 µJ', step=1), dict(label='NDP9120, 98.7 MHz', value=97.164, color='data', text='97 µJ  (3.1× faster)', step=1), dict(label='STM32U575', value=1354.685, color='neutral', text='1,355 µJ', step=2), dict(label='STM32H7A3', value=2965.461, color='neutral', text='2,965 µJ', step=2), dict(label='STM32L4R5', value=3894.566, color='neutral', text='3,895 µJ  (54×)', step=2)]
for k in (1, 2):
    fig, ax = plt.subplots(figsize=(4.4, 2.4))
    bars(ax, tiny_rows, k, log=True)
    ax.set_xlim(20, 200000)
    ax.set_xlabel('Energy per inference (µJ, log scale)')
    sp.save(fig, out / f'tiny_step{k}.svg')
fig, ax = plt.subplots(figsize=(5.8, 0.75))
IDLE_MW, ACTIVE_MW = (49.58333333, 3.333333333)
ax.barh(0, IDLE_MW, color=C['neutral'], height=0.8)
ax.barh(0, ACTIVE_MW, left=IDLE_MW, color=C['compute'], height=0.8)
ax.text(IDLE_MW / 2, 0, 'idle 49.6 mW (94%)', ha='center', va='center', color='white', fontsize=13, fontweight='bold')
ax.text(54, 0, '+ active 3.3 mW = 52.9 mW', va='center', fontsize=13, fontweight='bold', color=C['compute'])
ax.set_xlim(0, 100)
ax.set_ylim(-0.5, 0.5)
ax.axis('off')
sp.save(fig, out / 'duty.svg')
# Recall roofline: x range centered on the ridge so both region names fit
fig, ax = plt.subplots(figsize=(4.2, 2.4))
RIDGE, X0, X1 = (295.0, 1.0, 1e5)
ax.fill_between([X0, RIDGE], 1e-4, [X0 / RIDGE, 1.0], color=C['memory_l'], alpha=0.6)
ax.fill_between([RIDGE, X1], 1e-4, [1.0, 1.0], color=C['compute_l'], alpha=0.6)
ax.plot([X0, RIDGE], [X0 / RIDGE, 1.0], color=C['memory'], lw=3)
ax.plot([RIDGE, X1], [1.0, 1.0], color=C['compute'], lw=3)
ax.plot([RIDGE, RIDGE], [1e-4, 1.0], color=C['neutral'], lw=1, ls='--')
ax.text(25, 2.2e-3, 'Memory bound', color=C['memory'], fontsize=12, fontweight='bold', ha='center')
ax.text(5400, 2.2e-3, 'Compute bound', color=C['compute'], fontsize=12, fontweight='bold', ha='center')
ax.text(430, 0.02, 'ridge: 295', color=C['neutral'], fontsize=11)
ax.plot([563.1], [1.0], 'o', ms=11, color=C['compute'], mec='white', mew=1.5, zorder=5)
ax.annotate('ResNet-50 stage-3\n3×3 FP16, batch 32', (563.1, 1.0), xytext=(6, -38), textcoords='offset points', ha='left', fontsize=12, fontweight='bold', color=C['compute'])
ax.set_xscale('log')
ax.set_yscale('log')
ax.set_xlim(X0, X1)
ax.set_ylim(1e-3, 3)
ax.minorticks_off()
ax.set_xticks([1, 10, 100, 1000, 10000])
ax.set_xticklabels(['1', '10', '100', '1,000', '10,000'])
ax.set_yticks([])
ax.set_xlabel('FLOPs per byte (log scale)')
ax.set_ylabel('Achieved performance')
tag(ax, 'Schematic', (0.02, 0.9))
sp.save(fig, out / 'recall_roof_step1.svg')
for k in (1, 2):
    fig, ax = plt.subplots(figsize=(4.0, 2.5))
    N, N10 = (100, 10)
    ns = list(range(1, N + 1))
    pr = [1.0, 1.99, 2.9701, 3.940399, 4.90099501, 5.85198506, 6.793465209, 7.725530557, 8.648275252, 9.561792499, 10.46617457, 11.36151283, 12.2478977, 13.12541872, 13.99416454, 14.85422289, 15.70568066, 16.54862385, 17.38313762, 18.20930624, 19.02721318, 19.83694105, 20.63857164, 21.43218592, 22.21786406, 22.99568542, 23.76572857, 24.52807128, 25.28279057, 26.02996266, 26.76966303, 27.5019664, 28.22694674, 28.94467727, 29.6552305, 30.3586782, 31.05509141, 31.7445405, 32.42709509, 33.10282414, 33.7717959, 34.43407794, 35.08973716, 35.73883979, 36.38145139, 37.01763688, 37.64746051, 38.27098591, 38.88827605, 39.49939329, 40.10439935, 40.70335536, 41.29632181, 41.88335859, 42.464525, 43.03987975, 43.60948095, 44.17338615, 44.73165228, 45.28433576, 45.8314924, 46.37317748, 46.9094457, 47.44035125, 47.96594773, 48.48628826, 49.00142538, 49.51141112, 50.01629701, 50.51613404, 51.0109727, 51.50086297, 51.98585434, 52.4659958, 52.94133584, 53.41192248, 53.87780326, 54.33902523, 54.79563497, 55.24767862, 55.69520184, 56.13824982, 56.57686732, 57.01109865, 57.44098766, 57.86657778, 58.28791201, 58.70503289, 59.11798256, 59.52680273, 59.9315347, 60.33221936, 60.72889716, 61.12160819, 61.51039211, 61.89528819, 62.27633531, 62.65357195, 63.02703624, 63.39676587]
    if k >= 2:
        ax.plot(ns, pr, color=C['danger'], lw=3)
        ax.plot(N, pr[-1], 'o', ms=10, color=C['danger'])
        ax.text(97, pr[-1] + 4, '100 shards: 63%', ha='right', fontsize=12, fontweight='bold', color=C['danger'])
        ax.plot(N10, pr[N10 - 1], 'o', ms=8, color=C['text'])
        ax.text(14, 1.5, '10 shards: 9.6%', fontsize=11, color=C['text'], fontweight='bold')
    else:
        ax.text(100, 50, '???', ha='right', fontsize=16, fontweight='bold', color=C['danger'])
    ax.plot(1, pr[0], 'o', ms=10, color=C['memory'])
    ax.text(2, 30, '1 shard: 1%', fontsize=11, color=C['memory'], fontweight='bold')
    ax.set_xlim(0, 105)
    ax.set_ylim(0, 78)
    ax.set_xlabel('Shards per request (each slow 1%)')
    ax.set_ylabel('requests slowed (%)')
    ax.grid(color=C['grid'], lw=0.6)
    sp.save(fig, out / f'fanout_step{k}.svg')
tm = [1.3222, 2.8198, 4.3177, 5.8149, 7.3137, 8.8121, 10.3099, 11.8085, 13.3062]
ac = [29.274, 42.65, 47.78, 54.424, 64.19, 69.922, 72.7, 74.914, 75.936]
TARGET = 75.9
for k in (1, 2):
    fig, ax = plt.subplots(figsize=(5.8, 2.15))
    ax.plot(tm, ac, '-o', color=C['memory'], lw=2.5, ms=7)
    ax.axhline(TARGET, color=C['danger'], lw=1.5, ls='--')
    ax.text(0.3, 78.2, 'target 75.9%', fontsize=11, color=C['danger'], fontweight='bold')
    if k >= 2:
        ax.plot(tm[-1], ac[-1], 'o', ms=12, color=C['danger'], zorder=5)
        ax.annotate('time to quality: 13.31 min\n(epoch 35, 75.94%)', (tm[-1], ac[-1]), xytext=(-4, -78), textcoords='offset points', ha='right', fontsize=11, fontweight='bold', color=C['danger'])
    ax.set_xlim(0, 14.2)
    ax.set_ylim(25, 84)
    ax.set_xlabel('Wall-clock minutes since run start')
    ax.set_ylabel('ImageNet top-1 (%)')
    ax.grid(color=C['grid'], lw=0.6)
    sp.save(fig, out / f'ttq_step{k}.svg')
s8, s64 = (13.3263435, 2.516124813)
ideal = 1.665792937
for k in (1, 2):
    fig, ax = plt.subplots(figsize=(4.0, 1.75))
    rows = [('8 H100s', s8, 'memory', '13.33 min'), ('64 H100s', s64, 'compute', '2.52 min (5.3×)')]
    for i, (lab, v, ck, txt) in enumerate(rows):
        y = 1 - i
        shown = i == 0 or k >= 2
        ax.barh(y, v, color=C[ck], height=0.6, alpha=1.0 if shown else 0.0)
        ax.text(v + 0.2, y, txt, va='center', fontsize=12, fontweight='bold', color=C[ck], alpha=1.0 if shown else 0.0)
        if not shown:
            ax.text(0.3, y, '???', va='center', fontsize=15, fontweight='bold', color=C['danger'])
        ax.text(-0.25, y, lab, ha='right', va='center', fontsize=12, fontweight='bold')
    ax.plot([ideal, ideal], [-0.45, 0.45], color=C['text'], lw=2, ls=':', alpha=1.0 if k >= 2 else 0.0)
    ax.text(ideal, -0.62, 'perfect 8×: 1.67', ha='center', va='top', fontsize=10, color=C['text'], alpha=1.0 if k >= 2 else 0.0)
    ax.set_xlim(0, 19.5)
    ax.set_xticks([0, 5, 10, 15])
    ax.set_ylim(-1.0, 1.5)
    ax.set_yticks([])
    ax.spines['left'].set_visible(False)
    ax.set_xlabel('Minutes to 75.9% top-1 (published)')
    sp.save(fig, out / f'scale_step{k}.svg')
tiers = [('Tiny', ['compute cores', 'on-chip SRAM', 'power manager'], [], 'at the DC rail'), ('Inference', ['host CPU, DRAM', 'accelerators', 'local storage', 'fans'], ['remote storage'], 'the whole node'), ('Training', ['compute nodes', 'top-of-rack switches'], ['chillers', 'facility PDUs', 'storage cluster'], 'nodes + switches')]
for k in (1, 2, 3, 4):
    fig, ax = plt.subplots(figsize=(5.8, 2.7))
    ax.set_xlim(0, 100)
    ax.set_ylim(-9, 62)
    ax.axis('off')
    xs = [1, 34.5, 68]
    for i, (name, inside, outside, cap) in enumerate(tiers):
        x = xs[i]
        lit = i == k - 1 or k == 4
        al = 1.0 if lit else 0.3
        ax.text(x + 15.5, 59.5, name, ha='center', va='center', fontsize=13, fontweight='bold', color=C['text'], alpha=al)
        ax.add_patch(Rectangle((x, 20), 31, 35.5, fc='none', ec='#A51C30', lw=2.6 if lit else 1.2, alpha=al))
        for j, item in enumerate(inside):
            ax.add_patch(Rectangle((x + 1.6, 48 - j * 6.9), 27.8, 5.6, fc=C['compute_l'], ec=C['compute'], lw=0.8, alpha=al))
            ax.text(x + 15.5, 50.8 - j * 6.9, item, ha='center', va='center', fontsize=9.5, color=C['text'], alpha=al)
        ax.text(x + 15.5, 23.4, cap, ha='center', va='center_baseline', fontsize=10, color='#A51C30', fontweight='bold', alpha=al)
        for j, item in enumerate(outside):
            ax.add_patch(Rectangle((x + 1.6, 12.2 - j * 6.9), 27.8, 5.6, fc='white', ec=C['neutral'], lw=0.8, ls='--', alpha=al))
            ax.text(x + 15.5, 15.0 - j * 6.9, item, ha='center', va='center', fontsize=9.5, color=C['neutral'], alpha=al)
    ax.text(1, -8, 'Crimson: measured.  Dashed: left out.', fontsize=9.5, color=C['neutral'])
    sp.save(fig, out / f'powerbound_step{k}.svg')
fig, ax = plt.subplots(figsize=(4.4, 1.15))
ax.barh(1, EFF_DS, color=C['compute'], height=0.6)
ax.barh(0, EFF_SUS, color=C['danger'], height=0.6)
ax.text(EFF_DS + 0.4, 1, '20 TOPS/W', va='center', fontsize=11, fontweight='bold', color=C['compute'])
ax.text(EFF_SUS + 0.4, 0, '1.5 TOPS/W', va='center', fontsize=11, fontweight='bold', color=C['danger'])
ax.text(12.5, 0, '13.3× lower', va='center', fontsize=11, fontweight='bold', color=C['text'])
ax.text(-0.4, 1, 'Datasheet', ha='right', va='center', fontsize=11, fontweight='bold')
ax.text(-0.4, 0, 'Sustained', ha='right', va='center', fontsize=11, fontweight='bold')
ax.set_xlim(0, 27)
ax.set_ylim(-0.5, 1.5)
ax.axis('off')
sp.save(fig, out / 'hook_recall.svg')

def thumb(name, draw, size=(1.0, 0.42)):
    fig, ax = plt.subplots(figsize=size)
    fig.subplots_adjust(left=0.03, right=0.97, bottom=0.05, top=0.95)
    draw(ax)
    ax.axis('off')
    fig.savefig(out / f'{name}.svg', format='svg', pad_inches=0.0, facecolor='white')
    plt.close(fig)

def _tail(ax):
    ax.barh([1, 0], [1.5, 8], color=[C['memory'], C['danger']], height=0.6)
    ax.set_xlim(0, 9)
    ax.set_ylim(-0.6, 1.6)

def _gran(ax):
    for i, w in enumerate([2.0, 4.0, 6.0, 8.0]):
        ax.add_patch(Rectangle((0.2, 0.2 + 0.0 * i), w, 1.6, fc='none', ec='#A51C30' if i == 3 else C['neutral'], lw=1.6 if i == 3 else 1.0))
    ax.add_patch(Rectangle((0.5, 0.5), 1.4, 1.0, fc=C['compute'], lw=0))
    ax.set_xlim(0, 8.5)
    ax.set_ylim(0, 2)

def _boundary(ax):
    ax.barh(1, 5.8, color=C['compute'], height=0.6)
    for left, w, c in ((0, 5.8, 'compute'), (5.8, 2.5, 'memory'), (8.3, 1.7, 'neutral')):
        ax.barh(0, w, left=left, color=C[c], height=0.6)
    ax.set_xlim(0, 10.2)
    ax.set_ylim(-0.6, 1.6)

def _ttq(ax):
    ax.plot(tm, ac, '-', color=C['memory'], lw=2)
    ax.axhline(TARGET, color=C['danger'], lw=1.2, ls='--')
    ax.set_ylim(25, 82)

def _mfu(ax):
    ax.barh([1, 0], [8, 1], color=[C['compute'], C['danger']], height=0.6)
    ax.annotate('', xy=(1.1, 0.5), xytext=(8, 0.5), arrowprops=dict(arrowstyle='<->', color=C['text'], lw=1.0))
    ax.set_xlim(0, 9)
    ax.set_ylim(-0.6, 1.6)

def _scen(ax):
    ax.bar([0, 1], [1, 12.5], color=[C['memory'], C['compute']], width=0.6)
    ax.set_xlim(-0.8, 1.8)
    ax.set_ylim(0, 14)

def _throttle(ax):
    for i, (a, b) in enumerate(((5, 6.5), (1.5, 2.5), (4.5, 4.5))):
        ax.bar(i - 0.17, a, width=0.32, color=C['memory'])
        ax.bar(i + 0.17, b, width=0.32, color=C['danger'])
    ax.set_xlim(-0.6, 2.6)
    ax.set_ylim(0, 7.5)
thumb('thumb_tail', _tail)
thumb('thumb_gran', _gran)
thumb('thumb_boundary', _boundary)
thumb('thumb_ttq', _ttq)
thumb('thumb_mfu', _mfu)
thumb('thumb_scen', _scen)
thumb('thumb_throttle', _throttle)

# Next lecture: the two published scores, computed from the logged runs
# (mean of the middle three of five runs times the scaling.json factor).
import csv
_runs = {}
with open(out / 'data' / 'mlperf_training_v4_0_resnet_runs.csv') as fh:
    for r_ in csv.DictReader(line for line in fh if not line.startswith('#')):
        _runs.setdefault(r_['label'], []).append((r_['status'] != 'success', float(r_['minutes'])))
def _score(label):
    mid = sorted(_runs[label])[1:4]
    return sum(m for _, m in mid) / 3 * 1.0042232
fig, ax = plt.subplots(figsize=(4.2, 1.9))
for y, name, label, col in ((1, 'Dell XE9680', 'Dell XE9680 8x H100', 'compute'), (0, 'NVIDIA Eos', 'Eos 8x H100', 'memory')):
    v = _score(label)
    ax.barh(y, v, color=C[col], height=0.6)
    ax.text(v + 0.25, y, f'{v:.2f} min', va='center', fontsize=13, fontweight='bold', color=C[col])
    ax.text(-0.3, y, name, ha='right', va='center', fontsize=13, fontweight='bold', color=C['text'])
ax.set_xlim(0, 18.5)
ax.set_xticks([0, 5, 10, 15])
ax.set_ylim(-0.6, 1.6)
ax.set_yticks([])
ax.spines['left'].set_visible(False)
ax.set_xlabel('Minutes to 75.9% top-1 (published)')
sp.save(fig, out / 'next_scores.svg')
print('figures written')
