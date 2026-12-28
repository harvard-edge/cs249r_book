#!/usr/bin/env python3
"""Figures for Volume II, Lecture 0 (course overview).

Every value comes from calcs.py, which reads MLSysIM; this file types only
years, layout, and label offsets.

  - GPT-3: training work over one A100's peak, compared with the estimated
    time on 10,000 V100s (Models.Language.GPT3; Patterson et al. 2021). Introduction Sec. 1.1.
  - Landmark accelerator counts: Literature.TrainingRuns and the model
    registry, as plotted in the Introduction's cluster-size figure (Sec. 1.1,
    figure 2); the fit is Scenarios.LandmarkClusterGrowth2012to2024. GPT-3's
    point is an estimate (Langston 2020).
  - The stack with each lecture on its row (kit stack_build8 canvas).

Run from this folder: python3 make_figs.py
"""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / 'assets' / 'kit'))
import slideplot as sp
out = Path(__file__).parent
FONT = 'Helvetica, Arial, sans-serif'
sp.hbars_steps(out / 'gpt3_days', [('One A100', 11648.3, 'neutral', '32 years'), ('10,000 V100s', 14.8, 'memory', '≈15 days (estimate)')], 'days', xlabel='GPT-3 training time (days, log)', size=(3.8, 2.2))

def cluster_counts():
    rows = [
        ('AlexNet', 2012, 2.0, False, (8, -3, 'left'), 1),
        ('Megatron-LM', 2019, 512.0, False, (-8, 4, 'right'), 1),
        ('GPT-3 (estimate)', 2020, 10000.0, True, (-10, 0, 'right'), 1),
        ('PaLM', 2022, 6144.0, False, (0, 13, 'center'), 1),
        ('LLaMA 1', 2023, 2048.0, False, (0, -17, 'center'), 1),
        ('DeepSeek-V3', 2024, 2048.0, False, (9, 0, 'left'), 1),
        ('Llama 3', 2024, 16384.0, False, (9, 4, 'left'), 2),
    ]
    _, slope, intercept = (1.933702688, 0.286389701, -575.7588173)
    xs = np.linspace(2011.5, 2024.5, 100)
    for step in (1, 2):
        fig, ax = sp.plt.subplots(figsize=(5.7, 2.4))
        a2 = 1.0 if step >= 2 else 0.0
        ax.plot(xs, 10 ** (intercept + slope * xs), '--', color=sp.C['neutral'], lw=1.5, alpha=a2)
        ax.text(2021.0, 40, 'fit: about 2× per year', color=sp.C['neutral'], fontsize=12, fontweight='bold', rotation=0, ha='center', alpha=a2)
        for name, yr, n, est, (dx, dy, ha), first in rows:
            a = 1.0 if step >= first else 0.0
            col = sp.C['danger'] if name == 'Llama 3' else sp.C['memory']
            ax.plot([yr], [n], 'o', ms=10, mfc='white' if est else col, mec=col, mew=2, zorder=5, alpha=a)
            ax.annotate(name, (yr, n), xytext=(dx, dy), textcoords='offset points', ha=ha, va='center', fontsize=12, color=col, fontweight='bold', alpha=a)
        ax.set_yscale('log')
        ax.set_ylim(1, 100000.0)
        ax.set_xlim(2011.3, 2026.3)
        ax.set_yticks([1, 10, 100, 1000, 10000])
        ax.set_yticklabels(['1', '10', '100', '1,000', '10,000'])
        ax.set_xticks([2012, 2014, 2016, 2018, 2020, 2022, 2024])
        ax.set_ylabel('Accelerators')
        ax.grid(axis='y', color=sp.C['grid'], linewidth=0.6)
        ax.set_axisbelow(True)
        sp.save(fig, out / f'cluster_counts_step{step}.svg')
cluster_counts()
kit = Path(__file__).resolve().parents[3] / 'assets' / 'kit' / 'vol2'
stack_svg = (kit / 'stack_build8.svg').read_text()
ACCENT = '#1F407A'
ROW_Y = {'Facility': 418.25, 'Fabric': 362.5, 'Execution': 306.75, 'Control': 251.0, 'Serving': 195.25, 'Operations': 139.5, 'Assurance': 83.75, 'Governance': 28.0}
ON_ROW = {'Facility': ['L2'], 'Fabric': ['L3', 'L4'], 'Execution': ['L5', 'L6'], 'Control': ['L7', 'L8'], 'Serving': ['L9', 'L10', 'L11'], 'Operations': ['L12'], 'Assurance': ['L13', 'L14'], 'Governance': ['L15', 'L16']}

def badge(x, y, w, h, label, size=26):
    return f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{h / 2}" fill="#FFFFFF" stroke="{ACCENT}" stroke-width="1.5"/>\n<text x="{x + w / 2}" y="{y + h / 2}" font-family="{FONT}" font-size="{size}" font-weight="700" fill="{ACCENT}" text-anchor="middle" dominant-baseline="central">{label}</text>\n'
badges = ''
for row, labels in ON_ROW.items():
    right = 710
    for label in reversed(labels):
        w = 66 if len(label) <= 2 else 80
        badges += badge(right - w, ROW_Y[row] + 4, w, 40, label)
        right -= w + 6
(out / 'stack_lectures.svg').write_text(stack_svg.replace('</svg>', badges + '</svg>'))

# BLOOM crash / save-interval timeline (F15)
def _bloom_save_timeline():
    # One time axis in hours, so both save intervals meet the same crash.
    x = lambda h: 250 + 75 * h
    crash = x(7 + 50 / 60)
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 900 212" width="900" height="212" font-family="{FONT}">',
        '<rect width="900" height="212" fill="white"/>',
        f'<text x="{crash + 10:.1f}" y="24" font-size="24" font-weight="700" fill="#b91c1c" text-anchor="end">crash at 7:50</text>',
        '<text x="232" y="74" font-size="24" fill="#0f172a" text-anchor="end">Save every 8 h</text>',
        f'<rect x="{x(0)}" y="42" width="{crash - x(0):.1f}" height="48" fill="#fee2e2" stroke="#dc2626" stroke-width="2"/>',
        f'<text x="{(x(0) + crash) / 2:.1f}" y="74" font-size="24" font-weight="700" fill="#b91c1c" text-anchor="middle">7 h 50 m of training lost</text>',
        '<text x="232" y="138" font-size="24" fill="#0f172a" text-anchor="end">Save every 4 h</text>',
        f'<rect x="{x(0)}" y="106" width="{x(4) - x(0)}" height="48" fill="#dcfce7" stroke="#16a34a" stroke-width="2"/>',
        f'<text x="{x(2)}" y="138" font-size="24" font-weight="700" fill="#15803d" text-anchor="middle">4 h saved</text>',
        f'<rect x="{x(4)}" y="106" width="{crash - x(4):.1f}" height="48" fill="#fee2e2" stroke="#dc2626" stroke-width="2"/>',
        f'<text x="{(x(4) + crash) / 2:.1f}" y="138" font-size="24" font-weight="700" fill="#b91c1c" text-anchor="middle">at most 4 h lost</text>',
        f'<line x1="{crash:.1f}" y1="32" x2="{crash:.1f}" y2="166" stroke="#dc2626" stroke-width="4"/>',
        f'<line x1="{x(0)}" y1="172" x2="{x(8)}" y2="172" stroke="#475569" stroke-width="2"/>',
    ]
    for h in (0, 4, 8):
        svg.append(f'<line x1="{x(h)}" y1="172" x2="{x(h)}" y2="180" stroke="#475569" stroke-width="2"/>')
        svg.append(f'<text x="{x(h)}" y="204" font-size="22" fill="#475569" text-anchor="middle">{h} h</text>')
    svg.append('</svg>')
    (out / 'bloom_save_timeline.svg').write_text('\n'.join(svg) + '\n')

# BLOOM 52-node reserve grid (F16): 48 active (blue) + 4 reserve (amber)
def _bloom_reserve_grid():
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 460 220" width="460" height="220" font-family="{FONT}">',
        '<rect width="460" height="220" fill="white"/>',
        '<text x="230" y="24" font-size="20" font-weight="700" fill="#0f172a" text-anchor="middle">52 nodes of 8 A100 GPUs (416 total)</text>',
    ]
    # 13 cols x 4 rows = 52 nodes; last 4 are reserve
    cw, ch, gap = 28, 28, 6
    x0 = (460 - (13 * cw + 12 * gap)) / 2
    y0 = 40
    for idx in range(52):
        r, c = divmod(idx, 13)
        x = x0 + c * (cw + gap)
        y = y0 + r * (ch + gap)
        is_res = idx >= 48
        fc = '#fef3c7' if is_res else '#EAF1F8'
        ec = '#d97706' if is_res else '#1F407A'
        sw = '2.5' if is_res else '1.6'
        svg.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{cw}" height="{ch}" rx="4" fill="{fc}" stroke="{ec}" stroke-width="{sw}"/>')
    svg.append('<rect x="28" y="186" width="18" height="18" rx="3" fill="#EAF1F8" stroke="#1F407A" stroke-width="1.6"/>')
    svg.append('<text x="54" y="201" font-size="18" font-weight="700" fill="#14294E">48 active (384 GPUs)</text>')
    svg.append('<rect x="252" y="186" width="18" height="18" rx="3" fill="#fef3c7" stroke="#d97706" stroke-width="2.5"/>')
    svg.append('<text x="278" y="201" font-size="18" font-weight="700" fill="#b45309">4 reserve (32 GPUs)</text>')
    svg.append('</svg>')
    (out / 'bloom_reserve_grid.svg').write_text('\n'.join(svg) + '\n')

# One BLOOM node: 8 GPUs on NVLink, 4 Omni-Path links out (BigScience tr11-176B-ml README)
def _bloom_node():
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 360 256" width="360" height="256" font-family="{FONT}">',
        '<rect width="360" height="256" fill="white"/>',
        '<text x="180" y="24" font-size="24" font-weight="700" fill="#0f172a" text-anchor="middle">One of 48 nodes in the job</text>',
        f'<rect x="8" y="38" width="344" height="156" rx="10" fill="white" stroke="{ACCENT}" stroke-width="2.5"/>',
    ]
    for i in range(8):
        r, c = divmod(i, 4)
        x, y = 20 + 82 * c, 48 + 94 * r
        y0, y1 = (y + 42, 98) if r == 0 else (134, y)
        svg.append(f'<line x1="{x + 37}" y1="{y0}" x2="{x + 37}" y2="{y1}" stroke="{ACCENT}" stroke-width="3"/>')
        svg.append(f'<rect x="{x}" y="{y}" width="74" height="42" rx="5" fill="#EAF1F8" stroke="{ACCENT}" stroke-width="2"/>')
        svg.append(f'<text x="{x + 37}" y="{y + 29}" font-size="24" font-weight="700" fill="#14294E" text-anchor="middle">GPU</text>')
    svg.append(f'<rect x="20" y="98" width="320" height="36" rx="5" fill="{ACCENT}"/>')
    svg.append('<text x="180" y="124" font-size="24" font-weight="700" fill="white" text-anchor="middle">NVLink</text>')
    for k in range(4):
        svg.append(f'<line x1="{57 + 82 * k}" y1="195" x2="{57 + 82 * k}" y2="220" stroke="#d97706" stroke-width="4"/>')
    svg.append('<text x="180" y="246" font-size="24" font-weight="700" fill="#b45309" text-anchor="middle">4 Omni-Path links out</text>')
    svg.append('</svg>')
    (out / 'bloom_node.svg').write_text('\n'.join(svg) + '\n')

# Prediction 1: the 48 nodes BLOOM used beside twice as many, one square per node
def _bloom_double_nodes():
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 430 230" width="430" height="230" font-family="{FONT}">',
        '<rect width="430" height="230" fill="white"/>',
    ]
    for x0, cols, label in ((8, 6, '48 nodes'), (172, 12, '96 nodes')):
        for i in range(8 * cols):
            r, c = divmod(i, cols)
            svg.append(f'<rect x="{x0 + 21 * c}" y="{8 + 21 * r}" width="17" height="17" rx="3" fill="#EAF1F8" stroke="{ACCENT}" stroke-width="1.6"/>')
        svg.append(f'<text x="{x0 + (21 * cols - 4) / 2}" y="212" font-size="26" font-weight="700" fill="#14294E" text-anchor="middle">{label}</text>')
    svg.append('</svg>')
    (out / 'bloom_double_nodes.svg').write_text('\n'.join(svg) + '\n')

# Coordination picture for the C3 slide: healthy nodes wait until a spare replaces a failed one
def _coord_barrier():
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 360 220" width="360" height="220" font-family="{FONT}">',
        '<rect width="360" height="220" fill="#f8fafc" stroke="#7c3aed" stroke-width="2.5" rx="10"/>',
    ]
    rows = [('Node 1: ready', '#EAF1F8', '#1F407A', '#14294E'), ('Node 2: ready', '#EAF1F8', '#1F407A', '#14294E'),
            ('Node 3: failed', '#fee2e2', '#dc2626', '#b91c1c'), ('Spare: joins', '#dcfce7', '#16a34a', '#15803d')]
    for i, (label, fill, edge, ink) in enumerate(rows):
        y = 16 + 48 * i
        svg.append(f'<rect x="16" y="{y}" width="190" height="42" rx="5" fill="{fill}" stroke="{edge}" stroke-width="2"/>')
        svg.append(f'<text x="111" y="{y + 29}" font-size="24" font-weight="700" fill="{ink}" text-anchor="middle">{label}</text>')
    svg += [
        '<line x1="222" y1="16" x2="222" y2="202" stroke="#7c3aed" stroke-width="3.5" stroke-dasharray="6 4"/>',
        '<text x="289" y="102" font-size="26" font-weight="700" fill="#6d28d9" text-anchor="middle">All wait,</text>',
        '<text x="289" y="134" font-size="26" font-weight="700" fill="#6d28d9" text-anchor="middle">then go</text>',
        '</svg>',
    ]
    (out / 'coord_barrier.svg').write_text('\n'.join(svg) + '\n')

# Course rhythm: three steps on one line, in the volume accent
def _course_rhythm():
    steps = [('Read', 'Chapter sections before', 'class at mlsysbook.ai'),
             ('Act', 'Predict, estimate, or', 'discuss every 15 min'),
             ('Defend', 'Check napkin math', 'against real fleet data')]
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 900 200" width="900" height="200" font-family="{FONT}">',
        '<rect width="900" height="200" fill="white"/>',
        f'<line x1="150" y1="34" x2="750" y2="34" stroke="{ACCENT}" stroke-width="3"/>',
    ]
    for i, (name, a, b) in enumerate(steps):
        cx = 150 + 300 * i
        svg += [
            f'<circle cx="{cx}" cy="34" r="26" fill="{ACCENT}" stroke="white" stroke-width="8"/>',
            f'<text x="{cx}" y="42" font-size="24" font-weight="700" fill="white" text-anchor="middle">{i + 1}</text>',
            f'<text x="{cx}" y="104" font-size="32" font-weight="700" fill="{ACCENT}" text-anchor="middle">{name}</text>',
            f'<text x="{cx}" y="148" font-size="24" fill="#0f172a" text-anchor="middle">{a}</text>',
            f'<text x="{cx}" y="180" font-size="24" fill="#0f172a" text-anchor="middle">{b}</text>',
        ]
    svg.append('</svg>')
    (out / 'course_rhythm.svg').write_text('\n'.join(svg) + '\n')

_bloom_save_timeline()
_bloom_reserve_grid()
_bloom_node()
_bloom_double_nodes()
_coord_barrier()
_course_rhythm()
print('figures written')
