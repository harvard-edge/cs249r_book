#!/usr/bin/env python3
"""Figures for Lecture 14 (ML Operations).

Every value is sourced. "Chapter" means the rendered ML Operations chapter.

  - Zillow Offers, homes bought, sold, and in inventory: Zillow Group Q2 2021
    shareholder letter (3,805 bought, 2,086 sold, 3,142 in inventory) and Q3
    2021 shareholder letter (9,680 bought, 3,032 sold, 9,790 in inventory,
    8,172 under contract), SEC Form 8-K exhibits 99.3, August and November
    2021.
  - Wild-Time: chapter figure 1 (Yao et al. 2022): training-period against
    later-period scores, Yearbook 98.0 to 79.5, MIMIC mortality AUC 90.9 to
    72.9, MIMIC readmission 73.0 to 61.3, HuffPost 79.4 to 70.4, arXiv 53.8 to
    45.9, FMoW 58.1 to 54.1 (values from the figure's alt text).
  - Operations loop and its machine costs: chapter Sec. 14.1 and table 1.
  - Google outage causes: Papasian and Underwood, "How ML Breaks", USENIX
    OpML 2020 slides, "Finding #1" bar chart; outages by how characteristic of
    ML the cause was, 0 to 4: about 61, 0, 9, 2, 24 of 96 (read from chart).
  - Correction cascade: chapter figure 4; Zillow chain from the Q3 2021
    shareholder letter.
  - Automation break-even: Napkin Math 14.1 (80 h pipeline, 4 h a week of
    manual work, 20 weeks). The 1 h a week upkeep line is derived from the
    chapter's statement that each week recovers only the difference.
  - Parity replay: chapter Sec. 14.3.1 (45 against 12 minutes, 8 percent
    accuracy loss, the swapped-value counterexample), illustrative scenario.
  - Knight Capital: SEC Release No. 34-70694 (2013), paragraphs 15 to 19.
    "About 10:15" is the 9:30 open plus the order's "approximately 45
    minutes".
  - Node-day memory map: chapter figure 9 and table 11 (100 GB of tables on
    two H100s, four H100s for six hours of retraining, one free copy slot).
  - Rollback state: chapter Sec. 14.4.3 and Checkpoint 14.2 (embedding
    dimension change, cached state restored with the weights).
  - Derived values (Wild-Time drops, break-even weeks, node-day counts, A/B
    users per variant) come from calcs.py in this folder.
  - Part 2 figures (detection time, Rabanser, silent-failure cost, retraining
    cadence, freshness, T*, slices, iceberg) moved to Lecture 14b and are
    generated there.

Plots are drawn small (about 3 to 5 in wide) because the slide shows them at
about 5 cm tall; drawn at that size their 11 to 13 pt type stays at 8 pt or
more on the slide.

Run from this folder: python3 make_figs.py
"""
_VALS = {'zq2_bought': '3,805', 'zq2_sold': '2,086', 'zq2_inv': '3,142', 'zq3_bought': '9,680', 'zq3_sold': '3,032', 'zq3_inv': '9,790', 'zq3_contract': '8,172', 'z_bought_per_sold': 'three', 'z_writedown_m': '304', 'z_q4_low_m': '240', 'z_q4_high_m': '265', 'z_staff_pct': '25', 'wt_min_drop': '4', 'wt_max_drop': '18.5', 'dlrm_gb': '100', 'h100_gb': '80', 'per_copy': '2', 'per_copy_words': 'two', 'acc0_pct': '94', 'acc4_pct': '88', 'drift_week': '4', 'drift_week_words': 'four', 'noticed_week': '8', 'noticed_week_words': 'eight', 'outages_total': '96', 'outages_not_ml': '61', 'outages_all_ml': '24', 'auto_build_h': '80', 'auto_manual_h': '4', 'auto_be': '20', 'auto_upkeep_h': '1', 'auto_net_h': '3', 'auto_be_up': '27', 'auto_be_up_1': '26.7', 'churn_build_h': '120', 'churn_manual_h': '5', 'churn_upkeep_h': '1', 'churn_be': '24', 'churn_be_up': '30', 'skew_pct': '1', 'skew_qpd_m': '1', 'skew_cost_err': '0.10', 'skew_cost_yr': '365,000', 'sre_change_pct': '70', 'knight_servers': '8', 'knight_servers_words': 'eight', 'knight_updated': '7', 'knight_updated_words': 'seven', 'knight_loss_m': '460', 'knight_min': '45', 'knight_orders': '212', 'knight_exec_m': '4', 'knight_stocks': '154', 'knight_shares_m': '397', 'knight_emails': '97', 'knight_fine_m': '12', 'knight_alert_h': '8', 'knight_alert_min': '01', 'knight_open_h': '9', 'knight_open_min': '30', 'knight_end_h': '10', 'knight_end_min': '15', 'canary_pct': '5', 'canary_rest_pct': '95', 'ramp_0': '5', 'ramp_1': '25', 'ramp_2': '50', 'ramp_3': '100', 'argo_w0': '20', 'argo_w1': '40', 'argo_w2': '60', 'argo_w3': '80', 'argo_pause_min': '10', 'argo_threshold': '0.95', 'argo_interval_min': '5', 'argo_limit': '3', 'argo_limit_words': 'three', 'argo_abort': '4', 'ab_base_pct': '5', 'ab_base_pct_1': '5.0', 'ab_rel_pct': '2', 'ab_target_pct': '5.1', 'ab_conf_pct': '95', 'ab_power_pct': '80', 'ab_avail': '25,000', 'ab_needed': '745,644', 'ab_mde_pp': '0.55', 'ab_mde_rate': '5.55', 'ab_mde_rel': '11', 'ab_mde_pp_book': '0.5', 'node_gpus_words': 'eight', 'node_gpus': '8', 'two_copies': '4', 'two_copies_words': 'four', 'retrain_gpus': '4', 'retrain_gpus_words': 'four', 'retrain_h': '6', 'retrain_h_words': 'six', 'retrain_gpu_h': '24', 'free_copies_words': 'one', 'resnet_mb': '51.1', 'kws_kb': '200', 'kws_banks_kb': '400', 'flash_mb': '4'}
import math
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / 'assets' / 'kit'))
import slideplot as sp
plt = sp.plt
out = Path(__file__).parent
C = sp.C
FONT = 'Helvetica, Arial, sans-serif'

def svg_open(w=900, h=500):
    marks = ''.join((f'<marker id="ar{k}" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5" markerHeight="5" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="{col}"/></marker>' for k, col in (('n', '#555555'), ('d', C['data']), ('r', C['danger']), ('b', C['memory']), ('l', '#BBBBBB'), ('o', C['compute']))))
    return [f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">', f'<defs>{marks}</defs>', f'<rect width="{w}" height="{h}" fill="white"/>']

def text(x, y, s, size=24, color=None, weight='normal', anchor='middle', opacity=1.0):
    color = color or C['text']
    s = s.replace('&', '&amp;').replace('<', '&lt;')
    return f'<text x="{x}" y="{y}" font-family="{FONT}" font-size="{size}" font-weight="{weight}" fill="{color}" text-anchor="{anchor}" opacity="{opacity}">{s}</text>'

def rect(x, y, w, h, fill, stroke, sw=2.5, rx=8, dash=None, opacity=1.0):
    d = f' stroke-dasharray="{dash}"' if dash else ''
    return f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"{d} opacity="{opacity}"/>'

def line(x1, y1, x2, y2, color='#555555', w=3, marker='n', dash=None, opacity=1.0):
    d = f' stroke-dasharray="{dash}"' if dash else ''
    m = f' marker-end="url(#ar{marker})"' if marker else ''
    return f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{color}" stroke-width="{w}"{d}{m} opacity="{opacity}"/>'

def path(d, color='#555555', w=3, marker='n', dash=None, fill='none'):
    ds = f' stroke-dasharray="{dash}"' if dash else ''
    m = f' marker-end="url(#ar{marker})"' if marker else ''
    return f'<path d="{d}" stroke="{color}" stroke-width="{w}" fill="{fill}"{ds}{m}/>'

def save_svg(parts, name):
    (out / name).write_text('\n'.join(parts + ['</svg>']) + '\n')

def note(ax, s, x=0.0, y=-0.3):
    ax.text(x, y, s, transform=ax.transAxes, fontsize=9, color=C['neutral'], ha='left')

def small_hbars(path_, rows, size, xlim, ticks, ticklabels, xlabel, log=False, label_x=None, value_pad=None):
    """Two or three labeled horizontal bars drawn small for a column slot.
    rows: (label, value, color_key, printed value), top to bottom."""
    fig, ax = plt.subplots(figsize=size)
    n = len(rows)
    for i, (lab, v, ck, s_) in enumerate(rows):
        y = n - 1 - i
        ax.barh(y, v, color=C[ck], height=0.62)
        x_text = v * 1.25 if log else v + value_pad
        ax.text(x_text, y, s_, va='center', fontsize=12, color=C[ck], fontweight='bold')
        ax.text(label_x, y, lab + ' ', ha='right', va='center', fontsize=12, fontweight='bold', color=C['text'])
    if log:
        ax.set_xscale('log')
        ax.minorticks_off()
    ax.set_xlim(*xlim)
    ax.set_xticks(ticks)
    ax.set_xticklabels(ticklabels, fontsize=11)
    ax.set_yticks([])
    ax.set_ylim(-0.6, n - 0.4)
    ax.spines['left'].set_visible(False)
    ax.grid(axis='x', color=C['grid'], linewidth=0.6)
    ax.set_axisbelow(True)
    ax.set_xlabel(xlabel, fontsize=11)
    sp.save(fig, out / path_)
cats = ['Bought', 'Sold', 'In inventory']
q2 = [3805.0, 2086.0, 3142.0]
q3 = [9680.0, 3032.0, 9790.0]
for k in (1, 2):
    fig, ax = plt.subplots(figsize=(4.6, 2.1))
    w = 0.4
    a = 1.0 if k == 2 else 0.0
    for i, v in enumerate(q2):
        ax.bar(i - w / 2, v, w, color=C['neutral'])
        ax.text(i - w / 2, v + 250, f'{v:,.0f}', ha='center', va='bottom', fontsize=10, color=C['neutral'], fontweight='bold')
    for i, v in enumerate(q3):
        ax.bar(i + w / 2, v, w, color=C['danger'], alpha=a)
        ax.text(i + w / 2, v + 250, f'{v:,.0f}', ha='center', va='bottom', fontsize=10, color=C['danger'], fontweight='bold', alpha=a)
    ax.text(2 + w / 2 + 0.24, 7500, '+8,172\nunder\ncontract', ha='left', va='center', fontsize=11, color=C['danger'], alpha=a)
    ax.text(-0.5, 12300, 'Q2 2021', color=C['neutral'], fontsize=12, fontweight='bold', ha='left')
    ax.text(0.45, 12300, 'Q3 2021', color=C['danger'], fontsize=12, fontweight='bold', ha='left', alpha=a)
    ax.set_xticks(range(3))
    ax.set_xticklabels(cats, fontsize=12, fontweight='bold')
    ax.set_xlim(-0.6, 3.05)
    ax.set_ylim(0, 13200)
    ax.set_ylabel('Homes', fontsize=11)
    ax.set_yticks([0, 5000, 10000])
    ax.set_yticklabels(['0', '5,000', '10,000'], fontsize=11)
    ax.grid(axis='y', color=C['grid'], linewidth=0.6)
    ax.set_axisbelow(True)
    sp.save(fig, out / f'zillow_step{k}.svg')
wild = [('Yearbook portraits', 98.0, 79.5), ('MIMIC mortality (AUC)', 90.9, 72.9), ('MIMIC readmission', 73.0, 61.3), ('HuffPost news', 79.4, 70.4), ('arXiv papers', 53.8, 45.9), ('FMoW satellite', 58.1, 54.1)]
drops = ['18.5', '18.0', '11.7', '9.0', '7.8', '4.0']
for k in (1, 2):
    fig, ax = plt.subplots(figsize=(4.4, 2.5))
    n = len(wild)
    for i, (name, a_, b_) in enumerate(wild):
        y = n - 1 - i
        hi = k == 1 or i in (0, n - 1)
        alpha = 1.0 if hi else 0.65
        ax.plot([b_, a_], [y, y], color=C['neutral_l'], lw=6, zorder=1, alpha=alpha, solid_capstyle='round')
        ax.plot([a_], [y], 'o', ms=10, color=C['memory'], zorder=3, alpha=alpha)
        ax.plot([b_], [y], 'o', ms=10, color=C['danger'], zorder=3, alpha=alpha)
        ax.text(a_ + 1.6, y, f'−{drops[i]}', va='center', fontsize=12, fontweight='bold', color=C['danger'] if hi else C['neutral'])
        ax.text(41, y, name, va='center', ha='right', fontsize=12, color=C['text'], alpha=max(alpha, 0.8))
    ax.text(wild[0][1], n - 0.3, 'training\nperiod', color=C['memory'], fontsize=11, ha='center', va='bottom', fontweight='bold')
    ax.text(wild[0][2], n - 0.3, 'later\nperiod', color=C['danger'], fontsize=11, ha='center', va='bottom', fontweight='bold')
    ax.set_yticks([])
    ax.set_ylim(-0.6, n - 0.4)
    ax.set_xlim(42, 108)
    ax.set_xticks([50, 60, 70, 80, 90, 100])
    ax.tick_params(labelsize=11)
    ax.spines['left'].set_visible(False)
    ax.set_xlabel('Score on held-out test data (percent)', fontsize=11)
    ax.grid(axis='x', color=C['grid'], linewidth=0.6)
    ax.set_axisbelow(True)
    sp.save(fig, out / f'wildtime_step{k}.svg')
loop = [('Detect', 450, 62, 'telemetry bytes per second', '', 'right'), ('Diagnose', 735, 180, 'replay over', 'logged requests', 'below'), ('Decide', 645, 372, 'accelerator-hours', 'for a retraining run', 'below'), ('Release', 255, 372, 'a second resident copy:', '100 GB of tables', 'below'), ('Recover', 165, 180, 'a known-good', 'version kept warm', 'below')]
for k in (1, 2, 3, 4):
    p = svg_open(900, 480)
    p.append('<ellipse cx="450" cy="225" rx="285" ry="160" fill="none" stroke="#BBBBBB" stroke-width="3" stroke-dasharray="8 6"/>')
    p.append(text(450, 222, 'Ranking service', 27, C['neutral'], 'bold'))
    p.append(text(450, 254, '(illustrative)', 24, C['neutral']))
    for x1, y1, x2, y2 in ((572, 84, 650, 122), (722, 300, 700, 338), (535, 385, 370, 385), (195, 340, 175, 300), (240, 120, 320, 84)):
        p.append(line(x1, y1, x2, y2, '#888888', 3.5, 'n'))
    for i, (nm, cx, cy, c1, c2, where) in enumerate(loop):
        lit = k >= 2 and i < 2 or (k >= 3 and i >= 2)
        later = k == 4 and i < 3
        if later:
            lit = False
        cost_col = C['neutral'] if later else C['compute']
        p.append(rect(cx - 95, cy - 30, 190, 60, C['compute_l'] if lit else '#F4F4F4', C['compute'] if lit else '#999999', 3, 10))
        p.append(text(cx, cy + 10, nm, 29, '#999999' if later else C['text'], 'bold'))
        if not lit and not later:
            continue
        if where == 'right':
            p.append(text(cx + 108, cy + 9, c1, 24, cost_col, 'normal' if later else 'bold', 'start'))
        else:
            p.append(rect(cx - 125, cy + 38, 250, 64, 'white', 'white', 0, 4))
            p.append(text(cx, cy + 62, c1, 24, cost_col, 'normal' if later else 'bold'))
            p.append(text(cx, cy + 92, c2, 24, cost_col, 'normal' if later else 'bold'))
    if k == 4:
        p.append(text(450, 292, 'Part 1: orange', 24, C['compute'], 'bold'))
        p.append(text(450, 322, 'Part 2: gray', 24, C['neutral']))
    save_svg(p, f'oploop_step{k}.svg')
vals = [61, 0, 9, 2, 24]
cols = [C['memory'], C['neutral'], C['neutral'], C['neutral'], C['compute']]
for k in (1, 2):
    fig, ax = plt.subplots(figsize=(3.6, 2.4))
    for i, v in enumerate(vals):
        if k == 1 and i > 0:
            continue
        ax.bar(i, v, 0.62, color=cols[i])
        ax.text(i, v + 1.5, f'{v}', ha='center', va='bottom', fontsize=12, fontweight='bold', color=cols[i])
    ax.set_xlim(-0.55, 4.55)
    ax.set_xticks(range(5))
    ax.set_xticklabels(['0\nnot ML', '1', '2', '3', '4\nall ML'], fontsize=11)
    ax.set_ylim(0, 72)
    ax.set_yticks([0, 20, 40, 60])
    ax.tick_params(axis='y', labelsize=11)
    ax.set_ylabel('Outages (of 96)', fontsize=11)
    ax.set_xlabel('How ML-specific the cause was', fontsize=11)
    ax.grid(axis='y', color=C['grid'], linewidth=0.6)
    ax.set_axisbelow(True)
    sp.save(fig, out / f'outages_step{k}.svg')

def chain(p, y, boxes, color, fill):
    xs = [12 + i * 225 for i in range(len(boxes))]
    for i, (a_, b_) in enumerate(boxes):
        p.append(rect(xs[i], y, 196, 80, fill, color, 2.5, 8))
        p.append(text(xs[i] + 98, y + 34, a_, 26, C['text'], 'bold'))
        p.append(text(xs[i] + 98, y + 64, b_, 23, color))
        if i < len(boxes) - 1:
            p.append(line(xs[i] + 198, y + 40, xs[i + 1] - 4, y + 40, '#555555', 3, 'n'))
    return xs
for k in (1, 2):
    p = svg_open(900, 450)
    p.append(text(12, 30, 'Models that correct each other', 24, C['neutral'], 'bold', 'start'))
    xs = chain(p, 92, [('Model A', 'base prediction'), ('Model B', 'corrects A'), ('Model C', 'corrects B'), ('Model D', 'corrects C')], C['memory'], C['memory_l'])
    p.append(path(f'M {xs[0] + 98} 92 C {xs[0] + 98} 52, {xs[3] + 98} 52, {xs[3] + 98} 88', C['danger'], 2.5, 'r', '7 5'))
    p.append(text(888, 30, 'change A: revalidate B, C, D', 23, C['danger'], anchor='end'))
    if k == 2:
        p.append(text(12, 238, 'Zillow Offers, Q3 2021: the chain runs through the world', 24, C['neutral'], 'bold', 'start'))
        xs = chain(p, 256, [('Forecast', 'home prices'), ('Purchase', '9,680 homes'), ('In inventory', '9,790 homes'), ('Write-down', '$304 million')], C['danger'], C['danger_l'])
        p.append(path(f'M {xs[0] + 98} 338 C {xs[0] + 98} 410, {xs[1] + 98} 410, {xs[1] + 98} 342', C['neutral'], 2.5, 'n', '7 5'))
        p.append(text(xs[1] + 140, 420, 'revised forecast: homes already bought', 23, C['neutral'], anchor='start'))
    save_svg(p, f'cascade_step{k}.svg')
weeks = np.linspace(0, 40, 200)
BUILD, MANUAL, UPKEEP = (80.0, 4.0, 1.0)
BE = 20.0
BE_UP = 26.66666667
for k in (1, 2):
    fig, ax = plt.subplots(figsize=(4.3, 2.0))
    ax.plot(weeks, MANUAL * weeks, color=C['danger'], lw=3)
    ax.plot(weeks, [BUILD] * len(weeks), color=C['memory'], lw=3)
    ax.fill_between(weeks[weeks >= BE], BUILD, MANUAL * weeks[weeks >= BE], color=C['danger_l'])
    ax.plot([BE], [BUILD], 'o', ms=10, color=C['text'], zorder=5)
    ax.text(BE + 1.5, 45, 'break-even:\n80 / 4 = 20 weeks', fontsize=11, fontweight='bold', color=C['text'])
    ax.text(40.8, 160, 'Manual:\n4 h a week', color=C['danger'], fontsize=11, fontweight='bold', va='center')
    ax.text(40.8, 72, 'Pipeline:\n80 h once', color=C['memory'], fontsize=11, fontweight='bold', va='center')
    a = 1.0 if k == 2 else 0.0
    ax.plot(weeks, BUILD + UPKEEP * weeks, color=C['memory'], lw=2.5, ls='--', alpha=a)
    ax.plot([BE_UP], [BUILD + UPKEEP * BE_UP], 'o', ms=9, color=C['memory'], alpha=a, zorder=5)
    ax.text(40.8, 118, '+1 h a week', color=C['memory'], fontsize=11, va='center', alpha=a)
    ax.text(1, 135, 'with upkeep: 80 / 3\n= 26.7 weeks', fontsize=11, color=C['memory'], alpha=a, fontweight='bold')
    ax.set_xlim(0, 40)
    ax.set_ylim(0, 170)
    ax.tick_params(labelsize=11)
    ax.set_xlabel('Weeks', fontsize=11)
    ax.set_ylabel('Cumulative hours', fontsize=11)
    ax.grid(color=C['grid'], linewidth=0.6)
    ax.set_axisbelow(True)
    sp.save(fig, out / f'automation_step{k}.svg')
for k in (1, 2, 3):
    p = svg_open(900, 415)
    p.append(rect(10, 120, 160, 90, '#F4F4F4', '#777777', 2.5, 8))
    p.append(text(90, 158, 'Recorded', 25, C['text'], 'bold'))
    p.append(text(90, 188, 'request', 25, C['text'], 'bold'))
    p.append(rect(245, 30, 270, 86, C['data_l'], C['data'], 2.5, 8))
    p.append(text(380, 66, 'Training transform', 25, C['text'], 'bold'))
    p.append(text(380, 98, 'offline path', 23, C['data']))
    p.append(rect(245, 214, 270, 86, C['memory_l'], C['memory'], 2.5, 8))
    p.append(text(380, 250, 'Serving transform', 25, C['text'], 'bold'))
    p.append(text(380, 282, 'online path', 23, C['memory']))
    p.append(line(172, 148, 241, 90, '#555555', 3))
    p.append(line(172, 182, 241, 240, '#555555', 3))
    p.append(line(517, 73, 556, 73, '#555555', 3))
    p.append(line(517, 257, 556, 257, '#555555', 3))
    p.append(text(564, 66, 'user_session_length', 23, C['data'], 'bold', 'start'))
    p.append(text(564, 250, 'user_session_length', 23, C['memory'], 'bold', 'start'))
    if k >= 2:
        p.append(text(564, 96, 'mean 45 min (wall clock)', 23, C['data'], anchor='start'))
        p.append(text(564, 280, 'mean 12 min (active time)', 23, C['memory'], anchor='start'))
        p.append(text(564, 158, '8% accuracy lost, no change', 23, C['danger'], 'bold', 'start'))
        p.append(text(564, 186, 'to model code or weights', 23, C['danger'], 'bold', 'start'))
    if k >= 3:
        y0 = 345
        for s_, x in (('Request', 70), ('Training', 215), ('Serving', 345)):
            p.append(text(x, y0, s_, 23, C['text'], 'bold'))
        for j, (r, a_, b_) in enumerate((('A', '12 min', '45 min'), ('B', '45 min', '12 min'))):
            yy = y0 + 30 * (j + 1)
            p.append(text(70, yy, r, 23))
            p.append(text(215, yy, a_, 23, C['data']))
            p.append(text(345, yy, b_, 23, C['memory']))
        p.append(text(450, y0 + 15, 'Same histogram: a distribution test passes.', 23, C['neutral'], anchor='start'))
        p.append(text(450, y0 + 47, 'Keyed comparison flags A and B.', 23, C['danger'], 'bold', 'start'))
    save_svg(p, f'parity_step{k}.svg')
p = svg_open(900, 175)
SERVERS, UPDATED = (int(8.0), int(7.0))
for i in range(SERVERS):
    x = 12 + i * 111
    bad = i >= UPDATED
    col, fill = (C['danger'], C['danger_l']) if bad else (C['data'], C['data_l'])
    p.append(rect(x + 14, 8, 72, 92, fill, col, 3, 8))
    for j in range(3):
        p.append(line(x + 26, 32 + j * 22, x + 74, 32 + j * 22, col, 3, None))
    p.append(text(x + 50, 132, f'Server {i + 1}', 24, C['text'], 'bold'))
    if bad:
        p.append(text(894, 170, 'Power Peg', 25, col, 'bold', 'end'))
x7 = 12 + (UPDATED - 1) * 111
p.append(line(30, 146, x7 + 80, 146, C['data'], 2.5, None))
p.append(text((30 + x7 + 80) / 2, 170, f'new code on {UPDATED} of {SERVERS}', 25, C['data'], 'bold'))
save_svg(p, 'knight_servers.svg')

def ktime(k):
    # Drawn for a 10.5 cm column beside the photo of the exchange floor.
    p = svg_open(900, 330)
    p.append(line(20, 90, 880, 90, '#999999', 4, None))
    marks = [(145, '8:01', 'first automated e-mail:', '“Power Peg disabled”'), (465, '9:30', 'market opens;', '97 e-mails by now'), (760, 'about 10:15', 'about 45 minutes', 'after the open')]
    for i, (x, t, a_, b_) in enumerate(marks):
        if i == 2 and k < 2:
            continue
        col = C['danger'] if i == 2 else C['text']
        p.append(f'<circle cx="{x}" cy="90" r="12" fill="{col}"/>')
        p.append(text(x, 58, t, 32, col, 'bold'))
        p.append(text(x, 138, a_, 27, C['neutral']))
        p.append(text(x, 171, b_, 27, C['neutral']))
    if k >= 2:
        p.append(text(450, 246, '212 orders became over 4 million executions:', 29, C['text']))
        p.append(text(450, 290, '154 stocks, over 397 million shares', 29, C['text']))
    save_svg(p, f'knight_timeline_step{k}.svg')
ktime(1)
ktime(2)
DAY = 24
N = 8

def nodeday(k):
    fig, ax = plt.subplots(figsize=(4.1, 2.55))
    P, R, T = (2, 4, 6.0)
    blocks = [
        (0, P, 0, DAY, 'memory_l', 'memory', 'Serving copy: 100 GB of tables', 1),
        (P, P, 0, DAY, 'data_l', 'data', 'Hot standby: previous version', 1),
        (2 * P, R, 0, T, 'compute_l', 'compute', 'Retrain\n4 × 6 h\n= 24\nGPU-h', 2),
        (2 * P, P, T, DAY - T, 'network_l', 'network', 'Canary: new candidate', 4),
    ]
    for y0, h, x0, w, f, e, lab, st in blocks:
        if k < st:
            continue
        ax.add_patch(plt.Rectangle((x0, N - y0 - h), w, h, facecolor=C[f], edgecolor=C[e], lw=2))
        tx = (T + DAY) / 2 if st == 1 else x0 + w / 2
        ax.text(tx, N - y0 - h / 2, lab, ha='center', va='center', fontsize=10.5, color=C['text'], fontweight='bold' if st in (1, 4) else 'normal', zorder=5)
    if k >= 3:
        ax.plot([T, T], [0, N], color=C['danger'], lw=1.8, ls='--')
        ax.text(0.3, 8.2, '0–6 h: 8/8 busy (canary waits)', ha='left', va='bottom', fontsize=10, color=C['danger'], fontweight='bold')
    if k >= 4:
        free = 2
        ax.add_patch(plt.Rectangle((T, 0.04), DAY - T, free - 0.08, facecolor='white', edgecolor=C['neutral'], lw=1.5, ls='--'))
        ax.text((T + DAY) / 2, free / 2, 'Free: 2 GPUs (1 copy)', ha='center', va='center', fontsize=10.5, color=C['neutral'], fontweight='bold')
    ax.set_xlim(0, DAY)
    ax.set_ylim(0, N + 0.85)
    ax.set_yticks([N - 0.5 - i for i in range(N)])
    ax.set_yticklabels([f'GPU {i}' for i in range(N)], fontsize=10)
    ax.set_xticks(np.arange(0, DAY + 1, T))
    ax.tick_params(axis='x', labelsize=10.5)
    ax.set_xlabel('Hours from the start of retraining', fontsize=10.5)
    sp.save(fig, out / f'nodeday_step{k}.svg')
for k in (1, 2, 3, 4):
    nodeday(k)
for k in (1, 2, 3):
    p = svg_open(900, 440)
    p.append(rect(10, 150, 170, 90, '#F4F4F4', '#777777', 2.5, 8))
    p.append(text(95, 190, 'Router', 26, C['text'], 'bold'))
    p.append(text(95, 220, 'live requests', 22, C['neutral']))
    p.append(rect(470, 40, 230, 86, C['memory_l'], C['memory'], 2.5, 8))
    p.append(text(585, 76, 'v1, current', 26, C['text'], 'bold'))
    p.append(text(585, 106, '100 GB copy', 22, C['memory']))
    p.append(rect(470, 262, 230, 86, C['network_l'], C['network'], 2.5, 8))
    p.append(text(585, 298, 'v2, candidate', 26, C['text'], 'bold'))
    p.append(text(585, 328, 'second 100 GB copy', 22, C['network']))
    p.append(line(182, 175, 466, 90, C['memory'], 4, 'b'))
    if k == 1:
        p.append(line(182, 215, 466, 300, C['network'], 3, 'n', '9 6'))
        p.append(text(270, 98, '100% of queries', 23, C['memory'], 'bold'))
        p.append(text(300, 296, 'a copy of', 23, C['network'], 'bold'))
        p.append(text(300, 322, 'every request', 23, C['network'], 'bold'))
        p.append(text(712, 296, 'answers logged,', 23, C['neutral'], anchor='start'))
        p.append(text(712, 324, 'never shown', 23, C['neutral'], anchor='start'))
        p.append(text(450, 420, 'Shadow: every request scored twice, no user exposed', 24, C['text'], 'bold'))
    else:
        p.append(line(182, 215, 466, 300, C['network'], 4, 'n'))
        p.append(text(270, 98, '95% of queries', 23, C['memory'], 'bold'))
        p.append(text(300, 308, '5% of queries', 23, C['network'], 'bold'))
        p.append(text(712, 296, 'compare clicks', 23, C['neutral'], anchor='start'))
        p.append(text(712, 324, 'and p99 with v1', 23, C['neutral'], anchor='start'))
        if k == 2:
            p.append(text(450, 420, 'Canary: a bounded share of queries reaches v2', 24, C['text'], 'bold'))
        else:
            xs = [60, 260, 460, 660]
            for i, s_ in enumerate((f"{_VALS[f'ramp_{j}']}%" for j in range(len([0.05, 0.25, 0.5, 1.0])))):
                p.append(rect(xs[i], 384, 120, 46, C['network_l'], C['network'], 2, 6))
                p.append(text(xs[i] + 60, 416, s_, 24, C['network'], 'bold'))
                if i < 3:
                    p.append(line(xs[i] + 124, 407, xs[i + 1] - 6, 407, '#555555', 3))
                    p.append(text(xs[i] + 160, 396, 'check', 20, C['neutral']))
    save_svg(p, f'release_step{k}.svg')
print('release written')
for k in (1, 2, 3):
    p = svg_open(900, 400)
    wv = {1: 'v2', 2: 'v1 (reverted)', 3: 'v1'}[k]
    ok = k != 2
    p.append(rect(80, 8, 320, 100, C['memory_l'], C['memory'], 2.5, 8))
    p.append(text(240, 50, 'Model weights', 29, C['text'], 'bold'))
    p.append(text(240, 88, wv, 28, C['memory'], 'bold'))
    cfill, cst = (C['data_l'], C['data']) if ok else (C['danger_l'], C['danger'])
    p.append(rect(500, 8, 320, 100, cfill, cst, 2.5, 8))
    p.append(text(660, 50, 'Embedding cache', 29, C['text'], 'bold'))
    p.append(text(660, 88, 'v1 vectors' if k == 3 else 'v2 vectors', 28, cst, 'bold'))
    p.append(line(403, 58, 494, 58, cst, 3.5, 'd' if ok else 'r'))
    if k == 1:
        p.append(text(450, 160, 'v2 serving: weights and cache agree', 27, C['data'], 'bold'))
    if k == 2:
        p.append(text(450, 160, "v1 reads vectors from v2's space", 27, C['danger'], 'bold'))
        p.append(text(450, 196, '(v2 changed the embedding size)', 25, C['neutral']))
    if k == 3:
        p.append(text(450, 160, 'restored together: v1 agrees again', 27, C['data'], 'bold'))
        p.append(text(80, 240, 'A tested rollback restores the bundle:', 27, C['text'], 'bold', 'start'))
        for j, s_ in enumerate(('weights (v1), from the registry', 'feature transform + cache namespace', 'drain in-flight v2 before releasing it', 'quarantine degraded-window logs')):
            p.append(text(80, 280 + j * 37, '• ' + s_, 26, C['text'], anchor='start'))
    save_svg(p, f'rollback_step{k}.svg')
inputs = [('Code', 'Git commit'), ('Data', 'DVC hash'), ('Config', 'config file'), ('Environment', 'container image')]
for k in (1, 2):
    p = svg_open(900, 470)
    for i, (nm, tag) in enumerate(inputs):
        y = 20 + i * 100
        p.append(rect(10, y, 300, 82, C['data_l'], C['data'], 2.5, 8))
        p.append(text(160, y + 36, nm + ' (version)', 27, C['text'], 'bold'))
        p.append(text(160, y + 68, tag, 24, C['data']))
        p.append(line(312, y + 41, 452, 210, '#555555', 3))
    p.append(rect(458, 160, 170, 100, C['memory_l'], C['memory'], 3, 10))
    p.append(text(543, 205, 'training', 26, C['text'], 'bold'))
    p.append(text(543, 236, 'pipeline f', 26, C['text'], 'bold'))
    p.append(line(630, 210, 716, 210, '#555555', 3))
    p.append(rect(722, 160, 168, 100, C['compute_l'], C['compute'], 3, 10))
    p.append(text(806, 205, 'deployed', 26, C['text'], 'bold'))
    p.append(text(806, 236, 'model', 26, C['text'], 'bold'))
    if k >= 2:
        p.append(rect(458, 330, 432, 110, 'white', C['danger'], 2.5, 10, '8 6'))
        p.append(text(674, 368, '+ nondeterminism', 27, C['danger'], 'bold'))
        p.append(text(674, 400, 'summation order, seeds,', 24, C['danger']))
        p.append(text(674, 428, 'kernels, hardware', 24, C['danger']))
        p.append(line(543, 328, 543, 266, C['danger'], 3, 'r', '6 4'))
    save_svg(p, f'repro_step{k}.svg')
p = svg_open(900, 152)
states = [('candidate', 10), ('staging', 235), ('production', 460), ('retired', 685)]
for nm, x in states:
    prod = nm == 'production'
    p.append(rect(x, 30, 200, 70, C['memory_l'] if prod else '#F4F4F4', C['memory'] if prod else '#888888', 3 if prod else 2.5, 10))
    p.append(text(x + 100, 74, nm, 27, C['text'], 'bold'))
for x in (212, 437, 662):
    p.append(line(x, 65, x + 20, 65, '#555555', 3))
p.append(text(448, 24, 'promote', 22, C['neutral'], anchor='middle'))
p.append(path('M 785 102 C 785 150, 560 150, 560 106', C['danger'], 3, 'r'))
p.append(text(548, 138, 'roll back: the earlier version returns', 24, C['danger'], 'bold', 'end'))
save_svg(p, 'registry.svg')
for k in (1, 2):
    p = svg_open(900, 380)
    boxes = [('Checkpoint', 'passed evaluation', 'memory'), ('Compile, quantize', 'graph, INT8', 'compute'), ('Serving engine', 'what users get', 'network')]
    for i, (a_, b_, ck) in enumerate(boxes):
        x = 10 + i * 300
        p.append(rect(x, 30, 260, 96, C[ck + '_l'], C[ck], 3, 10))
        p.append(text(x + 130, 72, a_, 26, C['text'], 'bold'))
        p.append(text(x + 130, 106, b_, 23, C[ck]))
        if i < 2:
            p.append(line(x + 262, 78, x + 296, 78, '#555555', 3))
    if k == 2:
        checks = ['same outputs, slice by slice', 'peak inference memory', 'warm-up and startup time', 'runtime version pinned']
        p.append(text(450, 186, 'Check the engine, not the checkpoint:', 25, C['danger'], 'bold'))
        for i, c_ in enumerate(checks):
            x = 40 + i % 2 * 440
            y = 236 + i // 2 * 56
            p.append(rect(x, y - 34, 400, 48, 'white', C['danger'], 2.5, 8))
            p.append(text(x + 200, y - 2, c_, 24, C['text'], 'bold'))
    save_svg(p, f'artifact_step{k}.svg')
fig, ax = plt.subplots(figsize=(6.2, 1.7))
rows = (('Needed', 745643.5748, 'danger', '745,644'), ('Have', 25000.0, 'data', '25,000'))
for i, (lab, v, ck, s_) in enumerate(rows):
    y = 1 - i
    ax.barh(y, v, color=C[ck], height=0.62)
    ax.text(v + 10000, y, s_, va='center', fontsize=13, color=C[ck], fontweight='bold',
            bbox=dict(facecolor='white', edgecolor='none', pad=1) if lab == 'Needed' else None)
    ax.text(-10000, y, lab, ha='right', va='center', fontsize=13, color=C['text'], fontweight='bold')
ax.text(15000, 1, 'to see a lift of 0.1 points (5.0 to 5.1%)', va='center', fontsize=12, color='white')
ax.text(165000, 0, 'sees a lift of about 0.55 points or more (5.0 to 5.55%)', va='center', fontsize=12, color=C['text'], bbox=dict(facecolor='white', edgecolor='none', pad=1))
ax.set_xlim(0, 1000000)
ax.set_xticks([0, 200000, 400000, 600000, 800000])
ax.set_xticklabels(['0', '200K', '400K', '600K', '800K'], fontsize=11)
ax.set_yticks([])
ax.set_ylim(-0.6, 1.5)
ax.set_xlabel('Users per variant', fontsize=11)
ax.grid(axis='x', color=C['grid'], linewidth=0.6)
ax.set_axisbelow(True)
sp.save(fig, out / 'ab_users.svg')
for k in (1, 2):
    p = svg_open(900, 400)
    p.append(text(10, 32, '4 MB of flash on the device', 25, C['neutral'], 'bold', 'start'))
    p.append(rect(10, 50, 880, 110, '#F7F7F7', '#888888', 2.5, 8))
    p.append(rect(24, 64, 420, 82, '#E8E8E8', '#999999', 2, 6))
    p.append(text(234, 113, 'shared firmware', 24, C['neutral'], 'bold'))
    p.append(rect(460, 64, 200, 82, C['data_l'], C['data'], 3, 6))
    p.append(text(560, 100, 'Bank A', 25, C['data'], 'bold'))
    p.append(text(560, 130, 'model + runtime', 21, C['data']))
    p.append(rect(674, 64, 200, 82, C['network_l'], C['network'], 3, 6, '8 5'))
    p.append(text(774, 100, 'Bank B', 25, C['network'], 'bold'))
    p.append(text(774, 130, 'new model + runtime', 19, C['network']))
    if k == 2:
        p.append(rect(560, 220, 330, 80, 'white', C['danger'], 2.5, 8))
        p.append(text(725, 254, 'watchdog and self-test', 24, C['danger'], 'bold'))
        p.append(text(725, 284, 'on the first inferences', 22, C['danger']))
        p.append(line(774, 162, 774, 214, C['network'], 3))
        p.append(path('M 556 262 C 480 262, 560 200, 560 166', C['danger'], 3, 'r'))
        p.append(text(360, 252, 'fault, hang, or late:', 24, C['danger'], 'bold'))
        p.append(text(360, 284, 'bootloader reverts to A', 24, C['danger'], 'bold'))
        p.append(text(450, 366, 'No technician needed; the cost is a second 200 KB model and runtime.', 24, C['text'], 'bold'))
    save_svg(p, f'dualbank_step{k}.svg')
print('Part 1 revision figures written')
