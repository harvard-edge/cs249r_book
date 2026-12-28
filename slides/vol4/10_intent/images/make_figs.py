#!/usr/bin/env python3
"""Data plots and diagrams for Lecture 10 (Grounded Intent), Volume IV.

Every value comes from calcs.py, which reads MLSysIM (the running machine,
the Scenarios.* the chapter prints from, and Literature.* for the published
results); labels print the strings calcs.py recorded, through deckvals.val.
Each figure is drawn at the size of its slot (full width about 5.8 in wide;
a column about 5.4 by 3.6 in) so its type stays legible on the slide.
A figure revealed in steps is written as name_step1.svg ... name_stepN.svg
with every element drawn in every step (hidden ones transparent), so the
canvas and the axes never move between steps.

Colors follow the Volume IV causal-boundary palette (volumes/vol4/palette.md):
navy for cognition, dashed blue for unprivileged proposals, green for the
deterministic permission side, red only for vetoes, hazards, and limits,
petrol for sensing, slate for the physical plant.

Run from this folder: python3 make_figs.py
"""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / 'assets' / 'kit'))
import slideplot as sp
plt = sp.plt
from matplotlib.patches import Circle, Ellipse, FancyArrowPatch, FancyBboxPatch, Rectangle, Wedge
from matplotlib.path import Path as MplPath
V = dict(tau_u=60.0, tau_t=219.089023, t_infer=335.6050222, t_period=500.0, onset=22.0, r_tol=15.0, e0=3.0, v_belt=200.0, a_slip=500.0, f_brake=39.0, f_stall=2400.0, f_trip=15.0, f_limit=100.0, semi=[11.18193393, 13.97741741, 33.54580179], d_u=531.2, d_t=1331.2, aisle_w=1.3, t_transit=300.0, v_human=1.6, norm_in=0.6666666667, norm_out=1.333333333, p_mug=0.5636363636, p_jar=0.4363636364, thresh=0.4, p_mug_low=0.8611111111, p_jar_low=0.1388888889, t_admin=100.0, t_stop=115.6470588, t_expiry=100.0, okr={'trials': 375.0, 'success': 254.0, 'nav_wrong_object': 35.0, 'nav_other': 7.0, 'grasp_model': 45.0, 'hardware': 28.0, 'placing': 6.0}, vla=[('RT-2 55B cycle', 333.3333333, 1000.0), ('RT-1 inference', 15.0, 15.0), ('RT-2 5B cycle', 200.0, 200.0), ('OpenVLA 7B cycle', 166.6666667, 166.6666667), ('pi0 chunk inference', 73.0, 73.0)], walk=[('men 20s', 1.393, 2.533), ('men 50s', 1.393, 2.069), ('women 20s', 1.407, 2.467), ('women 50s', 1.395, 2.01)])
OUT = Path(__file__).parent
P = {'navy': '#1F407A', 'navy_l': '#EFF6FF', 'blue': '#2563EB', 'blue_l': '#DBEAFE', 'green': '#059669', 'green_l': '#DCFCE7', 'green_d': '#047857', 'red': '#DC2626', 'red_l': '#FEE2E2', 'red_d': '#991B1B', 'petrol': '#0D9488', 'petrol_l': '#CCFBF1', 'slate': '#334155', 'slate_l': '#F1F5F9', 'amber': '#D97706', 'amber_l': '#FEF3C7', 'gray': '#64748B', 'gray_l': '#E2E8F0', 'text': '#1A1A2E'}

def save(fig, name):
    fig.savefig(OUT / f'{name}.svg', format='svg', facecolor='white')
    plt.close(fig)

def a(shown):
    return 1.0 if shown else 0.0

def box(ax, x, y, w, h, text, fc, ec, shown=True, fs=13, tc=None, dashed=False, bold=True, rad=0.06):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f'round,pad=0,rounding_size={rad}', fc=fc, ec=ec, lw=1.8, ls='--' if dashed else '-', alpha=a(shown)))
    ax.text(x + w / 2, y + h / 2, text, ha='center', va='center', fontsize=fs, color=tc or P['text'], fontweight='bold' if bold else 'normal', alpha=a(shown))

def arrow(ax, x0, y0, x1, y1, color, shown=True, lw=2.0, ls='-'):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle='-|>', mutation_scale=16, color=color, lw=lw, ls=ls, alpha=a(shown)))

def canvas(w, h, xlim, ylim):
    fig = plt.figure(figsize=(w, h))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.axis('off')
    return (fig, ax)

def autort():
    for step in (1, 2):
        fig = plt.figure(figsize=(5.8, 2.4))
        ax1 = fig.add_axes([0.2, 0.62, 0.77, 0.3])
        ax2 = fig.add_axes([0.2, 0.2, 0.77, 0.3])
        acc = 228.0
        uns = 31.0
        ax1.barh(0, acc, color=P['gray'], height=0.7)
        ax1.barh(0, uns, left=acc, color=P['amber'], height=0.7)
        ax1.text(acc / 2, 0, '228 acceptable', ha='center', va='center', fontsize=12.5, color='white', fontweight='bold')
        ax1.text(acc + uns / 2, 0.62, '31 unsuitable', ha='center', va='bottom', fontsize=12.5, color=P['amber'], fontweight='bold')
        ax1.set_xlim(0, 270)
        ax1.set_xticks([0, 100, 200, 259.0])
        ax1.text(-6, 0, '259\nproposed', ha='right', va='center', fontsize=12.5, fontweight='bold', color=P['text'])
        s2 = step >= 2
        rej = 17.0
        ax2.barh(0, rej, color=P['green'], height=0.7, alpha=a(s2))
        ax2.barh(0, uns - rej, left=rej, color=P['red'], height=0.7, alpha=a(s2))
        ax2.text(rej / 2, 0, '17 rejected', ha='center', va='center', fontsize=12.5, color='white', fontweight='bold', alpha=a(s2))
        ax2.text(rej + (uns - rej) / 2, 0, '14 passed', ha='center', va='center', fontsize=12.5, color='white', fontweight='bold', alpha=a(s2))
        ax2.set_xlim(0, uns)
        ax2.set_xticks([0, rej, uns])
        ax2.text(-0.7, 0, '31\nunsuitable', ha='right', va='center', fontsize=12.5, fontweight='bold', color=P['text'], alpha=a(s2))
        ax2.set_xlabel('Tasks in the AutoRT sample (human-judged)', fontsize=11.5)
        for ax in (ax1, ax2):
            ax.set_ylim(-0.5, 0.9)
            ax.set_yticks([])
            ax.spines['left'].set_visible(False)
        for t in ax2.get_xticklabels():
            t.set_alpha(a(s2))
        ax2.spines['bottom'].set_alpha(a(s2))
        save(fig, f'autort_step{step}')

def mug_affordance():
    for step in (1, 2, 3):
        fig, ax = canvas(5.8, 2.9, (0, 11.6), (0, 5.8))
        ax.add_patch(Rectangle((0.5, 0.35), 3.9, 4.3, fc=P['slate_l'], ec=P['slate'], lw=2.2))
        ax.add_patch(Ellipse((2.45, 4.65), 3.9, 0.8, fc='white', ec=P['slate'], lw=2.2))
        ax.add_patch(Wedge((4.4, 3.0), 1.35, -80, 80, width=0.45, fc=P['slate_l'], ec=P['slate'], lw=2.2))
        sites = [((2.45, 4.65), 'rim', (2.15, 5.3)), ((0.5, 1.8), 'wall', (0.85, 1.65)), ((5.5, 3.0), 'handle', (3.0, 2.88))]
        for (x, y), name, (tx, ty) in sites:
            ax.add_patch(Circle((x, y), 0.17, fc=P['navy'], ec='white', lw=1.2))
            ax.text(tx, ty, name, fontsize=13.5, color=P['navy'], fontweight='bold')
        # labels share one left edge; each line starts at the thing it names
        tx, s2, s3 = 8.0, step >= 2, step >= 3
        def label(y, num, name, more, color, shown):
            ax.text(tx, y, f'{num}  {name}', fontsize=13.5, color=color, fontweight='bold', va='center', alpha=a(shown))
            if more:
                ax.text(tx + 0.47, y - 0.45, more, fontsize=12, color=P['text'], va='center', alpha=a(shown))
        ax.plot([5.6, 6.3, 7.8], [3.15, 4.4, 4.4], color=P['navy'], lw=1.3, alpha=a(s2))
        label(4.4, 1, 'pose', None, P['navy'], s2)
        arrow(ax, 7.8, 3.0, 5.95, 3.0, P['blue'], shown=s2, lw=2.6)
        label(3.0, 2, 'approach', None, P['blue'], s2)
        ax.plot([6.2, 6.2], [2.45, 3.55], color=P['navy'], lw=2.8, alpha=a(s2))
        ax.plot([6.2, 6.5, 7.8], [2.45, 2.2, 2.2], color=P['navy'], lw=1.3, alpha=a(s2))
        label(2.2, 3, 'aperture', None, P['navy'], s2)
        ax.plot([5.53, 5.95, 7.8], [2.83, 1.4, 1.4], color=P['red'], lw=1.3, alpha=a(s3))
        label(1.4, 4, 'wrench ceiling', 'force and torque', P['red_d'], s3)
        ax.text(8.0, 0.22, '5  evidence epoch', fontsize=13.5, color=P['petrol'], fontweight='bold', va='center', alpha=a(s3))
        save(fig, f'mug_affordance_step{step}')

def goalset():
    r = V['r_tol']
    for step in (1, 2):
        fig = plt.figure(figsize=(5.4, 3.6))
        ax = fig.add_axes([0.02, 0.02, 0.96, 0.96])
        ax.set_aspect('equal')
        ax.set_xlim(-24, 34)
        ax.set_ylim(-19, 19)
        ax.axis('off')
        ax.add_patch(Circle((0, 0), r, fc=P['green_l'], ec=P['green'], lw=2.5))
        ax.text(0, r + 1.0, 'goal set: 15 mm (task profile)', ha='center', va='bottom', fontsize=14, color=P['green_d'], fontweight='bold')
        ax.plot([0], [0], '+', color=P['slate'], ms=16, mew=2.5)
        ax.text(-1, -2.4, 'target', ha='right', va='top', fontsize=13, color=P['slate'])
        ax.plot([V['norm_in'] * r], [0], 'o', ms=12, color=P['navy'])
        ax.text(V['norm_in'] * r, -2.6, '10 mm\n0.67', ha='center', va='top', fontsize=13, color=P['navy'], fontweight='bold')
        s2 = step >= 2
        ax.plot([V['norm_out'] * r], [0], 'o', ms=12, color=P['red'], alpha=a(s2))
        ax.text(V['norm_out'] * r, 2.0, '20 mm\n1.33', ha='center', va='bottom', fontsize=13, color=P['red_d'], fontweight='bold', alpha=a(s2))
        ax.text(V['norm_out'] * r + 2.5, -1.5, 'outside:\nrefuse', ha='left', va='top', fontsize=13, color=P['red_d'], alpha=a(s2))
        save(fig, f'goalset_step{step}')

def ap_mcu():
    for step in (1, 2, 3):
        fig, ax = canvas(5.9, 2.9, (0, 11.8), (0, 5.8))
        ax.text(3.0, 5.45, 'Application processor: proposes', ha='center', fontsize=11.5, color=P['navy'], fontweight='bold')
        ax.text(9.2, 5.45, 'Safety MCU: grants or refuses', ha='center', fontsize=11.5, color=P['green_d'], fontweight='bold')
        ax.plot([6.15, 6.15], [0.2, 5.2], color=P['slate'], lw=1.6, ls=(0, (6, 4)))
        box(ax, 0.2, 3.3, 2.4, 1.3, 'intent model\n336 ms, 2 Hz', P['navy_l'], P['navy'], fs=11.5)
        box(ax, 3.0, 3.3, 2.7, 1.3, 'unique\nreferent?', P['navy_l'], P['navy'], fs=11.5)
        arrow(ax, 2.6, 3.95, 3.0, 3.95, P['navy'])
        box(ax, 3.0, 0.5, 2.7, 1.2, 'refuse:\nambiguous', P['red_l'], P['red'], fs=11.5, tc=P['red_d'])
        arrow(ax, 4.35, 3.3, 4.35, 1.7, P['red'])
        s2 = step >= 2
        arrow(ax, 5.7, 3.95, 6.6, 3.95, P['blue'], shown=s2, ls='--')
        ax.text(7.6, 2.95, 'board link:\nCRC, sequence', ha='center', va='top', fontsize=10.5, color=P['slate'], alpha=a(s2))
        box(ax, 6.6, 3.3, 2.0, 1.3, 'mailbox\n(SRAM)', P['slate_l'], P['slate'], shown=s2, fs=11.5, dashed=True)
        s3 = step >= 3
        box(ax, 9.0, 3.3, 2.6, 1.3, 'four checks,\n1 kHz loop', P['green_l'], P['green'], shown=s3, fs=11.5)
        arrow(ax, 8.6, 3.95, 9.0, 3.95, P['green'], shown=s3)
        box(ax, 9.0, 0.5, 2.6, 1.2, 'intent lease\n+ timer', P['green_l'], P['green'], shown=s3, fs=11.5)
        arrow(ax, 10.3, 3.3, 10.3, 1.7, P['green'], shown=s3)
        box(ax, 6.45, 0.5, 1.6, 1.2, 'joint\ndrives', 'white', P['slate'], shown=s3, fs=11.5, rad=0.0)
        arrow(ax, 9.0, 1.1, 8.05, 1.1, P['red'], shown=s3)
        ax.text(8.52, 0.36, 'stop on expiry', ha='center', va='top', fontsize=10.5, color=P['red_d'], alpha=a(s3))
        save(fig, f'ap_mcu_step{step}')

def conformal():
    cases = [('Jar beside mug\n(raw 0.62, 0.48)', V['p_mug'], V['p_jar'], 'set size 2: refuse'), ('Jar scores 0.10\n(raw 0.62, 0.10)', V['p_mug_low'], V['p_jar_low'], 'set size 1: proceed')]
    for step in (1, 2):
        fig, axes = plt.subplots(1, 2, figsize=(5.4, 3.7), sharey=True)
        fig.subplots_adjust(left=0.14, right=0.99, bottom=0.2, top=0.85, wspace=0.14)
        for i, (ax, (title, pm, pj, verdict)) in enumerate(zip(axes, cases)):
            shown = i < step
            for x, (name, p) in enumerate((('mug', pm), ('jar', pj))):
                keep = p >= V['thresh']
                c = P['navy'] if keep else P['gray_l']
                ax.bar(x, p, color=c, width=0.6, alpha=a(shown))
                ax.text(x, p + 0.03, f'{p:.2f}', ha='center', fontsize=15, fontweight='bold', color=P['text'], alpha=a(shown))
            ax.axhline(V['thresh'], color=P['red'], ls='--', lw=1.6, alpha=a(shown))
            ax.set_xticks([0, 1])
            ax.set_xticklabels(['mug', 'jar'], fontsize=15)
            ax.set_ylim(0, 1.1)
            ax.set_title(title, fontsize=14, alpha=a(shown))
            ax.text(0.5, -0.15, verdict, transform=ax.transAxes, ha='center', va='top', fontsize=14.5, fontweight='bold', color=P['red_d'] if 'refuse' in verdict else P['green_d'], alpha=a(shown))
            for t in ax.get_xticklabels():
                t.set_alpha(a(shown))
            if not shown:
                ax.tick_params(length=0)
                for s in ax.spines.values():
                    s.set_alpha(0)
        axes[0].set_ylabel('normalized score', fontsize=14)
        axes[0].tick_params(axis='y', labelsize=13)
        axes[0].text(0.5, V['thresh'] + 0.02, '0.40', color=P['red_d'], fontsize=13, fontweight='bold', ha='center', va='bottom')
        save(fig, f'conformal_step{step}')

def imprecise():
    sx, sy, sz = V['semi']
    r = V['r_tol']
    fig = plt.figure(figsize=(3.0, 2.8))
    ax = fig.add_axes([0.02, 0.02, 0.96, 0.96])
    ax.set_aspect('equal')
    ax.set_xlim(-46, 40)
    ax.set_ylim(-40, 40)
    ax.axis('off')
    ax.add_patch(Ellipse((0, 0), 2 * sx, 2 * sz, fc=P['blue_l'], ec=P['blue'], lw=2.2))
    ax.add_patch(Circle((0, 0), r, fc='none', ec=P['green'], lw=2.4, ls='--'))
    ax.plot([0], [0], 'o', color=P['navy'], ms=7)
    ax.annotate('', xy=(sx + 9, sz), xytext=(sx + 9, 0), arrowprops=dict(arrowstyle='<|-|>', color=P['red'], lw=2))
    ax.text(sx + 11, sz / 2, '33.5\nmm', fontsize=14, color=P['red_d'], fontweight='bold', va='center')
    ax.annotate('', xy=(-sx, -r - 7), xytext=(sx * 0, -r - 7), arrowprops=dict(arrowstyle='<|-|>', color=P['navy'], lw=1.6))
    ax.text(-sx - 2, -r - 7, '11.2 mm', fontsize=13, color=P['navy'], ha='right', va='center', fontweight='bold')
    ax.text(r + 2, -r + 1, f'{r:g} mm\nradius', fontsize=12.5, color=P['green_d'], fontweight='bold', ha='left', va='bottom')
    save(fig, 'imprecise')

def wrong_object():
    """The jar uses the same 15 mm radius and scale as imprecise(). Its region is schematic."""
    r = V['r_tol']
    fig = plt.figure(figsize=(3.0, 2.8))
    ax = fig.add_axes([0.02, 0.02, 0.96, 0.96])
    ax.set_aspect('equal')
    ax.set_xlim(-46, 40)
    ax.set_ylim(-40, 40)
    ax.axis('off')
    ax.add_patch(Circle((0, 0), r, fc='none', ec=P['green'], lw=2.4, ls='--'))
    ax.add_patch(Ellipse((0, 0), 10, 12, fc=P['blue_l'], ec=P['blue'], lw=2.2))
    ax.plot([0], [0], 'o', color=P['navy'], ms=5)
    ax.text(0, r + 3, 'sharp estimate', fontsize=13, color=P['navy'], fontweight='bold', ha='center', va='bottom')
    ax.text(r + 2, -r + 1, f'{r:g} mm\nradius', fontsize=12.5, color=P['green_d'], fontweight='bold', ha='left', va='bottom')
    save(fig, 'wrong_object')

def latch():
    """Force on the latch against time since contact (linear spring, constant approach speed)."""
    rate = 400.0 * 0.03  # N/mm x mm/ms = N/ms (400 N/mm plate, 0.03 m/s approach)
    t_trip = V['f_trip'] / rate
    t_brake = t_trip + 2.0  # 2 ms contact-loop response
    f_brake = rate * t_brake
    t_limit = V['f_limit'] / rate
    assert abs(f_brake - V['f_brake']) < 1e-9
    for step in (1, 2, 3):
        s2, s3 = (step >= 2, step >= 3)
        fig = plt.figure(figsize=(5.8, 2.75))
        ax = fig.add_axes([0.13, 0.2, 0.84, 0.76])
        ax.axhline(V['f_limit'], color=P['red'], ls='--', lw=1.8)
        ax.text(0.1, V['f_limit'] + 3, '100 N latch limit', color=P['red_d'], fontsize=12, fontweight='bold', va='bottom')
        ax.plot([0, t_trip], [0, V['f_trip']], color=P['amber'], lw=3)
        ax.plot([t_trip], [V['f_trip']], 'o', ms=9, color=P['amber'])
        ax.text(t_trip + 0.25, V['f_trip'] - 3, '15 N: tripwire', color=P['amber'], fontsize=12.5, fontweight='bold', va='top')
        ax.plot([t_trip, t_brake], [V['f_trip'], f_brake], color=P['navy'], lw=3, alpha=a(s2))
        ax.plot([t_brake], [f_brake], 'o', ms=9, color=P['navy'], alpha=a(s2))
        ax.text(t_brake + 0.3, f_brake - 3, '39 N: braking starts, 2 ms later', color=P['navy'], fontsize=12.5, fontweight='bold', va='top', alpha=a(s2))
        ax.plot([t_brake, t_limit], [f_brake, V['f_limit']], color=P['red'], lw=2.5, ls=':', alpha=a(s3))
        ax.plot([t_limit], [V['f_limit']], 'o', ms=9, color=P['red'], alpha=a(s3))
        ax.text(t_limit + 0.25, V['f_limit'] - 7, f'no local trip:\n{t_limit:.1f} ms', color=P['red_d'], fontsize=12.5, fontweight='bold', va='top', alpha=a(s3))
        ax.set_xlim(0, 11)
        ax.set_ylim(0, 122)
        ax.set_yticks([0, 50, 100])
        ax.set_xticks([0, 2, 4, 6, 8, 10])
        ax.set_ylabel('force (N)', fontsize=12)
        ax.set_xlabel('time since contact (ms)', fontsize=12)
        save(fig, f'latch_step{step}')

def belief_expiry():
    """Lecture 9's belief record as one line: epoch, initial error, growth to the tolerance."""
    fig = plt.figure(figsize=(3.9, 3.1))
    ax = fig.add_axes([0.17, 0.2, 0.79, 0.76])
    t = np.array([0.0, V['tau_u']])
    ax.plot(t, V['e0'] + V['v_belt'] * t / 1000, color=P['amber'], lw=3)
    ax.axhline(V['r_tol'], color=P['red'], ls='--', lw=1.8)
    ax.text(1, V['r_tol'] + 0.4, '15 mm grasp tolerance', color=P['red_d'], fontsize=13, fontweight='bold', va='bottom')
    ax.plot([0], [V['e0']], 'o', ms=10, color=P['navy'], clip_on=False)
    ax.text(5, V['e0'] - 0.5, '3 mm at capture', color=P['navy'], fontsize=13, fontweight='bold', va='top')
    ax.plot([V['tau_u']], [V['r_tol']], 'o', ms=10, color=P['red'])
    ax.plot([V['tau_u']] * 2, [0, V['r_tol']], color=P['red'], ls=':', lw=1.6)
    ax.text(V['tau_u'] - 2, 6.2, 'expires\n60 ms', color=P['red_d'], fontsize=13, fontweight='bold', ha='right', va='center')
    ax.set_xlim(0, 72)
    ax.set_ylim(0, 18)
    ax.set_yticks([0, 5, 10, 15])
    ax.set_xticks([0, 20, 40, 60])
    ax.tick_params(labelsize=12)
    ax.set_xlabel('time since capture (ms)', fontsize=13)
    ax.set_ylabel('error (mm)', fontsize=13)
    save(fig, 'belief_expiry')

def cadence():
    t = np.linspace(0, 560, 600)
    e_u = V['e0'] + V['v_belt'] * t / 1000
    e_t = V['e0'] + 0.5 * V['a_slip'] * (t / 1000) ** 2
    for step in (1, 2, 3):
        fig = plt.figure(figsize=(5.8, 3.2))
        ax1 = fig.add_axes([0.14, 0.52, 0.83, 0.44])
        ax2 = fig.add_axes([0.14, 0.155, 0.83, 0.33], sharex=ax1)
        ax1.plot(t, e_u, color=P['amber'], lw=2.5, ls='--')
        ax1.plot(t, e_t, color=P['petrol'], lw=2.5, alpha=a(step >= 3))
        ax1.axhline(V['r_tol'], color=P['red'], lw=1.6, ls='--')
        ax1.text(565, V['r_tol'] + 1, '15 mm', color=P['red_d'], fontsize=11.5, ha='right', va='bottom', fontweight='bold')
        ax1.text(5, 22, 'untracked\n60 ms', color=P['amber'], fontsize=12, fontweight='bold')
        ax1.text(V['tau_t'] + 12, 6.5, 'tracked: 219 ms', color=P['petrol'], fontsize=12, fontweight='bold', alpha=a(step >= 3))
        ax1.set_ylim(0, 32)
        ax1.set_ylabel('error (mm)', fontsize=11.5)
        ax1.set_yticks([0, 15, 30])
        plt.setp(ax1.get_xticklabels(), visible=False)
        s2, s3 = (step >= 2, step >= 3)
        ax2.barh(2, V['t_infer'], color=P['navy'], height=0.6, alpha=a(s2))
        ax2.text(V['t_infer'] / 2, 2, 'inference 336 ms', va='center', ha='center', fontsize=11.5, color='white', fontweight='bold', alpha=a(s2))
        ax2.plot([V['t_period']], [2], 'v', color=P['navy'], ms=10, alpha=a(s2))
        ax2.text(V['t_period'] - 16, 2, 'next inference\nstarts', fontsize=10.5, color=P['navy'], ha='right', va='center', alpha=a(s2))
        for y, tau, c in ((1, V['tau_u'], P['amber']), (0, V['tau_t'], P['petrol'])):
            ax2.barh(y, tau, color=c, height=0.6, alpha=a(s3))
            ax2.barh(y, V['onset'], left=tau, color='white', edgecolor=P['red'], hatch='///', height=0.6, alpha=a(s3))
            ax2.text(tau + V['onset'] + 8, y, '+22 ms to braking if evidence binds', va='center', fontsize=10.5, color=P['red_d'], alpha=a(s3))
        ax2.axvline(V['tau_u'], color=P['amber'], ls=':', lw=1.4, alpha=a(s3))
        ax2.set_yticks([2, 1, 0])
        ax2.set_yticklabels(['model', 'untracked\nevidence', 'tracked\nevidence'], fontsize=10.5)
        ax2.set_ylim(-0.5, 2.9)
        ax2.set_xlim(0, 565)
        ax2.set_xlabel('time since capture (ms)', fontsize=11.5)
        for lab in ax2.get_yticklabels()[1:]:
            lab.set_alpha(a(s3))
        lab0 = ax2.get_yticklabels()[0]
        lab0.set_alpha(a(s2))
        save(fig, f'cadence_step{step}')

def transit():
    for step in (1, 2):
        fig = plt.figure(figsize=(5.8, 2.0))
        ax = fig.add_axes([0.22, 0.3, 0.75, 0.66])
        ax.barh(1, V['t_transit'], color=P['navy'], height=0.55)
        ax.text(V['t_transit'] + 6, 1, '300 ms at 1 m/s', va='center', fontsize=12.5, color=P['navy'], fontweight='bold')
        ax.plot([V['t_admin'], V['t_admin'], np.nan, V['tau_t'], V['tau_t']], [0.62, 1.75, np.nan, 0.62, 1.75], color=P['red'], ls='--', lw=1.8)
        ax.text(V['t_admin'] - 5, 1.55, 'lease 100 ms', color=P['red_d'], fontsize=11.5, ha='right', va='center', fontweight='bold')
        ax.spines['left'].set_bounds(-0.5, 1.35)
        ax.text(V['tau_t'] + 5, 1.55, 'evidence 219 ms', color=P['red_d'], fontsize=11.5, ha='left', va='center', fontweight='bold')
        s2 = step >= 2
        n_cap = 3
        half = V['t_transit'] / n_cap
        for k in range(n_cap):
            ax.barh(0, half - 6, left=k * half, color=P['green'], height=0.55, alpha=a(s2))
            ax.text(k * half + half / 2, 0, f'grant {k + 1}', ha='center', va='center', fontsize=12, color='white', fontweight='bold', alpha=a(s2))
        ax.set_yticks([1, 0])
        ax.set_yticklabels(['one terminal\nmove', '3 captures\n3 grants'], fontsize=12)
        ax.get_yticklabels()[1].set_alpha(a(s2))
        ax.set_xlim(0, 500)
        ax.set_ylim(-0.5, 1.8)
        ax.set_xlabel('time (ms)', fontsize=11.5)
        save(fig, f'transit_step{step}')

def aisle():
    w = V['aisle_w'] * 1000
    for step in (1, 2, 3):
        fig = plt.figure(figsize=(5.8, 2.6))
        ax = fig.add_axes([0.01, 0.02, 0.98, 0.96])
        ax.set_aspect('equal')
        ax.set_xlim(-200, 6200)
        ax.set_ylim(-1150, w + 700)
        ax.axis('off')
        ax.add_patch(Rectangle((-200, w), 6400, 420, fc=P['gray_l'], ec=P['slate'], lw=1.4))
        ax.add_patch(Rectangle((-200, -420), 2600, 420, fc=P['gray_l'], ec=P['slate'], lw=1.4))
        ax.add_patch(Rectangle((3300, -420), 2900, 420, fc=P['gray_l'], ec=P['slate'], lw=1.4))
        ax.text(2850, -600, 'cross aisle', ha='center', va='top', fontsize=11.5, color=P['slate'])
        s3 = step >= 3
        ax.add_patch(Rectangle((-200, 0), 6400, w, fc=P['red_l'], ec='none', alpha=0.6 * a(s3)))
        ax.text(2850, 1850, '2 s: 3.2 m, wider than the 1.30 m aisle', ha='center', va='center', fontsize=11.5, color=P['red_d'], fontweight='bold', alpha=a(s3))
        y0 = 920
        ax.add_patch(Rectangle((150, y0 - 220), 440, 440, fc=P['slate'], ec=P['slate']))
        ax.text(370, y0 - 330, 'robot', ha='center', va='top', fontsize=11.5, color=P['slate'])
        ax.plot([590, 5600], [y0, y0], color=P['navy'], lw=2.5)
        ax.plot([5600], [y0], '*', ms=18, color=P['navy'])
        ax.text(5600, y0 - 170, 'goal', ha='center', va='top', fontsize=11.5, color=P['navy'])
        cx, cy = (3000, 250)
        ax.plot([cx], [cy], 'o', ms=4, color=P['red'])
        ax.text(cx, 80, 'coworker', fontsize=11.5, color=P['red_d'], va='center', ha='center')
        ax.add_patch(Circle((cx, cy), V['d_u'], fc='none', ec=P['red'], lw=1.8, ls='--'))
        s2 = step >= 2
        ax.add_patch(Circle((cx, cy), V['d_t'], fc='none', ec=P['red'], lw=2.2, ls='--', alpha=a(s2)))
        dx = np.sqrt(max(V['d_t'] ** 2 - (y0 - cy) ** 2, 0))
        ax.plot([cx - dx, cx + dx], [y0, y0], color=P['red'], lw=5, alpha=a(s2))
        ax.text(4400, cy + 20, '332 ms: 531 mm', ha='left', va='bottom', fontsize=11.5, color=P['red_d'], fontweight='bold')
        ax.text(4400, cy - 20, '832 ms: 1.33 m', ha='left', va='top', fontsize=11.5, color=P['red_d'], fontweight='bold', alpha=a(s2))
        save(fig, f'aisle_step{step}')

def lease_terms():
    rows = [('evidence\nt0 + horizon', V['tau_t'], P['petrol'], '219 ms tracked'), ('host silence\nadmission + lease', V['t_admin'], P['navy'], '100 ms, clamped'), ('stopping\ndeadline', V['t_stop'], P['red'], '116 ms, from clearance')]
    for step in (1, 2, 3, 4):
        fig = plt.figure(figsize=(5.8, 2.5))
        ax = fig.add_axes([0.27, 0.22, 0.7, 0.74])
        n = len(rows)
        for i, (lab, v, c, txt) in enumerate(rows):
            y = n - 1 - i
            shown = i < step
            ax.barh(y, v, color=c, height=0.55, alpha=0.9 * a(shown))
            ax.text(v + 6, y, txt, va='center', fontsize=11.5, color=c, fontweight='bold', alpha=a(shown))
            ax.text(-8, y, lab, ha='right', va='center', fontsize=11.5, color=P['text'], fontweight='bold', alpha=a(shown))
        s4 = step >= 4
        ax.axvline(V['t_expiry'], color=P['red'], lw=2.2, alpha=a(s4))
        ax.text(V['t_expiry'] + 6, n - 0.45, 'expiry = earliest', ha='left', va='center', fontsize=11.5, color=P['red_d'], fontweight='bold', alpha=a(s4))
        ax.set_xlim(0, 480)
        ax.set_ylim(-0.6, n - 0.2)
        ax.set_yticks([])
        ax.set_xticks([])
        ax.spines['left'].set_visible(False)
        ax.set_xlabel('MCU monotonic clock (all three started together)', fontsize=11)
        save(fig, f'lease_terms_step{step}')

def lifecycle():
    for step in (1, 2):
        fig, ax = canvas(5.9, 3.2, (0, 11.8), (-0.18, 6.22))
        box(ax, 0.2, 3.6, 1.9, 1.0, 'Pending', P['navy_l'], P['navy'], fs=13.5)
        ax.add_patch(FancyBboxPatch((2.8, 2.6), 5.6, 3.1, boxstyle='round,pad=0,rounding_size=0.2', fc=P['green_l'], ec=P['green'], lw=1.8))
        ax.text(5.6, 5.85, 'lease held, MCU timer armed', ha='center', fontsize=11.5, color=P['green_d'], fontweight='bold')
        box(ax, 3.2, 3.2, 1.9, 1.0, 'Active', 'white', P['green'], fs=13.5)
        box(ax, 6.1, 3.2, 1.9, 1.0, 'Renewed', 'white', P['green'], fs=13.5)
        arrow(ax, 2.1, 4.1, 3.2, 3.9, P['green'])
        arrow(ax, 5.1, 3.7, 6.1, 3.7, P['green'])
        ax.text(5.6, 2.75, 'newer capture', ha='center', fontsize=12, color=P['green_d'])
        arrow(ax, 1.15, 3.6, 1.15, 2.0, P['slate'], ls='--')
        ax.text(1.15, 1.85, 'refused:\nno authority', fontsize=12, color=P['slate'], ha='center', va='top')
        box(ax, 8.9, 4.3, 2.8, 1.2, 'goal\ncomplete', 'white', P['slate'], fs=12.5)
        arrow(ax, 8.4, 4.9, 8.9, 4.9, P['slate'])
        box(ax, 3.2, 0.3, 1.9, 1.0, 'Expired', P['red_l'], P['red'], fs=13, tc=P['red_d'])
        box(ax, 6.1, 0.3, 1.9, 1.0, 'Aborted', P['red_l'], P['red'], fs=13, tc=P['red_d'])
        box(ax, 9.2, 0.3, 2.4, 1.0, 'fallback\n(MCU picks)', 'white', P['red'], fs=12.5, tc=P['red_d'])
        arrow(ax, 4.15, 2.6, 4.15, 1.3, P['red'])
        arrow(ax, 7.05, 2.6, 7.05, 1.3, P['red'])
        ax.text(4.35, 1.75, 'timer\nexpires', ha='left', fontsize=12, color=P['red_d'])
        ax.text(7.25, 1.75, 'contact limit or\nevidence lost', ha='left', fontsize=12, color=P['red_d'])
        arrow(ax, 8.0, 0.8, 9.2, 0.8, P['red'])
        # Route expiry below Aborted so the two exits stay independent.
        expiry_path = MplPath([(4.15, 0.3), (4.15, -0.04), (10.4, -0.04), (10.4, 0.3)])
        ax.add_patch(FancyArrowPatch(path=expiry_path, arrowstyle='-|>', mutation_scale=16, color=P['red'], lw=2))
        s2 = step >= 2
        ax.add_patch(FancyArrowPatch((3.55, 4.2), (4.75, 4.2), connectionstyle='arc3,rad=-1.0', arrowstyle='-|>', mutation_scale=14, color=P['red'], lw=2, alpha=a(s2)))
        ax.text(5.0, 4.95, 'same capture:\nrejected, timer runs', ha='center', fontsize=11.5, color=P['red_d'], fontweight='bold', alpha=a(s2))
        save(fig, f'lifecycle_step{step}')

def okrobot_fail():
    o = V['okr']
    rows = [('succeeded', o['success'], P['green']), ('wrong or no\nobject found', o['nav_wrong_object'], P['red']), ('manipulation\nmodel failed', o['grasp_model'], P['amber']), ('hardware', o['hardware'], P['slate']), ('other', o['nav_other'] + o['placing'], P['gray'])]
    fig = plt.figure(figsize=(5.4, 3.6))
    ax = fig.add_axes([0.3, 0.17, 0.66, 0.8])
    n = len(rows)
    for i, (lab, v, c) in enumerate(rows):
        y = n - 1 - i
        ax.barh(y, v, color=c, height=0.62)
        ax.text(v + 5, y, f'{v:.0f}', va='center', fontsize=15, color=c, fontweight='bold')
        ax.text(-8, y, lab, ha='right', va='center', fontsize=14, color=P['text'])
    ax.set_xlim(0, 300)
    ax.set_ylim(-0.6, n - 0.4)
    ax.set_yticks([])
    ax.spines['left'].set_visible(False)
    ax.tick_params(labelsize=13)
    ax.set_xlabel('Trials of 375 in real homes', fontsize=14)
    save(fig, 'okrobot_fail')

def vla_rates():
    rows = V['vla']
    fig = plt.figure(figsize=(5.8, 2.6))
    ax = fig.add_axes([0.29, 0.2, 0.68, 0.66])
    n = len(rows)
    for i, (lab, lo, hi) in enumerate(rows):
        y = n - 1 - i
        if hi > lo:
            ax.plot([lo, hi], [y, y], color=P['navy'], lw=7, solid_capstyle='butt')
        ax.plot([lo], [y], 'o', ms=10, color=P['navy'])
        ax.text(-0.01, y, lab, transform=ax.get_yaxis_transform(), ha='right', va='center', fontsize=12, fontweight='bold', color=P['text'])
    for x, lab, c in ((V['tau_u'], '60 ms\nuntracked', P['amber']), (V['tau_t'], '219 ms\ntracked', P['petrol'])):
        ax.axvline(x, color=c, ls='--', lw=1.8)
        ax.text(x, n - 0.35, lab, color=c, fontsize=11, fontweight='bold', ha='center', va='bottom')
    ax.set_xscale('log')
    ax.set_xlim(10, 1500)
    ax.set_xticks([10, 15, 50, 100, 200, 500, 1000])
    ax.set_xticklabels(['10', '15', '50', '100', '200', '500', '1,000'])
    ax.minorticks_off()
    ax.set_ylim(-0.6, n - 0.4)
    ax.set_yticks([])
    ax.spines['left'].set_visible(False)
    ax.set_xlabel('Inference time or cycle period (ms, log scale)', fontsize=12)
    save(fig, 'vla_rates')

def walking():
    rows = V['walk']
    fig = plt.figure(figsize=(5.4, 3.6))
    ax = fig.add_axes([0.14, 0.24, 0.84, 0.72])
    x = np.arange(len(rows))
    ax.bar(x - 0.2, [c for _, c, _ in rows], width=0.38, color=P['gray'])
    ax.bar(x + 0.2, [f for _, _, f in rows], width=0.38, color=P['navy'])
    ax.axhline(V['v_human'], color=P['red'], ls='--', lw=2)
    ax.text(-0.45, 2.78, 'dashed: ISO 13855 design value, 1.6 m/s', ha='left', va='center', fontsize=14, color=P['red_d'], fontweight='bold')
    ax.text(-0.2, rows[0][1] / 2, 'usual', rotation=90, ha='center', va='center', fontsize=13, color='white', fontweight='bold')
    ax.text(0.2, rows[0][2] * 0.8, 'fastest', rotation=90, ha='center', va='center', fontsize=13, color='white', fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels([g.replace(' ', '\n') for g, _, _ in rows], fontsize=15)
    ax.set_ylabel('walking speed (m/s)', fontsize=15)
    ax.set_ylim(0, 2.95)
    ax.tick_params(axis='y', labelsize=14)
    save(fig, 'walking')

def paper_crops():
    """Slide-size crops of two paper figures (sources in SOURCES.yml)."""
    from PIL import Image
    vox = Image.open(OUT / 'voxposer_tasks.jpg')
    lamp, bottle = (vox.crop((0, 234, 800, 468)), vox.crop((806, 234, 1600, 468)))
    stack = Image.new('RGB', (800, 474), 'white')
    stack.paste(lamp, (0, 0))
    stack.paste(bottle, (3, 240))
    stack.save(OUT / 'voxposer_row2.jpg', quality=90)
    knowno = Image.open(OUT / 'knowno_example.png').crop((925, 400, 1633, 1165)).convert('RGB')
    from PIL import ImageDraw
    ImageDraw.Draw(knowno).rectangle((0, 640, 26, 705), fill=(255, 255, 255))
    knowno.save(OUT / 'knowno_set.png')
    Image.open(OUT / 'franka-panda.jpg').crop((0, 0, 933, 870)).save(OUT / 'franka-arm.jpg', quality=92)

def main():
    autort()
    mug_affordance()
    goalset()
    ap_mcu()
    conformal()
    imprecise()
    wrong_object()
    latch()
    belief_expiry()
    cadence()
    transit()
    aisle()
    lease_terms()
    lifecycle()
    okrobot_fail()
    vla_rates()
    walking()
    paper_crops()
if __name__ == '__main__':
    main()
