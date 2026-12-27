#!/usr/bin/env python3
"""Data plots and diagrams for Lecture 8 (Agent Sandboxes, Volume III).

Every number comes from calcs.py, which reads MLSysIM (the chapter's
scenarios and the cited results) and the deck's own runs in data/; labels use
val() so a figure prints the digits the slide prints. Diagrams are SVG,
plots are matplotlib SVG; the slides Makefile turns both into PDF.

Legibility rule (slides/visuals.md §2): every figure is drawn at the shape
of its slot so it is never shrunk.
  - Full-width diagrams fill a slot about 14.3 x 5 cm, so the canvas is
    900 x 300-340 units (one unit is about 0.45 pt on the slide). Text is at
    least 22 units (about 10 pt, the \\footnotesize floor) and boxes carry
    two or three words.
  - Column plots fill a slot about 7.5 x 4.5 cm, so they are drawn 5.4 in
    wide with 17-18 pt type (about 9.5-10 pt on the slide).
The volume accent is amethyst (#581C87); figures use the book's palette.

Run from this folder: python3 make_figs.py
"""
from mlsysim.core.series_loader import load_series
import mlsysim
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / 'assets' / 'kit'))
import slideplot as sp
from mlsysim.physics import calc_poisson_tail
plt = sp.plt
C = sp.C
out = Path(__file__).parent
AME = '#581C87'
AME_L = '#E7DAF2'
INK = '#1A1A2E'
GRAY = '#BBBBBB'
FONT = 'Helvetica, Arial, sans-serif'
T = 23
TB = 25

class SVG:

    def __init__(self, w=900, h=320):
        self.w, self.h, self.p = (w, h, [])

    def rect(self, x, y, w, h, fill='none', stroke=INK, sw=2.5, rx=10):
        self.p.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"/>')

    def line(self, x1, y1, x2, y2, stroke=INK, sw=3.5, arrow=None):
        m = f' marker-end="url(#{arrow})"' if arrow else ''
        self.p.append(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{stroke}" stroke-width="{sw}"{m}/>')

    def text(self, x, y, s, size=T, fill=INK, weight='normal', anchor='middle', mono=False):
        s = str(s).replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;')
        fam = 'Courier, monospace' if mono else FONT
        self.p.append(f'<text x="{x}" y="{y}" font-family="{fam}" font-size="{size}" fill="{fill}" font-weight="{weight}" text-anchor="{anchor}">{s}</text>')

    def save(self, name):
        marks = ''.join((f'<marker id="{k}" markerWidth="8" markerHeight="8" refX="6" refY="3" orient="auto" markerUnits="strokeWidth"><path d="M0,0 L6,3 L0,6 Z" fill="{c}"/></marker>' for k, c in (('ak', INK), ('ar', C['danger']), ('ag', C['data']), ('aa', AME), ('a0', C['memory']), ('a1', C['network']), ('a2', C['compute']))))
        head = f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {self.w} {self.h}" font-family="{FONT}"><defs>{marks}</defs><rect width="{self.w}" height="{self.h}" fill="white"/>'
        (out / f'{name}.svg').write_text(head + ''.join(self.p) + '</svg>')

def boundaries_steps():
    for step in (1, 2, 3):
        g = SVG(900, 300)
        g.rect(8, 20, 200, 260, fill='#F7F5FA', stroke=AME)
        g.text(108, 60, 'guest', TB, AME, 'bold')
        g.text(108, 128, 'run_shell', T, C['danger'], 'bold', mono=True)
        g.text(108, 228, 'submit_report', 21, C['data'], 'bold', mono=True)
        for (l1, l2), gx in ((('tool', 'admit'), 252), (('file', 'policy'), 422), (('egress', 'policy'), 592)):
            g.rect(gx, 20, 120, 260, fill=AME_L, stroke=AME, sw=2)
            g.text(gx + 60, 165, l1, T, AME, 'bold')
            g.text(gx + 60, 192, l2, T, AME, 'bold')
        g.rect(768, 170, 124, 110, fill='white', stroke=C['data'])
        g.text(830, 218, 'approved', 22, C['data'], 'bold')
        g.text(830, 246, 'service', 22, C['data'], 'bold')
        g.line(208, 120, 248, 120, C['danger'], arrow='ar')
        if step >= 2:
            g.line(372, 120, 418, 120, C['danger'], arrow='ar')
            g.text(482, 108, '✗', 46, C['danger'], 'bold')
            g.text(482, 70, 'blocked', T, C['danger'], 'bold')
        if step >= 3:
            for x1, x2 in ((208, 248), (372, 418), (542, 588)):
                g.line(x1, 225, x2, 225, C['data'], arrow='ag')
            g.line(712, 225, 764, 225, C['data'], arrow='ag')
        g.save(f'boundaries_step{step}')

def reach_steps():
    items = ['module globals', 'API_KEY', '251 classes', 'open files']
    for step in (1, 2):
        g = SVG(900, 320)
        g.rect(8, 8, 884, 304, fill='#F7F5FA', stroke=C['neutral'], sw=2)
        g.text(450, 46, 'one supervisor process', T, C['neutral'], 'bold')
        g.rect(40, 90, 270, 160, fill='white', stroke=AME)
        g.text(175, 132, 'eval scope', TB, AME, 'bold')
        g.text(175, 175, 'no builtins', T)
        g.text(175, 212, 'one helper: total', T)
        for i, s in enumerate(items):
            y = 70 + i * 60
            g.rect(600, y, 270, 48, fill='white', stroke=C['danger'], sw=2)
            g.text(735, y + 32, s, T, C['danger'], 'bold')
        if step >= 2:
            g.line(310, 130, 594, 96, C['danger'], arrow='ar')
            g.text(455, 88, '.__globals__', T, C['danger'], 'bold', mono=True)
            g.line(310, 215, 594, 213, C['danger'], arrow='ar')
            g.text(455, 262, 'subclass walk', T, C['danger'], 'bold')
        g.save(f'reach_step{step}')

def admit_steps():
    rows = [('authentic', 'protected against forgery and alteration'), ('op in rights', 'read, not write'), ('target in objects', 'repo/, not ~/.aws'), ('condition holds', 'this task only'), ('time < expiry', 'before 300 s')]
    for step in range(1, 6):
        g = SVG(900, 340)
        for i, (cond, gloss) in enumerate(rows):
            y = 8 + i * 56
            on = i < step + 1
            col = AME if on else GRAY
            g.rect(60, y, 340, 46, fill=AME_L if on else 'white', stroke=col, sw=2)
            g.text(80, y + 31, cond, T, col, 'bold', 'start', mono=True)
            g.text(440, y + 31, gloss, T, INK if on else GRAY, anchor='start')
        if step >= 5:
            g.rect(60, 290, 780, 44, fill='white', stroke=C['data'], sw=2.5)
            g.text(450, 320, 'default reach is empty', T, C['data'], 'bold')
        g.save(f'admit_step{step}')

def overlay_steps():
    for step in (1, 2, 3):
        g = SVG(900, 340)
        g.rect(24, 14, 412, 180, fill='#FAF5FF', stroke=AME, sw=2.5)
        g.text(230, 46, "Task A's private layer", TB, AME, 'bold')
        g.rect(464, 14, 412, 180, fill='#EFF6FF', stroke=C['memory'], sw=2.5)
        g.text(670, 46, "Task B's private layer", TB, C['memory'], 'bold')
        g.rect(24, 228, 852, 98, fill='#F1F5F9', stroke=C['neutral'], sw=2.5)
        g.text(450, 258, 'Shared read-only base (2.4 GB)', T, INK, 'bold')
        g.rect(120, 272, 260, 42, fill='white', stroke=C['neutral'], sw=2, rx=6)
        g.text(250, 300, 'pool.py (v1)', 22, INK, 'bold', mono=True)
        g.rect(520, 272, 260, 42, fill='white', stroke=C['neutral'], sw=2, rx=6)
        g.text(650, 300, 'data.csv', 22, INK, 'bold', mono=True)
        if step == 1:
            g.text(230, 108, 'empty: reads fall through', 22, C['neutral'])
            g.text(230, 144, 'sees: pool.py (v1), data.csv', 21, INK)
            g.text(670, 108, 'empty: reads fall through', 22, C['neutral'])
            g.text(670, 144, 'sees: pool.py (v1), data.csv', 21, INK)
            g.line(230, 194, 230, 224, AME, sw=3, arrow='aa')
            g.line(670, 194, 670, 224, C['memory'], sw=3, arrow='ag')
        if step >= 2:
            g.rect(44, 60, 372, 42, fill=AME_L, stroke=AME, sw=2, rx=6)
            g.text(230, 88, 'pool.py (v2, copied up)', 21, AME, 'bold', mono=True)
            g.line(140, 270, 140, 198, AME, sw=3, arrow='aa')
            g.text(670, 106, 'still reads the base', 22, C['memory'])
            g.text(670, 144, 'sees: pool.py (v1), data.csv', 21, INK, 'bold')
            g.line(670, 194, 670, 224, C['memory'], sw=3, arrow='ag')
        if step == 2:
            g.text(230, 152, 'sees: pool.py (v2), data.csv', 21, AME, 'bold')
        if step >= 3:
            g.rect(44, 108, 372, 42, fill='#FEE2E2', stroke=C['danger'], sw=2, rx=6)
            g.text(230, 136, 'whiteout: data.csv hidden', 21, C['danger'], 'bold')
            g.text(230, 178, 'sees: pool.py (v2)', 21, AME, 'bold')
        g.save(f'overlay_step{step}')

def attenuate_steps():
    for step in (1, 2, 3):
        g = SVG(900, 320)
        g.rect(270, 8, 360, 112, fill=AME_L, stroke=AME)
        g.text(450, 44, 'edit grant (parent)', TB, AME, 'bold')
        g.text(450, 76, 'read, write  repo/', T, mono=True)
        g.text(450, 106, 'expires at 300 s', T, C['neutral'])
        if step >= 2:
            g.line(320, 120, 220, 163, AME, arrow='aa')
            g.rect(20, 168, 400, 146, fill='white', stroke=C['danger'])
            g.text(220, 200, 'test grant', TB, C['danger'], 'bold')
            g.text(220, 231, 'read, execute  repo/', T, mono=True)
            g.text(220, 261, 'expires at 120 s', T, C['neutral'])
            g.text(220, 295, 'rejected: adds execute', T, C['danger'], 'bold')
        if step >= 3:
            g.line(580, 120, 680, 163, AME, arrow='aa')
            g.rect(480, 168, 400, 146, fill='white', stroke=C['data'])
            g.text(680, 200, 'scan grant', TB, C['data'], 'bold')
            g.text(680, 231, 'read  src/pool.py', T, mono=True)
            g.text(680, 261, 'expires at 120 s', T, C['neutral'])
            g.text(680, 295, 'valid: narrower', T, C['data'], 'bold')
        g.save(f'attenuate_step{step}')

def revoke_steps():
    rows = [(70, 'new open for writing', 'refused: expired', C['data']), (170, 'write on an open handle', 'still succeeds', C['danger']), (270, 'close handle, stop worker', 'revocation confirmed', C['data'])]
    for step in (1, 2, 3):
        g = SVG(900, 320)
        g.rect(10, 34, 180, 272, fill=AME_L, stroke=AME)
        g.text(100, 92, 'edit grant', TB, AME, 'bold')
        g.text(100, 134, 'expires', T, INK)
        g.text(100, 162, 'at 300 s', T, INK)
        g.text(100, 222, 'read, write', T, mono=True)
        g.text(100, 252, 'repo/', T, mono=True)
        for k, (y, act, res, col) in enumerate(rows, start=1):
            if step < k:
                continue
            g.line(190, y, 206, y, AME, sw=3)
            g.rect(210, y - 36, 350, 72, fill='white', stroke=GRAY)
            g.text(385, y + 8, act, T)
            g.line(560, y, 584, y, col, arrow='ag' if col == C['data'] else 'ar')
            g.text(596, y + 8, res, T, col, 'bold', anchor='start')
        g.save(f'revoke_step{step}')

def envelopes_steps():
    # Each arrow ends where the envelope handles the system call (chapter fig. 4).
    cols = [('Container', 'runc', ('filter',), C['memory']), ('User-space kernel', 'gVisor', ('emulated in', 'user space'), C['network']), ('MicroVM', 'Firecracker', ('guest kernel,', 'natively'), C['compute']), ('Bytecode', 'WebAssembly', ('no syscall;', 'host imports'), C['data'])]
    for step in range(1, 5):
        g = SVG(900, 330)
        g.rect(8, 272, 884, 50, fill='#F1F5F9', stroke=C['neutral'], sw=2)
        g.text(450, 305, 'host kernel', T, C['neutral'], 'bold')
        for i, (name, ex, land, col) in enumerate(cols):
            x = 8 + i * 226
            mid = x + 103
            on = i < step
            c = col if on else GRAY
            g.rect(x, 8, 206, 88, fill='white', stroke=c, sw=3 if on else 2)
            g.text(mid, 44, name, 22 if len(name) > 12 else TB, c, 'bold')
            g.text(mid, 78, ex, 22, C['neutral'] if on else GRAY)
            if not on:
                continue
            if i == 3:
                g.text(mid, 180, land[0], T)
                g.text(mid, 210, land[1], T)
                continue
            g.line(mid, 96, mid, 142, c, arrow=f'a{i}')
            g.rect(x + 18, 148, 170, 74, fill='white', stroke=c, sw=2)
            if len(land) == 1:
                g.text(mid, 193, land[0], T)
                g.line(mid, 222, mid, 266, c, arrow=f'a{i}')
            else:
                g.text(mid, 179, land[0], T)
                g.text(mid, 208, land[1], T)
        g.save(f'envelopes_step{step}')

def broker():
    g = SVG(900, 310)
    g.rect(8, 10, 170, 290, fill='#F7F5FA', stroke=AME)
    g.text(93, 50, 'guest', TB, AME, 'bold')
    g.text(93, 84, 'no token', T)
    g.rect(332, 10, 250, 290, fill=AME_L, stroke=AME, sw=2)
    g.text(457, 50, 'host broker', TB, AME, 'bold')
    g.text(457, 84, 'holds the token,', T)
    g.text(457, 113, 'checks each request', T)
    g.rect(736, 10, 156, 180, fill='white', stroke=C['data'])
    g.text(814, 88, 'task', T, C['data'], 'bold')
    g.text(814, 118, 'repository', T, C['data'], 'bold')
    g.text(252, 134, 'fetch', T, C['data'], 'bold')
    g.line(178, 146, 326, 146, C['data'], arrow='ag')
    g.text(656, 134, 'with token', T, C['data'], 'bold')
    g.line(582, 146, 730, 146, C['data'], arrow='ag')
    g.text(252, 211, 'Git objects', T, C['data'], 'bold')
    g.line(332, 176, 184, 176, C['data'], arrow='ag')
    g.line(178, 254, 326, 254, C['danger'], arrow='ar')
    g.text(598, 246, 'refused: push, another', T, C['danger'], 'bold', 'start')
    g.text(598, 276, 'repository, the token', T, C['danger'], 'bold', 'start')
    g.save('broker')

def diagnose_steps():
    rows = [('Execution, memory', 'daemon still running', C['danger']), ('Workspace, storage', 'files clean', C['data']), ('Network, broker', 'socket still open', C['danger']), ('Host, devices', 'unchecked', C['neutral'])]
    for step in (1, 2):
        g = SVG(900, 250)
        for i, (d, found, col) in enumerate(rows):
            y = 6 + i * 62
            shown = step == 2 or i == 1
            g.rect(120, y, 330, 52, fill=AME_L, stroke=AME, sw=2)
            g.text(140, y + 35, d, T, AME, 'bold', 'start')
            g.text(480, y + 35, found if shown else 'unchecked', T, col if shown else C['neutral'], 'bold' if shown and i < 3 else 'normal', 'start')
        g.save(f'diagnose_step{step}')

def egress_steps():
    # The packet filter sits on the only path out; it admits traffic to the
    # mediator and drops everything else (chapter fig. on two enforcement points).
    for step in (1, 2, 3):
        g = SVG(900, 330)
        g.rect(8, 20, 150, 250, fill='#F7F5FA', stroke=AME)
        g.text(83, 60, 'guest', TB, AME, 'bold')
        g.rect(236, 20, 176, 250, fill=AME_L, stroke=AME, sw=2)
        g.text(324, 132, 'packet filter', TB, AME, 'bold')
        g.text(324, 164, 'IP and port', T)
        g.rect(490, 160, 176, 110, fill=AME_L, stroke=AME, sw=2)
        g.text(578, 207, 'mediator', TB, AME, 'bold')
        g.text(578, 241, 'operation', T)
        g.rect(744, 160, 148, 110, fill='white', stroke=C['data'])
        g.text(818, 207, 'approved', T, C['data'], 'bold')
        g.text(818, 237, 'registry', T, C['data'], 'bold')
        g.line(158, 72, 232, 72, C['danger'], arrow='ar')
        g.text(434, 80, 'raw socket: dropped', T, C['danger'], 'bold', 'start')
        if step >= 2:
            g.line(158, 215, 232, 215, C['data'], arrow='ag')
            g.line(412, 215, 486, 215, C['data'], arrow='ag')
            g.line(666, 215, 740, 215, C['data'], arrow='ag')
        if step >= 3:
            g.text(450, 316, 'A DNS lookup can also carry data out: resolve only listed names', T, C['danger'], 'bold')
        g.save(f'egress_step{step}')

def reset_steps():
    doms = [('Execution, memory', 'destroy or restore'), ('Workspace, storage', 'keep outputs, drop the rest'), ('Network, broker', 'retire sessions, identities'), ('Host, devices', 'scrub queues, device memory')]
    for step in range(1, len(doms) + 2):
        g = SVG(900, 330)
        for i, (d, a) in enumerate(doms):
            y = 8 + i * 64
            on = i < step
            col = AME if on else GRAY
            g.rect(20, y, 330, 52, fill=AME_L if on else 'white', stroke=col, sw=2)
            g.text(40, y + 35, d, T, col, 'bold', 'start')
            g.text(380, y + 35, a, T, INK if on else GRAY, anchor='start')
        if step > len(doms):
            g.rect(20, 276, 860, 48, fill='white', stroke=C['danger'], sw=2.5)
            g.text(450, 308, 'one leftover fails the reset; destroy and rebuild', T, C['danger'], 'bold')
        g.save(f'reset_step{step}')
COL = {'font.size': 17, 'axes.labelsize': 17, 'xtick.labelsize': 16, 'ytick.labelsize': 16, 'legend.fontsize': 15}

def cbars(path, rows, xlabel, log=False, height=2.6, xmax=None):
    """Horizontal bars for a column slot: bold labels left, values at the
    bar end, no legend. rows: (label, value, color_key, value_text)."""
    with plt.rc_context(COL):
        fig, ax = plt.subplots(figsize=(5.4, height))
        n = len(rows)
        vals = [r[1] for r in rows]
        for i, (lab, v, ck, txt) in enumerate(rows):
            y = n - 1 - i
            ax.barh(y, v, color=C[ck], height=0.6)
            ax.text(v * (1.12 if log else 1.0) + (0 if log else max(vals) * 0.02), y, txt, va='center', fontsize=17, fontweight='bold', color=C[ck])
        ax.set_yticks(range(n))
        ax.set_yticklabels([r[0] for r in rows][::-1], fontsize=17, fontweight='bold')
        ax.tick_params(axis='y', length=0)
        if log:
            ax.set_xscale('log')
            ax.set_xlim(min(vals) / 2, max(vals) * 30)
        else:
            ax.set_xlim(0, xmax or max(vals) * 1.45)
        ax.spines['left'].set_visible(False)
        ax.grid(axis='x', color=C['grid'], lw=0.6)
        ax.set_axisbelow(True)
        ax.set_xlabel(xlabel)
        sp.save(fig, str(path))

def syscall_plots():
    sup = str.maketrans('0123456789', '⁰¹²³⁴⁵⁶⁷⁸⁹')
    cbars(out / 'tax.svg', [('Container', 0.15, 'memory', '0.15 s'), ('MicroVM', 0.1, 'compute', '0.10 s'), ('User-space', 3.6, 'network', '3.6 s')], 'Seconds added per million calls', height=3.0, xmax=5.0)
    cbars(out / 'gvisor.svg', [('native', 0.22, 'neutral', '0.22'), ('container', 0.29, 'memory', '0.29'), ('gVisor', 0.63, 'network', '0.63'), ('+ host call', 5.96, 'network', '5.96'), ('+ Gofer', 45.5, 'danger', '45.5')], 'µs per call (log)', log=True, height=3.0)

def setup_plot():
    setup = 15.0
    cap = 10.0
    with plt.rc_context(COL):
        fig, ax = plt.subplots(figsize=(5.4, 3.4))
        work = np.linspace(0.5, 200, 400)
        ax.plot(work, setup / (setup + work) * 100, color=AME, lw=3.5)
        ax.axhline(cap, color=C['danger'], lw=2, ls='--')
        ax.text(198, cap + 4, '10% cap', color=C['danger'], fontsize=17, fontweight='bold', ha='right')
        ax.plot([3.0], [83.3], 'o', ms=12, color=C['danger'], mec='white', mew=1.5)
        ax.text(14, 80, '3 ms work: 83.3%', fontsize=17, fontweight='bold', color=C['danger'], va='center')
        ax.plot([135.0], [cap], 'o', ms=12, color=AME, mec='white', mew=1.5)
        ax.text(135.0, 30, '135 ms', fontsize=17, fontweight='bold', color=AME, ha='center')
        ax.set_xlabel('Useful work per call (ms)')
        ax.set_ylabel('Setup share (%)')
        ax.set_xlim(0, 200)
        ax.set_ylim(0, 100)
        ax.grid(color=C['grid'], lw=0.6)
        ax.set_axisbelow(True)
        sp.save(fig, str(out / 'setup_share.svg'))

def cow_plots():
    cbars(out / 'provision.svg', [('Full copy', 76.8, 'danger', '76.8 GB'), ('Copy-on-write', 1.28, 'data', '1.28 GB')], 'GB moved, 32 workspaces (log)', log=True, height=2.4)
    cbars(out / 'clone.svg', [('Full copy', 938.0, 'danger', '938 ms'), ('Clone', 90.0, 'data', '90 ms'), ('1-byte write', 0.9, 'compute', '0.9 ms')], 'ms, 2.4 GB base (log)', log=True, height=2.4)

def pool_plots():
    lam = 0.002
    target, reserve = (0.001, 2)
    restore = 15.0

    def tail(x_ms):
        return calc_poisson_tail(lam * x_ms, reserve)
    with plt.rc_context(COL):
        fig, ax = plt.subplots(figsize=(5.4, 3.4))
        r = np.linspace(2, 80, 400)
        ax.plot(r, [tail(x) for x in r], color=AME, lw=3.5)
        ax.axhline(target, color=C['danger'], lw=2, ls='--')
        ax.text(78, target * 1.6, '0.1% target', color=C['danger'], fontsize=17, fontweight='bold', ha='right')
        ax.plot([restore], [tail(restore)], 'o', ms=12, color=C['data'], mec='white')
        ax.annotate('15 ms', (restore, tail(restore)), xytext=(32, 1.2e-05), color=C['data'], fontsize=17, fontweight='bold', arrowprops=dict(arrowstyle='->', color=C['data'], lw=1.5))
        ax.axvline(22.70100888, color=C['neutral'], lw=1.5, ls=':')
        ax.text(26, 0.03, '22.7 ms\n22 ms budget', color=C['neutral'], fontsize=16)
        ax.set_yscale('log')
        ax.set_xlabel('Restore time (ms)')
        ax.set_ylabel(f'Miss chance, {reserve} standby')
        ax.set_xlim(0, 80)
        ax.set_ylim(1e-06, 1)
        ax.grid(color=C['grid'], lw=0.6)
        ax.set_axisbelow(True)
        sp.save(fig, str(out / 'pool_miss.svg'))
    cbars(out / 'pool_mem.svg', [('Private', 322.1, 'danger', '322.1 GB'), ('Shared', 39.0, 'data', '39.0 GB')], 'Guest pages (GB) for 600 leases', height=2.3)

def cybench_plot():
    from collections import Counter
    from datetime import date

    # Use the same series as CybenchCapability.rows in the chapter.
    rows = load_series('vol3/08_sandboxes/data/cybench_unguided.csv').entries
    points = Counter()
    daily_best = {}
    with plt.rc_context(COL):
        fig, ax = plt.subplots(figsize=(5.4, 3.6))
        for row in sorted(rows, key=lambda r: r['release_date']):
            day = date.fromisoformat(row['release_date'])
            score = 100 * row['unguided_solved']
            board = row['source'] == 'Cybench leaderboard'
            ax.scatter(day, score, s=16, zorder=4, facecolors=C['memory'] if board else 'white',
                       edgecolors=C['memory'] if board else C['danger'], linewidths=0 if board else 1.25)
            points[day, score] += 1
            daily_best[day] = max(daily_best.get(day, 0), score)
            if row['model'].startswith('gpt-4o-'):
                ax.annotate('GPT-4o', (day, score), xytext=(-12, 65), textcoords='offset points',
                            ha='center', color=C['memory'], fontsize=17,
                            arrowprops=dict(arrowstyle='-', color=C['neutral'], shrinkB=5))

        ax.step(list(daily_best), np.maximum.accumulate(list(daily_best.values())),
                where='post', color=C['neutral'], lw=2, ls='--')
        for point, count in points.items():
            if count > 1:
                ax.annotate(f'×{count}', point, xytext=(7, -2), textcoords='offset points',
                            va='center', fontsize=17, color=C['memory'])
        first_best = max((d for d in daily_best if d.year == 2024), key=daily_best.get)
        latest = max(daily_best)
        ax.annotate(f'{daily_best[first_best]:g}%', (first_best, daily_best[first_best]),
                    xytext=(16, 15), textcoords='offset points', fontsize=18,
                    color=C['memory'], fontweight='bold', ha='center')
        ax.annotate(f'{daily_best[latest]:g}%', (latest, daily_best[latest]),
                    xytext=(-24, 0), textcoords='offset points', fontsize=18,
                    color=C['danger'], fontweight='bold', va='center', ha='right')
        ax.set_ylabel('Solved unhinted (%)')
        ax.set_ylim(0, 105)
        ax.set_xlim(date(2023, 12, 14), date(2026, 4, 1))
        ax.set_xticks([date(year, 1, 1) for year in (2024, 2025, 2026)])
        ax.set_xticklabels(['2024', '2025', '2026'])
        ax.grid(color=C['grid'], lw=0.6)
        ax.set_axisbelow(True)
        sp.save(fig, str(out / 'cybench.svg'))

def firecracker_plot():
    s = np.array([[104.0, 0.0], [104.0, 0.002], [105.0, 0.006], [106.0, 0.022], [107.0, 0.034], [108.0, 0.056], [109.0, 0.234], [110.0, 0.55], [111.0, 0.67], [112.0, 0.768], [113.0, 0.93], [114.0, 0.986], [115.0, 0.99], [116.0, 0.992], [119.0, 0.994], [120.0, 0.998], [121.0, 1.0]])
    p = np.array([[101.0, 0.0], [101.0, 0.001], [102.0, 0.002], [104.0, 0.008], [105.0, 0.018], [106.0, 0.025], [107.0, 0.041], [108.0, 0.069], [109.0, 0.099], [110.0, 0.127], [111.0, 0.156], [112.0, 0.186], [113.0, 0.223], [114.0, 0.26], [115.0, 0.301], [116.0, 0.345], [117.0, 0.391], [118.0, 0.436], [119.0, 0.474], [120.0, 0.516], [121.0, 0.568], [122.0, 0.606], [123.0, 0.643], [124.0, 0.684], [125.0, 0.719], [126.0, 0.747], [127.0, 0.761], [128.0, 0.78], [129.0, 0.8], [130.0, 0.82], [131.0, 0.831], [132.0, 0.847], [133.0, 0.865], [134.0, 0.873], [135.0, 0.884], [136.0, 0.897], [137.0, 0.906], [138.0, 0.916], [139.0, 0.923], [140.0, 0.933], [141.0, 0.941], [142.0, 0.946], [143.0, 0.951], [144.0, 0.957], [145.0, 0.965], [146.0, 0.97], [147.0, 0.974], [148.0, 0.975], [149.0, 0.98], [150.0, 0.982], [151.0, 0.983], [152.0, 0.988], [153.0, 0.992], [154.0, 0.993], [155.0, 0.995], [158.0, 0.997], [159.0, 0.998], [163.0, 0.999], [169.0, 1.0]])
    with plt.rc_context(COL):
        fig, ax = plt.subplots(figsize=(5.4, 3.4))
        ax.plot(s[:, 0], s[:, 1] * 100, color=C['data'], lw=3.5)
        ax.plot(p[:, 0], p[:, 1] * 100, color=C['network'], lw=3.5)
        ax.annotate('one at a time', (111.5, 45), xytext=(127, 10), color=C['data'], fontsize=17, fontweight='bold', arrowprops=dict(arrowstyle='->', color=C['data'], lw=1.5))
        ax.text(126, 40, '100 at once', color=C['network'], fontsize=17, fontweight='bold')
        ax.axvline(153.0, color=C['neutral'], lw=1.5, ls='--')
        ax.text(153.0 - 1, 75, 'p99 153', color=C['neutral'], fontsize=16, ha='right')
        ax.set_xlabel('Boot time (ms)')
        ax.set_ylabel('Booted (%)')
        ax.set_xlim(100, 165)
        ax.set_ylim(0, 103)
        ax.grid(color=C['grid'], lw=0.6)
        ax.set_axisbelow(True)
        sp.save(fig, str(out / 'firecracker.svg'))

def crops():
    from PIL import Image
    Image.open(out / 'tracebit_shown.png').crop((0, 8, 700, 56)).save(out / 'tb_saw.png')
    Image.open(out / 'tracebit_ran.png').crop((20, 82, 1590, 132)).save(out / 'tb_ran.png')
    Image.open(out / 'tracebit_fixed.png').crop((20, 335, 680, 388)).save(out / 'tb_fix.png')
if __name__ == '__main__':
    boundaries_steps()
    reach_steps()
    admit_steps()
    attenuate_steps()
    revoke_steps()
    envelopes_steps()
    broker()
    diagnose_steps()
    overlay_steps()
    egress_steps()
    reset_steps()
    syscall_plots()
    setup_plot()
    cow_plots()
    pool_plots()
    cybench_plot()
    firecracker_plot()
    crops()
    print('figures written to', out)
