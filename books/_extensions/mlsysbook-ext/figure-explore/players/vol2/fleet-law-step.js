/* Original-artwork Explore mechanism: Vol II Ch 1 Anatomy of a Fleet Law Step. */
(() => {
  'use strict';
  window.MLSysFigureLessons = window.MLSysFigureLessons || {};
  window.MLSysFigureLessons['original-v2-fleet-law-step'] = async (root, context) => {
    if (!context.verifiedArtwork || !window.MLSysOriginalPlayer) {
      throw new Error('Verified original artwork and shared player required');
    }
    const svg = context.verifiedArtwork.cloneNode(true);
    const NS = 'http://www.w3.org/2000/svg';
    const vb = svg.viewBox.baseVal;
    const W = vb.width;
    const H = vb.height;
    if (!W || !H) throw new Error('Original Fleet Law SVG viewBox required');

    root.classList.add('mlsys-original-v2-fleet-law-step');
    if (!svg.getAttribute('font-family')) {
      svg.setAttribute('font-family', 'Helvetica Neue, Helvetica, Arial, sans-serif');
    }
    svg.setAttribute('role', 'img');
    svg.setAttribute(
      'aria-label',
      'Why does doubling the device count leave the 2N step well past half length?'
    );

    // Give Row B's bottom summary pill 20px of dedicated breathing room below T_step(2N).
    svg.setAttribute('viewBox', `0 0 ${W} ${H + 20}`);
    const overlay = document.createElementNS(NS, 'g');
    overlay.setAttribute('data-explore-overlay', 'true');
    // Match the root <g transform="translate(0,8)"> inside fleet-law-step.svg.
    overlay.setAttribute('transform', 'translate(0,8)');
    svg.append(overlay);

    const mk = (tag, attrs = {}, text = null) => {
      const el = document.createElementNS(NS, tag);
      for (const [k, v] of Object.entries(attrs)) el.setAttribute(k, String(v));
      if (text !== null) el.textContent = text;
      return el;
    };

    const focusGuard = mk('path', {
      d: 'M40,20h600v294h-600z',
      fill: 'none',
      stroke: 'none',
      'data-mlsys-focus': ''
    });
    const highlightLayer = mk('g', { class: 'v2-fl-highlights' });
    const cursorLayer = mk('g', { class: 'v2-fl-cursor' });
    const badgeLayer = mk('g', { class: 'v2-fl-badges' });
    overlay.append(focusGuard, highlightLayer, cursorLayer, badgeLayer);

    // Declared Vol II C³ architecture palette (volumes/vol2/palette.md):
    // C1 compute: #1F407A / #EAF1F8 / #14294E; C2 comm: #D97706 / #FEF3C7 / #B45309;
    // C3 sync: #7C3AED / #F3E8FF / #6D28D9; fault/excess: #DC2626 / #FEE2E2 / #B91C1C.
    const STATES = [
      {
        cursorX: 480,
        row: 'A',
        boxes: [{ x: 150, y: 40, w: 330, h: 24, rx: 2, stroke: '#1F407A', fill: 'rgba(31, 64, 122, 0.14)' }],
        badge: { x: 315, y: 18, text: 'N devices · Compute = 330 units', stroke: '#1F407A', bg: '#EAF1F8', fg: '#14294E' },
        focus: 'M42,16h596v130h-596z',
        etaN: '66.0%',
        eta2N: '—',
        stripStep: 'T_compute(N) = 330',
        eq: 'T_compute / N = 330 units (upper lane)'
      },
      {
        cursorX: 570,
        row: 'A',
        boxes: [
          { x: 410, y: 32, w: 70, h: 72, rx: 4, stroke: '#475569', fill: 'rgba(100, 116, 139, 0.16)' },
          { x: 410, y: 72, w: 160, h: 24, rx: 2, stroke: '#D97706', fill: 'rgba(217, 119, 6, 0.14)' }
        ],
        badge: { x: 480, y: 18, text: 'Overlap hides 70 of 160 comm units (90 exposed)', stroke: '#D97706', bg: '#FEF3C7', fg: '#B45309' },
        focus: 'M135,16h510v130h-510z',
        etaN: '66.0%',
        eta2N: '—',
        stripStep: 'Exposed comm = 90',
        eq: 'T_comm(N) − T_overlap(N) = 160 − 70 = 90 exposed transfer units'
      },
      {
        cursorX: 650,
        row: 'A',
        boxes: [
          { x: 150, y: 32, w: 500, h: 72, rx: 4, stroke: '#1F407A', fill: 'rgba(31, 64, 122, 0.08)' },
          { x: 570, y: 72, w: 80, h: 24, rx: 2, stroke: '#7C3AED', fill: 'rgba(124, 58, 237, 0.15)' }
        ],
        badge: { x: 455, y: 18, text: 'T_step(N) = 500 units · f_compute = 330 / 500 = 66.0%', stroke: '#7C3AED', bg: '#F3E8FF', fg: '#6D28D9' },
        focus: 'M42,16h616v136h-616z',
        etaN: '66.0%',
        eta2N: '—',
        stripStep: 'T_step(N) = 500',
        eq: 'T_step(N) = 330 + 160 + 80 − 70 = 500 units · f_compute(N) = 66.0%'
      },
      {
        cursorX: 315,
        row: 'B',
        boxes: [{ x: 150, y: 195, w: 165, h: 24, rx: 2, stroke: '#1F407A', fill: 'rgba(31, 64, 122, 0.16)' }],
        badge: { x: 355, y: 334, text: '2N devices · Compute halves to 165 · ideal step = 250', stroke: '#1F407A', bg: '#EAF1F8', fg: '#14294E' },
        focus: 'M42,158h530v184h-530z',
        etaN: '66.0%',
        eta2N: '40.2% (pending comm/sync)',
        stripStep: 'T_compute(2N) = 165',
        eq: 'T_compute / (2N) = 165 units · Ideal half-step reference = 250 units'
      },
      {
        cursorX: 470,
        row: 'B',
        boxes: [
          { x: 270, y: 187, w: 45, h: 72, rx: 4, stroke: '#475569', fill: 'rgba(100, 116, 139, 0.18)' },
          { x: 270, y: 227, w: 200, h: 24, rx: 2, stroke: '#D97706', fill: 'rgba(217, 119, 6, 0.16)' }
        ],
        badge: { x: 375, y: 334, text: 'Shorter compute hides only 45 of 200 comm units (155 exposed)', stroke: '#D97706', bg: '#FEF3C7', fg: '#B45309' },
        focus: 'M135,158h450v184h-450z',
        etaN: '66.0%',
        eta2N: '40.2%',
        stripStep: 'Exposed comm = 155',
        eq: 'Overlap shrinks 70 → 45 units; exposed comm grows 90 → 155 units'
      },
      {
        cursorX: 560,
        row: 'B',
        boxes: [
          { x: 400, y: 187, w: 160, h: 72, rx: 4, stroke: '#DC2626', fill: 'rgba(220, 38, 38, 0.13)' },
          { x: 470, y: 227, w: 90, h: 24, rx: 2, stroke: '#7C3AED', fill: 'rgba(124, 58, 237, 0.16)' }
        ],
        badge: { x: 390, y: 334, text: 'T_step(2N) = 410 (160 beyond ideal) · f_compute = 40.2% · 1.22× speedup', stroke: '#DC2626', bg: '#FEE2E2', fg: '#B91C1C' },
        focus: 'M42,20h616v322h-616z',
        etaN: '66.0%',
        eta2N: '40.2% (less than half the step)',
        stripStep: 'T_step(2N) = 410 (+160)',
        eq: 'T_step(2N) = 165 + 200 + 90 − 45 = 410 units (250 ideal + 160 excess) · speedup 500/410 = 1.22×'
      }
    ];

    const steps = [
      {
        label: 'Execute local compute on N devices (330 units)',
        description:
          'On N devices, local arithmetic occupies 330 illustrative time units on the upper lane before communication completes.'
      },
      {
        label: 'Overlap 70 communication units beneath compute',
        description:
          'Asynchronous transfers launch before compute ends, hiding 70 of the 160 communication units inside the gray overlap band and leaving 90 transfer units exposed.'
      },
      {
        label: 'Close the N-device step at 500 units (66.0% share)',
        description:
          'Adding 80 units of barrier synchronization gives T_step(N) = 330 + 160 + 80 - 70 = 500 units, for a useful compute-time fraction of 330 / 500 = 66.0%.'
      },
      {
        label: 'Double to 2N devices and halve compute to 165',
        description:
          'Strong-scaling the fixed workload across 2N devices cuts local compute in half to 165 units and sets the dashed ideal half-step benchmark at 250 units.'
      },
      {
        label: 'Shrink overlap from 70 to 45 units',
        description:
          'Because the 165-unit compute window finishes earlier while 2N collective traffic rises to 200 units, overlap shrinks from 70 to 45 units and leaves 155 communication units exposed.'
      },
      {
        label: 'Add 160 excess units beyond ideal (40.2% share)',
        description:
          'The 90 units of synchronization bring the step to 410 units. The hatched span marks the 160 units beyond the ideal half-step. The speedup is 1.22×, and useful computation occupies 40.2% of the step.'
      }
    ];

    const playhead = mk('line', {
      x1: 480,
      y1: 28,
      x2: 480,
      y2: 112,
      stroke: '#1F407A',
      'stroke-width': 2.6,
      'data-motion-object': 'true'
    });
    const playDot = mk('circle', {
      cx: 480,
      cy: 28,
      r: 4.8,
      fill: '#1F407A',
      stroke: '#ffffff',
      'stroke-width': 1.8,
      'data-motion-object': 'true'
    });
    cursorLayer.append(playhead, playDot);

    const canvas = document.createElement('div');
    canvas.className = 'v2-fl-canvas';
    canvas.tabIndex = 0;
    canvas.setAttribute('aria-label', 'Fleet Law timeline comparing N devices and 2N devices.');
    canvas.append(svg);

    const liveStrip = document.createElement('div');
    liveStrip.className = 'v2-fl-strip';
    const summary = document.createElement('div');
    summary.className = 'v2-fl-summary';
    const equation = document.createElement('p');
    equation.className = 'v2-fl-eq';

    function setCursor(x, row, color) {
      const y1 = row === 'A' ? 28 : 183;
      const y2 = row === 'A' ? 110 : 265;
      playhead.setAttribute('x1', x.toFixed(1));
      playhead.setAttribute('x2', x.toFixed(1));
      playhead.setAttribute('y1', String(y1));
      playhead.setAttribute('y2', String(y2));
      playhead.setAttribute('stroke', color);
      playDot.setAttribute('cx', x.toFixed(1));
      playDot.setAttribute('cy', String(y1));
      playDot.setAttribute('fill', color);
    }

    function paint(index) {
      const s = STATES[index];
      highlightLayer.replaceChildren();
      badgeLayer.replaceChildren();

      for (const b of s.boxes) {
        highlightLayer.append(
          mk('rect', {
            x: b.x,
            y: b.y,
            width: b.w,
            height: b.h,
            rx: b.rx,
            fill: b.fill,
            stroke: b.stroke,
            'stroke-width': 2.3
          })
        );
      }

      const bw = Math.max(190, s.badge.text.length * 6.0 + 22);
      const bx = Math.max(14, Math.min(W - bw - 14, s.badge.x - bw / 2));
      const by = s.badge.y - 12;
      badgeLayer.append(
        mk('rect', {
          x: bx.toFixed(1),
          y: by.toFixed(1),
          width: bw.toFixed(1),
          height: 21,
          rx: 3,
          fill: s.badge.bg,
          stroke: s.badge.stroke,
          'stroke-width': 1.6
        }),
        mk(
          'text',
          {
            x: (bx + bw / 2).toFixed(1),
            y: (by + 14.3).toFixed(1),
            'text-anchor': 'middle',
            'font-size': 10.6,
            'font-weight': 700,
            fill: s.badge.fg
          },
          s.badge.text
        )
      );

      setCursor(s.cursorX, s.row, s.badge.stroke);
      focusGuard.setAttribute('d', s.focus);

      liveStrip.innerHTML = `
        <span>Row <strong>${s.row === 'A' ? 'N devices' : '2N devices'}</strong> (${s.stripStep})</span>
        <span>f_compute(N) <strong>${s.etaN}</strong> (330 / 500)</span>
        <span class="${index === 5 ? 'is-warn' : ''}">f_compute(2N) <strong>${index >= 3 ? '40.2% (165 / 410)' : '—'}</strong></span>
      `;

      summary.innerHTML = `
        <div class="v2-fl-chip"><span>Compute-time fraction on N devices</span><strong>${s.etaN} (330 / 500)</strong></div>
        <div class="v2-fl-chip ${index === 5 ? 'is-warn' : ''}"><span>Compute-time fraction on 2N devices</span><strong>${s.eta2N}</strong></div>
      `;
      equation.textContent = s.eq;
      root.dataset.step = String(index);
      root.dataset.row = s.row;
    }

    return window.MLSysOriginalPlayer.create({
      root,
      outer: context.outer,
      layout: 'compact',
      title: 'Why does doubling the device count leave the 2N step well past half length?',
      intro:
        'Doubling the device count halves local computation. Communication and synchronization take longer, and less of the transfer overlaps computation.',
      scope:
        'Illustrative strong-scaling Fleet Law decomposition T_step(N) = T_compute/N + T_comm(N) + T_sync(N) − T_overlap(N) matching the bar lengths in fleet-law-step.svg (N: 330 + 160 + 80 − 70 = 500 units, f_compute = 66.0%, 2N: 165 + 200 + 90 − 45 = 410 units vs. 250 ideal, f_compute = 40.2%, 1.22× speedup). Bar lengths are schematic, not measured hardware traces.',
      steps,
      render(i, { stage, details }) {
        if (!canvas.isConnected) stage.append(canvas, liveStrip);
        if (details && !summary.isConnected) details.append(summary, equation);
        paint(i);
      },
      transition({ from, to, onFrame }) {
        if (Math.abs(to - from) !== 1) return;
        const a = STATES[from];
        const b = STATES[to];
        if (a.row !== b.row) return;
        onFrame((p) => {
          setCursor(a.cursorX + (b.cursorX - a.cursorX) * p, b.row, b.badge.stroke);
        });
      }
    });
  };
})();
