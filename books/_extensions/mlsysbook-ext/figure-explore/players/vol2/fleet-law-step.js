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

    // Exact fleet-law-step.svg coordinates (inside translate(0,8)):
    // Row A (N devices): Compute (150,40,330,24), Overlap (410,32,70,72), Comm (410,72,160,24), Sync (570,72,80,24), Step 150..650 (500 units).
    // Row B (2N devices): Compute (150,195,165,24), Overlap (270,187,45,72), Comm (270,227,200,24), Sync (470,227,90,24), Ideal x=400 (250), Beyond ideal (400,187,160,72), Step 150..560 (410 units).
    const STATES = [
      {
        cursorX: 480,
        row: 'A',
        boxes: [{ x: 150, y: 40, w: 330, h: 24, stroke: '#1d4ed8', fill: 'rgba(37, 99, 235, 0.14)' }],
        badge: { x: 315, y: 18, text: 'N devices · Compute = 330 units', stroke: '#1d4ed8', bg: '#eff6ff', fg: '#1e3a8a' },
        focus: 'M42,16h596v130h-596z',
        etaN: '66.0%',
        eta2N: '—',
        eq: 'T_compute / N = 330 units (upper lane)'
      },
      {
        cursorX: 570,
        row: 'A',
        boxes: [
          { x: 410, y: 32, w: 70, h: 72, stroke: '#475569', fill: 'rgba(100, 116, 139, 0.16)' },
          { x: 410, y: 72, w: 160, h: 24, stroke: '#b45309', fill: 'rgba(217, 119, 6, 0.14)' }
        ],
        badge: { x: 480, y: 18, text: 'Overlap hides 70 of 160 comm units (90 exposed)', stroke: '#b45309', bg: '#fffbeb', fg: '#78350f' },
        focus: 'M135,16h510v130h-510z',
        etaN: '66.0%',
        eta2N: '—',
        eq: 'T_comm(N) − T_overlap(N) = 160 − 70 = 90 exposed transfer units'
      },
      {
        cursorX: 650,
        row: 'A',
        boxes: [
          { x: 150, y: 32, w: 500, h: 72, stroke: '#007A87', fill: 'rgba(0, 122, 135, 0.08)' },
          { x: 570, y: 72, w: 80, h: 24, stroke: '#6d28d9', fill: 'rgba(109, 40, 217, 0.15)' }
        ],
        badge: { x: 455, y: 18, text: 'T_step(N) = 500 units · η_fleet = 330 / 500 = 66.0%', stroke: '#007A87', bg: '#e6f6f8', fg: '#005b66' },
        focus: 'M42,16h616v136h-616z',
        etaN: '66.0%',
        eta2N: '—',
        eq: 'T_step(N) = 330 + 160 + 80 − 70 = 500 units · η_fleet(N) = 66.0%'
      },
      {
        cursorX: 315,
        row: 'B',
        boxes: [{ x: 150, y: 195, w: 165, h: 24, stroke: '#1d4ed8', fill: 'rgba(37, 99, 235, 0.16)' }],
        badge: { x: 355, y: 334, text: '2N devices · Compute halves to 165 · ideal step = 250', stroke: '#1d4ed8', bg: '#eff6ff', fg: '#1e3a8a' },
        focus: 'M42,158h530v184h-530z',
        etaN: '66.0%',
        eta2N: '40.2% (pending comm/sync)',
        eq: 'T_compute / (2N) = 165 units · Ideal half-step reference = 250 units'
      },
      {
        cursorX: 470,
        row: 'B',
        boxes: [
          { x: 270, y: 187, w: 45, h: 72, stroke: '#475569', fill: 'rgba(100, 116, 139, 0.18)' },
          { x: 270, y: 227, w: 200, h: 24, stroke: '#b45309', fill: 'rgba(217, 119, 6, 0.16)' }
        ],
        badge: { x: 375, y: 334, text: 'Shorter compute hides only 45 of 200 comm units (155 exposed)', stroke: '#b45309', bg: '#fffbeb', fg: '#78350f' },
        focus: 'M135,158h450v184h-450z',
        etaN: '66.0%',
        eta2N: '40.2%',
        eq: 'Overlap shrinks 70 → 45 units; exposed comm grows 90 → 155 units'
      },
      {
        cursorX: 560,
        row: 'B',
        boxes: [
          { x: 400, y: 187, w: 160, h: 72, stroke: '#A51C30', fill: 'rgba(165, 28, 48, 0.13)' },
          { x: 470, y: 227, w: 90, h: 24, stroke: '#6d28d9', fill: 'rgba(109, 40, 217, 0.16)' }
        ],
        badge: { x: 390, y: 334, text: 'T_step(2N) = 410 (160 beyond ideal) · η = 40.2% · 1.22× speedup', stroke: '#A51C30', bg: '#fdf0f2', fg: '#8e1628' },
        focus: 'M42,20h616v322h-616z',
        etaN: '66.0%',
        eta2N: '40.2% (< 50% C³ bound)',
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
          'With a 90-unit synchronization tail, T_step(2N) = 165 + 200 + 90 - 45 = 410 units—160 hatched units past the 250-unit ideal (1.22× speedup vs. 2.00×)—dropping compute share from 66.0% to 40.2% where C³ communication and coordination dominate.'
      }
    ];

    const playhead = mk('line', {
      x1: 480,
      y1: 28,
      x2: 480,
      y2: 112,
      stroke: '#007A87',
      'stroke-width': 2.6,
      'data-motion-object': 'true'
    });
    const playDot = mk('circle', {
      cx: 480,
      cy: 28,
      r: 4.8,
      fill: '#007A87',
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
            rx: 4,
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
          rx: 5,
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
            'font-family': 'system-ui, -apple-system, sans-serif',
            'font-size': 10.6,
            'font-weight': 700,
            fill: s.badge.fg
          },
          s.badge.text
        )
      );

      setCursor(s.cursorX, s.row, s.badge.stroke);
      focusGuard.setAttribute('d', s.focus);

      summary.innerHTML = `
        <div class="v2-fl-chip"><span>N-Device Compute Share η(N)</span><strong>${s.etaN} (330 / 500)</strong></div>
        <div class="v2-fl-chip ${index === 5 ? 'is-warn' : ''}"><span>2N-Device Compute Share η(2N)</span><strong>${s.eta2N}</strong></div>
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
        'Compare the N-device and 2N-device timelines to see shrinking overlap cut fleet compute share from 66.0% to 40.2% and add 160 excess units.',
      scope:
        'Illustrative strong-scaling Fleet Law decomposition T_step(N) = T_compute/N + T_comm(N) + T_sync(N) − T_overlap(N) matching the bar lengths in fleet-law-step.svg (N: 330 + 160 + 80 − 70 = 500 units, η = 66.0%; 2N: 165 + 200 + 90 − 45 = 410 units vs. 250 ideal, η = 40.2%, 1.22× speedup). Bar lengths are schematic, not measured hardware traces.',
      steps,
      render(i, { stage, details }) {
        if (!canvas.isConnected) stage.append(canvas);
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
