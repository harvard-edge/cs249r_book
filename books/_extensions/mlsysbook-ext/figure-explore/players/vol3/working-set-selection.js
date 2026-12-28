/* Original-artwork Explore mechanism: Vol III Ch 4 Working-Set Selection vs. Appending. */
(() => {
  'use strict';
  window.MLSysFigureLessons = window.MLSysFigureLessons || {};
  window.MLSysFigureLessons['original-v3-working-set-selection'] = async (root, context) => {
    if (!context.verifiedArtwork || !window.MLSysOriginalPlayer) {
      throw new Error('Verified original artwork and shared player required');
    }
    const svg = context.verifiedArtwork.cloneNode(true);
    const NS = 'http://www.w3.org/2000/svg';
    const vb = svg.viewBox.baseVal;
    const W = vb.width;
    const H = vb.height;
    if (!W || !H) throw new Error('Original working-set SVG viewBox required');

    root.classList.add('mlsys-original-v3-working-set-selection');
    if (!svg.getAttribute('font-family')) {
      svg.setAttribute('font-family', 'Helvetica Neue, Helvetica, Arial, sans-serif');
    }
    svg.setAttribute('role', 'img');
    svg.setAttribute(
      'aria-label',
      'How does working-set selection keep appended tool results from displacing task state?'
    );

    const overlay = document.createElementNS(NS, 'g');
    overlay.setAttribute('data-explore-overlay', 'true');
    // Match root <g transform="translate(4,2)"> inside context_working_set_dynamics.svg.
    overlay.setAttribute('transform', 'translate(4,2)');
    svg.append(overlay);

    const mk = (tag, attrs = {}, text = null) => {
      const el = document.createElementNS(NS, tag);
      for (const [k, v] of Object.entries(attrs)) el.setAttribute(k, String(v));
      if (text !== null) el.textContent = text;
      return el;
    };

    const focusGuard = mk('path', {
      d: 'M24,18h628v326h-628z',
      fill: 'none',
      stroke: 'none',
      'data-mlsys-focus': ''
    });
    const highlightLayer = mk('g', { class: 'v3-ws-highlights' });
    const motionLayer = mk('g', { class: 'v3-ws-motion' });
    const badgeLayer = mk('g', { class: 'v3-ws-badges' });
    overlay.append(focusGuard, highlightLayer, motionLayer, badgeLayer);

    const mover = mk('rect', {
      x: 502,
      y: 120,
      width: 48,
      height: 16,
      rx: 2,
      fill: '#7C3AED',
      'fill-opacity': '0.85',
      stroke: '#ffffff',
      'stroke-width': 1.5,
      visibility: 'hidden',
      'data-motion-object': 'true'
    });
    motionLayer.append(mover);

    // Declared Vol III agentic-stack palette (volumes/vol3/palette.md):
    // compute #0284C7/#E0F2FE/#0369A1, memory/context #16A34A/#DCFCE7/#15803D,
    // tools #D97706/#FEF3C7/#B45309, storage/retained #7C3AED/#F3E8FF/#6D28D9, fault #DC2626/#FEE2E2/#B91C1C.
    const STATES = [
      {
        boxes: [{ x: 96, y: 70, w: 472, h: 30, rx: 2, s: '#475569', f: 'rgba(100, 116, 139, 0.14)' }],
        badge: { x: 332, y: 54, text: 'Input ceiling S_max − K_max reserves K_max for output', s: '#475569', bg: '#F8FAFC', fg: '#0F172A' },
        focus: 'M24,36h624v286h-624z',
        stateA: '45% (baseline)',
        stateB: '45% (baseline)',
        stripObs: 'K_max reserved',
        note: 'Partition invariant: S_system + S_tools + S_state + S_obs ≤ S_max − K_max.'
      },
      {
        boxes: [
          { x: 108, y: 108, w: 58, h: 194, rx: 2, s: '#0284C7', f: 'rgba(2, 132, 199, 0.10)' },
          { x: 368, y: 108, w: 58, h: 194, rx: 2, s: '#16A34A', f: 'rgba(22, 163, 74, 0.10)' }
        ],
        badge: { x: 268, y: 54, text: 'Turn t: both policies hold 2 observation slices and 45% state', s: '#0284C7', bg: '#E0F2FE', fg: '#0369A1' },
        focus: 'M32,36h560v296h-560z',
        stateA: '45% (2 obs slices)',
        stateB: '45% (2 obs slices)',
        stripObs: '2 slices (20%)',
        note: 'At turn t, 15% system + 15% tools + 45% state + 20% observations leaves 5% slack below S_max − K_max.'
      },
      {
        boxes: [{ x: 180, y: 98, w: 58, h: 204, rx: 2, s: '#D97706', f: 'rgba(217, 119, 6, 0.12)' }],
        badge: { x: 215, y: 54, text: 'Panel A · Turn t+1: 4 slices (40%) compress state to 30%', s: '#D97706', bg: '#FEF3C7', fg: '#B45309' },
        focus: 'M36,36h308v298h-308z',
        stateA: '30% (4 obs slices)',
        stateB: '45% (2 inline + 2 offloaded)',
        stripObs: '4 vs. 2 slices',
        note: 'Appending resends earlier raw tool logs on turn t+1, doubling S_obs and shrinking S_state.'
      },
      {
        boxes: [
          { x: 252, y: 98, w: 58, h: 204, rx: 2, s: '#DC2626', f: 'rgba(220, 38, 38, 0.12)' },
          { x: 252, y: 218, w: 58, h: 24, rx: 2, s: '#DC2626', f: 'rgba(220, 38, 38, 0.22)' }
        ],
        badge: { x: 225, y: 54, text: 'Panel A · Turn t+2: 6 slices (60%) leave 10% for state', s: '#DC2626', bg: '#FEE2E2', fg: '#B91C1C' },
        focus: 'M36,36h314v302h-314z',
        stateA: '10% SQUEEZED (6 slices)',
        stateB: '45% protected',
        stripObs: '6 vs. 2 slices',
        note: 'By turn t+2, appended observations consume 60% of the input budget and displace active constraints and code excerpts.'
      },
      {
        boxes: [
          { x: 368, y: 108, w: 190, h: 194, rx: 4, s: '#16A34A', f: 'rgba(22, 163, 74, 0.09)' },
          { x: 588, y: 102, w: 66, h: 96, rx: 3, s: '#7C3AED', f: 'rgba(124, 58, 237, 0.13)' }
        ],
        badge: { x: 495, y: 54, text: 'Panel B: cap at 2 inline slices · offload 4 older to retained records', s: '#16A34A', bg: '#DCFCE7', fg: '#15803D' },
        focus: 'M346,36h316v302h-316z',
        stateA: '10% squeezed',
        stateB: '45% steady (4 off-wire)',
        stripObs: '2 slices (20%)',
        note: 'Selection bounds inline S_obs at 20% across every turn by moving 4 older results outside the serialized request.'
      },
      {
        boxes: [
          { x: 500, y: 108, w: 58, h: 194, rx: 2, s: '#16A34A', f: 'rgba(22, 163, 74, 0.12)' },
          { x: 588, y: 102, w: 66, h: 96, rx: 3, s: '#7C3AED', f: 'rgba(124, 58, 237, 0.16)' }
        ],
        badge: { x: 495, y: 54, text: 'Retrieve by handle · 30-turn input totals', s: '#7C3AED', bg: '#F3E8FF', fg: '#6D28D9' },
        focus: 'M28,36h634v306h-634z',
        stateA: '3.03M tokens with a larger window',
        stateB: '1.41M tokens',
        stripObs: '2.1× as many by appending',
        note: 'With fixed task state, appending exceeds the 128,000-token window on turn 21. The 30-turn comparison allows a larger window for appending.'
      }
    ];

    const steps = [
      {
        label: 'Reserve output budget K_max below S_max',
        description:
          'Every serialized request must stay beneath the dashed input ceiling S_max - K_max so the hatched K_max reserve remains available for generation above fixed system (15%) and tool-schema (15%) shares.'
      },
      {
        label: 'Start turn t with 2 observation slices and 45% state',
        description:
          'At turn t, both Panel A and Panel B carry 2 recent tool-result slices (20% of the input limit) above an intact 45% task-state block.'
      },
      {
        label: 'Append at turn t+1 (4 slices squeeze state to 30%)',
        description:
          'In Panel A (Append every result), resending prior tool outputs grows S_obs to 4 slices (40% of the input limit) and compresses task state from 45% down to 30%.'
      },
      {
        label: 'Append at turn t+2 (6 slices displace task state)',
        description:
          'By turn t+2 in Panel A, 6 observation slices occupy 60% of the input budget. The red segment leaves 10% for task state, so the runtime may drop constraints or code excerpts.'
      },
      {
        label: 'Offload 4 older results to retained records',
        description:
          'In Panel B (Select for the next step), the runtime caps inline observations at the 2 latest slices and moves 4 older outputs into external retained records, holding S_state steady at 45% across turns t, t+1, and t+2.'
      },
      {
        label: 'Retrieve external records on demand by handle',
        description:
          'The runtime can retrieve a retained record by its handle. In the repair example, selection uses 1.41M input tokens over 30 turns. With a window large enough for all 30 turns, appending uses 3.03M tokens, about 2.1 times as many.'
      }
    ];

    const canvas = document.createElement('div');
    canvas.className = 'v3-ws-canvas';
    canvas.tabIndex = 0;
    canvas.setAttribute('aria-label', 'Context budget comparison between naive appending and working-set selection.');
    canvas.append(svg);

    const liveStrip = document.createElement('div');
    liveStrip.className = 'v3-ws-strip';
    const cards = document.createElement('div');
    cards.className = 'v3-ws-cards';
    const readout = document.createElement('p');
    readout.className = 'v3-ws-readout';

    function paint(index) {
      const s = STATES[index];
      highlightLayer.replaceChildren();
      badgeLayer.replaceChildren();
      mover.setAttribute('visibility', 'hidden');

      for (const b of s.boxes) {
        highlightLayer.append(
          mk('rect', {
            x: b.x,
            y: b.y,
            width: b.w,
            height: b.h,
            rx: b.rx,
            fill: b.f,
            stroke: b.s,
            'stroke-width': 2.3
          })
        );
      }

      const bw = Math.max(210, s.badge.text.length * 5.9 + 22);
      const bx = Math.max(12, Math.min(W - bw - 20, s.badge.x - bw / 2));
      const by = s.badge.y - 16;
      badgeLayer.append(
        mk('rect', {
          x: bx.toFixed(1),
          y: by.toFixed(1),
          width: bw.toFixed(1),
          height: 21,
          rx: 3,
          fill: s.badge.bg,
          stroke: s.badge.s,
          'stroke-width': 1.6
        }),
        mk(
          'text',
          {
            x: (bx + bw / 2).toFixed(1),
            y: (by + 14.3).toFixed(1),
            'text-anchor': 'middle',
            'font-size': 10.5,
            'font-weight': 700,
            fill: s.badge.fg
          },
          s.badge.text
        )
      );

      focusGuard.setAttribute('d', s.focus);

      liveStrip.innerHTML = `
        <span class="${index >= 3 ? 'is-squeezed' : ''}">Append <strong>${index === 5 ? '3.03M tok' : index >= 3 ? '10% state' : index === 2 ? '30% state' : '45% state'}</strong></span>
        <span class="is-steady">Select <strong>${index === 5 ? '1.41M tok' : '45% state'}</strong></span>
        <span>${index === 5 ? 'Append / select' : 'Inline S_obs'} <strong>${s.stripObs}</strong></span>
      `;

      cards.innerHTML = `
        <div class="v3-ws-card ${index >= 3 ? 'is-squeezed' : ''}">
          <span>Panel A · Append Every Result (${index === 5 ? 'total input' : 'S_state'})</span>
          <strong>${s.stateA}</strong>
        </div>
        <div class="v3-ws-card is-steady">
          <span>Panel B · Working-Set Selection (${index === 5 ? 'total input' : 'S_state'})</span>
          <strong>${s.stateB}</strong>
        </div>
      `;
      readout.textContent = s.note;
      root.dataset.step = String(index);
    }

    return window.MLSysOriginalPlayer.create({
      root,
      outer: context.outer,
      layout: 'compact',
      title: 'How does working-set selection keep appended tool results from displacing task state?',
      intro:
        'Compare how appending 6 observation slices and retaining only 2 in the request affect the space available for task state.',
      scope:
        'Schematic request-bar shares from context_working_set_dynamics.svg (15% system, 15% tools, 10% per observation slice beneath S_max − K_max, with K_max output reserve above), paired in Step 6 with mlsysim Scenarios.RepairContextBudget (128k window, 8k reserve, overflow on turn 21, 3.03M appended vs. 1.41M selected tokens over 30 turns).',
      steps,
      render(i, { stage, details }) {
        if (!canvas.isConnected) stage.append(canvas, liveStrip);
        if (details && !cards.isConnected) details.append(cards, readout);
        paint(i);
      },
      transition({ from, to, onFrame }) {
        if (from === 3 && to === 4) {
          mover.setAttribute('visibility', 'visible');
          mover.setAttribute('fill', '#D97706');
          onFrame((p) => {
            mover.setAttribute('x', (440 + (596 - 440) * p).toFixed(1));
            mover.setAttribute('y', (118 + (142 - 118) * p).toFixed(1));
          });
        } else if (from === 4 && to === 5) {
          mover.setAttribute('visibility', 'visible');
          mover.setAttribute('fill', '#7C3AED');
          onFrame((p) => {
            mover.setAttribute('x', (596 + (505 - 596) * p).toFixed(1));
            mover.setAttribute('y', (180 + (135 - 180) * p).toFixed(1));
          });
        }
      }
    });
  };
})();
