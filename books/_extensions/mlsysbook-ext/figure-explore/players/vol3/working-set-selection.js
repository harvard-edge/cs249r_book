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
      rx: 3,
      fill: '#7c3aed',
      'fill-opacity': '0.85',
      stroke: '#ffffff',
      'stroke-width': 1.5,
      visibility: 'hidden',
      'data-motion-object': 'true'
    });
    motionLayer.append(mover);

    // Schematic segment shares in context_working_set_dynamics.svg (200 px usable input y=100..300; 30 px K_max y=70..100):
    // S_system = 30 px (15%), S_tools = 30 px (15%). Each observation slice = 20 px (10%).
    // Panel A: turn t -> S_state 90 px (45%), S_obs 40 px (2 slices, 20%); turn t+1 -> S_state 60 px (30%), S_obs 80 px (4 slices, 40%); turn t+2 -> S_state 20 px (10%), S_obs 120 px (6 slices, 60%).
    // Panel B: turns t, t+1, t+2 all hold S_state 90 px (45%) + S_obs 40 px (2 slices, 20%), offloading 4 older slices to retained records (x=590..652).
    const STATES = [
      {
        boxes: [{ x: 96, y: 70, w: 472, h: 30, s: '#475569', f: 'rgba(100, 116, 139, 0.14)' }],
        badge: { x: 332, y: 54, text: 'Input ceiling S_max − K_max reserves K_max for output', s: '#475569', bg: '#f8fafc', fg: '#1e293b' },
        focus: 'M24,36h624v286h-624z',
        stateA: '45% (baseline)',
        stateB: '45% (baseline)',
        note: 'Partition invariant: S_system + S_tools + S_state + S_obs ≤ S_max − K_max.'
      },
      {
        boxes: [
          { x: 108, y: 108, w: 58, h: 194, s: '#007A87', f: 'rgba(0, 122, 135, 0.10)' },
          { x: 368, y: 108, w: 58, h: 194, s: '#1A7F5A', f: 'rgba(26, 127, 90, 0.10)' }
        ],
        badge: { x: 268, y: 54, text: 'Turn t: both policies hold 2 observation slices and 45% state', s: '#007A87', bg: '#e6f6f8', fg: '#005b66' },
        focus: 'M32,36h560v296h-560z',
        stateA: '45% (2 obs slices)',
        stateB: '45% (2 obs slices)',
        note: 'At turn t, 15% system + 15% tools + 45% state + 20% observations leaves 5% slack below S_max − K_max.'
      },
      {
        boxes: [{ x: 180, y: 98, w: 58, h: 204, s: '#b45309', f: 'rgba(217, 119, 6, 0.12)' }],
        badge: { x: 215, y: 54, text: 'Panel A · Turn t+1: 4 slices (40%) compress state to 30%', s: '#b45309', bg: '#fffbeb', fg: '#78350f' },
        focus: 'M36,36h308v298h-308z',
        stateA: '30% (4 obs slices)',
        stateB: '45% (2 inline + 2 offloaded)',
        note: 'Appending resends earlier raw tool logs on turn t+1, doubling S_obs and shrinking S_state.'
      },
      {
        boxes: [
          { x: 252, y: 98, w: 58, h: 204, s: '#A51C30', f: 'rgba(165, 28, 48, 0.12)' },
          { x: 252, y: 218, w: 58, h: 24, s: '#A51C30', f: 'rgba(165, 28, 48, 0.22)' }
        ],
        badge: { x: 225, y: 54, text: 'Panel A · Turn t+2: 6 slices (60%) crush state to 10%', s: '#A51C30', bg: '#fdf0f2', fg: '#8e1628' },
        focus: 'M36,36h314v302h-314z',
        stateA: '10% SQUEEZED (6 slices)',
        stateB: '45% protected',
        note: 'By turn t+2, appended observations consume 60% of the input budget and displace active constraints and code excerpts.'
      },
      {
        boxes: [
          { x: 368, y: 108, w: 190, h: 194, s: '#1A7F5A', f: 'rgba(26, 127, 90, 0.09)' },
          { x: 588, y: 102, w: 66, h: 96, s: '#6d28d9', f: 'rgba(109, 40, 217, 0.13)' }
        ],
        badge: { x: 495, y: 54, text: 'Panel B: cap at 2 inline slices · offload 4 older to retained records', s: '#1A7F5A', bg: '#eaf5f0', fg: '#164235' },
        focus: 'M346,36h316v302h-316z',
        stateA: '10% squeezed',
        stateB: '45% steady (4 off-wire)',
        note: 'Selection bounds inline S_obs at 20% across every turn by moving 4 older results outside the serialized request.'
      },
      {
        boxes: [
          { x: 500, y: 108, w: 58, h: 194, s: '#1A7F5A', f: 'rgba(26, 127, 90, 0.12)' },
          { x: 588, y: 102, w: 66, h: 96, s: '#6d28d9', f: 'rgba(109, 40, 217, 0.16)' }
        ],
        badge: { x: 495, y: 54, text: 'Retrieve by handle on demand · 2.15× lower 30-turn token bill', s: '#6d28d9', bg: '#f5f3ff', fg: '#4c1d95' },
        focus: 'M28,36h634v306h-634z',
        stateA: '3.03M 30-turn tokens (overflows)',
        stateB: '1.41M 30-turn tokens (2.15× lower)',
        note: 'Reference repair budget (Scenarios.RepairContextBudget): appending overflows after turn 20 (3.03M tokens vs. 1.41M selected).'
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
          'By turn t+2 in Panel A, 6 accumulated observation slices occupy 60% of the input budget and crush S_state to a 10% red sliver, crowding out constraints and code excerpts needed for the next step.'
      },
      {
        label: 'Offload 4 older results to retained records',
        description:
          'In Panel B (Select for the next step), the runtime caps inline observations at the 2 latest slices and moves 4 older outputs into external retained records, holding S_state steady at 45% across turns t, t+1, and t+2.'
      },
      {
        label: 'Retrieve external records on demand by handle',
        description:
          'Compact handles let later steps fetch specific retained records back into the working set only when needed, protecting task state and cutting 30-turn cumulative input spend by 2.15× (1.41M vs. 3.03M tokens in the chapter repair budget).'
      }
    ];

    const canvas = document.createElement('div');
    canvas.className = 'v3-ws-canvas';
    canvas.tabIndex = 0;
    canvas.setAttribute('aria-label', 'Context budget comparison between naive appending and working-set selection.');
    canvas.append(svg);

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
            rx: 5,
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
          rx: 5,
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
            'font-family': 'system-ui, -apple-system, sans-serif',
            'font-size': 10.5,
            'font-weight': 700,
            fill: s.badge.fg
          },
          s.badge.text
        )
      );

      focusGuard.setAttribute('d', s.focus);

      cards.innerHTML = `
        <div class="v3-ws-card ${index >= 3 ? 'is-squeezed' : ''}">
          <span>Panel A · Append Every Result (S_state)</span>
          <strong>${s.stateA}</strong>
        </div>
        <div class="v3-ws-card is-steady">
          <span>Panel B · Working-Set Selection (S_state)</span>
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
        'Compare naive appending from 2 to 6 observation slices against working-set selection that offloads 4 older results to protect task state.',
      scope:
        'Schematic request-bar shares from context_working_set_dynamics.svg (15% system, 15% tools, 10% per observation slice beneath S_max − K_max, with K_max output reserve above), paired in Step 6 with mlsysim Scenarios.RepairContextBudget (128k window, 8k reserve, overflow after turn 20, 3.03M appended vs. 1.41M selected tokens over 30 turns).',
      steps,
      render(i, { stage, details }) {
        if (!canvas.isConnected) stage.append(canvas);
        if (details && !cards.isConnected) details.append(cards, readout);
        paint(i);
      },
      transition({ from, to, onFrame }) {
        if (from === 3 && to === 4) {
          mover.setAttribute('visibility', 'visible');
          mover.setAttribute('fill', '#d97706');
          onFrame((p) => {
            mover.setAttribute('x', (440 + (596 - 440) * p).toFixed(1));
            mover.setAttribute('y', (118 + (142 - 118) * p).toFixed(1));
          });
        } else if (from === 4 && to === 5) {
          mover.setAttribute('visibility', 'visible');
          mover.setAttribute('fill', '#7c3aed');
          onFrame((p) => {
            mover.setAttribute('x', (596 + (505 - 596) * p).toFixed(1));
            mover.setAttribute('y', (180 + (135 - 180) * p).toFixed(1));
          });
        }
      }
    });
  };
})();
