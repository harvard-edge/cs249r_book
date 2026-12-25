/* Original-artwork Explore mechanism: Vol IV Ch 12 Kinetic Barrier and CBF-QP Torque Projection. */
(() => {
  'use strict';
  window.MLSysFigureLessons = window.MLSysFigureLessons || {};
  window.MLSysFigureLessons['original-v4-12-cbf-safety-filter'] = async (root, context) => {
    if (!context.verifiedArtwork || !window.MLSysOriginalPlayer) {
      throw new Error('Verified original artwork and shared player required');
    }
    const svg = context.verifiedArtwork.cloneNode(true);
    const NS = 'http://www.w3.org/2000/svg';
    const vb = svg.viewBox.baseVal;
    const W = vb.width;
    const H = vb.height;
    if (!W || !H) throw new Error('Original CBF safety filter SVG viewBox required');

    root.classList.add('mlsys-original-v4-12-cbf-safety-filter');
    if (!svg.getAttribute('font-family')) {
      svg.setAttribute('font-family', 'Helvetica Neue, Helvetica, Arial, sans-serif');
    }
    svg.setAttribute('role', 'img');
    svg.setAttribute(
      'aria-label',
      'Why does per-joint torque clamping still violate a coupled kinetic barrier while CBF-QP restores viability?'
    );

    const overlay = document.createElementNS(NS, 'g');
    overlay.setAttribute('data-explore-overlay', 'true');
    svg.append(overlay);

    const mk = (tag, attrs = {}, text = null) => {
      const el = document.createElementNS(NS, tag);
      for (const [k, v] of Object.entries(attrs)) el.setAttribute(k, String(v));
      if (text !== null) el.textContent = text;
      return el;
    };

    const focusGuard = mk('path', {
      d: `M24,20h${(W - 48).toFixed(1)}v${(H - 36).toFixed(1)}h-${(W - 48).toFixed(1)}z`,
      fill: 'none',
      stroke: 'none',
      'data-mlsys-focus': ''
    });
    const highlightLayer = mk('g', { class: 'v4-cbf-highlights' });
    const tokenLayer = mk('g', { class: 'v4-cbf-tokens' });
    const badgeLayer = mk('g', { class: 'v4-cbf-badges' });
    overlay.append(focusGuard, highlightLayer, tokenLayer, badgeLayer);

    // Declared Vol IV causal-boundary palette (volumes/vol4/palette.md):
    // sensory/telemetry #007A87/#F0FDFA/#0F766E, deterministic safe #059669/#DCFCE7/#047857,
    // safety veto/hazard #DC2626/#FEE2E2/#991B1B, warning #D97706/#FEF3C7/#B45309.
    const PT = {
      stateX: [105.4, 107.9],
      fNom: [161.6, 171.1],
      fStar: [94.0, 171.1],
      uNom: [560.89, 64.24],
      uClip: [560.89, 106.19],
      uStar: [493.76, 198.5]
    };

    const stateDot = mk('circle', {
      cx: PT.stateX[0],
      cy: PT.stateX[1],
      r: 5.5,
      fill: '#007A87',
      stroke: '#ffffff',
      'stroke-width': 2,
      'data-motion-object': 'true'
    });
    const ctrlDot = mk('circle', {
      cx: PT.uNom[0],
      cy: PT.uNom[1],
      r: 6.2,
      fill: '#DC2626',
      stroke: '#ffffff',
      'stroke-width': 2.1,
      'data-motion-object': 'true'
    });
    tokenLayer.append(stateDot, ctrlDot);

    const steps = [
      {
        label: 'Contract ∂C inward by inset margin δ',
        description:
          'In Panel (a), raw clearance d has relative degree 2 for torque, so the kinetic stopping boundary ∂C shifts inward by inset margin δ (dashed blue curve) to absorb sensing, hold, and tracking errors.'
      },
      {
        label: 'Flag unsafe nominal proposal u_nom (10.0 > 5.0 N·m)',
        description:
          'At state x, nominal command u_nom drives f(x, u_nom) across the dashed viable boundary; in the chapter worked example (Scenarios.TwoJointTorqueProjection), u_nom = [3.5, 3.0] N·m gives aᵀu_nom = 10.0 N·m, breaching the 5.0 N·m barrier by 5.0 N·m.'
      },
      {
        label: 'Test per-axis clamp u_clip (7.0 > 5.0 N·m, still unsafe)',
        description:
          'Clamping each joint independently drops the command onto the actuator-box corner u_clip, which still violates the coupled half-space (worked example: u_clip = [2.0, 3.0] N·m yields aᵀu_clip = 7.0 > 5.0 N·m and skews wrench direction by 15.7°).'
      },
      {
        label: 'Project orthogonally onto u* via CBF-QP (5.0 N·m)',
        description:
          'Solving the quadratic program min ½‖u − u_nom‖² subject to U and a_cbfᵀu ≤ b_cbf projects orthogonally onto the safe half-space at u* (worked example: u* = [1.5, 2.0] N·m, λ* = 1.0, aᵀu* = 5.0 N·m, ‖Δu‖ = 2.24 N·m).'
      },
      {
        label: 'Redirect state velocity f(x, u*) inside Viable Set C',
        description:
          'In Panel (a), dispatching u* within the verified permission-tick WCET bends the state-velocity vector from f(x, u_nom) to f(x, u*), keeping the motion inside the contracted viable boundary.'
      },
      {
        label: 'Stream intervention Δu back to the upstream planner',
        description:
          'Because Δu = u* − u_nom (worked example: [-2.0, -1.0] N·m) rotates the net Cartesian wrench, the permission-path enforcer streams Δu back to the application processor so the planner re-plans instead of chattering against the barrier.'
      }
    ];

    const canvas = document.createElement('div');
    canvas.className = 'v4-cbf-canvas';
    canvas.tabIndex = 0;
    canvas.setAttribute('aria-label', 'State-space kinetic barrier and torque-space CBF-QP projection.');
    canvas.append(svg);

    const liveStrip = document.createElement('div');
    liveStrip.className = 'v4-cbf-strip';
    const metrics = document.createElement('div');
    metrics.className = 'v4-cbf-metrics';
    const readout = document.createElement('p');
    readout.className = 'v4-cbf-readout';

    function addPill(x, y, text, stroke, bg, fg) {
      const w = Math.max(108, text.length * 5.2 + 14);
      const bx = Math.max(12, Math.min(W - w - 12, x - w / 2));
      badgeLayer.append(
        mk('rect', {
          x: bx.toFixed(1),
          y: (y - 9.5).toFixed(1),
          width: w.toFixed(1),
          height: 19,
          rx: 3,
          fill: bg,
          stroke,
          'stroke-width': 1.5
        }),
        mk(
          'text',
          {
            x: (bx + w / 2).toFixed(1),
            y: (y + 3.2).toFixed(1),
            'text-anchor': 'middle',
            'font-size': 9.6,
            'font-weight': 700,
            fill: fg
          },
          text
        )
      );
    }

    function paint(index) {
      highlightLayer.replaceChildren();
      badgeLayer.replaceChildren();

      if (index === 0) {
        highlightLayer.append(
          mk('rect', {
            x: 156,
            y: 111,
            width: 44,
            height: 48,
            rx: 4,
            fill: 'rgba(0, 122, 135, 0.14)',
            stroke: '#007A87',
            'stroke-width': 2.2
          })
        );
        stateDot.setAttribute('cx', String(PT.stateX[0]));
        stateDot.setAttribute('cy', String(PT.stateX[1]));
        stateDot.setAttribute('fill', '#007A87');
        ctrlDot.setAttribute('visibility', 'hidden');
        addPill(102, 54, 'Inset margin δ contracts ∂C', '#007A87', '#F0FDFA', '#0F766E');
        focusGuard.setAttribute('d', 'M22,20h282v284h-282z');
      } else if (index === 1) {
        stateDot.setAttribute('cx', String(PT.fNom[0]));
        stateDot.setAttribute('cy', String(PT.fNom[1]));
        stateDot.setAttribute('fill', '#DC2626');
        ctrlDot.setAttribute('visibility', 'visible');
        ctrlDot.setAttribute('cx', String(PT.uNom[0]));
        ctrlDot.setAttribute('cy', String(PT.uNom[1]));
        ctrlDot.setAttribute('fill', '#DC2626');
        highlightLayer.append(
          mk('circle', { cx: PT.uNom[0], cy: PT.uNom[1], r: 14, fill: 'rgba(220, 38, 38, 0.15)', stroke: '#DC2626', 'stroke-width': 2.2 })
        );
        addPill(466, 58, 'aᵀu_nom = 10.0 > 5.0', '#DC2626', '#FEE2E2', '#991B1B');
        focusGuard.setAttribute('d', 'M24,20h646v286h-646z');
      } else if (index === 2) {
        stateDot.setAttribute('cx', String(PT.fNom[0]));
        stateDot.setAttribute('cy', String(PT.fNom[1]));
        stateDot.setAttribute('fill', '#D97706');
        ctrlDot.setAttribute('visibility', 'visible');
        ctrlDot.setAttribute('cx', String(PT.uClip[0]));
        ctrlDot.setAttribute('cy', String(PT.uClip[1]));
        ctrlDot.setAttribute('fill', '#D97706');
        highlightLayer.append(
          mk('circle', { cx: PT.uClip[0], cy: PT.uClip[1], r: 14, fill: 'rgba(217, 119, 6, 0.16)', stroke: '#D97706', 'stroke-width': 2.3 })
        );
        addPill(466, 58, 'aᵀu_clip = 7.0 > 5.0 (unsafe)', '#D97706', '#FEF3C7', '#B45309');
        focusGuard.setAttribute('d', 'M356,20h318v286h-318z');
      } else if (index === 3) {
        stateDot.setAttribute('cx', String(PT.fStar[0]));
        stateDot.setAttribute('cy', String(PT.fStar[1]));
        stateDot.setAttribute('fill', '#059669');
        ctrlDot.setAttribute('visibility', 'visible');
        ctrlDot.setAttribute('cx', String(PT.uStar[0]));
        ctrlDot.setAttribute('cy', String(PT.uStar[1]));
        ctrlDot.setAttribute('fill', '#059669');
        highlightLayer.append(
          mk('circle', { cx: PT.uStar[0], cy: PT.uStar[1], r: 14, fill: 'rgba(5, 150, 105, 0.16)', stroke: '#059669', 'stroke-width': 2.4 })
        );
        addPill(466, 58, 'CBF-QP: aᵀu* = 5.0 ≤ 5.0', '#059669', '#DCFCE7', '#047857');
        focusGuard.setAttribute('d', 'M356,20h318v286h-318z');
      } else if (index === 4) {
        stateDot.setAttribute('cx', String(PT.fStar[0]));
        stateDot.setAttribute('cy', String(PT.fStar[1]));
        stateDot.setAttribute('fill', '#059669');
        ctrlDot.setAttribute('visibility', 'visible');
        ctrlDot.setAttribute('cx', String(PT.uStar[0]));
        ctrlDot.setAttribute('cy', String(PT.uStar[1]));
        ctrlDot.setAttribute('fill', '#059669');
        highlightLayer.append(
          mk('circle', { cx: PT.fStar[0], cy: PT.fStar[1], r: 14, fill: 'rgba(5, 150, 105, 0.16)', stroke: '#059669', 'stroke-width': 2.4 })
        );
        addPill(106, 54, 'f(x, u*) stays in Viable Set C', '#059669', '#DCFCE7', '#047857');
        focusGuard.setAttribute('d', 'M22,20h648v286h-648z');
      } else {
        stateDot.setAttribute('cx', String(PT.fStar[0]));
        stateDot.setAttribute('cy', String(PT.fStar[1]));
        stateDot.setAttribute('fill', '#059669');
        ctrlDot.setAttribute('visibility', 'visible');
        ctrlDot.setAttribute('cx', String(PT.uStar[0]));
        ctrlDot.setAttribute('cy', String(PT.uStar[1]));
        ctrlDot.setAttribute('fill', '#007A87');
        highlightLayer.append(
          mk('line', {
            x1: PT.uNom[0],
            y1: PT.uNom[1],
            x2: PT.uStar[0],
            y2: PT.uStar[1],
            stroke: '#007A87',
            'stroke-width': 3.2,
            'stroke-dasharray': '6 4'
          })
        );
        addPill(466, 58, 'Stream Δu = u* − u_nom', '#007A87', '#F0FDFA', '#0F766E');
        focusGuard.setAttribute('d', 'M24,20h646v286h-646z');
      }

      const cmdMap = [
        ['Inset boundary', '∂C contracted by δ', 'Pending evaluation'],
        ['u_nom = [3.5, 3.0] N·m', 'aᵀu = 10.0 > 5.0 N·m', 'UNSAFE (+5.0 breach)'],
        ['u_clip = [2.0, 3.0] N·m', 'aᵀu = 7.0 > 5.0 N·m', 'UNSAFE (+2.0 breach, +15.7° skew)'],
        ['u* = [1.5, 2.0] N·m', 'aᵀu = 5.0 ≤ 5.0 N·m', 'CERTIFIED (‖Δu‖ = 2.24 N·m)'],
        ['u* = [1.5, 2.0] N·m', 'f(x, u*) ∈ Viable Set C', 'CERTIFIED (if QP ≤ WCET)'],
        ['Δu = [-2.0, -1.0] N·m', 'Planner telemetry active', 'CERTIFIED + RE-PLAN']
      ][index];

      const safe = index >= 3;
      const warn = index === 1 || index === 2;

      liveStrip.innerHTML = `
        <span>Command <strong>${cmdMap[0]}</strong></span>
        <span>Barrier <strong>${cmdMap[1]}</strong></span>
        <span class="${safe ? 'is-safe' : warn ? 'is-unsafe' : ''}">Verdict <strong>${safe ? 'CERTIFIED' : warn ? 'UNSAFE' : 'Setup'}</strong></span>
      `;

      metrics.innerHTML = `
        <div class="v4-cbf-card">
          <span>Worked-Example Command</span>
          <strong>${cmdMap[0]}</strong>
        </div>
        <div class="v4-cbf-card">
          <span>Coupled Half-Space (2u₁ + u₂ ≤ 5.0)</span>
          <strong>${cmdMap[1]}</strong>
        </div>
        <div class="v4-cbf-card ${safe ? 'is-safe' : warn ? 'is-unsafe' : ''}">
          <span>Permission-Path Verdict</span>
          <strong>${cmdMap[2]}</strong>
        </div>
      `;

      readout.textContent =
        'Panel (b) geometry is schematic; worked numbers come from mlsysim Scenarios.TwoJointTorqueProjection (a = [2, 1]ᵀ, b = 5.0 N·m). Conditional viability holds only when the QP is feasible and completes inside the verified cycle.';
      root.dataset.step = String(index);
      root.dataset.verdict = safe ? 'certified' : warn ? 'unsafe' : 'setup';
    }

    return window.MLSysOriginalPlayer.create({
      root,
      outer: context.outer,
      layout: 'compact',
      title: 'Why does per-joint torque clamping still violate a coupled kinetic barrier while CBF-QP restores viability?',
      intro:
        'Trace an unsafe torque proposal from 10.0 N·m past a still-unsafe 7.0 N·m per-axis clamp to the 5.0 N·m orthogonal barrier projection.',
      scope:
        'Schematic state-space kinetic barrier and first-quadrant torque plane from fig12_cbf_safety_filter.svg, paired with the chapter abstract arithmetic example mlsysim Scenarios.TwoJointTorqueProjection (u_nom = [3.5, 3.0] N·m, a = [2.0, 1.0]ᵀ, b = 5.0 N·m, per-axis clamp u_clip = [2.0, 3.0] N·m, QP projection u* = [1.5, 2.0] N·m, ‖Δu‖ = 2.236 N·m). Safety guarantees remain conditional on model margin δ, feasibility, and verified permission-tick WCET.',
      steps,
      render(i, { stage, details }) {
        if (!canvas.isConnected) stage.append(canvas, liveStrip);
        if (details && !metrics.isConnected) details.append(metrics, readout);
        paint(i);
      },
      transition({ from, to, onFrame }) {
        if (from === 1 && to === 2) {
          onFrame((p) => {
            ctrlDot.setAttribute('cx', (PT.uNom[0] + (PT.uClip[0] - PT.uNom[0]) * p).toFixed(1));
            ctrlDot.setAttribute('cy', (PT.uNom[1] + (PT.uClip[1] - PT.uNom[1]) * p).toFixed(1));
          });
        } else if (from === 2 && to === 3) {
          onFrame((p) => {
            ctrlDot.setAttribute('cx', (PT.uNom[0] + (PT.uStar[0] - PT.uNom[0]) * p).toFixed(1));
            ctrlDot.setAttribute('cy', (PT.uNom[1] + (PT.uStar[1] - PT.uNom[1]) * p).toFixed(1));
          });
        } else if (from === 3 && to === 4) {
          onFrame((p) => {
            stateDot.setAttribute('cx', (PT.stateX[0] + (PT.fStar[0] - PT.stateX[0]) * p).toFixed(1));
            stateDot.setAttribute('cy', (PT.stateX[1] + (PT.fStar[1] - PT.stateX[1]) * p).toFixed(1));
          });
        }
      }
    });
  };
})();
