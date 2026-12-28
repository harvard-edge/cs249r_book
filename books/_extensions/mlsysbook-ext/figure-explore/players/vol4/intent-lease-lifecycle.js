/* Original-artwork Explore mechanism: Vol IV Ch 10 Safety MCU Intent Lease Lifecycle. */
(() => {
  'use strict';
  window.MLSysFigureLessons = window.MLSysFigureLessons || {};
  window.MLSysFigureLessons['original-v4-intent-lease-lifecycle'] = async (root, context) => {
    if (!context.verifiedArtwork || !window.MLSysOriginalPlayer) {
      throw new Error('Verified original artwork and shared player required');
    }
    const svg = context.verifiedArtwork.cloneNode(true);
    const NS = 'http://www.w3.org/2000/svg';
    const vb = svg.viewBox.baseVal;
    const W = vb.width;
    const H = vb.height;
    if (!W || !H) throw new Error('Intent lease lifecycle SVG viewBox required');

    root.classList.add('mlsys-original-v4-intent-lease');
    if (!svg.getAttribute('font-family')) {
      svg.setAttribute('font-family', 'Helvetica Neue, Helvetica, Arial, sans-serif');
    }
    svg.setAttribute('role', 'img');
    svg.setAttribute(
      'aria-label',
      'Safety MCU intent-lease state machine showing Pending validation, armed Active and Renewed states, stale-renewal rejection self-loops, and Expired or Aborted transitions to validated fallback.'
    );

    const mk = (tag, attrs = {}, text = null) => {
      const el = document.createElementNS(NS, tag);
      for (const [k, v] of Object.entries(attrs)) el.setAttribute(k, String(v));
      if (text !== null) el.textContent = text;
      return el;
    };

    const defs = mk('defs');
    for (const [id, col] of [
      ['v4il-arr-grn', '#059669'],
      ['v4il-arr-red', '#DC2626'],
      ['v4il-arr-tea', '#007A87'],
      ['v4il-arr-gry', '#475569']
    ]) {
      const m = mk('marker', {
        id,
        viewBox: '0 0 10 10',
        refX: '8.5',
        refY: '5',
        markerUnits: 'userSpaceOnUse',
        markerWidth: '8.5',
        markerHeight: '8.5',
        orient: 'auto'
      });
      m.append(mk('path', { d: 'M0,1.5 L9,5 L0,8.5 z', fill: col }));
      defs.append(m);
    }

    const overlay = mk('g', { 'data-explore-overlay': 'true' });
    svg.append(defs, overlay);

    const focusGuard = mk('path', {
      d: 'M12,58h654v244h-654z',
      fill: 'none',
      stroke: 'none',
      'data-mlsys-focus': ''
    });
    const hiLayer = mk('g', { class: 'v4-il-hi' });
    const pillLayer = mk('g', { class: 'v4-il-pill' });
    const tokLayer = mk('g', { class: 'v4-il-tok' });
    overlay.append(focusGuard, hiLayer, pillLayer, tokLayer);

    const setFocus = (x, y, w, h) => {
      const fx = Math.max(10, x);
      const fy = Math.max(vb.y + 8, y);
      const fw = Math.min(W - 10 - fx, w);
      const fh = Math.min(vb.y + H - 8 - fy, h);
      focusGuard.setAttribute(
        'd',
        `M${fx.toFixed(1)},${fy.toFixed(1)}h${Math.max(40, fw).toFixed(1)}v${Math.max(40, fh).toFixed(1)}h-${Math.max(40, fw).toFixed(1)}z`
      );
    };

    // Declared Vol IV causal-boundary palette: pending/amber #D97706 (matching Pending box family), deterministic lease #059669, sensory/goal #007A87, revocation/fallback #DC2626, boundary #475569.
    const NODES = {
      Pending: { x: 20, y: 115, w: 100, h: 36, rx: 3, stroke: '#D97706', fill: 'rgba(217, 119, 6, 0.14)', pt: [113, 122] },
      Refused: { cx: 70, cy: 234, r: 15.5, isCircle: true, stroke: '#475569', fill: 'rgba(71, 85, 105, 0.14)', pt: [70, 234] },
      Active: { x: 180, y: 115, w: 100, h: 36, rx: 3, stroke: '#059669', fill: 'rgba(5, 150, 105, 0.14)', pt: [273, 122] },
      Renewed: { x: 340, y: 115, w: 100, h: 36, rx: 3, stroke: '#059669', fill: 'rgba(5, 150, 105, 0.14)', pt: [433, 122] },
      Complete: { x: 540, y: 115, w: 110, h: 36, rx: 3, stroke: '#007A87', fill: 'rgba(0, 122, 135, 0.14)', pt: [643, 122] },
      Expired: { x: 180, y: 240, w: 100, h: 36, rx: 3, stroke: '#DC2626', fill: 'rgba(220, 38, 38, 0.13)', pt: [273, 247] },
      Aborted: { x: 340, y: 240, w: 100, h: 36, rx: 3, stroke: '#DC2626', fill: 'rgba(220, 38, 38, 0.13)', pt: [433, 247] },
      Fallback: { x: 540, y: 240, w: 110, h: 36, rx: 0, stroke: '#DC2626', fill: 'rgba(220, 38, 38, 0.16)', pt: [643, 247] }
    };

    // Exact unrounded illustrative fast-loop timestamps (30.0 ms intervals) + mlsysim ConveyorMugIntentLeaseExpiry bounds:
    const TRACES = {
      staleExpiry: [
        { node: 'Pending', seqText: 'seq = 1', edge: null, arr: null, wp: null, tNow: 0.0, tEv: 0.0, tExp: null, rem: '—', focus: [12, 58, 654, 195], pill: 'Pending · 192 B check' },
        { node: 'Active', seqText: 'seq = 1', edge: 'M120,133 H175', arr: 'v4il-arr-grn', wp: [[113, 122], [150, 133], [273, 122]], tNow: 0.0, tEv: 0.0, tExp: 60.0, rem: '60.0 ms (evidence binds)', focus: [145, 58, 520, 145], pill: 'Active · exp = 60.0 ms' },
        { node: 'Renewed', seqText: 'seq = 2', edge: 'M280,133 H335', arr: 'v4il-arr-grn', wp: [[273, 122], [310, 133], [433, 122]], tNow: 30.0, tEv: 30.0, tExp: 90.0, rem: '60.0 ms', focus: [145, 58, 520, 145], pill: 'Renewed · exp = 90.0 ms' },
        { node: 'Renewed', seqText: 'held 2 · drop 3', edge: 'M375,151 V168 H405 V155', arr: 'v4il-arr-grn', wp: [[433, 122], [375, 168], [405, 168], [433, 122]], tNow: 60.0, tEv: 30.0, tExp: 90.0, rem: '30.0 ms left', focus: [145, 58, 520, 145], pill: 'Stale capture rejected · 30.0 ms left' },
        { node: 'Expired', seqText: 'seq = 2', edge: 'M230,190 V235', arr: 'v4il-arr-red', wp: [[433, 122], [230, 190], [230, 238], [273, 247]], tNow: 90.0, tEv: 30.0, tExp: 90.0, rem: '0.0 ms (expired)', focus: [145, 58, 520, 244], pill: 't = 90.0 ms → EXPIRED' },
        { node: 'Fallback', seqText: 'seq = 2', edge: 'M230,276 V294 H595 V280', arr: 'v4il-arr-red', wp: [[273, 247], [230, 294], [595, 294], [643, 247]], tNow: 112.0, tEv: 30.0, tExp: 90.0, rem: 'braking begins', focus: [165, 58, 500, 244], pill: 'Braking begins at 112.0 ms' }
      ],
      complete: [
        { node: 'Pending', seqText: 'seq = 1', edge: null, arr: null, wp: null, tNow: 0.0, tEv: 0.0, tExp: null, rem: '—', focus: [12, 58, 654, 195], pill: 'Pending · 192 B check' },
        { node: 'Active', seqText: 'seq = 1', edge: 'M120,133 H175', arr: 'v4il-arr-grn', wp: [[113, 122], [150, 133], [273, 122]], tNow: 0.0, tEv: 0.0, tExp: 100.0, rem: '100.0 ms (admin binds)', focus: [145, 58, 520, 145], pill: 'Tracked · 100.0 ms admin cap' },
        { node: 'Renewed', seqText: 'seq = 2', edge: 'M280,133 H335', arr: 'v4il-arr-grn', wp: [[273, 122], [310, 133], [433, 122]], tNow: 60.0, tEv: 60.0, tExp: 160.0, rem: '100.0 ms', focus: [145, 58, 520, 145], pill: 'seq = 2 · fresh capture 60.0 ms' },
        { node: 'Renewed', seqText: 'seq = 3', edge: 'M375,115 V96 H405 V111', arr: 'v4il-arr-grn', wp: [[433, 122], [375, 96], [405, 96], [433, 122]], tNow: 120.0, tEv: 120.0, tExp: 220.0, rem: '100.0 ms', focus: [145, 58, 520, 145], pill: 'seq = 3 · fresh capture 120.0 ms' },
        { node: 'Complete', seqText: 'seq = 3', edge: 'M450,133 H535', arr: 'v4il-arr-tea', wp: [[433, 122], [495, 133], [643, 122]], tNow: 165.0, tEv: 120.0, tExp: 220.0, rem: 'timer disarmed', focus: [325, 58, 340, 135], pill: 'Terminal predicates met' },
        { node: 'Complete', seqText: 'seq = 3', edge: null, arr: null, wp: [[643, 122], [643, 122]], tNow: 165.0, tEv: 120.0, tExp: 220.0, rem: 'timer disarmed', focus: [325, 58, 340, 135], pill: 'Goal complete · 55.0 ms spare' }
      ],
      abort: [
        { node: 'Pending', seqText: 'seq = 1', edge: null, arr: null, wp: null, tNow: 0.0, tEv: 0.0, tExp: null, rem: '—', focus: [12, 58, 654, 195], pill: 'Pending · 192 B check' },
        { node: 'Active', seqText: 'seq = 1', edge: 'M120,133 H175', arr: 'v4il-arr-grn', wp: [[113, 122], [150, 133], [273, 122]], tNow: 0.0, tEv: 0.0, tExp: 60.0, rem: '60.0 ms (evidence binds)', focus: [145, 58, 520, 145], pill: 'Active · exp = 60.0 ms' },
        { node: 'Renewed', seqText: 'seq = 2', edge: 'M280,133 H335', arr: 'v4il-arr-grn', wp: [[273, 122], [310, 133], [433, 122]], tNow: 30.0, tEv: 30.0, tExp: 90.0, rem: '60.0 ms', focus: [145, 58, 520, 145], pill: 'Renewed · exp = 90.0 ms' },
        { node: 'Aborted', seqText: 'seq = 2', edge: 'M390,190 V235', arr: 'v4il-arr-red', wp: [[433, 122], [390, 190], [390, 238], [433, 247]], tNow: 48.0, tEv: 30.0, tExp: 90.0, rem: 'revoked (42.0 ms left)', focus: [315, 58, 350, 240], pill: 'Contact limit → ABORTED' },
        { node: 'Fallback', seqText: 'seq = 2', edge: 'M440,258 H535', arr: 'v4il-arr-red', wp: [[433, 247], [490, 258], [643, 247]], tNow: 48.0, tEv: 30.0, tExp: 90.0, rem: 'fallback latched', focus: [325, 58, 340, 240], pill: 'Immediate validated fallback' },
        { node: 'Fallback', seqText: 'seq = 2', edge: null, arr: null, wp: [[643, 247], [643, 247]], tNow: 70.0, tEv: 30.0, tExp: 90.0, rem: 'braking begins', focus: [325, 58, 340, 240], pill: 'Braking begins at 70.0 ms' }
      ],
      refuse: [
        { node: 'Pending', seqText: 'seq = 1', edge: null, arr: null, wp: null, tNow: 0.0, tEv: 0.0, tExp: null, rem: '—', focus: [12, 58, 654, 195], pill: 'Pending · check 3D corner norm' },
        { node: 'Refused', seqText: 'seq = 1', edge: 'M70,151 V222', arr: 'v4il-arr-gry', wp: [[113, 122], [70, 151], [70, 234]], tNow: 0.0, tEv: 0.0, tExp: null, rem: 'no lease armed', focus: [12, 58, 654, 200], pill: 'Corner 4/3 > 1 → REFUSED' },
        { node: 'Refused', seqText: 'seq = 1', edge: null, arr: null, wp: [[70, 234], [70, 234]], tNow: 0.0, tEv: 0.0, tExp: null, rem: 'no lease armed', focus: [12, 58, 654, 200], pill: 'Zero authority granted' },
        { node: 'Refused', seqText: 'seq = 1', edge: null, arr: null, wp: [[70, 234], [70, 234]], tNow: 0.0, tEv: 0.0, tExp: null, rem: 'no lease armed', focus: [12, 58, 654, 200], pill: '60.0 ms timer never armed' },
        { node: 'Refused', seqText: 'seq = 1', edge: null, arr: null, wp: [[70, 234], [70, 234]], tNow: 0.0, tEv: 0.0, tExp: null, rem: 'no lease armed', focus: [12, 58, 654, 200], pill: 'Prior state preserved' },
        { node: 'Refused', seqText: 'seq = 1', edge: null, arr: null, wp: [[70, 234], [70, 234]], tNow: 0.0, tEv: 0.0, tExp: null, rem: 'no lease armed', focus: [12, 58, 654, 200], pill: 'Rejection code sent to host' }
      ]
    };

    const STEPS_BY_TRACE = {
      staleExpiry: [
        {
          label: 'Validate 192 B proposal in Pending',
          description:
            'An inbound 192 B proposal enters Pending; the safety MCU verifies CRC-32 integrity, parent belief digest, 3D ellipsoidal corner containment, and stopping clearance (184.4 mm stop inside 300.0 mm clearance gives a 115.6 ms stopping interval).'
        },
        {
          label: 'Admit Active and arm 60.0 ms timer',
          description:
            'Passing admission latches Active (seq = 1, sensor capture t_ev = 0.0 ms) and arms t_intent_exp = min(60.0 ms untracked evidence, 100.0 ms administrative cap, 115.6 ms stopping deadline) = 60.0 ms (idealized zero-additional-reserve bound; evidence staleness binds).'
        },
        {
          label: 'Renew deadline to 90.0 ms (seq = 2)',
          description:
            'At illustrative fast-loop arrival t = 30.0 ms, a renewal with higher sequence (seq = 2 > 1), a fresh camera capture (t_ev = 30.0 ms > 0.0 ms), and re-verified 300.0 mm clearance enters Renewed and extends t_intent_exp to 90.0 ms.'
        },
        {
          label: 'Reject stale renewal; keep 90.0 ms',
          description:
            'At t = 60.0 ms, the host sends seq = 3 reusing old capture t_ev = 30.0 ms; the lower self-loop on Renewed drops seq = 3 and leaves seq = 2 latched with t_intent_exp fixed at 90.0 ms (exact 30.0 ms remaining).'
        },
        {
          label: 'Expire on MCU at t = 90.0 ms',
          description:
            'When the MCU monotonic timer reaches t_intent_exp = 90.0 ms without a newer sensor capture, hardware interrupt revokes tracking authority into Expired without waiting for the application processor.'
        },
        {
          label: 'Begin fallback braking (22.0 ms onset)',
          description:
            'Expired routes to validated fallback: across the 22.0 ms post-revocation tick, bus, and brake-onset budget, physical deceleration begins at t = 112.0 ms (distinct from the initial 115.6 ms latest-revocation deadline).'
        }
      ],
      complete: [
        {
          label: 'Validate tracked 192 B proposal',
          description:
            'The 192 B proposal enters Pending under conveyor tracking (where tracked evidence validity widens from 60.0 ms untracked to 219.1 ms while 300.0 mm clearance still gives a 115.6 ms stopping interval).'
        },
        {
          label: 'Admit Active; 100.0 ms admin cap binds',
          description:
            'Evaluating min(219.1 ms tracked evidence, 100.0 ms administrative cap, 115.6 ms stopping deadline) selects t_intent_exp = 100.0 ms, so the administrative host-liveness cap binds instead of 60.0 ms.'
        },
        {
          label: 'Renew to 160.0 ms on fresh 60.0 ms frame',
          description:
            'At t = 60.0 ms, fast-loop renewal seq = 2 arrives with newer sensor capture t_ev = 60.0 ms and re-verified 300.0 mm clearance, moving to Renewed and re-arming t_intent_exp = 160.0 ms.'
        },
        {
          label: 'Re-arm to 220.0 ms on upper self-loop',
          description:
            'At t = 120.0 ms, renewal seq = 3 arrives with fresh capture t_ev = 120.0 ms and passing spatial checks, traversing the upper Renewed self-loop to advance t_intent_exp to 220.0 ms.'
        },
        {
          label: 'Meet terminal predicates at 165.0 ms',
          description:
            'At t = 165.0 ms, the measured pose and squeeze are within limits and the handle stays in the jaws under load. The MCU marks the goal complete and disarms the timer with 55.0 ms to spare.'
        },
        {
          label: 'Disarm lease timer cleanly on completion',
          description:
            'The timer is disarmed. The lease ended at goal completion, before either expiry or an abort could trigger fallback.'
        }
      ],
      abort: [
        {
          label: 'Validate 192 B proposal in Pending',
          description:
            'The 192 B proposal passes CRC-32, parent digest, ellipsoid corner, and 115.6 ms stopping-clearance checks in Pending.'
        },
        {
          label: 'Arm 60.0 ms untracked lease in Active',
          description:
            'Admission latches Active (seq = 1, t_ev = 0.0 ms) and arms t_intent_exp = min(60.0, 100.0, 115.6) = 60.0 ms alongside runtime force and evidence monitors.'
        },
        {
          label: 'Renew to 90.0 ms on fresh 30.0 ms frame',
          description:
            'At t = 30.0 ms, renewal seq = 2 with fresh capture t_ev = 30.0 ms re-arms t_intent_exp to 90.0 ms in Renewed.'
        },
        {
          label: 'Abort at 48.0 ms on contact-limit breach',
          description:
            'At t = 48.0 ms—with 42.0 ms still remaining before the 90.0 ms expiry—runtime force monitoring detects a contact-limit breach and transitions immediately to Aborted.'
        },
        {
          label: 'Route Aborted to validated fallback',
          description:
            'Just like Expired, Aborted converges immediately on the MCU-selected validated fallback rather than waiting for an upstream cancellation packet.'
        },
        {
          label: 'Begin fallback braking at 70.0 ms',
          description:
            'After the 22.0 ms post-revocation tick, bus, and brake-onset delay from the 48.0 ms abort, controlled fallback deceleration begins at t = 70.0 ms.'
        }
      ],
      refuse: [
        {
          label: 'Inspect 192 B proposal bounds in Pending',
          description:
            'A 192 B proposal arrives in Pending requesting 10 mm position-error bounds along all three axes inside 15 mm per-axis task tolerances (before any 60.0 ms lease is armed).'
        },
        {
          label: 'Refuse 3D corner norm (4/3 > 1)',
          description:
            'Although 10 mm ≤ 15 mm passes each axis individually, the worst-case 3D box corner sums squared ratios (10/15)² + (10/15)² + (10/15)² = 4/3 > 1, protruding outside the task ellipsoid even before controller tracking reserve.'
        },
        {
          label: 'Grant zero tracking authority',
          description:
            'Refusal exits along the dashed arrow to the terminal bullseye without latching target registers or writing advisory values to drive controllers.'
        },
        {
          label: 'Leave 60.0 ms hardware timer disarmed',
          description:
            'Because the proposal never entered Active, no 60.0 ms or 100.0 ms lease countdown is armed for the rejected frame.'
        },
        {
          label: 'Preserve existing MCU safety state',
          description:
            'Rejecting an invalid candidate in Pending leaves any previously held state or stationary hold undisturbed on the safety MCU.'
        },
        {
          label: 'Return diagnostic rejection to host',
          description:
            'The MCU reports deterministic spatial-containment rejection back across the board link so the upstream planner must shrink perceptual uncertainty before proposing again.'
        }
      ]
    };

    const steps = STEPS_BY_TRACE.staleExpiry.map((s) => ({ ...s }));
    let traceKey = 'staleExpiry';
    let currentStep = 0;
    let player = null;

    function syncSteps() {
      const src = STEPS_BY_TRACE[traceKey];
      for (let i = 0; i < steps.length; i += 1) {
        steps[i].label = src[i].label;
        steps[i].description = src[i].description;
      }
      const opts = root.querySelectorAll('.mlsys-original-sequence select option');
      opts.forEach((opt, idx) => {
        if (steps[idx]) opt.textContent = `${idx + 1} / ${steps.length} · ${steps[idx].label}`;
      });
    }

    const viewControls = (() => {
      const wrap = document.createElement('label');
      wrap.className = 'v4-il-ctrl';
      wrap.textContent = 'MCU lease trace ';
      const sel = document.createElement('select');
      sel.setAttribute('aria-label', 'MCU lease trace');
      sel.append(
        new Option('Stale → Expired at 90 ms', 'staleExpiry'),
        new Option('Fresh → Complete (100 ms)', 'complete'),
        new Option('Contact limit → Aborted', 'abort'),
        new Option('Corner 4/3 > 1 → Refused', 'refuse')
      );
      sel.addEventListener('change', () => {
        traceKey = sel.value;
        syncSteps();
        if (player) player.go(currentStep);
        else paint(currentStep);
      });
      wrap.append(sel);
      return wrap;
    })();

    const tok = mk('circle', {
      r: 5.5,
      fill: '#1A4D3E',
      stroke: '#ffffff',
      'stroke-width': 1.8,
      'data-motion-object': 'true'
    });
    tokLayer.append(tok);

    const canvas = document.createElement('div');
    canvas.className = 'v4-il-canvas';
    canvas.tabIndex = 0;
    canvas.setAttribute('aria-label', 'Safety MCU intent-lease state machine with monotonic countdown ledger.');
    canvas.append(svg);

    const liveStrip = document.createElement('div');
    liveStrip.className = 'v4-il-strip';
    const cards = document.createElement('div');
    cards.className = 'v4-il-cards';
    const readout = document.createElement('p');
    readout.className = 'v4-il-readout';

    function interpPolyline(pts, p) {
      if (!pts || pts.length < 2) return pts ? pts[0] : [113, 122];
      const segs = [];
      let total = 0;
      for (let i = 1; i < pts.length; i += 1) {
        const len = Math.hypot(pts[i][0] - pts[i - 1][0], pts[i][1] - pts[i - 1][1]);
        segs.push(len);
        total += len;
      }
      if (total < 1e-6) return pts[pts.length - 1];
      let target = p * total;
      for (let i = 0; i < segs.length; i += 1) {
        if (target <= segs[i] || i === segs.length - 1) {
          const t = segs[i] > 1e-6 ? target / segs[i] : 1;
          return [
            pts[i][0] + (pts[i + 1][0] - pts[i][0]) * t,
            pts[i][1] + (pts[i + 1][1] - pts[i][1]) * t
          ];
        }
        target -= segs[i];
      }
      return pts[pts.length - 1];
    }

    function paint(index) {
      currentStep = index;
      const d = TRACES[traceKey][index];
      const nd = NODES[d.node];

      hiLayer.replaceChildren();
      pillLayer.replaceChildren();

      if (nd.isCircle) {
        hiLayer.append(
          mk('circle', {
            cx: nd.cx,
            cy: nd.cy,
            r: nd.r,
            fill: nd.fill,
            stroke: nd.stroke,
            'stroke-width': 2.5
          })
        );
      } else {
        hiLayer.append(
          mk('rect', {
            x: nd.x - 2.5,
            y: nd.y - 2.5,
            width: nd.w + 5,
            height: nd.h + 5,
            rx: nd.rx,
            fill: nd.fill,
            stroke: nd.stroke,
            'stroke-width': 2.5
          })
        );
      }

      if (d.edge) {
        const attrs = {
          d: d.edge,
          fill: 'none',
          stroke: nd.stroke,
          'stroke-width': 2.5
        };
        if (d.arr) attrs['marker-end'] = `url(#${d.arr})`;
        hiLayer.append(mk('path', attrs));
      }

      pillLayer.append(
        mk('rect', {
          x: '460',
          y: '61',
          width: '204',
          height: '24',
          rx: '3',
          fill: '#ffffff',
          stroke: nd.stroke,
          'stroke-width': '1.6'
        }),
        mk(
          'text',
          { x: '562', y: '77', 'text-anchor': 'middle', 'font-size': '9.3', 'font-weight': '700', fill: nd.stroke },
          d.pill
        )
      );

      tok.setAttribute('cx', String(nd.pt[0]));
      tok.setAttribute('cy', String(nd.pt[1]));
      tok.setAttribute('fill', nd.stroke);
      setFocus(...d.focus);

      liveStrip.innerHTML = `
        <span>State <strong>${d.node}</strong> (${d.seqText})</span>
        <span>Clock <strong>t = ${d.tNow.toFixed(1)} ms</strong> · t_ev = ${d.tEv.toFixed(1)} ms</span>
        <span><strong>${d.tExp !== null ? `t_exp = ${d.tExp.toFixed(1)} ms` : 'Disarmed'}</strong> (${d.rem})</span>
      `;

      cards.innerHTML = `
        <div class="v4-il-card">
          <span>MCU Lifecycle State</span>
          <strong>${d.node} (${d.seqText})</strong>
        </div>
        <div class="v4-il-card">
          <span>Monotonic Clock & Evidence Epoch</span>
          <strong>t = ${d.tNow.toFixed(1)} ms · t_ev = ${d.tEv.toFixed(1)} ms</strong>
        </div>
        <div class="v4-il-card">
          <span>Expiry Deadline & Status</span>
          <strong>${d.tExp !== null ? `t_exp = ${d.tExp.toFixed(1)} ms` : 'Not armed'} · ${d.rem}</strong>
        </div>
      `;

      readout.textContent =
        traceKey === 'refuse'
          ? 'Ellipsoidal corner check: (10/15)² + (10/15)² + (10/15)² = 4/3 > 1 rejects a 3D box whose corner protrudes outside task tolerance before motion.'
          : traceKey === 'abort' && index >= 3
            ? 'A contact limit or loss of evidence can end a lease early. Here the contact limit triggers fallback with 42.0 ms left. Braking begins 22.0 ms later.'
            : traceKey === 'complete'
              ? 'Tracked horizon (219.1 ms) exceeds stopping interval (115.6 ms) and 100.0 ms administrative cap, so the 100.0 ms host-liveness cap binds.'
              : 'Renewal invariant: timer resets only when sequence_id increases AND t_evidence advances on a fresh admitted belief record.';

      root.dataset.step = String(index);
      root.dataset.trace = traceKey;
      root.dataset.leaseState = d.node;
    }

    player = window.MLSysOriginalPlayer.create({
      root,
      outer: context.outer,
      layout: 'compact',
      title: 'Why does a stale renewal keep the MCU lease timer counting down into autonomous fallback?',
      intro:
        'Follow a 192 B intent proposal as fresh captures renew a 60.0 ms lease and stale renewals leave the deadline unchanged.',
      scope:
        'Deterministic safety-MCU lease trace over fig10_intent_lease_lifecycle.svg anchored to mlsysim Scenarios.ConveyorMugIntentLeaseExpiry, Scenarios.ConveyorMugIntentCadence, and IntentWireFrame (192 B fixed-schema proposal, v_tcp = 1.0 m/s, a_arm = 3.08 m/s², 184.4 mm stop inside 300.0 mm clearance, 60.0 ms untracked versus 219.1 ms tracked evidence horizon, 100.0 ms administrative cap, 115.6 ms stopping deadline, and 22.0 ms post-revocation stop onset; idealized zero-reserve illustrative fast-loop arrival timestamps).',
      viewControls,
      steps,
      render(i, { stage, details }) {
        if (!canvas.isConnected) stage.append(canvas, liveStrip);
        if (details && !cards.isConnected) details.append(cards, readout);
        paint(i);
      },
      transition({ from, to, onFrame }) {
        if (Math.abs(to - from) !== 1) return;
        const forward = to > from;
        const stepObj = TRACES[traceKey][forward ? to : from];
        const wp = stepObj.wp
          ? forward
            ? stepObj.wp
            : [...stepObj.wp].reverse()
          : [NODES[TRACES[traceKey][from].node].pt, NODES[TRACES[traceKey][to].node].pt];
        onFrame((p) => {
          const pt = interpPolyline(wp, p);
          tok.setAttribute('cx', pt[0].toFixed(1));
          tok.setAttribute('cy', pt[1].toFixed(1));
        });
      }
    });
    return player;
  };
})();
