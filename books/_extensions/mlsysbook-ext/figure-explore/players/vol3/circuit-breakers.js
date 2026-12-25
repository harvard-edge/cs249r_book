/* Original-artwork Explore mechanism: Vol III Ch 12 Scoped Tool Circuit Breakers. */
(() => {
  'use strict';
  window.MLSysFigureLessons = window.MLSysFigureLessons || {};
  window.MLSysFigureLessons['original-v3-circuit-breakers'] = async (root, context) => {
    if (!context.verifiedArtwork || !window.MLSysOriginalPlayer) {
      throw new Error('Verified original artwork and shared player required');
    }
    const svg = context.verifiedArtwork.cloneNode(true);
    const NS = 'http://www.w3.org/2000/svg';
    const vb = svg.viewBox.baseVal;
    const W = vb.width;
    const H = vb.height;
    if (!W || !H) throw new Error('Circuit breakers SVG viewBox required');

    root.classList.add('mlsys-original-v3-circuit-breakers');
    if (!svg.getAttribute('font-family')) {
      svg.setAttribute('font-family', 'Helvetica Neue, Helvetica, Arial, sans-serif');
    }
    svg.setAttribute('role', 'img');
    svg.setAttribute(
      'aria-label',
      'Scoped circuit-breaker state machine showing CLOSED, OPEN, and HALF_OPEN transitions, generation fencing at the operation table, and exponential cooldown bars.'
    );

    const mk = (tag, attrs = {}, text = null) => {
      const el = document.createElementNS(NS, tag);
      for (const [k, v] of Object.entries(attrs)) el.setAttribute(k, String(v));
      if (text !== null) el.textContent = text;
      return el;
    };

    // Add directional arrowheads for overlay highlight paths so SVG arrows remain crisp:
    const defs = mk('defs');
    for (const [id, col] of [
      ['v3cb-arr-red', '#dc2626'],
      ['v3cb-arr-amb', '#d97706'],
      ['v3cb-arr-grn', '#16a34a'],
      ['v3cb-arr-pur', '#7c3aed']
    ]) {
      const m = mk('marker', {
        id,
        viewBox: '0 0 10 10',
        refX: '8.5',
        refY: '5',
        markerUnits: 'userSpaceOnUse',
        markerWidth: '9',
        markerHeight: '9',
        orient: 'auto'
      });
      m.append(mk('path', { d: 'M0,1.5 L9,5 L0,8.5 z', fill: col }));
      defs.append(m);
    }

    const overlay = mk('g', { 'data-explore-overlay': 'true' });
    svg.append(defs, overlay);

    const focusGuard = mk('path', {
      d: 'M18,18h724v416h-724z',
      fill: 'none',
      stroke: 'none',
      'data-mlsys-focus': ''
    });
    const hiLayer = mk('g', { class: 'v3-cb-hi' });
    const barLayer = mk('g', { class: 'v3-cb-bars' });
    const pillLayer = mk('g', { class: 'v3-cb-pill' });
    const tokLayer = mk('g', { class: 'v3-cb-tok' });
    overlay.append(focusGuard, hiLayer, barLayer, pillLayer, tokLayer);

    const setFocus = (x, y, w, h) => {
      const fx = Math.max(12, x);
      const fy = Math.max(12, y);
      const fw = Math.min(W - 12 - fx, w);
      const fh = Math.min(H - 12 - fy, h);
      focusGuard.setAttribute(
        'd',
        `M${fx.toFixed(1)},${fy.toFixed(1)}h${Math.max(40, fw).toFixed(1)}v${Math.max(40, fh).toFixed(1)}h-${Math.max(40, fw).toFixed(1)}z`
      );
    };

    const STATES = {
      CLOSED: { x: 50, y: 62, w: 180, h: 60, stroke: '#16a34a', fill: 'rgba(22, 163, 74, 0.14)', pt: [222, 70] },
      OPEN: { x: 530, y: 62, w: 180, h: 60, stroke: '#dc2626', fill: 'rgba(220, 38, 38, 0.14)', pt: [702, 70] },
      HALF_OPEN: { x: 290, y: 206, w: 180, h: 60, stroke: '#d97706', fill: 'rgba(217, 119, 6, 0.15)', pt: [462, 214] },
      LATE: { x: 40, y: 362, w: 160, h: 50, stroke: '#64748b', fill: 'rgba(100, 116, 139, 0.12)', pt: [192, 370] },
      OPTABLE: { x: 240, y: 362, w: 160, h: 50, stroke: '#7c3aed', fill: 'rgba(124, 58, 237, 0.14)', pt: [392, 370] }
    };

    // Drawn SVG bar widths: 20, 40, 80, 140, 140 px -> 5 s (initial wait), then failed probes: 10 s, 20 s, 35 s cap, 35 s cap.
    const BACKOFF_BARS = [
      { y: 370, w: 20, sec: 5 },
      { y: 382, w: 40, sec: 10 },
      { y: 394, w: 80, sec: 20 },
      { y: 406, w: 140, sec: 35 },
      { y: 418, w: 140, sec: 35 }
    ];

    // Chapter generation rule (12_failure_recovery.qmd): breaker_generation increments at HALF_OPEN trial admission AND on probe failure/timeout.
    const TRACES = {
      fenced: [
        { state: 'CLOSED', extra: [], edge: null, arr: null, dash: null, W: 8, fails: 2, gen: 0, cool: 5, barIdx: -1, probeFailed: false, focus: [20, 22, 490, 155], pill: 'CLOSED · |W|=8 < n_min=10' },
        { state: 'OPEN', extra: [], edge: 'M230,92 H524', arr: 'v3cb-arr-red', dash: null, W: 12, fails: 7, gen: 0, cool: 5, barIdx: 0, probeFailed: false, focus: [36, 40, 690, 350], pill: 'TRIP → OPEN · r = 7/12 (58.3%)' },
        { state: 'HALF_OPEN', extra: [], edge: 'M580,122 V221 H476', arr: 'v3cb-arr-amb', dash: null, W: 12, fails: 7, gen: 1, cool: 5, barIdx: 0, probeFailed: false, focus: [148, 50, 572, 240], pill: 'HALF_OPEN · probe gen = 1' },
        { state: 'OPEN', extra: [], edge: 'M470,251 H660 V128', arr: 'v3cb-arr-red', dash: null, W: 12, fails: 8, gen: 2, cool: 10, barIdx: 1, probeFailed: true, focus: [148, 50, 582, 385], pill: 'Probe 1 fails → gen = 2 · T_cool = 10 s' },
        { state: 'OPEN', extra: ['LATE', 'OPTABLE'], edge: 'M200,387 H234', arr: 'v3cb-arr-pur', dash: '5,3', W: 12, fails: 8, gen: 2, cool: 10, barIdx: 1, probeFailed: true, focus: [24, 50, 700, 378], pill: 'Late gen = 1 reply fenced (stays OPEN)' },
        { state: 'HALF_OPEN', extra: [], edge: 'M580,122 V221 H476', arr: 'v3cb-arr-amb', dash: null, W: 12, fails: 8, gen: 3, cool: 10, barIdx: 1, probeFailed: false, focus: [148, 50, 572, 240], pill: '10 s elapsed · atomic probe gen = 3' },
        { state: 'CLOSED', extra: [], edge: 'M290,236 H140 V128', arr: 'v3cb-arr-grn', dash: null, W: 1, fails: 0, gen: 3, cool: 5, barIdx: -1, probeFailed: false, focus: [36, 44, 460, 250], pill: 'Probe gen = 3 succeeds → CLOSED' }
      ],
      cap: [
        { state: 'CLOSED', extra: [], edge: null, arr: null, dash: null, W: 12, fails: 5, gen: 0, cool: 5, barIdx: -1, probeFailed: false, focus: [20, 22, 490, 155], pill: 'CLOSED · r = 5/12 (41.7% < 50%)' },
        { state: 'OPEN', extra: [], edge: 'M230,92 H524', arr: 'v3cb-arr-red', dash: null, W: 12, fails: 6, gen: 0, cool: 5, barIdx: 0, probeFailed: false, focus: [36, 40, 690, 350], pill: 'TRIP → OPEN · 6/12 (50.0%) · 5 s wait' },
        { state: 'OPEN', extra: [], edge: 'M470,251 H660 V128', arr: 'v3cb-arr-red', dash: null, W: 12, fails: 7, gen: 2, cool: 10, barIdx: 1, probeFailed: true, focus: [148, 50, 582, 385], pill: 'Probe 1 fails → T_cool = 10 s (2×5)' },
        { state: 'OPEN', extra: [], edge: 'M470,251 H660 V128', arr: 'v3cb-arr-red', dash: null, W: 12, fails: 8, gen: 4, cool: 20, barIdx: 2, probeFailed: true, focus: [148, 50, 582, 385], pill: 'Probe 2 fails → T_cool = 20 s (2×10)' },
        { state: 'OPEN', extra: [], edge: 'M470,251 H660 V128', arr: 'v3cb-arr-red', dash: null, W: 12, fails: 9, gen: 6, cool: 35, barIdx: 3, probeFailed: true, focus: [148, 50, 582, 385], pill: 'Probe 3 fails → min(40, 35) = 35 s cap' },
        { state: 'OPEN', extra: [], edge: 'M470,251 H660 V128', arr: 'v3cb-arr-red', dash: null, W: 12, fails: 10, gen: 8, cool: 35, barIdx: 4, probeFailed: true, focus: [148, 50, 582, 385], pill: 'Probe 4 fails → held at 35 s cap' },
        { state: 'CLOSED', extra: [], edge: 'M290,236 H140 V128', arr: 'v3cb-arr-grn', dash: null, W: 1, fails: 0, gen: 9, cool: 5, barIdx: -1, probeFailed: false, focus: [36, 44, 460, 250], pill: 'Probe gen = 9 succeeds → CLOSED' }
      ],
      client: [
        { state: 'CLOSED', extra: [], edge: null, arr: null, dash: null, W: 6, fails: 1, gen: 0, cool: 5, barIdx: -1, probeFailed: false, focus: [20, 22, 490, 155], pill: 'CLOSED · |W|=6 < n_min=10' },
        { state: 'CLOSED', extra: [], edge: null, arr: null, dash: null, W: 10, fails: 1, gen: 0, cool: 5, barIdx: -1, probeFailed: false, focus: [20, 22, 490, 155], pill: '4 endpoint schema errors = non-failures' },
        { state: 'CLOSED', extra: [], edge: null, arr: null, dash: null, W: 10, fails: 1, gen: 0, cool: 5, barIdx: -1, probeFailed: false, focus: [20, 22, 490, 155], pill: 'Local validation blocked (|W| stays 10)' },
        { state: 'CLOSED', extra: [], edge: null, arr: null, dash: null, W: 12, fails: 2, gen: 0, cool: 5, barIdx: -1, probeFailed: false, focus: [20, 22, 490, 155], pill: '2 new calls · r = 2/12 (16.7% < 50%)' },
        { state: 'CLOSED', extra: [], edge: null, arr: null, dash: null, W: 12, fails: 2, gen: 0, cool: 5, barIdx: -1, probeFailed: false, focus: [20, 22, 490, 155], pill: 'Healthy tenants stay unblocked' },
        { state: 'CLOSED', extra: [], edge: null, arr: null, dash: null, W: 12, fails: 1, gen: 0, cool: 5, barIdx: -1, probeFailed: false, focus: [20, 22, 490, 155], pill: 'Rolling window ages out timeout' },
        { state: 'CLOSED', extra: [], edge: null, arr: null, dash: null, W: 12, fails: 0, gen: 0, cool: 5, barIdx: -1, probeFailed: false, focus: [20, 22, 490, 155], pill: 'CLOSED · r = 0/12 (0.0%)' }
      ]
    };

    const STEPS_BY_TRACE = {
      fenced: [
        {
          label: 'Guard CLOSED below sample floor (|W| = 8)',
          description:
            'Inside one dependency scope, the breaker starts CLOSED (policy n_min = 10, r_trip = 50%, base T_cool = 5 s, cap = 35 s); with |W| = 8 classified outcomes and 2 timeouts, |W| < 10 prevents an early low-traffic trip.'
        },
        {
          label: 'Trip to OPEN at 7/12 failures (58.3%)',
          description:
            'Infrastructure timeouts push the rolling window to 7 failures in |W| = 12 dispatched calls (58.3% ≥ 50%): the breaker trips to OPEN, starts the initial 5 s wait (amber bar), and withholds new calls while in-flight work settles.'
        },
        {
          label: 'Claim atomic HALF_OPEN probe (gen = 1)',
          description:
            'Once the 5 s wait elapses, the gateway enters HALF_OPEN, atomically claims the single probe permit so waiting workers cannot stampede the dependency, and increments breaker_generation from 0 to 1.'
        },
        {
          label: 'Reopen on timeout; double T_cool to 10 s',
          description:
            'Probe generation 1 times out, immediately reopening OPEN, advancing breaker_generation to 2, and doubling T_cool via min(2·T_cool, 35 s) from 5 s to 10 s (reaching the 35 s cap on the third consecutive failed probe).'
        },
        {
          label: 'Fence late gen-1 reply at operation table',
          description:
            'When the delayed reply from generation 1 finally arrives, it settles its own operation record and charges in the operation table, yet because 1 < active breaker_generation = 2 the OPEN breaker changes zero state.'
        },
        {
          label: 'Admit single gen-3 probe after 10 s wait',
          description:
            'After the 10 s cooldown expires, one read-only status probe atomically claims HALF_OPEN admission and advances breaker_generation from 2 to 3 while ordinary calls remain held or rejected.'
        },
        {
          label: 'Close breaker on gen-3 probe success',
          description:
            'Because the succeeding probe matches active breaker_generation = 3, the breaker returns to CLOSED, resets the rolling health window and base 5 s cooldown, and restores traffic gradually under rate limits.'
        }
      ],
      cap: [
        {
          label: 'Stay CLOSED at 5/12 failures (41.7%)',
          description:
            'With |W| = 12 classified calls and 5 timeouts (41.7% < 50% trip threshold), the scoped breaker remains CLOSED (base T_cool = 5 s, cap = 35 s).'
        },
        {
          label: 'Trip to OPEN at 6/12 (50.0% threshold)',
          description:
            'A sixth infrastructure failure reaches r = 6/12 = 50.0% ≥ 50% with |W| = 12 ≥ 10, tripping CLOSED to OPEN at generation 0 and arming the initial 5 s wait (amber bar 1).'
        },
        {
          label: 'Fail probe 1; double T_cool to 10 s',
          description:
            'Trial 1 claims HALF_OPEN (gen = 1) and times out, reopening OPEN at gen = 2 and doubling cooldown from 5 s to 10 s (red bar 2).'
        },
        {
          label: 'Fail probe 2; double T_cool to 20 s',
          description:
            'After 10 s, trial 2 (gen = 3) also fails, reopening OPEN at gen = 4 and doubling cooldown again to min(2 × 10, 35) = 20 s (red bar 3).'
        },
        {
          label: 'Fail probe 3; hit 35 s cooldown cap',
          description:
            'After 20 s, the third consecutive failed probe (gen = 5 → 6) computes min(2 × 20, 35) = 35 s, hitting the configured T_cool^max = 35 s ceiling (red bar 4).'
        },
        {
          label: 'Fail probe 4; hold at 35 s ceiling',
          description:
            'A fourth failed probe (gen = 7 → 8) computes min(2 × 35, 35) = 35 s, holding probe spacing at the 35 s cap (red bar 5) so the degraded dependency is never hammered.'
        },
        {
          label: 'Recover on gen-9 probe and reset 5 s base',
          description:
            'When the dependency recovers and probe generation 9 succeeds, the breaker closes, resets its health window and base 5 s cooldown, and restores regular traffic gradually.'
        }
      ],
      client: [
        {
          label: 'Start CLOSED below 10-call minimum (|W| = 6)',
          description:
            'The tenant-scoped breaker starts CLOSED (n_min = 10, r_trip = 50%, base 5 s, cap 35 s) with |W| = 6 dispatched calls and 1 transport timeout (16.7%).'
        },
        {
          label: 'Count 4 endpoint schema errors as neutral',
          description:
            'Four malformed agent calls return HTTP 400 schema rejections from the remote endpoint; because the service answered, they enter |W| as non-failures (|W| = 10, failures = 1, r = 10.0% < 50%).'
        },
        {
          label: 'Exclude local validation blocks from |W|',
          description:
            'Proposals rejected locally by gateway schema or authorization checks before dispatch supply zero evidence about the remote service, leaving |W| = 10 and failures = 1 unchanged.'
        },
        {
          label: 'Record 2 dispatched calls (r = 2/12 = 16.7%)',
          description:
            'Two new outbound calls complete—1 transport timeout and 1 normal reply—bringing the window to |W| = 12 and failures = 2 (16.7%, well below the 50% trip threshold).'
        },
        {
          label: 'Keep healthy tenants unblocked in CLOSED',
          description:
            'Because client schema errors do not inflate the infrastructure failure numerator, one confused trajectory cannot trip the breaker or lock out healthy tenants.'
        },
        {
          label: 'Evict older timeout from sliding window',
          description:
            'As fresh calls succeed, the rolling window evicts the oldest transport timeout, lowering counted failures to 1/12 (8.3%) with base 5 s and 35 s cap policy standby.'
        },
        {
          label: 'Steady CLOSED health at 0/12 failures',
          description:
            'All 12 recent dispatched calls in W carry non-failure outcomes (0.0%), keeping the scoped breaker CLOSED with zero false outages.'
        }
      ]
    };

    const steps = STEPS_BY_TRACE.fenced.map((s) => ({ ...s }));
    let traceMode = 'fenced';
    let currentStep = 0;
    let player = null;

    function syncSteps() {
      const src = STEPS_BY_TRACE[traceMode];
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
      wrap.className = 'v3-cb-ctrl';
      wrap.textContent = 'Breaker trace ';
      const sel = document.createElement('select');
      sel.setAttribute('aria-label', 'Breaker trace');
      sel.append(
        new Option('Fenced late reply (canonical)', 'fenced'),
        new Option('Persistent outage (4 probes, 35 s cap)', 'cap'),
        new Option('Client schema errors (stays CLOSED)', 'client')
      );
      sel.addEventListener('change', () => {
        traceMode = sel.value;
        syncSteps();
        if (player) player.go(currentStep);
        else paint(currentStep);
      });
      wrap.append(sel);
      return wrap;
    })();

    const tok = mk('circle', {
      r: 6,
      fill: '#16a34a',
      stroke: '#ffffff',
      'stroke-width': 2,
      'data-motion-object': 'true'
    });
    const settleTok = mk('circle', {
      r: 5.2,
      fill: '#7c3aed',
      stroke: '#ffffff',
      'stroke-width': 1.8,
      visibility: 'hidden'
    });
    tokLayer.append(tok, settleTok);

    const canvas = document.createElement('div');
    canvas.className = 'v3-cb-canvas';
    canvas.tabIndex = 0;
    canvas.setAttribute('aria-label', 'Scoped circuit-breaker state machine with generation fencing and backoff bars.');
    canvas.append(svg);

    const liveStrip = document.createElement('div');
    liveStrip.className = 'v3-cb-strip';
    const cards = document.createElement('div');
    cards.className = 'v3-cb-cards';
    const readout = document.createElement('p');
    readout.className = 'v3-cb-readout';

    function paint(index) {
      currentStep = index;
      const d = TRACES[traceMode][index];
      const st = STATES[d.state];
      const isFencedStep = d.extra.includes('OPTABLE');

      hiLayer.replaceChildren();
      barLayer.replaceChildren();
      pillLayer.replaceChildren();

      hiLayer.append(
        mk('rect', {
          x: st.x - 3,
          y: st.y - 3,
          width: st.w + 6,
          height: st.h + 6,
          rx: 4,
          fill: st.fill,
          stroke: st.stroke,
          'stroke-width': 2.8
        })
      );

      for (const ex of d.extra) {
        const b = STATES[ex];
        hiLayer.append(
          mk('rect', {
            x: b.x - 2,
            y: b.y - 2,
            width: b.w + 4,
            height: b.h + 4,
            rx: 4,
            fill: b.fill,
            stroke: b.stroke,
            'stroke-width': 2.4
          })
        );
      }

      if (d.edge) {
        const edgeAttrs = {
          d: d.edge,
          fill: 'none',
          stroke: isFencedStep ? '#7c3aed' : st.stroke,
          'stroke-width': isFencedStep ? 2.6 : 2.8
        };
        if (d.dash) edgeAttrs['stroke-dasharray'] = d.dash;
        if (d.arr) edgeAttrs['marker-end'] = `url(#${d.arr})`;
        hiLayer.append(mk('path', edgeAttrs));
      }

      BACKOFF_BARS.forEach((b, k) => {
        if (k <= d.barIdx) {
          // Bar 0 is base 5 s initial wait (Vol III amber #D97706); bars 1..4 are failed probe doublings (Vol III red #DC2626 when active).
          const barColor = k === 0 ? '#D97706' : k === d.barIdx && d.probeFailed ? '#DC2626' : '#D97706';
          barLayer.append(
            mk('rect', {
              x: 460,
              y: b.y,
              width: b.w,
              height: 8,
              fill: barColor,
              'fill-opacity': k > 0 && !(k === d.barIdx && d.probeFailed) ? '0.68' : '1'
            })
          );
        }
      });

      const pillStroke = isFencedStep ? '#7c3aed' : st.stroke;
      const pw = Math.max(168, d.pill.length * 5.9 + 18);
      pillLayer.append(
        mk('rect', {
          x: (284 - pw / 2).toFixed(1),
          y: '142',
          width: pw.toFixed(1),
          height: '25',
          rx: '3',
          fill: '#ffffff',
          stroke: pillStroke,
          'stroke-width': '1.8'
        }),
        mk(
          'text',
          {
            x: '284',
            y: '158.5',
            'text-anchor': 'middle',
            'font-size': '10.6',
            'font-weight': '700',
            fill: '#0f172a'
          },
          d.pill
        )
      );

      // Keep active breaker state marker pinned on breaker state; show separate purple marker on Operation table during late reply!
      tok.setAttribute('cx', String(st.pt[0]));
      tok.setAttribute('cy', String(st.pt[1]));
      tok.setAttribute('fill', st.stroke);
      if (isFencedStep) {
        settleTok.setAttribute('cx', String(STATES.OPTABLE.pt[0]));
        settleTok.setAttribute('cy', String(STATES.OPTABLE.pt[1]));
        settleTok.setAttribute('visibility', 'visible');
      } else {
        settleTok.setAttribute('visibility', 'hidden');
      }
      setFocus(...d.focus);

      const ratePct = d.W > 0 ? ((100 * d.fails) / d.W).toFixed(1) : '0.0';
      liveStrip.innerHTML = `
        <span class="is-${d.state.toLowerCase()}">State <strong>${d.state}</strong></span>
        <span>Window <strong>|W| = ${d.W}</strong> · fails ${d.fails} (${ratePct}%)</span>
        <span><strong>gen = ${d.gen}</strong> · T_cool = ${d.cool} s</span>
      `;

      cards.innerHTML = `
        <div class="v3-cb-card">
          <span>Scoped State & Admission</span>
          <strong>${d.state} (${d.state === 'CLOSED' ? 'ordinary guards' : d.state === 'OPEN' ? 'calls withheld' : '1 atomic probe'})</strong>
        </div>
        <div class="v3-cb-card">
          <span>Health Window (n_min = 10, r_trip = 50%)</span>
          <strong>|W| = ${d.W} · failures = ${d.fails} (${ratePct}%)</strong>
        </div>
        <div class="v3-cb-card">
          <span>Fencing & Cooldown (cap = 35 s)</span>
          <strong>gen = ${d.gen} · T_cool = ${d.cool} s</strong>
        </div>
      `;

      readout.textContent =
        traceMode === 'client'
          ? `Trip check: |W| = ${d.W} ${d.W >= 10 ? '≥' : '<'} 10 and r = ${ratePct}% < 50% · Endpoint schema errors enter W as non-failures; local blocks stay excluded.`
          : isFencedStep
            ? 'Generation guard: late reply gen = 1 < active breaker_generation = 2 → operation table settles record, breaker remains OPEN.'
            : `Trip check: |W| = ${d.W} ${d.W >= 10 ? '≥' : '<'} 10 and r = ${ratePct}% ${Number(ratePct) >= 50 ? '≥' : '<'} 50% · Backoff recurrence T_cool ← min(2·T_cool, 35 s).`;

      root.dataset.step = String(index);
      root.dataset.state = d.state;
      root.dataset.generation = String(d.gen);
      root.dataset.cooldownSec = String(d.cool);
    }

    player = window.MLSysOriginalPlayer.create({
      root,
      outer: context.outer,
      layout: 'compact',
      title: 'How does a scoped circuit breaker trip, fence late probe replies, and cap exponential cooldowns?',
      intro:
        'Follow a scoped breaker from CLOSED to OPEN at a 50% failure rate as atomic HALF_OPEN probes advance breaker_generation and double cooldowns from 5 s toward 35 s.',
      scope:
        'Deterministic protocol trace over fig-vol3-circuit-breakers.svg implementing the chapter trip rule (|W| ≥ n_min and r ≥ r_trip) and cooldown recurrence T_cool ← min(2·T_cool, T_cool^max) with declared policy parameters n_min = 10, r_trip = 50%, base T_cool = 5 s, and cap T_cool^max = 35 s (matching the 5 drawn bar lengths 20, 40, 80, 140, 140 px at 4 px/s). Distinguishes local breaker_generation fencing from trajectory control_epoch and storage owner_epoch.',
      viewControls,
      steps,
      render(i, { stage, details }) {
        if (!canvas.isConnected) stage.append(canvas, liveStrip);
        if (details && !cards.isConnected) details.append(cards, readout);
        paint(i);
      },
      transition({ from, to, onFrame }) {
        if (Math.abs(to - from) !== 1) return;
        const a = STATES[TRACES[traceMode][from].state].pt;
        const b = STATES[TRACES[traceMode][to].state].pt;
        onFrame((p) => {
          tok.setAttribute('cx', (a[0] + (b[0] - a[0]) * p).toFixed(1));
          tok.setAttribute('cy', (a[1] + (b[1] - a[1]) * p).toFixed(1));
        });
      }
    });
    return player;
  };
})();
