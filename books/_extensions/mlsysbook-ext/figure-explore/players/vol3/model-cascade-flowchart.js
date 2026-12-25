/* Original-artwork Explore mechanism: Vol III Ch 19 Gated Three-Tier Model Cascade. */
(() => {
  'use strict';
  window.MLSysFigureLessons = window.MLSysFigureLessons || {};
  window.MLSysFigureLessons['original-v3-model-cascade-flowchart'] = async (root, context) => {
    if (!context.verifiedArtwork || !window.MLSysOriginalPlayer) {
      throw new Error('Verified original artwork and shared player required');
    }
    const svg = context.verifiedArtwork.cloneNode(true);
    const NS = 'http://www.w3.org/2000/svg';
    const vb = svg.viewBox.baseVal;
    const W = vb.width;
    const H = vb.height;
    if (!W || !H) throw new Error('Model cascade flowchart SVG viewBox required');

    root.classList.add('mlsys-original-v3-model-cascade');
    if (!svg.getAttribute('font-family')) {
      svg.setAttribute('font-family', 'Helvetica Neue, Helvetica, Arial, sans-serif');
    }
    svg.setAttribute('role', 'img');
    svg.setAttribute(
      'aria-label',
      'Three-tier gated model cascade funnel contrasting early-exit task attenuation against direct frontier dispatch across 100,000 tasks.'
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
      d: 'M14,8h652v420h-652z',
      fill: 'none',
      stroke: 'none',
      'data-mlsys-focus': ''
    });
    const hiLayer = mk('g', { class: 'v3-mc-hi' });
    const pillLayer = mk('g', { class: 'v3-mc-pill' });
    const tokLayer = mk('g', { class: 'v3-mc-tok' });
    overlay.append(focusGuard, hiLayer, pillLayer, tokLayer);

    const setFocus = (x, y, w, h) => {
      const fx = Math.max(10, x);
      const fy = Math.max(vb.y + 10, y);
      const fw = Math.min(W - 10 - fx, w);
      const fh = Math.min(vb.y + H - 10 - fy, h);
      focusGuard.setAttribute(
        'd',
        `M${fx.toFixed(1)},${fy.toFixed(1)}h${Math.max(40, fw).toFixed(1)}v${Math.max(40, fh).toFixed(1)}h-${Math.max(40, fw).toFixed(1)}z`
      );
    };

    const fmtUsdInt = (n) => '$' + Math.round(n).toLocaleString('en-US');

    function computeCascade(q1) {
      const r1 = 100000;
      const a1 = Math.round(r1 * q1);
      const r2 = r1 - a1;
      const a2 = Math.round(r2 * 0.7);
      const r3 = r2 - a2;
      const a3 = Math.round(r3 * 0.95);
      const unres = r3 - a3;
      const acc = a1 + a2 + a3;
      const c1 = r1 * (0.0004 + 0.001);
      const c2 = r2 * (0.002 + 0.001);
      const c3 = r3 * (0.06 + 0.001);
      const spend = c1 + c2 + c3;
      const perInit = spend / r1;
      const perAcc = spend / acc;
      const directPerAcc = 6100 / 97000;
      const ratio = directPerAcc / perAcc;
      const meanTime = (r1 * 0.65 + r2 * 1.2 + r3 * 4.9) / r1;
      return { q1, r1, a1, r2, a2, r3, a3, unres, acc, c1, c2, c3, spend, perInit, perAcc, directPerAcc, ratio, meanTime };
    }

    function buildStepsForQ1(q1) {
      const m = computeCascade(q1);
      const q1Pct = Math.round(q1 * 100);
      const c1Acc = Math.round(m.a1 * 0.0014);
      const c1Rej = Math.round(m.r2 * 0.0014);
      const isCanon = Math.abs(q1 - 0.6) < 1e-6;
      return [
        {
          label: 'Enter Tier 1 with 100,000 tasks ($140)',
          description:
            'All 100,000 code-editing tasks enter Tier 1 ($0.0004 call, 0.25 s) under the uniform 3-tier verification gate ($0.0010, 0.40 s), incurring $140 across the full cohort before any task exits or escalates.'
        },
        {
          label: isCanon ? 'Exit 60,000 at Tier 1; escalate 40,000' : `Exit ${m.a1.toLocaleString('en-US')} at Tier 1 (q₁ = ${q1Pct}%)`,
          description: isCanon
            ? 'At q₁ = 60%, 60,000 accepted tasks finish at $0.0014 and 0.65 s each ($84 total), avoiding frontier pricing; the 40,000 rejected tasks incur $56 (completing the $140 Tier-1 bill) and escalate into Tier 2.'
            : `At q₁ = ${q1Pct}%, ${m.a1.toLocaleString('en-US')} accepted tasks exit Tier 1 (${fmtUsdInt(c1Acc)}) while ${m.r2.toLocaleString('en-US')} rejected tasks incur ${fmtUsdInt(c1Rej)} (completing $140) and escalate into Tier 2 (upper SVG funnel shows canonical q₁ = 60%).`
        },
        {
          label: isCanon ? 'Filter 40,000 at Tier 2 (28,000 pass)' : `Filter ${m.r2.toLocaleString('en-US')} at Tier 2 (${m.a2.toLocaleString('en-US')} pass)`,
          description: isCanon
            ? 'Tier 2 ($0.0020 call + $0.0010 gate = $0.0030, 1.20 s) evaluates only the 40,000 survivors for $120 ($260 cumulative), accepting 28,000 tasks (q₂ = 70%) and escalating 12,000.'
            : `Holding conditional q₂ = 70% fixed, Tier 2 ($0.0030, 1.20 s) evaluates ${m.r2.toLocaleString('en-US')} survivors for ${fmtUsdInt(m.c2)}, accepting ${m.a2.toLocaleString('en-US')} tasks and escalating ${m.r3.toLocaleString('en-US')} (canonical q₁ = 60% escalates 12,000).`
        },
        {
          label: isCanon ? 'Run Tier 3 on 12,000 tasks ($732)' : `Run Tier 3 on ${m.r3.toLocaleString('en-US')} tasks (${fmtUsdInt(m.c3)})`,
          description: isCanon
            ? 'Only 12% of the cohort (12,000 tasks) reaches frontier Tier 3 ($0.0600 call + $0.0010 gate = $0.0610, 4.90 s), adding $732 for 11,400 accepted (q₃ = 95%) and 600 unresolved (99,400 accepted total, 99.4%).'
            : `${m.r3.toLocaleString('en-US')} tasks (${((100 * m.r3) / m.r1).toFixed(1)}%) reach frontier Tier 3 ($0.0610, 4.90 s) for ${fmtUsdInt(m.c3)}, accepting ${m.a3.toLocaleString('en-US')} (q₃ = 95%) with ${m.unres.toLocaleString('en-US')} unresolved (${m.acc.toLocaleString('en-US')} total accepted).`
        },
        {
          label: isCanon ? 'Compare $0.00998 vs. $0.06289 frontier' : `Compare $${m.perAcc.toFixed(5)} vs. $0.06289 frontier`,
          description: isCanon
            ? 'Charging rejected attempts to accepted results gives $992 ÷ 99,400 = $0.00998 per accepted task ($0.00992 per initiated), whereas an independent full-cohort baseline routing all 100,000 directly to Tier 3 spends $6,100 for 97,000 accepted ($0.06289, 6.3× as much per accepted task).'
            : `Total spend ${fmtUsdInt(m.spend)} ÷ ${m.acc.toLocaleString('en-US')} accepted = $${m.perAcc.toFixed(5)} per accepted task (canonical q₁ = 60% is $0.00998 on 12,000 Tier-3 arrivals); direct frontier routing ($6,100 for an independent 97,000-accepted baseline, $0.06289) costs ${m.ratio.toFixed(1)}× as much.`
        },
        {
          label: isCanon ? 'Contrast 1.718 s mean vs. 6.75 s tail' : `Contrast ${m.meanTime.toFixed(3)} s mean vs. 6.75 s tail`,
          description:
            `Early exits cut mean task latency to ${m.meanTime.toFixed(3)} s (vs. 4.90 s direct frontier), yet every task reaching Tier 3 pays $0.0044 in lower-tier tolls and runs all 3 gated tiers in series (0.65 + 1.20 + 4.90 = 6.75 s).`
        }
      ];
    }

    const STEP_VIEW = [
      { boxes: [[185, 48, 317, 38]], stroke: '#0369a1', tok: [350, 31], focus: [14, 10, 650, 102] },
      { boxes: [[200, 52, 300, 30]], dividerX: 320, stroke: '#16a34a', tok: [492, 60], focus: [14, 30, 650, 102] },
      { boxes: [[200, 138, 120, 30]], stroke: '#0284c7', tok: [278, 153], focus: [14, 96, 650, 124] },
      { boxes: [[200, 224, 36, 30]], unresolvedOutline: true, stroke: '#0284c7', tok: [219, 239], focus: [14, 180, 650, 134] },
      { boxes: [[200, 356, 70, 26], [200, 394, 440, 26]], stroke: '#0284c7', tok: [235, 369], focus: [14, 320, 650, 110] },
      { boxes: [[187, 48, 5, 210], [200, 224, 36, 30]], stroke: '#d97706', tok: [189.5, 258], focus: [14, 16, 650, 412] }
    ];

    const steps = buildStepsForQ1(0.6);
    let q1Val = 0.6;
    let currentStep = 0;
    let player = null;

    function syncSteps() {
      const src = buildStepsForQ1(q1Val);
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
      wrap.className = 'v3-mc-ctrl';
      wrap.textContent = 'Tier-1 pass rate q₁ ';
      const sel = document.createElement('select');
      sel.setAttribute('aria-label', 'Tier-1 pass rate q1');
      sel.append(
        new Option('q₁ = 60% ($0.00998 · 6.3×)', '0.60'),
        new Option('q₁ = 80% ($0.00568 · 11.1×)', '0.80'),
        new Option('q₁ = 30% ($0.01648 · 3.8×)', '0.30'),
        new Option('q₁ = 0% ($0.02305 · 2.7×)', '0.00')
      );
      sel.addEventListener('change', () => {
        q1Val = Number(sel.value);
        syncSteps();
        if (player) player.go(currentStep);
        else paint(currentStep);
      });
      wrap.append(sel);
      return wrap;
    })();

    const tok = mk('circle', {
      r: 5.5,
      fill: '#0284c7',
      stroke: '#ffffff',
      'stroke-width': 1.8,
      'data-motion-object': 'true'
    });
    tokLayer.append(tok);

    const canvas = document.createElement('div');
    canvas.className = 'v3-mc-canvas';
    canvas.tabIndex = 0;
    canvas.setAttribute('aria-label', 'Three-tier model cascade filter and cost-per-accepted comparison.');
    canvas.append(svg);

    const liveStrip = document.createElement('div');
    liveStrip.className = 'v3-mc-strip';
    const cards = document.createElement('div');
    cards.className = 'v3-mc-cards';
    const readout = document.createElement('p');
    readout.className = 'v3-mc-readout';

    function tokenPosFor(index, m) {
      if (index === 4) {
        const barW = Math.min(440, (440 * m.perAcc) / m.directPerAcc);
        return [200 + Math.max(14, barW / 2), 369];
      }
      return STEP_VIEW[index].tok;
    }

    function paint(index) {
      currentStep = index;
      const sv = STEP_VIEW[index];
      const m = computeCascade(q1Val);
      const isAlt = Math.abs(q1Val - 0.6) > 1e-6;
      const barW = Math.min(440, (440 * m.perAcc) / m.directPerAcc);

      hiLayer.replaceChildren();
      pillLayer.replaceChildren();

      // Draw dynamic bottom-bar replacement FIRST so Step 5 highlight border wraps barW cleanly on top!
      if (isAlt) {
        hiLayer.append(
          mk('rect', { x: 199, y: 354, width: 468, height: 30, fill: '#ffffff' }),
          mk('rect', {
            x: 200,
            y: 356,
            width: barW.toFixed(1),
            height: 26,
            fill: '#e0f2fe',
            stroke: '#0284c7',
            'stroke-width': 1.5
          }),
          mk(
            'text',
            { x: (208 + barW).toFixed(1), y: 373.5, 'font-size': '11.2', 'font-weight': '700', fill: '#0f172a' },
            `$${m.perAcc.toFixed(5)} (${fmtUsdInt(m.spend)} total · q₁=${Math.round(q1Val * 100)}% · direct ${m.ratio.toFixed(1)}×)`
          ),
          mk('rect', {
            x: 198,
            y: 312,
            width: 452,
            height: 19,
            rx: 3,
            fill: '#fef3c7',
            stroke: '#d97706',
            'stroke-width': 1.1
          }),
          mk(
            'text',
            { x: 424, y: 325, 'text-anchor': 'middle', 'font-size': '9.8', 'font-weight': '700', fill: '#b45309' },
            `Upper funnel shows canonical q₁ = 60% · Live bar & metrics at q₁ = ${Math.round(q1Val * 100)}% (q₂ = 70%, q₃ = 95% fixed)`
          )
        );
      }

      const activeBoxes =
        index === 4 && isAlt
          ? [[200, 356, barW, 26], [200, 394, 440, 26]]
          : sv.boxes;

      for (const [x, y, w, h] of activeBoxes) {
        hiLayer.append(
          mk('rect', {
            x: x - 2,
            y: y - 2,
            width: w + 4,
            height: h + 4,
            rx: 3,
            fill: 'rgba(2, 132, 199, 0.09)',
            stroke: sv.stroke,
            'stroke-width': 2.2
          })
        );
      }
      if (sv.dividerX) {
        hiLayer.append(
          mk('line', { x1: sv.dividerX, y1: 52, x2: sv.dividerX, y2: 82, stroke: sv.stroke, 'stroke-width': 1.6 })
        );
      }
      if (sv.unresolvedOutline) {
        hiLayer.append(
          mk('rect', { x: 199.5, y: 223.5, width: 3.2, height: 31, fill: 'none', stroke: '#dc2626', 'stroke-width': 1.5 })
        );
      }

      // Open white-space pill centered at (476, 198):
      const cumSpend = index <= 1 ? m.c1 : index === 2 ? m.c1 + m.c2 : m.spend;
      const cumAcc = index === 0 ? 0 : index === 1 ? m.a1 : index === 2 ? m.a1 + m.a2 : m.acc;
      const pillText =
        index === 0
          ? `Tier 1 bill: ${fmtUsdInt(m.c1)} on 100,000 tasks`
          : index <= 3
            ? `Accepted: ${cumAcc.toLocaleString('en-US')} · Spend: ${fmtUsdInt(cumSpend)}`
            : index === 4
              ? `$${m.perAcc.toFixed(5)} vs. $0.06289 (direct ${m.ratio.toFixed(1)}×)`
              : `Mean ${m.meanTime.toFixed(3)} s · Tail 6.75 s`;

      const pw = Math.max(185, pillText.length * 6.3 + 22);
      pillLayer.append(
        mk('rect', {
          x: (476 - pw / 2).toFixed(1),
          y: '186',
          width: pw.toFixed(1),
          height: '24',
          rx: '3',
          fill: '#e0f2fe',
          stroke: sv.stroke,
          'stroke-width': '1.6'
        }),
        mk(
          'text',
          {
            x: '476',
            y: '202',
            'text-anchor': 'middle',
            'font-size': '11',
            'font-weight': '700',
            fill: '#0369a1'
          },
          pillText
        )
      );

      const tp = tokenPosFor(index, m);
      tok.setAttribute('cx', String(tp[0]));
      tok.setAttribute('cy', String(tp[1]));
      tok.setAttribute('fill', sv.stroke);
      setFocus(...sv.focus);

      liveStrip.innerHTML = `
        <span>Reach <strong>100k → ${(m.r2 / 1000).toFixed(0)}k → ${(m.r3 / 1000).toFixed(0)}k</strong></span>
        <span>Accepted <strong>$${m.perAcc.toFixed(5)}</strong> (direct ${m.ratio.toFixed(1)}×)</span>
        <span>Latency <strong>${m.meanTime.toFixed(3)} s</strong> mean · 6.75 s tail</span>
      `;

      cards.innerHTML = `
        <div class="v3-mc-card">
          <span>Reach by Tier (q₁ = ${Math.round(q1Val * 100)}%)</span>
          <strong>100k → ${(m.r2 / 1000).toFixed(0)}k → ${(m.r3 / 1000).toFixed(0)}k</strong>
        </div>
        <div class="v3-mc-card">
          <span>Cost per Accepted Result</span>
          <strong>$${m.perAcc.toFixed(5)} (direct ${m.ratio.toFixed(1)}× as much)</strong>
        </div>
        <div class="v3-mc-card">
          <span>Mean vs. Escalated Latency</span>
          <strong>${m.meanTime.toFixed(3)} s mean · 6.75 s full tail</strong>
        </div>
      `;

      readout.textContent = `Cohort spend: ${fmtUsdInt(m.c1)} (T1) + ${fmtUsdInt(m.c2)} (T2) + ${fmtUsdInt(m.c3)} (T3) = ${fmtUsdInt(m.spend)} across ${m.acc.toLocaleString('en-US')} accepted (${((100 * m.acc) / m.r1).toFixed(1)}%) and ${m.unres.toLocaleString('en-US')} unresolved tasks.`;
      root.dataset.step = String(index);
      root.dataset.q1 = q1Val.toFixed(2);
      root.dataset.perAcceptedUsd = m.perAcc.toFixed(5);
    }

    player = window.MLSysOriginalPlayer.create({
      root,
      outer: context.outer,
      layout: 'compact',
      title: 'How does early exit attenuation make a gated 3-tier cascade cheaper per accepted task?',
      intro:
        'Route 100,000 tasks across 3 gated tiers as early exits trim frontier reach to 12,000 tasks and cut cost per accepted result from $0.06289 to $0.00998.',
      scope:
        'Stipulated cohort accounting from mlsysim Scenarios.CodeEditThreeTierCascade (CascadeCost): 100,000 tasks, tier call costs ($0.0004, $0.0020, $0.0600) and durations (0.25 s, 0.80 s, 4.50 s), uniform verification gate ($0.0010, 0.40 s) charged at every reached tier, conditional acceptance rates (60%, 70%, 95%), and an independent direct-frontier baseline ($6,100, 97,000 accepted, 4.90 s). Zero queueing delay assumed.',
      viewControls,
      steps,
      render(i, { stage, details }) {
        if (!canvas.isConnected) stage.append(canvas, liveStrip);
        if (details && !cards.isConnected) details.append(cards, readout);
        paint(i);
      },
      transition({ from, to, onFrame }) {
        if (Math.abs(to - from) !== 1) return;
        const m = computeCascade(q1Val);
        const a = tokenPosFor(from, m);
        const b = tokenPosFor(to, m);
        onFrame((p) => {
          tok.setAttribute('cx', (a[0] + (b[0] - a[0]) * p).toFixed(1));
          tok.setAttribute('cy', (a[1] + (b[1] - a[1]) * p).toFixed(1));
        });
      }
    });
    return player;
  };
})();
