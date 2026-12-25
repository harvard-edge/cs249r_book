/* Original-artwork Explore mechanism: Vol I Ch 15 Censored-Label Feedback Loop. */
(() => {
  'use strict';
  window.MLSysFigureLessons = window.MLSysFigureLessons || {};
  window.MLSysFigureLessons['original-v1-credit-censored-label-feedback'] = async (root, context) => {
    if (!context.verifiedArtwork || !window.MLSysOriginalPlayer) {
      throw new Error('Verified original artwork and shared player required');
    }
    const svg = context.verifiedArtwork.cloneNode(true);
    const NS = 'http://www.w3.org/2000/svg';
    const vb = svg.viewBox.baseVal;
    const origW = vb.width;
    const origH = vb.height;
    if (!origW || !origH) throw new Error('Censored-label feedback SVG viewBox required');

    // Pad viewBox symmetrically so highlight strokes around outer TikZ boxes never clip on left or bottom:
    const PAD = 4;
    svg.setAttribute('viewBox', `${-PAD} ${-PAD} ${(origW + PAD * 2).toFixed(3)} ${(origH + PAD * 2).toFixed(3)}`);

    root.classList.add('mlsys-original-v1-credit-feedback');
    if (!svg.getAttribute('font-family')) {
      svg.setAttribute('font-family', 'Helvetica Neue, Helvetica, Arial, sans-serif');
    }
    svg.setAttribute('role', 'img');
    svg.setAttribute(
      'aria-label',
      'Selective-label retraining feedback diagram contrasting routine approved-only outcomes against declared marginal-applicant sampling across 6 quarters.'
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
      d: `M-2,-2h${(origW + 4).toFixed(1)}v${(origH + 4).toFixed(1)}h-${(origW + 4).toFixed(1)}z`,
      fill: 'none',
      stroke: 'none',
      'data-mlsys-focus': ''
    });
    const hiLayer = mk('g', { class: 'v1-cf-hi' });
    const tokenLayer = mk('g', { class: 'v1-cf-tok' });
    const badgeLayer = mk('g', { class: 'v1-cf-badge' });
    overlay.append(focusGuard, hiLayer, tokenLayer, badgeLayer);

    const setFocus = (x, y, w, h) => {
      const fx = Math.max(-PAD + 1, x);
      const fy = Math.max(-PAD + 1, y);
      const fw = Math.min(origW + PAD - 1 - fx, w);
      const fh = Math.min(origH + PAD - 1 - fy, h);
      focusGuard.setAttribute(
        'd',
        `M${fx.toFixed(1)},${fy.toFixed(1)}h${Math.max(24, fw).toFixed(1)}v${Math.max(24, fh).toFixed(1)}h-${Math.max(24, fw).toFixed(1)}z`
      );
    };

    const BOXES = {
      apps: { x: 0.5, y: 28.2, w: 73.1, h: 28.3 },
      policy: { x: 88.2, y: 28.2, w: 73.1, h: 28.3 },
      labels: { x: 175.9, y: 25.5, w: 73.1, h: 33.7 },
      train: { x: 269.3, y: 28.2, w: 73.0, h: 28.3 },
      deny: { x: 88.2, y: 84.8, w: 73.1, h: 28.3 },
      missing: { x: 180.2, y: 84.8, w: 98.5, h: 28.3 },
      sample: { x: 1.9, y: 154.3, w: 87.2, h: 33.6 },
      loan: { x: 133.5, y: 154.2, w: 78.7, h: 33.7 },
      observe: { x: 262.2, y: 156.9, w: 87.2, h: 28.3 }
    };

    const LAUNCH_GAP = 3.0;
    const GATE_PP = 5.0;
    const ALPHA_ROUTINE = 1.1;
    const ALPHA_SAMPLED = 0.9;
    const gapAt = (alpha, k) => LAUNCH_GAP * Math.pow(alpha, k);

    const STEP_META = [
      { k: 0, defMode: 'routine', pill: 'k = 0 · 3.00 pp PASS', sem: 'pass' },
      { k: 0, defMode: 'routine', pill: 'Denied: no outcome', sem: 'censor' },
      { k: 1, defMode: 'routine', pill: 'k = 1 · 3.30 pp (α = 1.10)', sem: 'warn' },
      { k: 4, defMode: 'routine', pill: 'k = 4 · 4.39 pp (< 5.00)', sem: 'warn' },
      { k: 6, defMode: 'routine', pill: 'k = 6 · 5.31 pp BREACH', sem: 'breach' },
      { k: 6, defMode: 'sampled', pill: 'k = 6 · 1.59 pp DAMPING', sem: 'sampled' }
    ];

    const STEPS_BY_POLICY = {
      step: [
        {
          label: 'Launch inside 5.00 pp gate (k = 0, 3.00 pp)',
          description:
            'At launch (quarter k = 0), the credit policy passes its 5.00 pp release threshold with a 3.00 pp true-positive-rate (TPR) gap across qualified applicants in two groups while recording repayment labels on approved loans.'
        },
        {
          label: 'Censor denied outcomes on rejection branch',
          description:
            'Denied applicants receive no loan, so repayment is unobserved rather than a negative label; qualified applicants denied more frequently in one group leave zero corrective repayment records in the routine training stream.'
        },
        {
          label: 'Fit α = 1.10 at first audit (k = 1, 3.30 pp)',
          description:
            'Retraining solely on approved loans hands censored evidence to the next model; an independent audit sample of otherwise-denied applicants (weighted by selection probability) measures a 3.30 pp TPR gap, fitting α = 3.30 ÷ 3.00 = 1.10.'
        },
        {
          label: 'Compound below 5.00 pp through year 1 (k = 4)',
          description:
            'Under Δ(k) = 3.00 × 1.10^k, four quarterly retrainings raise disparity through 3.63 pp (k = 2) and 3.99 pp (k = 3) to 4.39 pp at k = 4, staying below 5.00 pp and masking unstable loop amplification behind passing point checks.'
        },
        {
          label: 'Breach 5.00 pp gate at quarter 6 (5.31 pp)',
          description:
            'After k = 5 reaches 4.83 pp, the sixth quarterly retraining crosses the 5.00 pp release threshold at 5.31 pp without a single code change because α = 1.10 > 1 makes the closed retraining loop unstable.'
        },
        {
          label: 'Compare α = 0.90 marginal sampling (1.59 pp)',
          description:
            'Issuing loans to a pre-declared random sample of eligible marginal applicants observes repayment after follow-up; if refitted α = 0.90 holds from launch, projected quarter-6 disparity damps to 1.59 pp (sampling supplies evidence, so refit α at each audit).'
        }
      ],
      routine: [
        {
          label: 'Launch approved-only stream (k = 0, 3.00 pp)',
          description:
            'At launch (k = 0), the model passes the 5.00 pp fairness gate with a 3.00 pp TPR gap across qualified applicants while routine retraining ingests outcomes from approved loans alone.'
        },
        {
          label: 'Censor denied outcomes on rejection branch',
          description:
            'Every rejected applicant receives no loan, leaving repayment unobserved rather than negative and starving the routine training stream of corrective positive labels from denied qualified applicants.'
        },
        {
          label: 'Amplify to 3.30 pp at quarter 1 (α = 1.10)',
          description:
            'After one approved-only retraining (k = 1), independent audit sampling measures 3.30 pp TPR disparity across qualified applicants, fitting loop multiplier α = 3.30 ÷ 3.00 = 1.10 > 1.'
        },
        {
          label: 'Reach 4.39 pp by year 1 (k = 4, still < 5.00)',
          description:
            'Four approved-only retrainings compound the launch gap to 3.00 × 1.10^4 = 4.39 pp, still passing a static 5.00 pp point check while eroding 70% of the initial 2.00 pp safety headroom.'
        },
        {
          label: 'Cross 5.00 pp threshold at quarter 6 (5.31 pp)',
          description:
            'Quarter 5 reaches 4.83 pp and quarter 6 breaches the 5.00 pp gate at 5.31 pp under approved-only retraining without any feature or code change.'
        },
        {
          label: 'Hold at 5.31 pp breach without intervention',
          description:
            'Without marginal-applicant sampling to supply follow-up repayment evidence on denied candidates, quarter 6 remains in breach at 5.31 pp (> 5.00 pp) under the α = 1.10 approved-only loop.'
        }
      ],
      sampled: [
        {
          label: 'Launch with marginal sampling declared (3.00 pp)',
          description:
            'At launch (k = 0), the model starts at the same 3.00 pp TPR gap inside the 5.00 pp gate, paired with a pre-declared governance policy to randomly sample eligible marginal applicants.'
        },
        {
          label: 'Counteract denial censoring via sampled loans',
          description:
            'While ordinary denials issue no loan, the declared intervention approves a bounded sample of eligible marginal applicants and records selection probabilities so repayment can be observed after follow-up.'
        },
        {
          label: 'Contract to 2.70 pp at quarter 1 (α = 0.90)',
          description:
            'Feeding weighted repayment outcomes from sampled marginal loans into retraining lowers the refitted loop factor to α = 0.90 < 1, contracting projected disparity from 3.00 pp to 2.70 pp at k = 1.'
        },
        {
          label: 'Damp disparity to 1.97 pp through year 1 (k = 4)',
          description:
            'Across four quarterly cycles with α = 0.90, projected TPR disparity contracts through 2.43 pp (k = 2) and 2.19 pp (k = 3) to 1.97 pp at k = 4, widening headroom below the 5.00 pp gate.'
        },
        {
          label: 'Reach 1.59 pp at quarter 6 (vs. 5.31 pp breach)',
          description:
            'By quarter 6, sustaining α = 0.90 from launch projects a 1.59 pp TPR gap—3.41 pp below the 5.00 pp release threshold that approved-only retraining breaches at 5.31 pp.'
        },
        {
          label: 'Refit α at each audit; sampling is not a guarantee',
          description:
            'Marginal sampling supplies uncensored repayment evidence rather than guaranteeing α < 1 automatically; teams must refit α with adequate audit sample size at every retraining cycle.'
        }
      ]
    };

    const steps = STEPS_BY_POLICY.step.map((s) => ({ ...s }));
    let policyOverride = 'step';
    let currentStep = 0;
    let player = null;

    function syncSteps() {
      const src = STEPS_BY_POLICY[policyOverride];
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
      wrap.className = 'v1-cf-ctrl';
      wrap.textContent = 'Retraining policy ';
      const sel = document.createElement('select');
      sel.setAttribute('aria-label', 'Retraining policy');
      sel.append(
        new Option('Follow step sequence', 'step'),
        new Option('Approved-only (α = 1.10 → breach)', 'routine'),
        new Option('Marginal sampling (α = 0.90 → damp)', 'sampled')
      );
      sel.addEventListener('change', () => {
        policyOverride = sel.value;
        syncSteps();
        if (player) player.go(currentStep);
        else paint(currentStep);
      });
      wrap.append(sel);
      return wrap;
    })();

    const tok = mk('circle', {
      r: 3.6,
      fill: '#008f45',
      stroke: '#ffffff',
      'stroke-width': 1.4,
      'data-motion-object': 'true'
    });
    tokenLayer.append(tok);

    const canvas = document.createElement('div');
    canvas.className = 'v1-cf-canvas';
    canvas.tabIndex = 0;
    canvas.setAttribute('aria-label', 'Censored-label retraining loop with quarterly disparity ledger.');
    canvas.append(svg);

    const liveStrip = document.createElement('div');
    liveStrip.className = 'v1-cf-live';
    const ledger = document.createElement('div');
    ledger.className = 'v1-cf-ledger';
    const readout = document.createElement('p');
    readout.className = 'v1-cf-readout';

    // Pure Volume I base viz.COLORS semantic roles (GreenLine #008F45, OrangeLine #E67817, RedLine #CB202D, VioletLine #7E317B):
    const TONES = {
      pass: { stroke: '#008F45', fill: 'rgba(0, 143, 69, 0.12)', pillBg: '#D4EFDF', pillFg: '#0B532B' },
      censor: { stroke: '#CB202D', fill: 'rgba(203, 32, 45, 0.12)', pillBg: '#F5D2D5', pillFg: '#8B131D' },
      warn: { stroke: '#E67817', fill: 'rgba(230, 120, 23, 0.13)', pillBg: '#FCE4CC', pillFg: '#7A3E08' },
      breach: { stroke: '#CB202D', fill: 'rgba(203, 32, 45, 0.15)', pillBg: '#F5D2D5', pillFg: '#8B131D' },
      sampled: { stroke: '#7E317B', fill: 'rgba(126, 49, 123, 0.13)', pillBg: '#E6D4E5', pillFg: '#4D1C4B' }
    };

    function resolveVisualState(index) {
      const meta = STEP_META[index];
      const activeMode = policyOverride === 'step' ? meta.defMode : policyOverride;
      const alpha = activeMode === 'sampled' ? ALPHA_SAMPLED : ALPHA_ROUTINE;
      const k = meta.k;
      const gap = gapAt(alpha, k);
      const breached = gap > GATE_PP;

      if (index === 0) {
        return {
          activeMode,
          alpha,
          k,
          gap,
          breached,
          boxes: activeMode === 'sampled' ? ['apps', 'policy', 'sample'] : ['apps', 'policy', 'labels'],
          tok: [159.8, 28.2],
          focus: [-3, 18, 355, 174],
          sem: activeMode === 'sampled' ? 'sampled' : 'pass',
          pill: `k = 0 · 3.00 pp PASS`
        };
      }
      if (index === 1) {
        return {
          activeMode,
          alpha,
          k,
          gap,
          breached,
          boxes: activeMode === 'sampled' ? ['policy', 'deny', 'sample', 'loan'] : ['policy', 'deny', 'missing'],
          tok: activeMode === 'sampled' ? [210.7, 154.2] : [277.2, 84.8],
          focus: [-3, 20, 355, 172],
          sem: activeMode === 'sampled' ? 'sampled' : 'censor',
          pill: activeMode === 'sampled' ? 'Sampled loans observed' : 'Denied: no outcome'
        };
      }
      if (activeMode === 'sampled') {
        return {
          activeMode,
          alpha,
          k,
          gap,
          breached,
          boxes: ['sample', 'loan', 'observe', 'train'],
          tok: [347.9, 156.9],
          focus: [-3, 20, 356, 172],
          sem: 'sampled',
          pill: `k = ${k} · ${gap.toFixed(2)} pp DAMPING`
        };
      }
      // Routine approved-only path for index 2..5:
      const sem = breached ? 'breach' : 'warn';
      return {
        activeMode,
        alpha,
        k,
        gap,
        breached,
        boxes: k >= 6 ? ['policy', 'deny', 'missing', 'train'] : ['policy', 'labels', 'train'],
        tok: index === 2 ? [340.8, 28.2] : k >= 6 ? [159.8, 28.2] : [340.8, 28.2],
        focus: [78, 4, 276, 116],
        sem,
        pill:
          policyOverride === 'step' && index < 5
            ? meta.pill
            : `k = ${k} · ${gap.toFixed(2)} pp ${breached ? 'BREACH' : 'PASS'}`
      };
    }

    function paint(index) {
      currentStep = index;
      const st = resolveVisualState(index);
      const t = TONES[st.sem];

      hiLayer.replaceChildren();
      badgeLayer.replaceChildren();

      for (const key of st.boxes) {
        const b = BOXES[key];
        hiLayer.append(
          mk('rect', {
            x: (b.x - 1.5).toFixed(1),
            y: (b.y - 1.5).toFixed(1),
            width: (b.w + 3).toFixed(1),
            height: (b.h + 3).toFixed(1),
            rx: 3,
            fill: t.fill,
            stroke: t.stroke,
            'stroke-width': 1.8
          })
        );
      }

      if (st.k >= 1 && st.activeMode === 'routine') {
        hiLayer.append(
          mk('path', {
            d: 'M305.8,28.0 V11.2 H124.7 V28.0',
            fill: 'none',
            stroke: t.stroke,
            'stroke-width': 1.8,
            'stroke-dasharray': '4 2.5'
          })
        );
      }

      tok.setAttribute('cx', st.tok[0].toFixed(1));
      tok.setAttribute('cy', st.tok[1].toFixed(1));
      tok.setAttribute('fill', t.stroke);

      badgeLayer.append(
        mk('rect', {
          x: '0.5',
          y: '90.0',
          width: '84.5',
          height: '18.5',
          rx: '3',
          fill: t.pillBg,
          stroke: t.stroke,
          'stroke-width': '1.2'
        }),
        mk(
          'text',
          {
            x: '42.75',
            y: '101.6',
            'text-anchor': 'middle',
            'font-size': '5.7',
            'font-weight': '700',
            fill: t.pillFg
          },
          st.pill
        )
      );

      setFocus(...st.focus);

      liveStrip.innerHTML = `
        <span>Quarter <strong>k = ${st.k}</strong></span>
        <span>Policy <strong>${st.activeMode === 'sampled' ? 'Marginal sample (α = 0.90)' : 'Approved-only (α = 1.10)'}</strong></span>
        <span class="${st.breached ? 'is-breach' : 'is-pass'}">TPR gap <strong>${st.gap.toFixed(2)} pp</strong> (${st.breached ? '> 5.00 BREACH' : '≤ 5.00 PASS'})</span>
      `;

      const cells = Array.from({ length: 7 }, (_, q) => {
        const g = gapAt(st.alpha, q);
        const over = g > GATE_PP;
        const cur = q === st.k;
        return `<div class="v1-cf-q ${cur ? 'is-current' : ''} ${over ? 'is-breach' : ''}">
          <span>Q${q}</span>
          <strong>${g.toFixed(2)}</strong>
        </div>`;
      }).join('');

      ledger.innerHTML = `
        <div class="v1-cf-summary">
          <div class="v1-cf-stat">
            <span>Feedback Mode & Fitted Factor</span>
            <strong>${st.activeMode === 'sampled' ? 'Marginal Sampling (α = 0.90)' : 'Approved-Only Stream (α = 1.10)'}</strong>
          </div>
          <div class="v1-cf-stat ${st.breached ? 'is-breach' : 'is-pass'}">
            <span>Quarter k = ${st.k} TPR Disparity (5.00 pp Gate)</span>
            <strong>${st.gap.toFixed(2)} pp · ${st.breached ? 'BREACH (> 5.00 pp)' : 'PASS (≤ 5.00 pp)'}</strong>
          </div>
        </div>
        <div class="v1-cf-strip" aria-label="Quarterly TPR disparity from Q0 to Q6">${cells}</div>
      `;

      readout.textContent =
        st.activeMode === 'sampled'
          ? st.k === 0
            ? 'At launch (k = 0), TPR disparity across qualified applicants starts at 3.00 pp while loans issued to sampled marginal applicants gather follow-up repayment labels.'
            : `Projected Δ(${st.k}) = 3.00 × 0.90^${st.k} = ${st.gap.toFixed(2)} pp: observing repayment on loans issued to sampled marginal applicants damps disparity if α = 0.90 holds (refit α at each audit).`
          : `Projected Δ(${st.k}) = 3.00 × 1.10^${st.k} = ${st.gap.toFixed(2)} pp · ${
              st.breached
                ? 'Crossed 5.00 pp release threshold (crossing k* = 5.36 → quarter 6).'
                : `Remaining headroom before 5.00 pp breach: ${(GATE_PP - st.gap).toFixed(2)} pp.`
            }`;

      root.dataset.step = String(index);
      root.dataset.quarter = String(st.k);
      root.dataset.policy = st.activeMode;
      root.dataset.gapPp = st.gap.toFixed(2);
    }

    player = window.MLSysOriginalPlayer.create({
      root,
      outer: context.outer,
      layout: 'compact',
      title: 'Why can a model that passes its 5.00 pp fairness gate at launch breach it after 6 quarters?',
      intro:
        'Trace how censored denial outcomes amplify a 3.00 pp launch gap past the 5.00 pp release threshold by quarter 6 unless marginal sampling intervenes.',
      scope:
        'Modeled closed-loop disparity recurrence Δ(k) = Δ(0)·α^k from mlsysim Scenarios.CreditServiceBiasFeedback (BiasFeedbackLoop): launch TPR gap Δ(0) = 3.00 pp, release threshold 5.00 pp, approved-only fitted factor α = 1.10 (next audit 3.30 pp, breaching at k = 6 with 5.31 pp), and declared marginal-sampling factor α = 0.90 (1.59 pp at k = 6). Local constant-multiplier geometric projection; refitting is required at each audit.',
      viewControls,
      steps,
      render(i, { stage, details }) {
        if (!canvas.isConnected) stage.append(canvas, liveStrip);
        if (details && !ledger.isConnected) details.append(ledger, readout);
        paint(i);
      },
      transition({ from, to, onFrame }) {
        if (Math.abs(to - from) !== 1) return;
        const a = resolveVisualState(from).tok;
        const b = resolveVisualState(to).tok;
        onFrame((p) => {
          tok.setAttribute('cx', (a[0] + (b[0] - a[0]) * p).toFixed(1));
          tok.setAttribute('cy', (a[1] + (b[1] - a[1]) * p).toFixed(1));
        });
      }
    });
    return player;
  };
})();
