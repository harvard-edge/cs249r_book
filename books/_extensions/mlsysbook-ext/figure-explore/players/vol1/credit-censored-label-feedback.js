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
      'The audit samples from all denials in each group. The retraining comparison uses a separate sample of denials near the cutoff.'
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
      { k: 0, defMode: 'routine', pill: 'k = 0 · 3.00 pp', sem: 'pass' },
      { k: 0, defMode: 'routine', pill: 'Denied: no outcome', sem: 'censor' },
      { k: 1, defMode: 'routine', pill: 'k = 1 · 3.30 pp (α = 1.10)', sem: 'warn' },
      { k: 4, defMode: 'routine', pill: 'k = 4 · 4.39 pp (< 5.00)', sem: 'warn' },
      { k: 6, defMode: 'routine', pill: 'k = 6 · 5.31 pp projected', sem: 'breach' },
      { k: 6, defMode: 'sampled', pill: 'k = 6 · 1.59 pp projected', sem: 'sampled' }
    ];

    const STEPS_BY_POLICY = {
      step: [
        {
          label: 'Launch below the 5.00 pp limit (k = 0, 3.00 pp)',
          description:
            'The launch gap in true positive rates (TPR) between the two groups is 3.00 percentage points (pp). The limit is 5.00 pp. Routine records cover only approved loans.'
        },
        {
          label: 'Trace the missing repayment labels',
          description:
            'A routine denial leaves repayment unobserved. The independent audit samples from all denials in each group, issues loans, and follows repayment.'
        },
        {
          label: 'Fit α = 1.10 at first audit (k = 1, 3.30 pp)',
          description:
            'After one retraining on approved loans alone, the audit estimates a 3.30 pp gap. It combines routine records with sampled outcomes, weighting each repayment by the inverse of its selection probability. The fitted factor is 3.30 ÷ 3.00 = 1.10.'
        },
        {
          label: 'Project the gap through year 1 (k = 4)',
          description:
            'If the factor stays at 1.10, the projected gap rises to 3.63 pp in quarter 2, 3.99 pp in quarter 3, and 4.39 pp in quarter 4.'
        },
        {
          label: 'Project a breach in quarter 6 (5.31 pp)',
          description:
            'At α = 1.10, the projected gap rises from 4.83 pp in quarter 5 to 5.31 pp in quarter 6. The projection crosses the 5.00 pp limit even with no change to the code.'
        },
        {
          label: 'Compare retraining with marginal loans (1.59 pp)',
          description:
            'For retraining, the team issues loans to a small random sample of applicants denied near the cutoff. If the refitted factor falls to 0.90 and holds, the projected gap at quarter 6 is 1.59 pp. The audit still samples from all denials in each group.'
        }
      ],
      routine: [
        {
          label: 'Start with approved loans only (k = 0, 3.00 pp)',
          description:
            'At launch, the 3.00 pp TPR gap is below the 5.00 pp limit. Routine retraining uses only approved loans.'
        },
        {
          label: 'Trace the missing repayment labels',
          description:
            'Routine denials supply no repayment labels. The independent audit samples from all denials in each group, issues loans, and follows repayment.'
        },
        {
          label: 'Estimate 3.30 pp at quarter 1 (α = 1.10)',
          description:
            'The audit combines routine records with repayment outcomes from a random sample of all denials in each group. Accounting for selection probabilities gives an estimated gap of 3.30 pp and a fitted factor of 3.30 ÷ 3.00 = 1.10.'
        },
        {
          label: 'Project 4.39 pp by year 1 (k = 4, still < 5.00)',
          description:
            'Holding the fitted factor fixed gives a projected gap of 3.00 × 1.10^4 = 4.39 pp after four quarters.'
        },
        {
          label: 'Project a breach in quarter 6 (5.31 pp)',
          description:
            'If α stays at 1.10, the projected gap rises from 4.83 pp in quarter 5 to 5.31 pp in quarter 6, above the 5.00 pp limit.'
        },
        {
          label: 'Check the projected breach against the audit',
          description:
            'The projection calls for another audit. To establish a breach, the confidence interval for the latest gap must lie entirely above 5.00 pp.'
        }
      ],
      sampled: [
        {
          label: 'Start with marginal sampling (3.00 pp)',
          description:
            'The launch gap is still 3.00 pp. The team plans to add repayment outcomes from a small sample of denials near the cutoff to the training data.'
        },
        {
          label: 'Sample marginal denials for retraining',
          description:
            'The lender randomly selects applicants denied near the cutoff, issues loans, and follows repayment. The independent audit still draws from all denials in each group.'
        },
        {
          label: 'Project 2.70 pp at quarter 1 (α = 0.90)',
          description:
            'Retraining now uses the additional repayment records. If the full audit gives a refitted factor of 0.90, the projected gap falls from 3.00 pp to 2.70 pp after one quarter.'
        },
        {
          label: 'Project 1.97 pp through year 1 (k = 4)',
          description:
            'If α stays at 0.90, the projected gap falls to 2.43 pp in quarter 2, 2.19 pp in quarter 3, and 1.97 pp in quarter 4.'
        },
        {
          label: 'Compare quarter 6 projections',
          description:
            'At quarter 6, the projected gap is 1.59 pp with α = 0.90 and 5.31 pp with α = 1.10. Only the second projection exceeds the 5.00 pp limit.'
        },
        {
          label: 'Refit α at each audit',
          description:
            'The marginal sample leaves other denials unobserved. The team refits α at each full audit. A confidence interval for the change must lie entirely above zero to establish growth.'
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
        new Option('Approved loans only (α = 1.10)', 'routine'),
        new Option('Marginal loans added (if α = 0.90)', 'sampled')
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
          pill: `k = 0 · 3.00 pp`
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
          pill: activeMode === 'sampled' ? 'Sampled loans issued' : 'Denied: no outcome'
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
          pill: `k = ${k} · ${gap.toFixed(2)} pp projected`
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
            : `k = ${k} · ${gap.toFixed(2)} pp projected`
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
        <span>Policy <strong>${st.activeMode === 'sampled' ? 'Marginal loans added (if α = 0.90)' : 'Approved-only (α = 1.10)'}</strong></span>
        <span class="${st.breached ? 'is-breach' : 'is-pass'}">${st.k > 1 || st.activeMode === 'sampled' && st.k > 0 ? 'Projected' : 'Estimated'} TPR gap <strong>${st.gap.toFixed(2)} pp</strong> (${st.breached ? '> 5.00' : '≤ 5.00'})</span>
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
            <span>Retraining policy and assumed factor</span>
            <strong>${st.activeMode === 'sampled' ? 'Marginal loans added (if α = 0.90)' : 'Approved-Only Stream (α = 1.10)'}</strong>
          </div>
          <div class="v1-cf-stat ${st.breached ? 'is-breach' : 'is-pass'}">
            <span>Quarter ${st.k} gap (5.00 pp limit)</span>
            <strong>${st.gap.toFixed(2)} pp · ${st.breached ? 'above limit' : 'within limit'}</strong>
          </div>
        </div>
        <div class="v1-cf-strip" aria-label="Launch gap and quarterly projections through Q6">${cells}</div>
      `;

      readout.textContent =
        st.activeMode === 'sampled'
          ? st.k === 0
            ? 'The launch gap is 3.00 pp. The team will follow repayment on the marginal loans for retraining.'
            : `Projected Δ(${st.k}) = 3.00 × 0.90^${st.k} = ${st.gap.toFixed(2)} pp: the estimate assumes α = 0.90. The team refits α using the full audit.`
          : `${st.k === 0 ? 'Launch' : st.k === 1 ? 'Audit estimate' : 'Projected'} Δ(${st.k}) = 3.00 × 1.10^${st.k} = ${st.gap.toFixed(2)} pp · ${
              st.breached
                ? 'The first projected quarterly breach occurs in quarter 6. The audit must establish whether the gap exceeds the limit.'
                : `Distance to the 5.00 pp limit: ${(GATE_PP - st.gap).toFixed(2)} pp.`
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
      title: 'How can the TPR gap exceed the 5.00 pp limit after 6 quarters?',
      intro:
        'Compare the projected TPR gaps after 6 quarters when retraining uses approved loans alone or also includes a sample of marginal denials.',
      scope:
        'The independent audit samples at random from all denials in each group. It issues the sampled loans, follows repayment, and combines the results with routine records using the sampling probabilities. A separate retraining policy samples only denials near the cutoff. That sample cannot estimate the whole group’s rate on its own. Each projection holds the fitted factor fixed. The team refits it at each audit.',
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
