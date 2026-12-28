/* Original-artwork Explore mechanism: Vol II Ch 15 Prefill vs. Decode Weight Reuse & Energy. */
(() => {
  'use strict';
  window.MLSysFigureLessons = window.MLSysFigureLessons || {};
  window.MLSysFigureLessons['original-v2-prefill-decode-energy'] = async (root, context) => {
    if (!context.verifiedArtwork || !window.MLSysOriginalPlayer) {
      throw new Error('Verified original artwork and shared player required');
    }
    const svg = context.verifiedArtwork.cloneNode(true);
    const NS = 'http://www.w3.org/2000/svg';
    const vb = svg.viewBox.baseVal;
    const W = vb.width;
    const H = vb.height;
    if (!W || !H) throw new Error('Prefill-decode energy SVG viewBox required');

    root.classList.add('mlsys-original-v2-prefill-decode-energy');
    if (!svg.getAttribute('font-family')) {
      svg.setAttribute('font-family', 'Helvetica Neue, Helvetica, Arial, sans-serif');
    }
    svg.setAttribute('role', 'img');
    svg.setAttribute(
      'aria-label',
      'Prefill weight broadcast across 8 prompt tokens contrasted with autoregressive decode batching across 1 to 16 active sequences and per-sequence KV-cache reads.'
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
      d: 'M16,12h720v316h-720z',
      fill: 'none',
      stroke: 'none',
      'data-mlsys-focus': ''
    });
    const laneLayer = mk('g', { class: 'v2-pde-lanes' });
    const hiLayer = mk('g', { class: 'v2-pde-hi' });
    const tokLayer = mk('g', { class: 'v2-pde-tok' });
    overlay.append(focusGuard, laneLayer, hiLayer, tokLayer);

    const setFocus = (x, y, w, h) => {
      const fx = Math.max(vb.x + 10, x);
      const fy = Math.max(vb.y + 10, y);
      const fw = Math.min(vb.x + W - 10 - fx, w);
      const fh = Math.min(vb.y + H - 10 - fy, h);
      focusGuard.setAttribute(
        'd',
        `M${fx.toFixed(1)},${fy.toFixed(1)}h${Math.max(30, fw).toFixed(1)}v${Math.max(30, fh).toFixed(1)}h-${Math.max(30, fw).toFixed(1)}z`
      );
    };

    const STEP_CONFIG = [
      { panel: 'prefill', B: 4, showKv: false, focus: [16, 12, 348, 316], tok: [204, 152] },
      { panel: 'decode', B: 1, showKv: false, focus: [386, 12, 348, 316], tok: [478, 152] },
      { panel: 'decode', B: 4, showKv: false, focus: [386, 12, 348, 316], tok: [510, 152] },
      { panel: 'decode', B: 4, showKv: true, focus: [386, 12, 348, 316], tok: [510, 243] },
      { panel: 'decode', B: 8, showKv: true, focus: [386, 12, 348, 316], tok: [574, 152] },
      { panel: 'both', B: 16, showKv: true, focus: [16, 12, 720, 316], tok: [590, 96] }
    ];

    const DEFAULT_STEPS = [
      {
        label: 'Broadcast weights in Prefill (8 tokens)',
        description:
          'During prefill, one 320 pJ FP16 weight fetch (2 bytes at 160 pJ/byte) fans out across the 8 shown prompt positions at once, lowering weight movement to 320 ÷ 8 = 40.0 pJ per parameter per token alongside 20.0 pJ of arithmetic (2 FLOPs at 10 pJ/FLOP).'
        },
      {
        label: 'Drop to batch-1 Decode (320 vs. 20 pJ)',
        description:
          'Autoregressive decoding generates 1 new token per sequence: at batch B = 1, 7 of the 8 drawn lanes sit idle (1 FLOP/byte), so streaming the same weight costs 320.0 pJ for 20.0 pJ of arithmetic (16× the arithmetic cost, 94.1% of weights + compute).'
      },
      {
        label: 'Share weights across B = 4 sequences',
        description:
          'Batching B = 4 active sequences reuses each weight load 4 times (4 FLOP/byte), cutting weight-movement energy fourfold to 320 ÷ 4 = 80.0 pJ per parameter per token (80.0% of weights + compute, with 4 lanes idle).'
      },
      {
        label: 'Add private KV-cache reads per sequence',
        description:
          'Unlike shared weights, each of the B = 4 active sequences must also read its own growing blue KV-cache column on every decode step, adding unshared memory-movement energy that batching cannot amortize across requests.'
      },
      {
        label: 'Fill all 8 drawn lanes (40.0 pJ move)',
        description:
          'At B = 8 active sequences (8 FLOP/byte), all 8 drawn compute lanes stay occupied and weight movement drops to 40.0 pJ per parameter per token (2.0× the 20.0 pJ arithmetic cost, 66.7% of weights + compute).'
      },
      {
        label: 'Reach B = 16 crossover (16 FLOP/byte)',
        description:
          'Weight movement (320 ÷ 16 = 20.0 pJ) matches arithmetic (20.0 pJ) at batch B = 16 (2 sequences per drawn lane, 50.0% of weights + compute), though private KV-cache reads still add memory energy and cap batch growth under latency targets.'
      }
    ];

    function buildOverrideSteps(B) {
      const move = (320 / B).toFixed(1);
      const share = ((100 * (320 / B)) / (320 / B + 20)).toFixed(1);
      const ratio = (320 / B / 20).toFixed(1);
      const idle = Math.max(0, 8 - B);
      return [
        {
          label: `Compare Prefill (8 tokens) with B = ${B}`,
          description: `Prefill shares one 320 pJ weight fetch across 8 prompt tokens (40.0 pJ vs. 20 pJ arithmetic), whereas pinned Decode batch B = ${B} spends ${move} pJ on weight movement (${share}% of weights + compute; batch-1 baseline is 320 pJ, crossover is batch 16).`
        },
        {
          label: `Inspect Decode weight share at B = ${B}`,
          description: `At pinned Decode batch B = ${B} (${B} FLOP/byte), each 320 pJ FP16 weight fetch divides across ${B} sequence${B === 1 ? '' : 's'} for ${move} pJ per parameter per token (${ratio}× the 20 pJ arithmetic cost, vs. 16× at batch 1 and 1.0× at batch 16).`
        },
        {
          label: `Check lane occupancy at B = ${B}`,
          description:
            B <= 8
              ? `Decode batch B = ${B} occupies ${B} of the 8 drawn compute lanes (${idle} lane${idle === 1 ? '' : 's'} idle), spending ${move} pJ on weight movement and 20.0 pJ on arithmetic (${share}% weight share).`
              : `Decode batch B = 16 runs 2 active sequences across each of the 8 drawn lanes, lowering weight movement from 320 pJ (batch 1) to 20.0 pJ to match 20.0 pJ arithmetic.`
        },
        {
          label: `Account for ${B} private KV-cache columns`,
          description: `While the 320 pJ weight read amortizes across all B = ${B} active sequence${B === 1 ? '' : 's'} (${move} pJ each), every active sequence still streams its own private KV-cache history on each step above the 20 pJ arithmetic floor.`
        },
        {
          label: `Compare B = ${B} against 8-lane reuse`,
          description: `Pinned batch B = ${B} achieves ${B} FLOP/byte (${move} pJ weight move, ${share}% share), compared with 8 FLOP/byte (40.0 pJ) when 1 sequence fills each of the 8 drawn lanes and 16 FLOP/byte at batch 16.`
        },
        {
          label: `Benchmark B = ${B} against B = 16 parity`,
          description:
            B === 16
              ? 'At B = 16 (16 FLOP/byte), weight movement (20.0 pJ) equals arithmetic (20.0 pJ) compared with 320 pJ at batch 1 and 40.0 pJ across 8 tokens, while private KV-cache reads continue adding memory energy.'
              : `At B = ${B}, weight movement (${move} pJ) remains ${ratio}× the 20 pJ arithmetic energy; reaching 1.0× parity requires scaling from batch 1 (320 pJ) and 8-token reuse (40.0 pJ) up to B = 16.`
        }
      ];
    }

    const steps = DEFAULT_STEPS.map((s) => ({ ...s }));
    let batchOverride = null;
    let currentStep = 0;
    let player = null;

    function syncSteps() {
      const src = batchOverride === null ? DEFAULT_STEPS : buildOverrideSteps(batchOverride);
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
      wrap.className = 'v2-pde-ctrl';
      wrap.textContent = 'Decode batch B ';
      const sel = document.createElement('select');
      sel.setAttribute('aria-label', 'Decode batch B');
      sel.append(
        new Option('Follow step sequence', 'step'),
        new Option('B = 1 (320 pJ move · 94.1%)', '1'),
        new Option('B = 4 (80 pJ move · 80.0%)', '4'),
        new Option('B = 8 (40 pJ move · 66.7%)', '8'),
        new Option('B = 16 crossover (20 pJ · 50.0%)', '16')
      );
      sel.addEventListener('change', () => {
        batchOverride = sel.value === 'step' ? null : Number(sel.value);
        syncSteps();
        if (player) player.go(currentStep);
        else paint(currentStep);
      });
      wrap.append(sel);
      return wrap;
    })();

    const tok = mk('circle', {
      r: 5.5,
      fill: '#006395',
      stroke: '#ffffff',
      'stroke-width': 1.8,
      'data-motion-object': 'true'
    });
    tokLayer.append(tok);

    const canvas = document.createElement('div');
    canvas.className = 'v2-pde-canvas';
    canvas.tabIndex = 0;
    canvas.setAttribute('aria-label', 'Prefill and decode weight-reuse diagram with live energy split.');
    canvas.append(svg);

    const liveStrip = document.createElement('div');
    liveStrip.className = 'v2-pde-strip';
    const meters = document.createElement('div');
    meters.className = 'v2-pde-meters';
    const readout = document.createElement('p');
    readout.className = 'v2-pde-readout';

    function tokenPosFor(index) {
      const cfg = STEP_CONFIG[index];
      const activeB = batchOverride ?? cfg.B;
      if (batchOverride === null && index === 0) return [204, 152];
      if (index === 5) return [590, 96];
      const laneIdx = Math.min(Math.max(0, activeB - 1), index === 4 ? 3 : index >= 2 ? 1 : 0);
      const cx = 466 + 32 * laneIdx + 12;
      return [cx, index === 3 ? 243 : 152];
    }

    function drawDecodeLanes(activeLanes, highlightKv) {
      laneLayer.append(mk('rect', { x: 462, y: 95, width: 262, height: 207, fill: '#f8fafc' }));
      const shown = Math.min(8, activeLanes);
      for (let j = 0; j < 8; j += 1) {
        const lx = 466 + 32 * j;
        const cx = lx + 12;
        if (j < shown) {
          laneLayer.append(
            mk('line', { x1: 590, y1: 94, x2: cx, y2: 140, stroke: '#006395', 'stroke-width': 1.2 }),
            mk('rect', { x: lx, y: 140, width: 24, height: 24, fill: '#FCE4CC', stroke: '#E67817', 'stroke-width': 1.3 }),
            mk('line', { x1: cx, y1: 180, x2: cx, y2: 164, stroke: '#94a3b8', 'stroke-width': 1 }),
            mk('rect', { x: lx, y: 180, width: 24, height: 20, fill: '#D4EFDF', stroke: '#008F45', 'stroke-width': 1.1 })
          );
          for (let r = 0; r < 6; r += 1) {
            laneLayer.append(
              mk('rect', {
                x: lx,
                y: 204 + 16 * r,
                width: 24,
                height: 14,
                fill: '#D1E6F3',
                'fill-opacity': highlightKv ? '1' : '0.72',
                stroke: '#006395',
                'stroke-width': highlightKv ? 1.6 : 0.8
              })
            );
          }
        } else {
          laneLayer.append(
            mk('rect', {
              x: lx,
              y: 140,
              width: 24,
              height: 24,
              fill: '#ffffff',
              stroke: '#94a3b8',
              'stroke-width': 1,
              'stroke-dasharray': '3,2'
            })
          );
        }
      }
      if (shown < 8) {
        const idleMid = (466 + 32 * shown + 466 + 32 * 7 + 24) / 2;
        laneLayer.append(
          mk('text', { x: idleMid.toFixed(1), y: 132, 'text-anchor': 'middle', 'font-size': '12', fill: '#475569' }, 'idle')
        );
      }
      if (shown <= 4) {
        const labelX = 466 + 32 * shown + 6;
        laneLayer.append(
          mk('text', { x: labelX + 6, y: 195, 'font-size': '12.2', fill: '#008F45' }, 'new token'),
          mk('path', { d: `M${labelX},204 h6 v94 h-6`, fill: 'none', stroke: '#666666', 'stroke-width': 1 }),
          mk('text', { x: labelX + 12, y: 256, 'font-size': '12.2', fill: '#006395' }, 'KV cache'),
          mk('text', { x: labelX + 12, y: 272, 'font-size': '12.2', fill: '#006395' }, 'read each step')
        );
      } else {
        // Compact left-gutter labels when all 8 lanes are occupied (B = 8 or 16)
        laneLayer.append(
          mk('text', { x: 458, y: 194, 'text-anchor': 'end', 'font-size': '10.8', 'font-weight': '600', fill: '#008F45' }, 'new tok'),
          mk('text', { x: 458, y: 252, 'text-anchor': 'end', 'font-size': '10.8', 'font-weight': '600', fill: '#006395' }, 'KV cache')
        );
      }
    }

    function paint(index) {
      currentStep = index;
      const cfg = STEP_CONFIG[index];
      const isPurePrefill = batchOverride === null && cfg.panel === 'prefill';
      const activeB = batchOverride ?? cfg.B;
      const activePanel = batchOverride !== null && cfg.panel === 'prefill' ? 'both' : cfg.panel;

      laneLayer.replaceChildren();
      hiLayer.replaceChildren();

      drawDecodeLanes(activeB, cfg.showKv);

      laneLayer.append(
        mk('rect', { x: 416, y: 304, width: 288, height: 18, fill: '#f8fafc' }),
        mk(
          'text',
          { x: 560, y: 317, 'text-anchor': 'middle', 'font-size': '12', 'font-weight': '700', fill: '#0f172a' },
          activeB > 8
            ? `B = ${activeB} active sequences (2 per drawn lane)`
            : `B = ${activeB} active sequence${activeB === 1 ? '' : 's'} (${Math.max(0, 8 - activeB)} of 8 lanes idle)`
        )
      );

      if (activePanel === 'prefill' || activePanel === 'both') {
        hiLayer.append(
          mk('rect', {
            x: 20,
            y: 16,
            width: 340,
            height: 308,
            rx: 4,
            fill: 'none',
            stroke: '#008F45',
            'stroke-width': 2.4
          }),
          mk('rect', {
            x: 68,
            y: 282,
            width: 244,
            height: 24,
            rx: 3,
            fill: '#D4EFDF',
            stroke: '#008F45',
            'stroke-width': 1.4
          }),
          mk(
            'text',
            { x: 190, y: 298, 'text-anchor': 'middle', 'font-size': '11.2', 'font-weight': '700', fill: '#0B532B' },
            '8 tokens share 320 pJ → 40.0 pJ/param/tok'
          )
        );
      }

      if (activePanel === 'decode' || activePanel === 'both') {
        const wMove = 320.0 / activeB;
        const share = (100 * wMove) / (wMove + 20.0);
        hiLayer.append(
          mk('rect', {
            x: 390,
            y: 16,
            width: 340,
            height: 308,
            rx: 4,
            fill: 'none',
            stroke: activeB >= 16 ? '#008F45' : '#006395',
            'stroke-width': 2.4
          }),
          mk('rect', {
            x: 398,
            y: 57,
            width: 116,
            height: 38,
            rx: 3,
            fill: activeB === 1 ? '#F5D2D5' : '#D1E6F3',
            stroke: activeB === 1 ? '#CB202D' : '#006395',
            'stroke-width': 1.4
          }),
          mk(
            'text',
            {
              x: 456,
              y: 73,
              'text-anchor': 'middle',
              'font-size': '11.2',
              'font-weight': '700',
              fill: activeB === 1 ? '#8B131D' : '#003F5F'
            },
            `${wMove.toFixed(1)} pJ move`
          ),
          mk(
            'text',
            {
              x: 456,
              y: 88,
              'text-anchor': 'middle',
              'font-size': '10.4',
              'font-weight': '700',
              fill: activeB === 1 ? '#8B131D' : '#003F5F'
            },
            `${share.toFixed(1)}% for weights`
          )
        );
      }

      const tp = tokenPosFor(index);
      tok.setAttribute('cx', String(tp[0]));
      tok.setAttribute('cy', String(tp[1]));
      tok.setAttribute('fill', isPurePrefill || activeB >= 16 ? '#008F45' : '#006395');
      setFocus(...(activePanel === 'both' ? [16, 12, 720, 316] : cfg.focus));

      const denomCount = isPurePrefill ? 8 : activeB;
      const movePj = 320.0 / denomCount;
      const compPj = 20.0;
      const totalPj = movePj + compPj;
      const movePct = (100 * movePj) / totalPj;
      const compPct = 100 - movePct;
      const phaseLabel = isPurePrefill ? 'Prefill (8 prompt tokens)' : `Decode B = ${activeB}`;

      liveStrip.innerHTML = `
        <span><strong>${phaseLabel}</strong> (${denomCount} FLOP/byte)</span>
        <span>Per parameter per token, excluding KV traffic</span>
        <span>Weights <strong>${movePj.toFixed(1)} pJ</strong> (${movePct.toFixed(1)}%)</span>
        <span>Compute <strong>20.0 pJ</strong> (${compPct.toFixed(1)}%)</span>
      `;

      meters.innerHTML = `
        <div class="v2-pde-card">
          <div class="v2-pde-head">
            <span>${isPurePrefill ? 'Prefill Weight Movement (320 pJ ÷ 8 tokens)' : `Decode Weight Movement (320 pJ ÷ ${activeB})`}</span>
            <strong>${movePj.toFixed(1)} pJ (${movePct.toFixed(1)}%)</strong>
          </div>
          <div class="v2-pde-bar"><div class="v2-pde-fill is-move" style="width:${movePct.toFixed(1)}%"></div></div>
        </div>
        <div class="v2-pde-card">
          <div class="v2-pde-head">
            <span>Arithmetic Energy (2 FLOPs × 10 pJ/FLOP)</span>
            <strong>${compPj.toFixed(1)} pJ (${compPct.toFixed(1)}%)</strong>
          </div>
          <div class="v2-pde-bar"><div class="v2-pde-fill is-comp" style="width:${compPct.toFixed(1)}%"></div></div>
        </div>
      `;

      readout.textContent = isPurePrefill
        ? 'Prefill weight intensity: 8 FLOP/byte across the 8 shown prompt positions vs. 16 FLOP/byte crossover · Weight movement / Arithmetic = 2.0×.'
        : `Decode weight intensity: ${activeB} FLOP/byte vs. 16 FLOP/byte crossover · Weight movement / Arithmetic = ${(movePj / compPj).toFixed(1)}× (private KV-cache reads add per-sequence memory energy).`;

      root.dataset.step = String(index);
      root.dataset.batchSize = String(denomCount);
      root.dataset.moveSharePct = movePct.toFixed(1);
    }

    player = window.MLSysOriginalPlayer.create({
      root,
      outer: context.outer,
      layout: 'compact',
      title: 'Why does small-batch decoding spend far more energy moving weights than computing on them?',
      intro:
        'In this DRAM model, moving one weight costs 320 pJ. Each token uses that weight for 20 pJ of arithmetic. A decode batch of 16 shares the read across 16 tokens.',
      scope:
        'Modeled per-parameter dynamic energy from mlsysim Scenarios.BatchOneDecodeWeightEnergy (DecodeEnergySplit): FP16 weights (2 bytes at 160 pJ/byte off-package DRAM reference = 320 pJ per weight fetch) and 2 FLOPs per parameter per token (at 10 pJ/FLOP = 20 pJ arithmetic), giving a 16 FLOP/byte energy crossover at batch B = 16. At the chapter’s HBM2 rate, fetching the same weight costs 63.52 pJ. The displayed split uses off-package DRAM and excludes KV-cache reads.',
      viewControls,
      steps,
      render(i, { stage, details }) {
        if (!canvas.isConnected) stage.append(canvas, liveStrip);
        if (details && !meters.isConnected) details.append(meters, readout);
        paint(i);
      },
      transition({ from, to, onFrame }) {
        if (Math.abs(to - from) !== 1) return;
        const a = tokenPosFor(from);
        const b = tokenPosFor(to);
        onFrame((p) => {
          tok.setAttribute('cx', (a[0] + (b[0] - a[0]) * p).toFixed(1));
          tok.setAttribute('cy', (a[1] + (b[1] - a[1]) * p).toFixed(1));
        });
      }
    });
    return player;
  };
})();
