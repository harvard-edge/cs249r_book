/* Original-artwork Explore mechanism: Vol I Ch 2 Smart Doorbell Constraint Scorecard. */
(() => {
  'use strict';
  window.MLSysFigureLessons = window.MLSysFigureLessons || {};
  window.MLSysFigureLessons['original-v1-doorbell-scorecard'] = async (root, context) => {
    if (!context.verifiedArtwork || !window.MLSysOriginalPlayer) {
      throw new Error('Verified original artwork and shared player required');
    }
    const svg = context.verifiedArtwork.cloneNode(true);
    const NS = 'http://www.w3.org/2000/svg';
    const vb = svg.viewBox.baseVal;
    const W = vb.width;
    const H = vb.height;
    if (!W || !H) throw new Error('Original doorbell scorecard viewBox required');

    root.classList.add('mlsys-original-v1-doorbell-scorecard');
    if (!svg.getAttribute('font-family')) {
      svg.setAttribute('font-family', 'Helvetica Neue, Helvetica, Arial, sans-serif');
    }
    svg.setAttribute('role', 'img');
    svg.setAttribute(
      'aria-label',
      'Why does the smart doorbell pass a 200 ms budget yet fail a 50 ms responsive chime?'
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

    // Normalized axes derived from verified PNG pixel borders (1492x820 -> scales cleanly to 600 DPI).
    const uScale = W / 1492;
    const x0 = W * (301 / 1492);
    const dx = W * (457.4257 / 1492);
    const X = (u) => x0 + dx * u;
    const yPlotTop = H * (24 / 820);
    const yPlotBot = H * (689 / 820);
    const yLatTop = H * (129 / 820);
    const yLatBot = H * (248 / 820);
    const yFlashTop = H * (465 / 820);
    const yFlashBot = H * (584 / 820);

    const focusGuard = mk('path', {
      d: `M${(W * 0.08).toFixed(1)},${(H * 0.08).toFixed(1)}h${(W * 0.84).toFixed(1)}v${(H * 0.84).toFixed(1)}h-${(W * 0.84).toFixed(1)}z`,
      fill: 'none',
      stroke: 'none',
      'data-mlsys-focus': ''
    });
    const dynamicLayer = mk('g', { class: 'v1-db-layer' });
    overlay.append(focusGuard, dynamicLayer);

    const FLASH_UTIL = 0.5 / 4.194304;
    const LATENCY_MS = 101.0;

    const DEFAULT_STEPS = [
      {
        label: 'Read the saturation line at 1.0',
        description:
          'Each bar shows demand divided by supply. A bar that extends past the dashed line at 1.0 exceeds its budget.'
      },
      {
        label: 'Pass ESP32-S3 flash at 11.9%',
        description:
          'The flash check covers static storage: 250k 16-bit (FP16) weights occupy 0.50 MB of the ESP32-S3 4 MiB (4.19 MB) flash budget (11.9% utilization, PASS), while 512 KiB of SRAM must still be checked for live activations.'
      },
      {
        label: 'Compute iron-law latency (101.0 ms)',
        description:
          'At the FP32 rate of 0.25 GFLOP/s, 25 MFLOPs take an estimated 100.0 ms. Memory transfers overlap the arithmetic. Fixed overhead adds 1.0 ms.'
      },
      {
        label: 'Clear the canonical 200 ms budget at 50.5%',
        description:
          'The estimate uses 50.5% of the 200 ms budget. Sensor acquisition and other work must fit in the remaining 99 ms.'
      },
      {
        label: 'Tighten the deadline to 50 ms (202.0%)',
        description:
          'The same 101.0 ms estimate now takes 202.0% of the 50 ms budget. The arithmetic alone exceeds the deadline. Flash use stays at 11.9%.'
      }
    ];

    function buildOverrideSteps(slaMs) {
      const utilPct = ((LATENCY_MS / slaMs) * 100).toFixed(1);
      const pass = LATENCY_MS <= slaMs + 1e-6;
      const verdict = pass ? 'PASS' : 'FAIL';
      return [
        {
          label: `Compare the estimate with ${slaMs} ms`,
          description: `The estimate uses ${utilPct}% of the ${slaMs} ms budget. The dashed line marks the limit.`
        },
        {
          label: 'Pass ESP32-S3 flash at 11.9%',
          description: `Changing the latency deadline to ${slaMs} ms leaves static flash capacity unchanged at 0.50 MB of 4 MiB (4.19 MB = 11.9%, PASS), because storage does not depend on the deadline.`
        },
        {
          label: 'Hold estimated latency at 101.0 ms',
          description: `At the FP32 rate of 0.25 GFLOP/s, 25 MFLOPs take an estimated 100.0 ms. Fixed overhead adds 1.0 ms, bringing the estimate to 101.0 ms.`
        },
        {
          label: `Compare ${slaMs} ms (${utilPct}%) vs. 200 ms`,
          description:
            slaMs === 200
              ? 'Against the canonical 200 ms smart-doorbell deadline, 101.0 ms consumes 50.5% of the budget (49.5% headroom, PASS).'
              : slaMs === 101
                ? 'The estimate uses the full 101 ms budget. There is no time left for sensor acquisition.'
                : 'Compared with 50.5% utilization under the canonical 200 ms deadline, the pinned 50 ms chime reaches 202.0% of supply and crosses 1.0 into FAIL.'
        },
        {
          label: pass ? `Clear ${slaMs} ms budget (${verdict})` : `Breach ${slaMs} ms budget at ${utilPct}% (FAIL)`,
          description: pass
            ? `Both flash (11.9%) and latency (${utilPct}% at ${slaMs} ms) stay at or below 1.0 (PASS), whereas tightening to 50 ms reaches 202.0% and fails.`
            : 'With 1.0 ms of fixed overhead, at most 49.0 ms remain for arithmetic. The estimate requires a speedup of at least 100/49 even before sensor acquisition.'
        }
      ];
    }

    const steps = DEFAULT_STEPS.map((s) => ({ ...s }));
    let slaOverride = null;
    let currentStep = 0;
    let player = null;

    function syncSteps() {
      const src = slaOverride === null ? DEFAULT_STEPS : buildOverrideSteps(slaOverride);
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
      wrap.className = 'v1-db-sla';
      wrap.textContent = 'Latency deadline ';
      const sel = document.createElement('select');
      sel.setAttribute('aria-label', 'Latency deadline');
      sel.append(
        new Option('Follow step sequence', 'step'),
        new Option('200 ms budget (50.5% PASS)', '200'),
        new Option('101 ms limit (100.0% PASS)', '101'),
        new Option('50 ms chime (202.0% FAIL)', '50')
      );
      sel.addEventListener('change', () => {
        slaOverride = sel.value === 'step' ? null : Number(sel.value);
        syncSteps();
        if (player) player.go(currentStep);
        else paint(currentStep, currentStep, 1);
      });
      wrap.append(sel);
      return wrap;
    })();

    const STEP_SLA = [50, 200, 200, 200, 50];

    const canvas = document.createElement('div');
    canvas.className = 'v1-db-canvas';
    canvas.tabIndex = 0;
    canvas.setAttribute('aria-label', 'Smart doorbell constraint scorecard with an adjustable latency budget.');
    canvas.append(svg);

    const liveStrip = document.createElement('div');
    liveStrip.className = 'v1-db-strip';
    const statusRow = document.createElement('div');
    statusRow.className = 'v1-db-cards';
    const readout = document.createElement('p');
    readout.className = 'v1-db-readout';

    function drawPill(x, y, text, stroke, bg, fg) {
      const fs = 24 * uScale;
      const w = (text.length * 13.8 + 36) * uScale;
      const h = 42 * uScale;
      const bx = Math.max(x0 + 8 * uScale, Math.min(W - w - 42 * uScale, x - w / 2));
      dynamicLayer.append(
        mk('rect', {
          x: bx.toFixed(1),
          y: (y - h / 2).toFixed(1),
          width: w.toFixed(1),
          height: h.toFixed(1),
          rx: (6 * uScale).toFixed(1),
          fill: bg,
          stroke,
          'stroke-width': (3 * uScale).toFixed(1)
        }),
        mk(
          'text',
          {
            x: (bx + w / 2).toFixed(1),
            y: (y + fs * 0.34).toFixed(1),
            'text-anchor': 'middle',
            'font-size': fs.toFixed(1),
            'font-weight': 700,
            fill: fg
          },
          text
        )
      );
    }

    function paint(from, to, p) {
      currentStep = p < 1 ? from : to;
      const slaA = slaOverride ?? STEP_SLA[from];
      const slaB = slaOverride ?? STEP_SLA[to];
      const utilA = LATENCY_MS / slaA;
      const utilB = LATENCY_MS / slaB;
      const util = utilA + (utilB - utilA) * p;
      const activeSla = LATENCY_MS / util;
      const latPass = util <= 1.0001;

      dynamicLayer.replaceChildren();

      // Saturation gate highlight on Step 0 or when crossing 1.0 (pure Vol I base contract: BlueLine #006395 / RedLine #CB202D)
      if (currentStep === 0 || !latPass) {
        dynamicLayer.append(
          mk('line', {
            x1: X(1.0).toFixed(1),
            y1: (yPlotTop + 4 * uScale).toFixed(1),
            x2: X(1.0).toFixed(1),
            y2: (yPlotBot - 4 * uScale).toFixed(1),
            stroke: currentStep === 0 && slaOverride === null ? '#006395' : '#CB202D',
            'stroke-width': (5 * uScale).toFixed(1),
            'stroke-dasharray': `${14 * uScale} ${9 * uScale}`
          })
        );
      }

      // Flash bar highlight on Step 1 (pure Vol I GreenLine #008F45 / GreenL #D4EFDF)
      if (currentStep === 1) {
        dynamicLayer.append(
          mk('rect', {
            x: (x0 - 3 * uScale).toFixed(1),
            y: (yFlashTop - 6 * uScale).toFixed(1),
            width: (X(FLASH_UTIL) - x0 + 6 * uScale).toFixed(1),
            height: (yFlashBot - yFlashTop + 12 * uScale).toFixed(1),
            rx: (4 * uScale).toFixed(1),
            fill: 'none',
            stroke: '#008F45',
            'stroke-width': (5 * uScale).toFixed(1)
          })
        );
        drawPill(
          X(0.64),
          yFlashTop - 38 * uScale,
          'Flash PASS · 0.50 MB / 4 MiB (11.9%)',
          '#008F45',
          '#D4EFDF',
          '#0B532B'
        );
      }

      // Live active SLA gauge bar & marker over the Latency track (Steps 2–4 or custom SLA)
      if (currentStep >= 2 || slaOverride !== null) {
        const xEnd = X(Math.min(2.45, util));
        const barColor = latPass ? '#008F45' : '#CB202D';
        const pillBg = latPass ? '#D4EFDF' : '#F5D2D5';
        const pillFg = latPass ? '#0B532B' : '#8B131D';

        const gaugeH = 34 * uScale;
        dynamicLayer.append(
          mk('rect', {
            x: x0.toFixed(1),
            y: (yLatBot + 16 * uScale).toFixed(1),
            width: Math.max(4, xEnd - x0).toFixed(1),
            height: gaugeH.toFixed(1),
            rx: (4 * uScale).toFixed(1),
            fill: barColor,
            'fill-opacity': '0.9',
            stroke: '#ffffff',
            'stroke-width': (2.5 * uScale).toFixed(1)
          }),
          mk('line', {
            x1: xEnd.toFixed(1),
            y1: (yLatTop - 12 * uScale).toFixed(1),
            x2: xEnd.toFixed(1),
            y2: (yLatBot + 56 * uScale).toFixed(1),
            stroke: barColor,
            'stroke-width': (5 * uScale).toFixed(1)
          }),
          mk('circle', {
            cx: xEnd.toFixed(1),
            cy: (yLatBot + 16 * uScale + gaugeH / 2).toFixed(1),
            r: (13 * uScale).toFixed(1),
            fill: barColor,
            stroke: '#ffffff',
            'stroke-width': (3.5 * uScale).toFixed(1),
            'data-motion-object': 'true'
          })
        );

        const labelText = `${Math.round(activeSla)} ms budget → ${(util * 100).toFixed(1)}% (${latPass ? 'PASS' : 'FAIL'})`;
        drawPill(
          Math.max(X(0.68), Math.min(X(1.78), xEnd)),
          yLatBot + 94 * uScale,
          labelText,
          barColor,
          pillBg,
          pillFg
        );
      } else if (currentStep === 0) {
        drawPill(
          X(1.0),
          H * 0.44,
          'Saturation threshold: Demand / Supply = 1.0 (100%)',
          '#006395',
          '#D1E6F3',
          '#003F5F'
        );
      }

      liveStrip.innerHTML = `
        <span class="is-pass">Flash <strong>11.9% PASS</strong> (0.50 / 4.19 MB)</span>
        <span>Frame <strong>101.0 ms</strong> (${Math.round(activeSla)} ms budget)</span>
        <span class="${latPass ? 'is-pass' : 'is-fail'}">Latency <strong>${(util * 100).toFixed(1)}% ${latPass ? 'PASS' : 'FAIL'}</strong></span>
      `;

      statusRow.innerHTML = `
        <div class="v1-db-card is-pass">
          <span>Flash Capacity</span>
          <strong>0.50 MB / 4 MiB (4.19 MB) · 11.9% (PASS)</strong>
        </div>
        <div class="v1-db-card ${latPass ? 'is-pass' : 'is-fail'}">
          <span>Estimated latency (${Math.round(activeSla)} ms budget)</span>
          <strong>101.0 / ${Math.round(activeSla)} ms · ${(util * 100).toFixed(1)}% (${latPass ? 'PASS' : 'FAIL'})</strong>
        </div>
      `;

      readout.textContent = `Iron Law: 25 MFLOPs / (0.25 GFLOP/s) + 1.0 ms overhead = 101.0 ms · ${
        latPass
          ? `The estimate leaves ${(100 - util * 100).toFixed(1)}% of the budget for other work.`
          : `The estimate exceeds the budget by ${(util * 100 - 100).toFixed(1)} percentage points.`
      }`;
      root.dataset.step = String(currentStep);
      root.dataset.slaMs = String(Math.round(activeSla));
      root.dataset.latencyUtilPct = (util * 100).toFixed(1);
      root.dataset.verdict = latPass ? 'PASS' : 'FAIL';
    }

    player = window.MLSysOriginalPlayer.create({
      root,
      outer: context.outer,
      layout: 'compact',
      title: 'Why does the smart doorbell pass a 200 ms budget yet fail a 50 ms responsive chime?',
      intro:
        'Compare 11.9% flash use with the 101.0 ms estimate as the latency budget falls from 200 ms to 50 ms.',
      scope:
        'The ESP32-S3 stores 250,000 16-bit weights in flash. The latency estimate uses the FP32 rate as a proxy for 16-bit arithmetic and assumes that memory transfers overlap the arithmetic. Sensor acquisition must fit in the time left. Live state must fit separately in 512 KiB of SRAM.',
      viewControls,
      steps,
      render(i, { stage, details }) {
        if (!canvas.isConnected) stage.append(canvas, liveStrip);
        if (details && !statusRow.isConnected) details.append(statusRow, readout);
        paint(i, i, 1);
      },
      transition({ from, to, onFrame }) {
        if (Math.abs(to - from) !== 1) return;
        onFrame((p) => paint(from, to, p));
      }
    });
    return player;
  };
})();
