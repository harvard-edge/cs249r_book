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
        label: 'Read the 1.0 demand-over-supply gate',
        description:
          'Each horizontal bar normalizes resource demand by hardware supply, so any bar at or left of the dashed 1.0 saturation line (100.0%) passes and any bar crossing 1.0 fails deployment.'
      },
      {
        label: 'Pass Level 1 ESP32-S3 flash at 11.9%',
        description:
          'Level 1 checks static storage: 250k 16-bit (FP16) weights occupy 0.50 MB of the ESP32-S3 4 MiB (4.19 MB) flash budget (11.9% utilization, PASS), while 512 KiB of SRAM must still be checked for live activations.'
      },
      {
        label: 'Compute Level 2 iron-law latency (101.0 ms)',
        description:
          'Level 2 applies the iron law to one frame: 25 MFLOPs divided by 0.25 GFLOP/s sustained FP32 throughput takes 100.0 ms of compute, and 1.0 ms of fixed dispatch overhead brings frame latency to 101.0 ms.'
      },
      {
        label: 'Clear the canonical 200 ms budget at 50.5%',
        description:
          'Against the canonical 200 ms smart-doorbell deadline, 101.0 ms consumes 50.5% of the latency budget (0.505 <= 1.0), so both Level 1 flash and Level 2 latency pass.'
      },
      {
        label: 'Tighten to a 50 ms chime and hit 202.0% (FAIL)',
        description:
          'Tightening the deadline fourfold to a 50 ms responsive chime without changing the model leaves flash at 11.9% (PASS) but drives latency to 202.0% (2.02× budget, FAIL), requiring at least a 2.04× compute speedup (such as INT8 quantization) to return inside 1.0.'
      }
    ];

    function buildOverrideSteps(slaMs) {
      const utilPct = ((LATENCY_MS / slaMs) * 100).toFixed(1);
      const pass = LATENCY_MS <= slaMs + 1e-6;
      const verdict = pass ? 'PASS' : 'FAIL';
      return [
        {
          label: `Pin ${slaMs} ms deadline against 1.0 gate`,
          description: `Under a pinned ${slaMs} ms latency deadline, resource demand divided by hardware supply reaches ${utilPct}% (${verdict} against the 1.0 saturation gate; canonical 200 ms is 50.5% and 50 ms chime is 202.0%).`
        },
        {
          label: 'Pass Level 1 ESP32-S3 flash at 11.9%',
          description: `Changing the latency deadline to ${slaMs} ms leaves static flash capacity unchanged at 0.50 MB of 4 MiB (4.19 MB = 11.9%, PASS), decoupling Level 1 storage from Level 2 timing.`
        },
        {
          label: 'Hold Level 2 frame latency at 101.0 ms',
          description: `One frame still executes 25 MFLOPs at 0.25 GFLOP/s (100.0 ms compute) plus 1.0 ms dispatch overhead = 101.0 ms, consuming ${utilPct}% of the pinned ${slaMs} ms budget.`
        },
        {
          label: `Compare ${slaMs} ms (${utilPct}%) vs. 200 ms`,
          description:
            slaMs === 200
              ? 'Against the canonical 200 ms smart-doorbell deadline, 101.0 ms consumes 50.5% of the budget (49.5% headroom, PASS).'
              : slaMs === 101
                ? 'At the exact 101 ms saturation boundary, 101.0 ms consumes 100.0% of the budget (0.0% headroom, PASS) compared with 50.5% at 200 ms.'
                : 'Compared with 50.5% utilization under the canonical 200 ms deadline, the pinned 50 ms chime reaches 202.0% of supply and crosses 1.0 into FAIL.'
        },
        {
          label: pass ? `Clear ${slaMs} ms budget (${verdict})` : `Breach ${slaMs} ms budget at ${utilPct}% (FAIL)`,
          description: pass
            ? `Both Level 1 flash (11.9%) and Level 2 latency (${utilPct}% at ${slaMs} ms) stay at or below 1.0 (PASS), whereas tightening to 50 ms reaches 202.0% and fails.`
            : 'At 50 ms (202.0% of budget, FAIL vs. 50.5% at 200 ms), returning inside 1.0 requires cutting compute from 100.0 ms to <= 49.0 ms (at least a 2.04× speedup such as INT8 quantization).'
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
        new Option('200 ms SLA (50.5% PASS)', '200'),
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
    canvas.setAttribute('aria-label', 'Smart doorbell constraint scorecard with interactive SLA marker.');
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
          'Level 1 PASS · 0.50 MB / 4 MiB (11.9%)',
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

        const labelText = `${Math.round(activeSla)} ms SLA → ${(util * 100).toFixed(1)}% (${latPass ? 'PASS' : 'FAIL'})`;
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
        <span>Frame <strong>101.0 ms</strong> (${Math.round(activeSla)} ms SLA)</span>
        <span class="${latPass ? 'is-pass' : 'is-fail'}">Latency <strong>${(util * 100).toFixed(1)}% ${latPass ? 'PASS' : 'FAIL'}</strong></span>
      `;

      statusRow.innerHTML = `
        <div class="v1-db-card is-pass">
          <span>Level 1 · Flash Capacity</span>
          <strong>0.50 MB / 4 MiB (4.19 MB) · 11.9% (PASS)</strong>
        </div>
        <div class="v1-db-card ${latPass ? 'is-pass' : 'is-fail'}">
          <span>Level 2 · Iron-Law Latency (${Math.round(activeSla)} ms SLA)</span>
          <strong>101.0 / ${Math.round(activeSla)} ms · ${(util * 100).toFixed(1)}% (${latPass ? 'PASS' : 'FAIL'})</strong>
        </div>
      `;

      readout.textContent = `Iron Law: 25 MFLOPs / (0.25 GFLOP/s) + 1.0 ms overhead = 101.0 ms · ${
        latPass
          ? `Clears the ${Math.round(activeSla)} ms budget with ${(100 - util * 100).toFixed(1)}% headroom.`
          : `Exceeds the ${Math.round(activeSla)} ms budget by ${(util * 100 - 100).toFixed(1)} percentage points (needs ≥ ${(100.0 / (activeSla - 1.0)).toFixed(2)}× compute speedup).`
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
        'Evaluate flash at 11.9% and trace how 101.0 ms frame latency passes a 200 ms budget before failing a 50 ms deadline at 202.0%.',
      scope:
        'Modeled two-level feasibility scorecard from mlsysim Scenarios.SmartDoorbell (200 ms SLA) and Scenarios.SmartDoorbellResponsiveChime (50 ms SLA) on ESP32-S3 hardware: 250k 16-bit (FP16) weights (0.50 MB vs. 4 MiB / 4.19 MB flash = 11.9%), 25 MFLOPs per frame at 0.25 GFLOP/s sustained FP32 compute (100.0 ms) plus 1.0 ms dispatch overhead (101.0 ms total). Sensor acquisition and 512 KiB SRAM activation residency require separate checks.',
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
