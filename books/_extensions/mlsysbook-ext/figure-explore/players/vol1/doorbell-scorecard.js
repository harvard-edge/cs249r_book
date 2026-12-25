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
    const yLatMid = 0.5 * (yLatTop + yLatBot);
    const yFlashTop = H * (465 / 820);
    const yFlashBot = H * (584 / 820);
    const yFlashMid = 0.5 * (yFlashTop + yFlashBot);

    const focusGuard = mk('path', {
      d: `M${(W * 0.08).toFixed(1)},${(H * 0.08).toFixed(1)}h${(W * 0.84).toFixed(1)}v${(H * 0.84).toFixed(1)}h-${(W * 0.84).toFixed(1)}z`,
      fill: 'none',
      stroke: 'none',
      'data-mlsys-focus': ''
    });
    const dynamicLayer = mk('g', { class: 'v1-db-layer' });
    overlay.append(focusGuard, dynamicLayer);

    // Exact mlsysim Scenarios.SmartDoorbell & SmartDoorbellResponsiveChime values:
    // Weight size = 0.50 MB, ESP32-S3 Flash = 4.194304 MB (4 MiB) -> 11.92% (11.9%).
    // Workload = 25 MFLOPs, FP32 rate = 0.25 GFLOP/s -> 100.0 ms compute + 1.0 ms overhead = 101.0 ms.
    // Canonical SLA = 200 ms -> 50.5% (0.505, PASS). Tightened SLA = 50 ms -> 202.0% (2.020, FAIL).
    const FLASH_UTIL = 0.5 / 4.194304;
    const LATENCY_MS = 101.0;

    let slaOverride = null;
    const viewControls = (() => {
      const wrap = document.createElement('label');
      wrap.className = 'v1-db-sla';
      wrap.textContent = 'Latency deadline ';
      const sel = document.createElement('select');
      sel.setAttribute('aria-label', 'Latency deadline');
      sel.append(
        new Option('Follow step sequence', 'step'),
        new Option('Canonical 200 ms SLA (50.5% PASS)', '200'),
        new Option('Exact 101 ms saturation (100.0% PASS)', '101'),
        new Option('Tightened 50 ms chime (202.0% FAIL)', '50')
      );
      sel.addEventListener('change', () => {
        slaOverride = sel.value === 'step' ? null : Number(sel.value);
        paint(currentStep, currentStep, 1);
      });
      wrap.append(sel);
      return wrap;
    })();

    const steps = [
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

    const STEP_SLA = [50, 200, 200, 200, 50];

    const canvas = document.createElement('div');
    canvas.className = 'v1-db-canvas';
    canvas.tabIndex = 0;
    canvas.setAttribute('aria-label', 'Smart doorbell constraint scorecard with interactive SLA marker.');
    canvas.append(svg);

    const statusRow = document.createElement('div');
    statusRow.className = 'v1-db-cards';
    const readout = document.createElement('p');
    readout.className = 'v1-db-readout';

    let currentStep = 0;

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
          rx: (8 * uScale).toFixed(1),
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
            'font-family': 'system-ui, -apple-system, sans-serif',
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

      // Saturation gate highlight on Step 0 or when crossing 1.0
      if (currentStep === 0 || !latPass) {
        dynamicLayer.append(
          mk('line', {
            x1: X(1.0).toFixed(1),
            y1: (yPlotTop + 4 * uScale).toFixed(1),
            x2: X(1.0).toFixed(1),
            y2: (yPlotBot - 4 * uScale).toFixed(1),
            stroke: currentStep === 0 ? '#007A87' : '#A51C30',
            'stroke-width': (5 * uScale).toFixed(1),
            'stroke-dasharray': `${14 * uScale} ${9 * uScale}`
          })
        );
      }

      // Flash bar highlight on Step 1
      if (currentStep === 1) {
        dynamicLayer.append(
          mk('rect', {
            x: (x0 - 3 * uScale).toFixed(1),
            y: (yFlashTop - 6 * uScale).toFixed(1),
            width: (X(FLASH_UTIL) - x0 + 6 * uScale).toFixed(1),
            height: (yFlashBot - yFlashTop + 12 * uScale).toFixed(1),
            rx: (6 * uScale).toFixed(1),
            fill: 'none',
            stroke: '#1A4D3E',
            'stroke-width': (5 * uScale).toFixed(1)
          })
        );
        drawPill(
          X(0.64),
          yFlashTop - 38 * uScale,
          'Level 1 PASS · 0.50 MB / 4 MiB (11.9%)',
          '#1A4D3E',
          '#eaf5f0',
          '#164235'
        );
      }

      // Live active SLA gauge bar & marker over the Latency track (Steps 2–4 or custom SLA)
      if (currentStep >= 2 || slaOverride !== null) {
        const xEnd = X(Math.min(2.45, util));
        const barColor = latPass ? '#1A7F5A' : '#A51C30';
        const pillBg = latPass ? '#eaf5f0' : '#fdf0f2';
        const pillFg = latPass ? '#164235' : '#8e1628';

        // Draw crisp comparative gauge rail along the lower edge / center of the latency bar
        const gaugeH = 34 * uScale;
        dynamicLayer.append(
          mk('rect', {
            x: x0.toFixed(1),
            y: (yLatBot + 16 * uScale).toFixed(1),
            width: Math.max(4, xEnd - x0).toFixed(1),
            height: gaugeH.toFixed(1),
            rx: (6 * uScale).toFixed(1),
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
          '#007A87',
          '#e6f6f8',
          '#005b66'
        );
      }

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

    return window.MLSysOriginalPlayer.create({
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
        if (!canvas.isConnected) stage.append(canvas);
        if (details && !statusRow.isConnected) details.append(statusRow, readout);
        paint(i, i, 1);
      },
      transition({ from, to, onFrame }) {
        if (Math.abs(to - from) !== 1) return;
        onFrame((p) => paint(from, to, p));
      }
    });
  };
})();
