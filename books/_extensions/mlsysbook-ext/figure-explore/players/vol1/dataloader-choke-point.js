/* Original-artwork Explore mechanism: Vol I Ch 4 The DataLoader Choke Point. */
(() => {
  'use strict';
  window.MLSysFigureLessons = window.MLSysFigureLessons || {};
  window.MLSysFigureLessons['original-v1-dataloader-choke-point'] = async (root, context) => {
    if (!context.verifiedArtwork || !window.MLSysOriginalPlayer) {
      throw new Error('Verified original artwork and shared player required');
    }
    const svg = context.verifiedArtwork.cloneNode(true);
    const NS = 'http://www.w3.org/2000/svg';
    const vb = svg.viewBox.baseVal;
    const W = vb.width;
    const H = vb.height;
    if (!W || !H) throw new Error('DataLoader choke-point viewBox required');

    root.classList.add('mlsys-original-v1-dataloader-choke');
    if (!svg.getAttribute('font-family')) {
      svg.setAttribute('font-family', 'Helvetica Neue, Helvetica, Arial, sans-serif');
    }
    svg.setAttribute('role', 'img');
    svg.setAttribute(
      'aria-label',
      'DataLoader throughput curve across 1 to 16 CPU workers against single-accelerator and multi-accelerator consumption demand.'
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

    // Exact tick-calibrated axes on 3370 x 2465 reviewed PNG (0.0 px residual across all X and Y ticks):
    const uScale = W / 3370;
    const xLeft = W * (425 / 3370);
    const xRight = W * (3309 / 3370);
    const yTop = H * (56 / 2465);
    const yBot = H * (2135 / 2465);
    const X = (w) => W * ((558.2857 + (w - 1) * 174.7143) / 3370);
    const Y = (rate) => H * ((2044.0 - rate * 0.54) / 2465);

    const focusGuard = mk('path', {
      d: `M${(W * 0.08).toFixed(1)},${(H * 0.06).toFixed(1)}h${(W * 0.86).toFixed(1)}v${(H * 0.86).toFixed(1)}h-${(W * 0.86).toFixed(1)}z`,
      fill: 'none',
      stroke: 'none',
      'data-mlsys-focus': ''
    });
    const dynLayer = mk('g', { class: 'v1-dl-dyn' });
    overlay.append(focusGuard, dynLayer);

    // Exact mlsysim Scenarios.ResNet50A100InputFeed (DataloaderStats):
    const WORKER_RATE = 375;
    const HOST_CAP = 3500;
    const GPU_SINGLE = 3200;
    const STEP_WORKERS = [1, 4, 8, 9, 10, 16];

    const STEPS_BY_ACCEL = {
      1: [
        {
          label: 'Starve 1 GPU with 1 worker (375 img/s)',
          description:
            'One DataLoader worker decodes and augments 375 img/s against 3,200 img/s sustained demand, capping training throughput at min(375, 3,200) = 375 img/s (11.7% of sustained demand met, 2,825 img/s waiting on host CPU decode).'
        },
        {
          label: 'Scale linearly to 4 workers (1,500 img/s)',
          description:
            'Parallelizing JPEG decode across 4 CPU worker processes raises host supply fourfold to 1,500 img/s, yet only 46.9% of sustained demand is met inside the Starvation region below the red dashed line.'
        },
        {
          label: 'Approach crossing at 8 workers (3,000 img/s)',
          description:
            'At 8 workers, host preparation reaches 3,000 img/s (93.8% of 3,200 img/s), leaving a 200 img/s shortfall so the CPU input pipeline remains the active bottleneck.'
        },
        {
          label: 'Saturate 3,200 img/s at 9 workers (100.0%)',
          description:
            'Because 3,200 ÷ 375 ≈ 8.53, 9 whole workers are required: host supply reaches 3,375 img/s (175 img/s above single-GPU demand), training saturates at min(3,375, 3,200) = 3,200 img/s, and the bottleneck shifts to the accelerator.'
        },
        {
          label: 'Hit 3,500 img/s host cap at 10 workers',
          description:
            'Because 3,500 ÷ 375 ≈ 9.33, the tenth worker hits the 3,500 img/s host input-pipeline cap (losing 250 img/s of raw 3,750 img/s capacity to serial decompression, shared memory, and lock overhead) while 1-GPU training stays at 3,200 img/s.'
        },
        {
          label: 'Add zero gain at 16 workers; expose node limit',
          description:
            'Scaling to 16 workers adds 0 img/s on 1 GPU (3,200 img/s), and on multi-GPU hosts the 3,500 img/s ceiling starves 2 GPUs (54.7% of 6,400 img/s) or an 8-GPU node (13.7% of 25,600 img/s) without extra host cores, dedicated decode offload, or bypassing JPEG decode.'
        }
      ],
      2: [
        {
          label: 'Starve 2 GPUs with 1 worker (375 img/s)',
          description:
            'Against 2 accelerators demanding 2 × 3,200 = 6,400 img/s combined, 1 worker at 375 img/s meets only 5.9% of sustained demand (6,025 img/s unmet while waiting on host CPU decode).'
        },
        {
          label: 'Scale linearly to 4 workers (1,500 img/s)',
          description:
            'Four CPU workers supply 1,500 img/s, meeting 23.4% of the 6,400 img/s two-accelerator target while both devices remain deeply starved below the 3,200 img/s single-GPU reference line.'
        },
        {
          label: 'Reach 3,000 img/s at 8 workers (46.9% met)',
          description:
            'Eight workers deliver 3,000 img/s—nearly enough for 1 accelerator, yet meeting only 46.9% of 6,400 img/s two-accelerator demand (3,400 img/s shortfall).'
        },
        {
          label: 'Pass 1-GPU line at 9 workers (52.7% of 2 GPUs)',
          description:
            'Nine workers supply 3,375 img/s, crossing the 3,200 img/s 1-GPU reference line on the chart yet meeting only 52.7% of 6,400 img/s two-accelerator demand (3,025 img/s shortfall).'
        },
        {
          label: 'Pin against 3,500 img/s host cap at 10 workers',
          description:
            'A tenth worker adds only 125 img/s before pinning against the 3,500 img/s host decode ceiling (54.7% of 6,400 img/s met, leaving 2,900 img/s permanently starved on this host).'
        },
        {
          label: 'Stay host-capped at 16 workers (54.7% ceiling)',
          description:
            'Even at 16 workers, training remains pinned at min(3,500, 6,400) = 3,500 img/s (and would drop to 13.7% on an 8-GPU 25,600 img/s node); lifting the ceiling requires more host cores, dedicated or GPU decode offload, or bypassing JPEG decode.'
        }
      ]
    };

    const steps = STEPS_BY_ACCEL[1].map((s) => ({ ...s }));
    let accelCount = 1;
    let currentStep = 0;
    let player = null;

    function syncSteps() {
      const src = STEPS_BY_ACCEL[accelCount];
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
      wrap.className = 'v1-dl-ctrl';
      wrap.textContent = 'Target demand ';
      const sel = document.createElement('select');
      sel.setAttribute('aria-label', 'Target demand');
      sel.append(
        new Option('1 GPU · 3,200 img/s', '1'),
        new Option('2 GPUs · 6,400 img/s (host-capped)', '2')
      );
      sel.addEventListener('change', () => {
        accelCount = Number(sel.value);
        syncSteps();
        if (player) player.go(currentStep);
        else paint(currentStep, currentStep, 1);
      });
      wrap.append(sel);
      return wrap;
    })();

    const canvas = document.createElement('div');
    canvas.className = 'v1-dl-canvas';
    canvas.tabIndex = 0;
    canvas.setAttribute('aria-label', 'DataLoader worker throughput curve with interactive worker cursor.');
    canvas.append(svg);

    const liveStrip = document.createElement('div');
    liveStrip.className = 'v1-dl-strip';
    const cards = document.createElement('div');
    cards.className = 'v1-dl-cards';
    const readout = document.createElement('p');
    readout.className = 'v1-dl-readout';

    function paint(from, to, p) {
      currentStep = p < 1 ? from : to;
      const wA = STEP_WORKERS[from];
      const wB = STEP_WORKERS[to];
      const wVal = wA + (wB - wA) * p;
      const wSnap = STEP_WORKERS[currentStep];
      const cpuSupply = Math.min(HOST_CAP, wVal * WORKER_RATE);
      const cpuSnap = Math.min(HOST_CAP, wSnap * WORKER_RATE);
      const gpuDemand = GPU_SINGLE * accelCount;
      const achieved = Math.min(cpuSupply, gpuDemand);
      const achSnap = Math.min(cpuSnap, gpuDemand);
      const utilPct = (100 * achieved) / gpuDemand;
      const utilSnap = (100 * achSnap) / gpuDemand;
      const saturated = cpuSupply >= gpuDemand - 1e-6;
      const satSnap = cpuSnap >= gpuDemand - 1e-6;

      dynLayer.replaceChildren();

      const xCur = X(wVal);
      const yCpu = Y(cpuSupply);
      const yAch = Y(Math.min(achieved, HOST_CAP));

      // Top-of-chart reference notice in 2-GPU mode explaining off-scale 6,400 img/s demand
      if (accelCount > 1) {
        const bw = 2050 * uScale;
        const bh = 78 * uScale;
        const bx = (xLeft + xRight - bw) / 2;
        const by = yTop + 18 * uScale;
        const bfs = 42 * uScale;
        dynLayer.append(
          mk('rect', {
            x: bx.toFixed(1),
            y: by.toFixed(1),
            width: bw.toFixed(1),
            height: bh.toFixed(1),
            rx: (12 * uScale).toFixed(1),
            fill: '#FCE4CC',
            stroke: '#E67817',
            'stroke-width': (4 * uScale).toFixed(1)
          }),
          mk(
            'text',
            {
              x: (bx + bw / 2).toFixed(1),
              y: (by + bh / 2 + bfs * 0.34).toFixed(1),
              'text-anchor': 'middle',
              'font-size': bfs.toFixed(1),
              'font-weight': '700',
              fill: '#7A3E08'
            },
            '2-GPU demand: 6,400 img/s (above y-axis; red line = 1-GPU 3,200 reference)'
          )
        );
      }

      // Vertical worker cursor across plot frame
      dynLayer.append(
        mk('line', {
          x1: xCur.toFixed(1),
          y1: yTop.toFixed(1),
          x2: xCur.toFixed(1),
          y2: yBot.toFixed(1),
          stroke: saturated ? '#008F45' : '#006395',
          'stroke-width': (6 * uScale).toFixed(1),
          'stroke-dasharray': `${18 * uScale} ${11 * uScale}`
        })
      );

      // Orange unmet-demand shortfall bar when CPU < 1-GPU demand
      if (!saturated && accelCount === 1) {
        const yGpu = Y(GPU_SINGLE);
        dynLayer.append(
          mk('line', {
            x1: xCur.toFixed(1),
            y1: yGpu.toFixed(1),
            x2: xCur.toFixed(1),
            y2: yCpu.toFixed(1),
            stroke: '#E67817',
            'stroke-width': (10 * uScale).toFixed(1)
          })
        );
      }

      // Active CPU supply marker & achieved 1-GPU training rate ring
      dynLayer.append(
        mk('circle', {
          cx: xCur.toFixed(1),
          cy: yCpu.toFixed(1),
          r: (26 * uScale).toFixed(1),
          fill: '#006395',
          stroke: '#ffffff',
          'stroke-width': (6 * uScale).toFixed(1),
          'data-motion-object': 'true'
        })
      );
      if (accelCount === 1 && Math.abs(yAch - yCpu) > 4 * uScale) {
        dynLayer.append(
          mk('circle', {
            cx: xCur.toFixed(1),
            cy: yAch.toFixed(1),
            r: (24 * uScale).toFixed(1),
            fill: '#008F45',
            stroke: '#ffffff',
            'stroke-width': (6 * uScale).toFixed(1)
          })
        );
      }

      // Dynamic pill placement: right-center open quadrant when wVal < 7.5 (zero cursor collision), left-center when wVal >= 7.5:
      const wRounded = Math.round(wVal * 10) / 10;
      const wDisp = Number.isInteger(wRounded) ? String(wRounded) : wRounded.toFixed(1);
      const pillText = `${wDisp} worker${wRounded === 1 ? '' : 's'} → ${Math.round(achieved).toLocaleString()} img/s (${utilPct.toFixed(1)}% demand)`;
      const fs = 48 * uScale;
      const pw = (pillText.length * 27.5 + 84) * uScale;
      const ph = 90 * uScale;
      const px = wVal < 7.5 ? xRight - 76 * uScale - pw : xLeft + 70 * uScale;
      const py = wVal < 7.5 ? Y(2500) : Y(2960);
      const stroke = saturated ? '#008F45' : '#006395';
      const bg = saturated ? '#D4EFDF' : '#D1E6F3';
      const fg = saturated ? '#0B532B' : '#003F5F';

      dynLayer.append(
        mk('rect', {
          x: px.toFixed(1),
          y: py.toFixed(1),
          width: pw.toFixed(1),
          height: ph.toFixed(1),
          rx: (12 * uScale).toFixed(1),
          fill: bg,
          stroke,
          'stroke-width': (5 * uScale).toFixed(1)
        }),
        mk(
          'text',
          {
            x: (px + pw / 2).toFixed(1),
            y: (py + ph / 2 + fs * 0.34).toFixed(1),
            'text-anchor': 'middle',
            'font-size': fs.toFixed(1),
            'font-weight': '700',
            fill: fg
          },
          pillText
        )
      );

      const shortfallSnap = Math.round(gpuDemand - achSnap);
      liveStrip.innerHTML = `
        <span><strong>${wSnap} worker${wSnap === 1 ? '' : 's'}</strong> · CPU ${cpuSnap.toLocaleString()} img/s</span>
        <span>Demand <strong>${gpuDemand.toLocaleString()} img/s</strong> (${accelCount} GPU${accelCount > 1 ? 's' : ''})</span>
        <span class="${satSnap ? 'is-sat' : 'is-starve'}"><strong>${achSnap.toLocaleString()} img/s</strong> (${utilSnap.toFixed(1)}% met${shortfallSnap > 0 ? ` · −${shortfallSnap.toLocaleString()}` : ''})</span>
      `;

      cards.innerHTML = `
        <div class="v1-dl-card">
          <span>CPU DataLoader Supply (min(${wSnap} × 375, 3,500))</span>
          <strong>${cpuSnap.toLocaleString()} img/s</strong>
        </div>
        <div class="v1-dl-card">
          <span>Sustained Demand (${accelCount} × 3,200)</span>
          <strong>${gpuDemand.toLocaleString()} img/s</strong>
        </div>
        <div class="v1-dl-card ${satSnap ? 'is-sat' : 'is-starve'}">
          <span>Training Rate & Fraction of Demand Met</span>
          <strong>${achSnap.toLocaleString()} img/s (${utilSnap.toFixed(1)}% met)</strong>
        </div>
      `;

      readout.textContent = satSnap
        ? `Accelerator-saturated regime: CPU supply (${cpuSnap.toLocaleString()} img/s) ≥ sustained demand (${gpuDemand.toLocaleString()} img/s); extra CPU workers add 0 img/s.`
        : accelCount > 1 && cpuSnap >= HOST_CAP
          ? `Host choke point: CPU decode capped at 3,500 img/s leaves ${accelCount} accelerators short by ${shortfallSnap.toLocaleString()} img/s (remediate via extra host cores, dedicated or GPU decode offload, or bypassing JPEG decode).`
          : `CPU-starved regime: host supply falls ${shortfallSnap.toLocaleString()} img/s short of sustained demand (${utilSnap.toFixed(1)}% met).`;

      root.dataset.step = String(currentStep);
      root.dataset.workers = String(wSnap);
      root.dataset.achievedImgSec = String(Math.round(achSnap));
      root.dataset.regime = satSnap ? 'saturated' : 'starved';
    }

    player = window.MLSysOriginalPlayer.create({
      root,
      outer: context.outer,
      layout: 'compact',
      title: 'How many CPU DataLoader workers saturate one accelerator before hitting the host decode ceiling?',
      intro:
        'Advance from 1 to 16 DataLoader workers at 375 img/s each until 9 workers saturate the 3,200 img/s accelerator and 10 workers hit the 3,500 img/s host cap.',
      scope:
        'Modeled min(CPU supply, GPU capacity) throughput bound from mlsysim Scenarios.ResNet50A100InputFeed (DataloaderStats): 375 img/s JPEG decode and augmentation per CPU worker, 3,200 img/s sustained single-accelerator consumption rate (crossing at 9 workers), and 3,500 img/s host input-pipeline cap across 1 to 16 workers assuming storage and PCIe links keep pace.',
      viewControls,
      steps,
      render(i, { stage, details }) {
        if (!canvas.isConnected) stage.append(canvas, liveStrip);
        if (details && !cards.isConnected) details.append(cards, readout);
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
