/* Original-artwork Explore mechanism: Vol I Ch 1 AlexNet Systems Co-Design. */
(() => {
  'use strict';
  window.MLSysFigureLessons = window.MLSysFigureLessons || {};
  window.MLSysFigureLessons['original-v1-alexnet'] = async (root, context) => {
    if (!context.verifiedArtwork || !window.MLSysOriginalPlayer) {
      throw new Error('Verified original artwork and shared player required');
    }
    const svg = context.verifiedArtwork.cloneNode(true);
    const NS = 'http://www.w3.org/2000/svg';
    const vb = svg.viewBox.baseVal;
    const W = vb.width;
    const H = vb.height;
    if (!W || !H) throw new Error('Original AlexNet SVG viewBox required');

    root.classList.add('mlsys-original-v1-alexnet');
    if (!svg.getAttribute('font-family')) {
      svg.setAttribute('font-family', 'Helvetica Neue, Helvetica, Arial, sans-serif');
    }
    svg.setAttribute('role', 'img');
    svg.setAttribute(
      'aria-label',
      'How did AlexNet partition compute and parameters across 2 GPUs?'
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
      d: `M${(vb.x + W * 0.06).toFixed(1)},${(vb.y + H * 0.06).toFixed(1)}h${(W * 0.88).toFixed(1)}v${(H * 0.88).toFixed(1)}h-${(W * 0.88).toFixed(1)}z`,
      fill: 'none',
      stroke: 'none',
      'data-mlsys-focus': ''
    });
    const highlightLayer = mk('g', { class: 'v1-alex-highlights' });
    const commLayer = mk('g', { class: 'v1-alex-comm' });
    const tokenLayer = mk('g', { class: 'v1-alex-tokens' });
    const badgeLayer = mk('g', { class: 'v1-alex-badges' });
    overlay.append(focusGuard, highlightLayer, commLayer, tokenLayer, badgeLayer);

    const setFocusBox = (x, y, w, h) => {
      const fx = Math.max(vb.x + 18, x);
      const fy = Math.max(vb.y + 14, y);
      const fw = Math.min(W - 36, Math.min(vb.x + W - 18 - fx, w));
      const fh = Math.min(H - 28, Math.min(vb.y + H - 14 - fy, h));
      focusGuard.setAttribute(
        'd',
        `M${fx.toFixed(1)},${fy.toFixed(1)}h${Math.max(24, fw).toFixed(1)}v${Math.max(24, fh).toFixed(1)}h-${Math.max(24, fw).toFixed(1)}z`
      );
    };

    // Exact viewBox coordinates extracted from rendered TikZ artwork.
    const BOXES = {
      input: [{ x: 37, y: 180, w: 50, h: 190 }],
      conv1: [
        { x: 100, y: 4, w: 81, h: 168 },
        { x: 100, y: 196, w: 81, h: 168 }
      ],
      conv2: [
        { x: 196, y: 40, w: 100, h: 132 },
        { x: 196, y: 218, w: 100, h: 132 }
      ],
      conv3: [
        { x: 316, y: 88, w: 105, h: 84 },
        { x: 316, y: 252, w: 105, h: 84 }
      ],
      conv4: [
        { x: 433, y: 88, w: 106, h: 84 },
        { x: 433, y: 252, w: 106, h: 84 }
      ],
      conv5: [
        { x: 547, y: 88, w: 77, h: 84 },
        { x: 547, y: 252, w: 77, h: 84 }
      ],
      fc6: [
        { x: 653, y: 68, w: 24, h: 104 },
        { x: 653, y: 254, w: 24, h: 104 }
      ],
      fc7: [
        { x: 704, y: 68, w: 24, h: 104 },
        { x: 704, y: 254, w: 24, h: 104 }
      ],
      fc8: [{ x: 746, y: 276, w: 25, h: 59 }]
    };

    const STREAM_CENTERS = {
      input: [[62, 275], [62, 275]],
      conv1: [[141, 95], [141, 285]],
      conv2: [[246, 110], [246, 285]],
      conv3: [[368, 130], [368, 294]],
      conv4: [[486, 130], [486, 294]],
      conv5: [[585, 130], [585, 294]],
      fc6: [[665, 120], [665, 306]],
      fc7: [[716, 120], [716, 306]],
      fc8: [[758, 305], [758, 305]]
    };

    // Exact code-computed layer accounting for the depicted 2-stream AlexNet architecture:
    // Total = 60,965,224 params (60.97M; ~60M in mlsysim), 1,448.8 MFLOPs (1.449 GFLOPs; ~1.5 GFLOPs in mlsysim).
    const STEP_DATA = [
      {
        stageLabel: 'Input + Conv1',
        stages: ['input', 'conv1'],
        tokenStage: 'conv1',
        commMode: 'shared-input',
        commTag: 'Shared RGB input → 2 GPUs (48 + 48 filters)',
        cumFlopsPct: 14.6,
        cumParamsPct: 0.1,
        stageFlops: '210.8 MFLOPs (14.6%)',
        stageParams: '0.035M params (0.1%)',
        focus: [28, 12, 165, 368],
        badge: { x: 142, y: 185, text: 'Conv1 · 14.6% FLOPs · 0.1% params', tone: 'compute' }
      },
      {
        stageLabel: 'Conv2 (intra-GPU)',
        stages: ['conv2'],
        tokenStage: 'conv2',
        commMode: 'intra-gpu',
        commTag: 'Each GPU reads its own Conv1 output',
        cumFlopsPct: 45.5,
        cumParamsPct: 0.6,
        stageFlops: '447.9 MFLOPs (30.9%)',
        stageParams: '0.307M params (0.5%)',
        focus: [184, 34, 124, 326],
        badge: { x: 246, y: 194, text: 'Conv2 · local inputs', tone: 'flow' }
      },
      {
        stageLabel: 'Conv3 (shared inputs)',
        stages: ['conv3'],
        tokenStage: 'conv3',
        commMode: 'cross-conv3',
        commTag: 'Cross-GPU barrier · both GPUs read all 256 channels',
        cumFlopsPct: 66.1,
        cumParamsPct: 2.0,
        stageFlops: '299.0 MFLOPs (20.6%)',
        stageParams: '0.885M params (1.5%)',
        focus: [272, 74, 160, 274],
        badge: { x: 368, y: 212, text: '256 channels → 384 filters', tone: 'coupling' }
      },
      {
        stageLabel: 'Conv4–5 (intra-GPU)',
        stages: ['conv4', 'conv5'],
        tokenStage: 'conv5',
        commMode: 'intra-gpu',
        commTag: 'Intra-GPU streams · Conv2+4+5 keep 56.7% of FLOPs local',
        cumFlopsPct: 91.9,
        cumParamsPct: 3.8,
        stageFlops: '373.8 MFLOPs (25.8%)',
        stageParams: '1.107M params (1.8%)',
        focus: [422, 74, 214, 274],
        badge: { x: 528, y: 212, text: 'Intra-GPU · 56.7% of total FLOPs stay local', tone: 'flow' }
      },
      {
        stageLabel: 'Conv1–5 summary',
        stages: ['conv1', 'conv2', 'conv3', 'conv4', 'conv5'],
        tokenStage: 'conv5',
        commMode: 'conv-summary',
        commTag: 'Conv1–5 · spatial reuse',
        cumFlopsPct: 91.9,
        cumParamsPct: 3.8,
        stageFlops: '1.332 GFLOPs (91.9%)',
        stageParams: '2.33M params (3.8%)',
        focus: [92, 12, 540, 360],
        badge: { x: 375, y: 26, text: 'Conv1–5: 91.9% of FLOPs in 3.8% of parameters', tone: 'compute' }
      },
      {
        stageLabel: 'FC6–7 (dense crossover)',
        stages: ['fc6', 'fc7'],
        tokenStage: 'fc7',
        commMode: 'cross-fc',
        commTag: 'Fully connected layers · most parameters',
        cumFlopsPct: 99.4,
        cumParamsPct: 93.3,
        stageFlops: '109.1 MFLOPs (7.5%)',
        stageParams: '54.53M params (89.5%)',
        focus: [612, 56, 132, 314],
        badge: { x: 640, y: 20, text: 'FC6–7: 89.5% of weights · 7.5% of FLOPs', tone: 'memory' }
      },
      {
        stageLabel: 'FC6–8 (1,000 classes)',
        stages: ['fc6', 'fc7', 'fc8'],
        tokenStage: 'fc8',
        commMode: 'cross-fc8',
        commTag: 'FC6–8 hold 96.2% of parameters in 8.1% of FLOPs',
        cumFlopsPct: 100.0,
        cumParamsPct: 100.0,
        stageFlops: '1.449 GFLOPs total',
        stageParams: '60.97M params total',
        focus: [40, 14, 730, 368],
        badge: { x: 630, y: 20, text: 'FC6–8: 96.2% of parameters · 1,000 classes', tone: 'memory' }
      }
    ];

    const STEPS_BY_LENS = {
      comm: [
        {
          label: 'Split input across 2 GPU streams',
          description:
            'Both 3 GB GTX 580 GPUs read the 224×224×3 input image and run Conv1 (11×11, stride 4, two pixels of padding per side, 48 filters per GPU = 96 total at 55×55), spending 210.8 MFLOPs (14.6% of compute) in 0.035M parameters.'
        },
        {
          label: 'Run Conv2 locally on each GPU',
          description:
            'Each 5×5 filter in Conv2 (128 filters per GPU = 256 total, max-pooled to 27×27) reads only its own stream of 48 channels, so the two GPUs perform 447.9 MFLOPs in all (30.9% of the forward pass) without exchanging Conv2 inputs.'
        },
        {
          label: 'Cross the PCIe barrier at Conv3',
          description:
            'Conv3 (192 filters per GPU = 384 total at 13×13) synchronizes across the dashed stream diagonals so every filter reads all 256 channels from both GPUs, adding 299.0 MFLOPs (20.6% of compute) and 0.885M parameters.'
        },
        {
          label: 'Keep Conv4 and Conv5 intra-GPU',
          description:
            'Conv4 (192 per GPU) and Conv5 (128 per GPU) return to stream-local channels; together Conv2, Conv4, and Conv5 execute 56.7% of all 1.449 GFLOPs without crossing the inter-GPU interconnect.'
        },
        {
          label: 'Contrast convolutional compute vs. weights',
          description:
            'Across Conv1 through Conv5, spatial weight reuse performs 1.332 GFLOPs (91.9% of total arithmetic) while storing only 2.33M parameters (3.8% of model weights).'
        },
        {
          label: 'Invert the bottleneck in FC6 and FC7',
          description:
            'Flattening pooled features into dense 2,048-unit layers per GPU triggers all-to-all cross-GPU connections: FC6 (37.75M) and FC7 (16.78M) hold 89.5% of parameters for only 7.5% of FLOPs.'
        },
        {
          label: 'Converge to 1,000 classes (96.2% dense weights)',
          description:
            'FC8 combines both streams into 1,000 class scores. The 15.3% top-5 test error came from averaging the predictions of seven separately trained networks.'
        }
      ],
      flops: [
        {
          label: 'Spend 14.6% of FLOPs in Conv1 (210.8 MFLOPs)',
          description:
            'Conv1 sweeps 96 11×11×3 kernels across 55×55 spatial sites across the 2 GPUs, consuming 210.8 MFLOPs (14.6% of the 1.449 GFLOPs forward pass) from just 0.035M weights.'
        },
        {
          label: 'Peak single-layer compute in Conv2 (30.9%)',
          description:
            'Conv2 executes 447.9 MFLOPs (30.9% of total FLOPs, cumulative 45.5%) locally inside the 2 GPU streams at 27×27 resolution without any PCIe synchronization.'
        },
        {
          label: 'Reach 66.1% cumulative FLOPs at Conv3',
          description:
            'All-channel 3×3 convolutions at 13×13 in Conv3 add 299.0 MFLOPs (20.6% of total arithmetic, cumulative 66.1%) across the inter-GPU synchronization point.'
        },
        {
          label: 'Add 25.8% local FLOPs in Conv4–5 (91.9% total)',
          description:
            'Stream-local Conv4 and Conv5 contribute 373.8 MFLOPs (25.8%), bringing stream-local layers Conv2+4+5 to 56.7% of total arithmetic and cumulative FLOPs to 91.9%.'
        },
        {
          label: 'Concentrate 91.9% of FLOPs in 3.8% of weights',
          description:
            'Spatial sliding reuse across Conv1–5 accounts for 1.332 GFLOPs (91.9% of total compute) while holding only 2.33M parameters (3.8% of model memory).'
        },
        {
          label: 'Drop to 7.5% FLOPs in dense FC6–7',
          description:
            'Without spatial reuse, each weight in FC6 and FC7 executes only 1 multiply-accumulate per image, adding 109.1 MFLOPs (7.5% of FLOPs, cumulative 99.4%) across 54.53M parameters.'
        },
        {
          label: 'Close 1.449 GFLOPs total with 0.6% in FC8',
          description:
            'FC8 adds the final 8.19 MFLOPs (0.6%) to complete 1.449 GFLOPs (~1.5 GFLOPs in mlsysim): convolutional layers dominate compute (91.9%) while dense layers consume only 8.1%.'
        }
      ],
      params: [
        {
          label: 'Store 0.1% of weights in Conv1 (0.035M)',
          description:
            'The 96 kernels of size 11×11×3 and their biases require 34,944 parameters (0.035M, 0.1% of the 60.97M total) split across two GTX 580 GPUs.'
        },
        {
          label: 'Hold cumulative weights at 0.6% in Conv2',
          description:
            'Stream-partitioned Conv2 stores 0.307M parameters (0.5% of model weights, cumulative 0.6%) while performing 30.9% of forward-pass arithmetic.'
        },
        {
          label: 'Cross Conv3 with 1.5% of weights (0.885M)',
          description:
            'Reading all 256 input channels across both GPUs raises Conv3 to 0.885M parameters (1.5% share), keeping cumulative weights at just 2.0% of the network.'
        },
        {
          label: 'Reach 3.8% cumulative weights in Conv4–5',
          description:
            'Stream-local Conv4 and Conv5 add 1.107M parameters (1.8%), leaving cumulative weight footprint across all five convolutional stages at 2.33M (3.8%).'
        },
        {
          label: 'Contrast 3.8% conv weights vs. 91.9% FLOPs',
          description:
            'All five convolutional layers combined occupy 2.33M parameters (3.8% of weights) yet perform 1.332 GFLOPs (91.9% of arithmetic).'
        },
        {
          label: 'Concentrate 89.5% of weights in FC6–7 (54.53M)',
          description:
            'Flattening 6×6×256 = 9,216 features into 4,096 dense units (2,048 per GPU) creates 37.75M weights in FC6 and 16.78M in FC7 (54.53M in all, or 89.5% of parameters). The weights fit on one card. Training also stores intermediate results and state for updating the weights.'
        },
        {
          label: 'Total 60.97M weights (96.2% in FC6–8)',
          description:
            'Adding 4.10M parameters in FC8 brings FC6–8 to 58.63M of 60.97M parameters (96.2% of model memory in 8.1% of FLOPs; rounded to 60M in mlsysim).'
        }
      ]
    };

    const steps = STEPS_BY_LENS.comm.map((s) => ({ ...s }));
    let lens = 'comm';
    let currentStep = 0;
    let player = null;

    function syncSteps() {
      const src = STEPS_BY_LENS[lens];
      for (let i = 0; i < steps.length; i += 1) {
        steps[i].label = src[i].label;
        steps[i].description = src[i].description;
      }
      const opts = root.querySelectorAll('.mlsys-original-sequence select option');
      opts.forEach((opt, idx) => {
        if (steps[idx]) opt.textContent = `${idx + 1} / ${steps.length} · ${steps[idx].label}`;
      });
    }

    // Pure Volume I base viz.COLORS semantic roles (compute=orange, memory=blue, data flow=green, coupling=violet).
    const TONES = {
      compute: { stroke: '#E67817', fill: 'rgba(230, 120, 23, 0.13)', pillBg: '#FCE4CC', pillFg: '#7A3E08' },
      flow: { stroke: '#008F45', fill: 'rgba(0, 143, 69, 0.12)', pillBg: '#D4EFDF', pillFg: '#0B532B' },
      coupling: { stroke: '#7E317B', fill: 'rgba(126, 49, 123, 0.13)', pillBg: '#E6D4E5', pillFg: '#4D1C4B' },
      memory: { stroke: '#006395', fill: 'rgba(0, 99, 149, 0.13)', pillBg: '#D1E6F3', pillFg: '#003F5F' }
    };

    const tokTop = mk('circle', {
      r: 7,
      fill: '#E67817',
      stroke: '#ffffff',
      'stroke-width': 2.2,
      'data-motion-object': 'true'
    });
    const tokBot = mk('circle', {
      r: 7,
      fill: '#006395',
      stroke: '#ffffff',
      'stroke-width': 2.2,
      'data-motion-object': 'true'
    });
    tokenLayer.append(tokTop, tokBot);

    const viewControls = (() => {
      const wrap = document.createElement('label');
      wrap.className = 'v1-alex-lens';
      wrap.textContent = 'Overlay lens ';
      const sel = document.createElement('select');
      sel.setAttribute('aria-label', 'Overlay lens');
      sel.append(
        new Option('GPU streams & PCIe sync', 'comm'),
        new Option('Compute share (FLOPs %)', 'flops'),
        new Option('Memory share (Params %)', 'params')
      );
      sel.addEventListener('change', () => {
        lens = sel.value;
        syncSteps();
        if (player) player.go(currentStep);
        else paint(currentStep);
      });
      wrap.append(sel);
      return wrap;
    })();

    const canvas = document.createElement('div');
    canvas.className = 'v1-alex-canvas';
    canvas.tabIndex = 0;
    canvas.setAttribute('aria-label', 'AlexNet dual-GPU architecture with synchronized systems overlay.');
    canvas.append(svg);

    const liveStrip = document.createElement('div');
    liveStrip.className = 'v1-alex-strip';
    const meters = document.createElement('div');
    meters.className = 'v1-alex-meters';
    meters.innerHTML = `
      <div class="v1-alex-meter">
        <div class="v1-alex-meter-head"><span>Cumulative Compute (FLOPs)</span><strong data-meter="flops-text">14.6%</strong></div>
        <div class="v1-alex-track"><div class="v1-alex-fill is-flops" data-meter="flops-bar"></div></div>
      </div>
      <div class="v1-alex-meter">
        <div class="v1-alex-meter-head"><span>Cumulative Parameters (Weights)</span><strong data-meter="params-text">0.1%</strong></div>
        <div class="v1-alex-track"><div class="v1-alex-fill is-params" data-meter="params-bar"></div></div>
      </div>
    `;
    const readout = document.createElement('p');
    readout.className = 'v1-alex-readout';

    function drawBadge(x, y, text, toneKey) {
      const t = TONES[toneKey] || TONES.compute;
      const w = Math.max(150, text.length * 6.3 + 22);
      const bx = Math.max(12, Math.min(W - w - 12, x - w / 2));
      const by = Math.max(8, Math.min(H - 30, y - 12));
      badgeLayer.append(
        mk('rect', {
          x: bx.toFixed(1),
          y: by.toFixed(1),
          width: w.toFixed(1),
          height: 23,
          rx: 3,
          fill: t.pillBg,
          stroke: t.stroke,
          'stroke-width': 1.7
        }),
        mk(
          'text',
          {
            x: (bx + w / 2).toFixed(1),
            y: (by + 15.2).toFixed(1),
            'text-anchor': 'middle',
            'font-size': 11,
            'font-weight': 700,
            fill: t.pillFg
          },
          text
        )
      );
    }

    function paint(index) {
      currentStep = index;
      const d = STEP_DATA[index];
      const activeToneKey = lens === 'flops' ? 'compute' : lens === 'params' ? 'memory' : d.badge.tone;
      const tone = TONES[activeToneKey] || TONES.compute;
      highlightLayer.replaceChildren();
      commLayer.replaceChildren();
      badgeLayer.replaceChildren();

      for (const stage of d.stages) {
        for (const b of BOXES[stage]) {
          highlightLayer.append(
            mk('rect', {
              x: b.x,
              y: b.y,
              width: b.w,
              height: b.h,
              rx: 3,
              fill: tone.fill,
              stroke: tone.stroke,
              'stroke-width': 2.4
            })
          );
        }
      }

      if (d.commMode === 'cross-conv3') {
        for (const [x1, y1, x2, y2] of [
          [294, 136, 320, 286],
          [294, 286, 320, 136]
        ]) {
          commLayer.append(
            mk('line', {
              x1,
              y1,
              x2,
              y2,
              stroke: '#7E317B',
              'stroke-width': 2.6,
              'stroke-dasharray': '6 4'
            })
          );
        }
      } else if (d.commMode === 'cross-fc' || d.commMode === 'cross-fc8') {
        for (const [x1, y1, x2, y2] of [
          [622, 132, 654, 294],
          [622, 294, 654, 132],
          [676, 132, 705, 294],
          [676, 294, 705, 132]
        ]) {
          commLayer.append(
            mk('line', {
              x1,
              y1,
              x2,
              y2,
              stroke: '#006395',
              'stroke-width': 2.2,
              'stroke-dasharray': '5 3'
            })
          );
        }
      }

      const [topPt, botPt] = STREAM_CENTERS[d.tokenStage];
      tokTop.setAttribute('cx', String(topPt[0]));
      tokTop.setAttribute('cy', String(topPt[1]));
      tokTop.setAttribute('fill', index >= 5 ? '#006395' : '#E67817');
      tokBot.setAttribute('cx', String(botPt[0]));
      tokBot.setAttribute('cy', String(botPt[1]));
      tokBot.setAttribute('fill', index >= 5 ? '#006395' : '#008F45');

      const badgeText =
        lens === 'flops'
          ? `Stage: ${d.stageFlops} · Cumulative: ${d.cumFlopsPct.toFixed(1)}% FLOPs`
          : lens === 'params'
            ? `Stage: ${d.stageParams} · Cumulative: ${d.cumParamsPct.toFixed(1)}% params`
            : d.badge.text;
      drawBadge(d.badge.x, d.badge.y, badgeText, activeToneKey);
      setFocusBox(...d.focus);

      liveStrip.innerHTML = `
        <span>Stage <strong>${d.stageLabel}</strong></span>
        <span class="is-flops">Compute <strong>${d.cumFlopsPct.toFixed(1)}% FLOPs</strong></span>
        <span class="is-params">Weights <strong>${d.cumParamsPct.toFixed(1)}% params</strong></span>
      `;

      meters.querySelector('[data-meter="flops-text"]').textContent = `${d.cumFlopsPct.toFixed(1)}%`;
      meters.querySelector('[data-meter="params-text"]').textContent = `${d.cumParamsPct.toFixed(1)}%`;
      meters.querySelector('[data-meter="flops-bar"]').style.width = `${d.cumFlopsPct}%`;
      meters.querySelector('[data-meter="params-bar"]').style.width = `${Math.max(1.2, d.cumParamsPct)}%`;

      readout.textContent = `${d.commTag} · Stage compute: ${d.stageFlops} · Stage weights: ${d.stageParams}`;
      root.dataset.step = String(index);
      root.dataset.commMode = d.commMode;
      root.dataset.cumFlopsPct = d.cumFlopsPct.toFixed(1);
      root.dataset.cumParamsPct = d.cumParamsPct.toFixed(1);
    }

    player = window.MLSysOriginalPlayer.create({
      root,
      outer: context.outer,
      layout: 'compact',
      title: 'How did AlexNet partition compute and parameters across 2 GPUs?',
      intro:
        'Trace the 2 GPU streams from convolutional layers holding 91.9% of FLOPs to dense layers holding 96.2% of parameters.',
      scope:
        'Parameter counts include biases. The two streams process one 224×224×3 image. The five convolutional and three dense layers have 60.97M parameters and require 1.449 GFLOPs per forward pass, counting only multiply-accumulates at 2 FLOPs/MAC. MLSysIM uses 60M parameters and 1.5 GFLOPs. Stream placement distinguishes intra-GPU layers (Conv2, Conv4, Conv5) from cross-GPU synchronization layers (Conv3, FC6–8).',
      viewControls,
      steps,
      render(i, { stage, details }) {
        if (!canvas.isConnected) stage.append(canvas, liveStrip);
        if (details && !meters.isConnected) details.append(meters, readout);
        paint(i);
      },
      transition({ from, to, onFrame }) {
        if (Math.abs(to - from) !== 1) return;
        const [aTop, aBot] = STREAM_CENTERS[STEP_DATA[from].tokenStage];
        const [bTop, bBot] = STREAM_CENTERS[STEP_DATA[to].tokenStage];
        onFrame((p) => {
          tokTop.setAttribute('cx', (aTop[0] + (bTop[0] - aTop[0]) * p).toFixed(1));
          tokTop.setAttribute('cy', (aTop[1] + (bTop[1] - aTop[1]) * p).toFixed(1));
          tokBot.setAttribute('cx', (aBot[0] + (bBot[0] - aBot[0]) * p).toFixed(1));
          tokBot.setAttribute('cy', (aBot[1] + (bBot[1] - aBot[1]) * p).toFixed(1));
        });
      }
    });
    return player;
  };
})();
