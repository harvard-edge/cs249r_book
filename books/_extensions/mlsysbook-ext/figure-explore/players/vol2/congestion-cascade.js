/* Original-artwork Explore mechanism: Vol II Ch 3 Many-to-One Incast Congestion Cascade. */
(() => {
  'use strict';
  window.MLSysFigureLessons = window.MLSysFigureLessons || {};
  window.MLSysFigureLessons['original-v2-congestion-cascade'] = async (root, context) => {
    if (!context.verifiedArtwork || !window.MLSysOriginalPlayer) {
      throw new Error('Verified original artwork and shared player required');
    }
    const svg = context.verifiedArtwork.cloneNode(true);
    const NS = 'http://www.w3.org/2000/svg';
    const vb = svg.viewBox.baseVal;
    const W = vb.width;
    const H = vb.height;
    if (!W || !H) throw new Error('Incast congestion cascade SVG viewBox required');

    root.classList.add('mlsys-original-v2-congestion-cascade');
    if (!svg.getAttribute('font-family')) {
      svg.setAttribute('font-family', 'Helvetica Neue, Helvetica, Arial, sans-serif');
    }
    svg.setAttribute('role', 'img');
    svg.setAttribute(
      'aria-label',
      'Radix-64 leaf switch buffer fill diagram contrasting 63-port RoCE incast against staged 8:1 tree and 1:1 ring collectives.'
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
      d: 'M-16,0h676v330h-676z',
      fill: 'none',
      stroke: 'none',
      'data-mlsys-focus': ''
    });
    const cellLayer = mk('g', { class: 'v2-cc-cells' });
    const flowLayer = mk('g', { class: 'v2-cc-flow' });
    const tokLayer = mk('g', { class: 'v2-cc-tok' });
    overlay.append(focusGuard, cellLayer, flowLayer, tokLayer);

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

    // Exact mlsysim Scenarios.IncastSuperPodUnit (radix-64 NDR leaf switch, 4 MB dynamic port buffer):
    // 63 ingress ports (31 local + 32 spine uplinks) * 50 GB/s = 3.15 TB/s offered, 50 GB/s egress (63x oversubscribed).
    // Net fill = 3.10 TB/s (3.10 MB/us). 4.0 MB buffer = 10 cells of 0.40 MB each (80 us full drain; 250 KB single-path BDP).
    // PAUSE threshold at cell 6 (2.40 MB -> t = 0.7742 us). Full 4.00 MB at t = 1.2903 us (< 5.00 us RTT).
    const BUF_MB = 4.0;
    const CELL_MB = BUF_MB / 10;
    const PAUSE_MB = 6 * CELL_MB;

    const PATTERNS = {
      incast63: {
        name: '63:1 Leaf Incast',
        senders: 63,
        offeredGbs: 3150,
        egressGbs: 50,
        oversub: 63,
        netMbPerUs: 3.1
      },
      tree8: {
        name: '8:1 Staged Fan-In',
        senders: 8,
        offeredGbs: 400,
        egressGbs: 50,
        oversub: 8,
        netMbPerUs: 0.35
      },
      ring1: {
        name: '1:1 Ring AllReduce',
        senders: 1,
        offeredGbs: 50,
        egressGbs: 50,
        oversub: 1,
        netMbPerUs: 0.0
      }
    };

    const STEP_SPEC = [
      { tUs: 0.0, focus: [8, 30, 646, 298], tok: [100, 98] },
      { tUs: (3 * CELL_MB) / 3.1, focus: [12, 32, 642, 296], tok: [232, 135] },
      { tUs: (6 * CELL_MB) / 3.1, focus: [-16, 4, 466, 212], tok: [356, 100] },
      { tUs: (8 * CELL_MB) / 3.1, focus: [-16, 4, 466, 212], tok: [330, 26] },
      { tUs: (10 * CELL_MB) / 3.1, focus: [-16, 4, 670, 218], tok: [-12, 90] },
      { tUs: 5.0, focus: [-16, 4, 670, 324], tok: [7, 139] }
    ];

    const STEPS_BY_PATTERN = {
      incast63: [
        {
          label: 'Converge 63 leaf ports onto 50 GB/s egress',
          description:
            'On a radix-64 NDR leaf switch, at most 63 ingress ports (31 local GPU links plus 32 spine uplinks; 193 further streams in a 256-GPU burst queue at spine switches first) inject 50 GB/s each for 3.15 TB/s into one 400 Gb/s (50 GB/s) egress port (63× oversubscribed).'
        },
        {
          label: 'Fill 3 buffer cells (1.20 MB) by 0.39 μs',
          description:
            'Arrivals (3.15 TB/s) outrun service (0.05 TB/s) by 3.10 MB/μs, filling 3 of the 10 drawn 0.40 MB cells (1.20 MB of the 4 MB port buffer, 24 μs drain wait) by t = 0.39 μs.'
        },
        {
          label: 'Trigger PFC PAUSE at 2.40 MB (0.77 μs)',
          description:
            'At t = 0.77 μs, occupancy crosses the 6-cell PAUSE threshold (2.40 MB) and launches a link-level PFC PAUSE frame toward ingress ports while the remaining 4 headroom cells (1.60 MB) buy only 0.52 μs of absorption.'
        },
        {
          label: 'Fill headroom to 3.20 MB at 1.03 μs',
          description:
            'Because congestion feedback takes a 5 μs round trip (250 KB single-path bandwidth-delay product), all 63 ingress ports keep transmitting unimpeded at t = 1.03 μs, filling 8 of 10 cells (3.20 MB) while PAUSE is in flight.'
        },
        {
          label: 'Overflow 4 MB at 1.29 μs before feedback',
          description:
            'By t = 1.29 μs (about 1.3 μs, barely one-quarter of a 5 μs first-byte ECN round trip), all 10 cells (4.00 MB, 80 μs of egress drain time) saturate and excess packets drop unless larger headroom or staged reductions bound fan-in.'
        },
        {
          label: 'Pass 5.00 μs ECN RTT; risk PFC spreading',
          description:
            'At t = 5.00 μs (one 5 μs round trip after the first queued byte, 15.50 MB net demand), earliest-byte ECN arrives far too late; PFC PAUSE emitted at 0.77 μs completes a 5 μs RTT at t = 5.77 μs (17.90 MB demand), and pausing spine uplinks during an 80 μs drain spreads backpressure.'
        }
      ],
      tree8: [
        {
          label: 'Bound fan-in to 8:1 (400 GB/s vs. 3.15 TB/s)',
          description:
            'Replacing flat 63-port leaf fan-in (3.15 TB/s) with a staged 8:1 tree reduction caps concurrent senders at the 50 GB/s egress port to 8 × 50 GB/s = 400 GB/s (8× oversubscribed instead of 63×).'
        },
        {
          label: 'Queue only 0.14 MB by 0.39 μs (0.35 MB/μs)',
          description:
            'At 0.35 MB/μs net fill, queue occupancy reaches only 0.14 MB (34% of cell 1, 3 μs drain wait) at t = 0.39 μs compared with 1.20 MB under 63:1 incast.'
        },
        {
          label: 'Stay at 0.27 MB at 0.77 μs (no PAUSE)',
          description:
            'At t = 0.77 μs—when 63:1 leaf incast already crossed the 2.40 MB PAUSE threshold—staged 8:1 fan-in has queued only 0.27 MB inside cell 1, keeping PFC PAUSE idle.'
        },
        {
          label: 'Reach 0.36 MB at 1.03 μs inside cell 1',
          description:
            'At t = 1.03 μs, buffered occupancy sits at 0.36 MB (90% of cell 1), leaving 91.0% of the 4 MB dynamic port buffer free.'
        },
        {
          label: 'Hold 0.45 MB at 1.29 μs (vs. 4 MB overflow)',
          description:
            'At t = 1.29 μs—the exact instant 63:1 flat incast overflows all 4.00 MB—staged 8:1 fan-in queues just 0.45 MB (9 μs drain wait).'
        },
        {
          label: 'Queue 1.75 MB at 5.00 μs (11.43 μs to full)',
          description:
            'When the 5 μs ECN round trip completes at t = 5.00 μs, only 1.75 MB (below the 2.40 MB PAUSE threshold) is queued; sustained 8:1 arrivals would take 11.43 μs to fill 4 MB, giving end-to-end rate control over 2× the RTT to react.'
        }
      ],
      ring1: [
        {
          label: 'Match 1:1 ring ingress to 50 GB/s egress',
          description:
            'A point-to-point ring collective replaces 63-port 3.15 TB/s fan-in with 1 sender per hop at 50 GB/s, matching the 50 GB/s egress link rate (1× balanced, ρ = 1.0).'
        },
        {
          label: 'Hold 0.00 MB queue at 0.39 μs (0 MB/μs net)',
          description:
            'Because 50 GB/s ingress equals 50 GB/s egress service, net queue growth is 0.00 MB/μs at t = 0.39 μs and all 10 cells of the 4 MB port buffer stay empty.'
        },
        {
          label: 'Keep PFC PAUSE idle at 0.77 μs (0.00 MB)',
          description:
            'At t = 0.77 μs, occupancy stays at 0.00 MB well below the 2.40 MB PAUSE threshold, emitting zero link-level pause frames.'
        },
        {
          label: 'Stream cut-through at 1.03 μs (250 KB BDP)',
          description:
            'At t = 1.03 μs, bytes stream straight through to the Receiver with only the 250 KB single-path 5 μs bandwidth-delay product in flight on the wire.'
        },
        {
          label: 'Avoid 1.29 μs overflow across all 4 MB',
          description:
            'At t = 1.29 μs—where 63:1 flat incast overflows all 4 MB—the 1:1 ring leaves all 4.00 MB of dynamic port buffer headroom untouched.'
        },
        {
          label: 'Complete 5.00 μs RTT with zero queue delay',
          description:
            'Through t = 5.00 μs and beyond, 1:1 ring scheduling eliminates many-to-one fan-in bursts entirely, trading O(N) hop latency for zero switch buffer saturation.'
        }
      ]
    };

    const steps = STEPS_BY_PATTERN.incast63.map((s) => ({ ...s }));
    let patternKey = 'incast63';
    let currentStep = 0;
    let player = null;

    function syncSteps() {
      const src = STEPS_BY_PATTERN[patternKey];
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
      wrap.className = 'v2-cc-ctrl';
      wrap.textContent = 'Traffic pattern ';
      const sel = document.createElement('select');
      sel.setAttribute('aria-label', 'Traffic pattern');
      sel.append(
        new Option('63:1 Incast (3.15 TB/s, 63×)', 'incast63'),
        new Option('8:1 Staged (400 GB/s, 8×)', 'tree8'),
        new Option('1:1 Ring (50 GB/s, 1×)', 'ring1')
      );
      sel.addEventListener('change', () => {
        patternKey = sel.value;
        syncSteps();
        if (player) player.go(currentStep);
        else paint(currentStep);
      });
      wrap.append(sel);
      return wrap;
    })();

    const tok = mk('circle', {
      r: 5.5,
      fill: '#dc2626',
      stroke: '#ffffff',
      'stroke-width': 1.8,
      'data-motion-object': 'true'
    });
    tokLayer.append(tok);

    const canvas = document.createElement('div');
    canvas.className = 'v2-cc-canvas';
    canvas.tabIndex = 0;
    canvas.setAttribute('aria-label', 'Incast switch buffer occupancy and feedback propagation diagram.');
    canvas.append(svg);

    const liveStrip = document.createElement('div');
    liveStrip.className = 'v2-cc-strip';
    const cards = document.createElement('div');
    cards.className = 'v2-cc-cards';
    const readout = document.createElement('p');
    readout.className = 'v2-cc-readout';

    function tokenPosFor(index) {
      if (patternKey === 'incast63') return STEP_SPEC[index].tok;
      if (patternKey === 'tree8') return index === 0 ? [100, 98] : [232, 135];
      return index === 0 ? [100, 98] : [500, 123];
    }

    function paint(index) {
      currentStep = index;
      const spec = STEP_SPEC[index];
      const pat = PATTERNS[patternKey];
      cellLayer.replaceChildren();
      flowLayer.replaceChildren();

      const occMb = Math.min(BUF_MB, spec.tUs * pat.netMbPerUs);
      const fullCells = Math.min(10, Math.floor((occMb + 1e-6) / CELL_MB));
      const frac = fullCells < 10 ? Math.max(0, Math.min(1, (occMb - fullCells * CELL_MB) / CELL_MB)) : 0;
      const overflowed = occMb >= BUF_MB - 0.005 && pat.netMbPerUs > 0;
      const paused = occMb >= PAUSE_MB - 1e-6;

      for (let i = 0; i < 10; i += 1) {
        const xCell = 260 + 16 * i;
        const inHeadroom = i >= 6;
        const isFull = i < fullCells;
        cellLayer.append(
          mk('rect', {
            x: xCell,
            y: 110,
            width: 16,
            height: 26,
            fill: !isFull ? '#fffbeb' : inHeadroom ? '#fca5a5' : '#fcd34d',
            stroke: !isFull ? '#d97706' : inHeadroom ? '#b91c1c' : '#b45309',
            'stroke-width': 1.1
          })
        );
        if (i === fullCells && frac > 0.01) {
          cellLayer.append(
            mk('rect', {
              x: xCell + 0.6,
              y: 110.6,
              width: Math.max(1.2, 14.8 * frac).toFixed(1),
              height: 24.8,
              fill: inHeadroom ? '#fca5a5' : '#fcd34d'
            })
          );
        }
      }

      cellLayer.append(
        mk('line', {
          x1: 356,
          y1: 104,
          x2: 356,
          y2: 141,
          stroke: '#b91c1c',
          'stroke-width': 2.6
        })
      );

      const drainUs = occMb / 0.05;
      const statusTitle =
        pat.netMbPerUs === 0
          ? '0.00 / 4.00 MB · 1:1 balanced'
          : overflowed
            ? `4.00 / 4.00 MB · FULL (${(BUF_MB / pat.netMbPerUs).toFixed(2)} μs)`
            : `${occMb.toFixed(2)} / 4.00 MB queued`;
      const statusSub =
        pat.netMbPerUs === 0
          ? '50 GB/s in = 50 GB/s out (no queue)'
          : overflowed
            ? 'overflow drops packets (< 5 μs RTT)'
            : paused
              ? 'PAUSE triggered · filling headroom'
              : `drain wait ${drainUs.toFixed(0)} μs at 50 GB/s`;

      cellLayer.append(
        mk('rect', { x: 245, y: 158, width: 190, height: 37, rx: 2, fill: '#fef3c7' }),
        mk(
          'text',
          {
            x: 340,
            y: 173,
            'text-anchor': 'middle',
            'font-size': '11.2',
            'font-weight': '700',
            fill: overflowed ? '#b91c1c' : '#92400e'
          },
          statusTitle
        ),
        mk(
          'text',
          {
            x: 340,
            y: 189,
            'text-anchor': 'middle',
            'font-size': '10.6',
            fill: overflowed ? '#b91c1c' : '#78350f'
          },
          statusSub
        )
      );

      if (paused) {
        flowLayer.append(
          mk('path', {
            d: 'M356,110 V100 H430 V26 H-12 V139 H7',
            fill: 'none',
            stroke: '#dc2626',
            'stroke-width': 2.2,
            'stroke-dasharray': '5 3'
          })
        );
      } else if (patternKey !== 'incast63') {
        flowLayer.append(
          mk('rect', { x: -15, y: 4, width: 452, height: 32, fill: '#ffffff', 'fill-opacity': '0.82' }),
          mk('rect', { x: -15, y: 36, width: 25, height: 112, fill: '#ffffff', 'fill-opacity': '0.82' }),
          mk('rect', { x: 16, y: 152, width: 108, height: 78, rx: 4, fill: '#f8fafc', stroke: '#94a3b8', 'stroke-width': 1 }),
          mk(
            'text',
            { x: 70, y: 178, 'text-anchor': 'middle', 'font-size': '10.6', 'font-weight': '700', fill: '#334155' },
            patternKey === 'tree8' ? '8 active ports' : '1 ring neighbor'
          ),
          mk(
            'text',
            { x: 70, y: 196, 'text-anchor': 'middle', 'font-size': '9.8', fill: '#475569' },
            patternKey === 'tree8' ? '(staged tree fan-in)' : '(point-to-point hop)'
          ),
          mk(
            'text',
            { x: 70, y: 214, 'text-anchor': 'middle', 'font-size': '9.6', 'font-weight': '700', fill: '#15803d' },
            'PAUSE inactive'
          )
        );
      }

      if (patternKey !== 'incast63') {
        const barW = Math.max(8, (480 * pat.offeredGbs) / 3150);
        flowLayer.append(
          mk('rect', { x: 158, y: 271, width: 490, height: 50, fill: '#ffffff' }),
          mk('rect', {
            x: 160,
            y: 274,
            width: barW.toFixed(1),
            height: 20,
            fill: '#fef3c7',
            stroke: '#d97706',
            'stroke-width': 1.2
          }),
          mk(
            'text',
            { x: Math.max(174, 168 + barW), y: 288, 'font-size': '12', 'font-weight': '700', fill: '#b45309' },
            `${pat.offeredGbs} GB/s (${pat.name})`
          ),
          mk('rect', { x: 160, y: 300, width: 8, height: 20, fill: '#d97706' }),
          mk('text', { x: 174, y: 314, 'font-size': '12', 'font-weight': '700', fill: '#b45309' }, '50 GB/s'),
          mk(
            'text',
            {
              x: 640,
              y: 314,
              'text-anchor': 'end',
              'font-size': '12',
              'font-weight': '700',
              fill: pat.oversub > 1 ? '#b45309' : '#15803d'
            },
            pat.oversub > 1 ? `${pat.oversub}× oversubscribed` : '1× matched (0 B queued)'
          )
        );
      }

      const tp = tokenPosFor(index);
      tok.setAttribute('cx', String(tp[0]));
      tok.setAttribute('cy', String(tp[1]));
      tok.setAttribute('fill', paused ? '#dc2626' : patternKey === 'ring1' ? '#15803d' : '#d97706');
      setFocus(...spec.focus);

      const overflowTimeText =
        pat.netMbPerUs > 0 ? `${(BUF_MB / pat.netMbPerUs).toFixed(2)} μs` : 'Never (ρ = 1.0)';
      const offeredLabel = pat.offeredGbs >= 1000 ? `${(pat.offeredGbs / 1000).toFixed(2)} TB/s` : `${pat.offeredGbs} GB/s`;

      liveStrip.innerHTML = `
        <span><strong>t = ${spec.tUs.toFixed(2)} μs</strong> (ECN RTT 5.00 μs)</span>
        <span>Offered <strong>${offeredLabel}</strong> / 50 GB/s (${pat.oversub}×)</span>
        <span class="${overflowed ? 'is-alert' : 'is-ok'}">Queue <strong>${occMb.toFixed(2)} / 4.00 MB</strong> (full: ${overflowTimeText})</span>
      `;

      cards.innerHTML = `
        <div class="v2-cc-card">
          <span>Elapsed Burst Time</span>
          <strong>t = ${spec.tUs.toFixed(2)} μs (ECN RTT = 5.00 μs)</strong>
        </div>
        <div class="v2-cc-card">
          <span>Offered / Egress Rate</span>
          <strong>${offeredLabel} / 50 GB/s (${pat.oversub}×)</strong>
        </div>
        <div class="v2-cc-card ${overflowed ? 'is-alert' : ''}">
          <span>Buffer Occupancy & Fill Time</span>
          <strong>${occMb.toFixed(2)} / 4.00 MB · Full in ${overflowTimeText}</strong>
        </div>
      `;

      readout.textContent =
        pat.netMbPerUs === 0
          ? 'Point-to-point ring AllReduce matches 50 GB/s ingress to 50 GB/s egress (ρ = 1.0), eliminating many-to-one fan-in queueing.'
          : patternKey === 'tree8'
            ? `Staged 8:1 reduction lowers net fill to 0.35 MB/μs, extending 4 MB fill time under sustained arrivals from 1.29 μs to 11.43 μs (> 2× the 5.00 μs ECN RTT).`
            : `Queue Q(t) = min(4.00 MB, 3.10 MB/μs × ${spec.tUs.toFixed(2)} μs) = ${occMb.toFixed(2)} MB · Drain delay = ${drainUs.toFixed(0)} μs · PFC PAUSE RTT lands at 5.77 μs.`;

      root.dataset.step = String(index);
      root.dataset.pattern = patternKey;
      root.dataset.occupancyMb = occMb.toFixed(2);
    }

    player = window.MLSysOriginalPlayer.create({
      root,
      outer: context.outer,
      layout: 'compact',
      title: 'Why does a 63-port leaf incast burst overflow a 4 MB port buffer before 5 μs feedback arrives?',
      intro:
        'Trace 63 leaf ingress ports injecting 3.15 TB/s into one 50 GB/s egress port until its 4 MB buffer overflows in 1.29 μs before 5 μs feedback arrives.',
      scope:
        'Modeled physically realizable single-switch RoCE fan-in from mlsysim Scenarios.IncastSuperPodUnit (IncastBurst): radix-64 NDR leaf switch with up to 63 ingress ports (31 local GPU links plus 32 spine uplinks; 193 further streams in a 256-GPU burst queue upstream at spine switches first) at 50 GB/s each (3.15 TB/s offered, 3.10 TB/s net fill) targeting one 400 Gb/s (50 GB/s) egress port with a 4 MB dynamic port buffer (10 cells × 0.40 MB, 80 μs full drain time) and a 5 μs feedback round trip (250 KB single-path BDP). Staged 8:1 and 1:1 ring modes illustrate spatial collective mitigation.',
      viewControls,
      steps,
      render(i, { stage, details }) {
        if (!canvas.isConnected) stage.append(canvas, liveStrip);
        if (details && !cards.isConnected) details.append(cards, readout);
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
