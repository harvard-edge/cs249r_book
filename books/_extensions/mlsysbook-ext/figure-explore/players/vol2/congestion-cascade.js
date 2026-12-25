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
    svg.setAttribute('role', 'img');
    svg.setAttribute(
      'aria-label',
      'Many-to-one switch buffer fill diagram contrasting 256-sender RoCE incast against staged 8:1 tree and 1:1 ring collectives.'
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

    const PATTERNS = {
      incast256: {
        name: '256:1 Flat Incast',
        senders: 256,
        offeredGbs: 12800,
        egressGbs: 50,
        oversub: 256,
        netMbPerUs: 12.75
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

    // Exact time instants: 3*3.2/12.75 = 0.7529 us; 6*3.2/12.75 = 1.5059 us; 8*3.2/12.75 = 2.0078 us; 10*3.2/12.75 = 2.5098 us.
    const STEP_SPEC = [
      { tUs: 0.0, focus: [8, 30, 646, 298], tok: [100, 98] },
      { tUs: 3 * 3.2 / 12.75, focus: [12, 32, 642, 296], tok: [232, 135] },
      { tUs: 6 * 3.2 / 12.75, focus: [-16, 4, 466, 212], tok: [356, 100] },
      { tUs: 8 * 3.2 / 12.75, focus: [-16, 4, 466, 212], tok: [315, 26] },
      { tUs: 10 * 3.2 / 12.75, focus: [-16, 4, 670, 218], tok: [-12, 90] },
      { tUs: 5.0, focus: [-16, 4, 670, 324], tok: [7, 139] }
    ];

    const STEPS_BY_PATTERN = {
      incast256: [
        {
          label: 'Align 256 senders onto one 50 GB/s port',
          description:
            'At t = 0.00 μs, 256 scalable-unit GPUs align on a flat fan-in toward one Receiver; each injects 50 GB/s for 12.8 TB/s of offered traffic into one 400 Gb/s (50 GB/s) switch egress port (256× oversubscribed).'
        },
        {
          label: 'Fill 3 buffer cells (9.6 MB) by 0.75 μs',
          description:
            'Arrivals (12.8 TB/s) outrun service (0.05 TB/s) by 12.75 MB/μs, filling 3 of the 10 drawn 3.2 MB cells (9.6 MB, 192 μs of queued egress drain delay) at t = 0.75 μs.'
        },
        {
          label: 'Trigger PFC PAUSE at 19.2 MB (1.51 μs)',
          description:
            'At t = 1.51 μs, queue occupancy crosses the 6-cell PAUSE threshold (19.2 MB) and launches a link-level PFC PAUSE frame while the remaining 4 headroom cells (12.8 MB) buy only 1.00 μs of absorption.'
        },
        {
          label: 'Fill headroom to 25.6 MB at 2.01 μs',
          description:
            'Because feedback takes a 5 μs round trip (250 KB single-link bandwidth-delay product), all 256 GPUs continue injecting unimpeded at t = 2.01 μs, filling 8 of 10 cells (25.6 MB) while PAUSE is still in flight.'
        },
        {
          label: 'Overflow 32 MB at 2.51 μs before feedback',
          description:
            'At t = 2.51 μs—halfway through a 5 μs first-byte ECN round trip—all 10 cells (32.0 MB, 640 μs of egress drain time) saturate and excess packets drop unless topology bounds the fan-in.'
        },
        {
          label: 'Pass 5.00 μs ECN RTT; risk PFC spreading',
          description:
            'At t = 5.00 μs (one 5 μs round trip after the first queued byte, 63.75 MB net demand), even earliest-byte ECN arrives too late; a PFC PAUSE emitted at 1.51 μs lands at t = 6.51 μs (82.95 MB demand), and pausing upstream links during a 640 μs drain risks fabric-wide backpressure.'
        }
      ],
      tree8: [
        {
          label: 'Bound fan-in to 8:1 (400 GB/s offered)',
          description:
            'Replacing flat 256-sender fan-in (12.8 TB/s) with a staged 8:1 tree reduction limits concurrent senders at the 50 GB/s egress port to 8 × 50 GB/s = 400 GB/s (8× oversubscribed instead of 256×).'
        },
        {
          label: 'Queue only 0.3 MB by 0.75 μs (0.35 MB/μs)',
          description:
            'At 0.35 MB/μs net fill, queue occupancy reaches only 0.26 MB (8% of cell 1, 5 μs drain wait) by t = 0.75 μs instead of 9.6 MB under 256:1 incast.'
        },
        {
          label: 'Stay at 0.5 MB at 1.51 μs (no PAUSE)',
          description:
            'At t = 1.51 μs—when 256:1 incast already crossed 19.2 MB—the staged 8:1 burst has queued only 0.53 MB, keeping PFC PAUSE completely inactive.'
        },
        {
          label: 'Reach 0.7 MB at 2.01 μs inside cell 1',
          description:
            'At t = 2.01 μs, buffered occupancy sits at 0.70 MB (22% of cell 1), leaving 97.8% of the 32 MB switch buffer open.'
        },
        {
          label: 'Hold 0.9 MB at 2.51 μs (vs. 256:1 overflow)',
          description:
            'At t = 2.51 μs—the exact instant 256:1 flat incast overflows all 32 MB—staged 8:1 fan-in queues just 0.88 MB (18 μs drain wait).'
        },
        {
          label: 'Queue 1.8 MB at 5.00 μs (91.43 μs to full)',
          description:
            'When the 5 μs ECN feedback round trip completes at t = 5.00 μs, only 1.75 MB (54.7% of cell 1) is queued; sustained 8:1 arrivals would need 91.43 μs to fill 32 MB, giving end-to-end rate control ample time to react.'
        }
      ],
      ring1: [
        {
          label: 'Match 1:1 ring ingress to 50 GB/s egress',
          description:
            'A point-to-point ring collective replaces 256-sender 12.8 TB/s fan-in with 1 sender per hop at 50 GB/s, matching the 50 GB/s egress link rate (1× balanced, ρ = 1.0).'
        },
        {
          label: 'Hold 0.0 MB queue at 0.75 μs (0 MB/μs net)',
          description:
            'Because 50 GB/s ingress equals 50 GB/s egress service, net queue growth is 0.00 MB/μs at t = 0.75 μs and all 10 buffer cells remain empty.'
        },
        {
          label: 'Keep PFC PAUSE idle at 1.51 μs (0.0 MB)',
          description:
            'At t = 1.51 μs, occupancy stays at 0.0 MB far below the 19.2 MB PAUSE threshold, emitting zero link-level pause frames.'
        },
        {
          label: 'Stream cut-through at 2.01 μs (250 KB BDP)',
          description:
            'At t = 2.01 μs, bytes stream straight through to the Receiver with only the 250 KB single-path 5 μs bandwidth-delay product in flight on the wire.'
        },
        {
          label: 'Avoid 2.51 μs overflow across all 32 MB',
          description:
            'At t = 2.51 μs—where 256:1 flat incast overflows all 32 MB—the 1:1 ring keeps all 32.0 MB of switch buffer headroom untouched.'
        },
        {
          label: 'Complete 5.00 μs RTT with zero queue delay',
          description:
            'Through t = 5.00 μs and beyond, 1:1 ring scheduling eliminates many-to-one fan-in bursts entirely, trading O(N) hop latency for zero switch buffer saturation.'
        }
      ]
    };

    const steps = STEPS_BY_PATTERN.incast256.map((s) => ({ ...s }));
    let patternKey = 'incast256';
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
        new Option('256:1 Incast (12.8 TB/s, 256×)', 'incast256'),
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
      if (patternKey === 'incast256') return STEP_SPEC[index].tok;
      if (patternKey === 'tree8') return index === 0 ? [100, 98] : [232, 135];
      return index === 0 ? [100, 98] : [500, 123];
    }

    function paint(index) {
      currentStep = index;
      const spec = STEP_SPEC[index];
      const pat = PATTERNS[patternKey];
      cellLayer.replaceChildren();
      flowLayer.replaceChildren();

      const occMb = Math.min(32.0, spec.tUs * pat.netMbPerUs);
      const fullCells = Math.min(10, Math.floor((occMb + 1e-6) / 3.2));
      const frac = fullCells < 10 ? Math.max(0, Math.min(1, (occMb - fullCells * 3.2) / 3.2)) : 0;
      const overflowed = occMb >= 31.99 && pat.netMbPerUs > 0;
      const paused = occMb >= 19.2 - 1e-6;

      // Redraw all 10 buffer cell bases + exact continuous fractional fill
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
          ? '0.0 / 32.0 MB · 1:1 balanced'
          : overflowed
            ? `32.0 / 32.0 MB · FULL (${(32.0 / pat.netMbPerUs).toFixed(2)} μs)`
            : `${occMb.toFixed(2)} / 32.0 MB queued`;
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
      } else if (patternKey !== 'incast256') {
        // Visually mute inactive static PAUSE arrow and update sender group badge when 8:1 or 1:1 is active:
        flowLayer.append(
          mk('rect', { x: -15, y: 4, width: 452, height: 32, fill: '#ffffff', 'fill-opacity': '0.82' }),
          mk('rect', { x: -15, y: 36, width: 25, height: 112, fill: '#ffffff', 'fill-opacity': '0.82' }),
          mk('rect', { x: 16, y: 152, width: 108, height: 78, rx: 4, fill: '#f8fafc', stroke: '#94a3b8', 'stroke-width': 1 }),
          mk(
            'text',
            { x: 70, y: 178, 'text-anchor': 'middle', 'font-size': '10.6', 'font-weight': '700', fill: '#334155' },
            patternKey === 'tree8' ? '8 active senders' : '1 ring neighbor'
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

      if (patternKey !== 'incast256') {
        const barW = Math.max(2, (480 * pat.offeredGbs) / 12800);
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
            { x: Math.max(170, 168 + barW), y: 288, 'font-size': '12', 'font-weight': '700', fill: '#b45309' },
            `${pat.offeredGbs} GB/s (${pat.name})`
          ),
          mk('rect', { x: 160, y: 300, width: 2, height: 20, fill: '#d97706' }),
          mk('text', { x: 170, y: 314, 'font-size': '12', 'font-weight': '700', fill: '#b45309' }, '50 GB/s'),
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
        pat.netMbPerUs > 0 ? `${(32.0 / pat.netMbPerUs).toFixed(2)} μs` : 'Never (ρ = 1.0)';
      const offeredLabel = pat.offeredGbs >= 1000 ? `${(pat.offeredGbs / 1000).toFixed(1)} TB/s` : `${pat.offeredGbs} GB/s`;

      liveStrip.innerHTML = `
        <span><strong>t = ${spec.tUs.toFixed(2)} μs</strong> (ECN RTT 5.00 μs)</span>
        <span>Offered <strong>${offeredLabel}</strong> / 50 GB/s (${pat.oversub}×)</span>
        <span class="${overflowed ? 'is-alert' : 'is-ok'}">Queue <strong>${occMb.toFixed(2)} / 32.0 MB</strong> (full: ${overflowTimeText})</span>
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
          <strong>${occMb.toFixed(2)} / 32.0 MB · Full in ${overflowTimeText}</strong>
        </div>
      `;

      readout.textContent =
        pat.netMbPerUs === 0
          ? 'Point-to-point ring AllReduce matches 50 GB/s ingress to 50 GB/s egress (ρ = 1.0), eliminating many-to-one fan-in queueing.'
          : patternKey === 'tree8'
            ? `Staged 8:1 reduction lowers net fill to 0.35 MB/μs, extending 32 MB fill time under sustained arrivals from 2.51 μs to 91.43 μs (well past the 5.00 μs ECN RTT).`
            : `Queue Q(t) = min(32.0 MB, 12.75 MB/μs × ${spec.tUs.toFixed(2)} μs) = ${occMb.toFixed(2)} MB · Drain delay = ${drainUs.toFixed(0)} μs · PFC PAUSE RTT lands at 6.51 μs.`;

      root.dataset.step = String(index);
      root.dataset.pattern = patternKey;
      root.dataset.occupancyMb = occMb.toFixed(2);
    }

    player = window.MLSysOriginalPlayer.create({
      root,
      outer: context.outer,
      layout: 'compact',
      title: 'Why does a 256-GPU incast burst overflow a 32 MB switch buffer before 5 μs feedback arrives?',
      intro:
        'Trace 256 senders injecting 12.8 TB/s into one 50 GB/s switch port until its 32 MB buffer overflows in 2.51 μs before 5 μs feedback arrives.',
      scope:
        'Modeled worst-case RoCE fan-in from mlsysim Scenarios.IncastSuperPodUnit (IncastBurst): 256 scalable-unit GPUs at 50 GB/s each (12.8 TB/s offered) targeting one 400 Gb/s (50 GB/s) egress port with a 32 MB buffer (10 cells × 3.2 MB, 640 μs full drain time) and a 5 μs feedback round trip (250 KB single-path BDP). Staged 8:1 and 1:1 ring modes illustrate spatial collective mitigation under identical link rates.',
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
