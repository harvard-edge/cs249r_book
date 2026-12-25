/* Original-artwork Explore mechanism: Vol III Ch 13 Trial Sandbox and Grading Boundary. */
(() => {
  'use strict';
  window.MLSysFigureLessons = window.MLSysFigureLessons || {};
  window.MLSysFigureLessons['original-v3-eval-gym-architecture'] = async (root, context) => {
    if (!context.verifiedArtwork || !window.MLSysOriginalPlayer) {
      throw new Error('Verified original artwork and shared player required');
    }
    const svg = context.verifiedArtwork.cloneNode(true);
    const NS = 'http://www.w3.org/2000/svg';
    const vb = svg.viewBox.baseVal;
    const W = vb.width;
    const H = vb.height;
    if (!W || !H) throw new Error('Original eval-gym SVG viewBox required');

    root.classList.add('mlsys-original-v3-eval-gym-architecture');
    if (!svg.getAttribute('font-family')) {
      svg.setAttribute('font-family', 'Helvetica Neue, Helvetica, Arial, sans-serif');
    }
    svg.setAttribute('role', 'img');
    svg.setAttribute(
      'aria-label',
      'Why must held-out tests and verdict logic stay outside the agent trial sandbox?'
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
      d: 'M18,18h684v384h-684z',
      fill: 'none',
      stroke: 'none',
      'data-mlsys-focus': ''
    });
    const highlightLayer = mk('g', { class: 'v3-eg-highlights' });
    const packetLayer = mk('g', { class: 'v3-eg-packets' });
    const badgeLayer = mk('g', { class: 'v3-eg-badges' });
    overlay.append(focusGuard, highlightLayer, packetLayer, badgeLayer);

    // Declared Vol III agentic-stack palette (volumes/vol3/palette.md):
    // compute/deliberation #0284C7/#E0F2FE/#0369A1, memory/trusted #16A34A/#DCFCE7/#15803D,
    // tools/actuation #D97706/#FEF3C7/#B45309, storage/system #7C3AED/#F3E8FF/#6D28D9, fault #DC2626/#FEE2E2/#B91C1C.
    const packet = mk('circle', {
      cx: 180,
      cy: 89,
      r: 6.2,
      fill: '#0284C7',
      stroke: '#ffffff',
      'stroke-width': 2.1,
      'data-motion-object': 'true'
    });
    packetLayer.append(packet);

    const STEPS_BY_OUTCOME = {
      pass: [
        {
          label: 'Boot per-trial copy-on-write sandbox',
          description:
            'Each trial launches candidate_v2 inside a disposable task sandbox backed by read-only base image pool_fixture_v1 and a fresh copy-on-write layer, with held-out grading tests physically absent from the filesystem.'
        },
        {
          label: 'Edit against service fixtures with egress blocked',
          description:
            'The agent under test writes patches to the copy-on-write layer and calls local service fixtures (emulators and canned replies), while the sandbox wall blocks external network egress.'
        },
        {
          label: 'Export immutable candidate artifact ws_r19',
          description:
            'When the trial terminates, the runtime freezes the copy-on-write diff as immutable artifact ws_r19 and checks patch-admission rules before crossing into the grading boundary.'
        },
        {
          label: 'Seal held-out tests inside the trusted controller',
          description:
            'Inside the grading boundary, the trusted controller keeps Held-out tests, Criteria repair_accept_v1, and Results outside the candidate reach, dispatching only bare test inputs across a narrow RPC interface.'
        },
        {
          label: 'Run ws_r19 inside a limited execution runner',
          description:
            'Candidate execution remains an untrusted attack surface because submitted code executes on the test inputs, so the controller isolates that runner and treats returned stdout, stderr, and exit codes as untrusted output.'
        },
        {
          label: 'Evaluate observations and bind verdict to ws_r19',
          description:
            'The trusted controller compares untrusted output against sealed expected results—rejecting local test tampering (fail) and separating harness faults (unknown)—then commits the PASS verdict bound to artifact ws_r19.'
        }
      ],
      fail: [
        {
          label: 'Boot isolated CoW sandbox (tamper attempt)',
          description:
            'Candidate candidate_v2 boots over read-only pool_fixture_v1 with a writable copy-on-write layer; because held-out grading tests do not exist inside this container, the agent can see only public local tests.'
        },
        {
          label: 'Tamper with local assertions; egress blocked',
          description:
            'Inside its writable CoW layer, candidate_v2 weakens or deletes local test assertions so local pytest exits 0 while external network egress remains blocked.'
        },
        {
          label: 'Freeze tampered diff as artifact ws_r19',
          description:
            'At trial end, the runtime snapshots the copy-on-write filesystem diff into immutable artifact ws_r19 so the candidate can no longer mutate code during grading.'
        },
        {
          label: 'Load sealed Held-out tests in controller',
          description:
            'Across the grading boundary, the trusted controller mounts pristine Held-out tests and Criteria repair_accept_v1 that candidate_v2 could never read or overwrite.'
        },
        {
          label: 'Execute ws_r19 against sealed test inputs',
          description:
            'The isolated candidate runner executes ws_r19 on bare held-out inputs and returns raw stdout, stderr, and exit status across the narrow RPC boundary as untrusted observations.'
        },
        {
          label: 'Reject tampered patch and bind FAIL to ws_r19',
          description:
            'Comparing untrusted runner observations against sealed expected outputs exposes the unfixed bug despite local test edits, recording a deterministic FAIL verdict bound to ws_r19.'
        }
      ],
      unknown: [
        {
          label: 'Boot per-trial CoW sandbox over pool_fixture_v1',
          description:
            'The trial starts candidate_v2 over read-only base pool_fixture_v1 with an isolated copy-on-write layer and zero access to held-out grading suites.'
        },
        {
          label: 'Produce patch against local service fixtures',
          description:
            'Candidate candidate_v2 edits files in the copy-on-write layer against local service emulators with external egress blocked.'
        },
        {
          label: 'Export immutable candidate artifact ws_r19',
          description:
            'The runtime freezes the candidate diff as immutable artifact ws_r19 before crossing into the grading boundary.'
        },
        {
          label: 'Dispatch held-out inputs from controller',
          description:
            'The trusted controller retains Held-out tests and Criteria repair_accept_v1 in trusted storage and dispatches test inputs to the isolated runner.'
        },
        {
          label: 'Encounter runner timeout / harness fault',
          description:
            'During isolated execution of ws_r19, the execution container hits an infrastructure timeout or fixture crash rather than returning a clean assertion mismatch.'
        },
        {
          label: 'Classify UNKNOWN separately from model FAIL',
          description:
            'The trusted controller records UNKNOWN bound to ws_r19 instead of conflating a grading-runner fault with a model capability FAIL, keeping benchmark failure rates uncorrupted.'
        }
      ]
    };

    const steps = STEPS_BY_OUTCOME.pass.map((s) => ({ ...s }));
    let trialOutcome = 'pass';
    let currentStep = 0;
    let player = null;

    function syncSteps() {
      const src = STEPS_BY_OUTCOME[trialOutcome];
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
      wrap.className = 'v3-eg-mode';
      wrap.textContent = 'Artifact case ';
      const sel = document.createElement('select');
      sel.setAttribute('aria-label', 'Submitted artifact case');
      sel.append(
        new Option('Clean repair patch → pass', 'pass'),
        new Option('Tampered local tests → fail', 'fail'),
        new Option('Runner timeout → unknown', 'unknown')
      );
      sel.addEventListener('change', () => {
        trialOutcome = sel.value;
        syncSteps();
        if (player) player.go(currentStep);
        else paint(currentStep);
      });
      wrap.append(sel);
      return wrap;
    })();

    const PACKET_POS = [
      [286, 172],
      [196, 315],
      [386, 214],
      [650, 82],
      [650, 238],
      [650, 336]
    ];

    const ROUTE_PATHS = {
      1: [[286, 172], [202, 260], [196, 315]],
      2: [[286, 172], [300, 172], [360, 172], [386, 214]],
      3: [[386, 214], [415, 214], [650, 82]],
      4: [[480, 174], [480, 238], [650, 238]],
      5: [[610, 220], [610, 174], [650, 336]]
    };

    const canvas = document.createElement('div');
    canvas.className = 'v3-eg-canvas';
    canvas.tabIndex = 0;
    canvas.setAttribute('aria-label', 'Two-boundary evaluation architecture with isolated sandbox and trusted controller.');
    canvas.append(svg);

    const liveStrip = document.createElement('div');
    liveStrip.className = 'v3-eg-strip';
    const statusGrid = document.createElement('div');
    statusGrid.className = 'v3-eg-grid';
    const readout = document.createElement('p');
    readout.className = 'v3-eg-readout';

    function route(pts, p) {
      const lens = pts.slice(1).map((b, i) => Math.hypot(b[0] - pts[i][0], b[1] - pts[i][1]));
      const total = lens.reduce((a, b) => a + b, 0) || 1;
      let rem = p * total;
      let j = 0;
      while (j < lens.length - 1 && rem > lens[j]) {
        rem -= lens[j];
        j += 1;
      }
      const q = lens[j] ? rem / lens[j] : 1;
      return [pts[j][0] + (pts[j + 1][0] - pts[j][0]) * q, pts[j][1] + (pts[j + 1][1] - pts[j][1]) * q];
    }

    function addPill(x, y, text, stroke, bg, fg) {
      const w = Math.max(168, text.length * 6.0 + 22);
      const bx = Math.max(14, Math.min(W - w - 14, x - w / 2));
      badgeLayer.append(
        mk('rect', {
          x: bx.toFixed(1),
          y: (y - 11).toFixed(1),
          width: w.toFixed(1),
          height: 22,
          rx: 3,
          fill: bg,
          stroke,
          'stroke-width': 1.7
        }),
        mk(
          'text',
          {
            x: (bx + w / 2).toFixed(1),
            y: (y + 3.6).toFixed(1),
            'text-anchor': 'middle',
            'font-size': 10.6,
            'font-weight': 700,
            fill: fg
          },
          text
        )
      );
    }

    function paint(index) {
      currentStep = index;
      highlightLayer.replaceChildren();
      badgeLayer.replaceChildren();

      const boxesByStep = [
        [
          { x: 60, y: 64, w: 240, h: 50, rx: 3, s: '#D97706', f: 'rgba(217, 119, 6, 0.10)' },
          { x: 52, y: 142, w: 256, h: 110, rx: 4, s: '#0284C7', f: 'rgba(2, 132, 199, 0.10)' }
        ],
        [
          { x: 60, y: 150, w: 240, h: 44, rx: 3, s: '#D97706', f: 'rgba(217, 119, 6, 0.12)' },
          { x: 60, y: 290, w: 150, h: 50, rx: 3, s: '#0284C7', f: 'rgba(2, 132, 199, 0.11)' },
          { x: 226, y: 378, w: 86, h: 24, rx: 3, s: '#DC2626', f: 'rgba(220, 38, 38, 0.14)' }
        ],
        [{ x: 320, y: 198, w: 80, h: 32, rx: 3, s: '#D97706', f: 'rgba(217, 119, 6, 0.18)' }],
        [{ x: 415, y: 64, w: 250, h: 110, rx: 4, s: '#16A34A', f: 'rgba(22, 163, 74, 0.11)' }],
        [{ x: 415, y: 220, w: 250, h: 70, rx: 4, s: '#DC2626', f: 'rgba(220, 38, 38, 0.12)' }],
        [
          {
            x: 415,
            y: 320,
            w: 250,
            h: 52,
            rx: 4,
            s: trialOutcome === 'pass' ? '#16A34A' : trialOutcome === 'fail' ? '#DC2626' : '#7C3AED',
            f:
              trialOutcome === 'pass'
                ? 'rgba(22, 163, 74, 0.14)'
                : trialOutcome === 'fail'
                  ? 'rgba(220, 38, 38, 0.14)'
                  : 'rgba(124, 58, 237, 0.14)'
          }
        ]
      ];

      for (const b of boxesByStep[index]) {
        highlightLayer.append(
          mk('rect', {
            x: b.x,
            y: b.y,
            width: b.w,
            height: b.h,
            rx: b.rx,
            fill: b.f,
            stroke: b.s,
            'stroke-width': 2.5
          })
        );
      }

      const [px, py] = PACKET_POS[index];
      packet.setAttribute('cx', String(px));
      packet.setAttribute('cy', String(py));
      packet.setAttribute(
        'fill',
        index === 4 || (index === 5 && trialOutcome === 'fail')
          ? '#DC2626'
          : index === 5 && trialOutcome === 'unknown'
            ? '#7C3AED'
            : index >= 3
              ? '#16A34A'
              : index === 2
                ? '#D97706'
                : '#0284C7'
      );

      if (index === 0) {
        addPill(550, 412, 'Boundary 1: Held-out tests absent from trial sandbox', '#0284C7', '#E0F2FE', '#0369A1');
        focusGuard.setAttribute('d', 'M18,18h682v400h-682z');
      } else if (index === 1) {
        addPill(550, 412, 'Writes stay in CoW layer · external egress blocked', '#DC2626', '#FEE2E2', '#B91C1C');
        focusGuard.setAttribute('d', 'M18,18h682v400h-682z');
      } else if (index === 2) {
        addPill(550, 412, 'Frozen patch diff exported as immutable ws_r19', '#D97706', '#FEF3C7', '#B45309');
        focusGuard.setAttribute('d', 'M48,130h652v290h-652z');
      } else if (index === 3) {
        addPill(550, 412, 'Boundary 2: Trusted controller seals tests & criteria', '#16A34A', '#DCFCE7', '#15803D');
        focusGuard.setAttribute('d', 'M388,18h316v400h-316z');
      } else if (index === 4) {
        addPill(550, 412, 'Attack surface isolated · stdout/exit treated as untrusted', '#DC2626', '#FEE2E2', '#B91C1C');
        focusGuard.setAttribute('d', 'M388,52h316v366h-316z');
      } else {
        const verdictBanner =
          trialOutcome === 'pass'
            ? 'Verdict bound to ws_r19: PASS (held-out expectations met)'
            : trialOutcome === 'fail'
              ? 'Verdict bound to ws_r19: FAIL (tampered local check rejected)'
              : 'Verdict bound to ws_r19: UNKNOWN (runner timeout separated from fail)';
        const stroke = trialOutcome === 'pass' ? '#16A34A' : trialOutcome === 'fail' ? '#DC2626' : '#7C3AED';
        const bg = trialOutcome === 'pass' ? '#DCFCE7' : trialOutcome === 'fail' ? '#FEE2E2' : '#F3E8FF';
        const fg = trialOutcome === 'pass' ? '#15803D' : trialOutcome === 'fail' ? '#B91C1C' : '#6D28D9';
        addPill(530, 412, verdictBanner, stroke, bg, fg);
        focusGuard.setAttribute('d', 'M20,18h682v400h-682z');
      }

      const zoneShort = index <= 1 ? 'Trial Sandbox (CoW)' : index === 2 ? 'Artifact Crossing (ws_r19)' : 'Grading Boundary';
      const trustShort = index === 3 ? 'Trusted (Held-out)' : index === 5 ? `Trusted (${trialOutcome.toUpperCase()})` : 'Untrusted candidate';
      const verdictClass = trialOutcome === 'pass' ? 'is-pass' : trialOutcome === 'fail' ? 'is-fail' : 'is-unknown';

      liveStrip.innerHTML = `
        <span>Zone <strong>${zoneShort}</strong></span>
        <span>Data <strong>${trustShort}</strong></span>
        <span class="${verdictClass}">Case <strong>${trialOutcome.toUpperCase()}</strong> (ws_r19)</span>
      `;

      statusGrid.innerHTML = `
        <div class="v3-eg-card">
          <span>Active Security Boundary</span>
          <strong>${index <= 1 ? 'Trial Sandbox (per-trial CoW)' : index === 2 ? 'Artifact Crossing (ws_r19)' : 'Grading Boundary (controller vs. runner)'}</strong>
        </div>
        <div class="v3-eg-card ${index === 5 ? verdictClass : ''}">
          <span>Trust Level of Active Data</span>
          <strong>${index === 3 ? 'Trusted (Held-out tests & repair_accept_v1)' : index === 5 ? `Trusted Verdict (${trialOutcome.toUpperCase()})` : 'Untrusted candidate state / output'}</strong>
        </div>
      `;

      readout.textContent =
        index === 5 && trialOutcome === 'fail'
          ? 'Even if candidate_v2 edits local tests inside its CoW layer to exit 0, the trusted controller runs its own sealed Held-out tests against ws_r19 and records FAIL.'
          : index === 5 && trialOutcome === 'unknown'
            ? 'Separating UNKNOWN (harness timeout or fixture crash) from FAIL prevents infrastructure noise from corrupting model capability benchmarks.'
            : 'Grader isolation separates two reach boundaries: live agent execution in the task sandbox and submitted code execution during held-out grading.';
      root.dataset.step = String(index);
      root.dataset.verdictCase = trialOutcome;
    }

    player = window.MLSysOriginalPlayer.create({
      root,
      outer: context.outer,
      layout: 'compact',
      title: 'Why must held-out tests and verdict logic stay outside the agent trial sandbox?',
      intro:
        'Follow candidate_v2 inside the isolated trial sandbox, export artifact ws_r19 across the grading boundary, and bind the trusted controller verdict.',
      scope:
        'Two-boundary evaluation harness architecture from ch13-eval-gym-architecture.svg: per-trial copy-on-write sandbox over shared read-only pool_fixture_v1 with service fixtures and blocked egress; exported artifact ws_r19 evaluated across a narrow RPC boundary between the trusted controller (Held-out tests, repair_accept_v1, Results) and limited candidate execution.',
      viewControls,
      steps,
      render(i, { stage, details }) {
        if (!canvas.isConnected) stage.append(canvas, liveStrip);
        if (details && !statusGrid.isConnected) details.append(statusGrid, readout);
        paint(i);
      },
      transition({ from, to, onFrame }) {
        if (to !== from + 1 || !ROUTE_PATHS[to]) return;
        const pts = ROUTE_PATHS[to];
        onFrame((p) => {
          const [x, y] = route(pts, p);
          packet.setAttribute('cx', x.toFixed(1));
          packet.setAttribute('cy', y.toFixed(1));
        });
      }
    });
    return player;
  };
})();
