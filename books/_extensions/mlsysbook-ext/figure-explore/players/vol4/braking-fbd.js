/* Original-artwork Explore mechanism: Vol IV Ch 2 Three Physical Ceilings on the Braking Base. */
(() => {
  'use strict';
  window.MLSysFigureLessons = window.MLSysFigureLessons || {};
  window.MLSysFigureLessons['original-v4-02-braking-fbd'] = async (root, context) => {
    if (!context.verifiedArtwork || !window.MLSysOriginalPlayer) {
      throw new Error('Verified original artwork and shared player required');
    }
    const svg = context.verifiedArtwork.cloneNode(true);
    const NS = 'http://www.w3.org/2000/svg';
    const vb = svg.viewBox.baseVal;
    const W = vb.width;
    const H = vb.height;
    if (!W || !H) throw new Error('Original braking FBD SVG viewBox required');

    root.classList.add('mlsys-original-v4-02-braking-fbd');
    if (!svg.getAttribute('font-family')) {
      svg.setAttribute('font-family', 'Helvetica Neue, Helvetica, Arial, sans-serif');
    }
    svg.setAttribute('role', 'img');
    svg.setAttribute(
      'aria-label',
      'Which physical ceiling caps the 2.0 m/s² braking budget—and which premise is still unmeasured?'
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
      d: 'M20,14h642v306h-642z',
      fill: 'none',
      stroke: 'none',
      'data-mlsys-focus': ''
    });
    const highlightLayer = mk('g', { class: 'v4-brk-highlights' });
    const badgeLayer = mk('g', { class: 'v4-brk-badges' });
    overlay.append(focusGuard, highlightLayer, badgeLayer);

    // Declared Vol IV causal-boundary palette:
    // sensory/kinematics #007A87/#F0FDFA/#0F766E, deterministic safe #059669/#DCFCE7/#047857,
    // hazard/slip #DC2626/#FEE2E2/#991B1B, warning/open #D97706/#FEF3C7/#B45309, boundary #475569.
    const FLOORS = {
      dry: { label: 'Dry concrete (μ = 0.60, φ = 0.815)', shortLabel: '4.80 m/s² LIMIT', aTraction: 4.8, pass: true },
      threshold: { label: 'Rated threshold (μ ≈ 0.250, φ ≈ 0.815)', shortLabel: '2.00 m/s² LIMIT', aTraction: 2.0, pass: true },
      slick: { label: 'Inspected slick patch (μ = 0.12, φ = 1.0)', shortLabel: '1.18 m/s² SLIP', aTraction: 1.18, pass: false }
    };

    function buildStepsForFloor(fk) {
      const fl = FLOORS[fk];
      return [
        {
          label: 'Bound effective mass (at most 387 kg)',
          description:
            'The drives must slow the loaded chassis and the spinning parts. At the 387 kg upper bound on effective mass, a 2.0 m/s² stop requires 774 N of rim effort. Only the chassis mass enters the floor shear.'
        },
        {
          label: 'Check the torque-limited deceleration ceiling (≥ 2.33 m/s²)',
          description:
            'In panel (b), each direct-drive hub motor converts 60 N·m at a radius of 133 mm into 451 N of rim effort. The pair supplies 902 N. At the upper bound on effective mass, the torque-limited deceleration ceiling is 2.33 m/s².'
        },
        {
          label: 'Check the rated load share φ ≈ 0.815',
          description:
            'In panel (a), only the driven wheels brake. At the 300 kg rating, they carry about 81.5% of the 368 kg load. Braking shifts weight toward the front casters, so the rated share gives an optimistic traction limit.'
        },
        {
          label:
            fk === 'dry'
              ? 'Check floor friction at the rated load share'
              : fk === 'threshold'
                ? 'Reach the rated threshold μ ≈ 0.250 (2.00 m/s²)'
                : 'Slip on μ = 0.12 low-friction patch (1.18 m/s² < 2.0)',
          description:
            fk === 'dry'
              ? 'For 2.0 m/s², the minimum μ is about 0.204 at φ = 1 and 0.250 at the rated share. Dry concrete gives a ceiling of 4.80 m/s² at that share. Even with all the weight on the driven wheels, the slick patch limits braking to 1.18 m/s².'
              : fk === 'threshold'
                ? 'At the rated share, the friction threshold rounds to 0.250. At the exact threshold, traction allows 2.00 m/s² with no margin. Any transfer of load to the casters lowers that ceiling.'
                : 'On an inspected low-friction patch (μ = 0.12, below the 0.204 to 0.250 floor), traction caps deceleration at 1.18 m/s² even at φ = 1.0 (0.96 m/s² at φ = 0.815), so the wheels slip despite the 2.33 m/s² motor ceiling.'
        },
        {
          label: 'Check the pitch moment ratio (h_cg / d_lead ≤ 4.90)',
          description:
            'Inertial force m a_brake acting at center-of-gravity height h_cg pitches the chassis forward about the leading caster at distance d_lead, tipping the machine if h_cg / d_lead exceeds 4.90 at 2.0 m/s².'
        },
        {
          label: 'Flag unmeasured premises before release sign-off',
          description:
            `The traction ceiling of ${fl.aTraction.toFixed(2)} m/s² assumes the stated load share. ${fl.pass ? 'Stopping trials must establish the available deceleration. The driven-wheel load share and both pitch dimensions remain unmeasured.' : 'Even with all the weight on the driven wheels, this floor rules out 2.0 m/s².'}`
        }
      ];
    }

    const steps = buildStepsForFloor('dry');
    let floorKey = 'dry';
    let currentStep = 0;
    let player = null;

    function syncSteps() {
      const src = buildStepsForFloor(floorKey);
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
      wrap.className = 'v4-brk-floor';
      wrap.textContent = 'Floor surface ';
      const sel = document.createElement('select');
      sel.setAttribute('aria-label', 'Floor surface');
      sel.append(
        new Option('Dry floor (μ = 0.60 → 4.80 m/s²)', 'dry'),
        new Option('Rated threshold (μ ≈ 0.250 → 2.00 m/s²)', 'threshold'),
        new Option('Slick patch (μ = 0.12 → 1.18 m/s² SLIP)', 'slick')
      );
      sel.addEventListener('change', () => {
        floorKey = sel.value;
        syncSteps();
        if (player) player.go(currentStep);
        else paint(currentStep);
      });
      wrap.append(sel);
      return wrap;
    })();

    const canvas = document.createElement('div');
    canvas.className = 'v4-brk-canvas';
    canvas.tabIndex = 0;
    canvas.setAttribute('aria-label', 'Free-body diagram of three physical braking ceilings on the mobile base.');
    canvas.append(svg);

    const liveStrip = document.createElement('div');
    liveStrip.className = 'v4-brk-strip';
    const cards = document.createElement('div');
    cards.className = 'v4-brk-cards';
    const readout = document.createElement('p');
    readout.className = 'v4-brk-readout';

    function addPill(x, y, text, stroke, bg, fg) {
      const w = Math.max(170, text.length * 5.8 + 20);
      const bx = Math.max(12, Math.min(W - w - 12, x - w / 2));
      badgeLayer.append(
        mk('rect', {
          x: bx.toFixed(1),
          y: (y - 10.5).toFixed(1),
          width: w.toFixed(1),
          height: 21,
          rx: 3,
          fill: bg,
          stroke,
          'stroke-width': 1.6
        }),
        mk(
          'text',
          {
            x: (bx + w / 2).toFixed(1),
            y: (y + 3.5).toFixed(1),
            'text-anchor': 'middle',
            'font-size': 10.2,
            'font-weight': 700,
            fill: fg
          },
          text
        )
      );
    }

    function paint(index) {
      currentStep = index;
      const fl = FLOORS[floorKey];
      highlightLayer.replaceChildren();
      badgeLayer.replaceChildren();

      const regions = [
        [
          { x: 74, y: 120, w: 223, h: 94, rx: 3, s: '#007A87', f: 'rgba(0, 122, 135, 0.12)' },
          { x: 474, y: 267, w: 182, h: 51, rx: 3, s: '#007A87', f: 'rgba(0, 122, 135, 0.10)' }
        ],
        [{ x: 466, y: 12, w: 198, h: 312, rx: 4, s: '#059669', f: 'rgba(5, 150, 105, 0.09)' }],
        [
          { x: 124, y: 208, w: 74, h: 49, rx: 3, s: '#007A87', f: 'rgba(0, 122, 135, 0.13)' },
          { x: 68, y: 222, w: 50, h: 34, rx: 3, s: '#475569', f: 'rgba(71, 85, 105, 0.12)' },
          { x: 314, y: 222, w: 54, h: 34, rx: 3, s: '#475569', f: 'rgba(71, 85, 105, 0.12)' }
        ],
        [
          {
            x: 18,
            y: 238,
            w: 434,
            h: 90,
            rx: 4,
            s: fl.pass ? '#059669' : '#DC2626',
            f: fl.pass ? 'rgba(5, 150, 105, 0.11)' : 'rgba(220, 38, 38, 0.13)'
          }
        ],
        [{ x: 201, y: 118, w: 253, h: 186, rx: 4, s: '#DC2626', f: 'rgba(220, 38, 38, 0.11)' }],
        [
          { x: 30, y: 118, w: 424, h: 186, rx: 4, s: '#D97706', f: 'rgba(217, 119, 6, 0.08)' },
          { x: 466, y: 12, w: 198, h: 312, rx: 4, s: '#059669', f: 'rgba(5, 150, 105, 0.06)' }
        ]
      ];

      for (const r of regions[index]) {
        highlightLayer.append(
          mk('rect', {
            x: r.x,
            y: r.y,
            width: r.w,
            height: r.h,
            rx: r.rx,
            fill: r.f,
            stroke: r.s,
            'stroke-width': 2.4
          })
        );
      }

      if (index === 0) {
        addPill(185, 58, 'm_eff ≤ 368 kg + 19 kg = 387 kg', '#007A87', '#F0FDFA', '#0F766E');
        focusGuard.setAttribute('d', 'M20,12h644v312h-644z');
      } else if (index === 1) {
        addPill(185, 58, 'Torque ceiling ≥ 2.33 m/s²', '#059669', '#DCFCE7', '#047857');
        focusGuard.setAttribute('d', 'M454,10h212v316h-212z');
      } else if (index === 2) {
        addPill(185, 58, 'Rated φ ≈ 0.815 · 18.5% on casters', '#007A87', '#F0FDFA', '#0F766E');
        focusGuard.setAttribute('d', 'M20,14h434v308h-434z');
      } else if (index === 3) {
        addPill(
          185,
          58,
          fl.pass
            ? `Traction limit: ${fl.aTraction.toFixed(2)} m/s²`
            : `Traction: ${fl.aTraction.toFixed(2)} < 2.00 m/s²`,
          fl.pass ? '#059669' : '#DC2626',
          fl.pass ? '#DCFCE7' : '#FEE2E2',
          fl.pass ? '#047857' : '#991B1B'
        );
        focusGuard.setAttribute('d', 'M20,14h434v310h-434z');
      } else if (index === 4) {
        addPill(185, 58, 'Pitch: tips if h_cg / d_lead > 4.90', '#DC2626', '#FEE2E2', '#991B1B');
        focusGuard.setAttribute('d', 'M20,14h434v308h-434z');
      } else {
        addPill(160, 58, 'h_cg & d_lead unmeasured → conditional record', '#D97706', '#FEF3C7', '#B45309');
        focusGuard.setAttribute('d', 'M20,12h644v312h-644z');
      }

      liveStrip.innerHTML = `
        <span class="is-pass">Torque <strong>≥ 2.33 m/s² PASS</strong></span>
        <span class="${fl.pass ? 'is-pass' : 'is-fail'}">Traction <strong>${fl.shortLabel}</strong></span>
        <span class="is-open">Pitch <strong>≤ 4.90 UNMEASURED</strong></span>
      `;

      cards.innerHTML = `
        <div class="v4-brk-card is-pass">
          <span>Torque-limited deceleration ceiling</span>
          <strong>≥ 2.33 m/s² (902 N / 387 kg · PASS)</strong>
        </div>
        <div class="v4-brk-card ${fl.pass ? 'is-pass' : 'is-fail'}">
          <span>Floor traction (${fl.label})</span>
          <strong>${fl.aTraction.toFixed(2)} m/s² (${fl.pass ? 'upper bound' : 'SLIPS < 2.0 m/s²'})</strong>
        </div>
        <div class="v4-brk-card is-open">
          <span>Pitch stability (h_cg / d_lead ≤ 4.90)</span>
          <strong>UNMEASURED (blocks sign-off)</strong>
        </div>
      `;

      readout.textContent = `For the 2.00 m/s² stop, the modeled torque ceiling is at least 2.33 m/s². Traction allows at most ${fl.aTraction.toFixed(2)} m/s² at the stated load share. The tip-over limit remains unmeasured.`;
      root.dataset.step = String(index);
      root.dataset.floor = floorKey;
      root.dataset.tractionPass = String(fl.pass);
    }

    player = window.MLSysOriginalPlayer.create({
      root,
      outer: context.outer,
      layout: 'compact',
      title: 'Which physical ceiling caps the 2.0 m/s² braking budget—and which premise is still unmeasured?',
      intro:
        'Compare the hub torque, floor friction, and pitch limits against the 2.0 m/s² braking budget.',
      scope:
        'Physical braking-ceiling audit from fig02_braking_fbd.svg and mlsysim Scenarios.WarehouseBaseBrakingCeilings: 368 kg loaded mass plus at most 19 kg of equivalent rotor mass (m_eff ≤ 387 kg), two ZLTECH 60 N·m direct-drive hub motors at r = 133 mm (902 N, at least 2.33 m/s²), rated load share φ ≈ 0.815 (minimum μ ≈ 0.250 vs. 0.204 at φ = 1), and unmeasured CoG geometry (h_cg / d_lead ≤ 4.90).',
      viewControls,
      steps,
      render(i, { stage, details }) {
        if (!canvas.isConnected) stage.append(canvas, liveStrip);
        if (details && !cards.isConnected) details.append(cards, readout);
        paint(i);
      }
    });
    return player;
  };
})();
