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
      dry: { label: 'Dry concrete (μ = 0.60, φ = 0.815)', shortLabel: '4.80 m/s² PASS', aTraction: 4.8, pass: true },
      threshold: { label: 'Rated threshold (μ = 0.250, φ = 0.815)', shortLabel: '2.00 m/s² PASS', aTraction: 2.0, pass: true },
      slick: { label: 'Inspected slick patch (μ = 0.12, φ = 1.0)', shortLabel: '1.18 m/s² SLIP', aTraction: 1.18, pass: false }
    };

    function buildStepsForFloor(fk) {
      const fl = FLOORS[fk];
      return [
        {
          label: 'Sum translational and rotating mass (387 kg)',
          description:
            'Decelerating the loaded 368 kg mobile manipulator also decelerates 19 kg (5.2%) of reflected wheel-and-rotor inertia, giving m_eff ≤ 387 kg and requiring 774 N of rim force for a 2.0 m/s² stop.'
        },
        {
          label: 'Check Ceiling 1: direct-drive hub torque (2.33 m/s²)',
          description:
            'In Panel (b), each N_gear = 1 hub motor converts τ = 60 N·m at r = 133 mm into 451 N (902 N across two wheels), setting an actuator ceiling (2τ/r)/m_eff = 2.33 m/s² (16.6% margin above 2.0 m/s²).'
        },
        {
          label: 'Partition normal load φ = 0.815 on driven wheels',
          description:
            'In Panel (a), only the driven wheels brake (normal reaction φ m g) while passive front and rear casters carry (1 − φ) m g freely; at the 300 kg dual-drive rating (φ = 0.815 of 368 kg), 18.5% of weight provides zero braking traction.'
        },
        {
          label:
            fk === 'dry'
              ? 'Check Ceiling 2: floor friction (μ ≥ 0.204 to 0.250)'
              : fk === 'threshold'
                ? 'Hit exact μ = 0.250 rated floor threshold (2.00 m/s²)'
                : 'Slip on μ = 0.12 low-friction patch (1.18 m/s² < 2.0)',
          description:
            fk === 'dry'
              ? 'Achieving 2.0 m/s² demands μ ≥ 0.204 if φ = 1 and μ ≥ 0.250 at rated φ = 0.815: dry floor (μ = 0.60, 4.80 m/s²) clears the budget, whereas an inspected μ = 0.12 patch caps deceleration at 1.18 m/s² and slips.'
              : fk === 'threshold'
                ? 'At the minimum rated-load friction floor μ = 0.250 (with φ = 0.815 vs. μ ≥ 0.204 at φ = 1), contact traction equals 0.250 × 0.8152 × 9.81 = 2.00 m/s², matching the 2.0 m/s² budget with zero traction margin.'
                : 'On an inspected low-friction patch (μ = 0.12, below the 0.204 to 0.250 floor), traction caps deceleration at 1.18 m/s² even at φ = 1.0 (0.96 m/s² at φ = 0.815), so the wheels slip despite the 2.33 m/s² motor ceiling.'
        },
        {
          label: 'Check Ceiling 3: pitch moment ratio (h_cg / d_lead ≤ 4.90)',
          description:
            'Inertial force m a_brake acting at center-of-gravity height h_cg pitches the chassis forward about the leading caster at distance d_lead, tipping the machine if h_cg / d_lead exceeds 4.90 at 2.0 m/s².'
        },
        {
          label: 'Flag unmeasured premises before release sign-off',
          description:
            `Even with torque at 2.33 m/s² and selected floor traction at ${fl.aTraction.toFixed(2)} m/s², h_cg, d_lead, and corner-scale φ remain unmeasured on the physical assembly, keeping 2.0 m/s² a conditional premise until measurements close the limit record.`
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
        new Option('Rated floor (μ = 0.250 → 2.00 m/s²)', 'threshold'),
        new Option('Slick patch (μ = 0.12 → 1.18 SLIP)', 'slick')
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
          { x: 186, y: 122, w: 120, h: 66, rx: 3, s: '#007A87', f: 'rgba(0, 122, 135, 0.12)' },
          { x: 474, y: 266, w: 182, h: 50, rx: 3, s: '#007A87', f: 'rgba(0, 122, 135, 0.10)' }
        ],
        [{ x: 466, y: 12, w: 198, h: 312, rx: 4, s: '#059669', f: 'rgba(5, 150, 105, 0.09)' }],
        [
          { x: 126, y: 208, w: 72, h: 86, rx: 3, s: '#007A87', f: 'rgba(0, 122, 135, 0.13)' },
          { x: 68, y: 222, w: 50, h: 68, rx: 3, s: '#475569', f: 'rgba(71, 85, 105, 0.12)' },
          { x: 314, y: 222, w: 54, h: 68, rx: 3, s: '#475569', f: 'rgba(71, 85, 105, 0.12)' }
        ],
        [
          {
            x: 78,
            y: 238,
            w: 310,
            h: 62,
            rx: 4,
            s: fl.pass ? '#059669' : '#DC2626',
            f: fl.pass ? 'rgba(5, 150, 105, 0.11)' : 'rgba(220, 38, 38, 0.13)'
          }
        ],
        [{ x: 214, y: 126, w: 190, h: 146, rx: 4, s: '#DC2626', f: 'rgba(220, 38, 38, 0.11)' }],
        [
          { x: 30, y: 140, w: 396, h: 160, rx: 4, s: '#D97706', f: 'rgba(217, 119, 6, 0.08)' },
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
        addPill(185, 58, 'm_eff = 368 kg + 19 kg rotating = 387 kg', '#007A87', '#F0FDFA', '#0F766E');
        focusGuard.setAttribute('d', 'M20,12h644v312h-644z');
      } else if (index === 1) {
        addPill(185, 58, 'Ceiling 1 PASS: 902 N / 387 kg = 2.33 m/s²', '#059669', '#DCFCE7', '#047857');
        focusGuard.setAttribute('d', 'M454,10h212v316h-212z');
      } else if (index === 2) {
        addPill(185, 58, 'Rated φ = 0.815 on driven pair · 18.5% free', '#007A87', '#F0FDFA', '#0F766E');
        focusGuard.setAttribute('d', 'M20,14h434v308h-434z');
      } else if (index === 3) {
        addPill(
          185,
          58,
          fl.pass
            ? `Ceiling 2 PASS: ${fl.aTraction.toFixed(2)} ≥ 2.00 m/s²`
            : `Ceiling 2 SLIP: ${fl.aTraction.toFixed(2)} < 2.00 m/s²`,
          fl.pass ? '#059669' : '#DC2626',
          fl.pass ? '#DCFCE7' : '#FEE2E2',
          fl.pass ? '#047857' : '#991B1B'
        );
        focusGuard.setAttribute('d', 'M20,14h434v310h-434z');
      } else if (index === 4) {
        addPill(185, 58, 'Ceiling 3: tips if h_cg / d_lead > 4.90', '#DC2626', '#FEE2E2', '#991B1B');
        focusGuard.setAttribute('d', 'M20,14h434v308h-434z');
      } else {
        addPill(185, 58, 'h_cg & d_lead unmeasured → conditional record', '#D97706', '#FEF3C7', '#B45309');
        focusGuard.setAttribute('d', 'M20,12h644v312h-644z');
      }

      liveStrip.innerHTML = `
        <span class="is-pass">Torque <strong>2.33 m/s² PASS</strong></span>
        <span class="${fl.pass ? 'is-pass' : 'is-fail'}">Traction <strong>${fl.shortLabel}</strong></span>
        <span class="is-open">Pitch <strong>≤ 4.90 UNMEASURED</strong></span>
      `;

      cards.innerHTML = `
        <div class="v4-brk-card is-pass">
          <span>1 · Drive Torque Ceiling</span>
          <strong>2.33 m/s² (902 N / 387 kg · PASS)</strong>
        </div>
        <div class="v4-brk-card ${fl.pass ? 'is-pass' : 'is-fail'}">
          <span>2 · Floor Traction (${fl.label})</span>
          <strong>${fl.aTraction.toFixed(2)} m/s² (${fl.pass ? 'PASS' : 'SLIPS < 2.0 m/s²'})</strong>
        </div>
        <div class="v4-brk-card is-open">
          <span>3 · Pitch Stability (h_cg / d_lead ≤ 4.90)</span>
          <strong>UNMEASURED (blocks sign-off)</strong>
        </div>
      `;

      readout.textContent = `Credible deceleration a_brake ≤ min(a_torque = 2.33 m/s², a_traction = ${fl.aTraction.toFixed(
        2
      )} m/s², a_tip = unmeasured) vs. 2.00 m/s² stopping-budget premise.`;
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
        'Evaluate the 2.33 m/s² hub-torque ceiling, the 0.250 rated-load friction floor, and the 4.90 pitch ratio against the 2.0 m/s² braking budget.',
      scope:
        'Physical braking-ceiling audit from fig02_braking_fbd.svg and mlsysim Scenarios.WarehouseBaseBrakingCeilings: 368 kg loaded mass + 19 kg reflected rotor inertia (m_eff = 387 kg), two ZLTECH 60 N·m direct-drive hub motors at r = 133 mm (902 N, 2.33 m/s²), rated load share φ = 0.815 (requiring μ ≥ 0.250 vs. 0.204 at φ = 1), and unmeasured CoG geometry (h_cg / d_lead ≤ 4.90).',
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
