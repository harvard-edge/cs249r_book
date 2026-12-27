/* Original-artwork Explore mechanism: Vol IV Ch 4 Dual-Channel E-Stop & STO Safety Interlock. */
(() => {
  'use strict';
  window.MLSysFigureLessons = window.MLSysFigureLessons || {};
  window.MLSysFigureLessons['original-v4-real-estop'] = async (root, context) => {
    if (!context.verifiedArtwork || !window.MLSysOriginalPlayer) {
      throw new Error('Verified original artwork and shared player required');
    }
    const svg = context.verifiedArtwork.cloneNode(true);
    const NS = 'http://www.w3.org/2000/svg';
    const vb = svg.viewBox.baseVal;
    const W = vb.width;
    const H = vb.height;
    if (!W || !H) throw new Error('Dual-channel STO interlock SVG viewBox required');

    root.classList.add('mlsys-original-v4-real-estop');
    if (!svg.getAttribute('font-family')) {
      svg.setAttribute('font-family', 'Helvetica Neue, Helvetica, Arial, sans-serif');
    }
    svg.setAttribute('role', 'img');
    svg.setAttribute(
      'aria-label',
      'Dual-channel 24 V E-stop schematic showing positive-break S1 and S2 contacts, force-guided K1 and K2 relays with series NC EDM monitoring, dual STO drive inputs, and spring-brake holding restraint.'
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
      d: 'M14,14h652v350h-652z',
      fill: 'none',
      stroke: 'none',
      'data-mlsys-focus': ''
    });
    const circuitLayer = mk('g', { class: 'v4-es-circuit' });
    const pillLayer = mk('g', { class: 'v4-es-pill' });
    const tokLayer = mk('g', { class: 'v4-es-tok' });
    overlay.append(focusGuard, circuitLayer, pillLayer, tokLayer);

    const setFocus = (x, y, w, h) => {
      const fx = Math.max(12, x);
      const fy = Math.max(12, y);
      const fw = Math.min(W - 12 - fx, w);
      const fh = Math.min(H - 12 - fy, h);
      focusGuard.setAttribute(
        'd',
        `M${fx.toFixed(1)},${fy.toFixed(1)}h${Math.max(40, fw).toFixed(1)}v${Math.max(40, fh).toFixed(1)}h-${Math.max(40, fw).toFixed(1)}z`
      );
    };

    const STEPS_BY_FAULT = {
      nominal: [
        {
          label: 'Rest state (τ = 0, EDM closed)',
          description:
            'Before startup, relays K1 and K2 are de-energized: normally open (NO) enable contacts hold STO1 and STO2 at 0 V (torque τ = 0), the power-loss spring brake is clamped, and both normally closed (NC) EDM contacts complete the series reset check.'
        },
        {
          label: 'Energize 24 V coils K1 and K2',
          description:
            'Once the reset monitor verifies the closed series EDM loop, 24 V energizes coils K1 and K2 across S1 and S2, force-guiding both NO contacts closed (raising STO1 and STO2 to 24 V so torque is permitted) and opening both NC EDM contacts.'
        },
        {
          label: 'Enable inverter bridge and release brake',
          description:
            'With both STO1 and STO2 at 24 V, the drive powers its gate-drive supply and inverter bridge while the separate brake supply releases the spring holding brake so motor M produces controlled torque.'
        },
        {
          label: 'Press E-stop: open S1 and S2 together',
          description:
            'Pressing the positive-break E-stop mechanically forces contacts S1 and S2 open without any processor in the path, cutting 24 V coil current to K1 and K2 simultaneously.'
        },
        {
          label: 'Cut STO gate-drive (τ = 0); clamp brake',
          description:
            'Releasing K1 and K2 drops both STO1 and STO2 to 0 V (disabling gate-drive power so inverter torque τ = 0 and the rotor may coast briefly) while power loss clamps the spring holding brake.'
        },
        {
          label: 'Verify series EDM closed before reset',
          description:
            'Re-closing S1 and S2 alone does not restart the drive (an undrawn manual-reset latch holds coils off): because both K1 and K2 released cleanly, series NC EDM closes and permits reset.'
        }
      ],
      weldedK1: [
        {
          label: 'Rest state (τ = 0, fault armed)',
          description:
            'At rest before startup, K1 and K2 are de-energized (STO1 = 0 V, STO2 = 0 V, τ = 0, spring brake clamped, series NC EDM closed), with a latent weld fault armed on K1 NO once energized.'
        },
        {
          label: 'Energize 24 V coils K1 and K2',
          description:
            'Energizing 24 V coils K1 and K2 closes both NO enable blades (STO1 = 24 V, STO2 = 24 V, torque permitted) and force-guides both NC EDM contacts open; K1 NO can weld shut during operation.'
        },
        {
          label: 'Drive active while K1 NO welds shut',
          description:
            'Both STO1 and STO2 sit at 24 V, powering the gate-drive supply and inverter bridge with the spring brake released—masking the latent 1-contact weld on K1 NO during normal motion.'
        },
        {
          label: 'Press E-stop; K1 NO stays welded',
          description:
            'Pressing E-stop opens positive-break S1 and S2 and drops 24 V coil power on both relays, yet welded K1 NO keeps feeding 24 V onto STO1 while healthy K2 releases.'
        },
        {
          label: 'Cut torque via K2/STO2 under 1 weld',
          description:
            'Even with STO1 stuck at 24 V, healthy K2 opens STO2 = 0 V; because gate-drive power requires both channels, losing STO2 alone forces inverter torque τ = 0 while K2 cuts power to the separate brake circuit. The spring clamps the shaft as the coil current decays.'
        },
        {
          label: 'Lock out restart via force-guided K1 EDM',
          description:
            'When E-stop is released, rigid force-guided linkage (IEC 61810-3) holds K1 NC EDM physically open while K1 NO remains welded, breaking the series EDM loop so the reset monitor blocks restart.'
        }
      ],
      shortSto1: [
        {
          label: 'Rest state (τ = 0, STO1 short armed)',
          description:
            'Before startup, K1 and K2 sit unpowered (STO1 = 0 V, STO2 = 0 V, τ = 0, spring brake clamped, series NC EDM closed), with a downstream 24 V cross-wire short armed on the STO1 enable line.'
        },
        {
          label: 'Energize 24 V coils K1 and K2',
          description:
            'Series EDM permits startup and 24 V energizes coils K1 and K2, closing both NO contacts (STO1 = 24 V, STO2 = 24 V, torque permitted) and opening both linked NC EDM contacts.'
        },
        {
          label: 'Run inverter bridge; STO1 shorts to 24 V',
          description:
            'While the inverter bridge runs at 24 V on STO1 and STO2, a wiring fault shorts STO1 directly to 24 V downstream of relay K1.'
        },
        {
          label: 'Press E-stop; downstream STO1 stays 24 V',
          description:
            'Opening S1 and S2 de-energizes both K1 and K2 coils so both relay armatures release cleanly, yet the external 24 V wire fault keeps STO1 high downstream of open K1 NO.'
        },
        {
          label: 'Remove torque via healthy STO2 channel',
          description:
            'Because K2 opens STO2 = 0 V and the drive gate-drive supply requires dual-channel agreement, 1 shorted STO1 input cannot sustain inverter power: torque drops to τ = 0 and the spring holding brake clamps.'
        },
        {
          label: 'Expose relay-EDM limit on wire shorts',
          description:
            'Because K1 and K2 armatures both physically released, series NC EDM closes; relay EDM alone cannot see a 24 V short downstream of K1 NO, so lockout relies on the drive detecting the STO1 ≠ STO2 discrepancy.'
        }
      ]
    };

    const steps = STEPS_BY_FAULT.nominal.map((s) => ({ ...s }));
    let faultMode = 'nominal';
    let currentStep = 0;
    let player = null;

    function syncSteps() {
      const src = STEPS_BY_FAULT[faultMode];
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
      wrap.className = 'v4-es-ctrl';
      wrap.textContent = 'Hardware fault mode ';
      const sel = document.createElement('select');
      sel.setAttribute('aria-label', 'Hardware fault mode');
      sel.append(
        new Option('Nominal (no fault)', 'nominal'),
        new Option('Welded K1 NO contact', 'weldedK1'),
        new Option('Shorted 24 V on STO1', 'shortSto1')
      );
      sel.addEventListener('change', () => {
        faultMode = sel.value;
        syncSteps();
        if (player) player.go(currentStep);
        else paint(currentStep);
      });
      wrap.append(sel);
      return wrap;
    })();

    const tok = mk('circle', {
      r: 5.2,
      fill: '#007A87',
      stroke: '#ffffff',
      'stroke-width': 1.8,
      'data-motion-object': 'true'
    });
    tokLayer.append(tok);

    // Unobstructed wire segment positions inside each STEP_FOCUS region:
    const STEP_TOK = [
      [256, 290],
      [150, 112],
      [587, 203],
      [60, 112],
      [381, 234],
      [231, 290]
    ];

    const STEP_FOCUS = [
      [14, 20, 650, 342],
      [14, 20, 460, 298],
      [170, 20, 496, 342],
      [14, 18, 440, 270],
      [170, 20, 496, 344],
      [14, 20, 450, 298]
    ];

    const canvas = document.createElement('div');
    canvas.className = 'v4-es-canvas';
    canvas.tabIndex = 0;
    canvas.setAttribute('aria-label', 'Dual-channel E-stop, force-guided relays, EDM loop, and STO drive schematic.');
    canvas.append(svg);

    const liveStrip = document.createElement('div');
    liveStrip.className = 'v4-es-strip';
    const cards = document.createElement('div');
    cards.className = 'v4-es-cards';
    const readout = document.createElement('p');
    readout.className = 'v4-es-readout';

    function drawSwitchBlade(cx1, cy, cx2, closed, bg, color) {
      circuitLayer.append(
        mk('rect', {
          x: cx1 - 3.2,
          y: cy - 9.5,
          width: cx2 - cx1 + 6.4,
          height: 12.2,
          fill: bg
        }),
        mk('circle', { cx: cx1, cy, r: 2.5, fill: '#ffffff', stroke: color, 'stroke-width': 1.3 }),
        mk('circle', { cx: cx2, cy, r: 2.5, fill: '#ffffff', stroke: color, 'stroke-width': 1.3 }),
        mk('line', {
          x1: cx1 + 2.2,
          y1: cy,
          x2: closed ? cx2 - 2.0 : cx2 - 3.5,
          y2: closed ? cy : cy - 8.2,
          stroke: color,
          'stroke-width': 1.8
        })
      );
    }

    function paint(index) {
      currentStep = index;
      circuitLayer.replaceChildren();
      pillLayer.replaceChildren();

      const estopPressed = index === 3 || index === 4;
      const sClosed = !estopPressed;
      const coilsOn = index === 1 || index === 2;
      const k1Welded = faultMode === 'weldedK1' && index >= 2;
      const sto1Short = faultMode === 'shortSto1' && index >= 2;

      const k1NoClosed = coilsOn || (k1Welded && index >= 3);
      const k2NoClosed = coilsOn;
      // Force-guided invariant (IEC 61810-3): NC EDM cannot close while NO contact is closed/welded!
      const k1EdmClosed = !k1NoClosed;
      const k2EdmClosed = !k2NoClosed;

      const sto1High = k1NoClosed || (sto1Short && index >= 3);
      const sto2High = k2NoClosed;
      const stoPermitsTorque = sto1High && sto2High;
      const torqueEnabled = stoPermitsTorque && index === 2;
      const edmSeriesOk = k1EdmClosed && k2EdmClosed;
      const brakeClamped = !coilsOn;

      // Redraw S1 & S2 blades and restore vertical dashed mechanical linkage at x=92:
      drawSwitchBlade(78, 112, 106, sClosed, '#ffffff', sClosed ? '#059669' : '#DC2626');
      drawSwitchBlade(78, 232, 106, sClosed, '#ffffff', sClosed ? '#059669' : '#DC2626');
      circuitLayer.append(
        mk('line', { x1: 92, y1: 68, x2: 92, y2: 106, stroke: '#475569', 'stroke-width': 1.1, 'stroke-dasharray': '3,3' }),
        mk('line', { x1: 92, y1: 118, x2: 92, y2: 226, stroke: '#475569', 'stroke-width': 1.1, 'stroke-dasharray': '3,3' })
      );

      // Redraw K1 & K2 NC EDM and NO enable blades and restore horizontal force-guided dashed linkages + 24 V stubs:
      const k1FaultActive = k1Welded && index >= 3;
      drawSwitchBlade(242, 116, 270, k1EdmClosed, '#F8FAFC', k1FaultActive ? '#DC2626' : '#007A87');
      drawSwitchBlade(284, 114, 310, k1NoClosed, '#F8FAFC', k1FaultActive ? '#DC2626' : k1NoClosed ? '#059669' : '#334155');
      drawSwitchBlade(242, 236, 270, k2EdmClosed, '#F8FAFC', '#007A87');
      drawSwitchBlade(284, 234, 310, k2NoClosed, '#F8FAFC', k2NoClosed ? '#059669' : '#334155');
      circuitLayer.append(
        mk('line', { x1: 215, y1: 106, x2: 298, y2: 106, stroke: '#475569', 'stroke-width': 1, 'stroke-dasharray': '3,3' }),
        mk('line', { x1: 215, y1: 226, x2: 298, y2: 226, stroke: '#475569', 'stroke-width': 1, 'stroke-dasharray': '3,3' }),
        mk('line', { x1: 284, y1: 116.5, x2: 284, y2: 127, stroke: '#334155', 'stroke-width': 1.2 }),
        mk('line', { x1: 284, y1: 236.5, x2: 284, y2: 247, stroke: '#334155', 'stroke-width': 1.2 })
      );

      if (coilsOn) {
        for (const y of [112, 232]) {
          circuitLayer.append(
            mk('line', { x1: 46, y1: y, x2: 75, y2: y, stroke: '#16a34a', 'stroke-width': 2.2 }),
            mk('line', { x1: 109, y1: y, x2: 190, y2: y, stroke: '#16a34a', 'stroke-width': 2.2 })
          );
        }
      }

      if (sto1High) {
        if (sto1Short && !k1NoClosed) {
          // Downstream 24 V cross-wire short entering STO1 enable wire at x=344 (open K1 NO at x=310 stays unpowered!):
          circuitLayer.append(
            mk('path', { d: 'M344,95 V114 H450', fill: 'none', stroke: '#DC2626', 'stroke-width': 2.4 }),
            mk('path', { d: 'M448,110.5 L455,114 L448,117.5 z', fill: '#DC2626' }),
            mk('rect', { x: 334, y: 78, width: 62, height: 16, rx: 3, fill: '#FEE2E2', stroke: '#DC2626', 'stroke-width': 1.2 }),
            mk('text', { x: 365, y: 89, 'text-anchor': 'middle', 'font-size': '8.2', 'font-weight': '700', fill: '#991B1B' }, '24 V short')
          );
        } else {
          const c1 = k1FaultActive ? '#DC2626' : '#16A34A';
          circuitLayer.append(
            mk('line', { x1: 312.5, y1: 114, x2: 450, y2: 114, stroke: c1, 'stroke-width': 2.4 }),
            mk('path', { d: 'M448,110.5 L455,114 L448,117.5 z', fill: c1 })
          );
        }
      }
      if (sto2High) {
        circuitLayer.append(
          mk('line', { x1: 312.5, y1: 234, x2: 450, y2: 234, stroke: '#16A34A', 'stroke-width': 2.4 }),
          mk('path', { d: 'M448,230.5 L455,234 L448,237.5 z', fill: '#16A34A' })
        );
      }

      if (index === 0 || index === 1 || index === 5) {
        const edmColor = edmSeriesOk && !(index === 5 && sto1Short) ? '#007A87' : '#DC2626';
        circuitLayer.append(
          mk('path', {
            d: 'M256,150 V198 M256,270 V290 H206',
            fill: 'none',
            stroke: edmColor,
            'stroke-width': 2.3,
            'stroke-dasharray': '4,3'
          }),
          mk('rect', {
            x: 24,
            y: 273,
            width: 180,
            height: 34,
            rx: 3,
            fill: 'none',
            stroke: edmColor,
            'stroke-width': 2.4
          })
        );
      }

      if (torqueEnabled) {
        circuitLayer.append(
          mk('rect', { x: 592, y: 144, width: 72, height: 22, rx: 3, fill: '#DCFCE7', stroke: '#059669', 'stroke-width': 1.5 }),
          mk('text', { x: 628, y: 159, 'text-anchor': 'middle', 'font-size': '9.5', 'font-weight': '700', fill: '#047857' }, 'τ ENABLED'),
          mk('line', { x1: 628, y1: 166, x2: 628, y2: 181, stroke: '#059669', 'stroke-width': 2.2 }),
          mk('circle', { cx: 628, cy: 203, r: 19, fill: 'none', stroke: '#059669', 'stroke-width': 2.4 }),
          mk('rect', { x: 564, y: 324, width: 96, height: 32, rx: 0, fill: 'none', stroke: '#059669', 'stroke-width': 1.8, 'stroke-dasharray': '4,2' })
        );
      } else if (index === 1) {
        circuitLayer.append(
          mk('rect', { x: 588, y: 144, width: 80, height: 22, rx: 3, fill: '#F0FDFA', stroke: '#007A87', 'stroke-width': 1.5 }),
          mk('text', { x: 628, y: 158.5, 'text-anchor': 'middle', 'font-size': '8.8', 'font-weight': '700', fill: '#0F766E' }, 'STO = 24 V OK')
        );
      } else {
        circuitLayer.append(
          mk('rect', { x: 594, y: 145, width: 68, height: 20, rx: 3, fill: 'none', stroke: '#DC2626', 'stroke-width': 2.2 })
        );
        if (brakeClamped) {
          circuitLayer.append(
            mk('rect', { x: 564, y: 324, width: 96, height: 32, rx: 0, fill: 'none', stroke: '#007A87', 'stroke-width': 2.2 })
          );
        }
      }

      const activeFault = (k1Welded || sto1Short) && index >= 3;
      const armedCue = faultMode !== 'nominal' && index < 3 ? ' · fault armed' : '';
      const pillText =
        index === 2
          ? `STO1 = 24 V & STO2 = 24 V → active${faultMode !== 'nominal' ? ' (fault)' : ''}`
          : index === 1
            ? `STO1 = 24 V & STO2 = 24 V · torque permitted`
            : index === 5 && k1Welded
              ? 'K1 EDM open → RESTART BLOCKED'
              : index === 5 && sto1Short
                ? 'EDM closed · STO1 still 24 V (drive lock)'
                : activeFault
                  ? '1 channel faulted · STO2 cuts τ = 0'
                  : estopPressed
                    ? 'S1 & S2 open → STO = 0 V → τ = 0'
                    : `Series EDM closed · reset permitted${armedCue}`;
      const pillTone =
        activeFault || estopPressed ? '#DC2626' : torqueEnabled ? '#059669' : '#007A87';

      pillLayer.append(
        mk('rect', {
          x: '226',
          y: '24',
          width: '228',
          height: '24',
          rx: '3',
          fill: '#ffffff',
          stroke: pillTone,
          'stroke-width': '1.6'
        }),
        mk(
          'text',
          { x: '340', y: '40', 'text-anchor': 'middle', 'font-size': '9.2', 'font-weight': '700', fill: pillTone },
          pillText
        )
      );

      tok.setAttribute('cx', String(STEP_TOK[index][0]));
      tok.setAttribute('cy', String(STEP_TOK[index][1]));
      tok.setAttribute('fill', pillTone);
      setFocus(...STEP_FOCUS[index]);

      const sto1Str = sto1High ? (k1FaultActive ? '24 V (WELD)' : sto1Short && !k1NoClosed ? '24 V (SHORT)' : '24 V') : '0 V';
      const sto2Str = sto2High ? '24 V' : '0 V';
      const driveStr = torqueEnabled
        ? 'Bridge active · brake released'
        : stoPermitsTorque
          ? 'Torque permitted · bridge idle'
          : `τ = 0 (STO)${brakeClamped ? ' · brake clamped' : ''}`;
      const edmStatus =
        index === 5 && !edmSeriesOk
          ? 'LOCKED OUT (K1 weld)'
          : index === 5 && sto1Short
            ? 'EDM closed · drive STO lock'
            : estopPressed && !edmSeriesOk
              ? 'EDM open (K1 weld)'
              : edmSeriesOk
                ? 'Reset OK'
                : 'Coils on (EDM open)';

      liveStrip.innerHTML = `
        <span>STO1 <strong>${sto1Str}</strong> · STO2 <strong>${sto2Str}</strong></span>
        <span>Drive <strong>${torqueEnabled ? 'τ ENABLED' : stoPermitsTorque ? 'Permitted' : 'τ = 0'}</strong></span>
        <span>EDM <strong>${edmStatus}</strong></span>
      `;

      cards.innerHTML = `
        <div class="v4-es-card">
          <span>Dual STO Inputs (24 V Rail)</span>
          <strong>STO1: ${sto1Str} · STO2: ${sto2Str}</strong>
        </div>
        <div class="v4-es-card">
          <span>Inverter & Holding Brake</span>
          <strong>${driveStr}</strong>
        </div>
        <div class="v4-es-card">
          <span>Series NC EDM & Reset Monitor</span>
          <strong>${k1EdmClosed ? 'K1 NC' : 'K1 OPEN'} + ${k2EdmClosed ? 'K2 NC' : 'K2 OPEN'} → ${edmStatus}</strong>
        </div>
      `;

      readout.textContent =
        faultMode === 'weldedK1' && index >= 3
          ? 'Single-fault tolerance: K2 still removes STO2 so gate-drive power drops τ = 0, and force-guided K1 NC EDM stays open to block restart.'
          : faultMode === 'shortSto1' && index >= 3
            ? 'Downstream wire short on STO1: opening S2 drops K2 and STO2 to 0 V (cutting τ = 0), while drive-internal STO discrepancy checks block restart since relay EDM sees released armatures.'
            : 'Out-of-band hardware path: positive-break S1/S2, force-guided K1/K2, and dual STO inputs remove torque independently of any processor; spring brake provides power-loss holding restraint.';

      root.dataset.step = String(index);
      root.dataset.faultMode = faultMode;
      root.dataset.torqueZero = String(!torqueEnabled);
    }

    player = window.MLSysOriginalPlayer.create({
      root,
      outer: context.outer,
      layout: 'compact',
      title: 'How does a dual-channel E-stop and STO circuit remove torque and block restart under a single fault?',
      intro:
        'Switch the 24 V dual-channel interlock through normal energization, positive-break E-stop torque removal, spring-brake clamping, and EDM restart blocking when 1 contact welds.',
      scope:
        'Deterministic hardware interlock trace over fig04_sto_safety_circuit.svg (synthesized from ISO 13849-1 and IEC 61800-5-2; 24 V control rail): positive-break E-stop contacts S1/S2, force-guided relays K1/K2 (mechanically linked NO enable and NC external-device-monitoring contacts), dual drive STO1/STO2 inputs gating the inverter bridge, and separate power-loss spring brake. The holding brake requires separate qualification for dynamic stopping. The circuit illustrates a single-fault response without establishing an integrity level or stopping distance.',
      viewControls,
      steps,
      render(i, { stage, details }) {
        if (!canvas.isConnected) stage.append(canvas, liveStrip);
        if (details && !cards.isConnected) details.append(cards, readout);
        paint(i);
      },
      transition({ from, to, onFrame }) {
        if (Math.abs(to - from) !== 1) return;
        const a = STEP_TOK[from];
        const b = STEP_TOK[to];
        onFrame((p) => {
          tok.setAttribute('cx', (a[0] + (b[0] - a[0]) * p).toFixed(1));
          tok.setAttribute('cy', (a[1] + (b[1] - a[1]) * p).toFixed(1));
        });
      }
    });
    return player;
  };
})();
