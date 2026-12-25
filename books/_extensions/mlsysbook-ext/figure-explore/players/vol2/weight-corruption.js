/* Original-artwork Explore mechanism: Vol II Ch 14 Silent Weight Corruption via FP32 Bit Flip. */
(() => {
  'use strict';
  window.MLSysFigureLessons = window.MLSysFigureLessons || {};
  window.MLSysFigureLessons['original-v2-weight-corruption'] = async (root, context) => {
    if (!context.verifiedArtwork || !window.MLSysOriginalPlayer) {
      throw new Error('Verified original artwork and shared player required');
    }
    const svg = context.verifiedArtwork.cloneNode(true);
    const NS = 'http://www.w3.org/2000/svg';
    const vb = svg.viewBox.baseVal;
    const W = vb.width;
    const H = vb.height;
    if (!W || !H) throw new Error('Original weight-corruption SVG viewBox required');

    root.classList.add('mlsys-original-v2-weight-corruption');
    if (!svg.getAttribute('font-family')) {
      svg.setAttribute('font-family', 'Helvetica Neue, Helvetica, Arial, sans-serif');
    }
    svg.setAttribute('role', 'img');
    svg.setAttribute(
      'aria-label',
      'How does flipping exponent bit 30 turn w = 0.042 into a silent outlier that evades NaN checks?'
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
      d: 'M32,16h576v266h-576z',
      fill: 'none',
      stroke: 'none',
      'data-mlsys-focus': ''
    });
    const highlightLayer = mk('g', { class: 'v2-wc-highlights' });
    const pulseLayer = mk('g', { class: 'v2-wc-pulses' });
    const badgeLayer = mk('g', { class: 'v2-wc-badges' });
    overlay.append(focusGuard, highlightLayer, pulseLayer, badgeLayer);

    // Declared Vol II C³ palette: C1 substrate #1F407A/#EAF1F8, warn #D97706/#FEF3C7, fault #DC2626/#FEE2E2, healthy guard #16A34A/#DCFCE7.
    const tokA = mk('circle', {
      cx: 60,
      cy: 125,
      r: 5.5,
      fill: '#1F407A',
      stroke: '#ffffff',
      'stroke-width': 2,
      visibility: 'hidden',
      'data-motion-object': 'true'
    });
    const tokB = mk('circle', {
      cx: 175,
      cy: 152,
      r: 5.5,
      fill: '#DC2626',
      stroke: '#ffffff',
      'stroke-width': 2,
      visibility: 'hidden',
      'data-motion-object': 'true'
    });
    pulseLayer.append(tokA, tokB);

    const steps = [
      {
        label: 'Inspect clean FP32 weight w = 0.042',
        description:
          'In Panel (b), the trained FP32 weight 0.042 stores sign 0 and 8-bit exponent 01111010₂ (122, unbiased 122 - 127 = -5, scale 2⁻⁵), keeping forward activations bounded across Panel (a).'
      },
      {
        label: 'Flip exponent bit 30 from 0 to 1',
        description:
          'A single memory or datapath bit flip strikes bit 30—the most significant bit of the FP32 exponent field (place value 2⁷ = 128)—turning 01111010₂ (122) into 11111010₂ (250).'
      },
      {
        label: 'Scale magnitude by 2¹²⁸ to 1.43 × 10³⁷',
        description:
          'Adding 128 to the exponent shifts the power-of-two factor from 2⁻⁵ to 2¹²³, multiplying 0.042 by 2¹²⁸ to create an extreme weight w′ ≈ 1.43 × 10³⁷.'
      },
      {
        label: 'Evade NaN and infinity hardware checks',
        description:
          'Because IEEE-754 reserves exponent 255 (11111111₂) for infinity and NaN, exponent 250 remains a normal finite float (isfinite(w′) = true), so NaN and infinity monitors report no fault.'
      },
      {
        label: 'Corrupt hidden unit h₂ and every downstream logit',
        description:
          'In Panel (a), any nonzero activation on input x₂ multiplied by w′ drives hidden unit h₂ to an extreme value that fans out along both dashed paths to dominate output logits y₁ and y₂ on every request.'
      },
      {
        label: 'Catch the fault with range guard |w| ≤ B_w',
        description:
          'Testing the cheap invariant |w| ≤ B_w against the trained weight bound (for example B_w = 2.0) flags |w′| ≈ 1.43 × 10³⁷ > 2.0 in a single comparison per parameter and quarantines the replica.'
      }
    ];

    const canvas = document.createElement('div');
    canvas.className = 'v2-wc-canvas';
    canvas.tabIndex = 0;
    canvas.setAttribute('aria-label', 'FP32 bit-flip weight corruption and forward-pass propagation.');
    canvas.append(svg);

    const liveStrip = document.createElement('div');
    liveStrip.className = 'v2-wc-strip';
    const monitors = document.createElement('div');
    monitors.className = 'v2-wc-monitors';
    const readout = document.createElement('p');
    readout.className = 'v2-wc-readout';

    function addBadge(x, y, text, stroke, bg, fg) {
      const w = Math.max(150, text.length * 6.0 + 20);
      const bx = Math.max(12, Math.min(W - w - 12, x - w / 2));
      badgeLayer.append(
        mk('rect', {
          x: bx.toFixed(1),
          y: (y - 11).toFixed(1),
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
            y: (y + 3.3).toFixed(1),
            'text-anchor': 'middle',
            'font-size': 10.4,
            'font-weight': 700,
            fill: fg
          },
          text
        )
      );
    }

    function paint(index) {
      highlightLayer.replaceChildren();
      badgeLayer.replaceChildren();
      tokA.setAttribute('visibility', 'hidden');
      tokB.setAttribute('visibility', 'hidden');

      if (index === 0) {
        highlightLayer.append(
          mk('rect', {
            x: 358,
            y: 66,
            width: 264,
            height: 32,
            rx: 0,
            fill: 'rgba(31, 64, 122, 0.10)',
            stroke: '#1F407A',
            'stroke-width': 2.2
          })
        );
        addBadge(490, 250, 'Clean FP32: exp = 122 (2⁻⁵) · w = 0.042', '#1F407A', '#EAF1F8', '#14294E');
        focusGuard.setAttribute('d', 'M340,22h282v248h-282z');
      } else if (index === 1) {
        highlightLayer.append(
          mk('rect', {
            x: 380,
            y: 68,
            width: 24,
            height: 28,
            rx: 0,
            fill: 'rgba(220, 38, 38, 0.13)',
            stroke: '#DC2626',
            'stroke-width': 2.4
          }),
          mk('rect', {
            x: 380,
            y: 160,
            width: 24,
            height: 28,
            rx: 0,
            fill: 'rgba(220, 38, 38, 0.16)',
            stroke: '#DC2626',
            'stroke-width': 2.5
          })
        );
        addBadge(490, 250, 'Bit 30 flips 0 → 1 · exponent +128 (122 → 250)', '#DC2626', '#FEE2E2', '#B91C1C');
        focusGuard.setAttribute('d', 'M340,22h282v248h-282z');
      } else if (index === 2) {
        highlightLayer.append(
          mk('rect', {
            x: 358,
            y: 158,
            width: 264,
            height: 32,
            rx: 0,
            fill: 'rgba(220, 38, 38, 0.11)',
            stroke: '#DC2626',
            'stroke-width': 2.3
          })
        );
        addBadge(490, 250, '0.042 × 2¹²⁸ ≈ 1.43 × 10³⁷ (2¹²³ scale)', '#DC2626', '#FEE2E2', '#B91C1C');
        focusGuard.setAttribute('d', 'M340,22h282v248h-282z');
      } else if (index === 3) {
        highlightLayer.append(
          mk('rect', {
            x: 380,
            y: 158,
            width: 164,
            height: 32,
            rx: 0,
            fill: 'rgba(217, 119, 6, 0.14)',
            stroke: '#D97706',
            'stroke-width': 2.3
          })
        );
        addBadge(490, 250, 'exp = 250 < 255 · isfinite(w′) = true · NaN check silent', '#D97706', '#FEF3C7', '#B45309');
        focusGuard.setAttribute('d', 'M340,22h282v248h-282z');
      } else if (index === 4) {
        for (const [cx, cy] of [[60, 125], [175, 152], [290, 125], [290, 180]]) {
          highlightLayer.append(
            mk('circle', {
              cx,
              cy,
              r: 17,
              fill: 'rgba(220, 38, 38, 0.14)',
              stroke: '#DC2626',
              'stroke-width': 2.4
            })
          );
        }
        tokA.setAttribute('visibility', 'visible');
        tokB.setAttribute('visibility', 'visible');
        tokA.setAttribute('cx', '312');
        tokA.setAttribute('cy', '125');
        tokA.setAttribute('fill', '#DC2626');
        tokB.setAttribute('cx', '312');
        tokB.setAttribute('cy', '180');
        addBadge(178, 42, 'x₂ → h₂ → {y₁, y₂} saturated on every request', '#DC2626', '#FEE2E2', '#B91C1C');
        focusGuard.setAttribute('d', 'M24,20h300v262h-300z');
      } else {
        highlightLayer.append(
          mk('rect', {
            x: 100,
            y: 124,
            width: 36,
            height: 28,
            rx: 3,
            fill: 'rgba(22, 163, 74, 0.16)',
            stroke: '#16A34A',
            'stroke-width': 2.4
          }),
          mk('rect', {
            x: 358,
            y: 158,
            width: 264,
            height: 32,
            rx: 0,
            fill: 'rgba(22, 163, 74, 0.12)',
            stroke: '#16A34A',
            'stroke-width': 2.3
          })
        );
        addBadge(178, 42, 'Blocked: |w′| > B_w = 2.0', '#16A34A', '#DCFCE7', '#15803D');
        addBadge(490, 250, 'Range invariant catches silent exponent flip', '#16A34A', '#DCFCE7', '#15803D');
        focusGuard.setAttribute('d', 'M28,20h594v262h-594z');
      }

      const isCorrupt = index >= 1;
      const rangeActive = index === 5;

      liveStrip.innerHTML = `
        <span class="${isCorrupt && !rangeActive ? 'is-fault' : ''}">Weight <strong>${isCorrupt ? '1.43 × 10³⁷ (exp 250)' : '0.042 (exp 122)'}</strong></span>
        <span class="${isCorrupt && !rangeActive ? 'is-evaded' : ''}">NaN/Inf <strong>${isCorrupt ? 'SILENT (finite)' : 'OK'}</strong></span>
        <span class="${rangeActive ? 'is-caught' : ''}">|w| ≤ 2.0 <strong>${rangeActive ? 'CAUGHT' : isCorrupt ? 'Off' : 'PASS'}</strong></span>
      `;

      monitors.innerHTML = `
        <div class="v2-wc-mon ${isCorrupt && !rangeActive ? 'is-fault' : ''}">
          <span>Stored FP32 Value</span>
          <strong>${isCorrupt ? '1.43 × 10³⁷ (exp 250)' : '0.042 (exp 122)'}</strong>
        </div>
        <div class="v2-wc-mon ${isCorrupt && !rangeActive ? 'is-evaded' : ''}">
          <span>NaN / Inf Hardware Check</span>
          <strong>${isCorrupt ? 'SILENT (isfinite = true)' : 'OK (finite)'}</strong>
        </div>
        <div class="v2-wc-mon ${rangeActive ? 'is-caught' : ''}">
          <span>Range Guard |w| ≤ 2.0</span>
          <strong>${rangeActive ? 'ALERT: |w′| > 2.0 caught' : isCorrupt ? 'Not yet applied' : 'PASS (0.042 ≤ 2.0)'}</strong>
        </div>
      `;

      readout.textContent =
        index === 0
          ? 'IEEE-754 binary32: 0 | 01111010 (122) | 01011000000100000110001 → 1.344 × 2⁻⁵ ≈ 0.042.'
          : index <= 3
            ? 'Bit 30 flip: 0 | 11111010 (250 < 255) | same mantissa → 0.042 × 2¹²⁸ ≈ 1.43 × 10³⁷ (finite).'
            : index === 4
              ? 'Persistent replica fault: one corrupted weight in h₂ fans out across every downstream logit.'
              : 'Invariant defense: 1 comparison per weight (|w| ≤ B_w) catches finite exponent flips that NaN checks miss.';
      root.dataset.step = String(index);
      root.dataset.corrupted = String(isCorrupt);
      root.dataset.rangeGuard = rangeActive ? 'alert' : 'off';
    }

    return window.MLSysOriginalPlayer.create({
      root,
      outer: context.outer,
      layout: 'compact',
      title: 'How does flipping exponent bit 30 turn w = 0.042 into a silent outlier that evades NaN checks?',
      intro:
        'Flip exponent bit 30 on weight 0.042 to trace how a finite outlier evades NaN checks, corrupts downstream logits, and trips a range guard.',
      scope:
        'Exact IEEE-754 binary32 bit-flip arithmetic from mlsysim Scenarios.Fp32WeightExponentFlip: stored weight w ≈ 0.042 (exponent 01111010₂ = 122, 2⁻⁵), flipping bit 30 yields exponent 11111010₂ = 250 (2¹²³, factor 2¹²⁸, w′ ≈ 1.43 × 10³⁷, finite). Illustrative range bound B_w = 2.0 demonstrates invariant detection.',
      steps,
      render(i, { stage, details }) {
        if (!canvas.isConnected) stage.append(canvas, liveStrip);
        if (details && !monitors.isConnected) details.append(monitors, readout);
        paint(i);
      },
      transition({ from, to, onFrame }) {
        if (from === 3 && to === 4) {
          tokA.setAttribute('visibility', 'visible');
          tokB.setAttribute('visibility', 'visible');
          tokA.setAttribute('fill', '#DC2626');
          onFrame((p) => {
            if (p < 0.5) {
              const q = p * 2;
              const x = 60 + (175 - 60) * q;
              const y = 125 + (152 - 125) * q;
              tokA.setAttribute('cx', x.toFixed(1));
              tokA.setAttribute('cy', y.toFixed(1));
              tokB.setAttribute('cx', x.toFixed(1));
              tokB.setAttribute('cy', y.toFixed(1));
            } else {
              const q = (p - 0.5) * 2;
              tokA.setAttribute('cx', (175 + (290 - 175) * q).toFixed(1));
              tokA.setAttribute('cy', (152 + (125 - 152) * q).toFixed(1));
              tokB.setAttribute('cx', (175 + (290 - 175) * q).toFixed(1));
              tokB.setAttribute('cy', (152 + (180 - 152) * q).toFixed(1));
            }
          });
        }
      }
    });
  };
})();
