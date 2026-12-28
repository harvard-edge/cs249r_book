/* Verified chapter artwork with live forward saved-input caching and backward gradient propagation across Full Fine-Tuning vs TinyTL. */
(() => {
'use strict';
const NS = 'http://www.w3.org/2000/svg';
const el = (tag, a = {}, text) => {
  const n = document.createElementNS(NS, tag);
  Object.entries(a).forEach(([k, v]) => n.setAttribute(k, v));
  if (text !== undefined) n.textContent = text;
  return n;
};
window.MLSysFigureLessons = window.MLSysFigureLessons || {};
window.MLSysFigureLessons['original-v2-tinytl-architecture'] = async (root, context) => {
  if (!context.verifiedArtwork || !window.MLSysOriginalPlayer) throw Error('Verified source artwork and shared player required');
  if (context.verifiedArtwork.getAttribute('viewBox') !== '0 0 900 420') throw Error('Source geometry changed; review required');
  root.classList.add('v2c-tinytl');
  const art = context.verifiedArtwork.cloneNode(true);
  // The final state replaces the diagram's two update summaries with live badges.
  const updateSummaries = art.querySelectorAll('text[y="358"]');
  art.removeAttribute('width');
  art.removeAttribute('height');
  const phoneMedia = window.matchMedia('(max-width: 540px)');
  const syncTinyView = () => art.setAttribute('viewBox', phoneMedia.matches ? '0 36 900 340' : '0 0 900 420');
  syncTinyView();
  art.setAttribute('role', 'img');
  art.setAttribute('aria-label', 'Why does a frozen backbone still need a backward pass? Original chapter diagram with live saved-input tiles and backward gradients.');
  // Keep the readouts in the stage while only the picture pans on phones.
  const picture = document.createElement('div');
  picture.className = 'v2c-picture';
  const phoneStatus = document.createElement('span');
  phoneStatus.className = 'v2c-phone v2c-phone-status';
  const phoneLegend = document.createElement('div');
  phoneLegend.className = 'v2c-phone v2c-phone-legend';
  for (const node of [phoneStatus, phoneLegend]) node.setAttribute('data-mlsys-keep', '');
  // Crop each symbol around its centerline at y=391 so the labels can reflow.
  const legend = el('g', { class: 'v2c-wide', 'data-mlsys-keep': '' });
  const symbolXs = [120, 290, 420, 610];
  art.querySelectorAll('text[y="396"]').forEach((label, i) => {
    const symbol = label.previousElementSibling;
    const entry = document.createElement('span');
    const width = symbol.localName === 'path' ? 44 : 22;
    const icon = el('svg', { viewBox: `${symbolXs[i] - 2} 382 ${width} 18`, 'aria-hidden': 'true' });
    icon.append(symbol.cloneNode(true));
    entry.append(icon, label.textContent);
    phoneLegend.append(entry);
    legend.append(symbol, label);
  });
  art.append(legend);
  const overlay = el('g', { 'data-v2c-overlay': '' });
  const moving = el('g', { 'aria-hidden': 'true' });
  const focusGuard = el('rect', { x: 48, y: 56, width: 804, height: 296, fill: 'none', stroke: 'none', 'data-mlsys-focus': '' });
  art.append(overlay, moving, focusGuard);

  const gradient = '∂L/∂y';
  // The dashed arrows bisect the gaps between the mask tiles and the blocks.
  const arrowX = [158, 568];
  const chip = (x, y, label, fill = '#fef3c7', stroke = '#d97706', textFill = '#7c2d12', attrs = {}, width) => {
    const g = el('g', { 'data-object': label, ...attrs });
    const w = width || (label === gradient ? 34 : Math.max(28, label.length * 6.8 + 10));
    const h = width ? 28 : 22;
    g.append(
      el('rect', { x: x - w / 2, y: y - h / 2, width: w, height: h, rx: 3, fill, stroke, 'stroke-width': 1.5 }),
      el('text', { x, y: y + (width ? 5 : 4), 'text-anchor': 'middle', 'font-size': width ? 15 : 11, 'font-weight': 700, 'font-family': 'Arial, Helvetica, sans-serif', fill: textFill }, label)
    );
    return g;
  };
  const hi = (x, y, w, h, stroke = '#1F407A', sw = 2.4, dash = '') =>
    el('rect', { x: x - 2, y: y - 2, width: w + 4, height: h + 4, rx: 4, fill: 'none', stroke, 'stroke-width': sw, ...(dash ? { 'stroke-dasharray': dash } : {}) });

  const status = document.createElement('p');
  status.className = 'v2c-status';
  const note = document.createElement('p');
  note.className = 'v2c-reading';
  note.textContent = 'Hatched tiles mark state kept or recomputed for backpropagation. Their widths show relative sizes schematically. The counter tracks only saved inputs. Mask tiles represent separate activation state. Some layers also require normalization state.';
  let mounted = false;
  function camera(x) {
    if (picture.scrollWidth <= picture.clientWidth) return;
    const scale = art.getBoundingClientRect().width / 900;
    picture.scrollLeft = Math.max(0, x * scale - picture.clientWidth / 2);
  }

  const blockYs = [118, 170, 222];
  const centerYs = [136, 188, 240, 308];
  const saved = index => [0, 1, 2, 3].map(i => index >= i + 1 && (index < 5 || i < 8 - index));

  const steps = [
    { label: 'Before forward', description: 'Both 3-block architectures hold persistent weights before the forward pass begins (0 live saved-input tiles). Panel A marks backbone weights W trainable, whereas Panel B (TinyTL) freezes backbone weights W and trains only each block\'s bias vector b, the lite residual modules, and the classifier.' },
    { label: 'Forward · block 1', description: 'Panel A saves the full input A1 to compute the weight gradient. For a linear layer with input x and output y, that gradient is ∂L/∂W = (∂L/∂y)xᵀ. In Panel B, W is frozen, so the full Block 1 input is not saved for a weight gradient. Panel B saves the downsampled input s1 for the lite residual module, which adds its result to the block output. Each panel holds one input record alongside the activation mask.' },
    { label: 'Forward · block 2', description: 'Forward execution advances through Block 2: Panel A retains full input tile A2 alongside A1, while Panel B retains small lite-residual inputs s1 and s2. Each panel now has two live input records in addition to any required activation or normalization state.' },
    { label: 'Forward · block 3', description: 'Block 3 executes in both panels, adding full input tile A3 in Panel A versus compact lite-residual input s3 in Panel B. All 3 block-input records (A1–A3 vs s1–s3) remain live in memory awaiting backpropagation.' },
    { label: 'Classifier forward', description: 'Each classifier saves its input, shown as tile A4 in both panels. Each panel now holds four input records. The other three are full block inputs A1–A3 in Panel A and compact lite-residual inputs s1–s3 in Panel B.' },
    { label: 'Classifier backward', description: 'Backpropagation starts at the Classifier: both panels consume and release Classifier input tile A4 to compute Classifier gradients and send the activation gradient ∂L/∂y upward to Block 3 (3 block-input records remain live). At each block, y denotes that block\'s output, starting here with Block 3.' },
    { label: 'Backward · block 3', description: 'The activation gradient ∂L/∂y traverses Block 3 in both models. Panel A consumes wide tile A3 to form backbone weight gradients, while Panel B sums incoming gradients over positions that share a bias and consumes s3 for the lite residual. Frozen W stays unchanged. Each panel has two input records left.' },
    { label: 'Backward · block 2', description: 'The dashed backward pass continues through frozen Block 2 so the activation gradient ∂L/∂y can reach earlier trainable biases and lite residuals. Panel A consumes and releases A2 while Panel B consumes and releases s2 (1 record remains live).' },
    { label: 'Backward · block 1', description: 'The activation gradient ∂L/∂y reaches Block 1, the block nearest the input, consuming and releasing A1 in Panel A and s1 in Panel B (0 live saved-input records remain). Freezing backbone weights reduced the size of saved inputs without shortening the 3-block backward path.' },
    { label: 'Optimizer update', description: 'The optimizer updates every weight and bias in Panel A. In Panel B, W stays frozen, and only the biases b, the lite residual modules, and the classifier change. TinyTL saves smaller block inputs, but its backward pass still crosses all three blocks, and the lite residual modules add some memory overhead.' }
  ];

  const controller = window.MLSysOriginalPlayer.create({
    root,
    outer: context.outer,
    layout: 'compact',
    title: 'Why does a frozen backbone still need a backward pass?',
    intro: 'Compare saved activation tiles across 3 blocks and 1 classifier as gradients propagate backward through full fine-tuning and TinyTL.',
    scope: 'Three-block backbone plus 1 classifier comparing Panel A (Full fine-tuning, updating all weights W) against Panel B (TinyTL, freezing backbone W and training biases b, lite residual modules, and the classifier). Each lite residual module processes a downsampled copy of its block input and adds its result to the block output. Tile widths illustrate relative size for full inputs A1–A3 and downsampled inputs s1–s3.',
    steps,
    render(index, { stage, details }) {
      if (!mounted) {
        stage.classList.add('v2c-stage');
        picture.tabIndex = 0;
        picture.setAttribute('aria-label', 'Mechanism diagram; swipe horizontally on a narrow screen or use Expand');
        picture.append(art);
        stage.append(phoneStatus, picture, phoneLegend);
        details.append(status, note);
        mounted = true;
      }
      overlay.replaceChildren();
      moving.replaceChildren();
      updateSummaries.forEach(label => label.style.display = index === 9 ? 'none' : '');
      root.dataset.modelState = String(index);
      const live = saved(index);
      root.dataset.saved = JSON.stringify(live);
      root.dataset.tinyBackbone = 'W0,W0,W0';
      root.dataset.backwardBlock = index >= 6 && index <= 8 ? String(9 - index) : '';

      // Saved-input tile status across Panel A and Panel B on the verified chapter diagram
      for (let panel = 0; panel < 2; panel++) {
        for (let b = 0; b < 4; b++) {
          const isLive = live[b];
          const tx = b < 3 ? (panel ? 440 : 30) : (panel ? 440 : 30);
          const ty = b < 3 ? 125 + b * 52 : 295;
          const tw = b < 3 ? (panel ? 20 : 80) : 40;
          const th = b < 3 ? 22 : 26;
          const maskW = b < 3 ? (panel ? 106 : 106) : 40;
          const g = el('g', { 'data-saved-panel': String(panel), 'data-saved-block': String(b + 1), 'data-live': String(isLive) });
          if (isLive) {
            g.append(hi(tx, ty, tw, th, '#0284c7', 2.2));
          } else {
            g.append(
              el('rect', { x: tx - 1, y: ty - 1, width: maskW + 2, height: th + 2, rx: 2, fill: '#ffffff', 'fill-opacity': 0.84, stroke: '#cbd5e1', 'stroke-width': 1.2, 'stroke-dasharray': '3 2' })
            );
          }
          overlay.append(g);
        }
      }

      // Active stage highlights (Forward 1..4, Backward 5..8, Update 9)
      if (index >= 1 && index <= 4) {
        const s = index - 1;
        const by = s < 3 ? blockYs[s] : 288;
        const bh = s < 3 ? 36 : 40;
        overlay.append(hi(180, by, 150, bh, '#0284c7', 2.5), hi(590, by, 150, bh, '#0284c7', 2.5));
        if (s < 3) overlay.append(hi(760, 122 + s * 52, 110, 28, '#0284c7', 2.2));
      } else if (index >= 5 && index <= 8) {
        const s = 8 - index; // 3=Classifier, 2=Block3, 1=Block2, 0=Block1
        const by = s < 3 ? blockYs[s] : 288;
        const bh = s < 3 ? 36 : 40;
        const cy = centerYs[s];
        overlay.append(hi(180, by, 150, bh, '#d97706', 2.5), hi(590, by, 150, bh, '#d97706', 2.5));
        if (s < 3) overlay.append(hi(700, 124 + s * 52, 32, 24, '#d97706', 2.2), hi(760, 122 + s * 52, 110, 28, '#d97706', 2.2));
        arrowX.forEach((x, panel) => overlay.append(
          chip(x, cy, gradient, '#fef3c7', '#d97706', '#7c2d12', { 'data-gradient-panel': String(panel), 'data-gradient-at': index === 5 ? 'classifier' : String(9 - index) })
        ));
      } else if (index === 9) {
        // Panel A updates all 3 backbone blocks + classifier; Panel B updates only bias, lite residual, and classifier
        blockYs.forEach((by, k) => {
          overlay.append(
            hi(180, by, 150, 36, '#16a34a', 2.6),
            hi(700, 124 + k * 52, 32, 24, '#16a34a', 2.4),
            hi(760, 122 + k * 52, 110, 28, '#16a34a', 2.4)
          );
        });
        overlay.append(
          hi(180, 288, 150, 40, '#16a34a', 2.6),
          hi(590, 288, 150, 40, '#16a34a', 2.6),
          chip(255, 356, 'W, b, and classifier updated', '#dcfce7', '#16a34a', '#14532d', { 'data-weight': 'trainable', 'data-version': '1' }, 230),
          chip(665, 356, 'W frozen; b, lite residuals, classifier updated', '#dcfce7', '#16a34a', '#14532d', { 'data-weight': 'frozen', 'data-version': '0' }, 350)
        );
      }

      const liveCount = live.filter(Boolean).length;
      const badgeLabel = index === 9
        ? 'Optimizer update · TinyTL W frozen'
        : `${index >= 5 ? 'Backward' : index === 0 ? 'Idle' : 'Forward'} · Saved inputs: ${liveCount} of 4 per panel`;
      const fill = index === 9 ? '#dcfce7' : index >= 5 ? '#fef3c7' : '#e0f2fe';
      const stroke = index === 9 ? '#16a34a' : index >= 5 ? '#d97706' : '#0284c7';
      const badge = chip(430, 23, badgeLabel, fill, stroke, '#0f172a', { 'data-mlsys-keep': '' }, 330);
      phoneStatus.textContent = badgeLabel;
      phoneStatus.style.backgroundColor = fill;
      phoneStatus.style.borderColor = stroke;
      badge.classList.add('v2c-wide');
      overlay.append(badge);

      status.textContent = index === 9
        ? steps[index].description
        : index >= 5
        ? `Backward reaches ${index === 5 ? 'the classifier' : `block ${9 - index}`} in both models. Live saved-input records per model: ${liveCount}.`
        : `Forward progress: ${Math.min(index, 4)} stages complete; live saved-input records per model: ${liveCount}.`;
      if (index >= 5) picture.scrollLeft = picture.scrollWidth;
      else camera(450);
    },
    transition({ from, to, onFrame }) {
      if (to !== from + 1) return;
      const motions = to <= 4
        ? [0, 1].map(panel => ({
            label: to === 1 ? 'x₀' : `x${to - 1}`,
            fill: '#e0f2fe',
            stroke: '#0284c7',
            path: [[panel ? 665 : 255, to === 1 ? 81 : centerYs[to - 2]], [panel ? 665 : 255, centerYs[to - 1]]]
          }))
        : to <= 8
        ? arrowX.map(x => ({
            label: gradient,
            fill: '#fef3c7',
            stroke: '#d97706',
            path: [[x, to === 5 ? 334 : centerYs[9 - to]], [x, centerYs[8 - to]]]
          }))
        : to === 9
        ? [{ label: 'step ✓', fill: '#dcfce7', stroke: '#16a34a', path: [[715, 308], [715, 136]] }]
        : [];
      if (to >= 6 && to <= 8) overlay.querySelectorAll('[data-gradient-panel]').forEach(g => g.setAttribute('visibility', 'hidden'));
      const packets = motions.map(m => {
        const g = chip(0, 0, m.label, m.fill, m.stroke, '#0f172a', { 'data-motion-object': 'true' });
        moving.append(g);
        const lengths = m.path.slice(1).map((p, i) => Math.hypot(p[0] - m.path[i][0], p[1] - m.path[i][1]));
        return { ...m, g, lengths, total: lengths.reduce((a, b) => a + b, 0) };
      });
      onFrame(p => {
        root.dataset.animationProgress = String(p);
        packets.forEach(m => {
          let d = p * m.total, i = 0;
          while (i < m.lengths.length - 1 && d > m.lengths[i]) d -= m.lengths[i++];
          const a = m.path[i], b = m.path[i + 1], f = m.lengths[i] ? d / m.lengths[i] : 1;
          const px = a[0] + (b[0] - a[0]) * f, py = a[1] + (b[1] - a[1]) * f;
          m.g.setAttribute('transform', `translate(${px},${py})`);
          if (m === packets[Math.min(1, packets.length - 1)]) camera(px);
        });
      });
    }
  });
  phoneMedia.addEventListener('change', syncTinyView);
  const origDestroy = controller.destroy;
  controller.destroy = () => { phoneMedia.removeEventListener('change', syncTinyView); origDestroy(); };
  return controller;
};
})();
