/* Verified chapter artwork with live cohort broadcast, local training, round deadline enforcement, and example-weighted FedAvg aggregation. */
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
window.MLSysFigureLessons['original-v2-federated-averaging-cycle'] = async (root, context) => {
  if (!context.verifiedArtwork || !window.MLSysOriginalPlayer) throw Error('Verified source artwork and shared player required');
  if (context.verifiedArtwork.getAttribute('viewBox') !== '0 0 920 450') throw Error('Source geometry changed; review required');
  root.classList.add('v2c-lesson');
  const art = context.verifiedArtwork.cloneNode(true);
  art.removeAttribute('width');
  art.removeAttribute('height');
  art.setAttribute('role', 'img');
  art.setAttribute('aria-label', 'Whose model enters this FedAvg round? Original chapter diagram with live client uploads and deadline aggregation.');
  const overlay = el('g', { 'data-v2c-overlay': '' });
  const moving = el('g', { 'aria-hidden': 'true' });
  const focusGuard = el('rect', { x: 36, y: 30, width: 848, height: 390, fill: 'none', stroke: 'none', 'data-mlsys-focus': '' });
  art.append(overlay, moving, focusGuard);

  const chip = (x, y, label, fill = '#fef3c7', stroke = '#d97706', textFill = '#7c2d12', attrs = {}) => {
    const g = el('g', { 'data-object': label, ...attrs });
    const w = Math.max(30, label.length * 9 + 12);
    // Upload labels occupy the gap between adjacent training bars.
    const h = attrs['data-accepted-client'] ? 20 : 22;
    g.append(
      el('rect', { x: x - w / 2, y: y - h / 2, width: w, height: h, rx: 3, fill, stroke, 'stroke-width': 1.5 }),
      el('text', { x, y: y + 5, 'text-anchor': 'middle', 'font-size': 15, 'font-weight': 700, 'font-family': 'sans-serif', fill: textFill }, label)
    );
    return g;
  };
  const hi = (x, y, w, h, stroke = '#7c3aed', sw = 2.4, dash = '') =>
    el('rect', { x: x - 2, y: y - 2, width: w + 4, height: h + 4, rx: 4, fill: 'none', stroke, 'stroke-width': sw, ...(dash ? { 'stroke-dasharray': dash } : {}) });

  const header = document.createElement('p');
  header.className = 'v2c-header';
  header.setAttribute('data-mlsys-keep', '');
  // The shared player announces plain text. Typeset only the visible copies.
  function typeset(node) {
    if (!node) return;
    const parts = node.textContent.split(/(n round|n k|θ k)\b/);
    if (parts.length === 1) return;
    node.replaceChildren();
    parts.forEach((part, i) => {
      if (i % 2 === 0) { node.append(part); return; }
      const sub = document.createElement('sub');
      sub.textContent = part.slice(2);
      node.append(part[0], sub);
    });
  }
  const status = document.createElement('p');
  status.className = 'v2c-status';
  status.setAttribute('aria-live', 'polite');
  const note = document.createElement('p');
  note.className = 'v2c-reading';
  note.textContent = 'The coordinator accepts completed model uploads before the round deadline and never transfers raw client datasets D1–D5. The scalar models θk and local counts nk illustrate example-weighted FedAvg.';
  let mounted = false, stageNode = null, stageResize = null, cameraTarget = 0;
  function camera(x) {
    cameraTarget = x;
    if (!stageNode || stageNode.clientWidth >= 540) { if (stageNode) stageNode.scrollLeft = 0; return; }
    const scale = art.getBoundingClientRect().width / 920;
    stageNode.scrollLeft = Math.max(0, x * scale - stageNode.clientWidth / 2);
  }

  const rowYs = [146, 196, 246, 296, 346];
  const barWidths = [216, 276, 156, 306, 360];
  const ends = [496, 556, 436, 586, 640];
  const counts = [1, 2, 1, 2, 3];
  const dWidths = counts.map(count => 36 * count);
  dWidths.forEach((width, k) => {
    const y = 135 + 50 * k;
    art.querySelector(`rect[x="110"][y="${y}"]`).setAttribute('width', width);
    art.querySelector(`text[text-anchor="middle"][y="${y + 16}"]`).setAttribute('x', 110 + width / 2);
  });
  const models = [1, 3, 5, 7, null];
  const accepted = [0, 1, 2, 3];
  const n = accepted.reduce((s, k) => s + counts[k], 0);
  const sum = accepted.reduce((s, k) => s + counts[k] * models[k], 0);
  const mean = sum / n;

  const deadline = 'When the round deadline expires, Client 5 has not finished training, so the coordinator drops it and its n5 = 3 examples.';
  const cost = "The cost of the deadline is that Client 5's 3 examples have no influence on this global model.";
  const steps = [
    { label: 'Select and broadcast', description: 'The coordinator selects a cohort of 5 clients (Client 1 to Client 5, holding D1–D5 with nk = 1, 2, 1, 2, 3 local examples) and broadcasts initial global model θ = 0 while private datasets stay on each device.' },
    { label: 'Local work', description: 'Clients 1–4 finish their local epochs and obtain models with values 1, 3, 5, and 7. Client 5 is still training. Its blue bar reaches the red deadline before it can upload a model.' },
    { label: 'Timely uploads', description: 'The 4 timely clients (Clients 1–4) upload their completed models (θ1 = 1, θ2 = 3, θ3 = 5, θ4 = 7) and example counts (n1 = 1, n2 = 2, n3 = 1, n4 = 2) to the coordinator before the deadline.' },
    { label: 'Close the round', description: `${deadline} Only the 4 timely clients enter the round, fixing the accepted example denominator at n round = 1 + 2 + 1 + 2 = ${n} examples.` },
    { label: 'Example-weighted aggregate', description: `The coordinator computes the example-weighted sum 1×1 + 2×3 + 1×5 + 2×7 = ${sum} and divides by the ${n} accepted examples to publish the next global model: Next θ = ${sum} / ${n} ≈ ${mean.toFixed(2)}. ${cost}` }
  ];

  const controller = window.MLSysOriginalPlayer.create({
    root,
    outer: context.outer,
    layout: 'compact',
    title: 'Whose model enters this FedAvg round?',
    intro: 'Follow each upload to the round deadline. Which clients supply both a model and an example count for the average?',
    scope: 'Coordinator and 5-client FedAvg round with toy scalar models θk = 1, 3, 5, 7 for Clients 1–4 and local dataset sizes nk = 1, 2, 1, 2, 3 examples (D1–D5). Client 5 has not finished training at the deadline. Illustrates over-selection, round deadline enforcement, and example-weighted aggregation Σ(n k / n round) θ k.',
    steps,
    render(index, { stage, details }) {
      if (!mounted) {
        // Only the artwork pans. The status wraps to the width of the player.
        stageNode = document.createElement('div');
        stageNode.className = 'v2c-stage';
        stageNode.tabIndex = 0;
        stageNode.setAttribute('aria-label', 'Mechanism diagram; swipe horizontally on a narrow screen or use Expand');
        stageNode.append(art);
        stage.append(header, stageNode);
        typeset(root.querySelector('.mlsys-original-scope'));
        details.append(status, note);
        mounted = true;
        if (typeof ResizeObserver === 'function') {
          stageResize = new ResizeObserver(() => camera(cameraTarget));
          stageResize.observe(stageNode);
        }
      }
      overlay.replaceChildren();
      moving.replaceChildren();
      root.dataset.modelState = String(index);
      root.dataset.accepted = index >= 2 ? '1,2,3,4' : '';
      root.dataset.denominator = String(index >= 3 ? n : 0);
      root.dataset.weightedSum = String(index === 4 ? sum : 0);
      root.dataset.aggregate = index === 4 ? String(mean) : '';

      // Dataset size tags on D1..D5
      counts.forEach((cnt, k) => {
        const dy = 135 + k * 50;
        if (index === 0) overlay.append(hi(110, dy, dWidths[k], 22, '#16a34a', 2));
        overlay.append(
          el('text', { x: 240, y: dy + 16, 'text-anchor': 'middle', 'font-size': 14, 'font-weight': 700, 'font-family': 'sans-serif', fill: '#15803d' }, `n${k + 1}=${cnt}`)
        );
      });

      if (index === 0) overlay.append(hi(240, 40, 220, 58, '#7c3aed', 2.6));
      if (index < 4) {
        overlay.append(el('rect', { x: 654, y: 38, width: 238, height: 62, rx: 4, fill: '#ffffff', 'fill-opacity': 0.65 }));
      }
      if (index >= 1) {
        models.forEach((m, k) => {
          const y = 135 + k * 50;
          const active = index === 1;
          if (active) overlay.append(hi(280, y, barWidths[k], 22, k === 4 ? '#dc2626' : '#0284c7', 2));
          const lbl = m === null ? (index < 3 ? 'running…' : 'unfinished') : `θ${k + 1}=${m}`;
          // Keep the longer training label in view as the camera follows the deadline.
          const x = k === 4 ? 525 : 280 + Math.min(barWidths[k] - 32, 128);
          overlay.append(chip(x, rowYs[k], lbl, k === 4 && index >= 3 ? '#fee2e2' : '#e0f2fe', k === 4 && index >= 3 ? '#dc2626' : '#0284c7', '#0f172a'));
        });
      }
      if (index >= 2) {
        accepted.forEach(k => {
          overlay.append(
            hi(ends[k], 135 + k * 50, 26, 22, '#d97706', 2.2),
            chip(k === 0 ? 555 : Math.min(ends[k] + 13, 595), rowYs[k] - 25.5, `θ${k + 1}=${models[k]}`, '#fef3c7', '#d97706', '#7c2d12', { 'data-accepted-client': String(k + 1) })
          );
        });
      }
      if (index >= 3) {
        overlay.append(
          hi(640, 335, 80, 22, '#dc2626', 2.4, '4 2'),
          chip(720, 318, 'excluded (n5=3)', '#fee2e2', '#dc2626', '#991b1b', { 'data-late-region': 'true', 'data-excluded-client': '5' })
        );
      }
      if (index === 4) {
        overlay.append(hi(656, 40, 234, 58, '#7c3aed', 2.8));
      }

      header.dataset.fedHeader = index === 4 ? 'result' : 'formula';
      header.textContent = index === 4
        ? `Σ n k θ k = 1×1 + 2×3 + 1×5 + 2×7 = ${sum} · Next θ = ${sum}/${n} ≈ ${mean.toFixed(2)}`
        : index === 3
        ? `Clients 1–4 accepted · n round = 1 + 2 + 1 + 2 = ${n} · Client 5 dropped`
        : index === 2
        ? 'Timely uploads (θ, n) · C1\u00a0(1,\u00a01) · C2\u00a0(3,\u00a02) · C3\u00a0(5,\u00a01) · C4\u00a0(7,\u00a02)'
        : index === 1
        ? 'Clients 1–4 finish local training · Client 5 still training'
        : 'Global θ = 0 sent to 5 clients · D1–D5 remain local';
      typeset(header);
      // The shared player creates the narration immediately after render returns.
      if (index === 3) queueMicrotask(() => typeset(root.querySelector('.mlsys-original-narration p')));

      status.textContent = index === 4
        ? `Accepted examples: ${counts.slice(0, 4).join(' + ')} = ${n}. Weighted model sum: ${sum}. Next θ (rounded): ${mean.toFixed(2)}. ${cost}`
        : index >= 3
        ? `${deadline} Clients 1–4 accepted. Denominator: ${n} accepted examples.`
        : index === 2
        ? 'Coordinator holds 4 timely uploads; client 5 has not completed.'
        : 'Private data D1–D5 remains on the clients; the broadcast sends each client a copy of the global model.';
      camera(index === 0 ? 0 : index === 1 ? 420 : index === 4 ? 720 : 620);
    },
    transition({ from, to, onFrame }) {
      if (to !== from + 1) return;
      const motions = to === 1
        ? counts.map((_, k) => ({ label: k === 4 ? 'epoch…' : `θ${k + 1}`, fill: '#e0f2fe', stroke: '#0284c7', path: [[295, rowYs[k]], [Math.min(ends[k] - 18, 620), rowYs[k]]] }))
        : to === 2
        ? accepted.map(k => ({ label: `θ${k + 1}`, fill: '#fef3c7', stroke: '#d97706', path: [[ends[k] + 13, rowYs[k]], [630, rowYs[k]], [630, 69], [656, 69]] }))
        : to === 3
        ? [{ label: 'late', fill: '#fee2e2', stroke: '#dc2626', path: [[630, 346], [690, 346]] }]
        : to === 4
        ? accepted.map(k => ({ label: `${counts[k]}×${models[k]}`, fill: '#f3e8ff', stroke: '#7c3aed', path: [[656, 69], [773, 69]] }))
        : [];
      status.textContent = 'Transition in progress; destination state is pending. ' + status.textContent;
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
          if (m === packets[0]) camera(px);
        });
      });
    }
  });
  const destroy = controller.destroy;
  controller.destroy = () => { stageResize?.disconnect(); destroy(); };
  return controller;
};
})();
