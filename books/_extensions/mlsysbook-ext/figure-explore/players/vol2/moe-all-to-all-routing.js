/* Verified chapter artwork with live 16-token Dispatch & Return AllToAll shuffles. */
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
window.MLSysFigureLessons['original-v2-moe-all-to-all-routing'] = async (root, context) => {
  if (!context.verifiedArtwork || !window.MLSysOriginalPlayer) throw Error('Verified source artwork and shared player required');
  if (context.verifiedArtwork.getAttribute('viewBox') !== '0 0 760 438') throw Error('Source geometry changed; review required');
  root.classList.add('v2c-lesson');
  const art = context.verifiedArtwork.cloneNode(true);
  art.removeAttribute('width');
  art.removeAttribute('height');
  art.setAttribute('role', 'img');
  art.setAttribute('aria-label', 'How does each expert result find its original token? Original chapter diagram with live token routing.');
  const overlay = el('g', { 'data-v2c-overlay': '' });
  const dispatchRoute = art.querySelector('path[d="M180,89 H190 L295,269 H305"]');
  const returnRoute = art.querySelector('path[d="M455,269 H465 L570,89 H580"]');
  if (!dispatchRoute || !returnRoute) throw Error('Expert route geometry changed');
  const moving = el('g', { 'aria-hidden': 'true' });
  const focusGuard = el('rect', { x: 28, y: 26, width: 704, height: 388, fill: 'none', stroke: 'none', 'data-mlsys-focus': '' });
  art.append(overlay, moving, focusGuard);

  // Exact slot centers in moe-all-to-all-routing.svg:
  // Origin Rank r (0..3), slot s (0..3): rect(42+s*32, 104+r*90, 24, 24) -> center (54+s*32, 116+r*90)
  // Expert r (0..3), slot s (0..3): rect(317+s*32, 104+r*90, 24, 24) -> center (329+s*32, 116+r*90)
  // Return Rank r (0..3), slot s (0..3): rect(592+s*32, 104+r*90, 24, 24) -> center (604+s*32, 116+r*90)
  const labels = 'abcdefghijklmnop'.split('');
  const assignment = [2, 0, 3, 1, 1, 3, 0, 2, 0, 2, 1, 3, 3, 1, 2, 0];
  const expertRows = Array.from({ length: 4 }, (_, r) => labels.filter((_, i) => assignment[i] === r));
  const staysLocal = i => Math.floor(i / 4) === assignment[i];
  const localLabels = labels.filter((_, i) => staysLocal(i));
  const remoteCount = labels.length - localLabels.length;
  const origin = i => [54 + (i % 4) * 32, 116 + Math.floor(i / 4) * 90];
  const expert = i => [329 + expertRows[assignment[i]].indexOf(labels[i]) * 32, 116 + assignment[i] * 90];
  const returned = i => [604 + (i % 4) * 32, 116 + Math.floor(i / 4) * 90];
  // The cloned expert labels sit five SVG units below their slot centers.
  const expertLabels = labels.map((_, i) => {
    const [x, y] = expert(i);
    return art.querySelector(`text[x="${x}"][y="${y + 5}"]`);
  });

  const tile = (x, y, txt, isAmber = false, isDone = false, attrs = {}) => {
    const g = el('g', attrs);
    const fill = isAmber ? '#fef3c7' : isDone ? '#dcfce7' : '#EAF1F8';
    const stroke = isAmber ? '#d97706' : isDone ? '#16a34a' : '#1F407A';
    const output = txt.startsWith('y_');
    const label = el('text', { x, y: y + (output ? 2 : 4), 'text-anchor': 'middle', 'font-size': !output && txt.length > 2 ? 8.5 : 10.5, 'font-weight': 700, 'font-family': 'sans-serif', fill: isAmber ? '#7c2d12' : '#14294e' }, output ? 'y' : txt);
    if (output) label.append(el('tspan', { dy: 2.5, 'font-size': 8.5 }, txt.slice(2)));
    g.append(
      el('rect', { x: x - 12, y: y - 12, width: 24, height: 24, rx: 2, fill, stroke, 'stroke-width': isAmber ? 2.2 : 1.3 }),
      label
    );
    return g;
  };

  const status = document.createElement('p');
  status.className = 'v2c-status';
  status.setAttribute('aria-live', 'polite');
  const note = document.createElement('p');
  note.className = 'v2c-reading';
  note.textContent = 'Amber follows token a. The saved source rank and slot identify where each expert output belongs.';
  let mounted = false, stageNode = null;
  function camera(x) {
    if (!stageNode || stageNode.clientWidth >= 540) { if (stageNode) stageNode.scrollLeft = 0; return; }
    const scale = art.getBoundingClientRect().width / 760;
    stageNode.scrollLeft = Math.max(0, x * scale - stageNode.clientWidth / 2);
  }

  const steps = [
    { label: 'Tokens at their owners', description: 'Token a starts in the first slot on rank 0. The gate selects expert 2 for it, and the router records the source rank and slot for the return trip.' },
    { label: 'Dispatch to expert ranks', description: `Dispatch groups tokens by their selected expert. Of the ${labels.length} tokens, ${remoteCount} change ranks. The ${localLabels.length} tokens ${localLabels.join(', ')} stay on their own rank. Token a crosses from rank 0 to expert 2, where it joins h, j, and o.` },
    { label: 'Expert computation', description: 'Expert 2 runs its feed-forward network on its local batch. The amber tile changes from a to a′. Its value has changed, but its recorded destination for the return trip is still the first slot on rank 0.' },
    { label: 'Inverse return', description: `The return exchange restores each output to its original sequence slot. The ${remoteCount} remote outputs cross back, including a′ from expert 2 to rank 0. The ${localLabels.length} outputs whose experts are local stay on their original ranks.` },
    { label: 'Combine at origin', description: `The outputs are already in their original slots. In this top-1 example, rank 0 multiplies a′ by the gate weight for expert 2 to produce the first output, yₐ. Each of the two AllToAll exchanges moved ${remoteCount} of the ${labels.length} tokens between ranks, traffic that stresses the fabric's bisection bandwidth.` }
  ];

  const controller = window.MLSysOriginalPlayer.create({
    root,
    outer: context.outer,
    layout: 'compact',
    title: 'How does each expert result find its original token?',
    intro: 'Follow token a from Rank 0 to Expert 2 and back as 2 AllToAll shuffles route 16 tokens across 4 ranks and 4 experts.',
    scope: 'Expert parallelism across 4 ranks (Rank 0–Rank 3), each owning 4 input tokens (16 tokens total: a–d on Rank 0, e–h on Rank 1, i–l on Rank 2, m–p on Rank 3) and hosting 1 expert FFN (Expert 0–Expert 3). This example assigns four tokens to each expert. Other gate decisions can give experts different loads. Under top-1 gating, the forward layer uses 2 AllToAll collectives (Dispatch and Return) before the gate-weighted Combine step.',
    steps,
    render(index, { stage, details }) {
      if (!mounted) {
        stageNode = stage;
        stage.classList.add('v2c-stage');
        stage.tabIndex = 0;
        stage.setAttribute('aria-label', 'Mechanism diagram; swipe horizontally on a narrow screen or use Expand');
        stage.append(art);
        details.append(status, note);
        mounted = true;
      }
      overlay.replaceChildren();
      moving.replaceChildren();
      root.dataset.modelState = String(index);
      root.dataset.liveCount = String(labels.length);
      root.dataset.tokenA = index === 0 ? 'rank0:a' : index <= 2 ? 'expert2' : 'rank0:a';
      root.dataset.valueA = index < 2 ? 'a' : index === 2 || index === 3 ? 'a-prime' : 'gate2-times-a-prime';

      // Soft veil on inactive columns so active column pops while original diagram remains visible
      if (index === 0) overlay.append(el('rect', { x: 300, y: 68, width: 435, height: 352, fill: '#ffffff', 'fill-opacity': '0.52' }));
      if (index === 1 || index === 2) {
        overlay.append(
          el('rect', { x: 26, y: 68, width: 158, height: 352, fill: '#ffffff', 'fill-opacity': '0.45' }),
          el('rect', { x: 576, y: 68, width: 158, height: 352, fill: '#ffffff', 'fill-opacity': '0.52' })
        );
      }
      if (index >= 3) overlay.append(el('rect', { x: 26, y: 68, width: 434, height: 352, fill: '#ffffff', 'fill-opacity': '0.45' }));

      dispatchRoute.style.opacity = index >= 1 && index <= 2 ? '1' : '.24';
      returnRoute.style.opacity = index >= 3 ? '1' : '.24';

      // Render live 16 tokens in their exact verified SVG slots
      labels.forEach((lbl, i) => {
        expertLabels[i].textContent = index >= 3 ? lbl + '′' : lbl;
        const pos = index === 0 ? origin(i) : index <= 2 ? expert(i) : returned(i);
        const txt = index === 4 ? 'y_' + lbl : lbl + (index >= 2 ? '′' : '');
        overlay.append(tile(pos[0], pos[1], txt, i === 0, index === 4 && i > 0, {
          'data-live-token': 'true',
          'data-origin': Math.floor(i / 4),
          'data-slot': i % 4,
          'data-expert': assignment[i],
          'data-location': index === 0 ? 'origin' : index <= 2 ? 'expert' : 'returned'
        }));
      });

      // Column focus frame
      const colX = index === 0 ? 28 : index <= 2 ? 303 : 578;
      overlay.append(el('rect', { x: colX, y: 72, width: 154, height: 346, rx: 5, fill: 'none', stroke: index === 4 ? '#16a34a' : '#d97706', 'stroke-width': 2.2 }));

      status.textContent = `Token a · ${index === 0 ? 'Rank 0, slot 0 → gate selects Expert 2' : index === 1 ? 'dispatched to Expert 2' : index === 2 ? 'a′ = Expert 2(a), retaining origin Rank 0 / slot 0' : index === 3 ? 'a′ returned to Rank 0 / slot 0' : 'Rank 0 combines y_a = gate₂(a) × a′'}. All ${labels.length} token identities conserved.`;
      camera(index === 0 ? 105 : index <= 2 ? 380 : 655);
    },
    transition({ from, to, onFrame }) {
      if (to !== from + 1) return;
      const exchange = to === 1 || to === 3;
      const motions = exchange
        ? labels.flatMap((lbl, i) => {
            const label = lbl + (to === 3 ? '′' : '');
            const start = to === 1 ? origin(i) : expert(i);
            const end = to === 1 ? expert(i) : returned(i);
            if (staysLocal(i)) {
              moving.append(tile(...end, label, false, false, { 'data-local-token': lbl }));
              return [];
            }
            return [{ label, amber: i === 0, path: [start, end] }];
          })
        : to === 2
        ? [{ label: 'a → a′', amber: true, path: [expert(0), [expert(0)[0], expert(0)[1] - 16], expert(0)] }]
        : to === 4
        ? [{ label: 'y_a', amber: true, path: [returned(0), [returned(0)[0], returned(0)[1] - 16], returned(0)] }]
        : [];
      if (exchange) overlay.querySelectorAll('[data-live-token]').forEach(n => n.setAttribute('visibility', 'hidden'));
      status.textContent = 'Transition in progress; destination state is pending. ' + status.textContent;
      const packets = motions.map(m => {
        const g = tile(0, 0, m.label, m.amber, false, { 'data-motion-object': 'true' });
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
  return controller;
};
})();
