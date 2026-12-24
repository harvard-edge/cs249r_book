/* Verified chapter artwork with live cyclic PFC buffer occupancy and watchdog recovery. */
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
window.MLSysFigureLessons['original-v2-pfc-credit-deadlock'] = async (root, context) => {
  if (!context.verifiedArtwork || !window.MLSysOriginalPlayer) throw Error('Verified source artwork and shared player required');
  if (context.verifiedArtwork.getAttribute('viewBox') !== '0 -4 680 420') throw Error('Source geometry changed; review required');
  root.classList.add('v2c-lesson');
  const art = context.verifiedArtwork.cloneNode(true);
  art.removeAttribute('width');
  art.removeAttribute('height');
  art.setAttribute('role', 'img');
  art.setAttribute('aria-label', 'What must change before a deadlocked queue can forward? Original chapter diagram with live buffer slots.');
  const overlay = el('g', { 'data-v2c-overlay': '' });
  const moving = el('g', { 'aria-hidden': 'true' });
  const focusGuard = el('rect', { x: 45, y: 18, width: 590, height: 376, fill: 'none', stroke: 'none', 'data-mlsys-focus': '' });
  art.append(overlay, moving, focusGuard);

  const chip = (x, y, label, fill = '#fef3c7', stroke = '#d97706', textFill = '#14294e', attrs = {}) => {
    const g = el('g', { 'data-object': label, ...attrs });
    const w = Math.max(28, label.length * 6.5 + 10);
    g.append(
      el('rect', { x: x - w / 2, y: y - 10, width: w, height: 20, rx: 3, fill, stroke, 'stroke-width': 1.5 }),
      el('text', { x, y: y + 4, 'text-anchor': 'middle', 'font-size': 10.5, 'font-weight': 700, 'font-family': 'sans-serif', fill: textFill }, label)
    );
    return g;
  };

  // Exact switch boxes in pfc-credit-deadlock.svg:
  // Switch 1 (b1): rect(265,20,150,80), slots x=285+i*22, y=50, w=22, h=20, status y=88
  // Switch 2 (b2): rect(475,165,150,80), slots x=495+i*22, y=195, w=22, h=20, status y=233
  // Switch 3 (b3): rect(265,310,150,80), slots x=285+i*22, y=340, w=22, h=20, status y=378
  // Switch 4 (b4): rect(55,165,150,80), slots x=75+i*22, y=195, w=22, h=20, status y=233
  const switches = [
    { box: [265, 20, 150, 80], sx: 285, sy: 50, cx: 340, cy: 60, statusY: 88 },
    { box: [475, 165, 150, 80], sx: 495, sy: 195, cx: 550, cy: 205, statusY: 233 },
    { box: [265, 310, 150, 80], sx: 285, sy: 340, cx: 340, cy: 350, statusY: 378 },
    { box: [55, 165, 150, 80], sx: 75, sy: 195, cx: 130, cy: 205, statusY: 233 }
  ];
  const queues = [Array.from({ length: 4 }, (_, q) => Array.from({ length: 4 }, (_, i) => 'ABCD'[q] + i))];
  for (let i = 1; i < 8; i++) {
    const q = queues.at(-1).map(a => [...a]);
    if (i === 3) q[0].shift();
    if (i >= 4) {
      const sender = [3, 2, 1, 0][i - 4], receiver = (sender + 1) % 4;
      q[receiver].push(q[sender].shift());
    }
    queues.push(q);
  }
  const cwPaths = [
    [[415, 60], [530, 80], [550, 165]],
    [[550, 245], [530, 330], [415, 350]],
    [[265, 350], [150, 330], [130, 245]],
    [[130, 165], [150, 80], [265, 60]]
  ];
  const pausePaths = [
    [[265, 80], [190, 165]],
    [[490, 165], [415, 80]],
    [[415, 330], [490, 245]],
    [[190, 245], [265, 330]]
  ];

  const status = document.createElement('p');
  status.className = 'v2c-status';
  status.setAttribute('aria-live', 'polite');
  const note = document.createElement('p');
  note.className = 'v2c-reading';
  note.textContent = 'Queue contents and the free slot are overlaid directly on the verified 4-switch diagram. Clockwise arrows represent packet forwarding; counterclockwise red dashed arrows represent PFC PAUSE backpressure.';
  let mounted = false;

  const steps = [
    { label: 'All buffers full', description: 'Each of the 4 switch queues (b1–b4) holds 4 packets (16 packets total: A0–A3 in b1, B0–B3 in b2, C0–C3 in b3, D0–D3 in b4). The packets fill all 16 slots, so the ring has 0 free slots. Every head packet needs 1 free slot in the next queue clockwise.' },
    { label: 'PAUSE travels upstream', description: 'Each switch has already crossed its pause threshold. Its dashed red PFC PAUSE frame travels counterclockwise (b1 pauses b4, b2 pauses b1, b3 pauses b2, and b4 pauses b3) while solid forwarding dependencies still point clockwise.' },
    { label: 'Deadlock', description: 'Each head packet needs a slot in the next clockwise queue. All four queues are full, and each has paused its upstream neighbor. No sender can free a slot by forwarding its head packet.' },
    { label: 'Watchdog drops A0', description: 'A hardware watchdog timer expires and drops 1 packet (head packet A0) from Switch 1 (b1), reducing queued packets from 16 to 15. The green slot in b1 clears its PAUSE toward b4 under the illustrated resume threshold. The other three PAUSE arrows remain active.' },
    { label: 'Queue 4 forwards D0', description: 'With PAUSE cleared on link b4 → b1, Switch 4 (b4) forwards head packet D0 clockwise into the free slot in b1. Now b1 is full again (A1, A2, A3, D0) and the 1 free slot shifts counterclockwise to b4.' },
    { label: 'Queue 3 forwards C0', description: 'The green free slot in b4 clears PAUSE toward upstream Switch 3 (b3), which forwards head packet C0 clockwise into b4. All 15 surviving packets remain in the ring as the 1 free slot moves counterclockwise to b3.' },
    { label: 'Queue 2 forwards B0', description: 'Using the slot that b3 freed in the previous step, Switch 2 (b2) resumes and forwards head packet B0 clockwise into b3. The free slot steps counterclockwise into b2, clearing backpressure toward Switch 1 (b1).' },
    { label: 'Queue 1 forwards A1', description: 'Switch 1 (b1) forwards its next packet A1 clockwise into b2, returning the 1 free slot to b1. Four packets have each advanced one hop clockwise, and the free slot has made one full counterclockwise circuit back to b1. Dropped packet A0 must still be recovered by end-to-end RDMA transport retransmission.' }
  ];

  // The source draws PAUSE from switch 2, 3, 4, then 1 toward each predecessor.
  const pauseArrows = [...art.querySelectorAll('path[stroke="#dc2626"][marker-end]')];
  const pauseLabels = [...art.querySelectorAll('text')].filter(label => label.textContent.trim() === 'PAUSE');

  const controller = window.MLSysOriginalPlayer.create({
    root,
    outer: context.outer,
    layout: 'compact',
    title: 'What must change before a deadlocked queue can forward?',
    intro: 'Trace how 4 full switch queues (16 packets total) lock in a cyclic PFC pause deadlock until a watchdog drops 1 packet to open a free slot.',
    scope: 'A 4-switch cyclic buffer dependency ring (Switch 1 (b1) through Switch 4 (b4)) with 4 packet slots per queue (16 packets initially: A0–A3, B0–B3, C0–C3, D0–D3). In this example all four queues are already full. The trace assumes that freeing one slot crosses the resume threshold and that PAUSE and resume take effect immediately. An operating fabric triggers PAUSE before overflow, reserves headroom for in-flight traffic, and resumes at its configured threshold.',
    steps,
    render(index, { stage, details }) {
      if (!mounted) {
        stage.classList.add('v2c-stage');
        stage.tabIndex = 0;
        stage.setAttribute('aria-label', 'Mechanism diagram. Use Expand for a closer view.');
        stage.append(art);
        details.append(status, note);
        mounted = true;
      }
      overlay.replaceChildren();
      moving.replaceChildren();
      root.dataset.modelState = String(index);
      const q = queues[index];
      const freeIdx = q.findIndex(a => a.length < 4);
      root.dataset.queues = JSON.stringify(q);
      root.dataset.dropped = index >= 3 ? 'A0' : '';
      root.dataset.packetCount = String(q.reduce((n, a) => n + a.length, 0));
      root.dataset.deadlocked = String(index <= 2);

      pauseArrows.forEach((arrow, i) => {
        const sender = (i + 1) % switches.length;
        const opacity = index === 0 || sender === freeIdx ? '0.12' : '1';
        arrow.style.opacity = opacity;
        pauseLabels[i].style.opacity = opacity;
      });

      switches.forEach((sw, s) => {
        const full = q[s].length === 4;
        if (!full) {
          overlay.append(el('rect', { x: sw.box[0] - 2, y: sw.box[1] - 2, width: sw.box[2] + 4, height: sw.box[3] + 4, rx: 4, fill: 'none', stroke: '#16a34a', 'stroke-width': 2.5 }));
        } else if (index === 2) {
          overlay.append(el('rect', { x: sw.box[0] - 2, y: sw.box[1] - 2, width: sw.box[2] + 4, height: sw.box[3] + 4, rx: 4, fill: 'none', stroke: '#dc2626', 'stroke-width': 2.2 }));
        }
        for (let slot = 0; slot < 4; slot++) {
          const label = q[s][slot] || 'free';
          const isFree = label === 'free';
          overlay.append(
            el('rect', { x: sw.sx + slot * 22, y: sw.sy, width: 22, height: 20, fill: isFree ? '#dcfce7' : '#fee2e2', stroke: isFree ? '#16a34a' : '#dc2626', 'stroke-width': isFree ? 1.6 : 1.1 }),
            el('text', { x: sw.sx + slot * 22 + 11, y: sw.sy + 13.5, 'text-anchor': 'middle', 'font-size': isFree ? 8.2 : 9, 'font-weight': 700, 'font-family': 'sans-serif', fill: isFree ? '#14532d' : '#7f1d1d', 'data-packet': label }, label)
          );
        }
        overlay.append(
          el('rect', { x: sw.cx - 64, y: sw.statusY - 12, width: 128, height: 16, rx: 2, fill: full ? '#fef3c7' : '#dcfce7' }),
          el('text', { x: sw.cx, y: sw.statusY - 1, 'text-anchor': 'middle', 'font-size': 10, 'font-weight': 700, 'font-family': 'sans-serif', fill: full ? '#991b1b' : '#14532d' }, !full ? '1 free slot · open' : index === 0 ? 'queue full' : 'queue full · PAUSE')
        );
      });

      // Center state badge cleanly over the center word 'deadlock' (340, 210)
      const cTitle = index === 0 ? '16 / 16 slots occupied'
        : index === 1 ? '4 PAUSE frames upstream'
        : index === 2 ? 'Cyclic PFC deadlock'
        : index === 3 ? 'Watchdog dropped A0'
        : `Forwarding resumed (15 pkts)`;
      const cSub = index <= 2 ? '0 free slots in ring' : `Free slot now at Switch ${freeIdx + 1} (b${freeIdx + 1})`;
      const cBad = index <= 2;
      overlay.append(
        el('rect', { x: 248, y: 187, width: 184, height: 36, rx: 6, fill: cBad ? '#fff1f2' : '#f0fdf4', stroke: cBad ? '#dc2626' : '#16a34a', 'stroke-width': 2 }),
        el('text', { x: 340, y: 201, 'text-anchor': 'middle', 'font-size': 11.5, 'font-weight': 700, 'font-family': 'sans-serif', fill: cBad ? '#991b1b' : '#14532d' }, cTitle),
        el('text', { x: 340, y: 216, 'text-anchor': 'middle', 'font-size': 10.5, 'font-family': 'sans-serif', fill: '#334155' }, cSub)
      );

      status.textContent = index <= 2
        ? 'Clockwise: packets wait for the next queue. Counterclockwise: PAUSE blocks the previous sender. All 16 packets remain queued.'
        : `A0 dropped by watchdog. ${q.reduce((n, a) => n + a.length, 0)} packets remain queued; free slot is in Switch ${freeIdx + 1} (b${freeIdx + 1}).`;
    },
    transition({ from, to, onFrame }) {
      if (to !== from + 1) return;
      const motions = to === 1
        ? pausePaths.map(path => ({ label: 'PAUSE', fill: '#fee2e2', stroke: '#dc2626', path }))
        : to === 3
        ? [{ label: 'A0 × drop', fill: '#fee2e2', stroke: '#dc2626', path: [[296, 60], [296, 132]] }]
        : to >= 4
        ? [{ label: ['D0', 'C0', 'B0', 'A1'][to - 4], fill: '#dcfce7', stroke: '#16a34a', path: cwPaths[[3, 2, 1, 0][to - 4]] }]
        : [];
      status.textContent = 'Transition in progress; destination state is pending. ' + status.textContent;
      const packets = motions.map(m => {
        const g = chip(0, 0, m.label, m.fill, m.stroke, '#14294e', { 'data-motion-object': 'true' });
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
        });
      });
    }
  });
  return controller;
};
})();
