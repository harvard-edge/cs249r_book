/* Scoped stateful extension of the inspected original point-in-time vs naive join artwork. */
(() => {
'use strict';
const L = {
  title: 'Which clicks were available to the noon prediction?',
  intro: 'Compare a point-in-time join of 4 pre-noon clicks at 12:00 against a naive midnight join of 10 clicks at 24:00.',
  scope: 'Ten-click daily timeline from 00:00 to 24:00 (c1–c10). At 12:00 (noon), the training example has 4 logged clicks (c1–c4). The remaining 6 clicks (c5–c10) occur after noon and before the midnight batch job.',
  lanes: ['Available by noon', 'Arrives after noon', 'Noon training feature', 'Midnight batch feature'],
  steps: [
    {
      label: 'Historical boundary',
      description: 'At the 12:00 training example boundary, only the 4 solid green clicks logged between 00:00 and 12:00 (c1–c4) exist; the 6 dashed gray clicks between 12:00 and 24:00 (c5–c10) have not yet happened.',
      cards: [[0, 'c1 c2 c3 c4', 'available'], [1, 'c5 c6 c7 c8 c9 c10', 'future']]
    },
    {
      label: 'Point-in-time join',
      description: 'The green Point-in-time join filters by feature_timestamp <= 12:00, copying only the 4 pre-noon clicks (c1–c4) into the training example so total_clicks_today = 4 matches what online serving would see at 12:00.',
      cards: [[0, 'c1 c2 c3 c4', 'available'], [1, 'c5 c6 c7 c8 c9 c10', 'future'], [2, 'c1 c2 c3 c4 → total 4', 'available']]
    },
    {
      label: 'Midnight aggregation',
      description: 'At 24:00, the nightly batch job aggregates all 10 clicks across the full 00:00–24:00 day (4 clicks before noon, c1–c4, and 6 after noon, c5–c10) to write total_clicks_today = 10 for midnight.',
      cards: [[0, 'c1 c2 c3 c4', 'available'], [1, 'c5 c6 c7 c8 c9 c10', 'future'], [2, 'total_clicks_today = 4', 'available'], [3, 'c1…c10 → total 10', 'available']]
    },
    {
      label: 'Reject the future join',
      description: 'A red Naive join that attaches the 24:00 batch value (total_clicks_today = 10) to the 12:00 training example leaks 6 clicks recorded after noon (c5–c10), inflating the feature 2.5× (10 vs 4). Enforcing the 12:00 point-in-time boundary blocks this time-travel leakage.',
      cards: [[0, 'c1 c2 c3 c4', 'available'], [1, 'c5 c6 c7 c8 c9 c10', 'future'], [2, 'noon feature = 4 · midnight value 10 invalid for noon', 'warning'], [3, '10 valid at midnight only', 'available']]
    }
  ],
  guard: 'At 12:00: 4 available clicks (c1–c4), 6 future clicks (c5–c10). Naive midnight join inflates total_clicks_today from 4 to 10 (2.5×).'
};
window.MLSysFigureLessons = window.MLSysFigureLessons || {};
window.MLSysFigureLessons['original-v2-time-travel'] = async (root, context) => {
  if (!context.verifiedArtwork || !window.MLSysOriginalPlayer) throw Error('Verified artwork/shared player required');
  root.classList.add('original-v2-time-travel');
  const make = (tag, cls, text) => {
    const n = document.createElement(tag);
    n.className = cls;
    if (text != null) n.textContent = text;
    return n;
  };
  const board = make('div', 'v2b-board');
  const lanes = L.lanes.map((label, i) => {
    const lane = make('section', 'v2b-lane');
    lane.dataset.lane = i;
    lane.append(make('h5', '', label));
    const content = make('div', 'v2b-content');
    lane.append(content);
    board.append(lane);
    return content;
  });
  const invariant = make('p', 'v2b-invariant', L.guard);
  const art = context.verifiedArtwork.cloneNode(true);
  const NS = 'http://www.w3.org/2000/svg';

  // Expand canvas slightly and lengthen both join boxes so joined click tokens sit cleanly inside them
  art.setAttribute('viewBox', '0 0 680 322');
  const bg = art.querySelector('rect[width="680"][fill="#ffffff"], rect[width="100%"][fill="#ffffff"]');
  if (bg) bg.setAttribute('height', '322');
  else {
    const newBg = document.createElementNS(NS, 'rect');
    Object.entries({ x: 0, y: 0, width: 680, height: 322, fill: '#ffffff' }).forEach(([k, v]) => newBg.setAttribute(k, v));
    art.insertBefore(newBg, art.firstChild);
  }
  art.querySelectorAll('rect[x="80"][y="232"], rect[x="340"][y="232"]').forEach(r => r.setAttribute('height', '68'));

  const source = make('div', 'v2b-source');
  source.tabIndex = 0;
  source.setAttribute('aria-label', 'Original diagram with changing values; scroll to inspect on small screens');
  source.append(art);
  const overlay = document.createElementNS(NS, 'g');
  const focusGuard = document.createElementNS(NS, 'rect');
  Object.entries({ x: 24, y: 20, width: 632, height: 282, fill: 'none', stroke: 'none', 'data-mlsys-focus': '' }).forEach(([k, v]) => focusGuard.setAttribute(k, v));
  // The source boxes sit inside a translated group. Trace them in that frame.
  const timeline = art.querySelector('g[transform="translate(0,6)"]');
  if (!timeline) throw Error('Timeline geometry changed; review required');
  timeline.append(overlay);
  art.append(focusGuard);
  let mounted = false;

  // The rejection travels along the click row, below both feature values.
  const joinRow = 286;

  function liveArt(index) {
    overlay.replaceChildren();
    art.dataset.liveState = String(index);
    const circles = [...art.querySelectorAll('circle')];
    circles.forEach((c, i) => {
      c.dataset.event = 'c' + (i + 1);
      c.dataset.availableByNoon = String(i < 4);
    });
    art.querySelectorAll('rect[x="80"][y="232"],text[x="200"],path[d="M200,184 V230"]').forEach(n => { n.style.opacity = index >= 1 ? '1' : '.3'; });
    art.querySelectorAll('rect[x="340"][y="232"],text[x="460"],path[d="M456,220 V230"],text[x="456"]').forEach(n => { n.style.opacity = index >= 2 ? '1' : '.3'; });
    const labels = [...art.querySelectorAll('text')];
    labels.filter(t => t.textContent.includes('total_clicks_today') || t.dataset.featureValue).forEach(t => {
      const noon = +t.getAttribute('x') < 330;
      t.textContent = noon ? (index >= 1 ? 'total_clicks_today = 4' : 'join pending') : (index >= 2 ? 'total_clicks_today = 10' : 'midnight not read');
      t.dataset.featureValue = noon ? '4' : '10';
      t.dataset.validAtNoon = String(noon);
    });
    if (index >= 1) {
      circles.slice(0, 4).forEach((c, i) => {
        const copy = c.cloneNode(true);
        copy.setAttribute('r', '5');
        copy.setAttribute('cx', String(170 + i * 20));
        copy.setAttribute('cy', joinRow);
        copy.dataset.joinMember = 'noon';
        overlay.append(copy);
      });
    }
    if (index >= 2) {
      circles.forEach((c, i) => {
        const copy = c.cloneNode(true);
        copy.setAttribute('r', '5');
        copy.setAttribute('cx', String(370 + i * 20));
        copy.setAttribute('cy', joinRow);
        copy.dataset.joinMember = 'midnight';
        copy.dataset.invalidAdditionToNoon = String(i >= 4);
        if (index === 3 && i >= 4) {
          copy.setAttribute('fill', '#fecaca');
          copy.setAttribute('stroke', '#dc2626');
          copy.setAttribute('stroke-width', '2');
          copy.removeAttribute('stroke-dasharray');
        }
        overlay.append(copy);
      });
    }
    if (index === 3) {
      const frame = document.createElementNS(NS, 'rect');
      Object.entries({ x: 336, y: 229, width: 248, height: 74, rx: 4, fill: 'none', stroke: '#dc2626', 'stroke-width': 2.5, 'stroke-dasharray': '5,3' }).forEach(([k, v]) => frame.setAttribute(k, v));
      const banner = document.createElementNS(NS, 'rect');
      Object.entries({ x: 316, y: 202, width: 288, height: 22, rx: 3, fill: '#fee2e2', stroke: '#dc2626', 'stroke-width': 1.8 }).forEach(([k, v]) => banner.setAttribute(k, v));
      const msg = document.createElementNS(NS, 'text');
      Object.entries({ x: 460, y: 217, 'text-anchor': 'middle', 'font-size': 10.5, 'font-weight': 700, fill: '#991b1b' }).forEach(([k, v]) => msg.setAttribute(k, v));
      msg.textContent = '✕ Rejected: 6 future clicks leaked (10 ≠ 4)';
      overlay.append(frame, banner, msg);
    }
  }

  function endpoint(index) {
    board.querySelectorAll('.v2b-packet').forEach(n => n.remove());
    liveArt(index);
    root.dataset.state = String(index);
    lanes.forEach(l => l.replaceChildren());
    for (const [lane, text, kind] of L.steps[index].cards) {
      const card = make('div', 'v2b-card v2b-' + kind, text);
      card.dataset.motionObject = 'true';
      card.dataset.identity = text;
      lanes[lane].append(card);
    }
    board.style.opacity = '1';
    board.style.transform = 'none';
    root.dataset.animationProgress = '1';
  }

  const player = window.MLSysOriginalPlayer.create({
    root,
    outer: context.outer,
    layout: 'compact',
    title: L.title,
    intro: L.intro,
    scope: L.scope,
    steps: L.steps,
    render(index, { stage, details }) {
      if (!mounted) {
        stage.append(source);
        details.append(board, invariant);
        mounted = true;
      }
      endpoint(index);
      const scale = art.getBoundingClientRect().width / 680;
      source.scrollLeft = Math.max(0, [330, 200, 455, 330][index] * scale - source.clientWidth / 2);
    },
    transition({ from, to, onFrame }) {
      if (to !== from + 1) return;
      root.dataset.pending = String(to);
      if (to === 1 || to === 2) {
        overlay.replaceChildren();
        const eventSources = [...art.querySelectorAll('circle')].filter(c => c.dataset.event && !c.dataset.joinMember).slice(0, to === 1 ? 4 : 10);
        const moving = eventSources.map((c, i) => {
          const copy = c.cloneNode(true);
          copy.setAttribute('r', '5');
          copy.dataset.motionObject = 'true';
          copy.dataset.copyOf = c.dataset.event;
          overlay.append(copy);
          return { copy, x: +c.getAttribute('cx'), y: +c.getAttribute('cy'), dx: (to === 1 ? 170 : 370) + i * 20 };
        });
        onFrame(p => {
          root.dataset.animationProgress = String(p);
          let sumX = 0;
          for (const o of moving) {
            const y = o.y + (joinRow - o.y) * p;
            // Keep c4 left of the centered noon label until the dashed line resumes.
            const progressX = to === 2 && o.copy.dataset.copyOf === 'c4'
              ? Math.max(0, (y - 152) / (joinRow - 152)) : p;
            const x = o.x + (o.dx - o.x) * progressX;
            o.copy.setAttribute('cx', String(x));
            o.copy.setAttribute('cy', String(y));
            sumX += x;
          }
          const center = sumX / moving.length;
          source.scrollLeft = Math.max(0, center * art.getBoundingClientRect().width / 680 - source.clientWidth / 2);
        });
        return;
      }
      overlay.replaceChildren();
      const packet = document.createElementNS(NS, 'g');
      packet.dataset.motionObject = 'true';
      const rect = document.createElementNS(NS, 'rect');
      Object.entries({ x: -77, y: -10, width: 154, height: 20, rx: 3, fill: '#fee2e2', stroke: '#dc2626', 'stroke-width': 2 }).forEach(([k, v]) => rect.setAttribute(k, v));
      const label = document.createElementNS(NS, 'text');
      Object.entries({ x: 0, y: 4, 'text-anchor': 'middle', 'font-size': 10, 'font-weight': 700, fill: '#991b1b' }).forEach(([k, v]) => label.setAttribute(k, v));
      label.textContent = '10 rejected for noon';
      packet.append(rect, label);
      overlay.append(packet);
      onFrame(p => {
        root.dataset.animationProgress = String(p);
        const x = 460 * (1 - p) + 200 * p;
        packet.setAttribute('transform', `translate(${x},${joinRow})`);
        source.scrollLeft = Math.max(0, x * art.getBoundingClientRect().width / 680 - source.clientWidth / 2);
      });
    }
  });
  return { pause: () => player.pause(), destroy: () => player.destroy() };
};
})();
