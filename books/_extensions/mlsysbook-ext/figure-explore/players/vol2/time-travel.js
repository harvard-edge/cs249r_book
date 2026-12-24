/* Scoped stateful extension of the inspected original point-in-time vs naive join artwork. */
(() => {
'use strict';
const L = {
  title: 'Which clicks were available to the noon prediction?',
  intro: 'Compare two joins for the same 12:00 training example: a point-in-time join that counts 4 clicks and a naive join that reads the midnight total of 10.',
  scope: 'Ten-click daily timeline from 00:00 to 24:00. At 12:00 (noon), the training example has 4 logged clicks. The remaining 6 clicks occur after noon and before the midnight batch job.',
  lanes: ['Available by noon', 'Arrives after noon', 'Noon training feature', 'Midnight batch feature'],
  steps: [
    {
      label: 'Historical boundary',
      description: 'At the 12:00 training example boundary, only the 4 solid green clicks logged between 00:00 and 12:00 exist. The 6 dashed gray clicks between 12:00 and 24:00 have not yet happened.',
      cards: [[0, '4 clicks', 'available'], [1, '6 clicks', 'future']]
    },
    {
      label: 'Point-in-time join',
      description: 'The point-in-time join retrieves the latest feature value with feature_timestamp <= 12:00. That value counts only the 4 clicks logged by noon, so total_clicks_today = 4 matches what online serving would see at 12:00.',
      cards: [[0, '4 clicks', 'available'], [1, '6 clicks', 'future'], [2, 'total_clicks_today = 4', 'available']]
    },
    {
      label: 'Midnight aggregation',
      description: 'At 24:00, the nightly batch job aggregates all 10 clicks across the full 00:00–24:00 day (4 before noon and 6 after noon) to write total_clicks_today = 10 for midnight.',
      cards: [[0, '4 clicks', 'available'], [1, '6 clicks', 'future'], [2, 'total_clicks_today = 4', 'available'], [3, 'total_clicks_today = 10', 'available']]
    },
    {
      label: 'Reject the future join',
      description: 'The naive join attaches the 24:00 batch value (total_clicks_today = 10) to the 12:00 training example. It leaks 6 clicks recorded after noon and inflates the feature 2.5× (10 vs. 4), so offline evaluation can overestimate production quality. Enforcing the 12:00 boundary prevents this leakage.',
      cards: [[0, '4 clicks', 'available'], [1, '6 clicks', 'future'], [2, 'noon feature = 4 · midnight value 10 invalid for noon', 'warning'], [3, '10 valid at midnight only', 'available']]
    }
  ],
  guard: 'At 12:00: 4 available clicks, 6 future clicks. Naive midnight join inflates total_clicks_today from 4 to 10 (2.5×).'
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

  // Reserve space below the join boxes for the rejection banner in the translated timeline.
  art.setAttribute('viewBox', '0 0 680 362');
  const bg = art.querySelector('rect[width="680"][fill="#ffffff"], rect[width="100%"][fill="#ffffff"]');
  if (bg) bg.setAttribute('height', '362');
  else {
    const newBg = document.createElementNS(NS, 'rect');
    Object.entries({ x: 0, y: 0, width: 680, height: 362, fill: '#ffffff' }).forEach(([k, v]) => newBg.setAttribute(k, v));
    art.insertBefore(newBg, art.firstChild);
  }
  art.querySelectorAll('rect[x="80"][y="232"], rect[x="340"][y="232"]').forEach(r => r.setAttribute('height', '68'));

  const source = make('div', 'v2b-source');
  source.tabIndex = 0;
  source.setAttribute('aria-label', 'Original diagram with changing values');
  source.append(art);
  const overlay = document.createElementNS(NS, 'g');
  const focusGuard = document.createElementNS(NS, 'rect');
  Object.entries({ x: 24, y: 20, width: 632, height: 322, fill: 'none', stroke: 'none', 'data-mlsys-focus': '' }).forEach(([k, v]) => focusGuard.setAttribute(k, v));
  // The source boxes sit inside a translated group. Trace them in that frame.
  const timeline = art.querySelector('g[transform="translate(0,6)"]');
  if (!timeline) throw Error('Timeline geometry changed; review required');
  // Each join's bracket, arrow, box and text share the same activation step.
  const joins = [
    timeline.querySelectorAll('path[stroke="#16a34a"], rect[x="80"][y="232"], text[x="200"]'),
    timeline.querySelectorAll('path[stroke="#dc2626"], rect[x="340"][y="232"], text[x="460"], text[x="456"]')
  ];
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
    joins.forEach((nodes, i) => {
      nodes.forEach(node => node.classList.toggle('v2b-pending', index <= i));
    });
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
      // Leave the top edge open around the midnight arrowhead at x = 456.
      const frame = document.createElementNS(NS, 'path');
      frame.setAttribute('d', 'M464,229 H580 Q584,229 584,233 V299 Q584,303 580,303 H340 Q336,303 336,299 V233 Q336,229 340,229 H448');
      Object.entries({ fill: 'none', stroke: '#dc2626', 'stroke-width': 2.5, 'stroke-dasharray': '5,3' }).forEach(([k, v]) => frame.setAttribute(k, v));
      const banner = document.createElementNS(NS, 'rect');
      banner.classList.add('v2b-rejection');
      Object.entries({ x: 316, y: 312, width: 288, height: 22, rx: 3, fill: '#fee2e2', stroke: '#dc2626', 'stroke-width': 1.8 }).forEach(([k, v]) => banner.setAttribute(k, v));
      const msg = document.createElementNS(NS, 'text');
      Object.entries({ x: 460, y: 327, 'text-anchor': 'middle', 'font-size': 10.5, 'font-weight': 700, fill: '#991b1b' }).forEach(([k, v]) => msg.setAttribute(k, v));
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
          for (const o of moving) {
            const y = o.y + (joinRow - o.y) * p;
            // Keep c4 left of the centered noon label until the dashed line resumes.
            const progressX = to === 2 && o.copy.dataset.copyOf === 'c4'
              ? Math.max(0, (y - 152) / (joinRow - 152)) : p;
            const x = o.x + (o.dx - o.x) * progressX;
            o.copy.setAttribute('cx', String(x));
            o.copy.setAttribute('cy', String(y));
          }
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
      });
    }
  });
  return { pause: () => player.pause(), destroy: () => player.destroy() };
};
})();
