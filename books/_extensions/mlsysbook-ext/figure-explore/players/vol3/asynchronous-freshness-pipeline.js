(() => {
  'use strict';
  const name = 'original-v3-vol3-asynchronous-freshness-pipeline';
  const title = 'Can a fresh record still leave its group waiting?';
  const records = {
    A: {behavior: 0, completion: 1, verdict: 'unavailable'},
    B: {behavior: 1, completion: 3, verdict: 'fail'},
    C: {behavior: 0, completion: 4, verdict: 'pass'}
  };
  const maxLag = 2;
  const lag = id => records[id].completion - records[id].behavior;
  const version = offset => offset === 0 ? 'ver' : `ver + ${offset}`;
  const steps = [
    ['Pin behavior checkpoints', 'Panel (a) shows the synchronous reference. In panel (b), A and C start from behavior version ver and B starts from ver + 1. Each record retains that version when the rollout releases its slot.'],
    ['Release A’s slot', 'Each dark tick in panel (b) marks a trainer update during collection. The tick count gives the lag at rollout completion. A’s slot can serve another request while verification proceeds on the compact record.'],
    ['Record A’s unavailable reward', 'In this example, A’s verifier returns no usable verdict. The record keeps its group ID and its unavailable status. No numeric reward can be assigned.'],
    ['Record B’s resolved failure', 'B finishes with a verified task failure. This is a resolved reward under the task’s scoring rule. Panel (b) shows the full rollout timelines. At B’s finish, C is still running. Its verifier result reaches panel (c) later.'],
    ['Check A and B for freshness', 'A and B each meet the lag bound at rollout completion and enter assembly under their group IDs. A’s planned group must wait because A’s reward is unavailable. B alone cannot establish that its planned group is complete.'],
    ['Release C’s slot', 'C finishes at trainer version ver + 4. The verifier reports a pass in this example. The record still carries ver from sampling.'],
    ['Exclude stale C', "C already exceeds the lag bound at rollout completion. The collector records the reason for exclusion and the inference and sandbox capacity spent. A planned group that includes C cannot supply this update, even if its other records are fresh. Further trainer updates can increase a record's lag while it waits for a verdict or for the rest of its group."]
  ].map(([label, description]) => ({label, description}));
  const results = [
    'A, B, and C occupy rollout slots. Their behavior versions are fixed at sampling.',
    'A is in verification. Its rollout slot is free.',
    'A’s reward is unavailable. Keep its accounting record.',
    'B has a resolved failure. A still has no usable reward.',
    `At completion, A had lag ${lag('A')} and B had lag ${lag('B')}. Both reach group assembly. A’s unavailable reward blocks its group’s update.`,
    'C has a resolved pass. Its behavior version still needs to be checked.',
    `C finished with lag ${lag('C')}, above the limit of ${maxLag}. At training admission, the trainer checks that every planned member still meets the lag bound and has a resolved reward. No group update is shown.`
  ];
  const colors = {
    pending: ['#fef3c7', '#d97706'], fresh: ['#dcfce7', '#16a34a'], stale: ['#fee2e2', '#dc2626']
  };

  window.MLSysFigureLessons = window.MLSysFigureLessons || {};
  window.MLSysFigureLessons[name] = async (root, context) => {
    if (!context.verifiedArtwork || !window.MLSysOriginalPlayer) throw Error('Verified artwork and original player required');
    const svg = context.verifiedArtwork.cloneNode(true);
    svg.classList.add('v3b-original-art');
    svg.setAttribute('role', 'img');
    svg.setAttribute('aria-label', title + ' Original diagram with live record states.');
    const timelineHeading = svg.querySelector('text[x="20"][y="230"]');
    if (!timelineHeading) throw Error('Missing original asynchronous timeline heading');
    timelineHeading.textContent = '(b) Asynchronous collection · lag at rollout completion';
    const originalCount = svg.children.length;
    const svgNode = (type, attrs, content) => {
      const node = document.createElementNS('http://www.w3.org/2000/svg', type);
      for (const [key, value] of Object.entries(attrs)) node.setAttribute(key, value);
      if (content !== undefined) node.textContent = content;
      return node;
    };
    // The production loader prefixes original IDs before passing the verified SVG.
    const stages = {};
    for (const id of ['record-verification', 'record-lag-check', 'group-assembly', 'trainer-group-check', 'record-exclusion']) {
      stages[id] = svg.querySelector(`[id="${id}"], [id$="-${id}"]`);
      if (!stages[id]) throw Error('Missing original stage ' + id);
    }
    // Leave room inside the exclusion box for the record and the trainer version at completion.
    stages['record-exclusion'].setAttribute('height', 39);
    const exclusionLabel = stages['record-exclusion'].nextElementSibling;
    exclusionLabel.setAttribute('y', Number(exclusionLabel.getAttribute('y')) - 2);
    svg.setAttribute('viewBox', '0 0 680 596');
    const bgRect = svg.querySelector('rect[fill="#ffffff"], rect[fill="#fff"]');
    if (bgRect) bgRect.setAttribute('height', '596');
    const decisions = [297, 329, 361].map(y => {
      const label = svg.querySelector(`text[x="528"][y="${y}"]`);
      if (!label) throw Error('Missing original version decision at ' + y);
      return label;
    });
    const overlay = svgNode('g', {'data-live-overlay': 'true'});
    svg.append(overlay);
    const canvas = document.createElement('div');
    canvas.className = 'v3b-canvas';
    canvas.tabIndex = 0;
    canvas.setAttribute('aria-label', 'Freshness pipeline. Swipe to inspect the diagram or use Expand.');
    canvas.append(svg);
    root.classList.add('v3b-mechanism');
    const readout = document.createElement('p');
    readout.className = 'v3b-readout';

    // Place record tags beside their owners, leaving the printed stage labels visible.
    function tag(id, stage, dx, dy, label, kind, width) {
      const bounds = stages[stage].getBBox();
      return {id, x: bounds.x + bounds.width / 2 + dx, y: bounds.y + bounds.height + dy, label, kind, width};
    }
    function positions(i) {
      const items = [];
      if (i >= 4) {
        items.push(tag('A', 'group-assembly', 28, 20, `A · finish lag ${lag('A')} · ${records.A.verdict}`, 'pending', 168));
        items.push(tag('B', 'group-assembly', 28, 40, `B · finish lag ${lag('B')} · ${records.B.verdict}`, 'fresh', 126));
      } else {
        if (i >= 1) items.push(tag('A', 'record-verification', 0, 11, i === 1 ? 'A · verifying' : 'A · unavailable', 'pending', 94));
        if (i >= 3) items.push(tag('B', 'record-verification', 0, 31, 'B · resolved fail', 'pending', 94));
      }
      if (i >= 5) {
        items.push(i === 5
          ? tag('C', 'record-verification', 0, 11, 'C · resolved pass', 'fresh', 98)
          : tag('C', 'record-exclusion', 0, -11, `C · lag ${lag('C')} at ${version(records.C.completion)}`, 'stale', 118));
      }
      return items;
    }
    function draw(item) {
      const [fill, stroke] = colors[item.kind];
      const group = svgNode('g', {'data-object': item.id, transform: `translate(${item.x} ${item.y})`});
      group.append(svgNode('rect', {x: -item.width / 2, y: -8, width: item.width, height: 16, rx: 2, fill, stroke}),
        svgNode('text', {y: 4, 'text-anchor': 'middle', class: 'v3b-label'}, item.label));
      overlay.append(group);
      return group;
    }
    function follow(x, y) {
      const bounds = svg.viewBox.baseVal;
      const scale = svg.getBoundingClientRect().width / bounds.width;
      canvas.scrollLeft = Math.max(0, (x - bounds.x) * scale - canvas.clientWidth / 2);
      canvas.scrollTop = Math.max(0, (y - bounds.y) * scale - canvas.clientHeight / 2);
    }
    function render(i, {stage, details}) {
      if (!canvas.isConnected) { stage.append(canvas); details.append(readout); }
      decisions.forEach((node, j) => { node.style.opacity = i >= [4, 4, 6][j] ? '1' : '0'; });
      for (const node of Object.values(stages)) node.removeAttribute('data-mlsys-focus');
      const focusStage = ['record-verification', 'record-verification', 'record-verification', 'record-verification',
        'trainer-group-check', 'record-verification', 'record-exclusion'][i];
      const focus = i === 0 ? svg.querySelector('rect[x="101.3"][y="284"]') : stages[focusStage];
      svg.querySelector('[data-mlsys-focus]')?.removeAttribute('data-mlsys-focus');
      focus.setAttribute('data-mlsys-focus', '');
      for (const [key, node] of Object.entries(stages)) {
        const freshnessCheck = i === 4 && (key === 'record-lag-check' || key === 'group-assembly');
        if (freshnessCheck) node.setAttribute('data-mlsys-focus', '');
        node.style.strokeWidth = (i > 0 && key === focusStage) || freshnessCheck ? '3' : '';
      }
      overlay.replaceChildren();
      const items = positions(i);
      items.forEach(draw);
      const box = focus.getBBox();
      follow(box.x + box.width / 2, box.y + box.height / 2);
      readout.textContent = results[i];
      const checked = i < 4 ? [] : i < 6 ? ['A', 'B'] : ['A', 'B', 'C'];
      const boxes = checked.map(id => ({id, label: `${id} behavior ${version(records[id].behavior)} | completion ${version(records[id].completion)} | lag ${lag(id)}${lag(id) > maxLag ? ' > ' + maxLag : ''}`, verdict: records[id].verdict}));
      root.dataset.facts = JSON.stringify({boxes, checked, groupUpdated: false, result: results[i]});
      root.dataset.mechanismState = String(i);
      root.dataset.originalViewBox = svg.getAttribute('viewBox');
      root.dataset.originalChildCount = String(originalCount);
      root.dataset.objects = JSON.stringify(items.map(item => item.id));
      root.dataset.invariant = 'A group update requires resolved rewards and eligible lag for every planned member.';
    }
    function transition({from, to, onFrame}) {
      if (to !== from + 1) return;
      const before = new Map(positions(from).map(item => [item.id, item]));
      const motions = positions(to).map(target => {
        const start = before.get(target.id);
        const node = overlay.querySelector(`[data-object="${target.id}"]`) || draw(target);
        node.dataset.motionObject = 'true';
        if (!start) node.setAttribute('opacity', '0');
        return {start, target, node};
      });
      onFrame(progress => {
        root.dataset.animationProgress = String(progress);
        for (const {start, target, node} of motions) {
          if (!start) { node.setAttribute('opacity', String(progress)); continue; }
          const x = start.x + (target.x - start.x) * progress;
          const y = start.y + (target.y - start.y) * progress;
          node.setAttribute('transform', `translate(${x} ${y})`);
        }
      });
    }
    return window.MLSysOriginalPlayer.create({root, outer: context.outer, title,
      intro: 'Follow A, B, and C from rollout slots to the record lag check.',
      scope: 'The lag values on the tags match the tick counts in panel (b) at rollout completion. Lag can increase before training admission. The verdicts are illustrative. The trainer applies the complete-group rule in panel (c).',
      layout: 'compact', steps, render, transition});
  };
})();
