/* Scoped stateful extension of the inspected original artwork across both sequential (a) and pipelined (b) timelines. */
(() => {
'use strict';
const L = {
  title: 'How do batches overlap without violating dependencies?',
  intro: 'Compare sequential and pipelined data loading to see how overlapping storage reads, CPU preparation, and GPU training keeps three batches in flight without idle stalls.',
  scope: 'Two shared-axis timelines from the chapter diagram: (a) sequential loading completing 2 batches with repeated GPU idle stalls, and (b) pipelined loading with prefetch completing 4 batches (B1–B4) in roughly the same wall-clock span. Every batch obeys the strict Read → Prep → Train dependency order across the 3 hardware lanes (Storage, CPU, GPU).',
  lanes: ['Storage reads', 'CPU preparation', 'GPU training', 'Completed batches'],
  steps: [
    {
      label: 'Start reading',
      description: 'In both panel (a) and panel (b), batch 1 begins in the green Storage lane (Read 1). The GPU stays idle, shown by the red dashed block, until batch 1 (B1) has been read and then prepared on the CPU.'
    },
    {
      label: 'Prepare batch 1',
      description: 'Read 1 completes (✓) and hands B1 to the CPU lane for Prep 1 while the GPU remains in its initial idle window. Unlike sequential panel (a), pipelined panel (b) immediately starts prefetching Read 2 on Storage in parallel with Prep 1.'
    },
    {
      label: 'Overlap three stages',
      description: 'Batch 2 was prepared while the GPU trained on batch 1, so Train 2 follows Train 1 without a gap. In the shaded column of panel (b), batch 1 is already trained and three batches are in flight: the GPU runs Train 2, the CPU runs Prep 3, and storage runs Read 4. Meanwhile sequential panel (a) enters its second red GPU idle stall waiting on Read 2.'
    },
    {
      label: 'Drain prepared work',
      description: 'In panel (b), all 4 storage reads (Read 1–Read 4 ✓) and 3 CPU preps (Prep 1–Prep 3 ✓) are complete: the GPU trains B3 while the CPU prepares B4, avoiding the second GPU idle stall that still blocks sequential panel (a) during Prep 2.'
    },
    {
      label: 'Finish the pipeline',
      description: 'Pipelined Train 4 finishes just after the gray dashed line, which marks the end of sequential Train 2. The GPU has trained four batches in roughly the time sequential loading needed for two. Overlap hides storage latency only when delivery keeps pace with GPU computation and enough prepared batches sit in host memory to absorb variation in delivery time.'
    }
  ],
  guard: 'Both panels use the same illustrative time scale. A check mark appears when the cursor reaches the end of a stage.'
};
window.MLSysFigureLessons = window.MLSysFigureLessons || {};
window.MLSysFigureLessons['original-v2-data-pipeline-vol2'] = async (root, context) => {
  if (!context.verifiedArtwork || !window.MLSysOriginalPlayer) throw Error('Verified artwork/shared player required');
  root.classList.add('original-v2-data-pipeline-vol2');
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
  const source = make('div', 'v2b-source');
  source.tabIndex = 0;
  source.setAttribute('aria-label', 'Original diagram with changing values; scroll to inspect on small screens');
  source.append(art);
  const overlay = document.createElementNS(NS, 'g');
  const focusGuard = document.createElementNS(NS, 'rect');
  Object.entries({ x: 36, y: 36, width: 608, height: 380, fill: 'none', stroke: 'none', 'data-mlsys-focus': '' }).forEach(([k, v]) => focusGuard.setAttribute(k, v));
  art.append(overlay, focusGuard);
  let mounted = false;

  // Each labeled bar supplies the interval for its highlight, check mark, and lane readout.
  const bars = [...art.querySelectorAll('text')].flatMap(text => {
    const label = text.textContent.trim();
    const match = /^(Read|Prep|Train) ([1-4])$/.exec(label);
    if (!match && label !== 'GPU idle') return [];
    const box = text.previousElementSibling;
    if (box?.localName !== 'rect') throw Error('Data pipeline stage bar is missing: ' + label);
    const x = Number(box.getAttribute('x')), y = Number(box.getAttribute('y'));
    const width = Number(box.getAttribute('width')), height = Number(box.getAttribute('height'));
    const panel = y > 280 ? 'Pipelined' : 'Sequential';
    const color = !match ? '#dc2626' : panel === 'Pipelined' ? '#d97706' : '#0284c7';
    const highlight = document.createElementNS(NS, 'rect');
    for (const [key, value] of Object.entries({
      x: x - 2, y: y - 2, width: width + 4, height: height + 4, rx: 4,
      fill: 'none', stroke: color, 'stroke-width': 2.5, 'stroke-dasharray': match ? 'none' : '4 2'
    })) highlight.setAttribute(key, value);
    overlay.append(highlight);
    return [{text, box, label, panel, stage: match?.[1] || 'Idle', start: x, end: x + width, highlight}];
  });
  function midpoint(panel, label) {
    const bar = bars.find(bar => bar.panel === panel && bar.label === label);
    return (bar.start + bar.end) / 2;
  }
  const cursorXs = [
    midpoint('Sequential', 'Read 1'), midpoint('Sequential', 'Prep 1'),
    midpoint('Pipelined', 'Prep 3'), midpoint('Pipelined', 'Train 3'),
    Math.max(...bars.map(bar => bar.end))
  ];
  // The cursor spans the operation lanes in each panel and skips the axis labels between them.
  const cursors = [[34, 158], [282, 406]].map(([top, bottom]) => {
    const line = document.createElementNS(NS, 'path');
    for (const [key, value] of Object.entries({
      fill: 'none', stroke: '#0284c7', 'stroke-width': 1.8, 'stroke-dasharray': '4 3',
      'data-motion-object': 'true'
    })) line.setAttribute(key, value);
    overlay.append(line);
    const labels = bars.map(({text}) => ({
      x: Number(text.getAttribute('x')), y: Number(text.getAttribute('y'))
    })).filter(({y}) => y > top && y < bottom).sort((a, b) => a.y - b.y);
    return {line, top, bottom, labels};
  });
  const cards = ['available', 'queue', 'compute', 'available'].map((kind, index) => {
    const card = make('div', 'v2b-card v2b-' + kind);
    lanes[index].append(card);
    return card;
  });

  function paintAt(x) {
    for (const {line, top, bottom, labels} of cursors) {
      let path = `M${x} ${top}`;
      for (const label of labels) {
        // Leave the centered 10-unit label clear as the cursor passes through its bar.
        if (Math.abs(x - label.x) <= 24) path += ` V${label.y - 11} M${x} ${label.y + 4}`;
      }
      line.setAttribute('d', path + ` V${bottom}`);
    }
    const active = [], finished = [];
    for (const bar of bars) {
      const done = x >= bar.end, running = x >= bar.start && !done;
      if (running) active.push(bar);
      if (done && bar.stage === 'Train') finished.push(bar);
      const state = done ? 'done' : running ? 'running' : 'pending';
      if (bar.state === state) continue;
      bar.state = state;
      bar.text.textContent = bar.label + (done && bar.stage !== 'Idle' ? ' ✓' : '');
      bar.text.dataset.complete = String(done);
      bar.text.dataset.running = String(running);
      bar.text.setAttribute('font-size', '10');
      bar.box.style.opacity = bar.text.style.opacity = done || running ? '1' : '.35';
      bar.highlight.setAttribute('visibility', running ? 'visible' : 'hidden');
    }
    for (const [lane, stage] of ['Read', 'Prep', 'Train', 'Completed'].entries()) {
      const summary = ['Sequential', 'Pipelined'].map(panel => {
        if (stage === 'Completed') {
          const count = finished.filter(bar => bar.panel === panel).length;
          return panel + ' · ' + count + (count === 1 ? ' batch' : ' batches');
        }
        const current = active.find(bar => bar.panel === panel &&
          (bar.stage === stage || (stage === 'Train' && bar.stage === 'Idle')));
        return panel + ' · ' + (current?.label || 'Idle');
      }).join('\n');
      if (cards[lane].textContent !== summary) cards[lane].textContent = summary;
    }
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
      root.dataset.state = art.dataset.liveState = String(index);
      root.dataset.animationProgress = '1';
      paintAt(cursorXs[index]);
      const scale = art.getBoundingClientRect().width / 680;
      // The final comparison starts at the left edge of Train 1 in the drawing.
      source.scrollLeft = index === L.steps.length - 1
        ? bars.find(bar => bar.label === 'Train 1').start * scale
        : Math.max(0, cursorXs[index] * scale - source.clientWidth / 2);
    },
    transition({ from, to, onFrame }) {
      if (to !== from + 1) return;
      root.dataset.pending = String(to);
      const x0 = cursorXs[from], x1 = cursorXs[to];
      onFrame(p => {
        root.dataset.animationProgress = String(p);
        const cx = x0 + (x1 - x0) * p;
        paintAt(cx);
        source.scrollLeft = Math.max(0, cx * art.getBoundingClientRect().width / 680 - source.clientWidth / 2);
      });
    }
  });
  return { pause: () => player.pause(), destroy: () => player.destroy() };
};
})();
