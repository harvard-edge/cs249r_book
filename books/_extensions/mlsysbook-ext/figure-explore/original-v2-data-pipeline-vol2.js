/* Scoped stateful extension of the inspected original artwork across both sequential (a) and pipelined (b) timelines. */
(() => {
'use strict';
const L = {
  title: 'How do batches overlap without violating dependencies?',
  intro: 'Pipelined loading overlaps storage reads, CPU preparation, and GPU training across successive batches. The shaded column shows three batches in flight.',
  scope: 'Two shared-axis timelines from the chapter diagram: (a) sequential loading completing 2 batches with repeated GPU idle stalls, and (b) pipelined loading with prefetch completing 4 batches (B1–B4) in roughly the same wall-clock span. Every batch obeys the strict Read → Prep → Train dependency order across the 3 hardware lanes (Storage, CPU, GPU).',
  lanes: ['Storage reads', 'CPU preparation', 'GPU training', 'Completed batches'],
  steps: [
    {
      label: 'Start reading',
      description: 'In both panel (a) and panel (b), batch 1 begins in the green Storage lane (Read 1). Because B1 has not been read or prepared on the CPU yet, the GPU sits in its 1 initial red dashed GPU idle block.'
    },
    {
      label: 'Prepare batch 1',
      description: 'Read 1 completes (✓) and hands B1 to the CPU lane for Prep 1 while the GPU remains in its initial idle window. Unlike sequential panel (a), pipelined panel (b) immediately starts prefetching Read 2 on Storage in parallel with Prep 1.'
    },
    {
      label: 'Overlap three stages',
      description: 'At the shaded 3 in flight column of panel (b), B1 is already trained (1 batch complete) while 3 different batches run concurrently across all 3 lanes: GPU runs Train 2 (B2), CPU runs Prep 3 (B3), and Storage runs Read 4 (B4). Meanwhile sequential panel (a) enters its second red GPU idle stall waiting on Read 2.'
    },
    {
      label: 'Drain prepared work',
      description: 'In panel (b), all 4 storage reads (Read 1–Read 4 ✓) and 3 CPU preps (Prep 1–Prep 3 ✓) are complete: the GPU trains B3 while the CPU prepares B4, avoiding the second GPU idle stall that still blocks sequential panel (a) during Prep 2.'
    },
    {
      label: 'Complete the finite pipeline',
      description: 'Pipelined Train 4 finishes just after the dashed line marking the end of sequential Train 2. The GPU has trained four batches in roughly the time sequential loading needed for two. Overlap hides storage latency only when delivery keeps pace with GPU computation and the prefetch buffer can absorb variation in delivery time.'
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
  Object.entries({ x: 24, y: 24, width: 632, height: 424, fill: 'none', stroke: 'none', 'data-mlsys-focus': '' }).forEach(([k, v]) => focusGuard.setAttribute(k, v));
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
    const line = document.createElementNS(NS, 'line');
    for (const [key, value] of Object.entries({
      y1: top, y2: bottom, stroke: '#0284c7', 'stroke-width': 1.8, 'stroke-dasharray': '4 3',
      'data-motion-object': 'true'
    })) line.setAttribute(key, value);
    overlay.append(line);
    return line;
  });
  const cards = ['available', 'queue', 'compute', 'available'].map((kind, index) => {
    const card = make('div', 'v2b-card v2b-' + kind);
    lanes[index].append(card);
    return card;
  });

  function paintAt(x) {
    for (const cursor of cursors) {
      cursor.setAttribute('x1', x);
      cursor.setAttribute('x2', x);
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
      source.scrollLeft = Math.max(0, cursorXs[index] * scale - source.clientWidth / 2);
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
