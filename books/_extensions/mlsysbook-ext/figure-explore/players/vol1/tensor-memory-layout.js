(() => {
  'use strict';
  window.MLSysFigureLessons = window.MLSysFigureLessons || {};
  window.MLSysFigureLessons['original-v1-tensor-memory-layout'] = async (root, { outer, verifiedArtwork }) => {
    if (!verifiedArtwork || !window.MLSysOriginalPlayer) {
      throw new Error('Verified original artwork and shared player required');
    }
    root.classList.add('original-v1-tensor-memory-layout');

    const NS = 'http://www.w3.org/2000/svg';
    const svgNode = (tag, attrs, txt) => {
      const n = document.createElementNS(NS, tag);
      if (attrs) Object.entries(attrs).forEach(([k, v]) => n.setAttribute(k, String(v)));
      if (txt != null) n.textContent = txt;
      return n;
    };
    const htmlNode = (tag, cls, txt) => {
      const n = document.createElement(tag);
      if (cls) n.className = cls;
      if (txt != null) n.textContent = txt;
      return n;
    };

    // Exact coordinates on verifiedArtwork (0 0 425.695 135.924)
    const logBox = (i, j) => [0.25 + j * 48.155, 15.47 + i * 33.99, 42.49, 28.33];
    const rowBox = k => [238.19 + k * 31.16, 15.19, 31.16, 22.66];
    const colBox = k => [238.19 + k * 31.16, 71.56, 31.16, 22.66];
    const center = b => [b[0] + b[2] / 2, b[1] + b[3] / 2];

    const steps = [
      {
        label: 'Two 1D layouts for one 2 × 3 tensor',
        description: 'The 2 × 3 logical tensor holds values 1–6. Row-major storage [1, 2, 3, 4, 5, 6] uses strides [3, 1], whereas column-major storage [1, 4, 2, 5, 3, 6] uses strides [1, 2].',
        mode: 'overview',
        evidence: { shape: [2, 3], rowStrides: [3, 1], colStrides: [1, 2] }
      },
      {
        label: 'Index (0, 1) → scalar 2',
        description: 'At (i, j) = (0, 1), row-major offset = 0×3 + 1×1 = 1, while column-major offset = 0×1 + 1×2 = 2. Different 1D addresses return the same logical element 2.',
        mode: 'point', i: 0, j: 1, val: 2, rOff: 1, cOff: 2,
        evidence: { i: 0, j: 1, rowOffset: 1, columnOffset: 2, value: 2 }
      },
      {
        label: 'Index (1, 0) → scalar 4',
        description: 'At (i, j) = (1, 0), row-major jumps one full 3-element row to offset 1×3 + 0×1 = 3, while column-major steps +1 to offset 1×1 + 0×2 = 1; both return 4.',
        mode: 'point', i: 1, j: 0, val: 4, rOff: 3, cOff: 1,
        evidence: { i: 1, j: 0, rowOffset: 3, columnOffset: 1, value: 4 }
      },
      {
        label: 'Index (1, 2) → scalar 6',
        description: 'At the corner (1, 2), row-major offset = 1×3 + 2×1 = 5 and column-major offset = 1×1 + 2×2 = 5; both layouts converge at the final slot holding 6.',
        mode: 'point', i: 1, j: 2, val: 6, rOff: 5, cOff: 5,
        evidence: { i: 1, j: 2, rowOffset: 5, columnOffset: 5, value: 6 }
      },
      {
        label: 'Sweep row 0: contiguous vs. stride-2',
        description: 'Scanning row 0 ((0,0) → (0,1) → (0,2)) walks contiguous offsets [0, 1, 2] (step +1) in row-major memory, but hops across offsets [0, 2, 4] (step +2) in column-major memory.',
        mode: 'rowSweep',
        evidence: { rowOffsets: [0, 1, 2], colOffsets: [0, 2, 4], rowStep: 1, colStep: 2 }
      },
      {
        label: 'Sweep column 1: stride-3 vs. contiguous',
        description: 'Scanning column 1 ((0,1) → (1,1)) jumps across offsets [1, 4] (step +3) in row-major memory, whereas column-major memory reads adjacent offsets [2, 3] (step +1).',
        mode: 'colSweep',
        evidence: { rowOffsets: [1, 4], colOffsets: [2, 3], rowStep: 3, colStep: 1 }
      },
      {
        label: 'Zero-copy transpose swaps strides [3, 1] → [1, 3]',
        description: 'Taking .T of the row-major tensor returns a view with shape (3, 2) and strides [1, 3] without copying a single element: transposed index (2, 1) resolves to 2×1 + 1×3 = offset 5 (value 6). Reading this view row by row, however, visits memory out of sequence; .contiguous() would copy the elements into sequential order.',
        mode: 'transpose',
        evidence: { shape: [3, 2], transposedStrides: [1, 3], copiedElements: 0 }
      }
    ];

    const svg = verifiedArtwork.cloneNode(true);
    svg.removeAttribute('width');
    svg.removeAttribute('height');
    svg.setAttribute('viewBox', '-16 -10 462 158');
    svg.setAttribute('role', 'img');
    svg.setAttribute('aria-label', '2 by 3 logical tensor mapped to row-major and column-major 1D memory layouts');
    svg.prepend(svgNode('rect', { x: -16, y: -10, width: 462, height: 158, fill: '#ffffff' }));

    const overlay = svgNode('g', { class: 'tml-overlay' });
    const dynamic = svgNode('g', {});
    const flights = svgNode('g', { 'aria-hidden': 'true' });
    const focusBox = svgNode('rect', { fill: 'none', stroke: 'none', 'pointer-events': 'none', 'data-mlsys-focus': '' });
    overlay.append(dynamic);
    svg.append(overlay);

    // On a phone the drawing is too wide to read. Show it through two windows:
    // the logical tensor above, the memory strips below.
    const phone = window.matchMedia('(max-width: 600px)');
    const composition = svgNode('g', { id: `${outer.id}-tensor-composition` });
    [...svg.children].filter(n => n.tagName.toLowerCase() !== 'defs').forEach(n => composition.append(n));
    const defs = svgNode('defs', {});
    defs.append(composition);
    const href = `#${composition.id}`;
    const single = svgNode('use', { href });
    const WINDOWS = [
      { x: 49, y: 0, from: [-6, -8, 172, 144] },
      { x: 0, y: 146, from: [168, -8, 270, 142] }
    ];
    const panels = WINDOWS.map(({ x, y, from }) => {
      const panel = svgNode('svg', { x, y, width: from[2], height: from[3], viewBox: from.join(' '), overflow: 'hidden' });
      panel.append(svgNode('use', { href }));
      return panel;
    });
    svg.append(defs, svgNode('rect', { x: -16, y: -10, width: 462, height: 300, fill: '#ffffff' }), single, ...panels, flights, focusBox);
    // Moving values cross between windows, so place them in the stacked layout's coordinates.
    const placed = ([px, py], w) => phone.matches ? [px - WINDOWS[w].from[0] + WINDOWS[w].x, py - WINDOWS[w].from[1] + WINDOWS[w].y] : [px, py];
    function frameDrawing() {
      single.style.display = phone.matches ? 'none' : '';
      panels.forEach(panel => { panel.style.display = phone.matches ? '' : 'none'; });
      svg.setAttribute('viewBox', phone.matches ? '0 0 270 288' : '-16 -10 462 158');
      if (phone.matches) Object.entries({ x: 4, y: 4, width: 262, height: 280 }).forEach(([k, v]) => focusBox.setAttribute(k, v));
    }

    const surface = htmlNode('div', 'v1-art-surface');
    surface.append(svg);
    const status = htmlNode('p', 'v1-status');
    const ledger = htmlNode('div', 'v1-ledger');
    const mkCard = (kind, title) => {
      const c = htmlNode('div', 'v1-card');
      c.dataset.kind = kind;
      const h = htmlNode('strong', '', title);
      const b = htmlNode('span', '');
      c.append(h, b);
      ledger.append(c);
      return { h, b };
    };
    const cards = {
      logical: mkCard('log', 'Logical View Metadata'),
      row: mkCard('row', 'Row-Major (Strides [3, 1])'),
      col: mkCard('col', 'Column-Major (Strides [1, 2])')
    };

    const drawRect = (b, stroke, fill = 'none', dash = '') => {
      const attrs = {
        x: (b[0] - 1.2).toFixed(2),
        y: (b[1] - 1.2).toFixed(2),
        width: (b[2] + 2.4).toFixed(2),
        height: (b[3] + 2.4).toFixed(2),
        rx: 2.5,
        fill,
        stroke,
        'stroke-width': 2.5
      };
      if (dash) attrs['stroke-dasharray'] = dash;
      return svgNode('rect', attrs);
    };

    function paintEndpoint(idx) {
      dynamic.replaceChildren();
      flights.replaceChildren();
      const s = steps[idx];

      if (s.mode === 'point') {
        const lb = logBox(s.i, s.j);
        const rb = rowBox(s.rOff);
        const cb = colBox(s.cOff);
        dynamic.append(
          drawRect(lb, '#006395', 'rgba(0,99,149,0.10)'),
          drawRect(rb, '#CB202D', 'rgba(203,32,45,0.10)'),
          drawRect(cb, '#008F45', 'rgba(0,143,69,0.10)')
        );
        const [lx, ly] = center(lb);
        const [rx] = center(rb);
        const [cx] = center(cb);
        const gapY = (logBox(0, 0)[1] + lb[3] + logBox(1, 0)[1]) / 2;
        // Bend in the open space between the tensor and the two memory strips.
        const connect = (start, exitY, laneY, targetX, targetY) =>
          `${start} H 144 C 172 ${exitY}, 178 ${laneY}, 206 ${laneY} H ${targetX} V ${targetY}`;
        let rowPath, colPath;
        if (s.i === 0) {
          // Pass below the tensor and column headings, which end at y=10.24 and 66.32.
          rowPath = connect(`M ${lx} ${lb[1]} V 12.5`, 12.5, 5, rx, rb[1]);
          colPath = connect(`M ${lx} ${lb[1] + lb[3]} V ${gapY}`, gapY, 68.6, cx, cb[1]);
        } else if (s.j === 0) {
          rowPath = connect(`M ${lx} ${lb[1]} V ${gapY}`, gapY, 11.8, rx, rb[1]);
          colPath = connect(`M ${lx} ${lb[1] + lb[3]} V 84`, 84, 60, cx, cb[1]);
        } else {
          rowPath = connect(`M ${lb[0] + lb[2]} ${ly - 4}`, ly - 4, -1.5, rx, rb[1]);
          colPath = connect(`M ${lb[0] + lb[2]} ${ly + 4}`, ly + 4, 53, cx, cb[1]);
        }
        // The connectors cross the gap between the phone's two windows; matching outlines carry the link there.
        if (!phone.matches) dynamic.append(
          svgNode('path', { d: rowPath, fill: 'none', stroke: '#CB202D', 'stroke-width': 1.8, 'stroke-dasharray': '4 2.5' }),
          svgNode('path', { d: colPath, fill: 'none', stroke: '#008F45', 'stroke-width': 1.8, 'stroke-dasharray': '4 2.5' })
        );
        focusBox.setAttribute('x', '2');
        focusBox.setAttribute('y', '4');
        focusBox.setAttribute('width', '422');
        focusBox.setAttribute('height', '100');
        status.textContent = `Index (${s.i}, ${s.j}) = ${s.val}: row-major offset ${s.rOff} vs. column-major offset ${s.cOff}.`;
        cards.logical.b.textContent = `shape (2, 3) · query (${s.i}, ${s.j}) = ${s.val}`;
        cards.row.b.textContent = `${s.i}×3 + ${s.j}×1 = offset ${s.rOff}`;
        cards.col.b.textContent = `${s.i}×1 + ${s.j}×2 = offset ${s.cOff}`;
      } else if (s.mode === 'rowSweep') {
        [0, 1, 2].forEach(j => dynamic.append(drawRect(logBox(0, j), '#006395')));
        [0, 1, 2].forEach(k => dynamic.append(drawRect(rowBox(k), '#008F45', 'rgba(0,143,69,0.12)')));
        [0, 2, 4].forEach(k => dynamic.append(drawRect(colBox(k), '#CB202D', 'rgba(203,32,45,0.10)', '3.5 2')));
        dynamic.append(
          svgNode('path', { d: 'M 254 52 H 316', fill: 'none', stroke: '#008F45', 'stroke-width': 2.2 }),
          svgNode('text', { x: 245, y: 54.5, 'text-anchor': 'end', 'font-family': 'system-ui, sans-serif', 'font-size': 7.5, 'font-weight': '700', fill: '#008F45' }, 'contiguous (+1)'),
          svgNode('path', { d: 'M 254 106.5 Q 285 117 316 106.5 Q 347 117 378 106.5', fill: 'none', stroke: '#CB202D', 'stroke-width': 2, 'stroke-dasharray': '3 2' }),
          svgNode('text', { x: 316, y: 122, 'text-anchor': 'middle', 'font-family': 'system-ui, sans-serif', 'font-size': 7.5, 'font-weight': '700', fill: '#CB202D' }, 'stride +2 jumps')
        );
        focusBox.setAttribute('x', '170');
        focusBox.setAttribute('y', '12');
        focusBox.setAttribute('width', '256');
        focusBox.setAttribute('height', '114');
        status.textContent = 'Row 0 traversal [1, 2, 3]: unit-stride contiguous in row-major ([0, 1, 2]), strided (+2) in column-major ([0, 2, 4]).';
        cards.logical.b.textContent = 'row 0 scan: (0,0) → (0,1) → (0,2)';
        cards.row.b.textContent = 'offsets [0, 1, 2] · contiguous, unit stride +1';
        cards.col.b.textContent = 'offsets [0, 2, 4] · stride +2 (skips 4, 5)';
      } else if (s.mode === 'colSweep') {
        [0, 1].forEach(i => dynamic.append(drawRect(logBox(i, 1), '#006395')));
        [1, 4].forEach(k => dynamic.append(drawRect(rowBox(k), '#CB202D', 'rgba(203,32,45,0.10)', '3.5 2')));
        [2, 3].forEach(k => dynamic.append(drawRect(colBox(k), '#008F45', 'rgba(0,143,69,0.12)')));
        dynamic.append(
          svgNode('path', { d: 'M 285 49.5 Q 331.5 61 378 49.5', fill: 'none', stroke: '#CB202D', 'stroke-width': 2, 'stroke-dasharray': '3 2' }),
          svgNode('text', { x: 276, y: 54.5, 'text-anchor': 'end', 'font-family': 'system-ui, sans-serif', 'font-size': 7.5, 'font-weight': '700', fill: '#CB202D' }, 'stride +3 jump'),
          svgNode('path', { d: 'M 316 106.5 H 347', fill: 'none', stroke: '#008F45', 'stroke-width': 2.2 }),
          svgNode('text', { x: 331.5, y: 117, 'text-anchor': 'middle', 'font-family': 'system-ui, sans-serif', 'font-size': 7.5, 'font-weight': '700', fill: '#008F45' }, 'contiguous (+1)')
        );
        focusBox.setAttribute('x', '170');
        focusBox.setAttribute('y', '12');
        focusBox.setAttribute('width', '256');
        focusBox.setAttribute('height', '114');
        status.textContent = 'Column 1 traversal [2, 5]: stride +3 jump in row-major ([1, 4]), unit-stride contiguous in column-major ([2, 3]).';
        cards.logical.b.textContent = 'col 1 scan: (0,1) → (1,1)';
        cards.row.b.textContent = 'offsets [1, 4] · stride +3 jump';
        cards.col.b.textContent = 'offsets [2, 3] · contiguous, unit stride +1';
      } else if (s.mode === 'transpose') {
        // Column-major storage plays no part here, so the transposed view takes its place.
        const purple = '#7E317B';
        const label = (x, y, text, anchor = 'start', size = 7.8) => svgNode('text', { x, y, 'text-anchor': anchor, 'dominant-baseline': 'middle', 'font-family': 'system-ui, sans-serif', 'font-size': size, 'font-weight': '700', fill: '#5b1f59' }, text);
        const [firstX] = center(rowBox(0));
        const [jumpX] = center(rowBox(3));
        const [lastX] = center(rowBox(5));
        const cell = (i, j) => [268 + j * 30, 78 + i * 17, 30, 17];
        dynamic.append(
          svgNode('rect', { x: 226, y: 57, width: 212, height: 74, fill: '#fff' }),
          svgNode('rect', { x: 236.5, y: 13.5, width: 190, height: 26.2, rx: 3, fill: 'none', stroke: purple, 'stroke-width': 2.6 }),
          label(316, 69, 'Transposed view (3 × 2), strides [1, 3]', 'middle')
        );
        for (let i = 0; i < 3; i += 1) {
          for (let j = 0; j < 2; j += 1) {
            const [x, y, w, h] = cell(i, j);
            const last = i === 2 && j === 1;
            dynamic.append(
              svgNode('rect', { x, y, width: w, height: h, fill: last ? '#E3C6E2' : i === 0 ? '#F6ECF6' : '#fff', stroke: purple, 'stroke-width': last ? 2 : 0.8 }),
              label(x + w / 2, y + h / 2 + 0.5, String(i + 3 * j + 1), 'middle', 8.5)
            );
          }
        }
        const [, lastY] = center(cell(2, 1));
        dynamic.append(
          svgNode('path', { d: `M ${firstX} 49.5 Q ${(firstX + jumpX) / 2} 61 ${jumpX} 49.5`, fill: 'none', stroke: '#CB202D', 'stroke-width': 2, 'stroke-dasharray': '3 2' }),
          svgNode('text', { x: firstX - 8, y: 54.5, 'text-anchor': 'end', 'font-family': 'system-ui, sans-serif', 'font-size': 7.5, 'font-weight': '700', fill: '#CB202D' }, 'row 0: +3 jump'),
          svgNode('path', { d: `M 328 ${lastY} H ${lastX} V 50`, fill: 'none', stroke: purple, 'stroke-width': 1.8, 'stroke-dasharray': '4 2.5' }),
          label(333, lastY - 6, '(2, 1) is offset 5')
        );
        focusBox.setAttribute('x', '170');
        focusBox.setAttribute('y', '11');
        focusBox.setAttribute('width', '258');
        focusBox.setAttribute('height', '120');
        status.textContent = 'Metadata-only transpose: 0 bytes copied; row-major backing buffer [1, 2, 3, 4, 5, 6] stays untouched under strides [1, 3].';
        cards.logical.b.textContent = 'transposed view: shape (3, 2), strides [1, 3]';
        cards.row.b.textContent = 'same buffer [1, 2, 3, 4, 5, 6] · 0 copies';
        cards.col.b.textContent = 'contiguous .T would require physical copy';
      } else {
        focusBox.setAttribute('x', '1');
        focusBox.setAttribute('y', '10');
        focusBox.setAttribute('width', '424');
        focusBox.setAttribute('height', '96');
        status.textContent = 'One logical 2 × 3 tensor backed by either row-major strides [3, 1] or column-major strides [1, 2].';
        cards.logical.b.textContent = 'shape (2, 3) · 6 scalar elements';
        cards.row.b.textContent = 'order [1, 2, 3, 4, 5, 6] · offset = 3i + j';
        cards.col.b.textContent = 'order [1, 4, 2, 5, 3, 6] · offset = i + 2j';
      }

      frameDrawing();
      root.dataset.lessonState = String(idx);
      root.dataset.stateEvidence = JSON.stringify(s.evidence);
    }

    const player = window.MLSysOriginalPlayer.create({
      root,
      outer,
      layout: 'compact',
      intro: 'Map each (i, j) index of the 2 × 3 tensor to 1D storage using strides [3, 1] and [1, 2], then swap strides for a zero-copy transpose.',
      title: 'How do strides map a 2D traversal onto contiguous or strided memory?',
      scope: 'Exact chapter 2 × 3 tensor (values 1–6) and its row-major [3, 1] and column-major [1, 2] 1D storage layouts. Offsets count scalar elements; byte offsets multiply by dtype width.',
      steps,
      render(i, { stage, details }) {
        if (!surface.isConnected) stage.replaceChildren(surface);
        if (details && !status.isConnected) details.replaceChildren(status, ledger);
        paintEndpoint(i);
      },
      transition({ to, onFrame }) {
        flights.replaceChildren();
        const s = steps[to];
        if (s.mode === 'point') {
          const a = placed(center(logBox(s.i, s.j)), 0);
          const b1 = placed(center(rowBox(s.rOff)), 1);
          const b2 = placed(center(colBox(s.cOff)), 1);
          const d1 = svgNode('circle', { r: 5.5, fill: '#CB202D', stroke: '#fff', 'stroke-width': 1.2 });
          const d2 = svgNode('circle', { r: 5.5, fill: '#008F45', stroke: '#fff', 'stroke-width': 1.2 });
          flights.append(d1, d2);
          onFrame(p => {
            d1.setAttribute('cx', (a[0] + (b1[0] - a[0]) * p).toFixed(2));
            d1.setAttribute('cy', (a[1] + (b1[1] - a[1]) * p).toFixed(2));
            d2.setAttribute('cx', (a[0] + (b2[0] - a[0]) * p).toFixed(2));
            d2.setAttribute('cy', (a[1] + (b2[1] - a[1]) * p).toFixed(2));
          });
        } else if (s.mode === 'rowSweep' || s.mode === 'colSweep') {
          const rSeq = s.mode === 'rowSweep' ? [0, 1, 2] : [1, 4];
          const cSeq = s.mode === 'rowSweep' ? [0, 2, 4] : [2, 3];
          const d1 = svgNode('circle', { r: 5.5, fill: s.mode === 'rowSweep' ? '#008F45' : '#CB202D', stroke: '#fff', 'stroke-width': 1.2 });
          const d2 = svgNode('circle', { r: 5.5, fill: s.mode === 'rowSweep' ? '#CB202D' : '#008F45', stroke: '#fff', 'stroke-width': 1.2 });
          flights.append(d1, d2);
          const interp = (seq, boxFn, p) => {
            const segs = seq.length - 1;
            const pos = Math.min(segs, p * segs);
            const k = Math.min(segs - 1, Math.floor(pos));
            const u = pos - k;
            const p0 = placed(center(boxFn(seq[k])), 1);
            const p1 = placed(center(boxFn(seq[k + 1])), 1);
            return [p0[0] + (p1[0] - p0[0]) * u, p0[1] + (p1[1] - p0[1]) * u];
          };
          onFrame(p => {
            const q1 = interp(rSeq, rowBox, p);
            const q2 = interp(cSeq, colBox, p);
            d1.setAttribute('cx', q1[0].toFixed(2));
            d1.setAttribute('cy', q1[1].toFixed(2));
            d2.setAttribute('cx', q2[0].toFixed(2));
            d2.setAttribute('cy', q2[1].toFixed(2));
          });
        }
      }
    });
    const reframe = () => paintEndpoint(Number(root.dataset.lessonState));
    phone.addEventListener('change', reframe);
    const destroy = player.destroy;
    player.destroy = () => {
      phone.removeEventListener('change', reframe);
      destroy();
    };
    return player;
  };
})();
