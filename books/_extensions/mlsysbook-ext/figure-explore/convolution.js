/* Animate the input window, projection lines and output cells of the verified TikZ drawing. */
(() => {
  'use strict';
  function node(tag, text, className) {
    const el = document.createElement(tag);
    if (text != null) el.textContent = text;
    if (className) el.className = className;
    return el;
  }

  function svgNode(tag, attributes = {}) {
    const el = document.createElementNS('http://www.w3.org/2000/svg', tag);
    for (const [key, value] of Object.entries(attributes)) el.setAttribute(key, value);
    return el;
  }

  const add = (a, b) => ({x: a.x + b.x, y: a.y + b.y});
  const minus = (a, b) => ({x: a.x - b.x, y: a.y - b.y});
  const scale = (a, k) => ({x: a.x * k, y: a.y * k});
  const center = corners => scale(corners.reduce(add, {x: 0, y: 0}), 1 / corners.length);
  const pointList = corners => corners.map(p => `${p.x},${p.y}`).join(' ');
  const at = (grid, x, y) => add(grid.origin, add(scale(grid.x, x), scale(grid.y, y)));
  const corners = (grid, x, y, size = 1) =>
    [at(grid, x, y), at(grid, x + size, y), at(grid, x + size, y + size), at(grid, x, y + size)];

  function polygon(path) {
    const values = path.getAttribute('d').match(/-?\d*\.?\d+/g).map(Number);
    const matrix = new DOMMatrix(path.getAttribute('transform') || undefined);
    return [0, 2, 4, 6].map(i => new DOMPoint(values[i], values[i + 1]).matrixTransform(matrix));
  }

  function gridFrom(cell) {
    const p = polygon(cell);
    return {origin: p[0], x: minus(p[1], p[0]), y: minus(p[3], p[0])};
  }

  const signed = x => x < 0 ? `(${x})` : String(x);
  const totalOf = values => values.map(signed).join(' + ');

  function workedSteps(example) {
    const steps = [{
      phase: 'drawing',
      label: 'The drawing in the chapter',
      description: 'The orange 3 × 3 receptive field at the center of the dashed 7 × 7 input grid determines the central cell of the violet 5 × 5 output grid. Four blue lines connect corresponding corners of the receptive field and the highlighted cell.'
    }];
    for (const [index, position] of example.positions.entries()) {
      const {row, column, row_sums, output} = position;
      const label = `Position (${row}, ${column})`;
      steps.push(
        {position, index, phase: 'move', label: `${label}: move the window`,
          description: `The shared 3 × 3 vertical-edge filter slides to input rows ${row}–${row + 2}, columns ${column}–${column + 2}. The window now covers a different region of the input. The 9 filter weights do not change.`},
        {position, index, phase: 'combine', label: `${label}: combine the inputs`,
          description: `The drawing numbers input columns from right to left, so the rightmost value in each window row takes the left filter weight, -1, and the leftmost value takes the right weight, 1. Each of the 9 active input values is multiplied by its matching filter weight. The three row totals sum to ${totalOf(row_sums)} = ${output}.`},
        {position, index, phase: 'write', pauseAfter: index === 1, label: `${label}: store the output`,
          description: `Output ${output} is stored in cell (${row}, ${column}) of the 5 × 5 output grid (${index + 1} of ${example.positions.length} outputs complete). Adjacent stride-1 windows reuse overlapping input values.`}
      );
    }
    steps[steps.length - 1].description += ' The completed 5 × 5 feature map holds 25 output values, each requiring 9 multiply-accumulate operations per input channel.';
    return steps;
  }

  window.MLSysFigureLessons = window.MLSysFigureLessons || {};
  window.MLSysFigureLessons.convolution = (panel, {outer, verifiedArtwork}) => {
    if (!(verifiedArtwork instanceof SVGElement) || !window.MLSysOriginalPlayer) {
      throw new Error('Convolution requires verified SVG artwork and the shared player.');
    }
    const example = window.MLSysConvolutionValues;
    if (!example || !Array.isArray(example.positions)) throw new Error('Missing convolution example data.');
    const steps = workedSteps(example);
    const writes = steps.flatMap((step, index) => step.phase === 'write' ? [index] : []);
    const checkpointIndex = steps.findIndex(step => step.pauseAfter);
    panel.classList.add('life-panel');
    const svg = verifiedArtwork.cloneNode(true); // The loader has already isolated this SVG's fragment IDs.
    svg.removeAttribute('width');
    svg.removeAttribute('height');
    svg.setAttribute('role', 'img');
    svg.setAttribute('aria-label', 'Blue lines connect each corner of the orange receptive field in the dashed input grid to the corresponding corner of a cell in the violet output grid.');

    const paths = [...svg.querySelectorAll('path')];
    const input = paths.filter(p => p.hasAttribute('stroke-dasharray'));
    const orange = paths.filter(p => p.getAttribute('fill') === 'rgb(100%, 50%, 0%)');
    const violet = paths.filter(p => p.getAttribute('fill') === 'rgb(89.99939%, 79.998779%, 89.99939%)');
    const links = paths.filter(p => p.getAttribute('stroke') === 'rgb(0%, 0%, 100%)');
    const highlighted = paths.filter(p => p.getAttribute('fill') === 'rgb(64.99939%, 29.998779%, 64.99939%)');
    if (input.length !== 49 || orange.length !== 9 || violet.length !== 25 || links.length !== 4 || highlighted.length !== 1) {
      throw new Error('Original artwork changed. Review the convolution geometry.');
    }

    // Uniform enlargement makes room for the numerical output labels without changing grid directions.
    const lower = gridFrom(input[0]), upper = gridFrom(violet[0]);
    const orangeOrigin = polygon(orange[0])[0];
    const outputPoints = violet.flatMap(polygon);
    const outputScale = 1.25, outputBottom = Math.max(...outputPoints.map(p => p.y));
    const outputCenter = (Math.min(...outputPoints.map(p => p.x)) + Math.max(...outputPoints.map(p => p.x))) / 2;
    const project = p => ({x: outputCenter + (p.x - outputCenter) * outputScale, y: outputBottom + (p.y - outputBottom) * outputScale});
    upper.origin = project(upper.origin);
    upper.x = scale(upper.x, outputScale);
    upper.y = scale(upper.y, outputScale);
    const originalOutput = polygon(highlighted[0]).map(project);
    const box = svg.viewBox.baseVal;
    // Label and line sizes below are for a drawing 125.356 units wide.
    const unit = box.width / 125.356;
    const top = Math.min(...outputPoints.map(p => project(p).y)) - 3 * unit;
    const pad = 12 * unit;
    svg.setAttribute('viewBox', `${box.x - pad} ${top - pad} ${box.width + 2 * pad} ${box.y + box.height - top + 2 * pad}`);

    const outputPlane = svgNode('g', {transform: `translate(${outputCenter * (1-outputScale)} ${outputBottom * (1-outputScale)}) scale(${outputScale})`});
    // The converter can write a clipped cell's outline as its own path, so carry solid black outlines too.
    const outlines = paths.filter(p => p.getAttribute('fill') === 'none' && p.getAttribute('stroke') === 'rgb(0%, 0%, 0%)' && !p.hasAttribute('stroke-dasharray'));
    for (const el of [...svg.children]) {
      if ([el, ...el.querySelectorAll('path')].some(p => violet.includes(p) || highlighted.includes(p) || outlines.includes(p))) outputPlane.append(el);
    }
    highlighted.forEach(p => { p.style.visibility = 'hidden'; });
    const windowGroup = svgNode('g', {'data-mlsys-focus': ''});
    orange[0].before(windowGroup);
    windowGroup.append(...orange);
    const outputLayer = svgNode('g');
    const valueLayer = svgNode('g', {'data-values-on-diagram': ''});
    const particles = svgNode('g', {'aria-hidden': 'true'});
    svg.append(outputPlane, outputLayer, ...links, valueLayer, particles);

    const canvas = node('div', '', 'life-art');
    canvas.append(svg);
    const legend = node('div', '', 'life-legend');
    legend.setAttribute('data-mlsys-keep', '');
    for (const [text, color] of [['Input window', '#ff8000'], ['Input contributions', '#2455d6'], ['Output activations', '#a64ca6']]) {
      const chip = node('span', text);
      chip.style.setProperty('--chip', color);
      legend.append(chip);
    }
    const progressRow = node('div', '', 'life-progress-row');
    const progress = node('p', '', 'life-progress');
    progress.setAttribute('data-mlsys-keep', '');
    const scanButton = node('button', 'Complete the scan', 'life-scan-btn');
    scanButton.type = 'button';
    scanButton.dataset.control = 'scan';
    scanButton.setAttribute('data-mlsys-keep', '');
    progressRow.append(progress, scanButton);
    const checkpoint = node('p', 'Two windows show the pattern. Complete the scan applies the same filter at the remaining positions. Next continues the detailed steps.', 'life-checkpoint');
    checkpoint.setAttribute('data-mlsys-keep', '');
    const takeaway = node('p', 'The same filter weights produce every output. Overlapping windows reuse input values, creating opportunities to reuse data in fast memory. The drawing shows logical computation. The execution schedule determines which data remains on chip.', 'life-takeaway');

    const inset = node('div', '', 'life-values');
    const source = node('a', 'Illustrative values from the vertical-line example below', 'life-value-source');
    source.href = '#' + example.source_anchor;
    const calculation = node('section', '', 'life-calculation');
    calculation.setAttribute('aria-label', 'Calculation for the selected row');
    const calculationLabel = node('strong');
    const rowControls = node('div', '', 'life-row-controls');
    rowControls.setAttribute('role', 'group');
    rowControls.setAttribute('aria-label', 'Inspect a row of the current window');
    const equation = node('p', '', 'life-row-equation');
    const total = node('p', '', 'life-calculation-total');
    const valuesBody = node('div', '', 'life-matrices');
    calculation.append(calculationLabel, rowControls, equation, total);
    inset.append(calculation, source, node('p', example.scope, 'life-value-scope'), valuesBody);

    let selectedRow = 0;
    let current = steps[0], movingPhase = null;
    const rowButtons = example.weights.map((_, row) => {
      const button = node('button', `Row ${row + 1}`);
      button.type = 'button';
      button.addEventListener('click', () => {
        selectedRow = row;
        paintCalculation();
      });
      rowControls.append(button);
      return button;
    });

    function coordinates(step) {
      if (!step.position) {
        return {window: corners({...lower, origin: orangeOrigin}, 0, 0, 3), output: originalOutput, shift: {x: 0, y: 0}};
      }
      const {row, column} = step.position;
      const window = corners(lower, column, row, 3);
      return {window, output: corners(upper, column, row), shift: minus(window[0], orangeOrigin)};
    }

    function applyCoordinates(pose) {
      windowGroup.setAttribute('transform', `translate(${pose.shift.x} ${pose.shift.y})`);
      links.forEach((link, i) => {
        link.removeAttribute('transform');
        link.setAttribute('d', `M ${pose.window[i].x} ${pose.window[i].y} L ${pose.output[i].x} ${pose.output[i].y}`);
      });
    }

    const storedCount = () => current.position ? current.index + Number(current.phase === 'write' && !movingPhase) : 0;
    const windowVisible = () => current.position && movingPhase !== 'move';
    const sumReady = () => (movingPhase || current.phase) === 'write' || (!movingPhase && current.phase === 'combine');
    const outputCell = points => svgNode('polygon', {points: pointList(points), fill: '#a64ca6', stroke: '#000', 'stroke-width': .24 * unit});

    function drawOutputs() {
      outputLayer.replaceChildren();
      const count = storedCount();
      for (const {row, column} of example.positions.slice(0, count)) outputLayer.append(outputCell(corners(upper, column, row)));
      if (!current.position) outputLayer.append(outputCell(originalOutput));
      progress.textContent = current.position
        ? `${count} of ${example.positions.length} output activations stored · overlapping windows reuse input values.`
        : 'One input window → one output activation. The added numbers use the section’s vertical-line example.';
      panel.dataset.outputs = String(count);
    }

    function paintDiagramValues() {
      valueLayer.replaceChildren();
      function text(content, x, y, size, fill, attrs = {}) {
        const label = svgNode('text', {x, y, 'font-size': size * unit, fill, 'text-anchor': 'middle', 'dominant-baseline': 'central', 'font-family': 'system-ui, sans-serif', ...attrs});
        label.textContent = String(content);
        valueLayer.append(label);
      }
      const pos = current.position || {row: 2, column: 2}; // Centered window in the chapter drawing.
      example.inputs.forEach((line, row) => line.forEach((value, col) => {
        const c = center(corners(lower, col, row));
        const active = movingPhase !== 'move' && row >= pos.row && row < pos.row + 3 && col >= pos.column && col < pos.column + 3;
        text(value, c.x, c.y, 4.4, active ? '#161616' : '#475569', {'data-input-row': row, 'data-input-col': col, 'font-weight': active ? '700' : '400', 'paint-order': 'stroke', stroke: active ? '#ff8000' : '#fff', 'stroke-width': .35 * unit});
      }));
      example.positions.slice(0, storedCount()).forEach(({row, column, output}, i) => {
        const c = center(corners(upper, column, row));
        text(output, c.x, c.y, output < 0 ? 3.7 : 4.1, '#fff', {'font-weight': '650', 'data-output-index': i, 'paint-order': 'stroke', stroke: '#6e246e', 'stroke-width': .12 * unit});
      });
      const kernelX = 96 * unit, kernelY = top + 10 * unit, cell = 8 * unit;
      text('Shared filter', kernelX + cell * 1.5, kernelY - 5 * unit, 3.6, '#222', {'font-weight': '600', 'data-mlsys-keep': ''});
      example.weights.forEach((row, r) => row.forEach((weight, col) => {
        valueLayer.append(svgNode('rect', {x: kernelX + col*cell, y: kernelY + r*cell, width: cell, height: cell, fill: '#f4f5f7', stroke: '#7c8490', 'stroke-width': .18 * unit}));
        text(weight, kernelX + (col+.5)*cell, kernelY + (r+.5)*cell, 4.6, '#222', {'data-kernel-row': r, 'data-kernel-col': col});
      }));
      if (sumReady()) {
        const x = 101 * unit, y = kernelY + cell*3 + 2 * unit, width = 23 * unit;
        valueLayer.append(svgNode('rect', {x, y, width, height: 10 * unit, rx: 1.5 * unit, fill: '#eef0ff', stroke: '#7662a2', 'stroke-width': .25 * unit}));
        text(`Sum = ${pos.output}`, x + width / 2, y + 5 * unit, 4.2, '#46236d', {'data-diagram-sum': pos.output, 'font-weight': '600', 'data-mlsys-keep': ''});
      }
    }

    function paintCalculation() {
      const pos = current.position, ready = sumReady();
      calculationLabel.textContent = windowVisible() ? `Row ${selectedRow+1}: multiply matching cells` : 'Multiply matching cells, then add';
      rowButtons.forEach((button, row) => {
        button.disabled = !windowVisible();
        button.setAttribute('aria-pressed', String(selectedRow === row));
      });
      calculation.dataset.row = String(selectedRow);
      calculation.dataset.ready = String(ready);
      equation.replaceChildren();
      if (!windowVisible()) {
        equation.textContent = pos ? 'The window is moving. Its calculation appears when it arrives.' : 'Next selects the first window. Then each input is paired with the weight in the same position.';
        total.textContent = '';
        return;
      }
      pos.patch[selectedRow].forEach((input, col) => {
        if (col) equation.append(' + ');
        const term = node('span', '', 'life-product-term');
        term.append(node('span', String(input), 'life-input-number'), ' × ', node('span', signed(example.weights[selectedRow][col]), 'life-weight-number'));
        equation.append(term);
      });
      equation.append(node('strong', ready ? ` = ${pos.row_sums[selectedRow]}` : ' = ?'));
      total.textContent = ready ? `Add the three row totals: ${totalOf(pos.row_sums)} = ${pos.output}.` : 'Combine evaluates all three rows.';
    }

    function matrix(title, rows, cls) {
      const box = node('div', '', cls), table = node('table');
      table.setAttribute('aria-label', title);
      for (const row of rows) {
        const tr = node('tr');
        for (const x of row) tr.append(node('td', String(x)));
        table.append(tr);
      }
      box.append(node('p', title), table);
      return box;
    }

    function paintValues() {
      valuesBody.replaceChildren();
      delete inset.dataset.output;
      const pos = current.position;
      if (!windowVisible()) {
        valuesBody.append(node('p', pos ? 'Moving the window. Its values appear when it arrives.' : 'Advance to select an input window.', 'life-value-status'));
        return;
      }
      valuesBody.append(matrix(`Orange window (${pos.row}, ${pos.column})`, pos.patch, 'life-patch'), matrix('Shared filter (unchanged)', example.weights, 'life-filter'));
      if (!sumReady()) {
        valuesBody.append(node('p', movingPhase ? 'Combining the weighted inputs…' : 'Ready to multiply and sum.', 'life-value-status'));
        return;
      }
      const terms = node('div', '', 'life-products');
      pos.patch.forEach((row, r) => {
        const products = row.map((x, col) => `${x} × ${signed(example.weights[r][col])}`);
        terms.append(node('p', products.join(' + ') + ` = ${pos.row_sums[r]}`));
      });
      terms.append(node('p', `${totalOf(pos.row_sums)} = ${pos.output}`));
      const stored = current.phase === 'write' && !movingPhase;
      const result = node('p', stored ? `Output[${pos.row}, ${pos.column}] = ${pos.output}` : `Sum ready: ${pos.output}`, 'life-value-result');
      result.dataset.value = String(pos.output);
      valuesBody.append(terms, result);
      inset.dataset.output = String(pos.output);
    }

    function paint(index, phase = null) {
      current = steps[index];
      movingPhase = phase;
      particles.replaceChildren();
      drawOutputs();
      paintDiagramValues();
      paintCalculation();
      paintValues();
      checkpoint.hidden = index !== checkpointIndex || !!phase;
      takeaway.hidden = index !== steps.length - 1 || !!phase;
      scanButton.disabled = index < checkpointIndex || index === steps.length - 1 || !!phase;
      scanButton.title = index < checkpointIndex ? 'Available after the first two output values are stored.' : 'Apply the shared filter at the remaining positions.';
    }

    function render(index, {stage, details}) {
      if (!stage.contains(canvas)) stage.append(canvas, legend, progressRow, checkpoint, takeaway);
      if (!details.contains(inset)) details.append(inset);
      paint(index);
      applyCoordinates(coordinates(current));
    }

    function transition({from, to, animate, onFrame}) {
      const previous = steps[from], step = steps[to];
      // The overview commits one write per window. From a partial detailed window it
      // animates the first remaining operation and arrives at the same stored result.
      let phase = step.phase;
      if (to > from + 1) phase = previous.position === step.position ? 'combine' : 'move';
      paint(to, phase);
      const start = coordinates(previous), end = coordinates(step);
      if (phase === 'move') {
        onFrame(progress => {
          const k = (1 - Math.cos(Math.PI * progress)) / 2;
          const mix = (a, b) => add(a, scale(minus(b, a), k));
          applyCoordinates({shift: mix(start.shift, end.shift), window: start.window.map((p, i) => mix(p, end.window[i])), output: start.output.map((p, i) => mix(p, end.output[i]))});
        });
      } else if (phase === 'combine') {
        const target = center(end.output);
        step.position.patch.forEach((line, row) => line.forEach((_, col) => {
          const source = center(corners(lower, step.position.column + col, step.position.row + row));
          const dot = svgNode('circle', {cx: 0, cy: 0, r: .72 * unit, fill: '#2455d6', stroke: '#fff', 'stroke-width': .15 * unit});
          particles.append(dot);
          animate(dot, [{transform: `translate(${source.x}px,${source.y}px)`, opacity: 1}, {offset: .8, opacity: 1}, {transform: `translate(${target.x}px,${target.y}px)`, opacity: 0}], {easing: 'ease-in-out'});
        }));
      } else {
        const cell = outputCell(end.output);
        outputLayer.append(cell);
        animate(cell, [{opacity: 0}, {opacity: 1}], {easing: 'ease-in-out'});
      }
    }

    const player = window.MLSysOriginalPlayer.create({
      root: panel, outer, layout: 'compact',
      title: 'How does a moving input window produce one output while sharing the filter?',
      intro: 'Slide the shared 3 × 3 vertical-edge filter across the 7 × 7 input grid to compute and store all 25 output activations.',
      scope: 'Single input channel · stride 1 · no padding or bias · output before activation. The filter is used without flipping.',
      steps, render, transition
    });
    scanButton.addEventListener('click', () => player.playSequence(writes.filter(index => index > player.state.index)));
    return player;
  };
})();
