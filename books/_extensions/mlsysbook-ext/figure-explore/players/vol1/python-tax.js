(() => {
  'use strict';
  window.MLSysFigureLessons = window.MLSysFigureLessons || {};
  window.MLSysFigureLessons['original-v1-python-tax'] = async (root, { outer, verifiedArtwork }) => {
    if (!verifiedArtwork || !window.MLSysOriginalPlayer) {
      throw new Error('Verified original Python timeline required');
    }
    root.classList.add('original-v1-python-tax');
    const svg = verifiedArtwork.cloneNode(true);
    svg.removeAttribute('width');
    svg.removeAttribute('height');
    if (svg.viewBox.baseVal.width !== 3613 || svg.viewBox.baseVal.height !== 2033) {
      throw new Error('Python timeline pixel geometry changed');
    }

    // Printed by original-v1-python-tax.calc.py from Scenarios.ElementwiseFiveOpFusion
    const data = { n_ops: 5, dispatch_us: 10, kernel_us: 1, launch_us: 5, fused_compute_us: 1.0 };
    const host = data.dispatch_us + data.launch_us;
    const op = host + data.kernel_us;
    const eagerTotal = data.n_ops * op;
    const fusedTotal = host + data.fused_compute_us;
    const sub = k => `x${'₀₁₂₃₄₅'[k]}`;
    const steps = [{
      label: 'Eager sequence waits for host',
      description: `At 0 μs on the Eager Execution row, input ${sub(0)} is ready, but Python has not dispatched operation 1 yet and the GPU sits idle.`
    }];
    for (let k = 1; k <= data.n_ops; k += 1) {
      const start = (k - 1) * op;
      const ready = start + host;
      const last = k === data.n_ops;
      steps.push({
        label: `Dispatch and launch operation ${k}`,
        description: `From ${start} to ${ready} μs, the host spends ${data.dispatch_us} μs in Python dispatch (red) and ${data.launch_us} μs launching kernel ${k} (orange). `
          + (k === 1 ? 'The GPU waits until both finish.'
            : last ? `Host overhead now totals ${data.n_ops * host} μs across the ${data.n_ops} eager operations.`
              : `The GPU is idle again while intermediate ${sub(k - 1)} waits in global memory.`)
      }, {
        label: `Execute operation ${k}`,
        description: `From ${ready} to ${ready + data.kernel_us} μs (blue), kernel ${k} reads ${sub(k - 1)} and writes ${last ? 'final output' : 'intermediate'} ${sub(k)} to global memory. `
          + (last ? `Eager execution finishes at ${eagerTotal} μs, of which ${data.n_ops * host} μs is host overhead and ${data.n_ops * data.kernel_us} μs is GPU work.`
            : `${k} of ${data.n_ops} operations ${k === 1 ? 'is' : 'are'} complete.`)
      });
    }
    steps.push({
      label: 'Start compiled/fused alternative',
      description: `Reset to 0 μs on the Compiled/Fused row with the same input ${sub(0)} to run the same ${data.n_ops} operations as a single compiled region.`
    }, {
      label: 'Dispatch and launch the fused region',
      description: `From 0 to ${host} μs, the host pays one Python dispatch (${data.dispatch_us} μs, red) and one kernel launch (${data.launch_us} μs, orange) for the entire region.`
    }, {
      label: 'Execute fused region and write output',
      description: `From ${host} to ${fusedTotal} μs (blue), one fused kernel runs all ${data.n_ops} operations in ${data.fused_compute_us} μs, keeps ${sub(1)}–${sub(4)} on-chip, and writes ${sub(5)} once. It finishes at ${fusedTotal} μs, against ${eagerTotal} μs for eager execution.`
    });

    const ns = 'http://www.w3.org/2000/svg';
    const add = (tag, attrs, txt) => {
      const n = document.createElementNS(ns, tag);
      for (const [k, v] of Object.entries(attrs)) n.setAttribute(k, String(v));
      if (txt != null) n.textContent = txt;
      return n;
    };

    const layer = add('g', { class: 'vb-overlay' });
    const masks = [
      add('rect', { y: 132, height: 438, fill: '#ffffff', 'fill-opacity': '0.86' }),
      add('rect', { y: 1212, height: 438, fill: '#ffffff', 'fill-opacity': '0.86' })
    ];
    // White gaps keep the dashes distinct from the narrow blue kernels and cursor.
    const frameBase = add('rect', { fill: 'none', stroke: '#ffffff', 'stroke-width': 13, rx: 14 });
    const rowFrame = add('rect', {
      fill: 'none',
      stroke: '#006395',
      'stroke-width': 9,
      'stroke-dasharray': '22 12',
      rx: 14,
      'data-mlsys-focus': ''
    });
    const cursor = add('line', { stroke: '#E67817', 'stroke-width': 13, 'stroke-linecap': 'round' });
    const pillWidth = 560;
    const pillHeight = 152;
    const timePillBg = add('rect', {
      width: pillWidth,
      height: pillHeight,
      'data-mlsys-keep': '',
      rx: 14,
      fill: '#ffffff',
      'fill-opacity': '0.96',
      stroke: '#E67817',
      'stroke-width': 4
    });
    const timePillTxt = add('text', {
      'text-anchor': 'middle',
      'dominant-baseline': 'middle',
      'font-family': 'system-ui, -apple-system, sans-serif',
      'font-size': 10 * 600 / 72, // Match the 10 pt ticks in the 600 dpi plot.
      'font-weight': '700',
      fill: '#142832'
    });
    layer.append(masks[0], masks[1], cursor, frameBase, rowFrame, timePillBg, timePillTxt);
    svg.append(layer);

    const viewport = document.createElement('div');
    viewport.className = 'vb-diagram';
    viewport.append(svg);

    const readout = document.createElement('p');
    readout.className = 'vb-readout';
    const ledger = document.createElement('div');
    ledger.className = 'vb-ledger';
    const makeCard = (role, title) => {
      const card = document.createElement('div');
      card.className = 'vb-card';
      card.dataset.role = role;
      const t = document.createElement('span');
      t.className = 'vb-card-title';
      t.textContent = title;
      const v = document.createElement('span');
      v.className = 'vb-card-val';
      card.append(t, v);
      ledger.append(card);
      return { t, v };
    };
    const cards = {
      host: makeCard('host', 'Host Python / Runtime'),
      queue: makeCard('queue', 'Submitted Queue'),
      device: makeCard('device', 'GPU Execution'),
      storage: makeCard('storage', 'Intermediates')
    };

    // Exact pixel mapping measured on the 3613x2033 PNG: x(0 us) = 670, x(80 us) = 3416
    const x = t => 670 + ((3416 - 670) * t) / eagerTotal;

    function time(i) {
      if (i <= 10) return Math.floor(i / 2) * op + (i % 2 ? host : 0);
      return i === 11 ? 0 : i === 12 ? host : fusedTotal;
    }

    function draw(i, t) {
      const row = i <= 10 ? 0 : 1;
      for (let r = 0; r < 2; r += 1) {
        const end = r === 0 ? 3420 : x(fusedTotal) + 4;
        const start = r === row ? x(t) : row === 1 && r === 0 ? end : 670;
        masks[r].setAttribute('x', start.toFixed(1));
        masks[r].setAttribute('width', Math.max(0, end - start).toFixed(1));
      }
      const frameStroke = row === 0 ? (i % 2 === 1 ? '#CB202D' : '#006395') : (i === 12 ? '#E67817' : '#008F45');
      const overview = i === 0 || i === 11;
      const left = overview ? 662 : x(time(i - 1));
      const width = overview ? (row === 0 ? 2768 : Math.round(2768 * fusedTotal / eagerTotal))
        : x(time(i)) - left;
      frameBase.setAttribute('visibility', overview ? 'hidden' : 'visible');
      for (const frame of [frameBase, rowFrame]) {
        frame.setAttribute('x', String(left));
        frame.setAttribute('y', String(row === 0 ? 118 : 1198));
        frame.setAttribute('width', String(width));
        frame.setAttribute('height', '466');
      }
      rowFrame.setAttribute('stroke', frameStroke);

      const cx = x(t);
      cursor.setAttribute('x1', cx.toFixed(1));
      cursor.setAttribute('x2', cx.toFixed(1));
      cursor.setAttribute('y1', String(row === 0 ? 118 : 1198));
      cursor.setAttribute('y2', String(row === 0 ? 584 : 1664));
      cursor.setAttribute('stroke', frameStroke);

      const px = Math.max(680, Math.min(3500 - pillWidth, cx - pillWidth / 2));
      // The gap label ends at y=784 and the lower outline starts at y=1198.
      const py = (row === 0 ? 998 : 1090) - pillHeight / 2;
      timePillBg.setAttribute('x', px.toFixed(1));
      timePillBg.setAttribute('y', String(py));
      timePillBg.setAttribute('stroke', frameStroke);
      timePillTxt.setAttribute('x', (px + pillWidth / 2).toFixed(1));
      timePillTxt.setAttribute('y', String(py + pillHeight / 2));
      timePillTxt.textContent = `t = ${t.toFixed(t % 1 ? 1 : 0)} μs`;
    }

    function updateLedger(i, n, eager) {
      cards.storage.t.textContent = eager ? 'Global HBM Intermediates' : 'On-chip work and output';
      cards.host.v.textContent = eager
        ? (n < 5 ? `dispatch + launch op ${Math.min(5, Math.ceil((i + 1) / 2))} (${host} μs)` : `5 dispatches + launches done (${data.n_ops * host} μs)`)
        : (i < 12 ? 'compiled graph ready' : `1 dispatch + launch done (${host} μs)`);
      cards.queue.v.textContent = eager
        ? (i % 2 ? `op ${Math.ceil(i / 2)} queued` : n === 5 ? 'empty (sequence complete)' : 'empty (waiting on host)')
        : (i === 12 ? '1 fused kernel queued' : 'empty');
      cards.device.v.textContent = eager
        ? (n ? `${n} / 5 kernels run (${n} μs)` : 'idle')
        : (i >= 13 ? `5 fused ops run (${data.fused_compute_us} μs)` : 'idle');
      cards.storage.v.textContent = eager
        ? (n === 0 ? 'x₀ ready in HBM' : n === 5 ? 'x₅ written after four intermediate writes and reads' : `x${n} spilled to HBM`)
        : (i >= 13 ? 'x₁–x₄ consumed on chip; x₅ written once' : 'x₀ ready in HBM');
    }

    function render(i, { stage, details }) {
      if (!viewport.isConnected) stage.replaceChildren(viewport);
      if (details && !ledger.isConnected) details.replaceChildren(readout, ledger);
      const t = time(i);
      draw(i, t);
      const eager = i <= 10;
      const n = eager ? Math.floor(i / 2) : i >= 13 ? 5 : 0;
      updateLedger(i, n, eager);
      root.dataset.endpoint = String(i);
      root.dataset.operations = String(n);
      root.dataset.elapsedUs = String(t);
      root.dataset.alternative = eager ? 'eager' : 'fused';
      readout.textContent = eager
        ? `Eager state at ${t} μs: ${n} of 5 GPU kernels completed (${i === 0 ? 'awaiting first Python dispatch' : i % 2 ? 'dispatch and launch complete, kernel ready' : n === 5 ? `${data.n_ops * host} μs of host overhead + ${data.n_ops * data.kernel_us} μs of GPU compute` : `GPU idle for the next ${host} μs of dispatch and launch`}).`
        : `Compiled/Fused state at ${t} μs: ${i === 11 ? 'ready to launch fused 5-op kernel' : i === 12 ? 'one dispatch and one launch complete' : `all 5 operations finished, against ${eagerTotal} μs for eager execution`}.`;
    }

    return window.MLSysOriginalPlayer.create({
      root,
      outer,
      layout: 'compact',
      intro: 'Compare the host and device work included in two illustrative timelines for the same five operations.',
      title: 'What keeps the next kernel from starting?',
      scope: 'Canonical Ops dispatch (10 μs) and kernel-launch (5 μs) values paired with the chapter scenario of five 1 μs memory-bound kernels (1 μs when fused if kernel time falls in proportion to the 5× reduction in traffic). The host and accelerator do not overlap their work. Both rows model the same five operations. The eager row pays dispatch and launch for every kernel; the compiled row pays each once.',
      steps,
      render,
      transition: ({ from, to, onFrame }) => {
        if (to === 11) return;
        const t0 = time(from);
        const t1 = time(to);
        onFrame(p => draw(to, t0 + (t1 - t0) * p));
      }
    });
  };
})();
