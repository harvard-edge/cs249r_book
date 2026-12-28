/* Animate the verified chapter SVG; the capture example is deliberately byte-sized. */
(() => {
  'use strict';
  let serial = 0;
  const NS = 'http://www.w3.org/2000/svg';
  window.MLSysFigureLessons = window.MLSysFigureLessons || {};
  window.MLSysFigureLessons['original-stream-ingestion'] = async (root, context) => {
    if (!context.verifiedArtwork || !window.MLSysOriginalPlayer) throw Error('Verified stream artwork and original player required');
    const source = context.verifiedArtwork;
    if (source.getAttribute('viewBox') !== '0 0 854 360') throw Error('Unreviewed stream artwork geometry');
    const svg = source.cloneNode(true), prefix = `stream-life-${++serial}-`;
    for (const item of svg.querySelectorAll('[id]')) {
      const old = item.id, next = prefix + old;
      for (const n of svg.querySelectorAll('*')) for (const attr of [...n.attributes]) {
        if (attr.value.includes(`url(#${old})`)) n.setAttribute(attr.name, attr.value.replaceAll(`url(#${old})`, `url(#${next})`));
      }
      item.id = next;
    }
    root.classList.add('mlsys-original-stream-ingestion');
    svg.setAttribute('role', 'img');
    svg.setAttribute('aria-label', 'Original bounded capture diagram with bytes in its head buffer, tail ring, and staged observation');
    const node = (tag, attrs = {}, text) => {
      const n = document.createElementNS(NS, tag);
      Object.entries(attrs).forEach(([k, v]) => n.setAttribute(k, String(v)));
      if (text !== undefined) n.textContent = text;
      return n;
    };
    const textAt = (x, y, text, attrs = {}) => node('text', {x, y, 'text-anchor': 'middle', class: 'osi-byte', ...attrs}, text);
    const originalText = [...svg.querySelectorAll('text')];
    const exactText = value => {
      const matches = originalText.filter(n => n.textContent.trim() === value);
      if (matches.length !== 1) throw Error(`Stream artwork label changed: ${value}`);
      return matches[0];
    };
    const countLabel = exactText('+ bytes');
    const headRects = [...svg.querySelectorAll('rect')].filter(n => n.getAttribute('y') === '160' && n.getAttribute('width') === '17.5');
    if (headRects.length !== 4) throw Error('Stream artwork head capacity changed');
    const pipeRects = ['20', '100'].map(x => [...svg.querySelectorAll('rect')].find(n => n.getAttribute('x') === x && n.getAttribute('y') === '124'));
    const stageFields = ['status', 'head', 'notice: bytes omitted', 'tail', 'handle'].map(label => originalText.find(n => n.getAttribute('x') === '720' && n.textContent === label));
    if (stageFields.some(n => !n)) throw Error('Stream observation fields changed');
    const overlay = node('g', {class: 'osi-overlay'}); svg.append(overlay);
    const headValues = headRects.map(r => {
      const value = textAt(Number(r.getAttribute('x')) + Number(r.getAttribute('width')) / 2 + 26, 177, '·');
      overlay.append(value); return value;
    });
    // Enlarge the cloned sectors below the inlet. Their parent translates x by 26.
    const ringScale = 1.4, ringX = 560 + 26, ringY = 182, slotRadius = 17 * ringScale;
    const circles = svg.querySelectorAll('circle[cx="560"][cy="172"]');
    for (const circle of circles) {
      circle.setAttribute('transform', `translate(560 ${ringY}) scale(${ringScale}) translate(-560 -172)`);
    }
    svg.querySelector('path[d^="M579,154"]').setAttribute('d', 'M589,153 A41,41 0 0 1 601,182');
    for (const label of svg.querySelectorAll('text[x="560"][y="214"], text[x="560"][y="232"]')) {
      label.setAttribute('y', Number(label.getAttribute('y')) + 18);
    }
    const ringValues = Array.from({length: 8}, (_, i) => {
      const angle = -Math.PI / 2 + (i + 0.5) * Math.PI / 4;
      const value = textAt(ringX + slotRadius * Math.cos(angle), ringY + slotRadius * Math.sin(angle) + 4.5, '·', {class: 'osi-ring-byte', 'data-ring-slot': i});
      overlay.append(value); return value;
    });
    // Point to the next write slot from inside the ring so its byte stays readable.
    const ringPointer = node('path', {d: 'M -3,-1 L 0,-8 L 3,-1 Z', fill: '#b45309', 'data-ring-pointer': ''});
    overlay.append(ringPointer);
    const focus = node('rect', {class: 'osi-focus', fill: 'none', rx: 3, 'stroke-width': 2}); overlay.append(focus);
    const packet = node('g', {class: 'osi-packet', visibility: 'hidden'});
    packet.append(node('rect', {x: -9, y: -10, width: 18, height: 20, rx: 3}), textAt(0, 5, ''));
    overlay.append(packet);
    const HEAD = 4, TAIL = 8, BYTES = [...'ABCDEFGHIJKLMNOP'];
    const byteCount = n => `${n} ${n === 1 ? 'byte' : 'bytes'}`;
    const snapshots = [snapshot(0), ...BYTES.map((_, i) => snapshot(i + 1))];
    function snapshot(n) {
      const seen = BYTES.slice(0, n), head = seen.slice(0, HEAD), later = seen.slice(HEAD), ring = Array(TAIL).fill(null);
      later.forEach((byte, i) => {ring[i % TAIL] = byte;});
      const tail = later.slice(-TAIL), omitted = seen.length - head.length - tail.length;
      return {seen, head, ring, tail, omitted, write: later.length % TAIL, staged: false};
    }
    const finalCapture = snapshot(BYTES.length);
    const notice = `${byteCount(finalCapture.omitted)} omitted`;
    const payloadBytes = finalCapture.head.length + finalCapture.tail.length;
    const bodyBytes = payloadBytes + new TextEncoder().encode(notice).length;
    snapshots.push({...finalCapture, staged: true});
    const steps = [{label: 'Start with fixed capture memory', description: 'The child process emits 16 ASCII bytes (A through P) across separate stdout and stderr pipes. The non-blocking readiness loop drains whichever pipe is ready into a fixed 4-byte head buffer and an 8-byte circular tail ring, holding up to 12 payload bytes.'}];
    for (let i = 0; i < BYTES.length; i++) {
      const n = i + 1, s = snapshots[n], channel = i % 2 ? 'stderr' : 'stdout';
      let description;
      if (n <= HEAD) description = `The readiness loop reads byte ${n} of 16 (${BYTES[i]}) from ${channel} into head slot ${n - 1} (${s.head.length} / ${HEAD} head slots filled; ${s.head.length + s.tail.length} / 12 total capture slots). Once the head is full, its ${HEAD} bytes remain fixed.`;
      else if (n <= HEAD + TAIL) description = `The 4-byte head is full, so byte ${n} of 16 (${BYTES[i]}) from ${channel} writes into tail ring slot ${(n - HEAD - 1) % TAIL} (${s.tail.length} / ${TAIL} tail slots filled; ${s.head.length + s.tail.length} / 12 total capture slots; 0 bytes omitted).`;
      else description = `Byte ${n} of 16 (${BYTES[i]}) from ${channel} writes into tail ring slot ${(n - HEAD - 1) % TAIL}, overwriting the oldest tail byte, ${snapshots[n - 1].ring[(n - HEAD - 1) % TAIL]}. Retained payload stays at 12 / 12 byte slots while omitted middle bytes increase to ${s.omitted} (${n} read = 4 head + 8 tail + ${s.omitted} omitted).`;
      steps.push({label: n <= HEAD ? `Read ${BYTES[i]}: fill the head` : n <= HEAD + TAIL ? `Read ${BYTES[i]}: fill the tail` : `Read ${BYTES[i]}: overwrite the oldest tail byte`, description});
    }
    steps.push({label: 'Stage the bounded observation', description: `Both pipes reach end-of-file before the deadline. The body contains the head ABCD, the notice “${notice}”, and the chronological tail IJKLMNOP. These ASCII fields occupy ${bodyBytes} bytes before framing (${payloadBytes} retained output bytes plus ${bodyBytes - payloadBytes} notice bytes). Encoding the exit status and field boundaries requires additional space. The notice reports the omission count, but with no retained handle, the omitted bytes E through H cannot be recovered.`});
    const canvas = document.createElement('div'); canvas.className = 'osi-canvas'; canvas.tabIndex = 0; canvas.setAttribute('aria-label', 'Original capture diagram. Scroll sideways to inspect. The view follows the current buffer.'); canvas.append(svg);
    const swipe = document.createElement('p'); swipe.className = 'osi-swipe'; swipe.textContent = 'Swipe the diagram sideways to inspect. The view follows each byte into its buffer.';
    function follow(x) {
      if (canvas.scrollWidth <= canvas.clientWidth) return;
      canvas.scrollLeft = Math.max(0, x * svg.getBoundingClientRect().width / 854 - canvas.clientWidth / 2);
    }
    const readout = document.createElement('div'); readout.className = 'osi-readout';
    readout.setAttribute('aria-label', 'Exact capture state');
    const labels = ['Ready byte', 'Head · fixed after filling', 'Tail · oldest to newest', 'Omitted middle', 'Capture occupancy', 'Tail ring positions'];
    const values = labels.map(label => {
      const item = document.createElement('div'), name = document.createElement('span'), value = document.createElement('strong');
      name.textContent = label; item.append(name, value); readout.append(item); return value;
    });
    function render(i, {stage, details}) {
      if (!readout.isConnected) {stage.append(swipe, canvas); details.append(readout);}
      const s = snapshots[i], current = i > 0 && !s.staged ? BYTES[i - 1] : null;
      packet.setAttribute('visibility', 'hidden');
      headValues.forEach((n, j) => {n.textContent = s.head[j] || '·'; n.dataset.byte = s.head[j] || '';});
      headRects.forEach((r, j) => r.setAttribute('fill', !s.staged && i >= 1 && i <= HEAD && j === i - 1 ? '#bbf7d0' : j < s.head.length ? '#dcfce7' : '#ffffff'));
      pipeRects.forEach((r, idx) => {if (!r) return; const active = i >= 1 && !s.staged && (i % 2 === (idx === 0 ? 1 : 0)); r.setAttribute('fill', active ? '#fef3c7' : '#ffffff'); r.setAttribute('stroke', active ? '#d97706' : '#0f172a'); r.setAttribute('stroke-width', active ? '2.5' : '1.5');});
      ringValues.forEach((n, j) => {n.textContent = s.ring[j] || '·'; n.dataset.byte = s.ring[j] || '';});
      const pointerAngle = (s.write + 0.5) * 360 / TAIL;
      ringPointer.setAttribute('transform', `translate(${ringX} ${ringY}) rotate(${pointerAngle})`);
      ringPointer.setAttribute('visibility', s.seen.length >= HEAD && !s.staged ? 'visible' : 'hidden');
      countLabel.textContent = byteCount(s.omitted);
      const fieldText = s.staged ? ['status: exited 0', s.head.join(''), notice, s.tail.join(''), 'handle: none'] : ['status', 'head', 'notice: bytes omitted', 'tail', 'handle'];
      stageFields.forEach((n, j) => {n.textContent = fieldText[j]; n.setAttribute('font-size', j === 3 && s.staged ? '11' : '14');});
      const activeSlot = i > HEAD && !s.staged ? ringValues[(i - HEAD - 1) % TAIL] : null;
      const box = s.staged ? [673, 88, 162, 90] : i === 0 ? [215, 137, 432, 134] : i <= HEAD ? [Number(headRects[i - 1].getAttribute('x')) + 25, 159, 19.5, 26] : [Number(activeSlot.getAttribute('x')) - 6.5, Number(activeSlot.getAttribute('y')) - 12, 13, 15];
      ['x', 'y', 'width', 'height'].forEach((a, j) => focus.setAttribute(a, box[j]));
      values[0].textContent = current ? `${i % 2 ? 'stdout' : 'stderr'}: ${current}` : s.staged ? 'Capture complete' : 'Waiting';
      values[1].textContent = s.head.join(' ') || 'Empty'; values[2].textContent = s.tail.join(' ') || 'Empty';
      values[3].textContent = byteCount(s.omitted); values[4].textContent = `${s.head.length + s.tail.length} / ${HEAD + TAIL} byte slots`;
      let ringPosition = 'Waiting for the head to fill';
      if (s.staged) ringPosition = 'Capture complete';
      else if (i === HEAD) ringPosition = `Pointer: next write at slot ${s.write}`;
      else if (i > HEAD) ringPosition = `Outline: ${current} in slot ${(i - HEAD - 1) % TAIL}. Pointer: next write at slot ${s.write}.`;
      values[5].textContent = ringPosition;
      root.dataset.streamStep = String(i); root.dataset.streamOmitted = String(s.omitted); root.dataset.streamTail = s.tail.join('');
      root.dataset.streamSeen = String(s.seen.length); root.dataset.streamStaged = String(s.staged);
      const center = s.staged ? 754 : i === 0 ? box[0] + box[2] / 2 : i <= HEAD ? 261 : ringX;
      // Explore mounts off-document. Center the opening box once the canvas has a width.
      if (i === 0 && !canvas.clientWidth) {
        const opening = new ResizeObserver(() => {
          if (!canvas.clientWidth) return;
          opening.disconnect();
          if (root.dataset.streamStep === '0') follow(center);
        });
        opening.observe(canvas);
      } else follow(center);
      if (!details.querySelector('.osi-accounting')) {
        const p = document.createElement('p'); p.className = 'osi-accounting';
        p.textContent = 'The adapter drains both pipes until both reach end-of-file or the capture deadline expires. It records which condition ended capture. Bytes read = retained head + retained tail + omitted middle. The payload buffers have their own capacity. The staged body also budgets for the omission notice, and its encoding adds status and framing. Pipe buffers and any separately authorized retained record have their own limits. Bytes and model tokens have different budgets.';
        details.append(p);
      }
    }
    function transition({from, to, onFrame}) {
      if (to !== from + 1) return;
      const staging = to === BYTES.length + 1;
      const head = to <= HEAD, channelX = to % 2 ? 65 : 145;
      const slot = head ? headValues[to - 1] : ringValues[(to - HEAD - 1) % TAIL];
      const end = staging ? [754, 160] : [Number(slot.getAttribute('x')), Number(slot.getAttribute('y')) - 5];
      const route = staging ? [[646, 160], [660, 160], end] : [[channelX, 139], [channelX, 172], [105, 209], [203, 209], [203, 78], [head ? 261 : 586, 78], [head ? 261 : 586, 145], end];
      const lengths = route.slice(1).map((p, i) => Math.hypot(p[0] - route[i][0], p[1] - route[i][1]));
      const total = lengths.reduce((a, b) => a + b, 0);
      packet.querySelector('text').textContent = staging ? 'copy' : BYTES[to - 1];
      packet.querySelector('rect').setAttribute('x', staging ? -22 : -9);
      packet.querySelector('rect').setAttribute('width', staging ? 44 : 18);
      packet.setAttribute('visibility', 'visible');
      onFrame(progress => {
        let distance = total * progress, index = 0;
        while (index < lengths.length - 1 && distance > lengths[index]) {distance -= lengths[index]; index++;}
        const f = lengths[index] ? distance / lengths[index] : 0, a = route[index], b = route[index + 1];
        const x = a[0] + (b[0] - a[0]) * f;
        packet.setAttribute('transform', `translate(${x} ${a[1] + (b[1] - a[1]) * f})`);
        follow(x);
        if (progress >= 1) packet.setAttribute('visibility', 'hidden');
      });
    }
    const __syncFocusGuard=s=>{const b=(s.getAttribute('viewBox')||'').trim().split(/[\s,]+/).map(Number);if(b.length!==4||!b[2]||!b[3])return;let g=s.querySelector(':scope>[data-mlsys-focus-guard]');if(!g){g=document.createElementNS('http://www.w3.org/2000/svg','path');g.setAttribute('fill','none');g.setAttribute('stroke','none');g.setAttribute('data-mlsys-focus','');g.setAttribute('data-mlsys-focus-guard','');s.append(g);}g.setAttribute('d',`M${(b[0]+b[2]*.1).toFixed(2)},${(b[1]+b[3]*.1).toFixed(2)}h${(b[2]*.8).toFixed(2)}v${(b[3]*.8).toFixed(2)}h-${(b[2]*.8).toFixed(2)}z`);};__syncFocusGuard(svg);
    const player = window.MLSysOriginalPlayer.create({root, outer: context.outer, layout: 'compact', title: 'How can capture stay bounded while a child keeps writing?', intro: 'Trace 16 output bytes through a 4-byte head buffer and an 8-byte tail ring to see how retained payload stays bounded and how much space the omission notice adds.', scope: 'Bounded stream capture of 16 ASCII bytes (A through P) alternating across stdout and stderr into a 4-byte head buffer and an 8-byte circular tail ring (12 payload slots total).', steps, render, transition});
    return player;
  };
})();
