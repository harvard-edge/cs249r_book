// Draw to select: the reader draws a loop on the page, and the text inside it goes to a
// callback. toolbar.js uses it to add the text to the chat.

let active = false;
let canvas = null;
let ctx = null;
let path = [];
let onCaptured = null;

// Covers the window with a canvas until the reader finishes a loop or presses Escape.
// The callback is called only if some text was inside.
export function startDrawSelect(capturedCallback) {
  if (active) return;
  onCaptured = capturedCallback;
  _mount();
}

export function stopDrawSelect() {
  _unmount();
}

export function isDrawSelectActive() {
  return active;
}

function _mount() {
  active = true;
  canvas = document.createElement('canvas');
  canvas.id = 'socratiq-lasso-canvas';
  canvas.style.cssText = `
    position: fixed;
    inset: 0;
    width: 100vw;
    height: 100vh;
    z-index: 2147483646;
    cursor: crosshair;
    pointer-events: all;
  `;
  canvas.width = window.innerWidth;
  canvas.height = window.innerHeight;
  document.body.appendChild(canvas);

  ctx = canvas.getContext('2d');
  path = [];

  canvas.addEventListener('mousedown', _onStart);
  canvas.addEventListener('mousemove', _onMove);
  canvas.addEventListener('mouseup', _onEnd);
  canvas.addEventListener('touchstart', _onStart, { passive: false });
  canvas.addEventListener('touchmove', _onMove, { passive: false });
  canvas.addEventListener('touchend', _onEnd);
  document.addEventListener('keydown', _onKeyEscape);

  _drawHint();
}

function _unmount() {
  if (!canvas) return;
  canvas.removeEventListener('mousedown', _onStart);
  canvas.removeEventListener('mousemove', _onMove);
  canvas.removeEventListener('mouseup', _onEnd);
  canvas.removeEventListener('touchstart', _onStart);
  canvas.removeEventListener('touchmove', _onMove);
  canvas.removeEventListener('touchend', _onEnd);
  document.removeEventListener('keydown', _onKeyEscape);
  canvas.remove();
  canvas = null;
  ctx = null;
  path = [];
  active = false;
}

let drawing = false;

function _getPos(e) {
  if (e.touches) {
    return { x: e.touches[0].clientX, y: e.touches[0].clientY };
  }
  return { x: e.clientX, y: e.clientY };
}

function _onStart(e) {
  e.preventDefault();
  drawing = true;
  path = [];
  const pos = _getPos(e);
  path.push(pos);
  ctx.clearRect(0, 0, canvas.width, canvas.height);
}

function _onMove(e) {
  e.preventDefault();
  if (!drawing) return;
  const pos = _getPos(e);
  path.push(pos);
  _renderPath();
}

function _onEnd(e) {
  e.preventDefault();
  if (!drawing || path.length < 3) {
    drawing = false;
    return;
  }
  drawing = false;
  _closePath();
  const text = _extractTextInPath(path);
  _unmount();
  if (text && text.trim().length > 0 && onCaptured) {
    onCaptured(text.trim());
  }
}

function _onKeyEscape(e) {
  if (e.key === 'Escape') _unmount();
}

// A canvas cannot use CSS variables, so read the value of the one named in cssVarExpr.
function _resolveCanvasColor(cssVarExpr, fallback) {
  if (typeof document !== 'undefined' && typeof getComputedStyle === 'function') {
    const host = document.querySelector('#widget-chat-container, socratiq-widget') || document.documentElement;
    if (host) {
      const varMatch = cssVarExpr.match(/--[a-zA-Z0-9-]+/);
      if (varMatch) {
        const val = getComputedStyle(host).getPropertyValue(varMatch[0]).trim();
        if (val) return val;
      }
    }
  }
  return fallback;
}

function _renderPath() {
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  if (path.length < 2) return;

  ctx.beginPath();
  ctx.moveTo(path[0].x, path[0].y);
  for (let i = 1; i < path.length; i++) {
    ctx.lineTo(path[i].x, path[i].y);
  }
  ctx.strokeStyle = _resolveCanvasColor('var(--socratiq-accent, #8e1537)', '#8e1537');
  ctx.lineWidth = 2.5;
  ctx.lineCap = 'round';
  ctx.lineJoin = 'round';
  ctx.setLineDash([]);
  ctx.stroke();

  ctx.fillStyle = _resolveCanvasColor('var(--socratiq-accent-soft, rgba(142, 21, 55, 0.15))', 'rgba(142, 21, 55, 0.08)');
  ctx.fill();
}

function _closePath() {
  if (path.length < 2) return;
  ctx.beginPath();
  ctx.moveTo(path[0].x, path[0].y);
  for (let i = 1; i < path.length; i++) ctx.lineTo(path[i].x, path[i].y);
  ctx.closePath();
  ctx.strokeStyle = _resolveCanvasColor('var(--socratiq-accent, #8e1537)', '#8e1537');
  ctx.lineWidth = 2.5;
  ctx.stroke();
  ctx.fillStyle = _resolveCanvasColor('var(--socratiq-accent-soft, rgba(142, 21, 55, 0.15))', 'rgba(142, 21, 55, 0.15)');
  ctx.fill();
}

function _drawHint() {
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  const text = 'Draw a circle around anything — press Esc to cancel';
  const px = canvas.width / 2;
  const py = 36;
  ctx.font = '14px system-ui, sans-serif';
  ctx.textAlign = 'center';
  const tw = ctx.measureText(text).width;
  ctx.fillStyle = 'rgba(0,0,0,0.55)';
  ctx.beginPath();
  ctx.roundRect(px - tw / 2 - 14, py - 18, tw + 28, 30, 8);
  ctx.fill();
  ctx.fillStyle = '#fff';
  ctx.fillText(text, px, py);
}

// Ray casting: a point is inside if a line from it crosses the outline an odd number
// of times.
function _pointInPolygon(px, py, polygon) {
  let inside = false;
  for (let i = 0, j = polygon.length - 1; i < polygon.length; j = i++) {
    const xi = polygon[i].x, yi = polygon[i].y;
    const xj = polygon[j].x, yj = polygon[j].y;
    const intersect = ((yi > py) !== (yj > py)) &&
      (px < (xj - xi) * (py - yi) / (yj - yi) + xi);
    if (intersect) inside = !inside;
  }
  return inside;
}

// Approximate. A loop inside a large rectangle that misses these five points is not found.
function _rectIntersectsPolygon(rect, polygon) {
  // The corners and the center.
  const points = [
    { x: rect.left,  y: rect.top },
    { x: rect.right, y: rect.top },
    { x: rect.left,  y: rect.bottom },
    { x: rect.right, y: rect.bottom },
    { x: (rect.left + rect.right) / 2, y: (rect.top + rect.bottom) / 2 },
  ];
  return points.some(p => _pointInPolygon(p.x, p.y, polygon));
}

function _extractTextInPath(polygon) {
  const walker = document.createTreeWalker(
    document.body,
    NodeFilter.SHOW_TEXT,
    {
      acceptNode(node) {
        const p = node.parentElement;
        if (!p) return NodeFilter.FILTER_REJECT;
        const tag = p.tagName?.toLowerCase();
        // Skip elements without readable text, hidden elements and the widget itself.
        if (['script', 'style', 'noscript', 'svg'].includes(tag)) return NodeFilter.FILTER_REJECT;
        if (p.closest?.('socratiq-widget, #socratiq-reader, #widget-chat-container, #socratiq-more-dropdown, #socratiq-meditation-nudge, nav, header, footer, aside:not(.column-margin), form, button, input, select, textarea, mjx-assistive-mml, [data-sq-ui], [data-socratiq-ignore], .quiz-reveal, .callout-quiz-answer, details:not([open]), [hidden], [inert], [aria-hidden="true"]')) return NodeFilter.FILTER_REJECT;
        const cs = getComputedStyle(p);
        if (cs.display === 'none' || cs.visibility === 'hidden' || cs.opacity === '0') return NodeFilter.FILTER_REJECT;
        return NodeFilter.FILTER_ACCEPT;
      }
    }
  );

  const captured = [];
  let node;

  while ((node = walker.nextNode())) {
    const text = node.textContent;
    if (!text.trim()) continue;

    const range = document.createRange();
    range.selectNode(node);
    const rects = range.getClientRects();

    for (const rect of rects) {
      if (rect.width === 0 || rect.height === 0) continue;
      if (_rectIntersectsPolygon(rect, polygon)) {
        captured.push(text.trim());
        break; // One matching line is enough to add the whole text node.
      }
    }
  }

  const raw = captured.join(' ');
  return _cleanCapturedText(raw);
}

function _cleanCapturedText(text) {
  return text
    // Reference markers of the form {{ref:target:display:url}} are internal.
    .replace(/\{\{ref:[^}]*\}\}/g, '')
    .replace(/https?:\/\/\S+/g, '')
    // Close the gaps left by the removals.
    .replace(/\s{2,}/g, ' ')
    .trim();
}
