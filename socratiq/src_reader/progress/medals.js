// The small dashboard SVG and the share card use the same paths. Keep the
// visual metaphor legible at 26px, with two inks for the larger print.
const ink = (d, width = 0) => ({d, width, accent: false});
const gold = (d, width = 0) => ({d, width, accent: true});
const circle = (x, y, r) => `M${x-r} ${y}a${r} ${r} 0 1 0 ${r*2} 0a${r} ${r} 0 1 0 ${-r*2} 0`;
const star = (x, y) => `M${x} ${y-36}q4 32 36 36q-32 4-36 36q-4-32-36-36q32-4 36-36Z`;

// A map lets unknown badge names fall back to the book without ever
// interpolating user data into markup or vector commands.
const symbols = new Map([
  ['First page', [
    ink('M5 64Q30 43 87 43V-46Q30-46 5-19ZM-5 64Q-30 43-87 43V-46Q-30-46-5-19Z'),
    gold('M5 82Q31 62 105 62V-32H96V52Q33 52 5 73ZM-5 82Q-31 62-105 62V-32H-96V52Q-33 52-5 73Z'),
    gold(star(0,-68)),
  ]],
  ['Curious', [
    gold('M34 34L81 81', 25), ink(circle(-21,-21,68), 16), gold(star(-21,-21)),
  ]],
  ['On a roll', [
    gold('M-21-111C35-79 43-39 38-10Q58-22 61-47C123 22 79 101 0 101C-70 101-105 40-69-19Q-61 5-49 7C-12-30-12-67-21-111Z'),
    ink('M0 89C-45 88-52 48-17 12Q-17 30-9 37Q9 19 7-11C58 48 38 89 0 89Z'),
  ]],
  ['In practice', [
    ink('M21-71A84 84 0 1 0 71-21 M8-38A49 49 0 1 0 38-8', 14),
    gold('M-8 8L67-67', 14), gold(circle(-8,8,14)), gold('M46-46L45-77L80-112L81-81L112-80L77-45Z'),
  ]],
  ['Second look', [
    ink('M-68-50A84 84 0 1 1-82 20', 16), ink('M-103-93L-103-21L-31-21Z'),
    gold('M-38 5L-9 33L44-27', 18),
  ]],
  ['Spaced out', [
    ink('M-79-72H79Q94-72 94-57V76Q94 91 79 91H-79Q-94 91-94 76V-57Q-94-72-79-72ZM-94-27H94', 15),
    gold('M-48-97V-54M48-97V-54', 18),
    gold(circle(-54,10,13) + circle(0,10,13) + circle(0,53,13) + circle(54,53,13)),
  ]],
  ['Connections', [
    ink('M-59 28L-16-48M16-48L59 28M-39 55H39', 15),
    gold(circle(0,-75,28) + circle(-70,55,28) + circle(70,55,28)),
  ]],
  ['Comeback', [
    gold('M-54 24A54 54 0 0 1 54 24Z'),
    gold('M0-95V-63M-78-58L-56-36M78-58L56-36M-104-6L-86 0M104-6L86 0', 15),
    ink('M-99 41H99M-58 77H58', 16),
  ]],
  ['Deep practice', [
    ink('M-101-39L0-94L101-39L0 15Z'),
    gold('M-96 4L0 56L96 4M-96 45L0 97L96 45', 16),
  ]],
]);

const paths = name => symbols.get(name) || symbols.get('First page');

export function medalIcon(name) {
  const svgNS = 'http://www.w3.org/2000/svg';
  const svg = document.createElementNS(svgNS, 'svg');
  svg.setAttribute('viewBox', '-120 -120 240 240');
  svg.setAttribute('width', '26');
  svg.setAttribute('height', '26');
  svg.setAttribute('aria-hidden', 'true');
  svg.setAttribute('stroke-linecap', 'round');
  svg.setAttribute('stroke-linejoin', 'round');
  for (const {d, width, accent} of paths(name)) {
    const path = document.createElementNS(svgNS, 'path');
    path.setAttribute('d', d);
    path.setAttribute('fill', width ? 'none' : 'currentColor');
    if (width) {
      path.setAttribute('stroke', 'currentColor');
      path.setAttribute('stroke-width', String(width));
    }
    if (accent) path.setAttribute('opacity', '.78');
    svg.append(path);
  }
  return svg;
}

export function drawMedal(ctx, name, accentColor, inkColor) {
  ctx.save();
  ctx.lineCap = ctx.lineJoin = 'round';
  for (const {d, width, accent} of paths(name)) {
    const path = new Path2D(d);
    ctx.fillStyle = ctx.strokeStyle = accent ? accentColor : inkColor;
    if (width) {
      ctx.lineWidth = width;
      ctx.stroke(path);
    } else {
      ctx.fill(path);
    }
  }
  ctx.restore();
}
