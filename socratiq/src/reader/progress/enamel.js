// Enamel-pin SVG badge and milestone shield renderer for chapter awards, collection
// milestones, habit badges, and downloadable social-share PNG cards.
import {parts, volumes} from './catalog.mjs';
import {motifs1} from './motifs1.js';
import {motifs2} from './motifs2.js';
import {motifs3} from './motifs3.js';
import {motifs4} from './motifs4.js';

const artwork = new Map([
  ['vol1', motifs1], ['vol2', motifs2], ['vol3', motifs3], ['vol4', motifs4],
]);

export function accentFor(volume) {
  return volumes.get(volume)?.color ?? '#28516c';
}

const hexagon =
  'M-5 -46Q0 -49 5 -46L37 -28Q42 -25 42 -20V20Q42 25 37 28L5 46Q0 49 -5 46L-37 28Q-42 25 -42 20V-20Q-42 -25 -37 -28Z';
const circle = 'M0 -46A46 46 0 1 1 0 46A46 46 0 1 1 0 -46Z';
const shield = 'M0 -46Q17 -37 42 -36V-5Q42 28 0 48Q-42 28 -42 -5V-36Q-17 -37 0 -46Z';
const enamel = {ink: '#142134', paper: '#fff9e5', gold: '#ffcb60', sky: '#9edcf4'};
const pewter = {ink: '#606469', paper: '#fff', gold: '#d8d8d8', sky: '#e6e6e6'};

function disc(c, x, y, r, fill, stroke, w = 1) {
  c.beginPath();
  c.arc(x, y, r, 0, Math.PI * 2);
  if (fill) {
    c.fillStyle = fill;
    c.fill();
  }
  if (stroke) {
    c.strokeStyle = stroke;
    c.lineWidth = w;
    c.stroke();
  }
}

// Coordinates are centered on a 100-unit square. Keep progress pins outside
// the clipped face so chapter artwork remains untouched after each upgrade.
export function drawAward(c, size, badge, volume) {
  const locked = badge.earned === false;
  const {ink, paper, gold, sky} = locked ? pewter : enamel;
  const kind = badge.kind || 'habit';
  const col = locked ? '#a8a8a8' : kind === 'series' ? '#1c2d47' : accentFor(volume);
  const edition = volumes.get(volume);
  const detail = size >= 56;
  c.save();
  c.translate(size / 2, size / 2);
  c.scale(size / 100, size / 100);
  c.lineJoin = c.lineCap = 'round';
  function path(d, fill, line, w = 3) {
    const p = new Path2D(d);
    if (fill) {
      c.fillStyle = fill;
      c.fill(p);
    }
    if (line) {
      c.lineWidth = w;
      c.strokeStyle = line;
      c.stroke(p);
    }
    return p;
  }
  function grad(...colors) {
    const g = c.createLinearGradient(-12, -41, 12, 40);
    colors.forEach((h, i) => g.addColorStop(i / (colors.length - 1), h));
    return g;
  }
  const frame = kind === 'chapter' ? hexagon : kind === 'habit' ? circle : shield;
  path(frame, locked ? gold : grad('#fff0a3', '#ce7923', '#ffdb79'), ink, 3);
  c.save();
  c.scale(0.9, 0.9);
  c.clip(path(frame, col, ink, 2));
  if (!locked) path(frame, grad('#ffffff4a', '#ffffff00', '#040e2e99'));
  if (detail && !locked) {
    path(
      'M-48 -2L-30 -2L-19 -13H0M48 12H31L19 24H6M-48 19H-34L-21 32H-10M49 -17H33L23 -27H14',
      null,
      '#ffffff55',
      1.3,
    );
    for (const [x, y] of [
      [-30, -2],
      [31, 12],
      [-21, 32],
      [23, -27],
    ])
      disc(c, x, y, 2, paper);
  }
  function spark(x, y, r) {
    c.save();
    c.translate(x, y);
    c.scale(r / 10, r / 10);
    path('M0 -10Q1 -1 10 0Q1 1 0 10Q-1 1 -10 0Q-1 -1 0 -10', gold);
    c.restore();
  }
  if (detail && !locked && badge.name !== 'Comeback') {
    spark(-26, -22, 5);
    spark(28, -10, 4);
    spark(15, 29, 3);
  }
  const outline = detail ? 3 : 4;
  function shape(d, fill) {
    path(d, fill, ink, outline);
  }
  function line(d, color = ink, w = 3) {
    path(d, null, color, w);
  }
  function book() {
    shape('M-30 -15L0 -10L30 -15V21L0 26L-30 21Z', gold);
    shape('M-26 -21Q-12 -24 0 -15Q12 -24 26 -21V15Q12 13 0 21Q-12 13 -26 15Z', paper);
    line('M0 -15V20');
    path('M9 -18L17 -20V3L13 -1L9 4Z', col);
    if (detail) line('M-20 -12L-7 -9M-20 -5L-7 -2M-20 2L-12 4', ink, 2);
  }
  switch (kind === 'habit' ? badge.name : kind) {
    case 'chapter': {
      // Leave breathing room above the pins for wide or low illustrations.
      if (!locked && (badge.practiced || badge.revisited)) {
        c.translate(0, -3);
        c.scale(0.93, 0.93);
      }
      const motifs = artwork.get(volume);
      if (motifs && Object.hasOwn(motifs, badge.id)) {
        motifs[badge.id]({c, ink, paper, gold, sky, col, detail, shape, line, path, disc, spark});
      } else book();
      break;
    }
    case 'part': {
      // A ribbon bookmark crossing the book block.
      shape('M-22 -26H20V24H-22Q-28 21 -22 16Z', paper);
      shape('M-22 -26H20V15H-22Q-26 15 -26 20V-20Q-26 -26 -22 -26Z', sky);
      line('M-16 -25V14');
      shape('M-7 -26H11V5L2 -3L-7 5Z', gold);
      const number = parts(volume).findIndex(part => part.id === badge.id) + 1;
      if (number) {
        c.font = 'bold 18px system-ui';
        c.textAlign = 'center';
        c.textBaseline = 'middle';
        c.fillStyle = ink;
        c.fillText(String(number), 2, -13, 14);
      }
      break;
    }
    case 'volume': {
      // The volume number is public, fixed lettering from the palette.
      book();
      path('M-17 -12H17V12H-17Z', gold, ink, 2);
      c.font = 'bold 17px Georgia, serif';
      c.textAlign = 'center';
      c.textBaseline = 'middle';
      c.fillStyle = ink;
      c.fillText(edition?.numeral ?? 'V', 0, 1, 31);
      spark(0, -27, 7);
      break;
    }
    case 'series':
      for (const [i, editionColor] of [...volumes.values()].entries()) {
        c.save();
        c.translate(-21 + i * 14, 0);
        path('M-7 -14H7V21H-7Z', locked ? ink : editionColor.color, paper, 2);
        line('M-3 -7H3M-3 14H3', gold, 3);
        c.restore();
      }
      spark(0, -26, 10);
      break;
    case 'First page':
      book();
      spark(0, -27, 7);
      break;
    case 'Curious':
      line('M6 7L23 24', ink, 15);
      line('M6 7L23 24', gold, 8);
      disc(c, -6, -6, 21, paper, ink, outline);
      disc(c, -6, -6, 15, grad(sky, col), ink, 2);
      spark(-6, -6, 13);
      if (detail) line('M-17 -9Q-15 -15 -10 -17', paper, 2);
      break;
    case 'On a roll':
      shape(
        'M0 -33C1 -18 -16 -14 -15 -3L-22 -10C-36 16 -13 28 0 28C20 28 33 9 19 -14L14 -5Q14 -23 0 -33Z',
        gold,
      );
      path('M1 -6Q-3 2 -9 9C-18 29 18 30 10 9Z', paper);
      break;
    case 'In practice':
      shape('M-20 -23H20V27H-20Z', paper);
      shape('M-10 -28H10V-17H-10Z', gold);
      for (let y of [-7, 5, 17]) {
        line('M-12 ' + y + 'l3 3 6 -7', col, 4);
        line('M4 ' + y + 'h9');
      }
      break;
    case 'Second look':
      line('M-22 -7A23 23 0 1 1 -18 15', ink, 13);
      line('M-22 -7A23 23 0 1 1 -18 15', gold, 7);
      path('M-34 -9L-23 6L-10 -10Z', gold, ink, 2);
      line('M-9 1L-2 8L11 -7', paper, 7);
      break;
    case 'Spaced out':
      shape('M-27 -19H27V23H-27Z', paper);
      path('M-25 -17H25V-6H-25Z', gold);
      line('M-14 -25V-13M14 -25V-13', ink, 5);
      for (let [x, y] of [
        [-17, 2],
        [0, 2],
        [17, 2],
        [0, 15],
      ])
        disc(c, x, y, 5, col);
      break;
    case 'Connections':
      line('M0 -20L-21 13H21ZM0 -20V4L-21 13M0 4L21 13', paper, 5);
      for (let [x, y] of [
        [0, -20],
        [-21, 13],
        [21, 13],
      ])
        disc(c, x, y, 9, gold, ink, outline);
      disc(c, 0, 4, 7, sky, ink, outline);
      break;
    case 'Comeback':
      for (let i = -2; i <= 2; i++) {
        c.save();
        c.translate(0, 7);
        c.rotate(i * 0.6);
        line('M0 -25V-33', paper, 4);
        c.restore();
      }
      shape('M-20 9A20 20 0 0 1 20 9Z', gold);
      line('M-28 9H28M-17 17H17M-7 25H7', paper, 4);
      break;
    case 'Deep practice':
      for (let y of [12, -1, -14]) {
        c.save();
        c.translate(0, y);
        shape('M-29 0L0 -13L29 0L0 14Z', y === 12 ? sky : y === -1 ? paper : gold);
        c.restore();
      }
      if (detail) line('M-8 -14L0 -18L8 -14L0 -10Z', ink, 2);
      break;
    case 'Welcome back': {
      // open book
      shape('M-25 4 Q-12 -3 0 4 L0 25 Q-12 18 -25 25 Z', paper);
      shape('M0 4 Q12 -3 25 4 L25 25 Q12 18 0 25 Z', paper);
      line('M0 4 L0 25', ink, 2.5);
      line('M-19 11 Q-12 8 -5 11 M5 11 Q12 8 19 11', sky, 2.5);
      // return loop arrow
      line('M15 -1 C15 -27 -14 -27 -14 -9', ink, 8);
      line('M15 -1 C15 -27 -14 -27 -14 -9', gold, 5);
      path('M-22 -12 L-14 0 L-6 -12 Z', gold, ink, 2);
      spark(22, -22, 5);
      break;
    }

    case 'Debugged it': {
      // legs and antennae
      line('M-12 0 L-24 -7 M-13 10 L-26 10 M-11 19 L-22 27', paper, 3.5);
      line('M12 0 L24 -7 M13 10 L26 10 M11 19 L22 27', paper, 3.5);
      line('M-3 -22 L-9 -29 M3 -22 L9 -29', paper, 3);
      // body and head
      shape('M0 -13 C10 -13 14 -3 14 7 C14 19 7 25 0 25 C-7 25 -14 19 -14 7 C-14 -3 -10 -13 0 -13 Z', sky);
      disc(c, 0, -17, 7, ink, paper, 2);
      // fixed: check mark
      line('M-9 6 L-2 14 L11 -3', ink, 9);
      line('M-9 6 L-2 14 L11 -3', gold, 5);
      spark(22, -22, 5);
      break;
    }

    case 'Beyond the chapter': {
      // chapter page
      shape('M-25 -14 L3 -14 L3 26 L-25 26 Z', paper);
      line('M-19 -5 L-4 -5 M-19 3 L-9 3 M-19 11 L-12 11', sky, 3);
      // arrow escaping the page
      line('M-10 17 L17 -14', ink, 9);
      line('M-10 17 L17 -14', gold, 5.5);
      path('M26 -24 L9 -20 L21 -7 Z', gold, ink, 2);
      spark(-20, -23, 4);
      spark(25, 8, 3.5);
      break;
    }
    default:
      book();
  }
  c.restore();
  if (kind === 'chapter' && !locked) {
    if (badge.practiced) {
      disc(c, 29, 31, 14, gold, ink, 2.5);
      line('M22 31L27 36L36 26', ink, 4);
    }
    if (badge.revisited) {
      disc(c, -29, 31, 14, gold, ink, 2.5);
      path('M-29 20L-26 27L-18 28L-24 33L-22 41L-29 36L-36 41L-34 33L-40 28L-32 27Z', ink);
    }
  }
  c.restore();
}
