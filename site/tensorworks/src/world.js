const $ = (id) => document.getElementById(id);
const world = $("scene"),
  c = world.getContext("2d", { alpha: false }),
  bg = document.createElement("canvas");
bg.width = 2900;
bg.height = 2080;
const land = bg.getContext("2d");
land.translate(1450, 860);
valley(land, 0);
const iso = (i, j) => [48 * (i - j), 24 * (i + j)];
const used = (i, j) => state.built.find((b) => b.i === i && b.j === j);
const valid = (i, j) =>
  i >= 0 &&
  j >= 0 &&
  i < (state.level < 3 ? 5 : 9) &&
  j < (state.level < 3 ? 5 : 8);
const mobile = () => innerWidth <= 760;
let flat = false,
  glow = null;
let scale = 1,
  ox = 0,
  oy = 0,
  hover = null,
  flares = [],
  focusTile = null;
function center() {
  const big = state.level >= 3;
  const h = innerHeight,
    w = innerWidth;
  const left = w > 760 ? Math.max(0, Math.min(220, w * 0.18)) : 0;
  scale = Math.max(
    0.43,
    Math.min(
      2,
      (w - left - 10) / (big ? 865 : 610),
      (h - (mobile() ? 235 : 195)) / (big ? 620 : 462),
    ),
  );
  ox = Math.round((w - left) / 2);
  oy = Math.round(h * (mobile() ? 0.54 : 0.47) - scale * (big ? 117 : 27));
}
function size() {
  world.width = innerWidth;
  world.height = innerHeight;
  center();
}
window.addEventListener("resize", size);
function zoom(f) {
  const next = Math.min(3, Math.max(0.42, scale * f)),
    ratio = next / scale;
  ox = innerWidth / 2 + (ox - innerWidth / 2) * ratio;
  oy = innerHeight / 2 + (oy - innerHeight / 2) * ratio;
  scale = next;
  bound();
}
function bound() {
  ox = Math.max(60 - 390 * scale, Math.min(innerWidth - 60 + 390 * scale, ox));
  oy = Math.max(50 - 330 * scale, Math.min(innerHeight - 30 + 125 * scale, oy));
}
function pos(x, y) {
  const a = (x - ox) / (96 * scale),
    b = (y - oy) / (48 * scale);
  return [Math.round(a + b), Math.round(b - a)];
}
function panel(x, y, w, h, color) {
  c.fillStyle = color;
  c.fillRect(Math.round(x), Math.round(y), w, h);
}
function poly(color, ...p) {
  c.beginPath();
  for (let n = 0; n < p.length; n += 2) c.lineTo(p[n], p[n + 1]);
  c.closePath();
  c.fillStyle = color;
  c.fill();
}
function diamond(x, y, r, color) {
  poly(color, x - r, y, x, y - r / 2, x + r, y, x, y + r / 2);
}
function block(x, y, r, h, top, l, rgt) {
  poly(l, x - r, y, x, y + r * 0.5, x, y + r * 0.5 - h, x - r, y - h);
  poly(rgt, x + r, y, x, y + r * 0.5, x, y + r * 0.5 - h, x + r, y - h);
  diamond(x, y - h, r, top);
}
function crate(x, y) {
  block(x, y, 16, 15, "#fbc268", "#c68241", "#975235");
  block(x, y - 15, 13, 2, "#d99045", "#ffcb75", "#77402a");
  panel(x - 10, y - 8, 6, 4, "#ffebad");
}
function worker(x, y, t, bot = false) {
  y = Math.round(y);
  x = Math.round(x);
  diamond(x, y + 1, 13, "#38465e55");
  const step = Math.sin(t * 11) * 1.8;
  const dark = "#19354b",
    accent = bot ? "#fb6659" : "#ffb739";
  panel(x - 6, y - 7 + step, 5, 8, dark);
  panel(x + 1, y - 7 - step, 5, 8, dark);
  y -= Math.round(Math.abs(step));
  panel(x - 7, y - 18, 14, 14, dark);
  panel(x - 5, y - 16, 10, 9, bot ? "#ed6052" : "#408092");
  panel(x - 9, y - 15 + step, 4, 8, accent);
  panel(x + 6, y - 15 - step, 4, 8, accent);
  panel(x - 8, y - 30, 16, 14, dark);
  panel(x - 6, y - 26, 12, 8, bot ? dark : "#f0ac73");
  for (let dx of [-2, 4]) panel(x + dx, y - 24, 2, 3, bot ? "#91fff8" : dark);
  panel(x - 9, y - 30, 18, 5, accent);
  panel(x - 6, y - 33, 12, 5, accent);
  panel(x - 4, y - 32, 6, 2, "#ffe694");
  if (bot) {
    panel(x - 1, y - 39, 2, 6, dark);
    panel(x - 2, y - 40, 4, 4, "#6af0ed");
  }
}
function truck(x, y) {
  c.save();
  c.translate(x, y);
  poly("#35464c55", -63, -12, -8, -38, 65, 0, 9, 30);
  for (let dx of [-39, -8, 20]) {
    let yy = dx / 2 + 12;
    panel(dx - 7, yy - 8, 14, 13, "#243042");
    panel(dx - 3, yy - 5, 6, 7, "#97a6ad");
  }
  block(-15, -7, 36, 36, "#fff1cb", "#d5d5c8", "#94abb1");
  block(20, 10, 24, 28, "#ffca55", "#dc6836", "#b84629");
  block(20, 0, 24, 10, "#f58039", "#416274", "#284258");
  block(20, -10, 24, 5, "#ffad3c", "#ed7839", "#ab492e");
  panel(30, 12, 7, 4, "#fff7a3");
  panel(40, 7, 5, 4, "#fff7a3");
  panel(-39, -26, 15, 11, "#246271");
  panel(-35, -24, 7, 7, "#46d7ae");
  c.restore();
}
function floor(t) {
  let big = state.level >= 3;
  for (let i = 0; i < (big ? 9 : 5); i++)
    for (let j = 0; j < (big ? 8 : 5); j++) {
      const [x, y] = iso(i, j);
      block(x, y + 12, 48, 12, "#6c7777", "#566571", "#39485a");
      diamond(x, y, 47, (i + j) % 2 ? "#bebfba" : "#c8c9c1");
      diamond(x, y - 1, 44, (i + j) % 2 ? "#c8cac0" : "#d3d3c5");
      for (let side of [-1, 1]) panel(x + side * 37, y, 3, 2, "#9a9d99");
      if (i === (big ? 8 : 4) || j === (big ? 7 : 4)) {
        for (let n = 0; n < 4; n++) {
          const dir = j === (big ? 7 : 4) ? -1 : 1;
          const dx = x + dir * (n * 11 + 6),
            dy = y + 19 - n * 5.5;
          poly(
            n % 2 ? "#f3be4f" : "#495667",
            dx - 4,
            dy,
            dx + 4,
            dy - 4 * dir,
            dx + 8,
            dy - 2 * dir,
            dx,
            dy + 2 * dir,
          );
        }
      }
      const target = hover && hover[0] === i && hover[1] === j;
      if (target || ((tool || moving) && !used(i, j))) {
        const legal = !used(i, j);
        diamond(
          x,
          y,
          46,
          target ? (legal ? "#24d9a3" : "#f4d265") : "#efffde66",
        );
        diamond(x, y, 40, target ? "#fff9db99" : "#d7e8d8");
        if (!target) {
          panel(x - 5, y - 1, 10, 2, "#99b6ad");
          panel(x - 1, y - 5, 2, 10, "#99b6ad");
        }
      }
    }
  const kind = tool || moving?.k || chosen?.k;
  if (state.level >= 3 && ["net", "gpu"].includes(kind)) {
    const sources = state.built.filter(
      (b) => b.k === (kind === "net" ? "gpu" : "net"),
    );
    for (let i = 0; i < 9; i++)
      for (let j = 0; j < 8; j++) {
        if (used(i, j) || !sources.some((b) => distance({ i, j }, b) <= 2))
          continue;
        const [x, y] = iso(i, j);
        diamond(x, y, 45, "#7042ad");
        diamond(x, y, 40, "#c6aff1");
        panel(x - 5, y - 1, 10, 2, "#674e96");
        panel(x - 1, y - 5, 2, 10, "#674e96");
      }
  }
  garage(c, t, state.level);
}
function flow(t) {
  const pipes = [
    ["data", "cpu"],
    ["cpu", "gpu"],
    ["gpu", "net"],
    ["net", "agent"],
    ["agent", "bot"],
  ];
  for (const [a, b] of pipes) {
    const from = state.built.filter((m) => m.k === (b === "net" ? b : a));
    if (!from.length) continue;
    for (const dest of state.built.filter(
      (m) => m.k === (b === "net" ? a : b),
    )) {
      const dist = (m) => Math.abs(m.i - dest.i) + Math.abs(m.j - dest.j);
      const src = from.reduce((p, m) => (dist(m) < dist(p) ? m : p));
      const p1 = iso(src.i, src.j),
        p2 = iso(dest.i, src.j),
        p3 = iso(dest.i, dest.j);
      c.beginPath();
      c.moveTo(...p1);
      c.lineTo(...p2);
      c.lineTo(...p3);
      c.lineJoin = "round";
      c.strokeStyle = b === "net" && dist(src) > 2 ? "#a84318" : "#475564";
      c.lineWidth = 11;
      c.stroke();
      c.strokeStyle = b === "net" && dist(src) > 2 ? "#db6926" : "#233849";
      c.lineWidth = 7;
      c.stroke();
      if (line.rate > 0) {
        c.save();
        c.setLineDash([7, 16]);
        c.lineDashOffset = -t * 34;
        c.lineWidth = 4;
        c.strokeStyle = b === "net" && dist(src) > 2 ? "#ff9d45" : "#60ffe7";
        c.stroke();
        c.restore();
      }
    }
  }
}
// Alpha masks allow the frontmost visible cabinet to win overlapping clicks.
const masks = new Map();
function hit(x, y) {
  const front = state.built.slice().sort((a, b) => b.i + b.j - a.i - a.j);
  for (const b of front) {
    const [u, v] = iso(b.i, b.j),
      dx = Math.floor((x - ox) / scale - u + 50),
      dy = Math.floor((y - oy) / scale - v + 100);
    if (dx < 0 || dy < 0 || dx >= 100 || dy >= 130) continue;
    const id = b.k + b.rank;
    if (!masks.has(id)) {
      const tmp = document.createElement("canvas");
      tmp.width = 100;
      tmp.height = 130;
      const m = tmp.getContext("2d");
      m.translate(50, 100);
      hardware(m, b.k, 0, 1, b.rank);
      masks.set(id, m.getImageData(0, 0, 100, 130).data);
    }
    if (masks.get(id)[4 * (dy * 100 + dx) + 3] > 120) return b;
  }
}
function guide() {
  if (state.cash < parts.gpu.cost) return;
  const cpu = state.built.find((b) => b.k === "cpu");
  if (!cpu) return;
  return [
    [1, 0],
    [0, 1],
    [-1, 0],
    [0, -1],
  ]
    .map(([x, y]) => [x + cpu.i, y + cpu.j])
    .find((pt) => valid(...pt) && !used(...pt));
}
function drawWorld(t) {
  c.imageSmoothingEnabled = false;
  c.fillStyle = "#91bb69";
  c.fillRect(0, 0, innerWidth, innerHeight);
  c.save();
  c.translate(Math.round(ox), Math.round(oy));
  c.scale(scale, scale);
  c.drawImage(bg, -1450, -860);
  // Tint only the landscape. Machines and placement previews retain their colors.
  const season = order(state.level).load;
  if (season) {
    c.fillStyle = season.bot
      ? "#defaff9e"
      : season.agent
        ? "#26365380"
        : "#19123aaa";
    c.fillRect(-1450, -860, 2900, 2080);
    if (!matchMedia("(prefers-reduced-motion: reduce)").matches) {
      c.fillStyle = season.bot
        ? "#ffffff"
        : season.agent
          ? "#cdeaff91"
          : "#ffe78d";
      for (let i = 0; i < 180; i++) {
        const x = ((i * 337) % 2600) - 1300 + Math.sin(t + i) * 10;
        const y =
          ((i * 113 + t * (season.bot ? 44 : season.agent ? 340 : 9)) % 1900) -
          830;
        c.fillRect(
          Math.round(x),
          Math.round(y),
          season.agent ? 2 : 4,
          season.agent ? 13 : 4,
        );
      }
    }
  }
  floor(t);
  flow(t);
  if (state.level < 3) {
    // Service path joining the loading bay to the road.
    for (let n = 0; n < 7; n++) {
      const [x, y] = iso(1.35, 4.96 + n * 0.53);
      diamond(x, y, 33, "#cba672");
      diamond(x, y - 2, 31, "#ecd09b");
    }
    for (const a of [
      [0.13, 5.48],
      [0.65, 5.48],
      [0.1, 6],
      [0.64, 6],
      [0.2, 6.62],
    ]) {
      const [x, y] = iso(...a);
      diamond(x + 4, y + 3, 20, "#365e4677");
      crate(x, y);
      if (a[0] === 0.13) crate(x, y - 17);
    }
    const [x, y] = iso(1.35, 5.1);
    if (line.rate > 0)
      for (
        let n = 0;
        n < Math.floor((state.shipped / order(state.level).units) * 5);
        n++
      )
        crate(x - n * 24, y + n * 12);
  }
  const truckI = -12 + ((t * 1.25 + 12.65) % 32);
  truck(...iso(truckI, 9));
  const things = state.built.map((b, n) => ({ ...b, n }));
  const walk = 1.5 + Math.sin(t * 0.6) * 1.4;
  things.push({ i: walk, j: 3.62, person: true });
  if (state.level >= 3)
    things.push({ i: 6.6, j: 3 + 2 * Math.cos(t * 0.44), person: true });
  if (state.level >= 5)
    for (let k = 0; k < 3; k++)
      things.push({
        i: 4 + 3.8 * Math.sin(t * 0.5 + k * 2),
        j: 7.45,
        person: true,
        bot: true,
      });
  if (hover && valid(...hover) && !used(...hover) && (tool || moving))
    things.push({
      i: hover[0],
      j: hover[1],
      k: tool || moving.k,
      ghost: true,
      rank: moving?.rank || 1,
    });
  things.sort((a, b) => a.i + a.j - b.i - b.j);
  for (const b of things) {
    const [x, y] = iso(b.i, b.j);
    if (flat && b.person) continue;
    if (b.person) {
      worker(x, y, t, b.bot);
      continue;
    }
    c.save();
    c.translate(x, y);
    if (b.ghost || (b.n !== undefined && state.built[b.n] === moving))
      c.globalAlpha = 0.57;
    if (
      b === glow ||
      (state.built[b.n] === glow && glow) ||
      (state.built[b.n] === chosen && chosen)
    )
      diamond(0, 0, 47, "#fff076");
    if (flat || tool || moving) {
      c.scale(0.53, 0.53);
      c.translate(0, 20);
    }
    const usage =
      b.k === "power"
        ? Math.min(1, line.used / line.supply)
        : Math.min(
            1,
            (line.rate * (line.need[b.k] || 1)) / Math.max(line.caps[b.k], 1),
          );
    hardware(c, b.k, t * usage, usage, b.rank);
    if (flat && scale < 0.8) {
      c.fillStyle = "#0b263e";
      c.fillRect(-34, -25, 68, 26);
      c.font = "bold 23px monospace";
      c.textAlign = "center";
      c.fillStyle = "white";
      c.fillText(b.k.toUpperCase(), 0, -5);
    }
    c.restore();
  }
  if (!flat && !tool && !moving && line.rate > 0) {
    const stages = Object.keys(line.need);
    for (let idx = 1; idx < stages.length; idx++) {
      const network = stages[idx] === "net";
      const from = state.built.filter(
        (b) => b.k === stages[network ? idx : idx - 1],
      );
      for (const b of state.built.filter(
        (b) => b.k === stages[network ? idx - 1 : idx],
      )) {
        const d = (m) => Math.abs(m.i - b.i) + Math.abs(m.j - b.j);
        const a = from.reduce((u, v) => (d(u) < d(v) ? u : v));
        const [x, y] = iso(a.i, a.j),
          [u, v] = iso(b.i, b.j),
          f = network
            ? 1 - ((t * 0.8 + idx * 0.19) % 1)
            : (t * 0.8 + idx * 0.19) % 1;
        const px = x + (u - x) * f,
          py = y + (v - y) * f - 45 - 24 * Math.sin(Math.PI * f);
        c.globalAlpha = Math.sin(Math.PI * f);
        diamond(px, py, 10, "#175069");
        diamond(px, py, 7, network && d(a) > 2 ? "#ffb35e" : "#50f8f2");
        diamond(px, py - 1, 4, "#f0ffec");
        c.globalAlpha = 1;
      }
    }
  }
  if (state.level === 1 && !state.built.some((m) => m.k === "gpu")) {
    const anchor = guide();
    if (anchor) {
      const [x, y] = iso(...anchor),
        dy = y - 18 + Math.sin(t * 4) * 4;
      diamond(x, y, 43, "#236c69");
      diamond(x, y, 38, "#84f8ce");
      poly("#223948", x - 13, dy - 14, x + 13, dy - 14, x, dy + 2);
      poly("#ffc74b", x - 9, dy - 12, x + 9, dy - 12, x, dy - 1);
    }
  }
  c.restore();
  // A single marker keeps a crowded shop readable. Remote links have
  // their own warning when the network limits delivery.
  if (
    !flat &&
    !chosen &&
    !tool &&
    !moving &&
    line.rate < order(state.level).pace &&
    line.rate > 0
  ) {
    const focus = line.power < 1 ? "power" : line.limit;
    const b =
      state.built.find(
        (m, i) => line.limit === "net" && focus === "net" && line.sites[i].far,
      ) || state.built.find((m) => m.k === focus);
    if (b) {
      const [x, y] = iso(b.i, b.j),
        u = ox + x * scale,
        v = oy + (y - 80) * scale + Math.sin(t * 3) * 2;
      c.fillStyle = "#203947";
      c.beginPath();
      c.arc(u, v, 11, 0, Math.PI * 2);
      c.fill();
      c.fillStyle = "#ffcd5b";
      c.beginPath();
      c.arc(u, v, 9, 0, Math.PI * 2);
      c.fill();
      c.fillStyle = "#203947";
      c.font = "900 14px system-ui";
      c.textAlign = "center";
      c.fillText("!", u, v + 5);
    }
  }
  c.font = "900 16px system-ui";
  c.textAlign = "center";
  c.lineWidth = 4;
  c.strokeStyle = "#1a3447";
  c.fillStyle = "#fff8cb";
  for (const f of flares) {
    const dy = (t - f.t) * 22,
      x = ox + f.x * scale,
      y = oy + (f.y - 64) * scale - dy;
    c.strokeText(f.msg, x, y);
    c.fillText(f.msg, x, y);
  }
  flares = flares.filter((f) => t - f.t < 1.6);
}
