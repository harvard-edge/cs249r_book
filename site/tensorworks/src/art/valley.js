// A seeded landscape painted once into the world layer.
function valley(c, t) {
  let seed = 1704;
  const rand = () =>
    (seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0) / 4294967296;
  const pick = (a) => a[Math.floor(rand() * a.length)];
  const px = (n) => Math.round(n / 3) * 3;
  const point = (i, j) => [(i - j) * 48, (i + j) * 24];
  function r(x, y, w, h, col) {
    c.fillStyle = col;
    c.fillRect(px(x), px(y), px(w), px(h));
  }
  function oval(x, y, w, h, col) {
    for (let dy = -h + 1; dy < h; dy += 3) {
      let dx = w * Math.sqrt(1 - (dy / h) ** 2);
      r(x - dx, y + dy, dx * 2, 3, col);
    }
  }
  function slab(i, j, w, h, col) {
    let [x, y] = point(i, j);
    for (let a = 0; a < w + h; a += 0.12499) {
      let l = Math.max(-a, a - 2 * h),
        u = Math.min(a, 2 * w - a);
      r(x + l * 48, y + a * 24, Math.max(3, (u - l) * 48), 3, col);
    }
  }
  r(-1500, -900, 3000, 2200, "#a5cc70");
  for (let a = 0; a < 595; a++) {
    let x = rand() * 3000 - 1500,
      y = rand() * 2200 - 900,
      col = pick(["#aed173", "#b4d57a", "#9ac86c", "#96c469", "#a8cf74"]);
    for (let j = 0; j < 9; j++)
      oval(
        x + rand() * 140,
        y + rand() * 56,
        rand() * 73 + 18,
        rand() * 25 + 8,
        col,
      );
  }
  for (let a = 0; a < 13800; a++) {
    let x = rand() * 3000 - 1500,
      y = rand() * 2200 - 900,
      col = pick(["#86b960", "#bedc84", "#d0df86", "#7ab265"]);
    r(x, y, rand() * 8 + 3, 3, col);
    if (rand() < 0.28) {
      r(x + 3, y - 3, 3, 3, col);
      r(x + 9, y - 6, 3, 6, col);
    }
  }
  for (let j = -37; j < 47; j++) {
    slab(10.05, j, 5.05, 1.2, "#72ad70");
  }
  // Riverbanks shaded in strata. Vary the width along the river.
  function bank(j) {
    return 10.52 + 0.38 * Math.sin(j * 0.56) + 0.23 * Math.cos(j * 1.6);
  }
  function far(j) {
    return 14.36 + 0.45 * Math.sin(j * 0.48 + 0.6) + 0.2 * Math.sin(j * 1.2);
  }
  // Sample vertical land and water transitions at each screen column.
  for (let x = -1500; x < 1500; x += 3) {
    let i1 = 10.5,
      i2 = 14;
    for (let k = 0; k < 6; k++) {
      i1 = bank(i1 - x / 48);
      i2 = far(i2 - x / 48);
    }
    let a = i1 * 48 - x / 2,
      b = i2 * 48 - x / 2,
      Q = rand();
    r(x, a - 13, 3, b - a + 25, "#98c568");
    r(x, a - 9, 3, b - a + 16, "#b9d477");
    r(x, a - 5, 3, b - a + 10, "#f9df91");
    r(x, a, 3, b - a, "#ba8254");
    r(x, a + 6, 3, b - a - 8, "#99624d");
    r(x, a + 11, 3, b - a - 16, "#754c46");
    r(x, a + 18, 3, b - a - 24, "#c9f3d9");
    r(x, a + 22 + Q * 3, 3, b - a - 34, "#6ddacf");
    r(x, a + 30 + Q * 4, 3, b - a - 51, "#40c1c9");
    r(x, a + 42 + Q * 4, 3, b - a - 71, "#389fd2");
    if (Q < 0.35) r(x, a + 4, 3, 6, "#d49b61");
    if (Q < 0.45) r(x, a + 12, 3, 3, "#644542");
  }
  for (let a = 0; a < 1030; a++) {
    let j = rand() * 68 - 30,
      [x, y] = point(11.6 + rand() * 2.1, j);
    r(
      x,
      y,
      5 + rand() * 15,
      3,
      pick(["#66d6e2", "#99ebe8", "#318ac9", "#4ab4d9"]),
    );
  }
  for (let a = -30; a < 41; a += 0.5) slab(a, 8.22, 0.64, 1.54, "#80b867");
  for (let a = -30; a < 41; a += 0.5) slab(a, 8.31, 0.64, 1.39, "#ce9960");
  for (let a = -30; a < 41; a += 0.5) slab(a, 8.43, 0.64, 1.14, "#f1c57d");
  for (let a = 0; a < 1850; a++) {
    let [x, y] = point(
      rand() * 64 - 28,
      pick([8.74, 9.22]) + rand() * 0.22 - 0.11,
    );
    r(x, y, rand() * 16 + 3, 3, pick(["#e9b972", "#dca96a", "#ffd98b"]));
  }
  for (let a = 10; a < 15; a += 0.5) slab(a, 8.17, 0.6, 1.68, "#593f42");
  for (let a = 10; a < 15; a += 0.25) {
    slab(a, 8.22, 0.23, 1.5, pick(["#c7804e", "#df985d", "#e8a664"]));
    slab(a, 8.23, 0.08, 1.5, "#f9c67d");
  }
  for (let a = 10; a <= 15; a += 1)
    for (let j of [8.24, 9.76]) {
      let [x, y] = point(a, j);
      r(x - 5, y - 13, 12, 20, "#70483a");
      r(x - 5, y - 13, 6, 18, "#a26842");
      oval(x, y - 14, 8, 4, "#f3c38c");
    }
  function pine(x, y, k, p) {
    const [d, m, b, h] = p;
    let w = px(23 * k);
    r(x - 5, y - 23, 10, 24, "#614746");
    r(x - 5, y - 23, 4, 21, "#a36e45");
    for (let level = 0; level < 3; level++) {
      let radius = w * (1 - level * 0.2),
        bottom = y - k * (13 + 18 * level),
        height = k * (35 - level * 3);
      for (let dy = 0; dy <= height; dy += 3) {
        let size = px((dy / height) * radius) + 1.5;
        if (dy > height * 0.85) size *= 0.78;
        r(x - size, bottom - height + dy, size * 2, 3, d);
        if (dy < height * 0.79)
          r(x - size, bottom - height + dy, size * 1.4, 3, m);
        if (dy < height * 0.66)
          r(x - size, bottom - height + dy, size * 0.69 + 2, 3, b);
        if (dy < height * 0.36) r(x - size, bottom - height + dy, 3, 3, h);
      }
    }
  }
  function oak(x, y, s) {
    r(x - 6, y - 40 * s, 12, 40 * s, "#824c3e");
    r(x - 6, y - 40 * s, 5, 40 * s, "#b57047");
    for (let [a, b, k] of [
      [3, -30, 23],
      [-12, -40, 20],
      [14, -45, 18],
      [-3, -58, 20],
    ]) {
      let X = x + a * s,
        Y = y + b * s;
      oval(X, Y, k * s, k * 0.9 * s, "#bc6238");
      oval(X - 4, Y - 4, k * 0.85 * s, k * 0.74 * s, "#f08b39");
      oval(X - 7, Y - 8, k * 0.65 * s, k * 0.5 * s, "#ffb543");
      r(X - 11, Y - 14, 7, 4, "#ffe088");
    }
  }
  function stone(x, y, k) {
    oval(x, y - 3, k, 0.58 * k, "#617579");
    oval(x - 3, y - 6, k * 0.78, k * 0.48, "#a8b8ac");
    oval(x - 6, y - 9, k * 0.47, k * 0.26, "#e5dac0");
  }
  let stuff = [];
  for (let i = -36; i <= 42; i += 0.78)
    for (let j = -36; j <= 42; j += 0.78) {
      let u = i + rand() * 0.7,
        v = j + rand() * 0.7;
      let [x, y] = point(u, v);
      if (
        x < -1500 ||
        x > 1500 ||
        y < -900 ||
        y > 1380 ||
        (u > bank(v) - 0.34 && u < far(v) + 0.3) ||
        Math.abs(v - 9) < 1.17 ||
        (v > 9 && v < 11.41)
      )
        continue;
      const near = u > -0.85 && u < 10.05 && v > -0.85 && v < 8.35;
      const edge = u > -2.5 && u < 11 && v > -2.5 && v < 11.9;
      let d = rand();
      if (
        !near &&
        d < (edge ? 0.19 : 0.48 + 0.24 * Math.sin(0.8 * u) * Math.cos(0.52 * v))
      ) {
        let k = 0.72 + rand() * 0.63;
        stuff.push({ x, y, k, type: pick([0, 0, 0, 0, 0, 1, 2]) });
      } else if (!near && rand() < 0.27) {
        const color = pick(["#fff9cb", "#ffd455", "#fff6df", "#fab576"]);
        for (let b = 0; b < 6; b++) {
          let ax = x + rand() * 35 - 16,
            ay = y + rand() * 19 - 8;
          r(ax, ay, 3, 6, "#649b58");
          r(ax - 1, ay - 1, 5, 4, color);
        }
      }
    }
  const palettes = [
    ["#245e53", "#318363", "#59a460", "#a1cb68"],
    ["#22585b", "#277063", "#448b63", "#80ba65"],
    ["#387050", "#579653", "#7fba59", "#c8da6f"],
  ];
  stuff.sort((a, b) => a.y - b.y);
  for (let { x, y, k, type } of stuff) oval(x + 8, y, 22 * k, 8 * k, "#72a35b");
  for (let { x, y, k, type } of stuff) {
    if (type === 0) pine(x, y, k, pick(palettes));
    else if (type === 1) oak(x, y, k);
    else stone(x, y, k * 17);
  }
}
