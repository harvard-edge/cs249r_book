function hardware(c, kind, t, busy = 1, rank = 1) {
  c.save();
  const ink = "#1c263e",
    iron = "#374559",
    slate = "#526579",
    light = "#a7bcca",
    cream = "#fff6d6",
    cyan = "#5ef7f2",
    yellow = "#ffbf32",
    violet = "#ad8df8",
    green = "#54e1ae",
    red = "#f26953";
  const accent = {
    gpu: cyan,
    data: "#ff9740",
    cpu: yellow,
    power: green,
    net: violet,
    bot: red,
    agent: "#cd8bff",
  }[kind];
  const heat = busy > 0,
    pulse = (i = 0) => heat && Math.sin(t * 7 + i * 3.8) > 0.1;
  function rect(x, y, w, h, col) {
    c.fillStyle = col;
    c.fillRect(Math.round(x), Math.round(y), w, h);
  }
  function shape(col, ...pts) {
    c.beginPath();
    for (let i = 0; i < pts.length; i += 2)
      c.lineTo(Math.round(pts[i]), Math.round(pts[i + 1]));
    c.closePath();
    c.fillStyle = col;
    c.fill();
    c.strokeStyle = ink;
    c.lineWidth = 1.6;
    c.lineJoin = "round";
    c.stroke();
  }
  function deck(x, y, s, h, top, left, right) {
    const d = s / 2;
    shape(left, x - s, y - h, x, y + d - h, x, y + d, x - s, y);
    shape(right, x + s, y - h, x, y + d - h, x, y + d, x + s, y);
    shape(top, x - s, y - h, x, y - d - h, x + s, y - h, x, y + d - h);
  }
  function plane(side, s, top, fn) {
    c.save();
    if (side === 0) c.transform(1, 0.5, -1, 0.5, 0, top - s / 2);
    else c.transform(side, 0.5, 0, 1, -s * side, top);
    fn();
    c.restore();
  }
  function fan(x, y, r) {
    c.save();
    c.translate(x, y);
    rect(-r, -r, 2 * r, 2 * r, ink);
    rect(1 - r, 1 - r, 2 * r - 2, 2 * r - 2, slate);
    c.fillStyle = ink;
    c.beginPath();
    c.arc(0, 0, r - 1, 0, 7);
    c.fill();
    c.rotate(t * (heat ? 4 : 0));
    for (let i = 0; i < 5; i++) {
      c.rotate((2 * Math.PI) / 5);
      rect(1, -2, r - 3, 3, heat ? "#80bac5" : slate);
    }
    rect(-2, -2, 4, 4, heat ? cyan : light);
    c.restore();
  }
  const s = rank - 1;
  // Cast shadow, socket feet and color-coded upgrade tabs.
  c.save();
  c.globalAlpha = 0.23;
  shape(ink, -37, 1, 1, -19, 45, 0, 11, 21);
  c.restore();
  deck(0, -1, 37, 5, slate, iron, ink);
  deck(0, -6, 34, 3, light, slate, iron);
  plane(1, 34, -6, () => {
    for (let i = 0; i < rank; i++) rect(21 - i * 6, 0, 4, 3, accent);
  });
  if (kind === "gpu") {
    const h = 44 + 6 * s,
      y = -9 - h;
    deck(0, -9, 30, h, "#537887", "#205165", "#173344");
    plane(1, 30, y, () => {
      rect(2, 1, 26, h - 4, ink);
      rect(3, 3, 24, h - 9, "#103941");
      for (let i = 0; i < 4 + s; i++) {
        const j = i * 6 + 4;
        rect(4, j, 22, 5, "#11636d");
        rect(5, j, 12, 3, heat ? cyan : slate);
        rect(6, j, 10, 1, heat ? cream : iron);
        rect(21, j, 3, 3, pulse(i) ? yellow : green);
      }
      for (let i = 0; i < 6; i++) rect(5 + 4 * i, h - 13, 2, 6, ink);
      rect(3, h - 4, 24, 2, "#4095a3");
    });
    plane(-1, 30, y, () => {
      rect(2, 3, 26, h - 5, ink);
      for (let i = 0; i < 2; i++)
        fan(15, 12 + i * (20 + 5 * s), 10 + Math.floor(s / 2));
      rect(1, 0, 28, 2, cyan);
    });
    plane(0, 30, y, () => {
      rect(2, 2, 26, 26, "#2e5163");
      fan(15, 15, 12);
      rect(1, 28, 27, 1, cyan);
    });
  } else if (kind === "data") {
    const n = 3 + s,
      y = -9 - 10 * n;
    deck(0, -9, 32, n * 10, "#ffb04d", "#dd733b", "#994848");
    plane(1, 32, y, () => {
      rect(2, 2, 28, n * 10 - 3, ink);
      for (let i = 0; i < n; i++) {
        const j = i * 10 + 3;
        rect(3, j, 26, 7, slate);
        rect(3, j, 26, 2, light);
        rect(5, j + 3, 15, 3, ink);
        rect(24, j + 3, 3, 3, pulse(i) ? cream : yellow);
      }
    });
    plane(-1, 32, y, () => {
      rect(2, 1, 28, 4, "#ffae41");
      for (let i = 0; i < 5; i++) rect(5 + i * 5, 9, 3, n * 10 - 15, "#5b3a3b");
    });
    deck(0, y, 33, 5, "#ffd47a", "#ff9639", "#c96034");
    plane(0, 33, y - 5, () => {
      rect(2, 2, 29, 29, "#ffab41");
      rect(6, 6, 20, 20, ink);
      rect(8, 8, 16, 16, light);
      rect(10, 10, 12, 12, cream);
      rect(14, 14, 5, 5, iron);
      for (let i of [3, 28]) for (let j of [3, 28]) rect(i, j, 2, 2, iron);
    });
  } else if (kind === "cpu") {
    const h = 22 + 4 * s,
      y = -9 - h;
    deck(0, -9, 32, h, "#fff18e", "#fac438", "#ce7235");
    plane(1, 32, y, () => {
      rect(2, 2, 28, h - 4, iron);
      rect(4, 4, 24, h - 9, "#176372");
      for (let i = 0; i < 5; i++) {
        const p = heat
          ? Math.round(((h - 15) * (Math.sin(t * 4 + i) + 1)) / 2)
          : 0;
        rect(6 + i * 4, h - 8 - p, 3, p + 1, cyan);
      }
    });
    plane(-1, 32, y, () => {
      for (let i = 0; i < 6; i++) rect(i * 4 + 4, 4, 2, h - 10, ink);
    });
    deck(0, y, 26, 5, "#488a77", "#206265", iron);
    plane(0, 26, y - 5, () => {
      for (let i = 2; i < 24; i += 4) {
        rect(i, 0, 2, 26, cream);
        rect(0, i, 26, 2, cream);
      }
    });
    deck(0, y - 5, 19, 10, "#ffe379", yellow, "#d68b34");
    plane(0, 19, y - 15, () => {
      rect(3, 3, 13, 13, "#c5802c");
      rect(4, 4, 11, 11, cream);
      rect(6, 6, 7, 7, yellow);
    });
  } else if (kind === "power") {
    const y = -34 - s * 4;
    deck(0, -9, 33, -9 - y, "#9dfac3", green, "#269e93");
    plane(1, 33, y, () => {
      rect(3, 2, 27, -13 - y, ink);
      for (let i = 0; i < 5; i++)
        rect(5 + i * 5, 4, 3, -17 - y, i < 4 || pulse() ? green : slate);
    });
    plane(-1, 33, y, () => {
      for (let i = 0; i < 5; i++) rect(i * 5 + 5, 4, 3, -18 - y, iron);
    });
    for (let x of [-16, 0, 16]) {
      deck(x, y, 9, 13, light, iron, ink);
      for (let j = 0; j < 3; j++)
        deck(x, y - j * 5, 10, 2, "#c2ffd3", green, "#198681");
      deck(x, y - 13, 6, 4, cream, yellow, "#bd7030");
    }
    shape(
      "#fff883",
      -2,
      y - 37,
      -13,
      y - 21,
      -4,
      y - 21,
      -9,
      y - 8,
      9,
      y - 25,
      0,
      y - 25,
      6,
      y - 37,
    );
  } else if (kind === "net") {
    const y = -33 - 5 * s;
    deck(0, -9, 32, -9 - y, "#d4b6ff", violet, "#6654b3");
    for (let side of [-1, 1])
      plane(side, 32, y, () => {
        rect(2, 2, 28, -13 - y, ink);
        for (let i = 0; i < 4; i++) {
          rect(4 + i * 6, 6, 5, 7, slate);
          rect(4 + i * 6, 3, 4, 2, pulse(i) ? green : yellow);
        }
      });
    deck(0, y, 18, 8, "#9eafcb", "#6558bb", iron);
    for (let i = 0; i < rank; i++) {
      const x = (i - s / 2) * 12;
      rect(x - 2, y - 34, 5, 25, ink);
      rect(x - 1, y - 32, 2, 18, light);
      rect(x - 4, y - 36, 9, 8, ink);
      rect(x - 2, y - 35, 5, 5, pulse(i) ? cream : red);
    }
    if (heat)
      for (let a of [-1, 1])
        for (let j = 0; j < 2; j++) {
          c.strokeStyle = pulse(j) ? cream : violet;
          c.lineWidth = 3;
          c.beginPath();
          c.arc(
            a * s * 6,
            y - 32,
            10 + 6 * j,
            (a < 0 ? Math.PI : 0) - 0.8,
            (a < 0 ? Math.PI : 0) + 0.8,
          );
          c.stroke();
        }
  } else if (kind === "agent") {
    deck(0, -9, 32, 10, "#8467d7", "#6751b6", "#4a427e");
    deck(0, -19, 25, 4, "#e3b1fd", "#c680fa", "#a759da");
    deck(0, -23, 19, 1, "#5b4087", ink, ink);
    const y = -36 - 3 * Math.sin(t * 2.8),
      r = 22 + s * 2;
    c.save();
    c.shadowBlur = 16;
    c.shadowColor = "#edafff";
    deck(0, y, r, 23, "#eaaaff", "#b482fa", "#8057c8");
    c.restore();
    plane(1, r, y - 23, () => {
      rect(1, 2, r - 2, 18, ink);
      for (let x of [4, r - 8])
        rect(x, 6, 4, Math.sin(t * 2) > 0.965 ? 1 : 7, cyan);
      rect(r / 2 - 2, 15, 4, 2, cream);
    });
    plane(-1, r, y - 23, () => {
      rect(5, 5, r - 9, 13, "#6639a9");
      rect(8, 8, r - 15, 7, violet);
    });
    rect(-2, y - 42, 4, 10, ink);
    rect(-4, y - 45, 8, 7, pulse() ? cream : yellow);
  } else if (kind === "bot") {
    deck(0, -9, 30, 9, "#ffac80", red, "#a7474d");
    deck(0, -18, 20, 7, slate, iron, ink);
    const dx = heat ? Math.sin(t * 2) * 6 : 0;
    function beam(x, y, u, v) {
      c.lineCap = "round";
      for (let [w, col] of [
        [16, ink],
        [12, red],
        [5, "#ffaf7e"],
      ]) {
        c.beginPath();
        c.strokeStyle = col;
        c.lineWidth = w;
        c.moveTo(x, y);
        c.lineTo(u, v);
        c.stroke();
      }
    }
    beam(0, -24, 14 + dx, -56);
    beam(14 + dx, -56, -16 + dx, -46 + dx);
    for (let [x, y] of [
      [0, -24],
      [14 + dx, -56],
      [-16 + dx, -46 + dx],
    ]) {
      rect(x - 7, y - 7, 15, 15, ink);
      rect(x - 5, y - 5, 11, 11, light);
      rect(x - 3, y - 3, 7, 7, slate);
    }
    for (let a of [-1, 1]) {
      const x = -18 + dx + a * (pulse() ? 6 : 9),
        y = -40 + dx;
      rect(x, y, 5, 10, ink);
      rect(x + (a > 0 ? -3 : 3), y + 7, 5, 4, yellow);
    }
  }
  c.restore();
}
