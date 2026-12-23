// The corner sits half a tile behind the first machine. Cache the many
// little stepped edges so only the signal beacon needs painting each frame.
function garage(c, t, level) {
  const big = level >= 3,
    left = big ? 192 : 120,
    right = big ? 216 : 120;
  const key = big ? "factory" : "shed",
    dark = "#24334b",
    light = "#ffefb2";
  if (!garage[key]) {
    const img = document.createElement("canvas");
    img.width = 920;
    img.height = 460;
    const g = img.getContext("2d");
    g.translate(440, 220);
    function box(x, y, w, h, col) {
      g.fillStyle = col;
      g.fillRect(x, y, w, h);
    }
    for (const side of [-1, 1]) {
      const w = side < 0 ? left : right;
      const base = (u) => -120 + (side < 0 ? w - u : u);
      const sx = (u) => 2 * (side < 0 ? u - w : u);
      // u and v in two-pixel units, left-to-right along each wall.
      function r(x, y, a, b, col) {
        g.fillStyle = col;
        for (let i = x; i < x + a; i++)
          g.fillRect(sx(i), base(i) + y * 2, 2, 2 * b);
      }
      const wall = side < 0 ? "#ea8a54" : "#c55942",
        amber = side < 0 ? "#ffba72" : "#ee8958",
        rim = "#46637a";
      r(0, -4, w, 52, dark);
      for (let i = 0; i < w; i += 6) {
        r(i, 2, 6, 42, wall);
        r(i, 2, 1, 42, amber);
        r(i + 5, 2, 1, 42, side < 0 ? "#d46e4d" : "#aa4e40");
      }
      // Foundation, conduit and upper flashing
      r(0, 39, w, 8, dark);
      r(0, 40, w, 4, rim);
      r(0, 40, w, 1, "#88979b");
      r(0, 35, w, 3, "#834554");
      r(0, 35, w, 1, "#ffd074");
      r(0, 0, w, 6, "#953e3d");
      r(0, 0, w, 4, dark);
      r(0, 0, w, 2, rim);
      for (let i = 0; i < w; i += 24) {
        r(i, 41, 2, 2, "#26394d");
        r(i, 41, 1, 1, light);
        r(i + 4, 34, 2, 4, dark);
        r(i + 4, 34, 1, 3, "#76aab0");
      }
      // Mint glass, tree silhouettes and broken reflections
      function windowBay(x) {
        r(x - 1, 8, 22, 23, "#983f3a");
        r(x, 7, 21, 23, dark);
        r(x + 1, 8, 19, 20, "#557985");
        r(x + 2, 10, 17, 18, "#7bdad3");
        r(x + 2, 18, 17, 10, "#faffc7");
        for (let j = 0; j < 17; j++) {
          const h = [4, 6, 8, 6, 5, 3, 4, 3, 2, 3, 4, 6, 5, 4, 3, 4, 6][j];
          r(x + 2 + j, 28 - h, 1, h, "#6fbda1");
          r(x + 2 + j, 28 - Math.ceil(h / 2), 1, Math.ceil(h / 2), "#458580");
          if (j > 3 && j < 13) r(x + 2 + j, 22 - j, 1, 2, "#cbfff1");
        }
        r(x + 2, 10, 17, 1, "#4daab1");
        r(x + 1, 16, 19, 2, dark);
        r(x + 10, 8, 2, 21, dark);
        r(x + 10, 9, 1, 19, "#426074");
        r(x - 1, 29, 23, 2, "#753f44");
        r(x - 1, 28, 23, 1, "#ffe19a");
      }
      function vent(x) {
        r(x, 10, 18, 19, dark);
        r(x + 1, 11, 16, 17, "#879da2");
        r(x + 2, 12, 14, 15, dark);
        for (let j = 0; j < 5; j++) {
          r(x + 2, 12 + 3 * j, 14, 1, "#b4cbc6");
          r(x + 2, 13 + 3 * j, 14, 1, rim);
        }
        r(x + 15, 24, 1, 2, "#8afbe5");
      }
      function post(x) {
        r(x, 1, 5, 46, dark);
        r(x + 1, 2, 3, 42, rim);
        r(x + 1, 2, 1, 41, "#8dafb2");
        r(x, 31, 5, 3, dark);
        r(x + 1, 32, 3, 1, "#ffcf74");
        r(x, 42, 5, 4, dark);
        for (let j of [5, 28, 35]) r(x + 2, j, 1, 1, "#d6ddc6");
      }
      if (side < 0) {
        windowBay(9);
        windowBay(33);
        post(56);
        // Pegboard with an open-ended spanner, screwdrivers and a hammer
        r(65, 10, 44, 19, "#943e35");
        r(65, 9, 44, 18, dark);
        r(66, 10, 42, 16, "#754f50");
        for (let i = 67; i < 107; i += 3)
          for (let j = 11; j < 26; j += 3) r(i, j, 1, 1, "#423846");
        for (let [a, col] of [
          [70, "#b0e0da"],
          [80, "#ffca53"],
          [90, "#6fdedf"],
          [101, "#ff9365"],
        ]) {
          r(a - 1, 13, 4, 11, dark);
          r(a, 12, 2, 10, col);
          r(a, 12, 1, 6, light);
          if (a === 70) {
            r(a - 2, 13, 6, 3, col);
            r(a, 12, 2, 2, "#624047");
          }
          if (a === 90) r(a - 3, 13, 8, 3, col);
        }
        r(64, 27, 46, 3, dark);
        r(64, 27, 46, 1, "#ffc775");
        if (big) {
          post(113);
          vent(122);
          windowBay(145);
          vent(169);
        }
      } else {
        // Illuminated bitmap lettering
        const font = {
          T: "72222",
          E: "74647",
          N: "55755",
          S: "74717",
          O: "75557",
          R: "65655",
          W: "55575",
          K: "55655",
        };
        r(9, 8, 99, 19, "#76333c");
        r(8, 7, 99, 19, dark);
        r(9, 8, 97, 17, "#53757c");
        r(10, 9, 95, 15, "#14374b");
        [..."TENSORWORKS"].forEach((letter, i) => {
          [...font[letter]].forEach((n, y) => {
            for (let b = 0; b < 3; b++)
              if (+n & (4 >> b)) {
                r(14 + 8 * i + b * 2, 13 + y * 2, 2, 2, "#238c92");
                r(
                  14 + 8 * i + b * 2,
                  12 + y * 2,
                  2,
                  2,
                  i < 6 ? "#96ffe1" : "#ffe582",
                );
              }
          });
        });
        r(14 + 8 * 2 + 1, 14, 2, 2, "#96ffe1");
        r(14 + 8 * 2 + 3, 18, 2, 2, "#96ffe1");
        r(13, 27, 89, 1, "#ffac68");
        r(11, 11, 1, 1, light);
        r(103, 21, 1, 1, light);
        if (big) {
          post(112);
          vent(122);
          windowBay(145);
          windowBay(169);
          vent(190);
        }
      }
      post(0);
      post(w - 5);
      // Fascia and stepped top surface
      r(0, -5, w, 6, dark);
      r(0, -4, w, 3, "#e6523a");
      r(0, -4, w, 1, "#ff9062");
      for (let k = 0; k < 5; k++)
        r(
          0,
          -9 + k,
          w,
          1,
          ["#593349", "#ffcf84", "#ff9054", "#fc7544", "#f9663e"][k],
        );
      for (let k = 0; k < w; k += 24) r(k, -9, 2, 8, "#834550");
      if (side < 0) {
        // Slim banks of PV cells mounted just outside the roofline.
        for (let panel = 0; panel < (big ? 4 : 2); panel++) {
          const x = 13 + panel * 30;
          r(x + 3, -14, 2, 6, dark);
          r(x + 23, -14, 2, 6, dark);
          r(x, -25, 28, 15, dark);
          r(x + 1, -24, 26, 12, "#90c8dd");
          for (let a = 0; a < 4; a++)
            for (let b = 0; b < 2; b++) {
              r(x + 2 + 6 * a, -23 + 5 * b, 5, 4, "#3e558c");
              r(x + 2 + 6 * a, -23 + 5 * b, 5, 1, "#597fbc");
            }
        }
      }
      const end = side < 0 ? 0 : w,
        endX = sx(end),
        endY = base(end);
      for (let i = 0; i < 9; i++) {
        const x = endX + (side < 0 ? -i - 1 : i);
        box(x, endY - 18 + (i >> 1), 1, 113 - i, dark);
        if (i > 0 && i < 8) box(x, endY - 16 + (i >> 1), 1, 108 - i, "#405366");
      }
    }
    // Mast, radio receiver and cabling on the corner post
    box(-6, -163, 12, 43, dark);
    box(-4, -162, 4, 40, "#8fa8aa");
    box(-3, -188, 6, 26, dark);
    box(-1, -187, 2, 23, light);
    for (let y of [-179, -170]) {
      box(-18, y, 36, 4, dark);
      box(-16, y, 30, 1, "#d7e3d1");
    }
    box(-7, -195, 14, 10, dark);
    box(-4, -193, 8, 7, "#fb5939");
    box(-10, -151, 20, 13, dark);
    box(-8, -149, 16, 7, "#bdc7bb");
    box(2, -148, 4, 4, "#359895");
    garage[key] = img;
  }
  c.save();
  c.imageSmoothingEnabled = false;
  c.drawImage(garage[key], -440, -220);
  if (t % 2 < 0.8) {
    c.fillStyle = "#ffe97b";
    c.fillRect(-4, -193, 8, 5);
  }
  c.restore();
}
