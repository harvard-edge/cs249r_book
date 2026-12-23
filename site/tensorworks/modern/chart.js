// Bathymetric chart behind the existing side-trip route.
function chart(ctx) {
  const gradient = ctx.createLinearGradient(0, 0, 840, 600);
  gradient.addColorStop(0, "#13515e");
  gradient.addColorStop(1, "#071933");
  ctx.fillStyle = gradient;
  ctx.fillRect(0, 0, 840, 600);
  ctx.strokeStyle = "#6ecfe51f";
  ctx.lineWidth = 1;
  for (let i = 0; i < 840; i += 40) {
    ctx.beginPath();
    ctx.moveTo(i, 0);
    ctx.lineTo(i, 600);
    ctx.moveTo(0, i);
    ctx.lineTo(840, i);
    ctx.stroke();
  }
  for (const [x, y, r] of [
    [70, 83, 113],
    [768, 262, 99],
    [377, 277, 78],
    [214, 566, 148],
    [638, 541, 75],
    [530, -45, 116],
  ]) {
    for (let i = 12; i > 0; i--) {
      ctx.beginPath();
      for (let j = 0; j < 180; j++) {
        const a = (j * Math.PI) / 90;
        const d =
          r *
          (i * 0.122 +
            0.09 * Math.sin(5 * a + y) +
            0.14 * Math.sin(3 * a + x) +
            0.029 * Math.cos(a * 12 + i * 0.3));
        ctx.lineTo(x + 1.1 * d * Math.cos(a), y + 0.8 * d * Math.sin(a));
      }
      ctx.closePath();
      ctx.fillStyle = i === 7 ? "#14616b" : "#63eec308";
      ctx.fill();
      ctx.strokeStyle = i === 7 ? "#66ffda91" : "#68cacc44";
      ctx.stroke();
    }
  }
}
