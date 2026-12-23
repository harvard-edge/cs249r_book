const view = Island.create(world);
function hit(x, y) {
  return view.hit(x, y);
}
function drawWorld(t) {
  c.clearRect(0, 0, innerWidth, innerHeight);
  const anchor =
    state.level === 1 && !state.built.some((b) => b.k === "gpu") && guide();
  const targetTile = hover && valid(...hover) && !used(...hover) ? hover : null;
  view.render({
    state,
    load: order(state.level).load,
    line,
    flat,
    tool,
    chosen,
    moving,
    glow,
    scale,
    ox,
    oy,
    t,
    anchor,
    targetTile,
    fast: fastTiles(),
  });
  drawCpuTag(anchor);
  if (anchor && (!tool || tool === "gpu")) {
    const [x, y] = iso(...anchor);
    c.save();
    c.translate(ox + x * scale, oy + y * scale - 9 + Math.sin(t * 4) * 4);
    c.strokeStyle = "#083033";
    c.lineJoin = "round";
    c.lineWidth = 4;
    c.fillStyle = "#ffda69";
    c.beginPath();
    c.moveTo(-12, -17);
    c.lineTo(0, -11);
    c.lineTo(12, -17);
    c.lineTo(12, -9);
    c.lineTo(0, 0);
    c.lineTo(-12, -9);
    c.closePath();
    c.stroke();
    c.fill();
    c.restore();
  }
  if (flat) {
    c.textAlign = "center";
    c.font = "bold " + Math.max(9, Math.min(16, scale * 19)) + "px system-ui";
    for (const b of state.built) {
      const [x, y] = iso(b.i, b.j),
        label = b.k.toUpperCase(),
        w = c.measureText(label).width + 5;
      c.fillStyle = "#102539";
      c.fillRect(ox + x * scale - w / 2, oy + y * scale - 10, w, 18);
      c.fillStyle = "#fff";
      c.fillText(label, ox + x * scale, oy + y * scale + 3);
    }
  }
  feedback(t);
}
