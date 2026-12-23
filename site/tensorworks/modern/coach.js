// Keep the first contract visible while there is room above the phone board.
function keepGoal() {
  return state.level === 1 && mobile() && innerHeight >= 740;
}
function gpuLesson() {
  const i = state.built.findIndex((b) => b.k === "gpu");
  if (i < 0) return "";
  const site = line.sites[i],
    base = parts.gpu.rate * state.built[i].rank;
  if (!site.linked)
    return "Move the GPU beside a CPU for free to increase its capacity.";
  return (
    "Beside a CPU, this GPU can process " +
    num(site.capacity) +
    " batches/s instead of " +
    num(base) +
    "."
  );
}
function coach(message, first, healthy, g) {
  $("pace").textContent = num(line.rate) + "/s · Goal " + g.pace + "/s";
  const ribbon = $("ribbon");
  const ready = first && !tool && !moving && !chosen && !paused && !state.prize;
  ribbon.classList.toggle("startBuild", !!ready);
  if (state.level !== 1) return message;
  $("area").textContent = "Photo studio";
  if ($("details").hidden && mobile())
    $("summary").textContent =
      Math.floor(state.shipped) + "/" + g.units + " batches";
  if (first && !moving && !chosen && (!tool || tool === "gpu")) {
    $("title").textContent = "Train a photo model";
    $("brief").textContent =
      "Process " +
      g.units +
      " batches of photos at " +
      g.pace +
      " or more batches per second.";
    if (ready) return "Select GPU · " + money(parts.gpu.cost) + "  →";
    if (
      tool === "gpu" &&
      !paused &&
      !(hover && valid(...hover) && !used(...hover))
    )
      return "Tap the mint tile · Cancel ×";
  } else if (
    healthy &&
    !state.prize &&
    state.built.filter((b) => b.k === "gpu").length === 1
  ) {
    $("brief").textContent = gpuLesson();
  }
  return message;
}
function drawCpuTag(anchor) {
  if (!anchor || flat || moving || chosen || (tool && tool !== "gpu")) return;
  const cpu = state.built.find((b) => b.k === "cpu");
  const [x, y] = iso(cpu.i, cpu.j);
  c.save();
  c.translate(ox + x * scale, oy + (y - 64) * scale - 14);
  c.fillStyle = "#102032";
  c.strokeStyle = "#ffae67";
  c.lineWidth = 1.5;
  c.beginPath();
  c.roundRect(-24, -12, 48, 24, 8);
  c.fill();
  c.stroke();
  c.fillStyle = "#fff";
  c.textAlign = "center";
  c.font = "700 13px Inter, sans-serif";
  c.fillText("CPU", 0, 5);
  c.restore();
}
function fastTiles() {
  const kind = tool || moving?.k || chosen?.k;
  if (state.level < 3 || !["net", "gpu"].includes(kind)) return [];
  const sources = state.built.filter(
    (b) => b.k === (kind === "net" ? "gpu" : "net"),
  );
  const tiles = [];
  for (let i = 0; valid(i, 0); i++)
    for (let j = 0; valid(i, j); j++) {
      if (!used(i, j) && sources.some((b) => distance(b, { i, j }) <= 2))
        tiles.push([i, j]);
    }
  return tiles;
}
