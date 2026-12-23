const key = "tensorworks.copper-valley.v1";
let canSave = true,
  baseline = null,
  conflict = false;
try {
  baseline = localStorage.getItem(key);
} catch {
  canSave = false;
}
let state = restore(baseline);
let previousView = snapshot(state, workshop(state));
let line = workshop(state),
  tool = null,
  chosen = null,
  moving = null,
  paused = false,
  speed = 1,
  sound = false,
  ac,
  toastTimer,
  dirty = true;
const money = (n) => "$" + Math.floor(n).toLocaleString("en-US");
const num = (n) => Number(n.toFixed(2));
let time = state.seconds;
// A side trip can run alongside the workshop in a different tab.
// Only merge stamps. Never replace a layout with a stale tab's copy.
function addStamp(game, id, decision) {
  if (game.stamps.includes(id)) return;
  game.stamps.push(id);
  game.cash += bounty;
  if (decision) game.finals[id] = decision;
}
function syncSave() {
  const raw = localStorage.getItem(key);
  if (raw === baseline) return;
  const other = restore(raw),
    original = restore(baseline);
  for (const id of other.stamps) {
    addStamp(original, id, other.finals[id]);
    addStamp(state, id, other.finals[id]);
  }
  baseline = raw;
  updateAtlas();
  if (JSON.stringify(original) !== JSON.stringify(other)) {
    conflict = true;
    $("reloadSave").hidden = false;
  }
}
window.addEventListener("storage", (e) => {
  if (e.key === key && canSave) syncSave();
});
$("reloadSave").onclick = () => location.reload();
function save(wonId) {
  if (!canSave) return;
  try {
    syncSave();
    let output = state;
    if (conflict) {
      if (typeof wonId !== "string") return;
      output = restore(baseline);
      addStamp(output, wonId, state.finals[wonId]);
    }
    const raw = JSON.stringify(output);
    localStorage.setItem(key, raw);
    baseline = raw;
  } catch {
    canSave = false;
    toast("Storage unavailable. Playing for this session.");
  }
}
function tone(hz, delay = 0) {
  if (!sound || !window.AudioContext) return;
  ac ??= new AudioContext();
  const o = ac.createOscillator(),
    v = ac.createGain(),
    a = ac.currentTime + delay;
  o.frequency.value = hz;
  o.type = "triangle";
  v.gain.setValueAtTime(0.065, a);
  v.gain.exponentialRampToValueAtTime(0.0001, a + 0.21);
  o.connect(v).connect(ac.destination);
  o.start(a);
  o.stop(a + 0.22);
}
function toast(m) {
  $("toast").textContent = m;
  $("toast").hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => ($("toast").hidden = true), 2450);
}
function sprite(canvas, k) {
  const ctx = canvas.getContext("2d");
  ctx.translate(45, 67);
  hardware(ctx, k, 0, 1, 1);
}
function shop() {
  $("shop").innerHTML = Object.entries(parts)
    .map(
      ([k, p], i) =>
        `<button data-k="${k}" aria-label="${p.name}" title="${p.desc}"><b>${i + 1}</b><canvas width="90" height="90"></canvas>${p.name}<span></span></button>`,
    )
    .join("");
  for (let b of $("shop").children) {
    sprite(b.querySelector("canvas"), b.dataset.k);
    b.onclick = () => pick(b.dataset.k);
  }
  const shelf = $("shop");
  const edge = () => {
    const end = shelf.scrollLeft + shelf.clientWidth >= shelf.scrollWidth - 2;
    shelf.dataset.scroll = end ? "back" : "more";
    $("more").textContent = end ? "‹" : "›";
    $("more").setAttribute(
      "aria-label",
      end ? "First equipment" : "More equipment",
    );
  };
  $("more").onclick = () => {
    shelf.scrollLeft = shelf.dataset.scroll === "back" ? 0 : shelf.scrollWidth;
    edge();
  };
  shelf.onscroll = edge;
  edge();
  sprite($("crest"), "gpu");
  $("crest").style.width = "40px";
}
function showPart(k) {
  const shelf = $("shop"),
    button = shelf.querySelector('[data-k="' + k + '"]');
  if (button) shelf.scrollLeft = button.offsetLeft - shelf.offsetLeft - 8;
}
function pick(k) {
  const p = parts[k];
  if (p.level > state.level) {
    toast(p.name + " unlocks at level " + p.level);
    return;
  }
  if (state.cash < p.cost) {
    toast(
      "Need " +
        money(Math.ceil(p.cost - state.cash)) +
        " more. Sell equipment for a full refund.",
    );
    return;
  }
  const same = tool === k;
  cancel();
  if (same) return;
  compact();
  tool = k;
  world.classList.add("place");
  tone(460);
  refresh();
}
function cancel() {
  tool = chosen = moving = null;
  world.classList.remove("place");
  $("pop").hidden = true;
  refresh();
}
function foldQuest(fold) {
  $("details").hidden = fold;
  $("fold").textContent = fold ? "+" : "−";
  $("heading").setAttribute("aria-expanded", String(!fold));
}
function compact() {
  if (mobile()) foldQuest(true);
}
function refresh() {
  dirty = true;
  const g = order(state.level);
  $("badge").textContent = "LV " + state.level;
  $("area").textContent = g.name;
  $("title").textContent = g.title;
  $("brief").textContent = g.brief;
  $("prize").textContent = money(g.prize);
  for (let b of $("shop").children) {
    const k = b.dataset.k,
      p = parts[k],
      locked = p.level > state.level;
    b.className = locked ? "lock" : tool === k ? "active" : "";
    b.setAttribute("aria-pressed", String(tool === k));
    b.querySelector("span").textContent = locked
      ? "LV " + p.level
      : money(p.cost);
  }
  status();
}
function status() {
  const g = order(state.level);
  const healthy = line.rate >= g.pace;
  const side = target(state);
  const missing = line.speeds.find(([k, v]) => v === 0)?.[0];
  const limits = line.speeds
    .filter(([, v]) => v === line.maximum)
    .map(([k]) => parts[k].name);
  let task = g.brief;
  if (healthy)
    task =
      "At this pace the shipment leaves in " +
      Math.ceil((g.units - state.shipped) / line.rate) +
      " game seconds.";
  else if (missing === "gpu" && state.built.some((b) => b.k === "gpu"))
    task =
      "Planning uses all the GPU slots. Add GPU capacity or reduce agent tiers.";
  else if (
    missing &&
    missing !== { 1: "gpu", 3: "net", 4: "agent", 5: "bot" }[state.level]
  )
    task = "Add " + parts[missing].name + " to get production moving.";
  else if (!missing) {
    if (line.power < 1)
      task =
        "Add generator capacity. Full power would bring the line to " +
        num(line.maximum) +
        "/s.";
    else if (limits.length > 1)
      task =
        limits.join(" + ") +
        " tie for slowest. Each needs more capacity or less work per batch.";
    else {
      // Try the policy that relieves this stage. It may overload another stage.
      const option = {
        agent: ["planner", "batch", "Group tool calls"],
        data: ["planner", "cache", "Cache reads"],
        bot: ["control", "remote", "Use remote control"],
        cpu: ["planner", "steady", "Use standard dispatch"],
        gpu: ["planner", "steady", "Use standard dispatch"],
        net: ["control", "local", "Use onboard control"],
      }[line.limit];
      const [field, mode, label] = option;
      const active = field === "planner" ? line.agents : line.caps.bot;
      const trial =
        active && state[field] !== mode
          ? workshop({ ...state, [field]: mode })
          : null;
      if (trial && num(trial.rate) > num(line.rate))
        task =
          label +
          " for " +
          num(trial.rate) +
          "/s. Tap " +
          (field === "planner" ? "an agent" : "an arm") +
          " to compare.";
      else if (line.limit === "net" && line.remote)
        task =
          "Distant GPUs use extra transfers. Preview a switch closer to the busiest racks.";
      else if (line.limit === "agent")
        task =
          "Preview an agent upgrade. Each tier also takes a GPU slot per second.";
      else if (line.limit === "bot")
        task = "Preview an arm beside an agent for a placement bonus.";
      else if (state.level >= 6 && ["data", "net"].includes(line.limit))
        task =
          "Each batch needs " +
          num(line.need[line.limit]) +
          " " +
          parts[line.limit].name +
          " slots. Preview an upgrade.";
      else
        task =
          "Tap " +
          parts[line.limit].name +
          " to preview an upgrade, or build another. Watch your power.";
    }
  }
  if (g.load && !healthy && !missing) task = g.brief;
  const short = missing && state.cash < parts[missing].cost;
  const last = lastChange();
  const redo = last?.action === "Undo";
  $("rewind").hidden = !last;
  $("rewind").title = redo ? "Redo last change (Z)" : "Undo last change (Z)";
  $("rewind").setAttribute(
    "aria-label",
    redo ? "Redo last change" : "Undo last change",
  );
  const glyph = redo ? "↷" : "↶";
  if ($("rewind").textContent !== glyph) $("rewind").textContent = glyph;
  if (short)
    task =
      parts[missing].name +
      " costs " +
      money(parts[missing].cost) +
      ". Tap a machine and sell it for a full refund.";
  const first =
    state.level === 1 && !state.built.some((m) => m.k === "gpu") && guide();
  const gpuCard = $("shop").querySelector('[data-k="gpu"]');
  gpuCard.classList.toggle("suggest", !!first && !tool);
  $("summary").textContent =
    $("details").hidden && mobile()
      ? side.name === "Standard"
        ? Math.floor(state.shipped) +
          "/" +
          g.units +
          " · " +
          num(line.rate) +
          "/" +
          g.pace +
          "/s"
        : (side.ok ? side.label : "Missed") +
          " · " +
          num(line.rate) +
          "/" +
          g.pace +
          "/s"
      : "";
  $("title").textContent = healthy
    ? state.level === 1
      ? "Training in progress"
      : g.title + " · On track"
    : g.title;
  $("brief").textContent = task;
  $("cash").textContent = money(state.cash);
  $("energy").textContent = line.used + " / " + line.supply;
  $("electric").className = line.used > line.supply ? "danger" : "";
  $("rate").textContent = num(line.rate) + "/s";
  $("count").textContent = Math.floor(state.shipped) + " / " + g.units;
  $("fill").style.width = (100 * state.shipped) / g.units + "%";
  $("pace").textContent = num(line.rate) + " / " + g.pace + "/s";
  $("pace").className = line.rate >= g.pace ? "" : "danger";
  $("extra").hidden = state.challenge === "standard";
  $("extra").textContent =
    side.name + " · " + (side.ok ? side.label + " · +$300" : "bonus missed");
  $("extra").className = "bar" + (side.ok ? "" : " danger");
  for (let b of $("shop").children)
    b.style.opacity =
      state.level >= parts[b.dataset.k].level &&
      state.cash < parts[b.dataset.k].cost
        ? ".78"
        : "1";
  const next = missing;
  let message = next
    ? "Add <b>" + parts[next].name + "</b> capacity to start production."
    : line.power < 1
      ? "<b>Power shortage</b> · Add generator capacity."
      : "Limited by <b>" + limits.join(" + ") + "</b> · Inspect flow ›";
  if (
    line.remote &&
    line.caps.net &&
    line.limit === "net" &&
    line.power === 1 &&
    limits.length === 1
  )
    message = "Distant GPU · <b>Extra switch traffic</b> · Inspect flow ›";
  if (healthy)
    message =
      "<b>✓ On track</b> · " +
      Math.ceil((g.units - state.shipped) / line.rate) +
      "s to delivery · Inspect flow ›";
  if (state.level === 1 && !line.rate && next === "gpu" && guide())
    message = "Choose the <b>GPU</b> below, then tap the mint tile.";
  if (tool) {
    const p = parts[tool];
    message =
      "<b>" +
      p.name +
      "</b> · " +
      (p.rate
        ? p.rate + "/s · " + p.power + " power"
        : "Adds " + -p.power + " power") +
      " · " +
      (first && tool === "gpu" ? "Tap the mint tile" : "Tap an empty tile") +
      " · Cancel ×";
  }
  if (tool === "net")
    message = "<b>Switch</b> · Use a violet tile near a GPU for a fast link.";
  if (tool === "gpu" && state.level >= 3)
    message = "<b>GPU</b> · Violet tiles have a fast switch link.";
  if (moving)
    message =
      "Moving <b>" + parts[moving.k].name + "</b> · Choose a free tile.";
  if (moving && ["net", "gpu"].includes(moving.k) && state.level >= 3)
    message = "Move onto a violet tile for a fast link.";
  if (hover && (tool || moving) && valid(...hover) && !used(...hover)) {
    const ghost = {
      k: tool || moving.k,
      rank: moving?.rank || 1,
      i: hover[0],
      j: hover[1],
    };
    const future = workshop({
      ...state,
      built: [...state.built.filter((b) => b !== moving), ghost],
    });
    message =
      "<b>" +
      parts[ghost.k].name +
      "</b> · " +
      num(line.rate) +
      " → " +
      num(future.rate) +
      "/s · Power " +
      future.used +
      "/" +
      future.supply +
      (state.level >= 3 && ["net", "gpu"].includes(ghost.k)
        ? future.remote
          ? " · " + future.remote + " remote"
          : " · Fast link"
        : "") +
      (future.sites.at(-1).linked ? " · +25% link" : "");
  }
  if (!mobile() && !tool && !moving && glow && state.built.includes(glow))
    message =
      "<b>" +
      parts[glow.k].name +
      "</b> · Tier " +
      glow.rank +
      " · Click to inspect";
  if (state.shipped >= g.units && line.rate < g.pace && !tool && !moving)
    message =
      "Order filled · Need <b>" +
      g.pace +
      "/s</b> · Check " +
      (line.power < 1 ? "power" : limits.join(" + ")) +
      " ›";
  if (side.budget && (tool || moving)) message += " · Cap " + side.budget;
  if (paused && !moving && !tool)
    message =
      side.deadline && !state.elapsed
        ? "<b>Rush</b> · " +
          (healthy ? "Ready" : num(line.rate) + "/" + g.pace + "/s") +
          " · Tap ▶ to start"
        : "<b>Paused</b> · Tap ▶ to resume";
  if (short && !moving && !tool && !chosen) {
    const recover = last && !redo && refund(last.from) >= parts[missing].cost;
    message =
      parts[missing].name +
      " costs " +
      money(parts[missing].cost) +
      " · " +
      (recover ? "Tap ↶ to undo" : "Sell a machine for a full refund");
  }
  if ($("upgrade") && !$("pop").hidden && chosen) {
    const btn = $("upgrade"),
      cost = upgradeCost(chosen);
    // Keep a stable click target between pointer down and pointer up.
    const unavailable = state.cash < cost;
    if (btn.disabled !== unavailable) btn.disabled = unavailable;
    const label = unavailable
      ? "Need " + money(Math.ceil(cost - state.cash)) + " more"
      : "Upgrade " + money(cost);
    if (btn.textContent !== label) btn.textContent = label;
  }
  if (state.prize) message = "<b>Contract complete</b> · Claim reward ›";
  if ($("ribbon").innerHTML !== message) $("ribbon").innerHTML = message;
  $("order").hidden = !state.bonus && !state.boost;
  $("order").textContent = state.boost
    ? "Rush bonus · 2× pay · " + Math.ceil(state.boost) + "s"
    : "Express delivery · Claim 2× pay!";
}
// Reversing a choice trades the machines back at full cost. Time, earnings,
// peak power, shipped batches and completed side trips never rewind.
function lastChange() {
  const last = state.history.at(-1);
  if (
    last?.level === state.level &&
    last.from &&
    last.to &&
    last.action !== "New contract"
  )
    return last;
}
function refund(view) {
  const total = (list) => list.reduce((n, b) => n + invested(b), 0);
  return state.cash + (total(state.built) - total(view.layout));
}
function reverseChange() {
  const last = lastChange();
  if (!last || state.prize || $("modal").open) return;
  const cash = refund(last.from);
  if (cash < 0) return;
  state.cash = cash;
  state.built = last.from.layout.map((b) => ({ ...b }));
  state.control = last.from.control;
  state.planner = last.from.planner;
  const action = last.action === "Undo" ? "Redo" : "Undo";
  const before = line.rate;
  flares = [];
  logChange(action);
  cancel();
  save();
  tone(440);
  toast(action + " · " + num(before) + " → " + num(line.rate) + " batches/s");
}
$("rewind").onclick = reverseChange;
function logChange(action) {
  const previous = line;
  line = workshop(state);
  const current = snapshot(state, line);
  if (action) {
    state.history.push({
      level: state.level,
      action,
      from: previousView,
      to: current,
      before: num(previous.rate),
      after: num(line.rate),
      limit: line.limit,
      previous: previous.limit,
    });
    state.history = state.history.slice(-25);
  }
  previousView = current;
}
function changed(b, msg) {
  logChange(
    b &&
      parts[b.k].name +
        " · " +
        (msg === "Policy set"
          ? b.k === "agent"
            ? state.planner
            : state.control
          : msg),
  );
  if (b && !paused && (!mobile() || !line.rate)) {
    const [x, y] = iso(b.i, b.j);
    flares.push({ x, y, t: time, msg });
  }
  tone(330);
  tone(550, 0.09);
  save();
  cancel();
}
function policies(k) {
  const agent = k === "agent",
    field = agent ? "planner" : "control";
  const options = agent
    ? [
        [
          "steady",
          "Standard",
          "Keep the default scheduling cost. No extra CPU or GPU work.",
        ],
        [
          "cache",
          "Predictive cache",
          "Halve storage reads. Spend 25% more GPU work per batch.",
        ],
        [
          "batch",
          "Group tool calls",
          "Double scheduling capacity. Spend 50% more CPU work per batch.",
        ],
      ]
    : [
        [
          "local",
          "Onboard control",
          "Use the arms’ own controllers. No extra network traffic.",
        ],
        [
          "remote",
          "Remote control",
          "Double arm capacity. Spend an extra half network slot per batch.",
        ],
      ];
  const site = agent ? "Agent dispatch" : "Robot control";
  const note = agent
    ? "Every policy reserves one GPU slot per second per agent tier."
    : "Compare output across the fleet. This model skips control latency and deadlines.";
  popup(
    "<small>Factory-wide policy</small><h2>" +
      site +
      "</h2><p>" +
      note +
      "</p>" +
      options
        .map(([mode, title, desc]) => {
          const next = workshop({ ...state, [field]: mode });
          const limits = next.speeds
            .filter(([, v]) => v === next.maximum)
            .map(([k]) => parts[k].name);
          if (next.power < 1) limits.push("Power");
          return (
            '<button class="choice" data-mode="' +
            mode +
            '" aria-pressed="' +
            (mode === state[field]) +
            '">' +
            (mode === state[field] ? "✓ " : "") +
            title +
            " · " +
            num(next.rate) +
            "/s<small>Limited by " +
            limits.join(" + ") +
            "</small><small>" +
            desc +
            "</small></button>"
          );
        })
        .join("") +
      "<button data-close>Back</button>",
  );
  for (const btn of $("modal").querySelectorAll("[data-mode]"))
    btn.onclick = () => {
      state[field] = btn.dataset.mode;
      $("modal").close();
      changed(chosen, "Policy set");
      toast(site + " · " + num(line.rate) + " batches/s");
    };
}
function inspect(b) {
  cancel();
  chosen = b;
  const preview = workshop({
    ...state,
    built: state.built.map((m) => (m === b ? { ...m, rank: m.rank + 1 } : m)),
  });
  const p = parts[b.k],
    site = line.sites[state.built.indexOf(b)],
    u = upgradeCost(b);
  $("pop").innerHTML =
    `<button class="close" aria-label="Close">×</button><h2>${p.name} · ${b.rank}</h2><div class="bar">${site.capacity ? num(site.capacity) + "/s capacity" : "Grid supply"} <span>${Math.abs(site.draw)} power</span></div><p>${site.far ? "Remote link · double network cost. " : site.linked ? "✓ Adjacency bonus active. " : ""}${p.desc}</p>${b.rank < 3 ? "<p><b>Workshop rate after upgrade</b><br>" + num(line.rate) + " → " + num(preview.rate) + "/s · Power " + preview.used + " / " + preview.supply + "</p>" : ""}<div class="row">${b.rank < 3 ? '<button class="primary" id="upgrade">Upgrade ' + money(u) + "</button>" : ""}<button id="move">Move</button><button id="sell">Sell +${money(invested(b))}</button></div>`;
  const side = target(state);
  if (side.budget) {
    const limit = document.createElement("p");
    const risk = b.rank < 3 && preview.used > side.budget;
    limit.className = risk ? "warning" : "";
    limit.textContent =
      "Contract cap · " +
      side.budget +
      " power" +
      (!side.ok ? " · bonus missed" : risk ? " · upgrade exceeds cap" : "");
    $("pop").insertBefore(limit, $("pop").querySelector(".row"));
  }
  if (b.rank < 3 && preview.power < 1) {
    const warning = document.createElement("p");
    warning.className = "warning";
    warning.textContent =
      "Overload after upgrade. Add generator capacity to avoid throttling.";
    $("pop").insertBefore(warning, $("pop").querySelector(".row"));
  }
  if (b.k === "agent" || b.k === "bot") {
    const btn = document.createElement("button");
    btn.className = "primary";
    btn.textContent =
      b.k === "agent"
        ? "Dispatch · " + state.planner
        : "Control · " + state.control;
    btn.style.marginBottom = "9px";
    btn.onclick = () => policies(b.k);
    $("pop").insertBefore(btn, $("pop").querySelector(".row"));
  }
  $("pop").hidden = false;
  status();
  $("pop").querySelector(".close").onclick = cancel;
  if ($("upgrade"))
    $("upgrade").onclick = () => {
      if (state.cash < u) {
        toast("Need " + money(Math.ceil(u - state.cash)) + " more");
        return;
      }
      state.cash -= u;
      b.rank++;
      changed(b, "Tier " + b.rank);
    };
  $("move").onclick = () => {
    cancel();
    moving = b;
    world.classList.add("place");
    refresh();
  };
  $("sell").onclick = () => {
    const n = invested(b);
    state.cash += n;
    state.built.splice(state.built.indexOf(b), 1);
    changed(b, "+" + money(n));
  };
}
function act(i, j) {
  if (!valid(i, j)) {
    if (tool || moving) toast("Choose a tile inside the workshop");
    else cancel();
    return;
  }
  const b = used(i, j);
  if (b) {
    if (!moving && !tool) inspect(b);
    else toast("That tile is occupied");
    return;
  }
  if (moving) {
    moving.i = i;
    moving.j = j;
    changed(moving, "Relocated");
    return;
  }
  if (!tool) {
    cancel();
    if (
      state.level === 1 &&
      guide()?.join() === i + "," + j &&
      !state.built.some((m) => m.k === "gpu")
    ) {
      pick("gpu");
      if (tool === "gpu") toast("GPU selected. Tap the tile again to install.");
    }
    return;
  }
  if (state.cash < parts[tool].cost) return;
  const placed = { i, j, k: tool, rank: 1 };
  state.cash -= parts[tool].cost;
  state.built.push(placed);
  compact();
  changed(placed, adjacent(placed, state.built) ? "+25% linked" : "Installed");
}
function popup(html) {
  const m = $("modal");
  m.className = "panel";
  m.innerHTML = html;
  m.scrollTop = 0;
  if (!m.open) {
    save();
    m.showModal();
  }
  for (const b of m.querySelectorAll("[data-close]"))
    b.onclick = () => m.close();
}
function changeSummary() {
  const h = state.history.at(-1);
  if (!h || !h.from || !h.to || h.level !== state.level) return "";
  const before = stageNames(h.from, h.previous),
    after = stageNames(h.to, h.limit);
  const power = h.to.power > h.to.supply ? " · Grid overloaded" : "";
  const detail =
    before === after ? after + " still limits output" : before + " → " + after;
  return `<div class="change"><small>${safe(h.action)}</small><b>${h.before} → ${h.after} batches/s</b><br>${detail}${power}</div>`;
}
function flowReport() {
  const scale = Math.max(1, ...line.speeds.map(([, v]) => v));
  const stages = line.speeds
    .map(
      ([k, v]) => `
  <div class="bar"><b>${parts[k].name}${v === line.maximum ? " · limit" : ""}</b><span>${num(line.caps[k])} ÷ ${num(line.need[k])} ≈ ${num(v)}/s</span></div>
  <div class="track"><i style="width:${(100 * v) / scale}%"></i></div>`,
    )
    .join("");
  const notes = [];
  if (state.level >= 6)
    notes.push(
      "Each batch starts with " +
        (order(state.level).load?.data ?? 2) +
        " reads and two transfers. " +
        order(state.level).brief,
    );
  if (line.remote)
    notes.push(
      "GPUs beyond two steps from a switch use twice the transfer slots. Their share of GPU capacity sets the extra traffic. Distant racks · " +
        line.remote +
        ".",
    );
  if (line.agents)
    notes.push(
      "Planning reserves " +
        line.agents +
        " GPU slot" +
        (line.agents === 1 ? "" : "s") +
        " per second.",
    );
  if (line.caps.bot && state.control === "remote")
    notes.push("Remote control adds half a network slot per batch.");
  popup(`<small>Illustrative simulation · game units</small><h2>Inside the workshop</h2>${changeSummary()}
 <p><b>Output · ${num(line.rate)} batches/s</b><br>The slowest stage allows ${num(line.maximum)} batches/s at full power. ${line.power < 1 ? "The grid supplies " + num(line.power * 100) + "% of demand, slowing every stage." : "The grid covers demand."}</p>
 <small>Stage limits at full power</small>
 <p>Divide available slots per second by slots per batch to get batches per second.</p>
 ${stages}
 <details><summary>How the workshop counts work</summary>
 ${notes.length ? "<p>" + notes.join(" ") + "</p>" : ""}
 <p>Linked machines need a shared tile edge for the placement bonus. Each delivered batch earns $0.93 before bonuses.</p></details>
 <button class="primary" data-close>Back to the valley</button>
 ${lastChange() ? '<button id="compare">' + (lastChange().action === "Undo" ? "Redo" : "Undo") + " &amp; compare</button>" : ""}`);
  if ($("compare"))
    $("compare").onclick = () => {
      $("modal").close();
      reverseChange();
      flowReport();
    };
}
function reward() {
  const g = order(state.level),
    next = order(state.level + 1);
  const won = target(state),
    pay = g.prize + (won.ok ? 300 : 0);
  const trial = { level: state.level + 1, elapsed: 0, peakDraw: 0 };
  popup(`<small>Level ${state.level} clear</small>${trailMeter()}<h2>${state.level === route.length ? "The pass is open!" : state.level === 6 ? "Copper Valley is online!" : g.title + " complete"}</h2><p>You shipped ${g.units} batches. You earned ${money(pay)}${won.ok ? " including the " + won.name + " bonus" : ""}.</p>${journeyTip()}<p><b>Next · ${next.title}</b><br>${next.units} batches · Finish at ${next.pace}/s or faster<br>${next.brief}</p><small>${state.level >= route.length ? "Encore · Replay the final four contracts" : "Pick your next contract"}</small>
 <button class="choice primary" id="claim">${state.level === route.length ? "Collect winnings →" : "Standard order →"}<small>No extra constraints</small></button>
 <button class="choice" id="rush">Rush order · +$300 bonus<small>Finish in ${target({ ...trial, challenge: "rush" }).deadline + "s"} of game time. Starts paused at 1×.</small></button>
 <button class="choice" id="green">Low power · +$300 bonus<small>Request at most ${target({ ...trial, challenge: "green" }).budget} power while producing</small></button>`);
  const detour = $("detour");
  if (detour) detour.onclick = () => visit(detour.dataset.game);
  for (const id of ["claim", "green", "rush"])
    $(id).onclick = () => {
      if (!state.prize) return;
      state.challenge = id === "claim" ? "standard" : id;
      state.elapsed = 0;
      state.peakDraw = 0;
      if (
        id === "green" &&
        line.used > target({ ...trial, challenge: "green" }).budget
      ) {
        paused = true;
        $("pause").textContent = "▶";
        toast("Paused · Reduce demand before starting");
      }
      if (id === "rush") {
        speed = 1;
        paused = true;
        $("pause").textContent = "▶";
        $("speed").textContent = "1×";
      }
      state.cash += pay;
      state.level++;
      state.shipped = 0;
      state.prize = false;
      $("modal").close();
      logChange("New contract");
      foldQuest(false);
      cancel();
      center();
      save();
      updateAtlas();
      if (state.level === route.length + 1 && id === "claim") openAtlas();
      if (mobile()) showPart(line.limit);
      tone(620);
      tone(880, 0.1);
    };
}
function menu() {
  popup(
    `<small>Copper Valley · Level ${state.level}</small><h2>Tensorworks</h2><p>Build on the workshop floor. Tap any machine to move, sell or upgrade it. Reach both contract goals to expand. Drag to pan and scroll to zoom. Use ▦ for a floor plan when equipment overlaps.</p><p>Keys 1–7 select a part. Arrows move the tile cursor. Enter builds, Escape cancels and Space pauses. Z swaps your last two layouts. Time and peak power stay recorded.</p><p>Best output · ${num(state.peak)} batches/s<br>${canSave ? "Local autosave" : "Session only"} · simulation pauses in menus</p><button class="primary" data-close>Resume</button><button id="report">Inspect flow</button><button id="travel">Valley map</button><button id="newgame">New valley</button>`,
  );
  $("report").onclick = flowReport;
  $("travel").onclick = openAtlas;
  $("newgame").onclick = () => {
    popup(
      '<h2>Start over?</h2><p>This replaces your current valley on this device.</p><button data-close>Keep playing</button><button id="confirm" class="danger">Start over</button>',
    );
    $("confirm").onclick = () => {
      state = restore(null);
      updateAtlas();
      $("shop").scrollLeft = 0;
      flat = false;
      $("plan").setAttribute("aria-pressed", "false");
      $("details").hidden = false;
      $("fold").textContent = "−";
      time = 0;
      flares = [];
      paused = false;
      speed = 1;
      $("pause").textContent = "Ⅱ";
      $("speed").textContent = "1×";
      $("modal").close();
      changed();
      center();
    };
  };
}
let drag = null;
world.onpointerdown = (e) => {
  if (!e.isPrimary) return;
  drag = { x: e.clientX, y: e.clientY, ox, oy, moved: false };
  world.setPointerCapture(e.pointerId);
};
world.onpointermove = (e) => {
  if (!e.isPrimary) return;
  if (drag) {
    const dx = e.clientX - drag.x,
      dy = e.clientY - drag.y;
    if (Math.hypot(dx, dy) > 6) drag.moved = true;
    if (drag.moved) {
      ox = drag.ox + dx;
      oy = drag.oy + dy;
      bound();
      dirty = true;
      return;
    }
  }
  hover = pos(e.clientX, e.clientY);
  glow = flat ? used(...hover) : hit(e.clientX, e.clientY);
  dirty = true;
};
world.onpointerup = (e) => {
  if (!drag || !e.isPrimary) return;
  if (!drag.moved) {
    let pt = pos(e.clientX, e.clientY);
    if (!tool && !moving && !flat) {
      const clicked = hit(e.clientX, e.clientY);
      if (clicked) pt = [clicked.i, clicked.j];
    }
    act(...pt);
  }
  drag = null;
};
world.onpointercancel = () => (drag = null);
world.onpointerleave = () => {
  hover = glow = null;
  dirty = true;
};
world.onwheel = (e) => {
  e.preventDefault();
  zoom(Math.exp(-e.deltaY * 0.0015));
  dirty = true;
};
$("pause").onclick = () => {
  paused = !paused;
  $("pause").textContent = paused ? "▶" : "Ⅱ";
  status();
};
$("speed").onclick = () => {
  speed = speed === 1 ? 2 : speed === 2 ? 4 : 1;
  $("speed").textContent = speed + "×";
};
$("sound").onclick = () => {
  sound = !sound;
  $("sound").style.background = sound ? "#79e4bd" : "";
  tone(660);
};
$("plan").onclick = () => {
  flat = !flat;
  $("plan").setAttribute("aria-pressed", String(flat));
  glow = null;
  toast(
    flat
      ? "Floor plan · Select a tile to reach hidden equipment."
      : "Workshop view",
  );
  dirty = true;
};
$("menu").onclick = menu;
$("home").onclick = center;
$("plus").onclick = () => zoom(1.2);
$("minus").onclick = () => zoom(1 / 1.2);
$("ribbon").onclick = () =>
  state.prize
    ? reward()
    : tool || moving
      ? cancel()
      : paused
        ? $("pause").click()
        : flowReport();
$("heading").onclick = () => {
  foldQuest(!$("details").hidden);
  status();
};
$("order").onclick = () => {
  if (state.bonus) {
    state.boost = 15;
    state.bonus = 0;
    tone(720);
    status();
  }
};
for (const id of ["heading", "ribbon"])
  $(id).onkeydown = (e) => {
    if (e.key === "Enter") $(id).click();
  };
window.addEventListener("keydown", (e) => {
  if ($("modal").open || e.metaKey || e.ctrlKey || e.altKey) return;
  if (e.key === "Escape") cancel();
  if (e.key.toLowerCase() === "z" && !e.repeat) reverseChange();
  if (/^[1-7]$/.test(e.key)) {
    pick(Object.keys(parts)[Number(e.key) - 1]);
    world.focus();
  }
  if (e.key === " " && e.target.tagName !== "BUTTON") {
    e.preventDefault();
    $("pause").click();
  }
  if (e.key.startsWith("Arrow")) {
    e.preventDefault();
    world.focus();
    let [i, j] = hover && valid(...hover) ? hover : [2, 2];
    const dirs = {
      ArrowLeft: [-1, 0],
      ArrowRight: [1, 0],
      ArrowDown: [0, 1],
      ArrowUp: [0, -1],
    };
    const [a, b] = dirs[e.key];
    hover = valid(i + a, j + b) ? [i + a, j + b] : [i, j];
    dirty = true;
  }
  if (e.key === "Enter" && hover && e.target === world) act(...hover);
});
let last = performance.now(),
  lastPaint = 0,
  lastStatus = 0,
  lastSave = 0;
function tick(now) {
  const dt = Math.min(0.12, (now - last) / 1000) * speed;
  last = now;
  if (!paused && !$("modal").open && !document.hidden && !state.prize) {
    const before = Math.floor(state.seconds / 35);
    const prior = state.shipped;
    time += dt;
    step(state, dt, line);
    if (state.level === 1 && prior < 1 && state.shipped >= 1) {
      tone(660);
      tone(880, 0.15);
      toast("First batch delivered! Your GPU is running.");
    }

    if (
      before !== Math.floor(state.seconds / 35) &&
      line.rate > 0 &&
      state.shipped < order(state.level).units
    ) {
      state.bonus = 10;
      compact();
    }
    state.bonus =
      state.shipped >= order(state.level).units
        ? 0
        : Math.max(0, state.bonus - dt);
    if (state.prize) {
      cancel();
      save();
      status();
      [440, 554, 660, 880].forEach((v, i) => tone(v, 0.11 * i));
      reward();
    }
  }
  if (!$("modal").open && (now - lastPaint > 32 || dirty)) {
    drawWorld(time);
    lastPaint = now;
    dirty = false;
  }
  if (!$("modal").open && now - lastStatus > 170) {
    status();
    lastStatus = now;
  }
  if (!$("modal").open && !document.hidden && now - lastSave > 2000) {
    save();
    lastSave = now;
  }
  requestAnimationFrame(tick);
}
$("modal").addEventListener("cancel", (e) => {
  if (state.prize) e.preventDefault();
});
window.addEventListener("pagehide", () => {
  if (!$("modal").open) save();
});
size();
shop();
refresh();
if (mobile() && state.level > 3) showPart(line.limit);
if (
  !state.elapsed &&
  (state.challenge === "rush" ||
    (state.challenge === "green" && line.used > target(state).budget))
) {
  paused = true;
  $("pause").textContent = "▶";
  status();
}
if (state.prize) reward();
requestAnimationFrame(tick);
