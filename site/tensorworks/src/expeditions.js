// The same ordered records supply the trail, the reading guide and the unlock hints.
const trips = catalog.filter((row) => row.game);
const route = catalog.filter((row) => !row.game);
const tokens = {
  switchyard: "data",
  silicon: "gpu",
  checkpoint: "power",
  dispatch: "agent",
  brakes: "bot",
  freight: "net",
};
const bounty = 100;
const safe = (value) =>
  String(value)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;");
function updateAtlas() {
  $("atlasLabel").textContent =
    "Map · " + state.stamps.length + "/" + trips.length + " ★";
}
function trailMeter() {
  const cleared = Math.min(route.length, state.level - 1 + Number(state.prize));
  return `<div class="mileposts" aria-label="${cleared} of ${route.length} contracts complete">${route.map((t) => `<span class="${t.level <= cleared ? "won" : t.level === state.level ? "here" : ""}" title="${t.title}">${t.level <= cleared ? "✓" : t.level}</span>`).join("")}</div>`;
}
function journeyTip() {
  const trip = trips.find((t) => t.level === state.level);
  if (trip) {
    const done = state.stamps.includes(trip.id);
    if (done)
      return `<p class="starred">★ ${trip.title} cleared · ${money(bounty)} banked</p>`;
    return `<button class="choice" id="detour" data-game="${trip.id}">Play ${trip.title} · +${money(bounty)} →<small>Optional side trip · Your contract waits here</small></button>`;
  }
  return state.level >= route.length && state.stamps.length === trips.length
    ? "<p>★ Valley champion · Every side trip and contract complete.</p>"
    : "";
}
// Use the workshop's landscape and sprite palette at map scale.
function paintTrail() {
  const canvas = $("terrain"),
    ctx = canvas.getContext("2d");
  ctx.imageSmoothingEnabled = false;
  ctx.drawImage(bg, 520, 345, 1900, 1360, 0, 0, canvas.width, canvas.height);
  const stops = [...document.querySelectorAll("[data-trip]")];
  const frame = canvas.getBoundingClientRect();
  const points = stops.map((b) => {
    const r = b.querySelector("canvas").getBoundingClientRect();
    return [
      ((r.x + r.width / 2 - frame.x) * canvas.width) / frame.width,
      ((r.y + r.height / 2 - frame.y) * canvas.height) / frame.height,
    ];
  });
  ctx.lineJoin = "round";
  ctx.lineCap = "round";
  for (const [color, size] of [
    ["#754924", 24],
    ["#fff1ad", 19],
    ["#ce9047", 5],
  ]) {
    ctx.strokeStyle = color;
    ctx.lineWidth = size;
    ctx.setLineDash(size === 5 ? [8, 13] : []);
    ctx.beginPath();
    points.forEach(([x, y], i) => {
      if (!i) ctx.moveTo(x, y);
      else {
        const [a, b] = points[i - 1];
        if (i % 2)
          ctx.bezierCurveTo(
            a + (x - a) * 0.35,
            b - 50,
            x - (x - a) * 0.35,
            y + 40,
            x,
            y,
          );
        else
          ctx.bezierCurveTo(
            a + (i === 2 ? 50 : -50),
            b + 40,
            x + (i === 2 ? 50 : -50),
            y - 40,
            x,
            y,
          );
      }
    });
    ctx.stroke();
  }
}
function setTripHash(id) {
  const hash = id ? "#game=" + id : "";
  if (location.hash !== hash) {
    try {
      history.replaceState(null, "", location.href.split("#")[0] + hash);
    } catch {
      /* Some local file viewers disallow URL changes. */
    }
  }
}
function openAtlas(recent) {
  setTripHash("");

  const discovery = trips.find((t) => t.id === recent);
  const champ =
    state.level > route.length && state.stamps.length === trips.length;
  popup(`<div class="maphead"><div><small>Tensorworks · ${state.stamps.length} / ${trips.length} stars</small><h2>${champ ? "★ Valley champion" : "Copper Valley"}</h2></div><button class="primary" data-close>Workshop</button></div>
 ${trailMeter()}${discovery ? `<p class="starred" role="status">★ ${discovery.title} · +${money(bounty)}<br>${discovery.reversal}</p>` : "<p>Pick a stop. Win " + money(bounty) + " and a star on your first clear. Leaving restarts that trip.</p>"}
 <div class="trail"><canvas id="terrain" width="840" height="600" aria-hidden="true"></canvas>${trips
   .map((t) => {
     const done = state.stamps.includes(t.id);
     return `<button data-trip="${t.id}" class="${done ? "earned" : t.level === state.level ? "nearby" : ""}"><canvas width="90" height="90"></canvas><span><b>${done ? "★" : t.level}</b>${t.title}</span></button>`;
   })
   .join("")}</div>
 <div class="maphead"><button id="guide">Field guide</button><button id="history">Shift log</button></div>`);
  $("modal").classList.add("atlas");
  for (const b of document.querySelectorAll("[data-trip]")) {
    sprite(b.querySelector("canvas"), tokens[b.dataset.trip]);
    b.onclick = () => visit(b.dataset.trip);
  }
  paintTrail();
  $("guide").onclick = () =>
    fieldGuide(
      discovery?.id ??
        route.find((t) => t.title === order(state.level).title).id,
    );
  $("history").onclick = historyLog;
}
function stageNames(view, fallback) {
  return (view?.limits ?? [fallback])
    .map((k) => safe(parts[k]?.name ?? "Unknown"))
    .join(" + ");
}
function historyLog() {
  popup(`<button id="backMap">← Map</button><h2>Shift log</h2><p>Before and after each change, in batches/s. Each rate is followed by the limiting stages.</p>
 ${
   state.history.length
     ? state.history
         .slice()
         .reverse()
         .map(
           (
             h,
           ) => `<div class="logrow"><small>Level ${h.level} · ${safe(h.action)}</small>${safe(h.before)} → ${safe(h.after)} /s · ${stageNames(h.from, h.previous)} → ${stageNames(h.to, h.limit)}
 ${h.to && h.from ? "<br>Power requested / available · " + h.from.power + "/" + h.from.supply + " → " + h.to.power + "/" + h.to.supply : ""}</div>`,
         )
         .join("")
     : "Place your first machine to start a log."
 }
 <p>Only the latest 25 changes stay in this valley.</p><button id="exportLog">Save log</button><button data-close>Workshop</button>`);
  $("backMap").onclick = openAtlas;
  $("exportLog").onclick = () => {
    const file = new Blob(
      [
        JSON.stringify(
          {
            edition,
            level: state.level,
            stamps: state.stamps,
            finalDecisions: state.finals,
            history: state.history,
          },
          null,
          2,
        ),
      ],
      { type: "application/json" },
    );
    const a = document.createElement("a");
    a.href = URL.createObjectURL(file);
    a.download = "valley-log.json";
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 1000);
  };
}
function fieldGuide(id) {
  const t = catalog.find((row) => row.id === id);
  const slug = t.chapter.split("/").pop();
  popup(`<button id="backMap">← Map</button><h2>Field guide</h2>
 <select aria-label="Choose a stop" id="stop">${catalog.map((r) => `<option value="${r.id}" ${t === r ? "selected" : ""}>${r.level} · ${r.title}</option>`).join("")}</select>
 <p>${t.decision}</p><details open><summary>What changes?</summary><p>${t.reversal}</p><p>${t.model}</p></details>
 <details><summary>Try another case</summary><p>${t.evidence}</p><p>${t.transfer}</p></details>
 ${t.game ? '<button id="goTrip" class="primary">Play ' + t.title + "</button>" : '<button class="primary" data-close>Workshop</button>'}
 <p><a target="_blank" rel="noopener" href="https://mlsysbook.ai/${t.chapter}/${slug}.html#${t.section}">Read · ${safe(t.teaches)}</a></p>
 ${t.concepts.map((k) => `<details><summary>${safe(terms[k].label)}</summary><p>${safe(terms[k].definition)}</p><a href="https://mlsysbook.ai/taxonomy/#concept=${k}" target="_blank" rel="noopener"> ${k}</a><p class="credit">${t.related.includes(k) ? "Draft related passage" : "Proposed game connection"} · ${t.passage}</p></details>`).join("")}
 <p class="credit">These missions illustrate selected aspects of the MLSysBook ML Systems Taxonomy ${edition}. Links are proposed. Labels and definitions under <a target="_blank" rel="noopener" href="https://creativecommons.org/licenses/by/4.0/">CC BY 4.0</a>. Reading links need internet.</p>`);
  $("backMap").onclick = openAtlas;
  $("stop").onchange = (e) => fieldGuide(e.target.value);
  if (t.game) $("goTrip").onclick = () => visit(id);
}
function visit(id) {
  const trip = trips.find((t) => t.id === id);
  if (!trip) return;
  setTripHash(id);
  popup(
    '<button id="returnMap" aria-label="Return to map" title="Return to map. Unfinished side trips restart.">×</button><iframe sandbox="allow-scripts"></iframe>',
  );
  const m = $("modal");
  m.classList.add("excursion");
  const frame = m.querySelector("iframe");
  frame.title = trip.title;
  frame.dataset.id = id;
  frame.srcdoc = adventures[id];
  $("returnMap").onclick = returnFromTrip;
  if (state.prize) {
    $("returnMap").title =
      "Return to contract choices. Unfinished side trips restart.";
    $("returnMap").setAttribute("aria-label", "Return to contract choices");
  }
}
function returnFromTrip() {
  setTripHash("");
  if (state.prize) reward();
  else openAtlas($("returnMap")?.dataset.earned);
}
function startMap() {
  $("atlas").onclick = openAtlas;
  window.addEventListener("resize", () => {
    if ($("modal").open && $("terrain")) paintTrail();
  });
  updateAtlas();
  const m = $("modal");
  m.addEventListener("cancel", (e) => {
    if (m.classList.contains("excursion")) {
      e.preventDefault();
      returnFromTrip();
    }
  });
  window.addEventListener("message", (e) => {
    const frame = m.querySelector("iframe");
    if (
      !m.open ||
      !frame ||
      e.source !== frame.contentWindow ||
      e.data?.type !== "valley-clear" ||
      e.data.id !== frame.dataset.id
    )
      return;
    if (!state.stamps.includes(e.data.id)) {
      $("returnMap").dataset.earned = e.data.id;
      addStamp(state, e.data.id, finalDecision(e.data.decision));
      save(e.data.id);
      updateAtlas();
      tone(880);
    }
    $("returnMap").textContent = "★";
    $("returnMap").classList.add("primary");
  });
  window.addEventListener("hashchange", () => {
    const game = new URLSearchParams(location.hash.slice(1)).get("game");
    if (trips.some((t) => t.id === game)) visit(game);
    else if (m.querySelector("iframe")) returnFromTrip();
  });
  const id = new URLSearchParams(location.hash.slice(1)).get("game");
  if (id) visit(id);
}
