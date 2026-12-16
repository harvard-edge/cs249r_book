(async () => {
  "use strict";
  const $ = (id) => document.getElementById(id);
  // Portable chapter viewers also run in their own tab, where index.html is
  // the viewer itself. Keep relative navigation on the hosted volume maps.
  const fieldEntry = document.querySelector(".field-entry");
  const fieldUrl = $("concept-data") ? "https://mlsysbook.ai/taxonomy/" : "index.html";
  if (fieldEntry) fieldEntry.href = fieldUrl;
  if (window.parent !== window) {
    document.body.classList.add("embedded-map");
    // Inside a chapter, follow the book page's light/dark theme (same origin).
    try {
      const host = window.parent.document.body;
      const sync = () => {
        document.body.classList.toggle("quarto-dark", host.classList.contains("quarto-dark"));
        document.body.style.background = getComputedStyle(host).backgroundColor;
      };
      sync();
      new MutationObserver(sync).observe(host, { attributes: true, attributeFilter: ["class"] });
    } catch (e) {
      /* cross-origin host: keep the viewer's own light theme */
    }
  }
  const esc = (value) =>
    String(value).replace(
      /[&<>"']/g,
      (c) =>
        ({
          "&": "&amp;",
          "<": "&lt;",
          ">": "&gt;",
          '"': "&quot;",
          "'": "&#39;",
        })[c],
    );
  const initialDetail =
    "<h2>Read the relationships</h2><p>Select a concept to see its explanation, connected statements, and where it is taught.</p>";
  const bookNames = {
    vol1: "Volume I · Introduction",
    vol2: "Volume II · Scaling",
    vol3: "Volume III · Agentic systems",
    vol4: "Volume IV · Physical AI",
  };
  let catalog,
    data,
    graph,
    byId,
    selected = null,
    overviewReturn = null,
    loadVersion = 0,
    zoom = 1,
    zoomMode = "initial";
  let embedded;
  try {
    embedded = $("concept-data")
      ? JSON.parse($("concept-data").textContent)
      : null;
    if (embedded) catalog = embedded.catalog;
    else {
      const response = await fetch("catalog.json");
      if (!response.ok) throw Error("Catalog unavailable");
      catalog = await response.json();
    }
  } catch {
    $("concept-map").textContent =
      "The concept catalog could not load. Please reload the page.";
    return;
  }
  // Options carry short names; the full focus question stays in the heading
  // (long option text overflows the page in WebKit at phone widths).
  const shortTitle = (m) => {
    if (m.scope === "volume") {
      const v = catalog.volumes.find((x) => m.chapter.startsWith(x.id + "/"));
      return `Volume ${v?.label || m.chapter.split("/")[0].slice(3)} · whole-volume map`;
    }
    const t = m.title.replace(/\?$/, "");
    return t.length <= 44 ? t : t.slice(0, 44).replace(/\s+\S*$/, "") + "…";
  };
  $("map-selector").innerHTML = catalog.maps
    .map((m) => `<option value="${esc(m.id)}" title="${esc(m.title)}">${esc(shortTitle(m))}</option>`)
    .join("");
  function nodeElement(id) {
    return $("concept-map").querySelector(`[id="concept-${CSS.escape(id)}"]`);
  }
  function edgeElement(id) {
    return $("concept-map").querySelector(`[id="relation-${CSS.escape(id)}"]`);
  }
  // A worked question isolates one statement. Concept selection and search
  // show the broader neighborhood instead.
  function emphasize(ids, statement = null) {
    $("concept-map").classList.toggle("tracing-connection", !!statement);
    const activeNodes = new Set(ids),
      activeEdges = new Set();
    if (statement) activeEdges.add(statement.id);
    else for (const id of ids) {
      const edges = graph
        ? graph
            .getElementById(id)
            .connectedEdges()
            .map((e) => e.data())
        : data.edges.filter((e) => e.source === id || e.target === id);
      edges.forEach((e) => {
        activeNodes.add(e.source);
        activeNodes.add(e.target);
        activeEdges.add(e.id);
      });
    }
    data.nodes.forEach((n) => {
      const el = nodeElement(n.id);
      el.classList.toggle("muted", ids.length > 0 && !activeNodes.has(n.id));
      el.classList.toggle("selected", n.id === selected);
      el.setAttribute("aria-pressed", String(n.id === selected));
    });
    data.edges.forEach((e) => {
      const el = edgeElement(e.id);
      el.classList.toggle("muted", ids.length > 0 && !activeEdges.has(e.id));
      el.classList.toggle("active", activeEdges.has(e.id));
    });
  }
  // zoom is the real scale: rendered pixels per SVG user unit (100% = the
  // map's authored size). fits() gives the scales that fit the frame.
  function fits() {
    const svg = $("concept-map")?.querySelector("svg");
    const frame = document.querySelector(".map-frame");
    if (!svg || !frame) return null;
    const view = svg.viewBox.baseVal;
    const w = view?.width || svg.getBBox().width || 1,
      h = view?.height || svg.getBBox().height || 1;
    const cs = getComputedStyle(frame);
    const padX = parseFloat(cs.paddingLeft) + parseFloat(cs.paddingRight),
      padY = parseFloat(cs.paddingTop) + parseFloat(cs.paddingBottom);
    const availW = Math.max(200, frame.clientWidth - padX - 2),
      availH = Math.max(150, frame.clientHeight - padY - 18);
    const width = availW / w,
      contain = Math.min(width, availH / h);
    return { w, h, width, contain, cover: Math.max(width, availH / h) };
  }
  function initialZoom(f) {
    // Open on the whole-map overview, fitted to the frame's width, so a first
    // visit shows the shape of the volume; readers zoom in from there.
    return f.width;
  }
  function setZoom(value, mode = "manual") {
    const svg = $("concept-map")?.querySelector("svg");
    const f = fits();
    if (!svg || !f) return;
    zoomMode = mode;
    const lo = Math.min(f.contain, 1) * 0.75,
      hi = Math.max(4, f.width * 8);
    zoom = Math.min(hi, Math.max(lo, value));
    // On the standalone page the frame hugs the overview instead of leaving a
    // blank band under a short, wide map; any other zoom restores the full frame.
    const frame = document.querySelector(".map-frame");
    if (frame && !document.body.classList.contains("embedded-map")) {
      frame.style.height = "";
      if (mode === "initial") {
        const cs = getComputedStyle(frame);
        const want = Math.round(f.h * zoom + parseFloat(cs.paddingTop) + parseFloat(cs.paddingBottom) + 20);
        if (want < frame.clientHeight) frame.style.height = `${want}px`;
      }
    }
    svg.style.width = `${Math.round(f.w * zoom)}px`;
    svg.style.height = `${Math.round(f.h * zoom)}px`;
    svg.style.minWidth = "0";
    svg.style.maxWidth = "none";
    $("zoom-status").textContent = `${Math.round(zoom * 100)}%`;
    $("zoom-out").disabled = zoom <= lo + 1e-6;
    $("zoom-in").disabled = zoom >= hi - 1e-6;
  }
  function refit() {
    const f = fits();
    if (!f) return;
    if (zoomMode === "initial") setZoom(initialZoom(f), "initial");
    else if (zoomMode === "fit") setZoom(document.body.classList.contains("embedded-map") ? f.width : f.contain, "fit");
    else setZoom(zoom, "manual");
    if (pendingFocus) focusNodes(...pendingFocus);
  }
  function saveSelection() {
    const url = new URL(location.href);
    if (url.protocol === "file:") {
      url.search = "";
      const fragment = new URLSearchParams({ map: data.id });
      if (selected) fragment.set("concept", selected);
      if (atlas?.chapter()) fragment.set("chapter", atlas.chapter());
      url.hash = fragment.toString();
    } else {
      url.searchParams.set("map", data.id);
      url.hash = selected ? `concept=${encodeURIComponent(selected)}` : "";
      if (atlas?.chapter()) url.searchParams.set("chapter", atlas.chapter());
      else url.searchParams.delete("chapter");
    }
    history.replaceState(null, "", url);
    $("expand-map").href = url.href;
    if (window.parent !== window) {
      window.parent.postMessage(
        {
          type: "mlsys-concept-map-state",
          map: data.id,
          concept: selected,
          chapter: atlas?.chapter() || "",
        },
        location.origin === "null" ? "*" : location.origin,
      );
    }
  }
  function evidenceHTML(edge) {
    if (!Array.isArray(edge.evidence))
      return `<blockquote>${esc(edge.evidence?.quote || "")}</blockquote><a href="${esc(edge.evidence_url)}" target="_top">Read the supporting section ↗</a>`;
    const volume = edge.chapter.split("/")[0];
    return edge.evidence
      .map((item) => {
        const owner = catalog.volumes
          .flatMap((v) => v.chapters)
          .find((ch) => ch.id === volume + "/" + item.chapter);
        return `<p><strong>${esc(item.concept)}</strong> — ${esc(owner.title)}</p><p>${esc(item.quote)}</p><a href="${esc(owner.url)}" target="_top">Read the supporting chapter ↗</a>`;
      })
      .join("");
  }
  function detailMapsHTML(node) {
    const views = (node.detail_maps || []).filter((m) => catalog.maps.some((v) => v.id === m.id));
    return views.length ? `<h3>Unpack this idea</h3><p>Open a focused question with finer concepts and section-level evidence.</p>${views.map((m) => `<button type="button" data-detail-map="${esc(m.id)}">${esc(m.title)}</button>`).join("")}` : "";
  }
  function resourcesHTML(node) {
    if (!node.resources?.length) return "";
    return `<h3>Explore in practice</h3><ul>${node.resources.map((r) => `<li><a class="read-link" href="${esc(r.url)}" target="_blank" rel="noopener">${esc(r.title)} ↗</a><small>${esc(r.kind)} · ${r.status === "skeleton" ? "Planned activity — source outline only" : esc(r.status)} · repository source</small></li>`).join("")}</ul>`;
  }
  function taxonomyHTML(node) {
    const related = catalog.taxonomy_concepts?.[node.id];
    if (!related?.length) return "";
    const links = related.map(({ id, label, code, definition }) =>
      `<a class="read-link" href="${fieldUrl}#concept=${encodeURIComponent(id)}" target="_blank" rel="noopener">${esc(label)} <small>${esc(code)} ↗</small></a>` +
      (definition ? `<p class="field-definition">${esc(definition)}</p>` : ""));
    return `<div class="reader-taxonomy"><h3>Related in the ML Systems Taxonomy</h3>${links.join("")}</div>`;
  }
  function select(id, focusDetail = false) {
    if (!byId.has(id)) return;
    selected = id;
    const n = byId.get(id),
      relations = data.edges.filter((e) => e.source === id || e.target === id);
    $("concept-detail").innerHTML =
      `<h2>${esc(n.label)}</h2><p>${esc(n.summary)}</p><p class="detail-source">Volume ${n.volume} · ${esc(catalog.volumes.flatMap((v) => v.chapters).find((ch) => ch.id === n.chapter)?.title || n.concept)}</p><a class="read-link" href="${esc(n.url)}" target="_top">Read the explanation in the book ↗</a>${taxonomyHTML(n)}${detailMapsHTML(n)}${resourcesHTML(n)}<h3>Connected statements</h3><ul class="statements">${relations.map((e) => `<li><button data-concept="${esc(e.source)}">${esc(byId.get(e.source).label)}</button> <strong>${esc(e.label.replaceAll("\n", " "))}</strong> <button data-concept="${esc(e.target)}">${esc(byId.get(e.target).label)}</button><small>${esc(e.explanation)}</small><details class="relationship-evidence"><summary>Conditions and supporting explanation</summary><p>${esc(e.conditions)}</p>${evidenceHTML(e)}</details></li>`).join("")}</ul>`;
    $("concept-detail")
      .querySelectorAll("[data-concept]")
      .forEach((b) => (b.onclick = () => select(b.dataset.concept, true)));
    $("concept-detail").querySelectorAll("[data-detail-map]").forEach((b) => (b.onclick = () => { if (data.scope === "volume") overviewReturn = { map: data.id, concept: id }; loadMap(b.dataset.detailMap); }));
    emphasize([id]);
    renderIndex();
    $("focus-connections").disabled = false;
    document.body.classList.add("has-selection");
    const reader = document.querySelector(".volume-concept-reader");
    reader.scrollTop = 0;
    saveSelection();
    if (focusDetail) {
      // Keep the heading below the sticky close button in a chapter's overlay.
      const overlay = document.body.classList.contains("embedded-map");
      $("concept-detail").focus({ preventScroll: overlay });
      if (overlay) reader.scrollIntoView({ block: "nearest" });
    }
  }
  function matches() {
    const q = $("concept-search").value.trim().toLowerCase();
    return data.nodes.filter((n) =>
      `${n.label} ${(n.aliases || []).join(" ")} ${n.concept} ${n.summary}`.toLowerCase().includes(q),
    );
  }
  function renderIndex() {
    const nodes = matches();
    $("result-status").textContent =
      `${nodes.length} ${nodes.length === 1 ? "concept" : "concepts"}${$("concept-search").value ? " matching your search" : ""}`;
    $("concept-list").innerHTML = nodes
      .map(
        (n) =>
          `<button data-concept="${esc(n.id)}" aria-pressed="${n.id === selected}">${esc(n.label)}</button>`,
      )
      .join("");
    $("concept-list")
      .querySelectorAll("button")
      .forEach((b) => (b.onclick = () => select(b.dataset.concept, true)));
  }
  function renderCoverage() {
    const coverage = data.coverage;
    const box = $("map-coverage");
    if (!box) return;
    if (data.scope !== "volume" || !coverage) { box.replaceChildren(); return; }
    box.innerHTML = `<details><summary>What does this map cover?</summary><p>This view represents ${coverage.represented_goals} of ${coverage.teaching_goals} chapter teaching goals across ${coverage.represented_chapters} of ${coverage.teaching_chapters} teaching chapters. A teaching goal may contain several concepts. These counts describe the selected view, not completeness of the field.</p>${coverage.chapters.map((c) => `<details><summary>${esc(c.title)} · ${c.represented.length} goals represented</summary>${c.primary_outside_view.length ? `<p>Primary teaching goals outside this view:</p><ul>${c.primary_outside_view.map((g) => `<li>${esc(g)}</li>`).join("")}</ul>` : "<p>Each primary teaching goal has a concept in this view.</p>"}</details>`).join("")}</details>`;
  }
  function renderChecks() {
    $("learning-checks").replaceChildren();
    (data.checks || []).forEach((check, index) => {
      const box = document.createElement("section");
      box.className = "learning-check";
      box.innerHTML = `<h3>Check understanding</h3><p>${esc(check.question)}</p><fieldset><legend class="visually-hidden">Choose an answer</legend>${check.choices.map((choice, i) => `<label><input type="radio" name="check-${index}" value="${i}"><span>${esc(choice)}</span></label>`).join("")}</fieldset><button type="button">Check my reasoning</button><p class="check-feedback" role="status"></p>`;
      box.querySelector("button").onclick = () => {
        const answer = box.querySelector("input:checked"),
          feedback = box.querySelector(".check-feedback");
        if (!answer) {
          feedback.textContent = "Choose an answer first.";
          return;
        }
        feedback.textContent =
          (Number(answer.value) === check.answer
            ? "Yes. "
            : "Reconsider the relationship. ") + check.explanation;
      };
      $("learning-checks").append(box);
    });
  }
  let atlas;
  // Preserve node clicks and native touch scrolling; drag the background on desktop.
  const panFrame = document.querySelector(".map-frame");
  let panDrag = null;
  panFrame.tabIndex = 0;
  panFrame.setAttribute("aria-label", "Concept map viewport. Drag the background or use arrow keys to pan.");
  panFrame.addEventListener("pointerdown", (event) => {
    if (event.pointerType !== "mouse" || event.button !== 0 || event.target.closest(".node")) return;
    panDrag = {x:event.clientX,y:event.clientY,left:panFrame.scrollLeft,top:panFrame.scrollTop};
    panFrame.setPointerCapture(event.pointerId);
    panFrame.classList.add("dragging");
    event.preventDefault();
  });
  panFrame.addEventListener("pointermove", (event) => {
    if (!panDrag) return;
    panFrame.scrollLeft = panDrag.left - event.clientX + panDrag.x;
    panFrame.scrollTop = panDrag.top - event.clientY + panDrag.y;
  });
  const endPan = () => { panDrag = null; panFrame.classList.remove("dragging"); };
  panFrame.addEventListener("pointerup", endPan);
  panFrame.addEventListener("pointercancel", endPan);
  panFrame.addEventListener("lostpointercapture", endPan);
  // Concept labels stay between these rendered sizes when the view focuses on
  // a set of concepts. The zoom percentage alone cannot promise this: the
  // volume maps are laid out at different scales, so 500% gave 14 px labels in
  // one volume and 22 px in another (measured 2026-11-16).
  const LABEL_MIN_PX = 12,
    LABEL_MAX_PX = 15;
  let pendingFocus = null;
  // Show the concepts in `ids`. When they all fit with readable labels, fit
  // them. When they do not, stay at the smallest readable size and open on the
  // part of the map holding the most `priority` concepts (a chapter's taught
  // ones), counting the rest of `ids` as a tiebreaker. Centering on the whole
  // set instead can land between two clusters and show none of them.
  // With keepZoom, only pan: used to locate one concept at the current size.
  function focusNodes(ids, priority = null, keepZoom = false) {
    const svg = $("concept-map").querySelector("svg"),
      frame = document.querySelector(".map-frame");
    if (!svg || !frame) return;
    // A folded chapter box has no size yet; focus once the reader opens it.
    if (!frame.clientWidth || !svg.getBoundingClientRect().width) {
      pendingFocus = [ids, priority, keepZoom];
      return;
    }
    pendingFocus = null;
    const nodes = ids
      .map((id) => ({ id, el: nodeElement(id) }))
      .filter((n) => n.el)
      .map((n) => ({ ...n, b: n.el.getBBox() }));
    if (!nodes.length) return;
    // Rendered pixels per SVG unit at zoom 1, and the label size those give.
    const view = svg.viewBox.baseVal;
    const unitPx = svg.getBoundingClientRect().width / view.width / zoom;
    const fontUnits = parseFloat(svg.querySelector("g.node text")?.getAttribute("font-size")) || 16;
    const lo = LABEL_MIN_PX / (fontUnits * unitPx),
      hi = LABEL_MAX_PX / (fontUnits * unitPx);
    const availW = frame.clientWidth - 24,
      availH = frame.clientHeight - 24;
    const pad = 32 / (unitPx * lo); // about 32 px of margin at the readable floor
    const boundsAll = (list) => ({
      left: Math.min(...list.map((n) => n.b.x)),
      top: Math.min(...list.map((n) => n.b.y)),
      right: Math.max(...list.map((n) => n.b.x + n.b.width)),
      bottom: Math.max(...list.map((n) => n.b.y + n.b.height)),
    });
    const fitOf = (b) =>
      Math.min(
        availW / ((b.right - b.left + 2 * pad) * unitPx),
        availH / ((b.bottom - b.top + 2 * pad) * unitPx),
      );
    let box = boundsAll(nodes);
    const fit = fitOf(box);
    if (keepZoom) {
      // pan only
    } else if (fit >= lo) {
      setZoom(Math.min(hi, fit));
    } else {
      setZoom(lo);
      // The window the frame shows at this zoom, in SVG units.
      const winW = availW / (unitPx * zoom) - 2 * pad,
        winH = availH / (unitPx * zoom) - 2 * pad;
      const first = new Set(priority?.length ? priority : ids);
      const inside = (n, cx, cy) =>
        n.b.x >= cx - winW / 2 && n.b.x + n.b.width <= cx + winW / 2 &&
        n.b.y >= cy - winH / 2 && n.b.y + n.b.height <= cy + winH / 2;
      let best = null;
      // Try windows anchored on each concept, at its center and with it at
      // each corner, so a cluster can sit wholly inside one window.
      for (const n of nodes) {
        const cx0 = n.b.x + n.b.width / 2,
          cy0 = n.b.y + n.b.height / 2;
        const dx = winW / 2 - n.b.width / 2,
          dy = winH / 2 - n.b.height / 2;
        for (const [cx, cy] of [[cx0, cy0], [cx0 + dx, cy0 + dy], [cx0 - dx, cy0 + dy], [cx0 + dx, cy0 - dy], [cx0 - dx, cy0 - dy]]) {
          const shown = nodes.filter((m) => inside(m, cx, cy));
          const score = shown.reduce((s, m) => s + (first.has(m.id) ? 1000 : 1), 0);
          if (!best || score > best.score) best = { score, shown };
        }
      }
      // Center on the priority concepts in that window, not on everything in
      // it, so they open mid-frame rather than at an edge.
      const core = best.shown.filter((m) => first.has(m.id));
      box = boundsAll(core.length ? core : best.shown.length ? best.shown : nodes);
    }
    const { left, top, right, bottom } = box;
    const elements = nodes.map((n) => n.el);
    const frameBox = frame.getBoundingClientRect();
    const matrix = elements[0].getScreenCTM();
    const point = svg.createSVGPoint();
    point.x = (left + right) / 2;
    point.y = (top + bottom) / 2;
    const screen = point.matrixTransform(matrix);
    // Pan a named concept into the space beside the detail panel when it fits.
    const panel = keepZoom && document.querySelector(".embedded-map.has-selection .volume-concept-reader");
    const space = panel && panel.getBoundingClientRect().left - frameBox.left;
    const width = space && space >= elements[0].getBoundingClientRect().width ? space : frame.clientWidth;
    frame.scrollTo({
      left: frame.scrollLeft + screen.x - frameBox.left - width / 2,
      top: frame.scrollTop + screen.y - frameBox.top - frame.clientHeight / 2,
      behavior: "auto",
    });
  }
  function returnDestination() {
    if (!data || data.scope === "volume") return null;
    const volume = data.chapter.split("/")[0];
    if (overviewReturn?.map.startsWith(volume + ".")) return overviewReturn;
    const primary = catalog.maps.find((m) => m.scope === "volume" && m.chapter.startsWith(volume + "/"));
    return primary ? { map: primary.id, concept: null } : null;
  }
  function navigateMap(id) {
    overviewReturn = null;
    return loadMap(id);
  }
  async function loadMap(id, concept = null) {
    if (!id) return;

    const version = ++loadVersion;
    const directory = `maps/${encodeURIComponent(id)}`;
    $("concept-map").textContent = "Loading the concept map…";
    try {
      let nextData, svgText;
      if (embedded && embedded.maps[id]) {
        nextData = embedded.maps[id].graph;
        svgText = embedded.maps[id].svg;
      } else {
        const responses = await Promise.all([
          fetch(`${directory}/graph.json`),
          fetch(`${directory}/map.svg`),
        ]);
        if (responses.some((r) => !r.ok)) throw Error("Map unavailable");
        nextData = await responses[0].json();
        svgText = await responses[1].text();
      }
      const doc = new DOMParser().parseFromString(svgText, "image/svg+xml");
      if (doc.querySelector("parsererror")) throw Error("Invalid SVG");
      if (version !== loadVersion) return;
      if (graph) graph.destroy();
      data = nextData;
      byId = new Map(data.nodes.map((n) => [n.id, n]));
      selected = null;
      $("concept-map").replaceChildren(
        document.importNode(doc.documentElement, true),
      );
      graph =
        typeof cytoscape === "undefined"
          ? null
          : cytoscape({
              headless: true,
              styleEnabled: false,
              elements: [
                ...data.nodes.map((n) => ({ data: n })),
                ...data.edges.map((e) => ({ data: e })),
              ],
            });
      $("return-overview").hidden = !returnDestination();
      $("map-title").textContent = data.title;
      $("map-description").textContent = data.description;
      $("focus-question").textContent = data.title;
      const chapter = catalog.volumes
        .flatMap((v) => v.chapters)
        .find((ch) => ch.id === data.chapter);
      $("map-context").textContent =
        `${bookNames[data.chapter.split("/")[0]]} · ${data.scope === "volume" ? "Volume overview" : chapter.title} · ${data.edges.some((e) => e.status !== "reviewed") ? "Draft relationship map" : "Concept map"}`;
      $("download-map").href = `${directory}/map.svg`;
      $("download-map").download = `${id}.svg`;
      $("map-selector").value = id;
      $("concept-search").value = "";
      $("concept-detail").innerHTML = initialDetail;
      document.body.classList.remove("has-selection");
      data.nodes.forEach((n) => {
        const el = nodeElement(n.id);
        el.setAttribute("tabindex", "0");
        el.setAttribute("role", "button");
        el.setAttribute("aria-label", n.label);
        el.onclick = () => select(n.id);
        el.onkeydown = (e) => {
          if (e.key === "Enter" || e.key === " ") {
            e.preventDefault();
            select(n.id);
          }
        };
      });
      zoomMode = "initial";
      refit();
      const frame0 = document.querySelector(".map-frame");
      // Open on the middle of the map, where the volume's hub concepts sit.
      frame0.scrollTo({
        left: Math.max(0, (frame0.scrollWidth - frame0.clientWidth) / 2),
        top: Math.max(0, (frame0.scrollHeight - frame0.clientHeight) / 2),
      });
      renderIndex();
      renderChecks();
      renderCoverage();
      $("focus-connections").disabled = true;
      atlas?.mapLoaded(data);
      if (byId.has(concept)) select(concept);
      else {
        emphasize([]);
        saveSelection();
      }
    } catch {
      if (version === loadVersion)
        $("concept-map").textContent =
          "This map could not load. Choose another question or reload the page.";
    }
  }
  $("return-overview").onclick = () => { const back = returnDestination(); if (back) loadMap(back.map, back.concept); };
  $("zoom-in").onclick = () => setZoom(zoom * 1.25);
  $("zoom-out").onclick = () => setZoom(zoom / 1.25);
  $("zoom-fit").onclick = () => {
    zoomMode = "fit";
    refit();
    document.querySelector(".map-frame").scrollTo({ left: 0, top: 0 });
  };
  $("expand-map").hidden = window.parent === window;
  new ResizeObserver(refit).observe(
    document.querySelector(".map-frame"),
  );
  $("map-selector").onchange = () => navigateMap($("map-selector").value);
  $("concept-search").oninput = () => {
    if (!data) return;
    if (selected) {
      selected = null;
      $("concept-detail").innerHTML = initialDetail;
      document.body.classList.remove("has-selection");
      $("focus-connections").disabled = true;
      saveSelection();
    }
    renderIndex();
    const ids = matches().map((n) => n.id);
    emphasize(
      $("concept-search").value ? (ids.length ? ids : ["no-match"]) : [],
    );
  };
  $("reset-view").onclick = () => {
    if (!data) return;
    selected = null;
    $("concept-search").value = "";
    emphasize([]);
    renderIndex();
    saveSelection();
    $("concept-detail").innerHTML = initialDetail;
    $("focus-connections").disabled = true;
    document.body.classList.remove("has-selection");
  };
  // Embedded in a chapter the reader is an overlay on the map; its close
  // button clears the selection the same way "Show all connections" does.
  const closeReader = document.createElement("button");
  closeReader.type = "button";
  closeReader.className = "reader-close";
  closeReader.setAttribute("aria-label", "Close the concept details");
  closeReader.textContent = "×";
  closeReader.onclick = () => $("reset-view").click();
  document.querySelector(".volume-concept-reader")?.prepend(closeReader);
  window.addEventListener("hashchange", () => {
    if (data) {
      const id = new URLSearchParams(location.hash.slice(1)).get("concept");
      if (byId.has(id)) select(id);
    }
  });
  function traceStatement(edge) {
    if (edge) {
      $("reset-view").click();
      emphasize([edge.source, edge.target], edge);
    } else if ($("concept-map").classList.contains("tracing-connection")) {
      emphasize([]);
    }
  }
  atlas = window.MLSysVolume.init(catalog, navigateMap, focusNodes, saveSelection, traceStatement, select);
  $("focus-connections").onclick = () => {
    if (!selected) return;
    focusNodes([
      selected,
      ...data.edges
        .filter((e) => e.source === selected || e.target === selected)
        .flatMap((e) => [e.source, e.target]),
    ]);
  };
  if (!catalog.maps.length) {
    $("concept-map").textContent =
      "No concept maps have been authored for this scope yet.";
    return;
  }
  const requested =
    new URLSearchParams(location.search).get("map") ||
    new URLSearchParams(location.hash.slice(1)).get("map");
  const initial = catalog.maps.some((m) => m.id === requested)
    ? requested
    : (
        catalog.maps.find(
          (m) =>
            m.scope === "volume" &&
            (!catalog.chapter ||
              m.chapter.split("/")[0] === catalog.chapter.split("/")[0]),
        ) || catalog.maps[0]
      ).id;
  await loadMap(
    initial,
    new URLSearchParams(location.hash.slice(1)).get("concept"),
  );
})();
