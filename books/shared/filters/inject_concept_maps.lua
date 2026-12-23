-- Chapter learner graphs are authored in *_concepts.yml and compiled before render.
-- HTML only; inject after the existing learning-objectives block without editing prose.
local json = require("pandoc.json")

local function escape(value)
  return value:gsub("&", "&amp;"):gsub('"', "&quot;"):gsub("<", "&lt;"):gsub(">", "&gt;")
end

local taxonomy = "https://mlsysbook.ai/taxonomy/"

-- These are editorial reading pointers, independent of the map's teaching goals.
local function subject_links(subjects, shown)
  if not subjects or #subjects == 0 then return "" end
  local links = {}
  for _, subject in ipairs(subjects) do
    if not shown[subject.id] then
      table.insert(links, '<li><a href="' .. taxonomy .. '#subject=' .. escape(subject.id)
        .. '" target="_blank" rel="noopener"><span>' .. escape(subject.code)
        .. '</span> ' .. escape(subject.label) .. '</a></li>')
    end
  end
  if #links == 0 then return "" end
  local list = '<ul class="chapter-subjects">' .. table.concat(links) .. '</ul>'
  local heading = next(shown) and "Other subjects in this chapter" or "Related subjects"
  return '<details class="chapter-subject-list"><summary>' .. heading .. ' (' .. #links
    .. ')</summary>' .. list .. '</details>'
end

-- Binder resolves the selected relationship before Quarto runs. The chapter
-- supplies a teaching question and an exact section for each comparison.
local function field_example(example, shown)
  if not example then return "" end
  local rows, subjects, terms, seen = {}, {}, {}, {}
  local function term(node)
    local home = node.subject
    if not shown[home.id] then
      shown[home.id] = true
      table.insert(subjects, '<a href="' .. taxonomy .. '#subject=' .. escape(home.id)
        .. '" target="_blank" rel="noopener">' .. escape(home.code) .. ' '
        .. escape(home.label) .. '</a>')
    end
    if not seen[node.id] then
      seen[node.id] = true
      table.insert(terms, '<dt>' .. escape(node.label) .. '</dt><dd>'
        .. escape(node.definition) .. '</dd>')
    end
    return '<a href="' .. taxonomy .. '#concept=' .. escape(node.id)
      .. '" target="_blank" rel="noopener">' .. escape(node.label) .. '</a>'
  end
  for _, link in ipairs(example.links) do
    local source = term(link.source)
    local target = term(link.target)
    table.insert(rows, '<div class="field-case" data-relationship="' .. escape(link.relationship) .. '">'
      .. '<div class="field-statement">' .. source .. '<span>' .. escape(link.predicate)
      .. '</span>' .. target .. '</div><p>' .. escape(link.context)
      .. ' <a class="field-section no-external" href="#' .. escape(link.section) .. '">Read this section</a></p>'
      .. '<details><summary>When does this hold?</summary><p>' .. escape(link.conditions)
      .. '</p></details></div>')
  end
  local check = ""
  if example.check then
    check = '<details class="field-check"><summary>' .. escape(example.check.question)
      .. '</summary><p>' .. escape(example.check.answer) .. '</p></details>'
  end
  return '<div class="field-example"><div class="field-homes">' .. table.concat(subjects, ' · ')
    .. '</div><p class="field-question">' .. escape(example.question) .. '</p>'
    .. table.concat(rows) .. check .. '<details class="field-glossary"><summary>Look up the terms</summary><dl>'
    .. table.concat(terms) .. '</dl></details></div>'
end

local function chapter_map(entry)
  local shown = {}
  local example = field_example(entry.field_example, shown)
  return '<details class="chapter-concept-map" id="chapter-concepts">'
    .. '<summary>Explore the concepts in this chapter</summary>'
    .. '<div class="chapter-taxonomy"><div class="chapter-map-row">'
    .. '<strong>ML Systems Taxonomy</strong>'
    .. '<a href="' .. taxonomy .. '" target="_blank" rel="noopener">See the full taxonomy ↗</a></div>'
    .. example .. subject_links(entry.taxonomy_subjects, shown) .. '</div>'
    .. '<div class="chapter-map-row"><strong>Connections across chapters</strong>'
    .. '<a class="concept-map-expand" href="' .. escape(entry.viewer) .. '" target="_blank" rel="noopener">Open the full map ↗</a></div>'
    .. '<p class="chapter-map-lede">Select a concept on the map to follow a connection to another chapter.</p>'
    .. '<iframe class="concept-map-frame" src="' .. escape(entry.viewer) .. '" title="'
    .. escape(entry.title .. " concept map") .. '" loading="lazy" sandbox="allow-scripts allow-same-origin allow-popups allow-top-navigation-by-user-activation"></iframe></details>'
    .. [[
<style>
.chapter-concept-map { margin:1.4em 0; border:1px solid var(--bs-border-color,#dee2e6); border-left-width:3px; border-radius:.25rem; padding:.6em 1em }
.chapter-concept-map summary { cursor:pointer; color:inherit }
.chapter-concept-map > summary { font-weight:600; font-size:.95em }
.chapter-concept-map > div, .chapter-map-lede { font-size:.9em }
.chapter-map-row { display:flex; flex-wrap:wrap; gap:.2em 1em; justify-content:space-between; align-items:baseline }
.chapter-map-row a { font-size:.94em }
.chapter-taxonomy { margin:.85em 0; padding-bottom:.75em; border-bottom:1px solid var(--bs-border-color,#dee2e6) }
.chapter-subjects { display:flex; flex-wrap:wrap; gap:.3em 1.1em; list-style:none; padding:0; margin:.45em 0 0 }
.chapter-subjects li { margin:0; font-size:.94em }
.chapter-subjects span { font:600 .9em var(--bs-font-monospace,monospace); color:var(--bs-body-color,inherit) }
.chapter-subject-list { margin-top:.35em }
.chapter-map-lede { margin:.3em 0 .65em }
.chapter-concept-map iframe { display:block; width:100%; height:560px; border:0; background:transparent }
.field-example { margin:.45em 0 .7em; overflow-wrap:anywhere }
.field-example p { margin:.5em 0 }
.field-example .field-homes, .field-example .field-section { font-size:.93em }
.field-example .field-question { font-size:1.08em; font-weight:600; margin:.75em 0 }
.field-case + .field-case { margin-top:1em }
.field-statement { display:grid; grid-template-columns:minmax(0,1fr) minmax(0,.92fr) minmax(0,1fr); align-items:center; gap:.65em; text-align:center }
.field-statement a { color:inherit; border:1px solid currentColor; background:rgba(53,155,151,.10); border-radius:.45rem; padding:.45em; font-weight:600; text-decoration:underline; text-underline-offset:.15em }
.field-statement span { position:relative; border-bottom:1px solid currentColor; padding-bottom:.28em; line-height:1.3; font-size:.94em }
.field-statement span::after { content:""; position:absolute; bottom:-.27em; right:.05em; width:.5em; height:.5em; border:solid currentColor; border-width:1px 1px 0 0; transform:rotate(45deg) }
.field-example details { margin-top:.45em }
.field-example details p, .field-glossary dl { margin:.45em 0 .45em .45em; padding-left:.8em; border-left:2px solid var(--bs-border-color,#adb5bd) }
.field-glossary dd { margin:0 0 .5em }
.field-check summary { font-weight:600 }
@media (max-width:600px) {
  .chapter-concept-map { padding:.55em .7em }
  .field-statement { grid-template-columns:1fr; gap:.3em; justify-items:center }
  .field-statement a { width:100%; padding:.35em }
  .field-statement span { border:0; padding:0; max-width:100% }
  .field-statement span::after { content:" ↓"; position:static; border:0; transform:none }
}
</style>
<script>
(() => {
  const box = document.querySelector(".chapter-concept-map");
  if (!box) return;
  // A direct link to the example should reveal it. Other chapter visits
  // leave the disclosure under the reader's control.
  const revealExample = () => {
    if (location.hash !== "#" + box.id) return;
    box.open = true;
    // The desktop header includes a dismissible announcement. Its height
    // varies by volume and viewport. On narrow screens it scrolls away.
    const header = document.getElementById("quarto-header");
    if (!header || getComputedStyle(header).position !== "fixed") return;
    box.style.scrollMarginTop = (header.offsetHeight + 12) + "px";
    const top = box.getBoundingClientRect().top;
    if (top >= -1 && top < header.getBoundingClientRect().bottom) {
      box.scrollIntoView({ block: "start", behavior: "instant" });
    }
  };
  revealExample();
  window.addEventListener("load", revealExample, { once: true });
  window.addEventListener("hashchange", revealExample);
  const frame = box.querySelector("iframe");
  const link = box.querySelector(".concept-map-expand");
  // Let the chapter scroll normally as the reader reveals the question or
  // wraps the controls on a phone. The map keeps its own pan and zoom.
  const fitFrame = () => {
    const content = frame.contentDocument?.querySelector(".concept-explorer");
    if (!content || !window.ResizeObserver) return;
    new ResizeObserver(() => {
      if (content.offsetHeight) frame.style.height = content.offsetHeight + "px";
    }).observe(content);
  };
  frame.addEventListener("load", fitFrame);
  fitFrame();
  window.addEventListener("message", event => {
    const state = event.data;
    if (event.source !== frame.contentWindow || event.origin !== location.origin ||
        state?.type !== "mlsys-concept-map-state" || typeof state.map !== "string") return;
    const url = new URL(frame.src, location.href);
    url.searchParams.set("map", state.map);
    if (typeof state.chapter === "string" && state.chapter) url.searchParams.set("chapter", state.chapter);
    url.hash = state.concept ? "concept=" + encodeURIComponent(state.concept) : "";
    link.href = url.href;
  });
})();
</script>]]
end

local function inject(doc)
  if not quarto.doc.is_format("html:js") then return nil end
  local input = (quarto.doc.input_file or ""):gsub("\\", "/")
  local volume, chapter = input:match("(vol%d+)/([^/]+)/[^/]+%.qmd$")
  if not volume then return nil end
  local root = quarto.project.directory or "."
  local file = io.open(root .. "/_build/concepts/chapters.json", "r")
  if not file then return nil end
  local raw = file:read("*all")
  file:close()
  local ok, manifest = pcall(json.decode, raw)
  if not ok then error("Concept map manifest is invalid; rerun ./taxonomy/taxonomy build") end
  local entry = manifest[volume] and manifest[volume][chapter]
  if not entry then return nil end
  local markup = chapter_map(entry)
  local added = false
  doc = doc:walk({Div = function(div)
    if not added and div.classes:includes("callout-learning-objectives") then
      added = true
      return {div, pandoc.RawBlock("html", markup)}
    end
  end})
  if not added then error("Chapter concept map needs a learning-objectives block: " .. input) end
  return doc
end

return {{Pandoc = inject}}
