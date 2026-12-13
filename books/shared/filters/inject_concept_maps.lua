-- Chapter learner graphs are authored in *_concepts.yml and compiled before render.
-- HTML only; inject after the existing learning-objectives block without editing prose.
local json = require("pandoc.json")

local function escape(value)
  return value:gsub("&", "&amp;"):gsub('"', "&quot;"):gsub("<", "&lt;"):gsub(">", "&gt;")
end

local taxonomy = "https://mlsysbook.ai/taxonomy/"

-- These are editorial reading pointers, independent of the map's teaching goals.
local function subject_links(subjects)
  if not subjects or #subjects == 0 then return "" end
  local links = {}
  for _, subject in ipairs(subjects) do
    table.insert(links, '<li><a href="' .. taxonomy .. '#subject=' .. escape(subject.id)
      .. '" target="_blank" rel="noopener"><span>' .. escape(subject.code)
      .. '</span> ' .. escape(subject.label) .. '</a></li>')
  end
  local list = '<ul class="chapter-subjects">' .. table.concat(links) .. '</ul>'
  if #links <= 4 then return list end
  return '<details class="chapter-subject-list"><summary>Related subjects (' .. #links
    .. ')</summary>' .. list .. '</details>'
end

local function chapter_map(entry)
  return '<details class="chapter-concept-map">'
    .. '<summary>Explore the concepts in this chapter</summary>'
    .. '<div class="chapter-taxonomy"><div class="chapter-map-row">'
    .. '<strong>ML Systems Taxonomy</strong>'
    .. '<a href="' .. taxonomy .. '" target="_blank" rel="noopener">See the full taxonomy ↗</a></div>'
    .. subject_links(entry.taxonomy_subjects) .. '</div>'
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
</style>
<script>
(() => {
  const box = document.querySelector(".chapter-concept-map");
  if (!box) return;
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
  if not ok then error("Concept map manifest is invalid; rerun binder concepts build") end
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
