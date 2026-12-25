-- inject_slides.lua
--
-- Adds one row of buttons under the chapter title for the chapter's materials:
--   [Study sheet] [Slides, part 1] [Slides, part 2] [Self-check questions]
-- and, since 2026-12-25, a second row for the volume's companions:
--   Also in the curriculum: Build TinyTorch · Model MLSys·im · Deploy Hardware Kits ...
-- An item is left out when the chapter does not have it. The last one jumps to
-- the chapter's first self-check. The row is styled in _base-styles.scss.
--
-- The links come from two JSON manifests written at pre-render time (see
-- project.pre-render in _quarto-html-volN.yml):
--   _build/slides/lectures.json      by slides/tools/lectures.py
--     { "vol1": { "04_data_engineering": { "slides_url": ..., "lectures":
--         [ { "label": "Part 1", "url": ... }, ... ] } } }
--   _build/studysheets/manifest.json by studysheets/build.py
--     { "vol1": { "04_data_engineering": { "url": ... } } }
-- The deck folders and the *_studysheet.tex files are the single sources of
-- truth; this filter never names a chapter or a URL itself.
--
-- HTML-only. shared/html/filters.yml lists it and pdf/ and epub/ do not;
-- as with quizzes.lua, the format check runs inside the Pandoc
-- handler, not at load time. With no manifest, or a page that is not a
-- chapter with lectures, the filter returns the document unchanged.

local json = require("pandoc.json")

local SLIDES_MANIFEST = "_build/slides/lectures.json"
local SHEETS_MANIFEST = "_build/studysheets/manifest.json"
-- The companions a whole volume offers (TinyTorch, MLSys·im, kits, StaffML).
-- Volume level, not chapter level: see the note inside the file.
local COMPANIONS = "config/shared/html/chapter-companions.json"

-- volN/<chapter>/<chapter>.qmd -> "volN", "<chapter>"
local function current_chapter()
  local input = (quarto and quarto.doc and quarto.doc.input_file)
    or (PANDOC_STATE and PANDOC_STATE.input_files and PANDOC_STATE.input_files[1])
    or ""
  input = input:gsub("\\", "/")
  local vol, chapter, stem = input:match("(vol%d+)/([^/]+)/([^/]+)%.qmd$")
  if vol and stem == chapter then
    return vol, chapter
  end
  return nil, nil
end

local function load_manifest(name)
  local dir = (quarto and quarto.project and quarto.project.directory) or "."
  local f = io.open(dir .. "/" .. name, "r")
  if not f then return nil end
  local content = f:read("*all")
  f:close()
  local ok, data = pcall(json.decode, content)
  if not ok or type(data) ~= "table" then
    io.stderr:write("[Slides Filter] Could not parse " .. name .. "; its links are left out\n")
    return nil
  end
  return data
end

local function entry_for(name, vol, chapter)
  local manifest = load_manifest(name)
  return manifest and manifest[vol] and manifest[vol][chapter] or nil
end

-- The id of the chapter's first self-check callout; quizzes.lua runs first and
-- writes them.
local function first_quiz(doc)
  local id
  doc:walk({ Div = function(div)
    if not id and div.classes:includes("callout-quiz-question") and div.identifier ~= "" then
      id = div.identifier
    end
  end })
  return id
end

local function materials_row(slides, sheet, quiz)
  local items = pandoc.List({})
  local function add(label, url)
    items:insert({ pandoc.Plain({ pandoc.Link(label, url) }) })
  end
  if sheet then add(sheet.draft and "Study sheet (draft)" or "Study sheet", sheet.url) end
  if slides then
    local lectures = slides.lectures or {}
    if #lectures > 1 then
      for _, lec in ipairs(lectures) do
        add("Slides, " .. lec.label:gsub("^Part", "part"), lec.url)
      end
    else
      add("Slides", slides.slides_url)
    end
  end
  if quiz then add("Self-check questions", "#" .. quiz) end
  return pandoc.Div({ pandoc.BulletList(items) }, pandoc.Attr("", { "chapter-slides" }))
end

-- A second, quieter row: where the rest of the curriculum picks this volume up.
-- Each link carries its verb, the same ones the landing page uses.
local function companions_row(vol)
  local all = load_manifest(COMPANIONS)
  local list = all and all[vol]
  if type(list) ~= "table" or #list == 0 then return nil end
  local items = pandoc.List({})
  for _, c in ipairs(list) do
    local link = pandoc.Link({
      pandoc.Span(c.verb, pandoc.Attr("", { "chapter-further-verb" })),
      pandoc.Str(" " .. c.label)
    }, c.url)
    items:insert({ pandoc.Plain({ link }) })
  end
  return pandoc.Div({
    pandoc.Para({ pandoc.Str("Also in the curriculum") }),
    pandoc.BulletList(items)
  }, pandoc.Attr("", { "chapter-further" }))
end

local function inject_slides(doc)
  if not quarto.doc.is_format("html:js") then return nil end
  local vol, chapter = current_chapter()
  if not vol then return nil end
  local slides = entry_for(SLIDES_MANIFEST, vol, chapter)
  local sheet = entry_for(SHEETS_MANIFEST, vol, chapter)
  if not slides and not sheet then return nil end
  local row = materials_row(slides, sheet, first_quiz(doc))
  local further = companions_row(vol)
  if further then
    row = pandoc.Div({ row, further }, pandoc.Attr("", { "chapter-materials" }))
  end

  -- Directly under the chapter's level-1 header. In the website build that
  -- header sits inside a wrapper Div, not at the top level of the body, so
  -- the search looks one level into Divs. With no header at all, the line
  -- goes first in the body, right below Quarto's title block. (Until
  -- 2026-11-20 the filter searched the top level only, never found the
  -- header, and the slide links never appeared on the website.)
  local function after_h1(blocks)
    for i, block in ipairs(blocks) do
      if block.t == "Header" and block.level == 1 then
        -- The chapter's subtitle, when it has one, stays next to its title.
        local nxt = blocks[i + 1]
        local has_subtitle = nxt and nxt.t == "Div"
          and nxt.classes:includes("chapter-subtitle")
        blocks:insert(i + (has_subtitle and 2 or 1), row)
        return true
      end
      if block.t == "Div" and after_h1(block.content) then
        return true
      end
    end
    return false
  end
  -- A chapter's subtitle stays next to its title, so the line follows it.
  local function after_subtitle(blocks)
    for i, block in ipairs(blocks) do
      if block.t == "Div" then
        if block.classes:includes("chapter-subtitle") then
          blocks:insert(i + 1, row)
          return true
        end
        if after_subtitle(block.content) then
          return true
        end
      end
    end
    return false
  end
  if not after_subtitle(doc.blocks) and not after_h1(doc.blocks) then
    doc.blocks:insert(1, row)
  end
  io.stderr:write("[Slides Filter] Linked " .. (slides and "slides" or "")
    .. (slides and sheet and " + " or "") .. (sheet and "study sheet" or "")
    .. " for " .. vol .. "/" .. chapter .. "\n")
  return doc
end

return {
  { Pandoc = inject_slides }
}
