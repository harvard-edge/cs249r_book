-- inject_quizzes.lua
--
-- Puts each chapter's section self-checks into the HTML book.
--
-- HTML only: config/shared/html/filters.yml lists this filter and the PDF and
-- EPUB filter lists do not, so those formats carry no quizzes.
--
-- A chapter names its quiz file in front matter (`quiz: <slug>_quizzes.json`).
-- For every `##` section whose anchor matches a quiz `section_id`, the filter
-- appends one "Self-Check: Question" callout at the end of that section. Each
-- question carries its own answer in a closed <details> right under it, so a
-- reader checks one answer without leaving the section. A section ends at the
-- next `##`, at an H1, or at the chapter's `::: {.quiz-end}` marker, which is
-- dropped from the output.
--
-- Quiz text may refer to a chapter value as `{python} Class.value_str`. The
-- chapter's last cell resolves those (binder/tools/quizzes.py) and leaves the
-- finished JSON in a `.quiz-data` div, which this filter reads in place of the
-- file and drops from the page.
--
-- The filter reads question_type, question, choices, answer, and
-- learning_objective. Other fields in the JSON (prerequisites, metadata) are
-- for tooling and never reach the page.

local json  = require("pandoc.json")
local utils = pandoc.utils

-- section_id ("#sec-...") -> list of questions, from the chapter's quiz file
local quiz_sections = {}
local quiz_path = nil
local has_references = false   -- the file on disk still holds `{python}` text

local function load_quiz_json(content, path)
  local ok, data = pcall(json.decode, content)
  if not ok or type(data) ~= "table" or type(data.sections) ~= "table" then
    io.stderr:write("❌ [QUIZ] Failed to parse JSON from file: " .. path .. "\n")
    return
  end
  quiz_sections = {}
  for _, s in ipairs(data.sections) do
    local qd = s.quiz_data
    if qd and qd.quiz_needed and qd.questions then
      quiz_sections[s.section_id] = qd.questions
    end
  end
end

local function load_quiz_file(path)
  local f, err = io.open(path, "r")
  if not f then
    io.stderr:write("❌ [QUIZ] Failed to open file: " .. path .. " - " .. (err or "unknown error") .. "\n")
    return
  end
  local content = f:read("*all")
  f:close()

  quiz_path = path
  has_references = content:find("{python}", 1, true) ~= nil
  load_quiz_json(content, path)
end

-- Parse each field in isolation. List markers and emphasis inside a prompt
-- belong to that prompt and must never close a question or its answer.
local function markdown(text)
  return pandoc.read(text, "markdown").blocks
end

local function question_blocks(q)
  local question = q.question
  if q.question_type == "ORDER" then
    -- Some prompts put (1) or 1. immediately after the instruction.
    -- A blank line lets Pandoc recognize the sequence as a nested list.
    question = question:gsub("([^\n])\n(%(1%)%s)", "%1\n\n%2", 1)
    question = question:gsub("([^\n])\n(1%.%s)", "%1\n\n%2", 1)
  end
  local blocks = markdown(question)
  if q.question_type == "MCQ" and q.choices and #q.choices > 0 then
    local choices = {}
    for _, choice in ipairs(q.choices) do
      local item = markdown(choice)
      if #item == 1 and item[1].t == "Para" then
        item[1] = pandoc.Plain(item[1].content)
      end
      table.insert(choices, item)
    end
    blocks:insert(pandoc.OrderedList(choices, pandoc.ListAttributes(1, "LowerAlpha", "OneParen")))
  end
  return blocks
end

-- One question with its answer in a closed <details> under it. For an MCQ the
-- item records the keyed choice (1-4) in data-key; the stylesheet highlights
-- that choice once the answer is open (_base-styles.scss).
local function quiz_item(q)
  local blocks = question_blocks(q)
  blocks:insert(pandoc.RawBlock("html",
    '<details class="quiz-reveal"><summary>Answer</summary><div class="quiz-reveal-body">'))
  -- An answer such as "16. Scores grow ..." opens with its value, not a list marker.
  local answer = (q.answer or ""):gsub("^(%d+)([.)])(%s)", "%1\\%2%3")
  blocks:extend(markdown(answer))
  if q.learning_objective then
    blocks:extend(markdown("*Learning Objective*: " .. q.learning_objective))
  end
  blocks:insert(pandoc.RawBlock("html", '</div></details>'))
  local attrs = {}
  if q.question_type == "MCQ" then
    local letter = (q.answer or ""):match("^The correct answer is ([A-D])%.")
    if letter then attrs["data-key"] = tostring(letter:byte() - 64) end
  end
  return {pandoc.Div(blocks, pandoc.Attr("", {"quiz-item"}, attrs))}
end

-- The section's callout; its id (quiz-question-<anchor>) is a stable deep link.
local function quiz_callout(questions, section_id)
  local items = {}
  for _, q in ipairs(questions) do
    table.insert(items, quiz_item(q))
  end
  if #items == 0 then return nil end
  local id = "quiz-question-" .. section_id:gsub("^#", "")
  return pandoc.Div(pandoc.Blocks{pandoc.OrderedList(items)},
    pandoc.Attr(id, {"callout", "callout-quiz-question"}, {}))
end

local function handle_meta(meta)
  if meta.quiz then
    load_quiz_file(utils.stringify(meta.quiz))
  end
  return meta
end

-- Take the resolved quiz out of the document, if the chapter emitted one.
local function take_quiz_data(doc)
  local resolved = nil
  doc = doc:walk({
    Div = function(div)
      if not div.classes:includes("quiz-data") then return nil end
      div:walk({ CodeBlock = function(code) resolved = code.text end })
      return {}
    end
  })
  if resolved then
    load_quiz_json(resolved, quiz_path or "quiz-data")
  elseif has_references then
    error("[QUIZ] " .. quiz_path .. " refers to chapter values, but the chapter has no emit_quiz cell")
  end
  return doc
end

local function insert_quizzes(doc)
  doc = take_quiz_data(doc)
  if not next(quiz_sections) then return doc end

  local out = {}
  local pending = nil   -- callout for the section being walked
  local injected = 0

  local function flush()
    if pending then
      table.insert(out, pending)
      injected = injected + 1
      pending = nil
    end
  end

  for _, b in ipairs(doc.blocks) do
    if b.t == "Div" and b.attr.classes:includes("quiz-end") then
      flush()
    elseif b.t == "Header" and b.level <= 2 then
      flush()
      table.insert(out, b)
      if b.level == 2 then
        local qs = quiz_sections["#" .. b.identifier]
        if qs then pending = quiz_callout(qs, "#" .. b.identifier) end
      end
    else
      table.insert(out, b)
    end
  end
  flush()

  -- A chapter whose anchors match no quiz section passes through untouched.
  if injected == 0 then return doc end
  io.stderr:write("✅ [Quiz Filter] 📊 SUMMARY: " .. injected .. " quiz sections injected\n")
  doc.blocks = out
  return doc
end

return {
  { Meta   = handle_meta   },
  { Pandoc = insert_quizzes }
}
