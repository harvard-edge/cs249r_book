-- quizzes.lua
--
-- A self-check question sits in its chapter, at the end of the `##` section it
-- tests:
--
--   ::: {.quiz type="mcq" answer="B"}
--   Question text.
--
--   a. First choice
--   b. Second choice
--
--   ::: {.answer}
--   Why B is right.
--
--   *Learning Objective*: What the question practices.
--   :::
--   :::
--
-- `type` is mcq, tf, fill, short, or order. Only mcq takes `answer`, the letter
-- of the right choice; the page prints "The correct answer is B." from it.
--
-- The website gathers a section's questions into one collapsed callout, each
-- with its answer in a closed <details>. PDF and EPUB carry no quizzes, so
-- every format lists this filter and all but the website drop the blocks.
-- EPUB counts as "html" to Quarto, hence the "html:js" test. Every format
-- validates every question, and a malformed one stops the build: the worst
-- outcomes here are a wrong key or an answer shown beside its question.
--
-- SocratiQ (socratiq/src_reader/progress/checkpoints.js) reads this markup and
-- recognizes a question by its text and choices, so both must stay stable.

local TYPES = { mcq = true, tf = true, fill = true, short = true, order = true }
local MAX_CHOICES = 4 -- the choices the stylesheet can mark as correct

-- Quarto reports a filter's error() and still publishes the page, so exit.
local function fail(section, message)
  io.stderr:write("[Quiz] " .. (section or "no section") .. ": " .. message .. "\n")
  os.exit(1)
end

local function has_class(block, class)
  return block.t == "Div" and block.classes:includes(class)
end

local function text_of(blocks)
  return (pandoc.utils.stringify(blocks):gsub("%s+", " "))
end

-- Raw HTML could close the <details> early, and a footnote prints outside it.
local function check_content(blocks, section)
  local function reject(what)
    return function() fail(section, what .. " is not allowed in a question") end
  end
  blocks:walk({
    RawBlock = function(raw) if raw.format:match("html") then reject("raw HTML")() end end,
    RawInline = function(raw) if raw.format:match("html") then reject("raw HTML")() end end,
    Note = reject("a footnote"),
    Header = reject("a heading"),
    Div = function(div)
      if has_class(div, "quiz") or has_class(div, "answer") then reject("a nested .quiz or .answer")() end
    end,
  })
end

local function check_choices(choices, section)
  if choices.t ~= "OrderedList" then fail(section, "an mcq must end with its lettered choices") end
  local attributes = choices.listAttributes
  if attributes.style ~= "LowerAlpha" or attributes.start ~= 1 then
    fail(section, "choices must be lettered a., b., c., in order")
  end
  if #choices.content < 2 or #choices.content > MAX_CHOICES then
    fail(section, "an mcq needs 2 to " .. MAX_CHOICES .. " choices")
  end
  local seen = {}
  for _, choice in ipairs(choices.content) do
    -- Markdown keeps math and formatting, so choices that differ only there stay distinct.
    local key = pandoc.write(pandoc.Pandoc(choice), "markdown")
    if #choice ~= 1 or choice[1].t ~= "Plain" then
      fail(section, "each choice is one line, with no blank line between choices")
    end
    if text_of(choice) == "" or seen[key] then fail(section, "a choice is empty or repeated") end
    seen[key] = true
  end
end

local function parse(quiz, section)
  local kind, key = quiz.attributes.type, quiz.attributes.answer
  if not TYPES[kind or ""] then fail(section, "unknown question type '" .. tostring(kind) .. "'") end

  for name in pairs(quiz.attributes) do
    if name ~= "type" and name ~= "answer" then fail(section, "unknown setting '" .. name .. "'") end
  end
  if text_of(quiz):find("{python}", 1, true) then fail(section, "a {python} value was never filled in") end

  local prompt, answer = pandoc.Blocks{}, nil
  for _, block in ipairs(quiz.content) do
    if answer then fail(section, "text after the .answer block") end
    if has_class(block, "answer") then answer = block.content else prompt:insert(block) end
  end
  check_content(prompt, section)
  check_content(pandoc.Blocks(answer or {}), section)
  if not answer or #answer == 0 then fail(section, "a question has no .answer block") end
  if #prompt == 0 or prompt[1].t ~= "Para" then fail(section, "a question must open with its text") end
  if answer[1].t ~= "Para" then
    fail(section, "an answer must open with a sentence; write '16\\. Text' if it opens with a number")
  end
  local closing = answer[#answer]
  if #answer < 2 or not text_of(closing):match("^Learning Objective: %S") then
    fail(section, "an answer must end with '*Learning Objective*: ...'")
  end

  if kind == "mcq" then
    local choices = prompt[#prompt]
    check_choices(choices, section)
    local index = key and key:match("^[A-Z]$") and key:byte() - 64
    if not index or index > #choices.content then
      fail(section, "an mcq needs answer=\"X\", the capital letter of one of its choices")
    end
    if text_of(answer[1]):match("^The correct answer is") then
      fail(section, "leave out 'The correct answer is X.'; the page adds it from the answer letter")
    end
    return prompt, answer, key, index
  elseif key then
    fail(section, "only an mcq takes an answer letter")
  end
  return prompt, answer
end

local function quiz_item(prompt, answer, key, index)
  if key then
    answer[1].content = pandoc.Inlines("The correct answer is " .. key .. ".")
      .. pandoc.Inlines{pandoc.Space()} .. answer[1].content
  end
  local item = pandoc.Blocks(prompt)
  item:insert(pandoc.RawBlock("html",
    '<details class="quiz-reveal"><summary>Answer</summary><div class="quiz-reveal-body">'))
  item:extend(answer)
  item:insert(pandoc.RawBlock("html", "</div></details>"))
  return { pandoc.Div(item, pandoc.Attr("", {"quiz-item"}, key and {["data-key"] = tostring(index)} or {})) }
end

-- Quarto ends a page with hidden blocks of its own and marks source files in a
-- PDF or EPUB with comments. These may follow a question; an author's text may not.
local function from_quarto(block)
  if has_class(block, "hidden") then
    return #block.content == 0 or block.identifier:match("^quarto%-") ~= nil
  end
  local raw = block.t == "Para" and #block.content == 1 and block.content[1] or block
  return (raw.t == "RawBlock" or raw.t == "RawInline") and raw.text:match("^<!%-%- quarto%-file%-metadata") ~= nil
end

local function place(doc)
  local website = quarto.doc.is_format("html:js")
  local out, items, trailing, section = pandoc.Blocks{}, {}, {}, nil

  -- The callout id is a stable deep link to the section's questions.
  local function close()
    if #items > 0 and website then
      out:insert(pandoc.Div({pandoc.OrderedList(items)},
        pandoc.Attr("quiz-question-" .. section, {"callout", "callout-quiz-question"})))
    end
    out:extend(trailing)
    items, trailing = {}, {}
  end

  for _, block in ipairs(doc.blocks) do
    if has_class(block, "quiz") then
      if (section or "") == "" then fail(section, "a question needs a ## section with an id above it") end
      table.insert(items, quiz_item(parse(block, section)))
    elseif from_quarto(block) then
      table.insert(#items > 0 and trailing or out, block)
      -- A comment block, unlike an inline one, starts the next chapter.
      if block.t == "RawBlock" then
        close()
        section = nil
      end
    else
      if block.t == "Header" and block.level <= 2 then
        close()
        section = block.level == 2 and block.identifier or nil
      elseif #items > 0 then
        fail(section, "questions must be the last thing in their ## section")
      end
      out:insert(block)
    end
  end
  close()
  doc.blocks = out

  -- Anything left would print as plain text, answer included.
  doc:walk({ Div = function(div)
    for _, class in ipairs({"quiz", "answer"}) do
      if div.classes:includes(class) then
        fail(nil, "a ." .. class .. " block is misplaced: '" .. text_of(div):sub(1, 60) .. "'")
      end
    end
  end })
  return doc
end

return {{ Pandoc = place }}
