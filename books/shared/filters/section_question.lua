-- =============================================================================
-- SECTION QUESTION FILTER (HTML, EPUB, and PDF)
-- =============================================================================
-- Every numbered section opens with the question it answers, printed under its
-- heading. The question is written once, in the section's contract block:
--
--   ## Physical Constraints on Deployment {#sec-...}
--
--   <!-- # SECTION CONTRACT
--   Question: >-
--     What sets the limits on each machine?
--   ...
--   -->
--
-- This filter reads it from there, so the printed line and the outline cannot
-- differ. It must run before strip_contracts.lua, which removes the blocks.
-- HTML and EPUB style the .section-question div with CSS. PDF uses
-- \sectionquestion{...}, defined in shared/tex/header-includes.tex.
-- A section whose block has no Question prints nothing.
-- =============================================================================

local function question(block)
  if block == nil or block.t ~= "RawBlock" or not block.format:match("^html") then
    return nil
  end
  if not block.text:match("^%s*<!%-%- # SECTION CONTRACT[ \t]*\r?\n") then
    return nil
  end
  local words, inside = {}, false
  for line in (block.text .. "\n"):gmatch("(.-)\r?\n") do
    if inside then
      -- The value ends at the next field, which starts in the first column.
      if not line:match("^%s+%S") then break end
      words[#words + 1] = line:match("^%s*(.-)%s*$")
    else
      local first = line:match("^Question:%s*(.-)%s*$")
      if first then
        inside = true
        if not first:match("^[>|][+-]?$") and first ~= "" then
          words[#words + 1] = first
        end
      end
    end
  end
  local text = table.concat(words, " ")
  text = text:match('^"(.*)"$') or text:match("^'(.*)'$") or text
  return text ~= "" and text or nil
end

function Blocks(blocks)
  local out, changed = pandoc.Blocks({}), false
  for i, block in ipairs(blocks) do
    out:insert(block)
    if block.t == "Header" and block.level == 2 then
      local text = question(blocks[i + 1])
      if text then
        local inlines = pandoc.utils.blocks_to_inlines(pandoc.read(text, "markdown").blocks)
        if FORMAT:match("latex") or FORMAT:match("pdf") then
          inlines:insert(1, pandoc.RawInline("latex", "\\sectionquestion{"))
          inlines:insert(pandoc.RawInline("latex", "}"))
          out:insert(pandoc.Plain(inlines))
        else
          out:insert(pandoc.Div({ pandoc.Para(inlines) }, pandoc.Attr("", { "section-question" })))
        end
        changed = true
      end
    end
  end
  return changed and out or nil
end
