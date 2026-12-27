-- =============================================================================
-- CONTRACT BLOCK FILTER (HTML and EPUB)
-- =============================================================================
-- A chapter states its outline in comments that only authors read:
--
--   <!-- # SECTION CONTRACT
--   Question: >-
--     What determines the time, energy, and rental cost of a planned run?
--   ...
--   -->
--
-- Pandoc copies HTML comments into web pages and EPUB files. This filter
-- removes the contract blocks so the outline stays in the source. Other
-- comments pass through unchanged. PDF output never contains HTML comments.
-- docs/CONTRACT_BLOCKS.md describes the blocks.
-- =============================================================================

local function is_contract(text)
  -- The marker fills its line, as binder/topics/contracts/blocks.py requires.
  return text:match("^%s*<!%-%- # CHAPTER CONTRACT[ \t]*\r?\n")
    or text:match("^%s*<!%-%- # SECTION CONTRACT[ \t]*\r?\n")
end

function RawBlock(el)
  if el.format == "html" and is_contract(el.text) then
    return {}
  end
  return nil
end

function RawInline(el)
  if el.format == "html" and is_contract(el.text) then
    return {}
  end
  return nil
end
