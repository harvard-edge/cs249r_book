-- =============================================================================
-- CONTRACT BLOCK FILTER (HTML and EPUB)
-- =============================================================================
-- A chapter states its outline in comments that only authors read:
--
--   <!-- # SECTION CONTRACT
--   Job:
--     Turn the work of a run into time, energy, and cost.
--   -->
--
-- Pandoc copies HTML comments into web pages and EPUB files. This filter
-- removes the contract blocks so the outline stays in the source. Other
-- comments pass through unchanged. PDF output never contains HTML comments.
-- docs/CONTRACT_BLOCKS.md describes the blocks.
-- =============================================================================

local function is_contract(text)
  return text:match("^%s*<!%-%- # CHAPTER CONTRACT") or text:match("^%s*<!%-%- # SECTION CONTRACT")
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
