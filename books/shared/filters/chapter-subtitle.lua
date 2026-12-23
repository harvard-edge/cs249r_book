-- =============================================================================
-- CHAPTER SUBTITLE FILTER (PDF/LaTeX only)
-- =============================================================================
-- Each chapter opens with one short question under its title:
--
--   # Distributed Training {#sec-distributed-training-systems}
--
--   ::: {.chapter-subtitle}
--   How should training be divided across the fleet?
--   :::
--
-- HTML and EPUB style the div with CSS. In PDF this filter turns it into
-- \chaptersubtitle{...}, defined in shared/tex/header-includes.tex, which sets
-- the line in the space between the title and the cover image.
-- =============================================================================

if not (FORMAT:match("latex") or FORMAT:match("pdf")) then
  return {}
end

function Div(el)
  if not el.classes:includes("chapter-subtitle") then
    return nil
  end
  local inlines = pandoc.utils.blocks_to_inlines(el.content)
  inlines:insert(1, pandoc.RawInline("latex", "\\chaptersubtitle{"))
  inlines:insert(pandoc.RawInline("latex", "}"))
  return pandoc.Plain(inlines)
end
