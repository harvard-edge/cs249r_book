-- figure_lightness.lua
--
-- In dark mode the website inverts drawings and plots (_dark-mode-base.scss).
-- That would make a caption such as "darker tiles hold more zeros" wrong, so a
-- figure whose caption speaks of light, dark, black, or white parts is marked
-- data-keep-light and stays on a light card.
--
-- HTML-only; listed in shared/html/filters.yml.

local WORDS = { "dark", "darker", "darkest", "light", "lighter", "lightest",
                "black", "white", "pale", "paler", "shade", "shades", "shading" }

local function speaks_of_lightness(text)
  local padded = " " .. text:lower():gsub("[^%a]+", " ") .. " "
  for _, word in ipairs(WORDS) do
    if padded:find(" " .. word .. " ", 1, true) then return true end
  end
  return false
end

-- Quarto has already turned most figures into FloatRefTarget nodes here.
local function mark(el)
  if not (el.identifier or ""):match("^fig%-") then return nil end
  local text = el.attributes["fig-cap"] or ""
  if el.caption_long then
    text = text .. " " .. pandoc.utils.stringify(el.caption_long)
  elseif el.t == "Div" then
    text = text .. " " .. pandoc.utils.stringify(el)
  end
  if speaks_of_lightness(text) then
    el.attributes["data-keep-light"] = "true"
    return el
  end
end

return { { Div = mark, FloatRefTarget = mark } }
