-- Expand the generated notation macros (shared/_includes/_macros.tex) in every
-- formula. HTML and PDF load the macro file themselves. An EPUB carries MathML,
-- which Pandoc can only write once each \Macro is replaced by its definition.
local macros

local function load_macros()
  macros = {}
  local dir = os.getenv("QUARTO_PROJECT_DIR") or "."
  local path = dir .. "/shared/_includes/_macros.tex"
  local f = io.open(path)
  if not f then error("[Macros] Cannot open " .. path) end
  for line in f:lines() do
    local name, body = line:match("^\\newcommand{\\(%a+)}(%b{})%s*$")
    if name then macros[name] = body:sub(2, -2) end
  end
  f:close()
end

local function expand(tex)
  -- \Glyph{x} is the only macro with an argument; it prints the argument.
  tex = tex:gsub("\\Glyph(%b{})", function(arg) return arg:sub(2, -2) end)
  for _ = 1, 10 do
    local changed = false
    tex = tex:gsub("()\\(%a+)(%s*)()", function(before, name, space, after)
      local body = macros[name]
      if not body then return nil end
      changed = true
      -- Keep letters apart from a command they would otherwise run into.
      if body:match("^%a") and tex:sub(1, before - 1):match("\\%a+$") then
        body = " " .. body
      end
      if body:match("\\%a+$") and tex:sub(after, after):match("%a") then
        return body .. " "
      end
      return body .. space
    end)
    if not changed then break end
  end
  return tex
end

function Math(el)
  if not macros then load_macros() end
  local text = expand(el.text)
  if text ~= el.text then
    el.text = text
    return el
  end
end

-- A display written as a bare \begin{gather*} arrives as raw TeX, and Quarto
-- turns it into a formula after this filter has run.
local function expand_raw(el)
  if not (el.format == "tex" or el.format == "latex") then return end
  if not el.text:find("^%s*\\begin%s*{") then return end
  if not macros then load_macros() end
  el.text = expand(el.text)
  return el
end

RawBlock = expand_raw
RawInline = expand_raw
