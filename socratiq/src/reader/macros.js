// Book notation macros. Every book page defines its symbols as hidden
// \newcommand definitions that MathJax reads. Readers and models only know
// standard TeX, so captured math is expanded before it is sent, and answers
// that echo a book macro still render.

const NEWCOMMAND = /\\(?:re)?newcommand\s*\{?\s*\\([A-Za-z]+)\s*\}?\s*(?:\[(\d)\])?\s*\{/g;
const MAX_DEPTH = 8;
const MAX_EXPANDED_LENGTH = 20_000;
const cache = new WeakMap();

function readGroup(text, open) {
  // `open` indexes a "{"; returns the group's content and the index after "}".
  let depth = 0;
  for (let index = open; index < text.length; index += 1) {
    const char = text[index];
    if (char === '\\') { index += 1; continue; }
    if (char === '{') depth += 1;
    else if (char === '}') {
      depth -= 1;
      if (depth === 0) return { content: text.slice(open + 1, index), end: index + 1 };
    }
  }
  return null;
}

/** Parse \newcommand definitions into a Map of name → {params, body}. */
export function parseMacroDefinitions(text) {
  const macros = new Map();
  const source = String(text || '');
  NEWCOMMAND.lastIndex = 0;
  let match;
  while ((match = NEWCOMMAND.exec(source))) {
    const group = readGroup(source, NEWCOMMAND.lastIndex - 1);
    if (!group) break;
    macros.set(match[1], { params: Number(match[2] || 0), body: group.content });
    NEWCOMMAND.lastIndex = group.end;
  }
  return macros;
}

function readArgument(tex, index) {
  let cursor = index;
  while (tex[cursor] === ' ') cursor += 1;
  if (tex[cursor] === '{') {
    const group = readGroup(tex, cursor);
    return group ? { value: group.content, end: group.end } : null;
  }
  if (tex[cursor] === '\\') {
    const name = /^\\(?:[A-Za-z]+|.)/.exec(tex.slice(cursor));
    return name ? { value: name[0], end: cursor + name[0].length } : null;
  }
  // A closing brace ends the enclosing group; it is never an argument.
  return cursor < tex.length && tex[cursor] !== '}' ? { value: tex[cursor], end: cursor + 1 } : null;
}

function expandOnce(tex, macros) {
  let changed = false;
  let output = '';
  let index = 0;
  while (index < tex.length) {
    const char = tex[index];
    if (char !== '\\') { output += char; index += 1; continue; }
    const name = /^\\([A-Za-z]+)/.exec(tex.slice(index));
    if (!name || !macros.has(name[1])) {
      // Copy the control sequence (or an escaped character) unchanged.
      const token = name ? name[0] : tex.slice(index, index + 2);
      output += token;
      index += token.length;
      continue;
    }
    const { params, body } = macros.get(name[1]);
    let cursor = index + name[0].length;
    const args = [];
    for (let count = 0; count < params; count += 1) {
      const argument = readArgument(tex, cursor);
      if (!argument) break;
      args.push(argument.value);
      cursor = argument.end;
    }
    if (args.length < params) { output += name[0]; index += name[0].length; continue; }
    const replaced = body.replace(/#([1-9])/g, (_, digit) => args[Number(digit) - 1] ?? '');
    // A single letter or digit needs no group; anything else is grouped so a
    // following sub- or superscript attaches to the whole symbol.
    const expansion = /^[A-Za-z0-9]$/.test(replaced) ? replaced : `{${replaced}}`;
    // A letter directly after a control word would fuse into a new command name.
    if (/^[A-Za-z]/.test(expansion) && /\\[A-Za-z]+$/.test(output)) output += ' ';
    output += expansion;
    // Keep a following letter from fusing with a bare single-letter expansion.
    if (/^[A-Za-z]$/.test(replaced) && /[A-Za-z]/.test(tex[cursor] || '')) output += ' ';
    index = cursor;
    changed = true;
  }
  return { output, changed };
}

/** Expand book macros in TeX. Unknown commands are left unchanged. */
export function expandMacros(tex, macros) {
  let current = String(tex || '');
  if (!macros?.size || !current.includes('\\')) return current;
  for (let depth = 0; depth < MAX_DEPTH; depth += 1) {
    const { output, changed } = expandOnce(current, macros);
    if (!changed) break;
    if (output.length > MAX_EXPANDED_LENGTH) return current;
    current = output;
  }
  return current;
}

function definitionTexts(win, doc) {
  const texts = [];
  try {
    for (const item of win?.MathJax?.startup?.document?.math || []) {
      if (typeof item?.math === 'string' && item.math.includes('newcommand')) texts.push(item.math);
    }
  } catch {
    // MathJax can be present before its document is ready.
  }
  for (const node of doc.querySelectorAll('annotation[encoding="application/x-tex"]')) {
    if (node.textContent.includes('newcommand')) texts.push(node.textContent);
  }
  // Before typesetting, or without MathJax, the definitions are hidden text.
  for (const node of doc.querySelectorAll('div[style*="display: none"], div[style*="display:none"]')) {
    if (node.textContent.includes('\\newcommand')) texts.push(node.textContent);
  }
  return texts;
}

/** Collect the page's notation macros once per document. */
export function pageMacros(doc = globalThis.document, win = doc?.defaultView) {
  if (!doc) return new Map();
  const cached = cache.get(doc);
  if (cached) return cached;
  const macros = new Map();
  for (const text of definitionTexts(win, doc)) {
    for (const [name, definition] of parseMacroDefinitions(text)) macros.set(name, definition);
  }
  // Definitions can appear after the reader starts; cache only a found set.
  if (macros.size) cache.set(doc, macros);
  return macros;
}

const katexCache = new WeakMap();

/**
 * KaTeX's macro option format: {"\\Name": "body"}; KaTeX handles #1 parameters.
 * Returns a fresh object each call because KaTeX may add \\gdef definitions to it.
 */
export function katexMacros(macros) {
  if (!macros?.size) return {};
  let base = katexCache.get(macros);
  if (!base) {
    base = {};
    for (const [name, { body }] of macros) base[`\\${name}`] = body;
    katexCache.set(macros, base);
  }
  return { ...base };
}
