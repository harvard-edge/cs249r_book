// Safe Markdown and KaTeX renderer for Focused Reader replies: disables raw HTML
// in untrusted model output, expands book TeX macros, and sanitizes output via DOMPurify.
import markdownit from 'markdown-it';
import DOMPurify from 'dompurify';
import katex from 'katex';
import { katexMacros, pageMacros } from './macros.js';

const markdown = markdownit({
  html: false,
  linkify: true,
  breaks: true,
  typographer: false,
});

markdown.block.ruler.before('fence', 'reader_math_block', (state, startLine, endLine, silent) => {
  const start = state.bMarks[startLine] + state.tShift[startLine];
  const firstLine = state.src.slice(start, state.eMarks[startLine]);
  const delimiter = firstLine.startsWith('$$') ? '$$' : firstLine.startsWith('\\[') ? '\\[' : '';
  if (!delimiter) return false;

  const closing = delimiter === '$$' ? '$$' : '\\]';
  const openingLine = firstLine.slice(delimiter.length);
  const sameLineEnd = openingLine.indexOf(closing);
  let math = '';
  let nextLine = startLine;
  if (sameLineEnd >= 0 && openingLine.slice(sameLineEnd + closing.length).trim() === '') {
    math = openingLine.slice(0, sameLineEnd);
  } else {
    // Lines with no closing delimiter are remembered per source and bound, so a run of
    // unclosed openers costs one scan instead of one scan per opener.
    const env = state.env || {};
    if (env.readerMathBlock?.source !== state.src) env.readerMathBlock = { source: state.src, open: new Map() };
    const bound = `${closing} ${endLine}`;
    if (startLine + 1 >= (env.readerMathBlock.open.get(bound) ?? Infinity)) return false;
    const lines = [openingLine];
    let found = false;
    for (let line = startLine + 1; line < endLine; line += 1) {
      const lineStart = state.bMarks[line] + state.tShift[line];
      const lineText = state.src.slice(lineStart, state.eMarks[line]);
      const closeIndex = lineText.indexOf(closing);
      if (closeIndex >= 0 && lineText.slice(closeIndex + closing.length).trim() === '') {
        lines.push(lineText.slice(0, closeIndex));
        nextLine = line;
        found = true;
        break;
      }
      lines.push(lineText);
    }
    if (!found) {
      env.readerMathBlock.open.set(bound, Math.min(startLine + 1, env.readerMathBlock.open.get(bound) ?? Infinity));
      return false;
    }
    math = lines.join('\n');
  }

  if (silent) return true;
  const token = state.push('reader_math_block', 'div', 0);
  token.block = true;
  token.content = math;
  token.map = [startLine, nextLine + 1];
  token.meta = { displayMode: true };
  state.line = nextLine + 1;
  return true;
});

// The first `closing` at or after `from`. The last search per delimiter is remembered:
// any later start before the found index has the same answer, so many openers before
// one closer (or with none) cost one scan, not one per opener.
function nextClose(env, source, closing, from) {
  const memo = env.readerMathClose ??= new Map();
  const seen = memo.get(closing);
  if (seen && seen.source === source && from >= seen.from && (seen.at < 0 || from <= seen.at)) return seen.at;
  const at = source.indexOf(closing, from);
  memo.set(closing, { source, from, at });
  return at;
}

markdown.inline.ruler.before('escape', 'reader_math_inline', (state, silent) => {
  const start = state.pos;
  const source = state.src;
  let delimiter = '';
  let closing = '';
  let displayMode = false;
  if (source.startsWith('\\(', start)) {
    delimiter = '\\(';
    closing = '\\)';
  } else if (source.startsWith('\\[', start)) {
    delimiter = '\\[';
    closing = '\\]';
    displayMode = true;
  } else if (source.startsWith('$$', start)) {
    delimiter = '$$';
    closing = '$$';
    displayMode = true;
  } else if (source.startsWith('$', start) && !source.startsWith('$$', start)) {
    let slashCount = 0;
    for (let index = start - 1; index >= 0 && source[index] === '\\'; index -= 1) slashCount += 1;
    if (slashCount % 2 === 1) return false;
    delimiter = '$';
    closing = '$';
  } else {
    return false;
  }

  const contentStart = start + delimiter.length;
  const closeIndex = nextClose(state.env || {}, source, closing, contentStart);
  if (closeIndex < 0 || source.slice(contentStart, closeIndex).includes('\n')) return false;
  const tex = source.slice(contentStart, closeIndex);
  if (!tex.trim() || (delimiter === '$' && /^\s|\s$/.test(tex))) return false;
  if (delimiter === '$' && source.startsWith('$$', closeIndex)) return false;
  // markdown-it requires every matching rule to move past its match, in silent mode too
  // (link labels such as "[0, $n$)" are scanned that way), or it throws.
  if (!silent) {
    const token = state.push('reader_math_inline', '', 0);
    token.content = tex;
    token.meta = { displayMode };
  }
  state.pos = closeIndex + closing.length;
  return true;
});

const mathRenderer = (tokens, index, options, env) => {
  const item = tokens[index];
  const id = env.readerMath.push({ tex: item.content, displayMode: Boolean(item.meta?.displayMode) }) - 1;
  return `<span data-reader-math="${id}"></span>`;
};
markdown.renderer.rules.reader_math_inline = mathRenderer;
markdown.renderer.rules.reader_math_block = (tokens, index, options, env) => {
  const marker = mathRenderer(tokens, index, options, env);
  return `<div class="reader-math-block">${marker}</div>\n`;
};

/** Render model text as sanitized Markdown, then add KaTeX to safe text nodes. */
export function renderSafeMarkdown(source = '') {
  const env = { readerMath: [] };
  const safeHtml = DOMPurify.sanitize(markdown.render(String(source), env), {
    FORBID_TAGS: ['script', 'style', 'iframe', 'object', 'embed', 'form', 'img'],
    FORBID_ATTR: ['onerror', 'onload'],
  });
  const container = document.createElement('div');
  container.innerHTML = safeHtml;
  // Following a reference should not discard the in-memory conversation.
  container.querySelectorAll('a[href]').forEach(link => {
    link.target = '_blank';
    link.rel = 'noopener noreferrer';
  });
  // HTML input is disabled: only our Markdown math renderer can create these
  // placeholders. Literal text, code, and decoded entities cannot collide.
  for (const placeholder of container.querySelectorAll('[data-reader-math]')) {
    const item = env.readerMath[Number(placeholder.dataset.readerMath)];
    if (!item) continue;
    placeholder.removeAttribute('data-reader-math');
    try {
      katex.render(item.tex, placeholder, {
        displayMode: item.displayMode,
        throwOnError: false,
        trust: false,
        // A fresh copy each time: KaTeX may add definitions to this object.
        macros: katexMacros(pageMacros()),
      });
    } catch {
      const fallback = document.createElement('code');
      fallback.className = 'reader-math-error';
      fallback.textContent = item.tex;
      placeholder.replaceChildren(fallback);
    }
  }

  return container.innerHTML;
}
