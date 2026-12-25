// Renders model answers for the chat: Markdown, code, Mermaid diagrams, math,
// spoiler and notice containers, and {{ref:...}} links. It uses markdown-it,
// KaTeX, Mermaid and DOMPurify, not the Streamdown package, despite the name.

import { isComposing } from '../../../../shared/composing.js';
import mermaid from 'mermaid';
import katex from 'katex';
import markdownit from 'markdown-it';
import markdownItContainer from 'markdown-it-container';
import DOMPurify from 'dompurify';
import { htmlLoader } from './loader';
import { findClosestAIMessage, generateUniqueId } from '../../libs/utils/utils.js';
import { containsWordReference } from '../../libs/diagram/mermaid';

let shadowEle;
let mermaidInitialized = false;

const MERMAID_SECURE_KEYS = ['secure', 'securityLevel', 'startOnLoad', 'maxTextSize', 'maxEdges', 'themeCSS'];
// Blocks CSS url(...), @import, and CSS escape sequences inside sanitized SVG/HTML styles.
const REMOTE_CSS = /(?:url|src|image|image-set|cross-fade)\(\s*(?!["']?#)|@import|\\/i;

function scrubRemoteCss(fragmentRoot) {
  for (const styleEl of fragmentRoot.querySelectorAll('style')) {
    if (REMOTE_CSS.test(styleEl.textContent || '')) {
      styleEl.remove();
    }
  }
  for (const el of fragmentRoot.querySelectorAll('[style]')) {
    if (REMOTE_CSS.test(el.getAttribute('style') || '')) {
      el.removeAttribute('style');
    }
  }
}

function sanitizeMermaidSvg(rawSvg) {
  const clean = DOMPurify.sanitize(rawSvg, { USE_PROFILES: { svg: true, html: true } });
  const tpl = document.createElement('template');
  tpl.innerHTML = clean;
  scrubRemoteCss(tpl.content);
  return tpl.innerHTML;
}

function stripMermaidThemeCssDirectives(chart) {
  return String(chart ?? '').replace(/%%\{[\s\S]*?\}%%/g, directive => (
    /themeCSS/i.test(directive) ? '' : directive
  ));
}

async function initializeStreamdown() {
  if (!mermaidInitialized) {
    mermaid.initialize({
      startOnLoad: false,
      theme: 'default',
      securityLevel: 'strict',
      secure: MERMAID_SECURE_KEYS,
      fontFamily: 'monospace',
      // SVG text survives sanitization; HTML foreignObject labels are removed.
      htmlLabels: false,
      flowchart: { htmlLabels: false },
      suppressErrorRendering: true
    });
    mermaidInitialized = true;
  }

}

// Adds closing markers so that a partial answer renders cleanly while it streams,
// without corrupting inline math ($A^*$, $[0, 1)$), multi-backtick code spans,
// blockquoted bullets, or closed fenced blocks.
function stripCodeAndMathSpans(input) {
  return String(input ?? '')
    .replace(/(`+)[^`]*?\1/g, '')
    .replace(/\$\$[\s\S]*?\$\$/g, '')
    .replace(/\$[^$\n]+\$/g, '');
}

function hasUnclosedInlineCode(line) {
  const withoutClosed = String(line ?? '').replace(/(`+)[^`]*?\1/g, '');
  const openMatch = withoutClosed.match(/`+/);
  return openMatch ? openMatch[0] : '';
}

function parseIncompleteMarkdown(text) {
  if (!text || typeof text !== 'string') return text;

  const lines = text.split('\n');
  let inFence = false;
  let trailingOutsideFence = [];
  for (const line of lines) {
    if (/^\s*```/.test(line)) {
      inFence = !inFence;
      if (!inFence) trailingOutsideFence = [];
      continue;
    }
    if (!inFence) {
      trailingOutsideFence.push(line);
    }
  }

  if (inFence) {
    return `${text}\n\`\`\``;
  }

  const tail = trailingOutsideFence.join('\n');
  if (!tail) return text;

  const lastLine = trailingOutsideFence[trailingOutsideFence.length - 1] || '';
  const openTicks = hasUnclosedInlineCode(lastLine);
  if (openTicks) {
    return `${text}${openTicks}`;
  }

  const tailNoCode = tail.replace(/(`+)[^`]*?\1/g, '');
  if ((tailNoCode.match(/\$\$/g) || []).length % 2 === 1) {
    return `${text}$$`;
  }

  const tailClean = stripCodeAndMathSpans(tail);
  const lastParaClean = tailClean.split(/\n\s*\n/).pop() || '';
  const lastLineClean = stripCodeAndMathSpans(lastLine);

  if ((lastParaClean.match(/\*\*/g) || []).length % 2 === 1) {
    text += '**';
  } else {
    const lastLineForItalic = lastLineClean
      .replace(/^(?:\s*>\s*)*(?:[*+-]|\d+\.)\s+/, '')
      .replace(/\*\*/g, '');
    if ((lastLineForItalic.match(/\*/g) || []).length % 2 === 1) {
      text += '*';
    }
  }

  const linkMatches = lastLineClean.match(/(!?\[)([^\]]*?)$/);
  if (linkMatches) {
    if (linkMatches[1].startsWith('!')) {
      const lastIndex = text.lastIndexOf(linkMatches[1]);
      if (lastIndex !== -1) text = text.substring(0, lastIndex);
    } else {
      text = `${text}](streamdown:incomplete-link)`;
    }
  }

  return text;
}

// Escape HTML special characters to prevent XSS when inserting into innerHTML
function escapeHtml(value) {
  return String(value)
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#39;');
}

// The language class lets any code theme style the block.
function highlightCode(code, language) {
  const escaped = code
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;');
  const langClass = language ? ` class="language-${language}"` : '';
  return `<pre><code${langClass}>${escaped}</code></pre>`;
}

// Returns the diagram as sanitized SVG.
async function renderMermaid(chart, containerId) {
  if (!mermaidInitialized) {
    await initializeStreamdown();
  }

  try {
    const id = `mermaid-${containerId}-${Date.now()}-${Math.random().toString(36).substr(2, 9)}`;
    const { svg } = await mermaid.render(id, stripMermaidThemeCssDirectives(chart));
    return sanitizeMermaidSvg(svg);
  } catch (error) {
    console.error('Mermaid rendering error:', error);
    const safeErrorMessage = escapeHtml(error && error.message ? error.message : 'Unknown error');
    const safeChart = escapeHtml(chart);
    return `<div class="mermaid-error" style="
      background-color: #f8d7da;
      border: 1px solid #f5c6cb;
      color: #721c24;
      padding: 1rem;
      border-radius: 4px;
      margin: 1rem 0;
    ">
      <strong>Mermaid Error:</strong> ${safeErrorMessage}
      <details style="margin-top: 0.5rem;">
        <summary style="cursor: pointer; color: #721c24;">Show Code</summary>
        <pre style="margin-top: 0.5rem; background: #f5c6cb; padding: 0.5rem; border-radius: 3px; font-size: 0.875rem;">${safeChart}</pre>
      </details>
    </div>`;
  }
}

// The input is decoded text from a text node, so everything outside a math span
// is escaped: decoding must never turn shown markup back into live HTML.
const MATH_SPAN = /\$\$([\s\S]*?)\$\$|\$([^$]+)\$/g;
function renderMath(text) {
  let html = '';
  let last = 0;
  for (const match of text.matchAll(MATH_SPAN)) {
    html += escapeHtml(text.slice(last, match.index));
    const display = match[1] !== undefined;
    const math = (display ? match[1] : match[2]).trim();
    try {
      html += katex.renderToString(math, { displayMode: display });
    } catch (error) {
      html += `<span class="math-error" title="${escapeHtml(math)}">Math Error: ${escapeHtml(error.message)}</span>`;
    }
    last = match.index + match[0].length;
  }
  return last === 0 ? text : html + escapeHtml(text.slice(last));
}

// Model output is untrusted: raw HTML in it is shown as text, never parsed.
const md = markdownit({
  html: false,
});

// Model-derived HTML may use Markdown structure and our container markup, but
// nothing that loads remote resources or collects input (beacons, phishing forms).
const MODEL_HTML_POLICY = Object.freeze({
  FORBID_TAGS: ['style', 'img', 'form', 'input', 'textarea', 'select', 'iframe', 'object', 'embed', 'link', 'meta', 'base', 'video', 'audio', 'source'],
  FORBID_ATTR: ['srcset', 'background', 'formaction'],
});
// The wrapper adds its own <style> block; every earlier pass removed model styles.
const FINAL_HTML_POLICY = Object.freeze({
  ...MODEL_HTML_POLICY,
  FORBID_TAGS: MODEL_HTML_POLICY.FORBID_TAGS.filter(tag => tag !== 'style'),
  FORCE_BODY: true,
  ADD_TAGS: ['style'],
});

// Spoiler container with an editable input.
md.use(markdownItContainer, 'spoiler', {
  validate: function(params) {
    return params.trim().match(/^spoiler\s+(.*)$/);
  },
  render: function(tokens, idx) {
    const m = tokens[idx].info.trim().match(/^spoiler\s+(.*)$/);
    
    if (tokens[idx].nesting === 1) {
      let content = '';
      let i = idx + 1;
      while (i < tokens.length && tokens[i].type !== 'container_spoiler_close') {
        if (tokens[i].type === 'inline') {
          content += tokens[i].content;
        }
        i++;
      }

      return `<details style="
        background-color: rgba(142, 21, 55, 0.05);
        border: 1px solid rgba(142, 21, 55, 0.2);
        border-radius: 4px;
        padding: 0.5rem;
        margin-bottom: 1.5rem;
      "><summary style="
        cursor: pointer;
        color: var(--socratiq-accent, #8e1537);
        font-weight: 500;
        padding: 0.25rem;
      ">${md.utils.escapeHtml(m[1])}</summary>
      <div class="editable-container" style="padding: 0.5rem;">
        <div class="editable-text" contenteditable="true" style="
          min-height: 1.5em;
          padding: 0.25rem;
          border-radius: 3px;
          transition: background-color 0.2s;
        ">${md.utils.escapeHtml(content.trim())}</div>
        <div style="
          display: flex;
          align-items: center;
          gap: 0.5rem;
          margin-top: 0.5rem;
          font-size: 0.875rem;
          color: #6c757d;
        ">
          <button class="enter-button" style="
            padding: 0.25rem 0.5rem;
            background-color: #f8f9fa;
            border: 1px solid #dee2e6;
            border-radius: 3px;
            font-size: 0.75rem;
            color: #6c757d;
            cursor: pointer;
            display: flex;
            align-items: center;
            gap: 0.25rem;
          " title="Press Enter to submit">
            <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
              <path d="M3 12h18m-5-5l5 5-5 5"/>
            </svg>
            <span>Enter to resubmit</span>
          </button>
        </div>
      </div></details>`;
    }
    return '';
  }
});

// Info container.
md.use(markdownItContainer, 'info', {
  validate: function(params) {
    return params.trim().match(/^info\s*(.*)$/);
  },
  render: function(tokens, idx) {
    if (tokens[idx].nesting === 1) {
      return `<div class="info-box" style="
        background-color: #f8f9fa;
        border: 1px solid #e9ecef;
        border-left: 4px solid var(--socratiq-accent, #8e1537);
        border-radius: 4px;
        padding: 1rem;
        margin: 1rem 0;
        font-size: 0.95rem;
        color: #1f2937;
      ">
        <div style="
          display: flex;
          align-items: center;
          gap: 0.5rem;
          margin-bottom: 0.25rem;
        ">
          <span style="font-size: 1.25rem;">ℹ</span>
          <strong>Information</strong>
        </div>
        <div style="margin-left: 1.75rem;">`;
    } else {
      return '</div></div>';
    }
  }
});

// Network warning container.
md.use(markdownItContainer, 'network-warning', {
  validate: function(params) {
    return params.trim().match(/^network-warning\s*(.*)$/);
  },
  render: function(tokens, idx) {
    if (tokens[idx].nesting === 1) {
      return `<div class="network-warning-box" style="
        background-color: #fff3cd;
        border: 1px solid #ffeeba;
        border-left: 4px solid #ffc107;
        border-radius: 4px;
        padding: 1rem;
        margin: 1rem 0;
        font-size: 0.95rem;
        color: #856404;
      ">
        <div style="
          display: flex;
          align-items: center;
          gap: 0.5rem;
          margin-bottom: 0.25rem;
        ">
          <span style="font-size: 1.25rem;">⚠️</span>
          <strong>Network Warning</strong>
        </div>
        <div style="margin-left: 1.75rem;">`;
    } else {
      return '</div></div>';
    }
  }
});

// Loader container.
md.use(markdownItContainer, 'loader', {
  render: function (tokens, idx) {
    if (tokens[idx].nesting === 1) {
      return htmlLoader;
    } else {
      return '';
    }
  }
});

// Inline rule for {{ref:target-id:display-text:source-url}}. The display text and
// the source URL are optional.
md.use(function(md) {
  md.inline.ruler.before('text', 'custom_ref', function(state, silent) {
    const start = state.pos;
    const max = state.posMax;
    
    if (state.src.charCodeAt(start) !== 0x7B /* { */) return false;
    if (state.src.charCodeAt(start + 1) !== 0x7B /* { */) return false;

    let pos = start + 2;
    let found = false;
    while (pos < max - 1) {
      if (state.src.charCodeAt(pos) === 0x7D /* } */ && 
          state.src.charCodeAt(pos + 1) === 0x7D /* } */) {
        found = true;
        break;
      }
      pos++;
    }
    
    if (!found) return false;
    
    const content = state.src.slice(start + 2, pos);
    
    if (!content.startsWith('ref:')) {
      return false;
    }
    
    const refContent = content.substring(4);
    const parts = refContent.split(':');
    
    let targetId, displayText, sourceUrl;
    
    if (parts.length === 1) {
      // Format: ref:target-id
      targetId = parts[0];
      displayText = targetId;
      sourceUrl = null;
    } else if (parts.length === 2) {
      // Format: ref:target-id:display-text
      targetId = parts[0];
      displayText = parts[1];
      sourceUrl = null;
    } else if (parts.length >= 3) {
      // Format: ref:target-id:display-text:source-url
      targetId = parts[0];
      displayText = parts[1];
      sourceUrl = parts.slice(2).join(':'); // The URL itself contains colons
      
    }

    if (silent) return true;
    
    const token = state.push('custom_ref', '', 0);
    token.content = content;
    token.targetId = targetId;
    token.displayText = displayText;
    token.sourceUrl = sourceUrl;
    token.markup = '{{}}';
    
    state.pos = pos + 2;
    return true;
  });
  
  md.renderer.rules.custom_ref = function(tokens, idx) {
    const token = tokens[idx];
    const targetId = token.targetId;
    const displayText = token.displayText;
    const sourceUrl = token.sourceUrl;

    if (!isValidReferenceId(targetId) || !safeReferenceUrl(sourceUrl)) {
      return md.utils.escapeHtml(displayText || targetId || 'Source');
    }
    const href = safeReferenceUrl(sourceUrl);
    href.hash = targetId;

    const refId = `custom-ref-${targetId}-${Date.now()}-${Math.random().toString(36).substr(2, 9)}`;
    
    // Prefer the text of the target element for the tooltip.
    let actualContent = displayText;
    try {
      const targetElement = document.querySelector(`[data-fuzzy-id="${targetId}"]`);
      if (targetElement && targetElement.textContent) {
        actualContent = targetElement.textContent.trim();
      }
    } catch (error) {
    }
    
    const dataAttributes = [
      `data-target-id="${targetId}"`,
      `data-display-text="${md.utils.escapeHtml(displayText)}"`,
      `data-quoted-text="${md.utils.escapeHtml(actualContent)}"`
    ];
    
    if (sourceUrl) {
      dataAttributes.push(`data-source-url="${md.utils.escapeHtml(sourceUrl)}"`);
    }
    
    return `<span class="custom-reference-container" style="position: relative; display: inline-block; max-width: 100%;">
      <a href="${md.utils.escapeHtml(href.href)}"
         class="custom-reference-pill" 
         id="${refId}" 
         ${dataAttributes.join(' ')}
         style="
           display: inline-block; 
           background: #e5e7eb; 
           color: #374151; 
           padding: 0.125rem 0.25rem; 
           border-radius: 0.375rem; 
           font-size: 0.625rem; 
           font-weight: 600; 
           cursor: pointer; 
           transition: all 0.2s ease; 
           text-decoration: none; 
           margin: 0 0.125rem; 
           border: 1px solid transparent; 
           vertical-align: middle; 
           line-height: 1.2; 
           word-wrap: break-word;
           word-break: break-word;
           max-width: 100%;
         " 
>
        ${md.utils.escapeHtml(displayText)}
      </a>
    </span>`;
  };
});

function isValidReferenceId(value) {
  return typeof value === 'string' && /^[A-Za-z0-9][A-Za-z0-9_.:-]{0,255}$/.test(value);
}

function safeReferenceUrl(value) {
  try {
    const url = new URL(value || window.location.href, window.location.href);
    return ['http:', 'https:'].includes(url.protocol) &&
      url.origin === window.location.origin && !url.username && !url.password ? url : null;
  } catch { return null; }
}

// Sanitized Markdown carries data, never executable inline event attributes.
const referenceInteractionRoots = new WeakSet();
function initializeCustomReferenceInteractions(root) {
  if (!root?.addEventListener || referenceInteractionRoots.has(root)) return;
  referenceInteractionRoots.add(root);
  const referenceFrom = event => {
    const link = event.target?.closest?.('.custom-reference-pill');
    return link && root.contains(link) && isValidReferenceId(link.dataset.targetId) ? link : null;
  };
  root.addEventListener('click', event => {
    const link = referenceFrom(event);
    if (link) handleCustomReferenceClick(link.dataset.targetId, event, link);
  });
  root.addEventListener('mouseover', event => {
    const link = referenceFrom(event);
    if (link && safeReferenceUrl(link.dataset.sourceUrl)) {
      showCustomReferenceTooltip(link.dataset.targetId, event, link.dataset.displayText || 'Source');
    }
  });
  root.addEventListener('mouseout', event => {
    const link = referenceFrom(event);
    if (link && !link.contains(event.relatedTarget)) hideCustomReferenceTooltip();
  });
}

function handleCustomReferenceClick(targetId, event, linkElement) {
  event?.preventDefault();
  event?.stopPropagation();
  if (!isValidReferenceId(targetId) || !linkElement) return;
  const sourceUrl = safeReferenceUrl(linkElement.dataset.sourceUrl);
  if (!sourceUrl) return;
  const tooltip = shadowEle?.querySelector('#global-custom-reference-tooltip');
  if (tooltip) tooltip.style.display = 'none';
  const currentUrl = new URL(window.location.href);
  const normalizePath = path => path.replace(/\/$/, '');
  if (normalizePath(sourceUrl.pathname) !== normalizePath(currentUrl.pathname)) {
    sourceUrl.searchParams.set('scroll-to', targetId);
    sourceUrl.hash = '';
    window.location.href = sourceUrl.href;
    return;
  }
  const target = Array.from(document.querySelectorAll('[data-fuzzy-id]'))
    .find(element => element.getAttribute('data-fuzzy-id') === targetId) || document.getElementById(targetId);
  if (target) scrollToCustomReference(target);
}

// Scrolls to the element and highlights it for three seconds.
export function scrollToCustomReference(targetElement) {
  document.querySelectorAll('.custom-reference-highlight').forEach(el => {
    el.classList.remove('custom-reference-highlight', 'animate');
  });
  
  targetElement.classList.add('custom-reference-highlight');
  targetElement.animate?.([{ backgroundColor: 'rgba(142, 21, 55, 0.25)' }, { backgroundColor: 'transparent' }], { duration: 3000 });
  
  try {
    targetElement.scrollIntoView({
      behavior: 'smooth',
      block: 'center'
    });
    
    setTimeout(() => {
      targetElement.classList.add('animate');
    }, 100);
    
    setTimeout(() => {
      targetElement.classList.remove('custom-reference-highlight', 'animate');
    }, 3000);
    
  } catch (error) {
    console.error('Error scrolling to custom reference:', error);
  }
}

// Shows the referenced text near the pointer. The text comes from the link's
// data attributes, or from the target element on this page.
function showCustomReferenceTooltip(targetId, event, displayText) {
  const referenceLink = event.target?.closest?.('.custom-reference-pill');
  
  if (window.customTooltipHideTimeout) {
    clearTimeout(window.customTooltipHideTimeout);
    window.customTooltipHideTimeout = null;
  }
  
  let targetContent = '';
  let isCrossPage = false;
  
  const referenceLinks = shadowEle ? shadowEle.querySelectorAll(`[data-target-id="${targetId}"]`) : document.querySelectorAll(`[data-target-id="${targetId}"]`);
  
  if (referenceLinks.length > 0) {
    const linkElement = referenceLinks[0];
    const sourceUrl = linkElement.getAttribute('data-source-url');
    const currentUrl = window.location.href;
    const quotedText = linkElement.getAttribute('data-quoted-text');
    
    isCrossPage = sourceUrl && sourceUrl !== currentUrl;
    
    if (quotedText) {
      targetContent = quotedText;
    }
  }
  
  if (!targetContent) {
    let targetElement = null;
    
    targetElement = document.querySelector(`[data-fuzzy-id="${targetId}"]`);
    if (targetElement) {
      targetContent = targetElement.textContent || '';
    } else {
      const allElements = document.querySelectorAll('[data-fuzzy-id]');
      for (const element of allElements) {
        const elementId = element.getAttribute('data-fuzzy-id');
        if (elementId && elementId.includes(targetId)) {
          targetContent = element.textContent || '';
          break;
        }
      }
    }
  }
  
  let truncatedContent = targetContent;
  if (targetContent.length > 150) {
    truncatedContent = targetContent.substring(0, 150) + '...';
  }
  
  truncatedContent = truncatedContent.replace(/\s+/g, ' ').trim();
  
  const referenceRoot = referenceLink?.getRootNode();
  const container = shadowEle || (referenceRoot?.nodeType === 11 ? referenceRoot : document.body);
  let tooltip = container.querySelector('#global-custom-reference-tooltip');
  if (!tooltip) {
    tooltip = document.createElement('div');
    tooltip.id = 'global-custom-reference-tooltip';
    tooltip.style.cssText = `
      position: fixed;
      background: white;
      border: 1px solid #e5e7eb;
      border-radius: 0.5rem;
      box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.1);
      padding: 0.75rem;
      max-width: 350px;
      z-index: 10000;
      font-size: 0.875rem;
      line-height: 1.4;
      display: none;
      pointer-events: auto;
      font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
    `;
    container.appendChild(tooltip);
  }

  tooltip.textContent = '';
  const titleDiv = document.createElement('div');
  titleDiv.style.fontWeight = '600';
  titleDiv.style.color = '#374151';
  titleDiv.style.marginBottom = '0.5rem';
  titleDiv.textContent = `Source · ${displayText}`;
  tooltip.appendChild(titleDiv);
  if (truncatedContent) {
    const quoteDiv = document.createElement('div');
    quoteDiv.style.color = '#4b5563';
    quoteDiv.style.marginBottom = '0.75rem';
    quoteDiv.style.fontStyle = 'italic';
    quoteDiv.style.borderLeft = '3px solid #e5e7eb';
    quoteDiv.style.paddingLeft = '0.5rem';
    quoteDiv.textContent = `"${truncatedContent}"`;
    tooltip.appendChild(quoteDiv);
  }
  const link = document.createElement('a');
  link.href = '#';
  link.style.color = 'var(--socratiq-accent, #8e1537)';
  link.style.textDecoration = 'none';
  link.style.fontSize = '0.75rem';
  link.style.fontWeight = '500';
  link.style.display = 'inline-flex';
  link.style.alignItems = 'center';
  link.style.gap = '0.25rem';
  link.textContent = isCrossPage ? 'Go to page →' : 'Go to target →';
  link.addEventListener('click', (e) => {
    e.preventDefault();
    handleCustomReferenceClick(targetId, e, referenceLink);
  });
  link.addEventListener('mouseover', () => { link.style.textDecoration = 'underline'; });
  link.addEventListener('mouseout', () => { link.style.textDecoration = 'none'; });
  tooltip.appendChild(link);
  
  tooltip.onmouseenter = () => {
    if (window.customTooltipHideTimeout) {
      clearTimeout(window.customTooltipHideTimeout);
      window.customTooltipHideTimeout = null;
    }
  };
  
  tooltip.onmouseleave = () => {
    tooltip.style.display = 'none';
  };
  
  const mouseX = event.clientX;
  const mouseY = event.clientY;
  
  // Show it hidden first to measure it.
  tooltip.style.display = 'block';
  tooltip.style.visibility = 'hidden';
  
  const tooltipRect = tooltip.getBoundingClientRect();
  const tooltipWidth = tooltipRect.width;
  
  // Place it above and to the right of the pointer, and flip it at the edges.
  let left = mouseX + 10;
  let top = mouseY - 10;
  
  if (left + tooltipWidth > window.innerWidth - 8) {
    left = mouseX - tooltipWidth - 10;
  }
  if (top < 8) {
    top = mouseY + 10;
  }
  
  tooltip.style.left = `${left}px`;
  tooltip.style.top = `${top}px`;
  tooltip.style.visibility = 'visible';
  
}

// Hides after a delay, so the pointer can move into the tooltip.
function hideCustomReferenceTooltip() {
  window.customTooltipHideTimeout = setTimeout(() => {
    const container = shadowEle || document;
    const tooltip = container.querySelector('#global-custom-reference-tooltip');
    if (tooltip) {
      tooltip.style.display = 'none';
    }
  }, 300);
}

export function initiateMarkdown(shadowElement) {
  shadowEle = shadowElement;
  initializeStreamdown();
  initializeCustomReferenceInteractions(shadowElement);
  
  // Also available on window.
  if (typeof window !== 'undefined') {
    window.handleCustomReferenceClick = handleCustomReferenceClick;
    window.showCustomReferenceTooltip = showCustomReferenceTooltip;
    window.hideCustomReferenceTooltip = hideCustomReferenceTooltip;
  }
  
}

// Moves a trailing list of follow-up questions behind a %%% marker, which
// updateMarkdownPreview turns into buttons.
function normalizeMarkdownText(text) {
  const lines = text.split('\n');

  const isQuestion = (line) => {
    const cleanLine = line.replace(/^\d+\.\s*/, '')
                         .replace(/\*\*/g, '')
                         .trim();
    return cleanLine.endsWith('?');
  };
  
  // Scan from the bottom up.
  let consecutiveQuestions = [];
  for (let i = lines.length - 1; i >= 0; i--) {
    const line = lines[i].trim();
    
    if (line.includes('%%%')) {
      continue;
    }
    
    if (isQuestion(line)) {
      consecutiveQuestions.unshift(lines[i]);
    } else if (consecutiveQuestions.length > 0) {
      if (line === '' || line.includes('**')) {
        continue;
      }
      break;
    }
  }
  
  // A single question stays in the text.
  if (consecutiveQuestions.length >= 2) {
    let insertPoint = -1;
    for (let i = lines.length - consecutiveQuestions.length - 1; i >= 0; i--) {
      const line = lines[i].trim();
      if (line !== '' && !line.includes('**')) {
        insertPoint = i;
        break;
      }
    }
    
    if (insertPoint !== -1) {
      const mainContent = lines.slice(0, insertPoint + 1);
      
      while (mainContent[mainContent.length - 1]?.trim() === '') {
        mainContent.pop();
      }
      
      return [
        ...mainContent,
        '',
        '%%%',
        '',
        ...consecutiveQuestions
      ].join('\n');
    }
  }
  
  return text;
}

// Returns sanitized HTML for a complete or partial Markdown answer.
async function processMarkdownWithStreamdown(text, parseIncomplete = true) {
  const normalizedText = normalizeMarkdownText(text);
  
  let processedText = normalizedText;
  if (parseIncomplete) {
    processedText = parseIncompleteMarkdown(normalizedText);
  }

  const customContainerHtml = md.render(processedText);
  const sanitizedCustomContainerHtml = DOMPurify.sanitize(customContainerHtml, MODEL_HTML_POLICY);
  
  const tempDiv = document.createElement('div');
  tempDiv.innerHTML = sanitizedCustomContainerHtml;

  const codeBlocks = tempDiv.querySelectorAll('pre code');
  for (const codeBlock of codeBlocks) {
    const code = codeBlock.textContent;
    const className = codeBlock.className;
    const languageMatch = className.match(/language-(\w+)/);
    const language = languageMatch ? languageMatch[1] : 'text';
    
    if (language === 'mermaid') {
      const mermaidContainer = document.createElement('div');
      mermaidContainer.className = 'mermaid-container';
      mermaidContainer.innerHTML = `
        <div class="mermaid-loading">Loading diagram...</div>
      `;
      
      try {
        const svg = await renderMermaid(code, Date.now()); // Already sanitized & remote-CSS scrubbed
        const safeSvg = sanitizeMermaidSvg(svg);
        mermaidContainer.innerHTML = `
          <div class="mermaid-diagram">
            ${safeSvg}
          </div>
        `;
      } catch (error) {
        const errorDiv = document.createElement('div');
        errorDiv.className = 'mermaid-error';
        const strong = document.createElement('strong');
        strong.textContent = 'Mermaid Error:';
        errorDiv.appendChild(strong);
        errorDiv.appendChild(document.createTextNode(` ${error && error.message ? error.message : 'Unknown error'}`));
        const details = document.createElement('details');
        const summary = document.createElement('summary');
        summary.textContent = 'Show Code';
        const pre = document.createElement('pre');
        pre.textContent = code;
        details.appendChild(summary);
        details.appendChild(pre);
        errorDiv.appendChild(details);
        mermaidContainer.innerHTML = '';
        mermaidContainer.appendChild(errorDiv);
      }
      
      // Replace the fenced block, retaining the temporary markdown root.
      codeBlock.parentElement.replaceWith(mermaidContainer);
    } else {
      try {
        const highlightedHtml = highlightCode(code, language);
        const highlightedDiv = document.createElement('div');
        highlightedDiv.innerHTML = highlightedHtml;
        highlightedDiv.className = 'code-block-container';
        
        const copyButton = document.createElement('button');
        copyButton.type = 'button';
        copyButton.className = 'copy-button';
        copyButton.textContent = '📋';
        copyButton.title = 'Copy code';
        copyButton.setAttribute('aria-label', 'Copy code');
        
        highlightedDiv.appendChild(copyButton);
        codeBlock.parentElement.replaceWith(highlightedDiv);
      } catch (error) {
        console.warn('Code highlighting failed:', error);
      }
    }
  }

  const textNodes = [];
  const walker = document.createTreeWalker(
    tempDiv,
    NodeFilter.SHOW_TEXT,
    {
      acceptNode(textNode) {
        const parent = textNode.parentElement;
        if (!parent) return NodeFilter.FILTER_REJECT;
        if (parent.closest('pre, code, svg, script, style, .katex, .mermaid-container')) {
          return NodeFilter.FILTER_REJECT;
        }
        return NodeFilter.FILTER_ACCEPT;
      },
    },
    false
  );
  
  let node;
  while (node = walker.nextNode()) {
    if (node.textContent.trim()) {
      textNodes.push(node);
    }
  }
  
  for (const textNode of textNodes) {
    const processedText = renderMath(textNode.textContent);
    if (processedText !== textNode.textContent) {
      const mathDiv = document.createElement('span');
      mathDiv.innerHTML = DOMPurify.sanitize(processedText, MODEL_HTML_POLICY);
      textNode.parentNode.replaceChild(mathDiv, textNode);
    }
  }

  // The markdown-it rule above has already handled {{ref:...}} links.

  for (const anchor of tempDiv.querySelectorAll('a')) {
    if (anchor.getAttribute('href') && !anchor.hasAttribute('data-reference-id')) {
      anchor.setAttribute('target', '_blank');
    }
    anchor.setAttribute('rel', 'noopener noreferrer');
  }

  return tempDiv.innerHTML;
}

// The reader's own question, in a box they can edit and send again. It is built
// apart from the answer, because HTML inside an answer is shown as text.
function createUserInputBox(question) {
  const box = document.createElement('details');
  box.className = 'user-input-resubmit';
  box.style.cssText = 'background-color: var(--socratiq-accent-soft, rgba(142, 21, 55, 0.12)); border: 1px solid rgba(142, 21, 55, 0.2); border-radius: 4px; padding: 0.5rem; margin-bottom: 1.5rem;';
  box.innerHTML = `
    <summary style="cursor: pointer; color: var(--socratiq-accent, #8e1537); font-weight: 500; padding: 0.25rem;">User's Input</summary>
    <div class="editable-container" style="padding: 0.5rem;">
      <div class="editable-text" style="min-height: 1.5em; padding: 0.25rem; border-radius: 3px; transition: background-color 0.2s;"></div>
      <div style="display: flex; align-items: center; gap: 0.5rem; margin-top: 0.5rem; font-size: 0.875rem; color: #6c757d;">
        Edit, then press
        <button class="enter-button" type="button" title="Press Enter to submit" style="padding: 0.25rem 0.5rem; background-color: #f8f9fa; border: 1px solid #dee2e6; border-radius: 3px; font-size: 0.75rem; color: #6c757d; cursor: pointer;">➪ Enter</button>
        <span>to resubmit</span>
      </div>
    </div>`;
  box.querySelector('.editable-text').textContent = question;
  box.question = question;
  initializeSpoilerEditing(box);
  return box;
}

// Renders text into the chat message. userInput is the question to show above the
// answer. Pass { parseIncomplete: false } once streaming is finished.
export async function updateMarkdownPreview(text, clone, markdownPreviewId = '', userInput = '', { parseIncomplete = true } = {}) {
  initializeCustomReferenceInteractions(clone.getRootNode());
  let preview;
  if (markdownPreviewId) {
    preview = clone.querySelector('#' + markdownPreviewId);
  } else {
    preview = clone.querySelector('#markdown-preview');
  }

  let contentToRender = text;
  let questions = [];

  // Text after %%% holds the suggested follow-up questions.
  const percentIndex = text.indexOf('%%%');
  if (percentIndex !== -1) {
    const questionsText = text.substring(percentIndex + 3);
    questions = questionsText.split('\n')
      .map(sentence => sentence.trim())
      .filter(sentence => sentence.endsWith('?'));
    contentToRender = text.substring(0, percentIndex);
  }

  const htmlContent = await processMarkdownWithStreamdown(contentToRender, parseIncomplete);
  
  const finalHtml = `
    <div class="streamdown-wrapper">
      <style>
        /* STREAMDOWN-inspired styles */
        .streamdown-wrapper {
          line-height: 1.6;
          color: #1f2937;
          word-wrap: break-word;
          word-break: break-word;
          overflow-wrap: break-word;
        }
        .streamdown-wrapper pre, .streamdown-wrapper code {
          white-space: pre-wrap !important;
          word-wrap: break-word;
          word-break: break-word;
          overflow-wrap: break-word;
        }
        .streamdown-wrapper pre[style*="white-space: normal"] {
          white-space: pre-wrap !important;
        }
        .streamdown-wrapper pre.dark-mode[style*="white-space: normal"] {
          white-space: pre-wrap !important;
        }
        .streamdown-wrapper pre.dark-mode {
          white-space: pre-wrap !important;
          word-wrap: break-word;
          word-break: break-word;
          overflow-wrap: break-word;
        }
        .streamdown-wrapper pre[style*="white-space"] {
          white-space: pre-wrap !important;
        }
        .streamdown-wrapper pre code {
          white-space: pre-wrap !important;
          word-wrap: break-word;
          word-break: break-word;
          overflow-wrap: break-word;
        }
        .streamdown-wrapper pre {
          max-width: 100%;
          overflow-x: auto;
        }
        .streamdown-wrapper h3, .streamdown-wrapper h4 {
          word-wrap: break-word;
          word-break: break-word;
          overflow-wrap: break-word;
        }
        .streamdown-wrapper hr {
          margin: 1rem 0;
          border: none;
          border-top: 1px solid #e5e7eb;
        }
        .streamdown-wrapper * {
          max-width: 100%;
          box-sizing: border-box;
        }
        .streamdown-wrapper h1, .streamdown-wrapper h2, .streamdown-wrapper h3,
        .streamdown-wrapper h4, .streamdown-wrapper h5, .streamdown-wrapper h6 {
          margin-top: 1.5rem;
          margin-bottom: 0.5rem;
          font-weight: 600;
        }
        .streamdown-wrapper h1 { font-size: 1.875rem; }
        .streamdown-wrapper h2 { font-size: 1.5rem; }
        .streamdown-wrapper h3 { font-size: 1.25rem; }
        .streamdown-wrapper h4 { font-size: 1.125rem; }
        .streamdown-wrapper h5 { font-size: 1rem; }
        .streamdown-wrapper h6 { font-size: 0.875rem; }
        .streamdown-wrapper p { margin-bottom: 1rem; }
        .streamdown-wrapper ul, .streamdown-wrapper ol {
          margin-bottom: 1rem;
          padding-left: 1.5rem;
        }
        .streamdown-wrapper li { margin-bottom: 0.25rem; }
        .streamdown-wrapper blockquote {
          border-left: 4px solid #e5e7eb;
          padding-left: 1rem;
          margin: 1rem 0;
          color: #6b7280;
          font-style: italic;
        }
        .streamdown-wrapper table {
          border-collapse: collapse;
          width: 100%;
          margin: 1rem 0;
        }
        .streamdown-wrapper th, .streamdown-wrapper td {
          border: 1px solid #e5e7eb;
          padding: 0.5rem;
          text-align: left;
        }
        .streamdown-wrapper th {
          background-color: #f9fafb;
          font-weight: 600;
        }
        .code-block-container {
          position: relative;
          margin: 1rem 0;
        }
        .copy-button {
          position: absolute;
          top: 0.5rem;
          right: 0.5rem;
          background: #f3f4f6;
          border: 1px solid #d1d5db;
          border-radius: 0.25rem;
          padding: 0.25rem;
          cursor: pointer;
          font-size: 0.875rem;
        }
        .mermaid-container {
          margin: 1rem 0;
          text-align: center;
        }
        .mermaid-loading {
          padding: 2rem;
          color: #6b7280;
        }
        .mermaid-diagram {
          background: #f9fafb;
          border-radius: 0.5rem;
          padding: 1rem;
        }
        .mermaid-error {
          background: #fef2f2;
          border: 1px solid #fecaca;
          color: #dc2626;
          padding: 1rem;
          border-radius: 0.5rem;
          margin: 1rem 0;
        }
        .math-error {
          color: #dc2626;
          background: #fef2f2;
          padding: 0.125rem 0.25rem;
          border-radius: 0.25rem;
          font-size: 0.875rem;
        }
        /* Custom Reference Styles */
        .custom-reference-pill {
          display: inline-block;
          background: #e5e7eb;
          color: #374151;
          padding: 0.125rem 0.25rem;
          border-radius: 0.375rem;
          font-size: 0.625rem;
          font-weight: 600;
          cursor: pointer;
          transition: all 0.2s ease;
          text-decoration: none;
          margin: 0 0.125rem;
          border: 1px solid transparent;
          vertical-align: middle;
          line-height: 1.2;
          word-wrap: break-word;
          word-break: break-word;
          max-width: 100%;
        }
        .custom-reference-pill:hover {
          background: #d1d5db;
          transform: scale(1.1);
        }
        
        /* Cross-page custom reference styles */
        .custom-reference-pill[data-source-url]:not([data-source-url=""]) {
          background: var(--socratiq-accent-soft, rgba(142, 21, 55, 0.12));
          color: var(--socratiq-accent, #8e1537);
          border: 1px solid #e0b0be;
        }
        
        .custom-reference-pill[data-source-url]:not([data-source-url=""]):hover {
          background: #eed0d7;
          transform: scale(1.1);
        }
        
        /* Cross-page indicator for custom references */
        .custom-reference-pill[data-source-url]:not([data-source-url=""])::after {
          content: "↗";
          font-size: 0.5rem;
          margin-left: 0.125rem;
          opacity: 0.7;
        }
        
        .custom-reference-highlight {
          background-color: var(--socratiq-accent-soft, rgba(142, 21, 55, 0.12));
          scroll-margin-top: 100px;
        }
        .custom-reference-highlight.animate {
          animation: customHighlightFade 2s ease-out;
        }
        @keyframes customHighlightFade {
          0% { background-color: rgba(142, 21, 55, 0.2); }
          50% { background-color: rgba(142, 21, 55, 0.4); }
          100% { background-color: rgba(142, 21, 55, 0.1); }
        }
      </style>
      ${htmlContent}
    </div>
  `;

  // Leave the box in place while the answer streams, so an edit in progress survives.
  const current = preview.querySelector(':scope > .user-input-resubmit');
  const box = userInput && (current?.question === userInput ? current : createUserInputBox(userInput));
  for (const node of [...preview.childNodes]) if (node !== box) node.remove();
  if (box && box !== current) preview.append(box);
  const sanitizedWrapper = document.createElement('template');
  sanitizedWrapper.innerHTML = DOMPurify.sanitize(finalHtml, FINAL_HTML_POLICY);
  scrubRemoteCss(sanitizedWrapper.content);
  preview.append(sanitizedWrapper.content);

  const wrapperEl = preview.querySelector('.streamdown-wrapper');
  if (wrapperEl) {
    initializeSpoilerEditing(wrapperEl);
    initializeCodeCopyButtons(wrapperEl);
  }

  if (questions.length > 0) {
    addQuestionsToPreview(preview, questions, contentToRender, userInput);
  }
}

function initializeCodeCopyButtons(root) {
  if (!root) return;
  for (const button of root.querySelectorAll('.code-block-container .copy-button')) {
    if (button.dataset.copyBound === 'true') continue;
    button.dataset.copyBound = 'true';
    button.addEventListener('click', () => {
      const codeText = button.closest('.code-block-container')?.querySelector('pre code')?.textContent ?? '';
      navigator.clipboard?.writeText(codeText)?.catch(() => {});
      button.textContent = '✅';
      setTimeout(() => {
        button.textContent = '📋';
      }, 2000);
    });
  }
}

// Turns the editable spoiler fields into plain-text inputs that can be submitted.
function initializeSpoilerEditing(preview) {
  const editableContainers = preview.querySelectorAll('.editable-container');
  
  editableContainers.forEach(container => {
    const editableText = container.querySelector('.editable-text');
    const enterButton = container.querySelector('.enter-button');
    
    if (!editableText || !enterButton) return;

    // Sanitizing removes this attribute, also from saved chats.
    // Plain text only, so pasting cannot add markup. Older browsers refuse that value.
    try { editableText.contentEditable = 'plaintext-only'; } catch { editableText.contentEditable = 'true'; }
    editableText.setAttribute('title', 'Click to edit, press Enter to submit');
    
    editableText.addEventListener('keydown', (e) => {
      if (e.key === 'Enter' && !e.shiftKey && !isComposing(e)) {
        e.preventDefault();
        submitEditedText(editableText.textContent, e);
      }
    });
    
    enterButton.addEventListener('click', (e) => {
      submitEditedText(editableText.textContent, e);
    });
    
    editableText.addEventListener('mouseover', () => {
      editableText.style.backgroundColor = 'rgba(13, 110, 253, 0.1)';
      editableText.style.cursor = 'text';
    });
    
    editableText.addEventListener('mouseout', () => {
      editableText.style.backgroundColor = '';
    });
    
    editableText.addEventListener('focus', () => {
      editableText.style.outline = '2px solid rgba(13, 110, 253, 0.2)';
      editableText.style.backgroundColor = 'rgba(13, 110, 253, 0.05)';
    });
    
    editableText.addEventListener('blur', () => {
      editableText.style.outline = '';
      editableText.style.backgroundColor = '';
    });
  });
}

// Sends the edited text as a new question.
function submitEditedText(text, e) {
  if (!text.trim()) return;
  const aiMessageElement = findClosestAIMessage(e.target);
  
  if (!aiMessageElement) {
    console.warn('Could not find parent AI message element');
    return;
  }

  if (aiMessageElement.getAttribute('data-type') === 'quiz_explain') {
    const baseQuizSummary = aiMessageElement.getAttribute('data-prompt') || '';
    const combined = `${baseQuizSummary}\n\nAdditional learner focus:\n${text.trim()}`;
    window.dispatchEvent(new CustomEvent('aiActionCompleted', {
      detail: {
        text: combined,
        type: 'quiz_explain',
        ele: aiMessageElement,
      },
    }));
    return;
  }

  let diagramId = '';
  if (!aiMessageElement.answering && containsWordReference(text)) {
    diagramId = generateUniqueId();
    generateDiagramId("aiActionCompleted", text, "mermaid_diagram", diagramId);
  }

  const event = new CustomEvent('aiActionCompleted', {
    detail: {
      text,
      type: "query",
      diagramId,
      ele: aiMessageElement
    }
  });
  window.dispatchEvent(event);
}

// Adds the suggested questions as buttons under the answer.
function addQuestionsToPreview(preview, questions, contentToRender, userInput = '') {
  const relatedDiv = document.createElement('div');
  relatedDiv.innerHTML = `
    <p style="display: flex; align-items: center;margin-top: 10px;margin-bottom: 4px;">
      <svg xmlns="http://www.w3.org/2000/svg" width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" class="lucide lucide-git-pull-request-create-icon lucide-git-pull-request-create" style="margin-right: 5px; height: 24px;width: 24px;margin-bottom: 1px;"><circle cx="6" cy="6" r="3"/><path d="M6 9v12"/><path d="M13 6h3a2 2 0 0 1 2 2v3"/><path d="M18 15v6"/><path d="M21 18h-6"/></svg>
      <strong>Related</strong>
    </p>`;

  questions.forEach((question, i) => {
    if (i !== 0) {
      const hr = document.createElement('hr');
      relatedDiv.appendChild(hr);
    }
    const button = document.createElement('button');
    button.textContent = `+ ${removeLeadingNumberAndAsterisks(question)}`;
    button.style.backgroundColor = 'transparent';
    button.style.border = 'none';
    button.classList.add('followup-button');
    button.style.display = 'block';
    button.style.marginBottom = '5px';
    button.style.color = "royalblue";
    button.style.textAlign = "left";
    button.addEventListener('click', () => {
      // An answer can depend on its question, so send both.
      const prompt = `Use this question: ${question} to expand upon this content ${userInput}\n\n${contentToRender}`;
      general_agent(prompt);
    });
    relatedDiv.appendChild(button);
  });

  preview.appendChild(relatedDiv);
}

function removeLeadingNumberAndAsterisks(text) {
  let cleanedText = text.replace(/^\d+\.\s*/, '');
  cleanedText = cleanedText.replace(/\*/g, '');
  return cleanedText;
}

function general_agent(text, links = [window.location.href]) {
  const event = new CustomEvent("aiActionCompleted", {
    detail: {
      text,
      type: "general",
      links: links,
    },
  });
  window.dispatchEvent(event);
}

function generateDiagramId(type_of_custom_event, text, type_of_action, id) {
  const event = new CustomEvent(type_of_custom_event, {
    detail: {
      text: text,
      type: type_of_action,
      diagramId: id,
    },
  });
  window.dispatchEvent(event);
}

// Attaches the input handlers again, for example after a saved chat is restored.
export function reinitializeEditableInputs(shadowRoot) {
  initializeCodeCopyButtons(shadowRoot);
  const editableContainers = shadowRoot.querySelectorAll('.user-input-resubmit');
  
  editableContainers.forEach(container => {
    const editableText = container.querySelector('.editable-text');
    const enterButton = container.querySelector('.enter-button');
    
    if (!editableText || !enterButton) return;

    // Cloning drops any listeners that are already attached.
    const newEditableText = editableText.cloneNode(true);
    const newEnterButton = enterButton.cloneNode(true);
    editableText.parentNode.replaceChild(newEditableText, editableText);
    enterButton.parentNode.replaceChild(newEnterButton, enterButton);
    
    initializeSpoilerEditing(container);
  });
}
