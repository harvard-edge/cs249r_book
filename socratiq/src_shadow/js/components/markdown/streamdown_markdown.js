// streamdown_markdown.js - STREAMDOWN-powered markdown with custom features
// This file uses STREAMDOWN's core libraries for powerful streaming markdown

import mermaid from 'mermaid';
import katex from 'katex';
import markdownit from 'markdown-it';
import markdownItContainer from 'markdown-it-container';
import DOMPurify from 'dompurify';
import { htmlLoader } from './loader';
import { findClosestAIMessage } from '../../libs/utils/utils.js';
import { containsWordReference } from '../../libs/diagram/mermaid';
import { generateUniqueId } from '../../libs/utils/utils.js';

let shadowEle;
let mermaidInitialized = false;

// ===== STREAMDOWN CORE FUNCTIONALITY =====

// Initialize STREAMDOWN's core libraries
async function initializeStreamdown() {
  // Initialize Mermaid
  if (!mermaidInitialized) {
    mermaid.initialize({
      startOnLoad: false,
      theme: 'default',
      securityLevel: 'strict',
      fontFamily: 'monospace',
      // SVG text survives sanitization; HTML foreignObject labels are removed.
      htmlLabels: false,
      flowchart: { htmlLabels: false },
      suppressErrorRendering: true
    });
    mermaidInitialized = true;
  }

}

// STREAMDOWN's incomplete markdown parsing (from their source)
function parseIncompleteMarkdown(text) {
  if (!text || typeof text !== 'string') return text;

  // Handle incomplete code blocks
  const codeBlockMatches = text.match(/```[\s\S]*$/);
  if (codeBlockMatches && !text.includes('```', text.lastIndexOf('```') + 3)) {
    text += '\n```';
  }

  // Handle incomplete bold/italic
  const boldMatches = text.match(/\*\*[^*]*$/);
  if (boldMatches && !text.includes('**', text.lastIndexOf('**') + 2)) {
    text += '**';
  }

  const italicMatches = text.match(/\*[^*]*$/);
  if (italicMatches && !text.includes('*', text.lastIndexOf('*') + 1)) {
    text += '*';
  }

  // Handle incomplete inline code
  const codeMatches = text.match(/`[^`]*$/);
  if (codeMatches && !text.includes('`', text.lastIndexOf('`') + 1)) {
    text += '`';
  }

  // Handle incomplete links
  const linkMatches = text.match(/(!?\[)([^\]]*?)$/);
  if (linkMatches) {
    if (linkMatches[1].startsWith('!')) {
      const lastIndex = text.lastIndexOf(linkMatches[1]);
      text = text.substring(0, lastIndex);
    } else {
      text = `${text}](streamdown:incomplete-link)`;
    }
  }

  // Handle incomplete math
  const mathMatches = text.match(/\$\$[\s\S]*$/);
  if (mathMatches && (text.match(/\$\$/g) || []).length % 2 === 1) {
    text += '$$';
  }

  return text;
}

// STREAMDOWN's markdown parsing with streaming support
function parseMarkdownWithStreaming(text, parseIncomplete = true) {
  if (parseIncomplete) {
    text = parseIncompleteMarkdown(text);
  }

  // Use markdown-it for parsing (already imported for custom containers)
  return md.render(text);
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

// Code highlighting using plain pre/code with language class (compatible with any CSS theme)
function highlightCode(code, language) {
  const escaped = code
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;');
  const langClass = language ? ` class="language-${language}"` : '';
  return `<pre><code${langClass}>${escaped}</code></pre>`;
}

// STREAMDOWN's Mermaid rendering
async function renderMermaid(chart, containerId) {
  if (!mermaidInitialized) {
    await initializeStreamdown();
  }

  try {
    const id = `mermaid-${containerId}-${Date.now()}-${Math.random().toString(36).substr(2, 9)}`;
    const { svg } = await mermaid.render(id, chart);
    return DOMPurify.sanitize(svg, { USE_PROFILES: { svg: true, html: true } });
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

// STREAMDOWN's math rendering. The input is decoded text from a text node, so
// everything outside a math span is escaped: decoding must never turn shown
// markup back into live HTML.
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

// ===== CUSTOM CONTAINERS (Our Unique Features) =====

// Model output is untrusted: raw HTML in it is shown as text, never parsed.
const md = markdownit({
  html: false,
});

// Model-derived HTML may use Markdown structure and our container markup, but
// nothing that loads remote resources or collects input (beacons, phishing forms).
export const MODEL_HTML_POLICY = Object.freeze({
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

// 1. Spoiler container with editable input
md.use(markdownItContainer, 'spoiler', {
  validate: function(params) {
    return params.trim().match(/^spoiler\s+(.*)$/);
  },
  render: function(tokens, idx, options, env, self) {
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

// 2. Info container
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

// 3. Network warning container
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

// 4. Loader container
md.use(markdownItContainer, 'loader', {
  render: function (tokens, idx) {
    if (tokens[idx].nesting === 1) {
      return htmlLoader;
    } else {
      return '';
    }
  }
});

// 5. Custom Reference Syntax Plugin
// Handles {{ref:target-id:display-text}} syntax
md.use(function(md) {
  // Add inline rule for custom references
  md.inline.ruler.before('text', 'custom_ref', function(state, silent) {
    const start = state.pos;
    const max = state.posMax;
    
    // Look for {{ref: pattern
    if (state.src.charCodeAt(start) !== 0x7B /* { */) return false;
    if (state.src.charCodeAt(start + 1) !== 0x7B /* { */) return false;
    
    
    // Find the closing }}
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
    
    // Parse the reference: ref:target-id:display-text:source-url or ref:target-id:display-text or ref:target-id
    // Handle both 2, 3, and 4 part formats
    if (!content.startsWith('ref:')) {
      return false;
    }
    
    const refContent = content.substring(4); // Remove 'ref:' prefix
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
      sourceUrl = parts.slice(2).join(':'); // Join remaining parts in case URL contains colons
      
        // Custom reference parsed successfully
    }
    
    
    if (silent) return true;
    
    // Create token
    const token = state.push('custom_ref', '', 0);
    token.content = content;
    token.targetId = targetId;
    token.displayText = displayText;
    token.sourceUrl = sourceUrl;
    token.markup = '{{}}';
    
    state.pos = pos + 2;
    return true;
  });
  
  // Add renderer for custom references
  md.renderer.rules.custom_ref = function(tokens, idx, options, env, self) {
    const token = tokens[idx];
    const targetId = token.targetId;
    const displayText = token.displayText;
    const sourceUrl = token.sourceUrl;
    
    
    if (!isValidReferenceId(targetId) || !safeReferenceUrl(sourceUrl)) {
      return md.utils.escapeHtml(displayText || targetId || 'Source');
    }
    const href = safeReferenceUrl(sourceUrl);
    href.hash = targetId;

    // Generate unique ID for this reference
    const refId = `custom-ref-${targetId}-${Date.now()}-${Math.random().toString(36).substr(2, 9)}`;
    
    // Try to get the actual paragraph content for the tooltip
    let actualContent = displayText; // Default to displayText
    try {
      // Try to find the target element to get its actual content
      const targetElement = document.querySelector(`[data-fuzzy-id="${targetId}"]`);
      if (targetElement && targetElement.textContent) {
        actualContent = targetElement.textContent.trim();
      } else {
      }
    } catch (error) {
    }
    
    // Build data attributes
    const dataAttributes = [
      `data-target-id="${targetId}"`,
      `data-display-text="${md.utils.escapeHtml(displayText)}"`,
      `data-quoted-text="${md.utils.escapeHtml(actualContent)}"` // Store the actual quoted text as attribute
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

// ===== CUSTOM REFERENCE HANDLERS =====

/**
 * Handle custom reference clicks
 * @param {string} targetId - The target ID to scroll to
 */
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
    if (link && !link.contains(event.relatedTarget)) hideCustomReferenceTooltip(link.dataset.targetId);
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

/**
 * Scroll to a custom reference target
 * @param {HTMLElement} targetElement - The element to scroll to
 */
function scrollToCustomReference(targetElement) {
  console.log(`🔍 Scrolling to custom reference target:`, targetElement);
  
  // Clear any existing highlights
  document.querySelectorAll('.custom-reference-highlight').forEach(el => {
    el.classList.remove('custom-reference-highlight', 'animate');
  });
  
  // Add highlight class
  targetElement.classList.add('custom-reference-highlight');
  targetElement.animate?.([{ backgroundColor: 'rgba(142, 21, 55, 0.25)' }, { backgroundColor: 'transparent' }], { duration: 3000 });
  
  // Scroll to element
  try {
    targetElement.scrollIntoView({
      behavior: 'smooth',
      block: 'center'
    });
    
    // Add animation class
    setTimeout(() => {
      targetElement.classList.add('animate');
    }, 100);
    
    // Remove highlight after 3 seconds
    setTimeout(() => {
      targetElement.classList.remove('custom-reference-highlight', 'animate');
    }, 3000);
    
  } catch (error) {
    console.error('Error scrolling to custom reference:', error);
  }
}

/**
 * Show custom reference tooltip
 * @param {string} targetId - The target ID
 * @param {Event} event - Mouse event
 * @param {string} displayText - The display text
 */
function showCustomReferenceTooltip(targetId, event, displayText) {
  const referenceLink = event.target?.closest?.('.custom-reference-pill');
  
  // Clear any existing hide timeout
  if (window.customTooltipHideTimeout) {
    clearTimeout(window.customTooltipHideTimeout);
    window.customTooltipHideTimeout = null;
  }
  
  // First, try to get the content from the stored reference data
  let targetContent = '';
  let isCrossPage = false;
  
  // Find the reference link element to get stored data
  const referenceLinks = shadowEle ? shadowEle.querySelectorAll(`[data-target-id="${targetId}"]`) : document.querySelectorAll(`[data-target-id="${targetId}"]`);
  
  if (referenceLinks.length > 0) {
    const linkElement = referenceLinks[0];
    const sourceUrl = linkElement.getAttribute('data-source-url');
    const currentUrl = window.location.href;
    const quotedText = linkElement.getAttribute('data-quoted-text');
    
    // Check if this is a cross-page reference
    isCrossPage = sourceUrl && sourceUrl !== currentUrl;
    
    // Use the stored quoted text if available
    if (quotedText) {
      targetContent = quotedText;
    } else {
    }
  }
  
  // If no stored content, try to find the target element on current page
  if (!targetContent) {
    let targetElement = null;
    
    // Method 1: Direct ID match
    targetElement = document.querySelector(`[data-fuzzy-id="${targetId}"]`);
    if (targetElement) {
      targetContent = targetElement.textContent || '';
    } else {
      // Method 2: Partial ID match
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
  
  // Truncate the content if it's too long
  let truncatedContent = targetContent;
  if (targetContent.length > 150) {
    truncatedContent = targetContent.substring(0, 150) + '...';
  }
  
  // Clean up the content - remove extra whitespace and newlines
  truncatedContent = truncatedContent.replace(/\s+/g, ' ').trim();
  
  // Create or get the global tooltip element in shadow DOM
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
  
  // isCrossPage is already determined above
  
  // Update tooltip content safely using DOM construction
  tooltip.textContent = '';
  const titleDiv = document.createElement('div');
  titleDiv.style.fontWeight = '600';
  titleDiv.style.color = '#374151';
  titleDiv.style.marginBottom = '0.5rem';
  titleDiv.textContent = displayText;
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
  
  // Add hover events to the tooltip
  tooltip.onmouseenter = () => {
    if (window.customTooltipHideTimeout) {
      clearTimeout(window.customTooltipHideTimeout);
      window.customTooltipHideTimeout = null;
    }
  };
  
  tooltip.onmouseleave = () => {
    tooltip.style.display = 'none';
  };
  
  // Position tooltip relative to the mouse cursor
  const mouseX = event.clientX;
  const mouseY = event.clientY;
  
  // Show tooltip first to get dimensions
  tooltip.style.display = 'block';
  tooltip.style.visibility = 'hidden';
  
  // Get tooltip dimensions
  const tooltipRect = tooltip.getBoundingClientRect();
  const tooltipWidth = tooltipRect.width;
  const tooltipHeight = tooltipRect.height;
  
  // Calculate position - simplified for debugging
  let left = mouseX + 10; // Show to the right of cursor
  let top = mouseY - 10;  // Show above cursor
  
  // Adjust if tooltip goes off screen
  if (left + tooltipWidth > window.innerWidth - 8) {
    left = mouseX - tooltipWidth - 10; // Show to the left of cursor
  }
  if (top < 8) {
    top = mouseY + 10; // Show below cursor
  }
  
  // Set final position
  tooltip.style.left = `${left}px`;
  tooltip.style.top = `${top}px`;
  tooltip.style.visibility = 'visible';
  
}

/**
 * Hide custom reference tooltip
 * @param {string} targetId - The target ID
 */
function hideCustomReferenceTooltip(targetId) {
  window.customTooltipHideTimeout = setTimeout(() => {
    const container = shadowEle || document;
    const tooltip = container.querySelector('#global-custom-reference-tooltip');
    if (tooltip) {
      tooltip.style.display = 'none';
    }
  }, 300);
}

// ===== CORE FUNCTIONS =====

export function initiateMarkdown(shadowElement) {
  shadowEle = shadowElement;
  // Initialize STREAMDOWN libraries
  initializeStreamdown();
  initializeCustomReferenceInteractions(shadowElement);
  
  // Make custom reference functions globally available
  if (typeof window !== 'undefined') {
    window.handleCustomReferenceClick = handleCustomReferenceClick;
    window.showCustomReferenceTooltip = showCustomReferenceTooltip;
    window.hideCustomReferenceTooltip = hideCustomReferenceTooltip;
  }
  
}

// Content normalization (preserved from original)
function normalizeMarkdownText(text) {
  const lines = text.split('\n');
  
  // Find questions and %%% marker
  let questionLines = [];
  
  const isQuestion = (line) => {
    const cleanLine = line.replace(/^\d+\.\s*/, '')
                         .replace(/\*\*/g, '')
                         .trim();
    return cleanLine.endsWith('?');
  };
  
  // Scan from bottom to top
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
  
  // If we found consecutive questions (2 or more)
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

// Enhanced markdown processing with STREAMDOWN features
async function processMarkdownWithStreamdown(text, parseIncomplete = true) {
  // Normalize content
  const normalizedText = normalizeMarkdownText(text);
  
  // Parse with STREAMDOWN's incomplete markdown support
  let processedText = normalizedText;
  if (parseIncomplete) {
    processedText = parseIncompleteMarkdown(normalizedText);
  }

  // Process custom containers first
  const customContainerHtml = md.render(processedText);
  const sanitizedCustomContainerHtml = DOMPurify.sanitize(customContainerHtml, MODEL_HTML_POLICY);
  
  // Create a temporary container to process the HTML
  const tempDiv = document.createElement('div');
  tempDiv.innerHTML = sanitizedCustomContainerHtml;

  // Process code blocks with STREAMDOWN's highlighting
  const codeBlocks = tempDiv.querySelectorAll('pre code');
  for (const codeBlock of codeBlocks) {
    const code = codeBlock.textContent;
    const className = codeBlock.className;
    const languageMatch = className.match(/language-(\w+)/);
    const language = languageMatch ? languageMatch[1] : 'text';
    
    if (language === 'mermaid') {
      // Handle Mermaid diagrams
      const mermaidContainer = document.createElement('div');
      mermaidContainer.className = 'mermaid-container';
      mermaidContainer.innerHTML = `
        <div class="mermaid-loading">Loading diagram...</div>
      `;
      
      try {
        const svg = await renderMermaid(code, Date.now()); // DOMPurify.sanitize applied inside renderMermaid
        const safeSvg = DOMPurify.sanitize(svg, { USE_PROFILES: { svg: true, html: true } });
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
      // Handle regular code blocks with STREAMDOWN's highlighting
      try {
        const highlightedHtml = highlightCode(code, language);
        const highlightedDiv = document.createElement('div');
        highlightedDiv.innerHTML = highlightedHtml;
        highlightedDiv.className = 'code-block-container';
        
        // Add copy button
        const copyButton = document.createElement('button');
        copyButton.className = 'copy-button';
        copyButton.innerHTML = '📋';
        copyButton.title = 'Copy code';
        copyButton.onclick = () => {
          navigator.clipboard.writeText(code);
          copyButton.innerHTML = '✅';
          setTimeout(() => copyButton.innerHTML = '📋', 2000);
        };
        
        highlightedDiv.appendChild(copyButton);
        codeBlock.parentElement.parentElement.replaceWith(highlightedDiv);
      } catch (error) {
        console.warn('Code highlighting failed:', error);
      }
    }
  }

  // Process math expressions
  const textNodes = [];
  const walker = document.createTreeWalker(
    tempDiv,
    NodeFilter.SHOW_TEXT,
    null,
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

  // Custom references are already processed by the markdown-it plugin above
  // No need to call processReferences from reference_renderer.js as it handles footnote references
  // and would interfere with our custom reference system

  for (const anchor of tempDiv.querySelectorAll('a')) {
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

// Main markdown update function using STREAMDOWN. userInput is the question to show above the answer.
export async function updateMarkdownPreview(text, clone, isResearch = 0, markdownPreviewId = '', userInput = '') {
  initializeCustomReferenceInteractions(clone.getRootNode());
  let preview;
  if (markdownPreviewId) {
    preview = clone.querySelector('#' + markdownPreviewId);
  } else {
    preview = clone.querySelector('#markdown-preview');
  }

  let contentToRender = text;
  let questions = [];

  // Handle %%% questions (preserved functionality)
  const percentIndex = text.indexOf('%%%');
  if (percentIndex !== -1) {
    const questionsText = text.substring(percentIndex + 3);
    questions = questionsText.split('\n')
      .map(sentence => sentence.trim())
      .filter(sentence => sentence.endsWith('?'));
    contentToRender = text.substring(0, percentIndex);
  }

  // Process with STREAMDOWN
  const htmlContent = await processMarkdownWithStreamdown(contentToRender, true);
  
  // Create the final HTML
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
  preview.insertAdjacentHTML('beforeend', DOMPurify.sanitize(finalHtml, FINAL_HTML_POLICY));

  // Initialize editable inputs (preserved functionality)
  initializeSpoilerEditing(preview.querySelector('.streamdown-wrapper'));

  // Add questions section (preserved functionality)
  if (questions.length > 0) {
    addQuestionsToPreview(preview, questions, contentToRender, userInput);
  }
}

// Initialize spoiler editing (preserved functionality)
export function initializeSpoilerEditing(preview) {
  const editableContainers = preview.querySelectorAll('.editable-container');
  
  editableContainers.forEach(container => {
    const editableText = container.querySelector('.editable-text');
    const enterButton = container.querySelector('.enter-button');
    
    if (!editableText || !enterButton) return;

    // Sanitizing removes this attribute, also from saved chats.
    // Plain text only, so pasting cannot add markup. Older browsers refuse that value.
    try { editableText.contentEditable = 'plaintext-only'; } catch { editableText.contentEditable = 'true'; }
    // Add tooltip-style hint
    editableText.setAttribute('title', 'Click to edit, press Enter to submit');
    
    // Handle enter key press
    editableText.addEventListener('keydown', (e) => {
      // Enter also confirms Japanese, Chinese and Korean input. That is not a send.
      if (e.key === 'Enter' && !e.shiftKey && !e.isComposing) {
        e.preventDefault();
        submitEditedText(editableText.textContent, e);
      }
    });
    
    // Handle button click
    enterButton.addEventListener('click', (e) => {
      submitEditedText(editableText.textContent, e);
    });
    
    // Add visual cues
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

// Submit edited text (preserved functionality)
function submitEditedText(text, e) {
  if (!text.trim()) return;
  const aiMessageElement = findClosestAIMessage(e.target);
  
  if (!aiMessageElement) {
    console.warn('Could not find parent AI message element');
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
      ele: aiMessageElement,
      fromRightClickMenu: false,
      source: {
        type: 'editableText',
        containerId: aiMessageElement.id
      }
    }
  });
  window.dispatchEvent(event);
}

// Add questions to preview (preserved functionality)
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
    button.addEventListener('click', function(event) {
      // An answer can depend on its question, so send both.
      const prompt = `Use this question: ${question} to expand upon this content ${userInput}\n\n${contentToRender}`;
      general_agent(prompt);
    });
    relatedDiv.appendChild(button);
  });

  preview.appendChild(relatedDiv);
}

// Helper functions (preserved)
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

// Reinitialize editable inputs (preserved functionality)
export function reinitializeEditableInputs(shadowRoot) {
  const editableContainers = shadowRoot.querySelectorAll('.user-input-resubmit');
  
  editableContainers.forEach(container => {
    const editableText = container.querySelector('.editable-text');
    const enterButton = container.querySelector('.enter-button');
    
    if (!editableText || !enterButton) return;

    // Remove existing event listeners
    const newEditableText = editableText.cloneNode(true);
    const newEnterButton = enterButton.cloneNode(true);
    editableText.parentNode.replaceChild(newEditableText, editableText);
    enterButton.parentNode.replaceChild(newEnterButton, enterButton);
    
    // Reinitialize with new elements
    initializeSpoilerEditing(container);
  });
}

// ===== STREAMDOWN STREAMING RENDERER =====
// Enhanced streaming renderer using STREAMDOWN's core functionality

export class StreamdownMarkdownRenderer {
  constructor(shadowElement) {
    this.shadowElement = shadowElement;
    this.partialContent = '';
    this.isStreaming = false;
    this.streamingQueue = [];
  }

  escapeHtml(value) {
    return escapeHtml(value);
  }

  // Start streaming with STREAMDOWN
  async startStream(markdownPreviewId = '') {
    this.isStreaming = true;
    this.partialContent = '';
    this.streamingQueue = [];
    
    // Initialize STREAMDOWN libraries
    await initializeStreamdown();
    
    const preview = this.shadowElement.querySelector('#' + (markdownPreviewId || 'markdown-preview'));
    if (preview) {
      preview.innerHTML = '<div class="streaming-loader">Streaming content...</div>';
    }
  }

  // Add chunk with STREAMDOWN's parseIncompleteMarkdown feature
  async addChunk(chunk, markdownPreviewId = '') {
    if (!this.isStreaming) return;
    
    this.partialContent += chunk;
    this.streamingQueue.push(chunk);
    
    // Use STREAMDOWN's incomplete markdown parsing
    const processedContent = parseIncompleteMarkdown(this.partialContent);
    
    // Render with STREAMDOWN features
    await this.renderWithStreamdown(processedContent, markdownPreviewId);
  }

  // Render with STREAMDOWN features
  async renderWithStreamdown(content, markdownPreviewId = '') {
    const preview = this.shadowElement.querySelector('#' + (markdownPreviewId || 'markdown-preview'));
    if (!preview) return;

    try {
      // Process with STREAMDOWN
      const htmlContent = await processMarkdownWithStreamdown(content, true);
      
      // Create the final HTML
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

      preview.innerHTML = DOMPurify.sanitize(finalHtml, FINAL_HTML_POLICY);
      
      // Reinitialize custom features
      this.reinitializeCustomFeatures(preview);
      
    } catch (error) {
      console.warn('Error rendering streaming content:', error);
      preview.innerHTML = DOMPurify.sanitize(`<pre>${this.escapeHtml(this.partialContent)}</pre>`);
    }
  }

  // Reinitialize custom features
  reinitializeCustomFeatures(preview) {
    initializeCustomReferenceInteractions(this.shadowElement);
    // Initialize editable inputs
    initializeSpoilerEditing(preview);
    
    // Handle question processing if %%% marker is complete
    this.processQuestionsIfComplete(preview);
  }

  // Process questions only when %%% marker is complete
  processQuestionsIfComplete(preview) {
    if (this.partialContent.includes('%%%')) {
      const percentIndex = this.partialContent.indexOf('%%%');
      const questionsText = this.partialContent.substring(percentIndex + 3);
      
      if (questionsText.trim() && questionsText.includes('?')) {
        const questions = questionsText.split('\n')
          .map(sentence => sentence.trim())
          .filter(sentence => sentence.endsWith('?'));
        
        if (questions.length > 0) {
          addQuestionsToPreview(preview, questions, this.partialContent.substring(0, percentIndex));
        }
      }
    }
  }

  // Complete streaming
  async completeStream(markdownPreviewId = '') {
    this.isStreaming = false;
    
    // Final render with complete content
    await this.renderWithStreamdown(this.partialContent, markdownPreviewId);
    
    // Clear streaming queue
    this.streamingQueue = [];
  }

  // Handle streaming errors
  handleStreamingError(error, markdownPreviewId = '') {
    this.isStreaming = false;
    
    const preview = this.shadowElement.querySelector('#' + (markdownPreviewId || 'markdown-preview'));
    if (preview) {
      preview.innerHTML = DOMPurify.sanitize(`
        <div class="streaming-error" style="
          background-color: #f8d7da;
          border: 1px solid #f5c6cb;
          color: #721c24;
          padding: 1rem;
          border-radius: 4px;
          margin: 1rem 0;
        ">
          <strong>Streaming Error:</strong> ${this.escapeHtml(error.message)}
          <br><br>
          <strong>Partial Content:</strong>
          <pre style="background: white; padding: 0.5rem; border-radius: 3px; margin-top: 0.5rem;">${this.escapeHtml(this.partialContent)}</pre>
        </div>
      `);
    }
  }
}

// StreamdownMarkdownRenderer is already exported as a class declaration above
