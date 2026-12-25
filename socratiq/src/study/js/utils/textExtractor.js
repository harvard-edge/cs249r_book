// Host-book DOM text extraction for Study tools (chat retrieval, section and
// cumulative quizzes, search, and knowledge graph). Excludes navigation, widgets,
// hidden content, and closed quiz solutions.
//
// Directory split note: src/study/js/utils/ houses host-page DOM extraction,
// viewport capture, stable paragraph IDs, and HTML escaping; src/study/js/libs/utils/
// houses Study workspace internals (IndexedDB, saved-chat persistence, TOC cache,
// theme manager, token counter, and Shadow DOM UI helpers).

import {figureParameter} from '../../../shared/figure-parameters.mjs';
import { TEXT_EXTRACTION_CONFIG } from '../../configs/client.config.js';

const READABLE_BOOK_EXCLUDE_SELECTOR = [
  'nav',
  'aside:not(.column-margin)',
  'header',
  'footer',
  'script',
  'style',
  'noscript',
  'form',
  'button',
  'input',
  'select',
  'textarea',
  '#socratiq-reader',
  '#widget-chat-container',
  '#collaborative-widget-host',
  '.chapter-concept-map',
  '.mlsys-figure-tabs',
  '.mlsys-explore-panel',
  'textarea.pseudocode',
  'mjx-assistive-mml',
  '[data-socratiq-ignore]',
  '[data-sq-ui]',
  '.quiz-reveal',
  '.callout-quiz-answer',
  '[hidden]',
  '[inert]',
  '[aria-hidden="true"]',
  ...(TEXT_EXTRACTION_CONFIG.excludeSelectors || TEXT_EXTRACTION_CONFIG.NAV_SELECTORS || [])
].filter((value, index, self) => value && self.indexOf(value) === index).join(', ');

// Rough estimate: about four characters per token for English text.
function estimateTokens(text) {
  if (!text) return 0;
  const cleanText = text.replace(/\s+/g, ' ').trim();
  return Math.ceil(cleanText.length / 4);
}

// True for interface elements and for elements that are hidden or fully transparent.
function shouldExcludeElement(element) {
  if (!element || element.nodeType !== 1) return false;

  if (typeof element.matches === 'function' && element.matches(READABLE_BOOK_EXCLUDE_SELECTOR)) {
    return true;
  }

  const view = element.ownerDocument?.defaultView || (typeof window !== 'undefined' ? window : null);
  if (view && typeof view.getComputedStyle === 'function') {
    try {
      const style = view.getComputedStyle(element);
      if (
        style?.display === 'none' ||
        style?.visibility === 'hidden' ||
        style?.visibility === 'collapse' ||
        style?.contentVisibility === 'hidden' ||
        style?.opacity === '0'
      ) {
        return true;
      }
    } catch {
      // Ignore computed style errors in non-browser test environments
    }
  }

  const role = element.getAttribute?.('role');
  if (role && ['navigation', 'banner', 'contentinfo'].includes(role)) {
    return true;
  }

  return false;
}

// Paragraph search starts below the book root, so check enclosing UI as
// well as filtering individual descendants. Recheck when retrieving a match.
export function readableParagraphText(paragraph) {
  if (!paragraph?.isConnected || paragraph.closest('details:not([open]), [contenteditable]:not([contenteditable="false"])')) return '';
  for (let node = paragraph.parentElement; node; node = node.parentElement) {
    if (shouldExcludeElement(node)) return '';
  }
  return extractReadableBookText(paragraph);
}

/**
 * Extracts readable book text from a DOM subtree, preserving MathJax and KaTeX
 * inline TeX ($...$) and filtering out navigation, widgets, and hidden chrome.
 * @param {Element} rootElement - The root element to extract text from
 * @param {Object} [options] - Optional extraction configuration
 * @param {boolean} [options.includeClosedDetails=false] - Whether to traverse closed <details> bodies
 * @returns {string} - Clean readable text
 */
export function extractReadableBookText(rootElement = typeof document !== 'undefined' ? document.body : null, options = {}) {
  if (!rootElement) return '';
  const { includeClosedDetails = false } = options;

  const mathMap = new Map();
  const win = rootElement.ownerDocument?.defaultView || (typeof window !== 'undefined' ? window : null);
  try {
    const mathItems = win?.MathJax?.startup?.document?.getMathItemsWithin?.(rootElement) || [];
    for (const item of mathItems) {
      const root = item?.typesetRoot?.nodeType === 1 ? item.typesetRoot : (item?.element?.nodeType === 1 ? item.element : null);
      const tex = typeof item?.math === 'string' ? item.math.trim() : (typeof item?.tex === 'string' ? item.tex.trim() : '');
      if (root && tex) {
        mathMap.set(root, tex);
      }
    }
  } catch {
    // MathJax may not be initialized yet
  }

  const parts = [];

  const visit = (node) => {
    if (!node) return;
    if (node.nodeType === 3) {
      parts.push(node.nodeValue || node.data || '');
      return;
    }
    if (node.nodeType !== 1) return;
    if (shouldExcludeElement(node)) return;

    if (mathMap.has(node)) {
      const tex = mathMap.get(node);
      if (tex) parts.push(` $${tex}$ `);
      return;
    }

    if (typeof node.matches === 'function' && node.matches('.katex, mjx-container')) {
      const annotation = node.querySelector?.('annotation[encoding="application/x-tex"]');
      const tex = annotation?.textContent?.trim();
      if (tex) {
        parts.push(` $${tex}$ `);
        return;
      }
      const assistive = node.querySelector?.('mjx-assistive-mml')?.textContent?.trim();
      if (assistive) {
        parts.push(` ${assistive} `);
        return;
      }
    }

    if (node.tagName === 'DETAILS' && !node.open && !includeClosedDetails) {
      const summary = Array.from(node.children || node.childNodes || []).find(
        child => child?.tagName === 'SUMMARY'
      ) || node.querySelector?.('summary');
      if (summary) visit(summary);
      return;
    }

    for (const child of node.childNodes || []) {
      visit(child);
    }
  };

  visit(rootElement);

  // Add the current settings of interactive figures, which the walk above skips.
  if (typeof rootElement.querySelectorAll === 'function') {
    const panels = [...rootElement.querySelectorAll('[data-mlsys-explore] .mlsys-explore-panel')];
    const pairs = [];
    for (const panel of panels) {
      if (panel.closest?.('form, fieldset, nav, aside, [hidden], [inert]')) continue;
      for (const ctrl of panel.querySelectorAll('input[type="range"], select')) {
        if (ctrl.closest?.('form, fieldset, [hidden], [inert]')) continue;
        let label = (ctrl.getAttribute('aria-label') || '').trim();
        if (!label && ctrl.id && ctrl.ownerDocument) {
          const explicit = ctrl.ownerDocument.querySelector(`label[for="${ctrl.id.replace(/"/g, '\\"')}"]`);
          if (explicit) label = explicit.textContent.trim();
        }
        if (!label) {
          const parentLabel = ctrl.closest('label');
          if (parentLabel) {
            label = [...parentLabel.childNodes]
              .filter(n => n !== ctrl && !(n.nodeType === 1 && n.contains(ctrl)))
              .map(n => n.textContent || '')
              .join(' ')
              .trim();
          }
        }
        if (!label && ctrl.previousElementSibling && /^(LABEL|SPAN)$/i.test(ctrl.previousElementSibling.tagName)) {
          label = ctrl.previousElementSibling.textContent.trim();
        }
        const pair = figureParameter(label, ctrl);
        if (pair) pairs.push(pair);
      }
    }
    if (pairs.length) {
      parts.push(` [Interactive figure parameters: ${pairs.join(', ')}] `);
    }
  }
  return parts.join('').replace(/\s+/g, ' ').trim();
}

// Extracts text per top-level chapter <section> (in reading order) so cumulative
// quizzes cover the whole chapter rather than one monolithic <main> block. Falls
// back to the first matching CONTENT_SELECTORS root when a page has no <section>s.
function extractTextContentWithSources(rootElement = document.body) {
  if (!rootElement) {
    console.warn('No root element provided for text extraction');
    return { text: '', sources: [] };
  }
  
  const sources = [];
  const contentSections = [];
  
  const mainContentSelectors = TEXT_EXTRACTION_CONFIG.CONTENT_SELECTORS;
  let containerRoot = null;
  for (const selector of mainContentSelectors) {
    const found = rootElement.querySelector(selector);
    if (found) {
      containerRoot = found;
      break;
    }
  }
  if (!containerRoot) containerRoot = rootElement;

  const topSections = Array.from(containerRoot.querySelectorAll('section')).filter(
    sec => !sec.parentElement?.closest('section') && !shouldExcludeElement(sec),
  );
  const contentElements = topSections.length > 0 ? topSections : [containerRoot];
  
  contentElements.forEach((element, index) => {
    const elementId = element.id || `content-section-${index}`;
    const elementClass = element.className || '';
    const elementTag = element.tagName.toLowerCase();
    const headingNode = element.querySelector?.('h2, h1, h3');
    const headingLabel = headingNode ? extractReadableBookText(headingNode).trim() : '';
    
    const blockNodes = Array.from(
      element.querySelectorAll?.('p, li, blockquote, details[class*="callout-"]:not(.callout-quiz-answer):not(.callout-quiz-question)') || [],
    ).filter(node => {
      if (node.tagName === 'P' && node.closest?.('li, blockquote, details')) return false;
      if (node.closest?.('.quiz-reveal, .callout-quiz-answer, [hidden], [inert], [aria-hidden="true"]')) return false;
      return true;
    });
    const paragraphs = blockNodes
      .map(node => node.tagName === 'DETAILS'
        ? extractReadableBookText(node, { includeClosedDetails: true }).trim()
        : readableParagraphText(node).trim())
      .filter(p => p.length >= 30);

    const textContent = paragraphs.length > 0
      ? paragraphs.join('\n\n')
      : extractReadableBookText(element);
    
    if (textContent.length > 50) {
      const source = {
        sourceId: `source-${index}`,
        label: headingLabel || elementId || `${elementTag}-${index}`,
        content: textContent,
        paragraphs: paragraphs.length > 0 ? paragraphs : [textContent],
        pageUrl: getCurrentPageUrl(),
        domain: window.location.hostname,
        level: topSections.length > 0 ? 'section' : 'page',
        position: index,
        elementId: elementId,
        elementClass: elementClass,
        elementTag: elementTag
      };
      
      sources.push(source);
      contentSections.push(`## ${source.label}\n\n${source.content}`);
    }
  });
  
  const combinedText = contentSections.join('\n\n---\n\n');
  
  return {
    text: combinedText,
    sources: sources
  };
}

// Deterministically samples whole paragraphs evenly across `paragraphs` in document
// order up to `maxTokens`, preserving decimal numbers, equations, and verbatim quotes.
function sampleParagraphsInOrder(paragraphs, maxTokens = TEXT_EXTRACTION_CONFIG.MAX_TOKENS) {
  const blocks = (Array.isArray(paragraphs) && paragraphs.length > 0 ? paragraphs : [String(paragraphs || '')])
    .map(b => String(b || '').trim())
    .filter(Boolean);
  if (blocks.length === 0) return '';

  const totalTokens = blocks.reduce((sum, b) => sum + estimateTokens(b), 0);
  if (totalTokens <= maxTokens) return blocks.join('\n\n');

  const maxChars = Math.max(320, maxTokens * 4);
  if (blocks.length === 1) {
    const prefix = blocks[0].slice(0, maxChars);
    const boundary = Math.max(prefix.lastIndexOf(' '), prefix.lastIndexOf('\n'));
    return (boundary > maxChars * 0.8 ? prefix.slice(0, boundary) : prefix).trim();
  }

  // Pick evenly spaced indices across the section so beginning, middle, and end are represented in order.
  const avgTokens = Math.max(1, totalTokens / blocks.length);
  const targetCount = Math.max(1, Math.min(blocks.length, Math.floor(maxTokens / avgTokens)));
  const chosenIndices = new Set();
  for (let k = 0; k < targetCount; k += 1) {
    const idx = targetCount === 1 ? 0 : Math.round((k * (blocks.length - 1)) / (targetCount - 1));
    chosenIndices.add(idx);
  }

  const picked = [];
  let usedTokens = 0;
  for (const idx of [...chosenIndices].sort((a, b) => a - b)) {
    const block = blocks[idx];
    const t = estimateTokens(block);
    if (picked.length > 0 && usedTokens + t > maxTokens) continue;
    if (picked.length === 0 && t > maxTokens) {
      const prefix = block.slice(0, maxChars);
      const boundary = Math.max(prefix.lastIndexOf(' '), prefix.lastIndexOf('\n'));
      picked.push((boundary > maxChars * 0.8 ? prefix.slice(0, boundary) : prefix).trim());
      break;
    }
    picked.push(block);
    usedTokens += t;
  }
  return picked.join('\n\n');
}

/**
 * Extract the page text for a cumulative quiz, sampled down if it is too long.
 * Never throws. On failure the text is empty and an error field gives the reason.
 */
export function extractPageTextWithSourcesForQuiz(rootElement = document.body) {
  try {
    
    const extractionResult = extractTextContentWithSources(rootElement);
    
    if (!extractionResult.text || extractionResult.sources.length === 0) {
      console.warn('No text content or sources found on the page');
      return {
        text: '',
        sources: [],
        tokens: 0,
        sampled: false,
        originalTokens: 0
      };
    }
    
    const originalTokens = estimateTokens(extractionResult.text);
    
    const samplingResult = sampleTextContentWithSources(extractionResult.sources, TEXT_EXTRACTION_CONFIG.MAX_TOKENS);
    const finalText = samplingResult.text;
    const finalTokens = samplingResult.tokens;
    const wasSampled = finalTokens < originalTokens;

    return {
      text: finalText,
      sources: samplingResult.sampledSources,
      tokens: finalTokens,
      sampled: wasSampled,
      originalTokens: originalTokens
    };
    
  } catch (error) {
    console.error('Error extracting page text with sources:', error);
    return {
      text: '',
      sources: [],
      tokens: 0,
      sampled: false,
      originalTokens: 0,
      error: error.message
    };
  }
}

// Gives every chapter section an equal share of `maxTokens` in reading order so
// cumulative chapter quizzes cover the entire chapter rather than only Section 1.
function sampleTextContentWithSources(sources, maxTokens = TEXT_EXTRACTION_CONFIG.MAX_TOKENS) {
  if (!sources || sources.length === 0) {
    return { text: '', tokens: 0, sampledSources: [] };
  }
  
  const totalTokens = sources.reduce((sum, source) => sum + estimateTokens(source.content), 0);
  
  if (totalTokens <= maxTokens) {
    const combinedText = sources.map(source => `## ${source.label}\n\n${source.content}`).join('\n\n---\n\n');
    return {
      text: combinedText,
      tokens: totalTokens,
      sampledSources: sources
    };
  }
  
  const tokensPerSource = Math.max(80, Math.floor(maxTokens / sources.length));
  const sampledSources = [];
  let sampledTokens = 0;
  
  for (let i = 0; i < sources.length; i += 1) {
    const source = sources[i];
    const remainingSourcesCount = sources.length - i;
    const budgetLeft = Math.max(80, maxTokens - sampledTokens);
    const share = Math.max(tokensPerSource, Math.floor(budgetLeft / remainingSourcesCount));
    const paragraphs = source.paragraphs || source.content.split(/\n{2,}/);
    const sampledContent = sampleParagraphsInOrder(paragraphs, share);
    if (!sampledContent) continue;
    const actualTokens = estimateTokens(sampledContent);
    sampledSources.push({
      ...source,
      content: sampledContent,
      tokens: actualTokens,
    });
    sampledTokens += actualTokens;
  }
  
  const combinedText = sampledSources.map(source => `## ${source.label}\n\n${source.content}`).join('\n\n---\n\n');

  return {
    text: combinedText,
    tokens: sampledTokens,
    sampledSources: sampledSources
  };
}

export function getCurrentPageUrl() {
  // Citations need the page identity only. Query strings and fragments may
  // contain personal parameters or temporary authorization state.
  return window.location.origin + window.location.pathname;
}

export function getCurrentPageTitle() {
  return document.title || 'Untitled Page';
}
