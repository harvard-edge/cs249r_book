// Reads book text from the page for the chat, quizzes, search and knowledge graph.
// It leaves out navigation, widgets, hidden content and quiz answers.

import {figureParameter} from '../../../src_shared/figure-parameters.mjs';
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

// Extracts text from the first content selector that matches, or from the root if
// none does. Each content element becomes one source, which quiz answers can cite.
function extractTextContentWithSources(rootElement = document.body) {
  if (!rootElement) {
    console.warn('No root element provided for text extraction');
    return { text: '', sources: [] };
  }
  
  const sources = [];
  const contentSections = [];
  
  const mainContentSelectors = TEXT_EXTRACTION_CONFIG.CONTENT_SELECTORS;
  let contentElements = [];
  
  for (const selector of mainContentSelectors) {
    const elements = rootElement.querySelectorAll(selector);
    if (elements.length > 0) {
      contentElements = Array.from(elements);
      break;
    }
  }
  
  if (contentElements.length === 0) {
    contentElements = [rootElement];
  }
  
  contentElements.forEach((element, index) => {
    const elementId = element.id || `content-section-${index}`;
    const elementClass = element.className || '';
    const elementTag = element.tagName.toLowerCase();
    
    const textContent = extractReadableBookText(element);
    
    if (textContent.length > 50) {
      const source = {
        sourceId: `source-${index}`,
        label: elementId || `${elementTag}-${index}`,
        content: textContent,
        pageUrl: getCurrentPageUrl(),
        domain: window.location.hostname,
        level: 'page',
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

// Shortens text to about maxTokens by joining randomly chosen sentences. They are
// not in their original order, and the result differs on each call.
function sampleTextContent(text, maxTokens = TEXT_EXTRACTION_CONFIG.MAX_TOKENS) {
  const currentTokens = estimateTokens(text);
  
  if (currentTokens <= maxTokens) {
    return text;
  }
  
  const sentences = text.split(/[.!?]+/).filter(s => s.trim().length > 0);
  
  if (sentences.length === 0) {
    const samplingRatio = maxTokens / currentTokens;
    return text.substring(0, Math.floor(text.length * samplingRatio));
  }
  
  const avgTokensPerSentence = currentTokens / sentences.length;
  const targetSentenceCount = Math.floor(maxTokens / avgTokensPerSentence);
  
  const actualTargetCount = Math.min(targetSentenceCount, sentences.length);
  
  const sampledSentences = randomDistributedSampling(sentences, actualTargetCount, maxTokens);
  
  return sampledSentences.join('. ') + '.';
}

// Picks random sentences until it reaches targetCount or about maxTokens.
function randomDistributedSampling(sentences, targetCount, maxTokens) {
  if (sentences.length <= targetCount) {
    return sentences;
  }
  
  const sampledSentences = [];
  let sampledTokens = 0;
  
  const allIndices = Array.from({ length: sentences.length }, (_, i) => i);
  
  const shuffledIndices = shuffleArray([...allIndices]);
  
  for (const index of shuffledIndices) {
    const sentence = sentences[index].trim();
    const sentenceTokens = estimateTokens(sentence);
    
    if (sampledTokens + sentenceTokens <= maxTokens && sampledSentences.length < targetCount) {
      sampledSentences.push(sentence);
      sampledTokens += sentenceTokens;
    }
    
    if (sampledSentences.length >= targetCount || sampledTokens >= maxTokens * 0.95) {
      break;
    }
  }
  
  // Long sentences may have been skipped above. Use the room that is left.
  if (sampledSentences.length < targetCount && sampledTokens < maxTokens * 0.9) {
    const remainingIndices = shuffledIndices.filter(i => !sampledSentences.includes(sentences[i]));
    
    for (const index of remainingIndices) {
      const sentence = sentences[index].trim();
      const sentenceTokens = estimateTokens(sentence);
      
      if (sampledTokens + sentenceTokens <= maxTokens) {
        sampledSentences.push(sentence);
        sampledTokens += sentenceTokens;
      }
      
      if (sampledTokens >= maxTokens * 0.95) {
        break;
      }
    }
  }
  
  return sampledSentences;
}

// Fisher-Yates shuffle that returns a new array.
function shuffleArray(array) {
  const shuffled = [...array];
  for (let i = shuffled.length - 1; i > 0; i--) {
    const j = Math.floor(Math.random() * (i + 1));
    [shuffled[i], shuffled[j]] = [shuffled[j], shuffled[i]];
  }
  return shuffled;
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

// Gives each source an equal share of the token limit. If much of the limit is left,
// sources that were left out can use it.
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
  
  const sourceTokens = sources.map(source => ({
    ...source,
    tokens: estimateTokens(source.content)
  }));
  
  sourceTokens.sort((a, b) => b.tokens - a.tokens);
  
  const sampledSources = [];
  let sampledTokens = 0;
  
  const tokensPerSource = Math.floor(maxTokens / sources.length);
  const minTokensPerSource = Math.floor(tokensPerSource * 0.5);
  
  for (const source of sourceTokens) {
    const targetTokens = Math.min(source.tokens, tokensPerSource);
    
    if (sampledTokens + targetTokens <= maxTokens) {
      const sampledContent = sampleTextContent(source.content, targetTokens);
      const actualTokens = estimateTokens(sampledContent);
      
      if (sampledTokens + actualTokens <= maxTokens) {
        sampledSources.push({
          ...source,
          content: sampledContent,
          tokens: actualTokens
        });
        sampledTokens += actualTokens;
      }
    }
    
    if (sampledTokens >= maxTokens * 0.95) {
      break;
    }
  }
  
  // Use the remaining room for sources that were left out.
  if (sampledTokens < maxTokens * 0.8) {
    const remainingSources = sourceTokens.filter(source => 
      !sampledSources.some(sampled => sampled.sourceId === source.sourceId)
    );
    
    for (const source of remainingSources) {
      const remainingTokens = maxTokens - sampledTokens;
      if (remainingTokens > minTokensPerSource) {
        const sampledContent = sampleTextContent(source.content, remainingTokens);
        const actualTokens = estimateTokens(sampledContent);
        
        if (sampledTokens + actualTokens <= maxTokens) {
          sampledSources.push({
            ...source,
            content: sampledContent,
            tokens: actualTokens
          });
          sampledTokens += actualTokens;
        }
      }
    }
  }
  
  const combinedText = sampledSources.map(source => `## ${source.label}\n\n${source.content}`).join('\n\n---\n\n');

  return {
    text: combinedText,
    tokens: sampledTokens,
    sampledSources: sampledSources
  };
}

// Logs only a failed extraction.
export function logTextExtraction(extractionResult) {
  if (extractionResult.error) {
    console.error('Extraction Error:', extractionResult.error);
  }
}

export function getCurrentPageUrl() {
  // Citations need the page identity only. Query strings and fragments may
  // contain personal parameters or temporary authorization state.
  return window.location.origin + window.location.pathname;
}

export function getCurrentPageTitle() {
  return document.title || 'Untitled Page';
}
