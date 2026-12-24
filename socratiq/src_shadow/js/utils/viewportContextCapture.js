// Collects the book text on the screen, so a Section Quiz can cover what the reader is
// looking at. toolbar.js loads it when a quiz is requested.

import { readableParagraphText, getCurrentPageUrl } from './textExtractor.js';

const VIEWPORT_EXCLUDED_SELECTOR = [
  '#socratiq-reader',
  '#widget-chat-container',
  '#collaborative-widget-host',
  'mjx-assistive-mml',
  '.chapter-concept-map',
  '.mlsys-figure-tabs',
  '.mlsys-explore-panel',
  '[data-socratiq-ignore]',
  'nav',
  'header',
  'footer',
  'aside', '.column-margin', '.quiz-reveal', '.callout-quiz-answer', '[data-sq-ui]',
  '[hidden]', '[inert]', '[aria-hidden="true"]', 'details:not([open])'
].join(', ');

export class ViewportContextCapture {
  static captureCurrentContext() {
    const context = {
      url: getCurrentPageUrl(),
      title: document.title || 'Untitled Page',
      domain: window.location.hostname,
      timestamp: new Date().toISOString(),
      
      viewport: {
        width: window.innerWidth,
        height: window.innerHeight,
        scrollX: window.scrollX,
        scrollY: window.scrollY
      },
      
      content: this.getVisibleContent(),
      
      position: this.getCurrentPosition()
    };
    
    return context;
  }

  static getVisibleContent() {
    // Leave room for the surrounding page summary in the provider quote.
    const budget = 9000;
    const sources = [];
    let text = '';
    for (const element of this.getVisibleElements()) {
      const position = sources.length;
      const label = element.id || `element-${position}`;
      const prefix = (position ? '\n\n---\n\n' : '') + `## ${label}\n\n`;
      const remaining = budget - text.length - prefix.length;
      if (remaining < 1) break;
      const content = this.extractTextFromElement(element).slice(0, remaining);
      if (!content) continue;
      sources.push({
        sourceId: `viewport-source-${position}`, label, content,
        pageUrl: getCurrentPageUrl(), domain: window.location.hostname,
        level: 'viewport', position, elementId: label, elementClass: element.className,
        elementTag: element.tagName.toLowerCase(), boundingRect: element.getBoundingClientRect()
      });
      text += prefix + content;
    }
    return {text, sources, totalLength: text.length, sourceCount: sources.length};
  }

  // Returns the text blocks on the screen that belong to one section, with its heading.
  static getVisibleElements() {
    const root = document.querySelector('main#quarto-document-content, main, article') || document.body;
    // Walk document order once. An intersecting chapter wrapper can contain
    // the entire book page, including sections far above the reading position.
    const blocks = 'h1,h2,h3,h4,h5,h6,p,li,td,th,blockquote,pre,figcaption,dt,dd';
    const visible = [];
    for (const element of root.querySelectorAll(blocks)) {
      if (!this.isElementVisible(element, window.innerHeight, window.innerWidth)) continue;
      if (element.querySelector(blocks)) continue;
      visible.push(element);
    }
    if (!visible.length) return [];
    // Around a section boundary, favor the passage at the viewport center.
    const middle = window.innerHeight / 2;
    const distance = element => {
      const rect = element.getBoundingClientRect();
      return Math.max(0, rect.top - middle, middle - rect.bottom);
    };
    const anchor = visible.reduce((best, el) => distance(el) < distance(best) ? el : best);
    const scope = anchor.closest('section.level2') || anchor.closest('section') || root;
    const selected = visible.filter(el => scope.contains(el));
    const heading = scope.querySelector(':scope > :is(h1,h2,h3,h4,h5,h6)');
    if (heading && !selected.includes(heading)) selected.unshift(heading);
    return selected;
  }

  static isElementVisible(element, viewportHeight, viewportWidth) {
    if (typeof element?.closest === 'function' && element.closest(VIEWPORT_EXCLUDED_SELECTOR)) {
      return false;
    }
    const rect = element.getBoundingClientRect();
    
    const isInViewport = (
      rect.top < viewportHeight &&
      rect.bottom > 0 &&
      rect.left < viewportWidth &&
      rect.right > 0
    );
    
    const hasContent = element.textContent && element.textContent.trim().length > 0;
    
    const isNotHidden = (
      element.offsetWidth > 0 &&
      element.offsetHeight > 0 &&
      window.getComputedStyle(element).display !== 'none' &&
      window.getComputedStyle(element).visibility !== 'hidden'
    );
    
    return isInViewport && hasContent && isNotHidden;
  }

  static extractTextFromElement(element) {
    if (!element) return '';
    if (typeof element.closest === 'function' && element.closest(VIEWPORT_EXCLUDED_SELECTOR)) {
      return '';
    }
    return readableParagraphText(element).replace(/\s+/g, ' ').trim();
  }

  static getCurrentPosition() {
    return {
      scrollX: window.scrollX,
      scrollY: window.scrollY,
      scrollMaxX: document.documentElement.scrollWidth - window.innerWidth,
      scrollMaxY: document.documentElement.scrollHeight - window.innerHeight,
      scrollPercentage: {
        x: (window.scrollX / (document.documentElement.scrollWidth - window.innerWidth)) * 100,
        y: (window.scrollY / (document.documentElement.scrollHeight - window.innerHeight)) * 100
      }
    };
  }

  static createContextSummary(context) {
    const { url, title, content, position } = context;
    
    return `Current Page Context:
- URL: ${url}
- Title: ${title}
- Content Length: ${content.totalLength} characters
- Visible Sources: ${content.sourceCount}
- Scroll Position: ${Math.round(position.scrollPercentage.y)}% down the page
- Viewport: ${context.viewport.width}x${context.viewport.height}

Visible Content:
${content.text}`;
  }

  // Checks that there is enough text for a quiz. message is shown to the reader.
  static validateContext(context) {
    const { content } = context;
    // A single visible paragraph is sufficient. Do not satisfy the
    // minimum with headings, source labels, or duplicate ancestor text.
    const minContentLength = 80;
    const prose = content.sources.filter(source => !/^h[1-6]$/.test(source.elementTag));
    const isValid = prose.reduce((n, source) => n + source.content.length, 0) >= minContentLength;
    return {
      isValid, contentLength: content.totalLength, sourceCount: content.sourceCount,
      hasContent: Boolean(prose.length), minContentLength, minSources: 1,
      message: isValid ? 'Context is sufficient for quiz generation'
        : 'Scroll to a paragraph in the section you want to practice, then try Section Quiz again.'
    };
  }
}
