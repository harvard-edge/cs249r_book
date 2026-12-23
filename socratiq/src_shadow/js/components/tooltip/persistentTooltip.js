// Source popovers for the reference numbers in quiz questions. One tooltip serves
// all numbers, including those added later in the page or in a shadow root.

import { ReferenceTooltip } from './referenceTooltip.js';
import {safeSourceUrl, safeSourcePosition} from './source-url.js';

class PersistentTooltipManager {
  constructor() {
    this.tooltip = null;
    this.initialized = false;
    this.init();
  }

  init() {
    if (this.initialized) {
      return;
    }
    
    this.tooltip = new ReferenceTooltip();
    
    this.initializeTooltips();
    
    this.observeContentChanges();
    
    this.setupNavigationListeners();
    
    this.initialized = true;
  }

  initializeTooltips() {
    const mainDocReferenceNumbers = document.querySelectorAll('.reference-number');
    
    const shadowReferenceNumbers = this.findAllReferenceNumbersInShadowDOMs();
    
    const allReferenceNumbers = [...mainDocReferenceNumbers, ...shadowReferenceNumbers];
    
    allReferenceNumbers.forEach((element, index) => {
      const hasSourceData = element.getAttribute('data-source-reference') || 
                           element.getAttribute('data-source-label') || 
                           element.getAttribute('data-source-url');
      
      if (hasSourceData) {
        this.attachTooltipToElement(element, index);
      }
    });
  }

  findAllReferenceNumbersInShadowDOMs() {
    const shadowReferenceNumbers = [];
    
    const allElements = document.querySelectorAll('*');
    
    allElements.forEach(element => {
      if (element.shadowRoot) {
        const referenceNumbers = element.shadowRoot.querySelectorAll('.reference-number');
        shadowReferenceNumbers.push(...referenceNumbers);
      }
    });
    
    return shadowReferenceNumbers;
  }

  attachTooltipToElement(element, index) {
    // Each element gets its listeners only once.
    if (element._tooltipMouseEnter) {
      return;
    }
    
    const sourceUrl = safeSourceUrl(element.getAttribute('data-source-url'));
    const sourceLabel = element.getAttribute('data-source-label') || 
      (sourceUrl ? new URL(sourceUrl).origin : window.location.origin);
    
    const sourceData = {
      sourceReference: element.getAttribute('data-source-reference') || 'No source reference available',
      sourceLabel: sourceLabel,
      sourceUrl: sourceUrl,
      sourcePosition: safeSourcePosition(element.getAttribute('data-source-position'))
    };
    
    element.setAttribute('role', 'button');
    element.tabIndex = 0;
    element.setAttribute('aria-label', `Show source reference ${element.textContent.trim()}`);
    element.setAttribute('aria-haspopup', 'dialog');
    element.setAttribute('aria-expanded', 'false');
    const mouseEnterHandler = () => {
      if (this.tooltip.isVisible && this.tooltip.trigger === element) return;
      this.tooltip.show(element, sourceData);
    };
    const activate = () => {
      if (this.tooltip.isVisible && this.tooltip.trigger === element && this.tooltip.restoreTriggerFocus) {
        this.tooltip.hide();
      } else {
        this.tooltip.show(element, sourceData, {focus: true});
      }
    };
    const keydownHandler = event => {
      if (event.key === 'Enter' || event.key === ' ') {
        event.preventDefault();
        activate();
      }
    };
    
    const mouseLeaveHandler = () => {
      // This does not close an open tooltip: hide() runs only when it is not visible.
      setTimeout(() => {
        if (!this.tooltip.isVisible) {
          this.tooltip.hide();
        }
      }, 100);
    };
    
    element._tooltipMouseEnter = mouseEnterHandler;
    element._tooltipMouseLeave = mouseLeaveHandler;
    
    if (element._tooltipMouseEnter) {
      element.removeEventListener('mouseenter', element._tooltipMouseEnter);
    }
    if (element._tooltipMouseLeave) {
      element.removeEventListener('mouseleave', element._tooltipMouseLeave);
    }
    
    element.addEventListener('mouseenter', mouseEnterHandler);
    element.addEventListener('mouseleave', mouseLeaveHandler);
    element.addEventListener('click', activate);
    element.addEventListener('keydown', keydownHandler);
  }

  observeContentChanges() {
    const observer = new MutationObserver((mutations) => {
      mutations.forEach((mutation) => {
        mutation.addedNodes.forEach((node) => {
          if (node.nodeType === Node.ELEMENT_NODE) {
            if (node.classList && node.classList.contains('reference-number')) {
              const hasSourceData = node.getAttribute('data-source-reference') || 
                                   node.getAttribute('data-source-label') || 
                                   node.getAttribute('data-source-url');
              if (hasSourceData) {
                this.attachTooltipToElement(node, 0);
              }
            }
            
            const referenceNumbers = node.querySelectorAll && 
              node.querySelectorAll('.reference-number');
            if (referenceNumbers && referenceNumbers.length > 0) {
              referenceNumbers.forEach((element, index) => {
                const hasSourceData = element.getAttribute('data-source-reference') || 
                                     element.getAttribute('data-source-label') || 
                                     element.getAttribute('data-source-url');
                if (hasSourceData) {
                  this.attachTooltipToElement(element, index);
                }
              });
            }
            
            if (node.shadowRoot) {
              const shadowReferenceNumbers = node.shadowRoot.querySelectorAll('.reference-number');
              if (shadowReferenceNumbers.length > 0) {
                shadowReferenceNumbers.forEach((element, index) => {
                  const hasSourceData = element.getAttribute('data-source-reference') || 
                                       element.getAttribute('data-source-label') || 
                                       element.getAttribute('data-source-url');
                  if (hasSourceData) {
                    this.attachTooltipToElement(element, index);
                  }
                });
              }
            }
          }
        });
      });
    });
    
    observer.observe(document.body, {
      childList: true,
      subtree: true
    });
  }

  setupNavigationListeners() {
    window.addEventListener('navigateToSource', (event) => {
      const detail = event.detail;
      if (!detail || typeof detail !== 'object' || Array.isArray(detail)) return;
      const url = safeSourceUrl(detail.url);
      if (!url) return;
      const position = safeSourcePosition(detail.position);
      
      // On the same page, scroll. Otherwise open the source page.
      if (window.location.href === url) {
        this.scrollToPosition(position);
      } else {
        this.navigateToSourceWithPosition(url, position);
      }
    });
  }

  scrollToPosition(position) {
    position = safeSourcePosition(position);
    if (position && position > 0) {
      const maxScroll = document.documentElement.scrollHeight - window.innerHeight;
      const targetPosition = Math.min(position, maxScroll);
      
      window.scrollTo({
        top: targetPosition,
        behavior: 'smooth'
      });
    }
  }

  // The scrollTo parameter tells index.js on the target page where to scroll.
  navigateToSourceWithPosition(url, position) {
    url = safeSourceUrl(url);
    if (!url) return;
    position = safeSourcePosition(position);
    if (position && position > 0) {
      const urlObj = new URL(url);
      urlObj.searchParams.set('scrollTo', position.toString());
      url = urlObj.toString();
    }
    
    // Also keep the position in sessionStorage as a backup.
    if (position && position > 0) {
      try {sessionStorage.setItem('scrollToPosition', position.toString());} catch { /* Navigation also carries the position in its URL. */ }
    }
    
    window.location.href = url;
  }

  reinitialize() {
    this.initializeTooltips();
  }
}

let persistentTooltipManager = null;

export function initializePersistentTooltips() {
  if (!persistentTooltipManager) {
    persistentTooltipManager = new PersistentTooltipManager();
  } else {
    persistentTooltipManager.reinitialize();
  }
}
