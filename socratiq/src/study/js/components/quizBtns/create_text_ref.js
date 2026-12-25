// Host-page subsection, callout, and bold-keyword indexer for Study tools'
// "@"-mention autocomplete (smartInput.js) and "+ Context" menu
// (highlight_menu/context-button.js).
//
// Legacy directory note: "quizBtns/" originally held section-picker buttons for
// early quiz prompts; it now houses page-context indexing and @-mention UI
// (quiz action buttons live in components/quiz/create_quiz_button_grp.js and toolbar.js).
//
// Side effects: populates window.subsections and window.keywords and tags matched
// host-page headings/paragraphs/keywords outside IGNORED_CONTEXT_SELECTOR with
// stable paragraph IDs so cited passages can be scrolled into view.
import {generateStableId} from '../../utils/paragraph-id.mjs';
import { extractReadableBookText, readableParagraphText } from '../../utils/textExtractor.js';

const IGNORED_CONTEXT_SELECTOR = [
  'nav',
  'aside:not(.column-margin)',
  'header',
  'footer',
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
].join(', ');

/**
 * Indexes the page's subsections, callouts and bold keywords for the @ menu.
 * Writes window.subsections and window.keywords, which smartInput.js reads.
 * Also adds an id class to headings, paragraphs and list items, and a
 * data-identifier to keywords.
 */
export function get_text_ref() {
    const extractSubsections = () => {
      window.subsections = {};
      const sectionElements = Array.from(document.querySelectorAll("section")).filter(
        sec => !sec.parentElement?.closest("section"),
      );
      sectionElements.forEach((section, sectionIndex) => {
        if (section.closest?.(IGNORED_CONTEXT_SELECTOR)) return;

        const treeWalker = document.createTreeWalker(
          section,
          NodeFilter.SHOW_ELEMENT,
          {
            acceptNode: (node) => {
              if (node.closest?.(IGNORED_CONTEXT_SELECTOR) || node.closest?.('details:not([open])')) {
                return NodeFilter.FILTER_REJECT;
              }
              if (node.tagName === "H3" || node.tagName === "P" || node.tagName === "LI") {
                if (node.tagName === "P" && node.closest?.("li")) {
                  return NodeFilter.FILTER_SKIP;
                }
                return NodeFilter.FILTER_ACCEPT;
              }
              return NodeFilter.FILTER_SKIP;
            },
          }
        );

        let currentSubsection = "";
        let currentText = "";
        let currentHeadingElement = null;
        const subsectionElements = new Map();
        let currentElement;
        let uniqueClass;
        let existingClasses;

        while (treeWalker.nextNode()) {
          currentElement = treeWalker.currentNode;
          if (currentElement.tagName === "H3") {
            const headingReadable = readableParagraphText(currentElement);
            if (!headingReadable) continue;
            if (currentSubsection !== "") {
              subsectionElements.set(currentSubsection, {
                text: currentText.trim(),
                element: currentHeadingElement || currentElement,
                section: sectionIndex + 1,
              });
              currentText = "";
            }
            currentSubsection = headingReadable;
            currentHeadingElement = currentElement;
          } else if (currentElement.tagName === "P" || currentElement.tagName === "LI") {
            const readable = readableParagraphText(currentElement);
            if (readable) {
              currentText = currentText ? `${currentText} ${readable}` : readable;
            }
          }

          if (currentElement.tagName === "H3" || currentElement.tagName === "P" || currentElement.tagName === "LI") {
            // The id comes from the text, so it is the same on every visit.
            uniqueClass = generateStableId(currentElement.textContent);
            existingClasses = (currentElement.getAttribute("class") || "").trim();
            if (!existingClasses.split(/\s+/).includes(uniqueClass)) {
              currentElement.setAttribute("class", existingClasses ? `${existingClasses} ${uniqueClass}` : uniqueClass);
            }
          }
        }

        if (currentSubsection !== "") {
          subsectionElements.set(currentSubsection, {
            text: currentText.trim(),
            element: currentHeadingElement || currentElement,
            section: sectionIndex + 1,
          });
        }

        // Callouts are indexed under their titles, next to the subsections.
        // Quiz solution disclosures (.quiz-reveal / .callout-quiz-answer) are always excluded.
        const callouts = section.querySelectorAll('details[class*="callout-"], div.callout, div.fallacy-pitfall');
        callouts.forEach((callout) => {
          if (
            callout.closest?.('nav, aside:not(.column-margin), header, footer, #socratiq-reader, #widget-chat-container, #collaborative-widget-host, .chapter-concept-map, [data-socratiq-ignore], [data-sq-ui], .quiz-reveal, .callout-quiz-answer, [hidden], [inert], [aria-hidden="true"]') ||
            callout.classList?.contains('callout-exercise') ||
            callout.classList?.contains('callout-quiz-question') ||
            callout.classList?.contains('callout-quiz-answer') ||
            callout.classList?.contains('quiz-reveal') ||
            callout.classList?.contains('custom-quiz-callout')
          ) {
            return;
          }
          const titleNode = callout.querySelector('summary, .callout-title-container, .callout-header');
          const rawKey = (titleNode ? extractReadableBookText(titleNode) : '').trim();
          const calloutText = (
            extractReadableBookText(callout, { includeClosedDetails: true }) ||
            extractReadableBookText(callout) ||
            ''
          ).trim();
          if (rawKey && calloutText) {
            let calloutKey = rawKey;
            if (subsectionElements.has(calloutKey) || window.subsections?.[calloutKey]) {
              calloutKey = `${rawKey} (Section ${sectionIndex + 1})`;
              let suffix = 2;
              while (subsectionElements.has(calloutKey) || window.subsections?.[calloutKey]) {
                calloutKey = `${rawKey} (Section ${sectionIndex + 1} #${suffix})`;
                suffix += 1;
              }
            }
            subsectionElements.set(calloutKey, {
              text: calloutText,
              element: callout,
              section: sectionIndex + 1,
            });
          }
        });

        window.subsections = { ...window.subsections, ...Object.fromEntries(subsectionElements) };
      });
    };

    const extractKeywords = () => {
      const keywords = {};
      const contentRoot = document.querySelector('main#quarto-document-content, main, article') || document.body;
      const keywordElements = Array.from(contentRoot ? contentRoot.querySelectorAll("strong") : []);
      keywordElements.forEach((element) => {
        if (element.closest?.(IGNORED_CONTEXT_SELECTOR)) {
          return;
        }
        if (
          element.closest?.('details:not([open])') &&
          !element.closest?.('summary') &&
          !element.closest?.('details[class*="callout-"]:not(.callout-quiz-answer):not(.callout-quiz-question)')
        ) {
          return;
        }
        const rawKeyword = (
          element.closest?.('summary') ||
          element.closest?.('details[class*="callout-"]:not(.callout-quiz-answer):not(.callout-quiz-question)')
        )
          ? extractReadableBookText(element, { includeClosedDetails: true })
          : readableParagraphText(element);
        const keyword = rawKeyword.trim().replace(/[.,!?;:]$/g, '');
        if (!keyword) return;

        let identifier = element.getAttribute("data-identifier");
        if (!identifier) {
          identifier = generateStableId(element.textContent);
          element.setAttribute("data-identifier", identifier);
        }

        const calloutDetails = element.closest?.('details[class*="callout-"]:not(.callout-quiz-answer):not(.callout-quiz-question)');
        const summaryDetails = element.closest?.('summary')?.closest?.('details');
        const detailsElement = calloutDetails || summaryDetails || null;
        let textContent = "";
        if (detailsElement && !detailsElement.matches('.quiz-reveal, .callout-quiz-answer, .callout-quiz-question')) {
          textContent =
            extractReadableBookText(detailsElement, { includeClosedDetails: true }) ||
            extractReadableBookText(detailsElement);
        } else {
          const container =
            element.closest?.('p, li, dd, blockquote, div[id^="fn"], .callout') ||
            element.parentElement ||
            element.parentNode;
          textContent = container ? readableParagraphText(container) : "";
        }
        if (!textContent) {
          textContent = keyword;
        }
        keywords[keyword] = { text: textContent, identifier };
      });

      window.keywords = keywords;
    };

    const main = () => {
      extractSubsections();
      extractKeywords();
    };

    main();

}
