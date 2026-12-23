// The graph can reuse these snippets in a later AI quiz. Treat the cache
// as a collection of public book excerpts, never as a snapshot of the UI.
import { getCurrentPageUrl, readableParagraphText, extractReadableBookText } from "../../utils/textExtractor.js";
import { getDBInstance } from "./indexDb.js";
import { resolveChapterTaxonomy } from "../../../../src_shared/taxonomy-map.js";

// Older extractions included learner controls, hidden answers and URL
// parameters. Keep page identity for quiz progress, but do not expose stale
// headings or snippets to the graph. Revisiting rebuilds the cached record.
const excerptVersion = 2;
function safeChapter(entry) {
  const url = normalizeUrl(entry.url);
  const fresh = entry.excerptVersion === excerptVersion && Array.isArray(entry.tocData);
  return {...entry, url, originalUrl: url, content: '', tocData: fresh ? entry.tocData : []};
}

// Two extractions at once would do the same work twice.
let tocExtractionInProgress = false;
let lastTOCExtractionTime = 0;

/**
 * Collect the page headings with a short text snippet each. Retries while the page has
 * no headings. Returns window.pageTOC, or an empty list, if another extraction is
 * running or started less than a second ago. Options: contentSelector,
 * headingSelector, waitTime (ms) and maxRetries.
 */
export async function extractPageTOC(options = {}) {
  const now = Date.now();
  if (tocExtractionInProgress || (now - lastTOCExtractionTime < 1000)) {
    return window.pageTOC || [];
  }
  
  tocExtractionInProgress = true;
  lastTOCExtractionTime = now;
  
  try {
    const defaultOptions = {
      contentSelector: document.querySelector('main#quarto-document-content') ? 'main#quarto-document-content' : 'body',
      headingSelector: 'h1, h2, h3, h4, h5, h6',
      hasInnerContainers: true,
      waitTime: 100,
      maxRetries: 3
    };

    const config = { ...defaultOptions, ...options };

    // Takes up to about 300 characters from the text that follows a heading.
    const extractContentSnippet = (heading) => {
      try {
        let nextElement = heading.nextElementSibling;
        let contentText = '';
        let sentencesFound = 0;
        const maxSentences = 2;
        
        while (nextElement && sentencesFound < maxSentences) {
          // The next heading starts another section.
          if (nextElement.tagName && nextElement.tagName.match(/^H[1-6]$/)) {
            break;
          }
          
          if (nextElement.tagName === 'P' || 
              nextElement.tagName === 'DIV' || 
              nextElement.tagName === 'SECTION' ||
              nextElement.tagName === 'ARTICLE') {
            
            // Quarto commonly follows a chapter title with slide links and
            // a margin illustration before the introductory section. Prefer
            // its paragraphs to navigation labels and interactive controls.
            const paragraphs = nextElement.querySelectorAll(':scope > p');
            const elementText = nextElement.matches('.chapter-slides, .column-margin, [data-mlsys-explore]')
              ? ''
              : nextElement.tagName === 'SECTION' && paragraphs.length
                ? Array.from(paragraphs).slice(0, 4).map(readableParagraphText).join(' ')
                : readableParagraphText(nextElement);
            if (elementText) {
              // Rough sentence split. Abbreviations and decimals also split.
              const sentences = elementText.split(/[.!?]+/).filter(s => s.trim().length > 0);
              
              for (const sentence of sentences) {
                if (sentencesFound >= maxSentences) break;
                
                const cleanSentence = sentence.trim();
                if (cleanSentence.length > 10) {
                  if (contentText) contentText += ' ';
                  contentText += cleanSentence;
                  sentencesFound++;
                  
                  // The split removed the punctuation.
                  if (!cleanSentence.match(/[.!?]$/)) {
                    contentText += '.';
                  }
                }
              }
            }
          }
          
          nextElement = nextElement.nextElementSibling;
        }
        
        contentText = contentText.trim();
        
        if (contentText.length > 300) {
          contentText = contentText.substring(0, 300).trim();
          const lastPeriod = contentText.lastIndexOf('.');
          if (lastPeriod > 200) {
            contentText = contentText.substring(0, lastPeriod + 1);
          }
        }
        
        return contentText;
      } catch (error) {
        console.warn('Error extracting content snippet:', error);
        return '';
      }
    };

    const extractHeadings = () => {
      const tocData = [];
      
      const contentElement = config.contentSelector === 'body' 
        ? document.body 
        : document.querySelector(config.contentSelector);
      
      if (!contentElement) {
        console.warn('Content element not found:', config.contentSelector);
        return tocData;
      }

      const headings = contentElement.querySelectorAll(config.headingSelector);
      
      headings.forEach((heading, index) => {
        // Skip hidden headings and those in navigation or the widget itself.
        if (heading.offsetParent === null) return;
        if (heading.id === 'toc-title' || heading.closest('nav#TOC, #TOC, #quarto-margin-sidebar, .sidebar, #socratiq-reader, #widget-chat-container')) return;
        
        // Quarto puts the chapter title inside a header (normally chrome).
        // Keep that title but never serialize raw markup or link attributes.
        const text = heading.matches('#title-block-header > h1')
          ? extractReadableBookText(heading) : readableParagraphText(heading);
        
        if (!text) return;
        
        // A heading without an id gets one, on the page too.
        let id = heading.id;
        if (!id) {
          id = `heading-${index}-${text.toLowerCase()
            .replace(/[^a-z0-9\s-]/g, '')
            .replace(/\s+/g, '-')
            .substring(0, 50)}`;
          heading.id = id;
        }
        
        const rect = heading.getBoundingClientRect();
        const position = rect.top + window.scrollY;
        
        const level = parseInt(heading.tagName.substring(1));
        
        const content = extractContentSnippet(heading);
        
        tocData.push({
          id: id,
          text: text,
          level: level,
          position: position,
          index: index,
          content: content
        });
      });
      
      return tocData;
    };

    let tocData = [];
    let attempts = 0;
    
    while (attempts < config.maxRetries && tocData.length === 0) {
      tocData = extractHeadings();
      
      if (tocData.length === 0 && attempts < config.maxRetries - 1) {
        await new Promise(resolve => setTimeout(resolve, config.waitTime * (attempts + 1)));
        attempts++;
      } else {
        break;
      }
    }

    return tocData;

  } catch (error) {
    console.error('Error extracting TOC:', error);
    return [];
  } finally {
    tocExtractionInProgress = false;
  }
}

// Extracts the headings with longer waits, for pages that load slowly, and saves them
// to chapterMap if the stored copy is missing or old. Despite the name, it logs nothing.
export async function extractTOCWithDebug(options = {}) {
  const debugOptions = {
    ...options,
    waitTime: 200,
    maxRetries: 5,
  };
  
  const result = await extractPageTOC(debugOptions);
  const url = getCurrentPageUrl();
  if (result.length && await shouldExtractTOC(url)) {
    await saveTOCToChapterMap(result, url, document.title);
  }
  return result;
}

// Page identity: the URL without query or fragment. Returns "" for an invalid URL.
export function normalizeUrl(url) {
  try {
    const urlObj = new URL(url);
    return `${urlObj.protocol}//${urlObj.host}${urlObj.pathname}`;
  } catch (error) {
    console.warn('Error normalizing URL:', error);
    return '';
  }
}

// Stores the page headings in chapterMap, replacing the earlier record of the page.
// Returns false if nothing was stored.
export async function saveTOCToChapterMap(tocData, url, title) {
  try {
    const normalizedUrl = normalizeUrl(url);
    if (!normalizedUrl || !tocData?.length) return false;
    const db = await getDBInstance();
    if (!db?.db?.objectStoreNames.contains('chapterMap')) return false;
    const tax = resolveChapterTaxonomy(normalizedUrl);
    await db.put('chapterMap', {
      url: normalizedUrl,
      originalUrl: normalizedUrl,
      excerptVersion,
      title: title || document.title || 'Untitled',
      tocData,
      lastUpdated: new Date().toISOString(),
      headingCount: tocData.length,
      pageType: normalizedUrl.includes('socratiq.html') ? 'socratiq' : 'external',
      domain: tax ? `${tax.primaryGroup} · ${tax.subjects.slice(0, 3).join(', ')}` : new URL(normalizedUrl).hostname,
      taxonomyGroup: tax ? tax.primaryGroup : null,
      taxonomySubjects: tax ? tax.subjects : []
    });
    return true;
  } catch (error) {
    console.error('Error saving chapter headings:', error);
    return false;
  }
}

// Returns the page's record, or null if there is none or the database fails.
export async function getTOCFromChapterMap(url) {
  try {
    const db = await getDBInstance();
    if (!db) {
      console.error('Database not available for retrieving TOC');
      return null;
    }

    if (!db.db.objectStoreNames.contains('chapterMap')) {
      console.error('chapterMap store does not exist in database for retrieval');
      return null;
    }

    const entry = await db.get('chapterMap', normalizeUrl(url));
    return entry ? safeChapter(entry) : null;
  } catch (error) {
    console.error('Error retrieving TOC from chapterMap:', error);
    return null;
  }
}

// Returns all visited pages, or an empty list if the database fails.
export async function getAllChapterMapEntries() {
  try {
    const db = await getDBInstance();
    if (!db) {
      console.error('Database not available for retrieving chapter map');
      return [];
    }

    if (!db.db.objectStoreNames.contains('chapterMap')) {
      console.error('chapterMap store does not exist in database for getAll');
      return [];
    }

    const entries = await db.getAll('chapterMap');
    return (entries || []).map(safeChapter);
  } catch (error) {
    console.error('Error retrieving all chapter map entries:', error);
    return [];
  }
}

// True if the page has no stored headings, or if they are older than maxAgeHours.
export async function shouldExtractTOC(url, maxAgeHours = 24) {
  try {
    const normalizedUrl = normalizeUrl(url);
    const existingEntry = await getTOCFromChapterMap(normalizedUrl);
    
    if (!existingEntry?.tocData.length) {
      return true;
    }
    
    const lastUpdated = new Date(existingEntry.lastUpdated);
    const now = new Date();
    const ageHours = (now - lastUpdated) / (1000 * 60 * 60);
    
    if (!Number.isFinite(ageHours) || ageHours < 0 || ageHours > maxAgeHours) {
      return true;
    }
    
    return false;
  } catch (error) {
    console.error('Error checking TOC age:', error);
    return true;
  }
}
