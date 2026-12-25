// Indexes the page sections for Add Context, @ mentions and quizzes. Fills
// window.sectionData and does not change the page.

import { extractReadableBookText, readableParagraphText } from '../../utils/textExtractor.js';

export function indexPageSections() {
  const contentRoot = document.querySelector('main, article') || document.body;
  const quartoSections = contentRoot.querySelectorAll('section.level2');
  const sections = quartoSections.length ? quartoSections : contentRoot.querySelectorAll('section');
  const entries = [];
  for (const section of sections) {
    const heading = section.querySelector('h2.anchored, h2');
    const headingText = heading ? readableParagraphText(heading).trim() : '';
    if (!headingText || headingText.includes('Resources')) continue;
    const dataNumber = heading.getAttribute('data-number') || '';
    const title = dataNumber && !headingText.startsWith(dataNumber + ' ') ? `${dataNumber} ${headingText}` : headingText;
    const sectionId = section.id || heading.id || `section-${entries.length + 1}`;
    const sectionText = extractReadableBookText(section);
    entries.push({ section, sectionId, title, sectionText, dataNumber });
  }
  window.sectionData = Object.fromEntries(entries.map(entry => [entry.sectionId, { title: entry.title, content: entry.sectionText }]));
  return entries;
}
