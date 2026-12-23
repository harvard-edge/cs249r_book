// Reads the chapter number from the page and holds the section summary store.
// Used by injectQuizBtn.js to record each section as the quiz buttons are added.
import { ChapterSummaryStorage } from './chapterSummaries.js'

export class ChapterDataCollector {
    constructor() {
        this.storage = new ChapterSummaryStorage();
    }

    getChapterNumber() {
        const h1ChapterNumber = document.querySelector('h1 .chapter-number');
        return h1ChapterNumber ? h1ChapterNumber.textContent.trim() : null;
    }

}
