// Builds the chapter list with quiz progress and caches it in localStorage under
// chapter_progress_data, where the progress chart in showQuizStats.js looks for it.
import {getChapterProgress} from './quiz-storage.js'
import {STORAGE_KEY_CHAPTERS} from '../../../configs/env_configs.js'

// Uses the stored chapter map if it has entries, and the Quarto sidebar otherwise.
// Returns an empty array if neither is available. Shows a full-page spinner meanwhile.
export async function parseNavigation(navElement = document.querySelector('#quarto-sidebar')) {
  const loadingDiv = document.createElement('div');
  loadingDiv.className = 'loading-overlay';
  loadingDiv.innerHTML = `
      <div class="fixed inset-0 bg-white bg-opacity-75 flex items-center justify-center z-50">
          <div class="animate-spin rounded-full h-8 w-8 border-b-2 border-blue-500"></div>
      </div>
  `;
  document.body.appendChild(loadingDiv);

  try {
      try {
          const { getDashboardChapterData } = await import('./chapterMapService.js');
          const chapterMapData = await getDashboardChapterData();
          
          if (chapterMapData && chapterMapData.length > 0) {
              
              const chapters = chapterMapData.map((page, index) => ({
                  chapter: index + 1,
                  title: page.title,
                  quizzesTaken: page.quizzesTaken || 0,
                  totalQuizzes: page.totalQuizzes ?? null,
                  passedQuizzes: page.passedQuizzes || 0
              }));
              
              try {
                  localStorage.setItem(STORAGE_KEY_CHAPTERS, JSON.stringify(chapters));
              } catch (error) {
                  console.error('Error saving chapterMap data to localStorage:', error);
              }
              
              return chapters;
          }
      } catch (error) {
          console.warn('ChapterMap system not available, falling back to DOM parsing:', error);
      }

      const chapterProgress = await getChapterProgress();
      
      const navHTML = typeof navElement === 'string' ? navElement : (navElement?.outerHTML || '');
      if (!navHTML) {
          console.error('No navigation content found');
          return [];
      }

      const parser = new DOMParser();
      const doc = parser.parseFromString(navHTML, 'text/html');
      const chapterElements = doc.querySelectorAll('span.chapter-number');
      const chapters = [];

      chapterElements.forEach(element => {
          const chapterNum = parseInt(element.textContent);
          const titleSpan = element.closest('.sidebar-item-text')?.querySelector('span.chapter-title');
          
          if (titleSpan && !isNaN(chapterNum)) {
              const title = titleSpan.textContent.trim();
              const progress = chapterProgress.get(chapterNum) || { passedQuizzes: 0, totalAttempted: 0 };
              
              chapters[chapterNum-1] = {
                  chapter: chapterNum,
                  title: title,
                  quizzesTaken: progress.totalAttempted,
                  totalQuizzes: null, // The sidebar does not say how many quizzes a chapter has.
                  passedQuizzes: progress.passedQuizzes
              };
          }
      });

      const filteredChapters = chapters.filter(Boolean);
      
      try {
          localStorage.setItem(STORAGE_KEY_CHAPTERS, JSON.stringify(filteredChapters));
      } catch (error) {
          console.error('Error saving chapter data:', error);
      }

      return filteredChapters;
  } finally {
      loadingDiv.remove();
  }
}
