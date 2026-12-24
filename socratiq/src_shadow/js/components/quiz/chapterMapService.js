// Chapter list and quiz progress for the statistics dialog. Chapters come from
// chapterMap, the pages this reader has visited, so any book can be used.

import { getAllChapterMapEntries, normalizeUrl } from '../../libs/utils/tocExtractor.js';
import { getDBInstance } from '../../libs/utils/indexDb.js';
import { formatChapterTaxonomyPrompt, resolveChapterTaxonomy } from '../../../../src_shared/taxonomy-map.js';

// Finds the page that a quiz score belongs to, or null if that is not certain.
function matchQuizToPage(score, chapterMapEntries) {
    if (!score || !Array.isArray(chapterMapEntries)) return null;
    const pageUrl = score.pageUrl || score.originalUrl || score.normalizedUrl || score.url;
    if (score.quizId && !pageUrl) return null;
    if (Array.isArray(score.sourcePageUrls) && score.sourcePageUrls.some(url =>
        normalizeUrlForCumulativeQuiz(url) !== normalizeUrlForCumulativeQuiz(pageUrl))) return null;
    if (pageUrl) {
        const canonical = normalizeUrlForCumulativeQuiz(pageUrl);
        return chapterMapEntries.find(page => normalizeUrlForCumulativeQuiz(page.url) === canonical) || null;
    }
    // Older records have only a title. Assign them only when the complete title
    // or section heading identifies one page across all visited volumes.
    const title = normalizeQuizTitle(score.title || score.displayTitle || score.quizTitle);
    if (!title) return null;
    const exact = chapterMapEntries.filter(page => {
        const headings = page.tocData || page.toc || [];
        return normalizeQuizTitle(page.title) === title || (Array.isArray(headings) &&
            headings.some(heading => normalizeQuizTitle(heading.text || heading.title) === title));
    });
    if (exact.length) return exact.length === 1 ? exact[0] : null;

    // Retain matching numbered section titles to their chapter only when both
    // the chapter number and meaningful title words agree, with no ambiguity.
    const words = title.replace(/\d+/g, '').split(/\s+/).filter(word => word.length > 2);
    const chapterNumber = title.match(/^(\d+)\./)?.[1];
    const matches = chapterMapEntries.filter(page => {
        const pageTitle = normalizeQuizTitle(page.title);
        const pageNumber = pageTitle.match(/^(\d+)(?:\.|\s)/)?.[1];
        return chapterNumber && pageNumber === chapterNumber && words.length > 0 &&
            words.every(word => pageTitle.split(/\s+/).includes(word));
    });
    return matches.length === 1 ? matches[0] : null;
}

function normalizeQuizTitle(title) {
    return typeof title === 'string' ? title.toLowerCase()
        .replace(/^cumulative quiz\s*-\s*/i, '').replace(/[^\w.\s]/g, '')
        .replace(/\s+/g, ' ').trim() : '';
}

// Progress of one page. Uses the quiz history stored for the page if it has any, and
// otherwise the scores that matchQuizToPage assigns to it.
function calculatePageProgress(page, quizScores, pageCompletions = [], cumulativeQuizScores = [], chapterMapEntries = []) {
    const pageUrl = page?.url || '';
    const enhancedRecord = cumulativeQuizScores.find(record =>
        normalizeUrlForCumulativeQuiz(record.normalizedUrl || record.originalUrl) === normalizeUrlForCumulativeQuiz(pageUrl));
    const pageCompletion = pageCompletions.find(record =>
        normalizeUrlForCumulativeQuiz(record.pageUrl) === normalizeUrlForCumulativeQuiz(pageUrl));
    const history = Array.isArray(enhancedRecord?.quizHistory) ? enhancedRecord.quizHistory : [];
    const sectionHistory = history.filter(quiz => quiz.quizType === 'section');
    const relatedQuizzes = quizScores.filter(score => {
        const matchingPage = matchQuizToPage(score, chapterMapEntries);
        return matchingPage?.url === pageUrl && !score.isCumulative && score.quizType !== 'cumulative';
    });
    const results = sectionHistory.length ? sectionHistory : relatedQuizzes;
    const passedQuizzes = sectionHistory.length
        ? sectionHistory.filter(quiz => quiz.score?.passed).length
        : relatedQuizzes.filter(score => Number.parseFloat(score.percentageScore) >= 60).length;
    const completedByCumulativeQuiz = Boolean(enhancedRecord?.completedByCumulativeQuiz || pageCompletion?.completedByCumulativeQuiz);
    const cumulativeResult = [...history].reverse().find(quiz =>
        quiz.quizType === 'cumulative' && (!completedByCumulativeQuiz || quiz.score?.passed));
    const legacyCompletion = pageCompletion?.completedByCumulativeQuiz ? pageCompletion : null;
    const cumulativeScoreRecord = cumulativeResult ? cumulativeResult.score : legacyCompletion?.score;
    let cumulativeScore = null;
    if (Number.isFinite(cumulativeScoreRecord?.percentage)) {
        cumulativeScore = cumulativeScoreRecord.percentage;
    } else if (Number.isFinite(cumulativeScoreRecord?.correct) &&
        Number.isFinite(cumulativeScoreRecord?.total) && cumulativeScoreRecord.total > 0) {
        cumulativeScore = (cumulativeScoreRecord.correct / cumulativeScoreRecord.total) * 100;
    }
    return {
        pageUrl,
        pageTitle: page?.title || '',
        passedQuizzes,
        totalAttempted: results.length,
        // Section results do not establish how many quizzes a chapter contains.
        totalQuizzes: null,
        completionPercentage: completedByCumulativeQuiz ? 100 : null,
        completionBasis: completedByCumulativeQuiz ? 'cumulative-quiz' : null,
        passRate: results.length ? (passedQuizzes / results.length) * 100 : null,
        lastUpdated: page?.lastUpdated,
        completedByCumulativeQuiz,
        cumulativeQuizTitle: cumulativeResult ? cumulativeResult.quizTitle ?? null : legacyCompletion?.cumulativeQuizTitle ?? null,
        cumulativeScore,
        hasSectionQuizzes: results.length > 0,
        hasCumulativeQuiz: completedByCumulativeQuiz || history.some(quiz => quiz.quizType === 'cumulative'),
    };
}

// Same rule as the function of this name in quiz-storage.js. Keep them the same, or
// stored quizzes no longer match their pages.
function normalizeUrlForCumulativeQuiz(url) {
    try {
        const urlObj = new URL(url);
        return `${urlObj.protocol}//${urlObj.host}${urlObj.pathname}`.replace(/\/$/, '');
    } catch (error) {
        console.warn('Error normalizing URL for cumulative quiz:', error);
        return url;
    }
}

// Returns the visited chapters in the form the statistics dialog uses.
async function getChaptersFromChapterMap() {
    try {
        const chapterMapEntries = await getAllChapterMapEntries();
        
        if (!chapterMapEntries || chapterMapEntries.length === 0) {
            console.warn('No chapterMap entries found');
            return [];
        }

        // Published HTML can use the book title on every chapter. Filter
        // structural paths only, so an Introduction chapter remains eligible.
        const sortedPages = chapterMapEntries.flatMap(page => {
            if (!page.url) return [];
            const path = new URL(page.url).pathname;
            if (/\/(frontmatter|backmatter|parts)(?:\/|$)/i.test(path) ||
                /\/(?:vol\d+|index\.html?|(?:toc|table-of-contents|preface|studysheets)(?:\.html?)?)\/?$/i.test(path) || path === '/') return [];
            const volume = path.match(/\/vol([1-9]\d{0,2})(?:\/|$)/i)?.[1];
            const heading = page.tocData?.find(item => item.level === 1)?.text?.trim();
            const slug = path.split('/').filter(Boolean).pop()?.replace(/\.html?$/i, '').replace(/[_-]+/g, ' ');
            const name = heading || (/^\d+ /.test(slug) ? slug : page.title) || slug || 'Untitled';
            return [{...page, title: volume ? 'Vol. ' + volume + ' · ' + name : name}];
        }).sort((a, b) => a.title.localeCompare(b.title, 'en', {numeric: true}));

        const chapters = sortedPages.map((page, index) => {
            const taxonomy = resolveChapterTaxonomy(page.url);
            return {
                chapter: index + 1, // Position in the list, not the book's chapter number.
                title: page.title,
                url: page.url,
                originalPage: page,
                taxonomyGroup: taxonomy ? taxonomy.primaryGroup : (page.taxonomyGroup || null),
                taxonomySubjects: taxonomy ? taxonomy.subjects : (page.taxonomySubjects || []),
                taxonomyPrompt: formatChapterTaxonomyPrompt(page.url),
                quizzesTaken: 0, // Filled in by getDashboardChapterData.
                totalQuizzes: null, // Not known.
                passedQuizzes: 0
            };
        });

        return chapters;

    } catch (error) {
        console.error('Error getting chapters from chapterMap:', error);
        return [];
    }
}

// Legacy quizzes may identify a section only by title. Match those titles
// locally even while old excerpts are quarantined from the knowledge graph.
// Only the aggregate score leaves this module, never the matching headings.
async function pagesForScoring(db) {
    const pages = await db.getAll('chapterMap');
    return pages.map(({url, title, lastUpdated, tocData, toc}) => {
        const headings = tocData ?? toc;
        return {
            url: normalizeUrl(url), title, lastUpdated,
            tocData: Array.isArray(headings)
                ? headings.map(heading => ({text: heading?.text || heading?.title}))
                : [],
        };
    });
}

// Returns a Map from page URL to the progress of that page.
export async function getChapterProgressFromChapterMap() {
    try {
        const dbManager = await getDBInstance();
        if (!dbManager) {
            throw new Error('Database not available');
        }

        const [quizScores, chapterMapEntries, pageCompletions, cumulativeQuizScores] = await Promise.all([
            dbManager.getAll('quizHighScores'),
            pagesForScoring(dbManager),
            dbManager.getAll('pageCompletions').catch(() => []), // An old database may lack these stores.
            dbManager.getAll('cumulativeQuizScores').catch(() => [])
        ]);

        const chapterProgress = new Map();

        chapterMapEntries.forEach(page => {
            const progress = calculatePageProgress(page, quizScores, pageCompletions, cumulativeQuizScores, chapterMapEntries);
            
            chapterProgress.set(page.url, {
                passedQuizzes: progress.passedQuizzes,
                totalAttempted: progress.totalAttempted,
                completionPercentage: progress.completionPercentage,
                completionBasis: progress.completionBasis,
                totalQuizzes: progress.totalQuizzes,
                passRate: progress.passRate,
                hasSectionQuizzes: progress.hasSectionQuizzes,
                hasCumulativeQuiz: progress.hasCumulativeQuiz,
                pageTitle: progress.pageTitle,
                pageUrl: progress.pageUrl,
                completedByCumulativeQuiz: progress.completedByCumulativeQuiz,
                cumulativeQuizTitle: progress.cumulativeQuizTitle,
                cumulativeScore: progress.cumulativeScore
            });
        });

        return chapterProgress;

    } catch (error) {
        console.error('Error getting chapter progress from chapterMap:', error);
        return new Map();
    }
}

// Uses the chapterMap progress, or the title-based progress if there is none. The map
// keys are page URLs in the first case and chapter numbers in the second.
export async function getChapterProgress() {
    try {
        const chapterMapProgress = await getChapterProgressFromChapterMap();
        
        if (chapterMapProgress.size > 0) {
            return chapterMapProgress;
        }

        console.warn('chapterMap is empty, falling back to old chapter system');
        return await getChapterProgressLegacy();

    } catch (error) {
        console.error('Error in getChapterProgress:', error);
        return await getChapterProgressLegacy();
    }
}

// Groups scores by the chapter number at the start of the quiz title.
async function getChapterProgressLegacy() {
    try {
        const dbManager = await getDBInstance();
        const scores = await dbManager.getAll('quizHighScores');
        const chapterProgress = new Map();
        
        scores.forEach(score => {
            // For example, "11.4 System Benchmarking" belongs to chapter 11.
            const chapterMatch = score.quizTitle.match(/^(\d+)\./);
            if (chapterMatch) {
                const chapter = parseInt(chapterMatch[1]);
                const passed = parseFloat(score.percentageScore) >= 60;
                
                if (!chapterProgress.has(chapter)) {
                    chapterProgress.set(chapter, {
                        passedQuizzes: 0,
                        totalAttempted: 0
                    });
                }
                
                const progress = chapterProgress.get(chapter);
                progress.totalAttempted++;
                if (passed) progress.passedQuizzes++;
            }
        });
        
        return chapterProgress;
    } catch (error) {
        console.error('Error in legacy chapter progress:', error);
        return new Map();
    }
}

// The chapter list with progress added.
export async function getDashboardChapterData() {
    try {
        const [chapters, progress] = await Promise.all([
            getChaptersFromChapterMap(),
            getChapterProgressFromChapterMap()
        ]);

        const dashboardData = chapters.map(chapter => {
            const pageProgress = progress.get(chapter.url);
            
            return {
                ...chapter,
                quizzesTaken: pageProgress?.totalAttempted || 0,
                passedQuizzes: pageProgress?.passedQuizzes || 0,
                totalQuizzes: pageProgress?.totalQuizzes ?? null,
                completionPercentage: pageProgress?.completionPercentage ?? null,
                completedByCumulativeQuiz: Boolean(pageProgress?.completedByCumulativeQuiz)
            };
        });

        return dashboardData;

    } catch (error) {
        console.error('Error getting dashboard chapter data:', error);
        return [];
    }
}
