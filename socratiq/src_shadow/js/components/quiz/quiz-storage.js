// Saves graded quizzes in IndexedDB and reads them back for stats, reports and
// chapter progress. A submission is written in one transaction, or not at all.

import { validQuiz } from './validation.js';
import { showPopover } from "../../libs/utils/utils.js";
import { getDBInstance } from "../../libs/utils/indexDb.js";

// Page identity for quiz records: no query, fragment or trailing slash.
function normalizeUrlForCumulativeQuiz(url) {
    const urlObj = new URL(url, window.location.href);
    return `${urlObj.origin}${urlObj.pathname}`.replace(/\/$/, '');
}

// Keep the installed stores and their key paths. Old title-only rows remain
// available to aggregate reports, but cannot be assigned to a page by guessing.
export function getQuizIdentity(quizTitle, pageUrl = window.location.href) {
    return `quiz:${JSON.stringify([pageUrl ? normalizeUrlForCumulativeQuiz(pageUrl) : null, quizTitle])}`;
}

function quizMetadata(quizTitle, pageUrl, sourcePageUrls = []) {
    const normalizedUrl = pageUrl ? normalizeUrlForCumulativeQuiz(pageUrl) : null;
    return {
        quizId: getQuizIdentity(quizTitle, normalizedUrl),
        pageUrl: normalizedUrl,
        sourcePageUrls: [...new Set(sourcePageUrls.map(normalizeUrlForCumulativeQuiz))]
    };
}

function displayHighScore(record) {
    return record && {
        ...record,
        quizId: record.quizId || record.quizTitle,
        quizTitle: record.title || record.quizTitle
    };
}

// Counts consecutive perfect scores for the badge, not days.
async function updateQuizStreak(score) {
    const isPerfectScore = score.correct === score.total;
    const currentStreak = parseInt(localStorage.getItem('quizStreak') || '0');
    
    if (isPerfectScore) {
        localStorage.setItem('quizStreak', currentStreak + 1);
    } else {
        localStorage.setItem('quizStreak', '0');
    }
}

function incrementQuizCounter() {
    const currentCount = parseInt(localStorage.getItem('totalQuizzes') || '0');
    localStorage.setItem('totalQuizzes', currentCount + 1);
}

async function initDB() {
    try {
        const dbManager = await getDBInstance();
        if (!dbManager || !dbManager.db) {
            throw new Error('Database not properly initialized');
        }
        return dbManager;
    } catch (error) {
        console.error('Error initializing database:', error);
        throw error;
    }
}

// The read and update share a write transaction so other tabs cannot overwrite
// an attempt or a better score using a stale snapshot.
function updateQuizRecord(dbManager, storeName, key, update, sharedTransaction = null) {
    return new Promise((resolve, reject) => {
        const transaction = sharedTransaction || dbManager.db.transaction(storeName, 'readwrite');
        const store = transaction.objectStore(storeName);
        const request = store.get(key);
        request.onsuccess = () => {
            try {
                const record = update(request.result);
                if (record) {
                    const write = store.put(record);
                    if (sharedTransaction) {
                        write.onsuccess = () => resolve();
                        write.onerror = () => reject(write.error);
                    }
                } else if (sharedTransaction) resolve();
            } catch (error) {
                transaction.abort();
                reject(error);
            }
        };
        request.onerror = () => reject(request.error);
        if (!sharedTransaction) {
            transaction.oncomplete = () => resolve();
            transaction.onerror = () => reject(transaction.error || request.error);
            transaction.onabort = () => reject(transaction.error || new Error('Quiz storage update aborted'));
        }
    });
}

function quizRequest(request) {
    return new Promise((resolve, reject) => {
        request.onsuccess = () => resolve(request.result);
        request.onerror = () => reject(request.error);
    });
}

// Writes every record that applies to this submission in one transaction. Rejects, with nothing saved, if any
// write fails.
async function persistQuizSubmission(incorrectQuestions, score, title, quizType, pageUrl, sourcePageUrls, quizData, answers) {
    const manager = await initDB();
    const transaction = manager.db.transaction([
        'quizHighScores', 'quizHistory', 'quizStats', 'quizAttempts',
        'ongoingIncorrectQuestions', 'cumulativeQuizScores', 'pageCompletions', 'chapterMap'
    ], 'readwrite');
    const committed = new Promise((resolve, reject) => {
        transaction.oncomplete = () => resolve();
        transaction.onerror = () => reject(transaction.error || new Error('Quiz submission failed'));
        transaction.onabort = () => reject(transaction.error || new Error('Quiz submission aborted'));
    });
    const storage = { manager, transaction };
    try {
        await Promise.all([
            saveQuizResult(incorrectQuestions, score, title, quizType, pageUrl, sourcePageUrls, storage),
            updateQuizAttempts(storage),
            saveQuizHistory(title, quizData, answers, score, pageUrl, sourcePageUrls, storage)
        ]);
        await committed;
    } catch (error) {
        try { transaction.abort(); } catch { /* It may already have aborted. */ }
        await committed.catch(() => {});
        throw error;
    }
}

async function getHighScore(quizTitle, pageUrl = window.location.href) {
    try {
        const dbManager = await initDB();
        return displayHighScore(await dbManager.getByKey('quizHighScores', getQuizIdentity(quizTitle, pageUrl)));
    } catch (error) {
        console.error('Error getting high score:', error);
        throw error;
    }
}

// Keeps the stored score unless the new one is a higher percentage.
async function updateHighScore(quizTitle, newScore, metadata, storage = null) {
    if (!quizTitle) {
        throw new Error('Quiz title is required for updating high score');
    }

    try {
        const dbManager = storage?.manager || await initDB();
        await updateQuizRecord(dbManager, 'quizHighScores', metadata.quizId, existing => {
            if (existing && existing.score.correct / existing.score.total >= newScore.correct / newScore.total) return null;
            return {
                ...metadata,
                quizTitle: metadata.quizId,
                title: quizTitle,
                score: newScore,
                percentageScore: (newScore.correct / newScore.total * 100).toFixed(2),
                achievedAt: new Date().toISOString()
            };
        }, storage?.transaction);
    } catch (error) {
        console.error('Error updating high score:', error);
        throw error;
    }
}

async function getAllHighScores() {
    try {
        const dbManager = await initDB();
        return (await dbManager.getAll('quizHighScores')).map(displayHighScore);
    } catch (error) {
        console.error('Error getting all high scores:', error);
        throw error;
    }
}

async function saveToIndexDB(storeName, data, storage = null) {
    try {
        const dbManager = storage?.manager || await initDB();
        
        const dataWithId = {
            ...data,
            id: data.id || `${Date.now()}-${Math.random().toString(36).substr(2, 9)}`
        };
        
        // These are key and index fields of the quizStats store.
        if (storeName === 'quizStats') {
            dataWithId.id = dataWithId.id || `quiz-${Date.now()}`;
            dataWithId.date = dataWithId.date || new Date().toISOString().split('T')[0];
            dataWithId.score = dataWithId.score || 0;
        }
        
        return storage ? await quizRequest(storage.transaction.objectStore(storeName).add(dataWithId)) : await dbManager.add(storeName, dataWithId);
    } catch (error) {
        console.error('Error saving to indexDB:', error);
        throw error;
    }
}

async function updateQuizAttempts(storage = null) {
    try {
        const dbManager = storage?.manager || await initDB();
        const today = new Date().toISOString().split('T')[0];
        
        await updateQuizRecord(dbManager, 'quizAttempts', today, existing => ({
            date: today,
            attempts: (existing?.attempts || 0) + 1
        }), storage?.transaction);
    } catch (error) {
        console.error('Error updating quiz attempts:', error);
        throw error;
    }
}

async function updateIncorrectQuestions(newIncorrectQuestions, metadata, quizTitle, storage = null) {
    newIncorrectQuestions = newIncorrectQuestions.map(question => ({...question, ...metadata, quizTitle}));
    try {
        const dbManager = storage?.manager || await initDB();
        await updateQuizRecord(dbManager, 'ongoingIncorrectQuestions', 'current', existing => {
            const questionMap = new Map();
            for (const question of [...(existing?.questions || []), ...newIncorrectQuestions]) {
                questionMap.set(JSON.stringify([question.quizId || null, question.question]), question);
            }
            return {
                id: 'current',
                questions: [...questionMap.values()],
                date: new Date().toISOString(),
                lastUpdated: new Date().toISOString()
            };
        }, storage?.transaction);
    } catch (error) {
        console.error('Error updating incorrect questions:', error);
        throw error;
    }
}

// storage carries the shared transaction of a submission. Without it, each write
// opens its own transaction.
async function saveQuizResult(incorrectQuestions, score, title, quizType = 'section', pageUrl = window.location.href, sourcePageUrls = [], storage = null) {
    if (!title) {
        console.error('Quiz title is required');
        return;
    }
    
    const isCumulative = quizType === 'cumulative';
    const metadata = {
        ...quizMetadata(title, pageUrl, sourcePageUrls),
        quizType: isCumulative ? 'cumulative' : 'section',
        isCumulative
    };
    const timestamp = new Date().toISOString();
    const date = timestamp.split('T')[0];
    
    try {
        await Promise.all([
            updateIncorrectQuestions(incorrectQuestions, metadata, title, storage),
            updateHighScore(title, score, metadata, storage),
            saveToIndexDB('quizStats', {
                id: `quiz-${crypto.randomUUID()}`,
                ...metadata,
                date,
                timestamp,
                title,
                score,
                percentageScore: (score.correct / score.total * 100).toFixed(2),
                quizType: isCumulative ? 'cumulative' : 'section',
                isCumulative: isCumulative
            }, storage)
        ]);
        
        // Only page-scoped quizzes can change chapter completion. Preserve a
        // selected multi-page scope in the attempt without crediting the host page.
        const isPageScoped = metadata.pageUrl && metadata.sourcePageUrls.every(url => url === metadata.pageUrl);
        if (isPageScoped) await updateQuizScoreInEnhancedTable(title, score, metadata.pageUrl, isCumulative ? 'cumulative' : 'section', storage);
        
        // Older progress records come from pageCompletions, so keep it up to date.
        if (isCumulative && isPageScoped) {
            await updatePageCompletionFromCumulativeQuiz(title, score, metadata.pageUrl, storage);
        }
    } catch (error) {
        console.error('Error in saveQuizResult:', error);
        throw error;
    }
}

// Snapshot all grading inputs synchronously, including restored form state.
// No DOM nodes are consulted by the transaction or its history writer.
function captureAttempt(form) {
    const rows = [...form.querySelectorAll('div.mb-8')];
    let original;
    if (form.hasAttribute('data-quiz')) {
        try { original = JSON.parse(form.dataset.quiz); } catch { return null; }
        if (!validQuiz(original) || original.length !== rows.length) return null;
    }
    const quizData = [];
    const answers = [];
    const incorrectQuestions = [];
    for (const [index, row] of rows.entries()) {
        const heading = row.querySelector('h4')?.cloneNode(true);
        heading?.querySelector('.reference-number')?.remove();
        const radios = [...row.querySelectorAll('input[type="radio"]')];
        const choices = radios.map(input => ({
            text: input.nextElementSibling?.textContent,
            correct: input.dataset.correct === 'true' ? true : input.dataset.correct === 'false' ? false : null,
            explanation: input.closest('li')?.querySelector('.explanation')?.textContent || ''
        }));
        const item = {question: heading?.textContent, answers: choices};
        if (!validQuiz([item])) return null;
        const saved = original?.[index];
        // Restored markup and its original questions must describe the same
        // attempt. A changed label can invert a score without changing a key.
        if (saved && (saved.question !== item.question || saved.answers.length !== choices.length ||
            choices.some((choice, i) => saved.answers[i].correct !== choice.correct ||
                saved.answers[i].text !== choice.text ||
                (saved.answers[i].explanation ?? '') !== choice.explanation))) return null;
        const selected = radios.findIndex(input => input.checked);
        if (selected < 0) return {unanswered: radios[0]};
        if (radios.filter(input => input.checked).length !== 1) return null;
        const choice = choices[selected];
        quizData.push(item);
        if (!choice.correct) incorrectQuestions.push(item);
        answers.push({
            question: item.question,
            selectedAnswerText: choice.text,
            selectedAnswerIndex: selected,
            wasCorrect: choice.correct,
            correctAnswer: choices.find(answer => answer.correct).text,
            explanation: choice.explanation
        });
    }
    if (!quizData.length) return null;
    const score = {
        correct: quizData.length - incorrectQuestions.length,
        total: quizData.length,
        timestamp: new Date().toISOString()
    };
    return {quizData, answers, incorrectQuestions, score};
}

// 'cumulative' for a quiz about the whole page, otherwise 'section'. Quizzes saved
// before 0.4.0 have no type, but the title of a cumulative one says so.
export function quizTypeOf(form, title) {
    return form.dataset.quizType || (/cumulative/i.test(title || '') ? 'cumulative' : 'section');
}

// Wraps a quiz's submit handler. It grades and saves the attempt, then calls the
// original handler with it. The wrapper returns false, and the learner can submit
// again, if the quiz is invalid, has unanswered questions, or could not be saved.
export function enhanceQuizSubmit(originalHandleQuizSubmit, quizForm, title) {
    return async function enhancedHandleQuizSubmit(event) {
        event.preventDefault();
        
        let quizTitle = title;
        if (!quizTitle) {
            quizTitle = quizForm.getAttribute('data-quiz-title');
            
            if (!quizTitle) {
                console.error('Quiz title is missing');
                showPopover(quizForm, 'Quiz results not saved - missing quiz title', 'error');
                return;
            }
        }
        // Old restored quizzes without captured URLs remain unassigned.
        let pageUrl = quizForm.getAttribute('data-context-url');
        let sourcePageUrls = [];
        try {
            sourcePageUrls = JSON.parse(quizForm.getAttribute('data-source-page-urls') || '[]');
            if (!Array.isArray(sourcePageUrls) || sourcePageUrls.some(url => typeof url !== 'string')) throw new Error('Invalid quiz source scope');
        } catch (error) {
            // A damaged saved scope cannot establish chapter attribution.
            pageUrl = null;
            sourcePageUrls = [];
        }

        const captured = captureAttempt(quizForm);
        if (!captured) {
            showPopover(quizForm, 'This quiz is incomplete or invalid. Generate a new quiz.', 'error');
            return false;
        }
        if (captured.unanswered) {
            showPopover(quizForm, 'Choose an answer for every question before submitting.', 'error');
            captured.unanswered.focus();
            return false;
        }
        const {incorrectQuestions, score, quizData, answers} = captured;
        const radios = quizForm.querySelectorAll('input[type="radio"]');
        radios.forEach(input => { input.disabled = true; });

        const quizType = quizTypeOf(quizForm, quizTitle);
        
        try {
            await persistQuizSubmission(incorrectQuestions, score, quizTitle, quizType, pageUrl, sourcePageUrls, quizData, answers);
        } catch (error) {
            radios.forEach(input => { input.disabled = false; });
            console.error('Error saving quiz results:', error);
            showPopover(quizForm, 'Error saving quiz results', 'error');
            return false;
        }

        // localStorage cannot participate in the IndexedDB transaction. These
        // aggregate badges are best effort after the attempt has committed.
        try {
            await updateQuizStreak(score);
            incrementQuizCounter();
        } catch (error) {
            console.warn('Unable to update quiz counters:', error);
        }
        originalHandleQuizSubmit.call(this, event, captured);
        return true;
    };
}

export async function getQuizStats() {
    try {
        const dbManager = await initDB();
        const stats = await dbManager.getAll('quizStats');
        
        return {
            // quizAttempts groups by day. quizStats stores each submitted quiz.
            attempts: stats.length,
            totalCorrect: stats.reduce((sum, stat) => sum + stat.score.correct, 0),
            totalQuestions: stats.reduce((sum, stat) => sum + stat.score.total, 0),
            recentScores: stats.slice(-5),
            allStats: stats
        };
    } catch (error) {
        console.error('Error getting quiz stats:', error);
        throw error;
    }
}

export async function getIncorrectQuestions() {
    try {
        const dbManager = await initDB();
        const incorrectQuestions = await dbManager.getByKey('ongoingIncorrectQuestions', 'current');
        
        return incorrectQuestions ? incorrectQuestions.questions : [];
    } catch (error) {
        console.error('Error getting incorrect questions:', error);
        throw error;
    }
}

export async function getChapterProgress() {
    try {
        const { getChapterProgress } = await import('./chapterMapService.js');
        return await getChapterProgress();
    } catch (error) {
        console.error('Error getting chapter progress:', error);
        throw error;
    }
}

async function saveQuizHistory(quizTitle, quizData, answers, score, pageUrl, sourcePageUrls, storage) {
    try {
        const dbManager = storage?.manager || await initDB();
        
        const metadata = quizMetadata(quizTitle, pageUrl, sourcePageUrls);
        const historyData = {
            ...metadata,
            id: metadata.quizId,
            quizTitle: quizTitle,
            attempts: []
        };

        const newAttempt = {
            ...metadata,
            date: score.timestamp,
            answers,
            score: {correct: score.correct, total: score.total},
            quizData
        };

        await updateQuizRecord(dbManager, 'quizHistory', metadata.quizId, existing => ({
            ...(existing || historyData),
            attempts: [...(existing?.attempts || []), newAttempt]
        }), storage?.transaction);

        return newAttempt;
    } catch (error) {
        console.error('Error saving quiz history:', error);
        throw error;
    }
}

async function getQuizHistory(quizTitle, pageUrl = window.location.href) {
    try {
        const dbManager = await initDB();
        const key = typeof quizTitle === 'object'
            ? quizTitle.quizId || quizTitle.id || quizTitle.quizTitle
            : pageUrl === null ? quizTitle : getQuizIdentity(quizTitle, pageUrl);
        const history = await dbManager.getByKey('quizHistory', key);
        
        return history?.attempts || [];
    } catch (error) {
        console.error('Error getting quiz history:', error);
        throw error;
    }
}

// Records the result in cumulativeQuizScores. Despite the name, that store holds
// the section and cumulative quiz history of each page.
async function updateQuizScoreInEnhancedTable(quizTitle, score, pageUrl, quizType, storage = null) {
    try {
        const dbManager = storage?.manager || await initDB();
        const normalizedUrl = normalizeUrlForCumulativeQuiz(pageUrl);
        const percentage = parseFloat((score.correct / score.total * 100).toFixed(1));
        const passed = percentage >= 60;
        const isCumulative = quizType === 'cumulative';
        
        await updateQuizRecord(dbManager, 'cumulativeQuizScores', normalizedUrl, existingRecord => {
            let quizRecord;
            if (existingRecord) {
                quizRecord = {
                    ...existingRecord,
                    lastQuizTitle: quizTitle,
                    lastQuizType: quizType,
                    lastQuizScore: {
                        correct: score.correct,
                        total: score.total,
                        percentage: percentage,
                        passed: passed
                    },
                    lastUpdated: new Date().toISOString(),
                    quizHistory: existingRecord.quizHistory || [],
                    completedByCumulativeQuiz: Boolean(existingRecord.completedByCumulativeQuiz || (isCumulative && passed)),
                    cumulativeQuizTitle: isCumulative ? quizTitle : existingRecord.cumulativeQuizTitle
                };

                quizRecord.quizHistory.push({
                    quizTitle: quizTitle,
                    quizType: quizType,
                    score: {
                        correct: score.correct,
                        total: score.total,
                        percentage: percentage,
                        passed: passed
                    },
                    completedAt: new Date().toISOString()
                });

            } else {
                quizRecord = {
                    normalizedUrl: normalizedUrl,
                    originalUrl: pageUrl,
                    pageTitle: document.title || 'Untitled',
                    domain: new URL(pageUrl).hostname,
                    lastQuizTitle: quizTitle,
                    lastQuizType: quizType,
                    lastQuizScore: {
                        correct: score.correct,
                        total: score.total,
                        percentage: percentage,
                        passed: passed
                    },
                    completedByCumulativeQuiz: isCumulative && passed,
                    cumulativeQuizTitle: isCumulative ? quizTitle : null,
                    quizHistory: [{
                        quizTitle: quizTitle,
                        quizType: quizType,
                        score: {
                            correct: score.correct,
                            total: score.total,
                            percentage: percentage,
                            passed: passed
                        },
                        completedAt: new Date().toISOString()
                    }],
                    firstQuizAt: new Date().toISOString(),
                    lastUpdated: new Date().toISOString()
                };
            }

            return quizRecord;
        }, storage?.transaction);
        
    } catch (error) {
        console.error('Error updating quiz score in enhanced table:', error);
        if (storage) throw error;
    }
}

// Marks a page complete when its cumulative quiz is passed. The page must already
// be in chapterMap.
async function updatePageCompletionFromCumulativeQuiz(quizTitle, score, pageUrl, storage = null) {
    try {
        const dbManager = storage?.manager || await initDB();
        const passed = parseFloat((score.correct / score.total * 100).toFixed(2)) >= 60;
        
        if (!passed) {
            return;
        }
        
        const normalizedUrl = normalizeUrlForCumulativeQuiz(pageUrl);
        const matchingPage = storage
            ? await quizRequest(storage.transaction.objectStore('chapterMap').get(normalizedUrl))
            : await dbManager.getByKey('chapterMap', normalizedUrl);

        if (matchingPage) {
            const completionData = {
                id: `completion-${normalizedUrl}`,
                pageUrl: normalizedUrl,
                pageTitle: matchingPage.title,
                completedByCumulativeQuiz: true,
                cumulativeQuizTitle: quizTitle,
                completedAt: new Date().toISOString(),
                score: score
            };
            
            if (storage) await quizRequest(storage.transaction.objectStore('pageCompletions').put(completionData));
            else await dbManager.update('pageCompletions', completionData);
        } else {
            console.warn(`No matching page found for cumulative quiz: ${quizTitle}`);
        }
        
    } catch (error) {
        console.error('Error updating page completion from cumulative quiz:', error);
        if (storage) throw error;
    }
}

// Returns undefined if the page has no quiz record, and false on a database error.
export async function isPageCompletedByCumulativeQuiz(pageUrl) {
    try {
        const dbManager = await initDB();
        const normalizedUrl = normalizeUrlForCumulativeQuiz(pageUrl);
        const record = await dbManager.getByKey('cumulativeQuizScores', normalizedUrl);
        return record && record.completedByCumulativeQuiz;
    } catch (error) {
        console.error('Error checking cumulative quiz completion:', error);
        return false;
    }
}

// Returns the page's quiz history record, undefined if there is none, or null on a
// database error.
export async function getCumulativeQuizRecord(pageUrl) {
    try {
        const dbManager = await initDB();
        const normalizedUrl = normalizeUrlForCumulativeQuiz(pageUrl);
        return await dbManager.getByKey('cumulativeQuizScores', normalizedUrl);
    } catch (error) {
        console.error('Error getting cumulative quiz record:', error);
        return null;
    }
}

export { getHighScore, getAllHighScores, getQuizHistory };
