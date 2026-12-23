import { validateFlashcardImport } from '../utils/import-validation.js';
import { jsonrepair } from 'jsonrepair';
import { UINotificationHandler } from "./ui-notification-handler";
import { DuckAI } from "../../../libs/agents/duck-ai-cloudflare.js";

// Stores flashcards in localStorage. SpacedRepetitionIndexDBHandler extends this
// class and falls back to it when IndexedDB cannot open. The quiz buttons also
// create it directly, without a modal, to make cards from a chat answer.
// Keys: chapter_card_sets (all decks), current_chapter, sr_review_activity, and
// chapter_progress_data (read only here).
export class SpacedRepetitionStorageHandler extends EventTarget {
    constructor(modal) {
        super();
        this.modal = modal;
        this.saveQueue = [];
        this.processingQueue = false;
        this.inMemoryData = {
            currentChapter: null,
            currentDeck: [], // Cards of the current deck only
            allTags: new Set()
        };
        this.notificationHandler = new UINotificationHandler(modal);
        this.debouncedProcessQueue = this.debounce(this.processQueue.bind(this), 1000);
        this.isFirstLoad = true;
        this.currentSaveNotificationId = null;
    }

    // Titles come from the chapter_progress_data key.
    getChapterTitle(chapterNum) {
        try {
            const progressData = localStorage.getItem('chapter_progress_data');
            if (progressData) {
                const chapters = JSON.parse(progressData);
                const chapter = chapters.find(c => c.chapter === chapterNum);
                return chapter?.title || `Chapter ${chapterNum}`;
            }
        } catch (error) {
            console.error("Error getting chapter title:", error);
        }
        return `Chapter ${chapterNum}`;
    }

    // Makes the deck current and returns its cards, or [] on failure.
    loadChapter(chapterNum) {
        try {
            const { currentDeck } = this.switchActiveChapter(chapterNum);
            return currentDeck;
        } catch (error) {
            console.error("Failed to load chapter:", error);
            return [];
        }
    }

    // Returns every deck with its title and its cards.
    async getAllChapters() {
        try {
            const savedSets = localStorage.getItem('chapter_card_sets');
            const progressData = localStorage.getItem('chapter_progress_data');

            let allChapters = [];
            if (savedSets) {
                try {
                    allChapters = JSON.parse(savedSets);
                    if (!Array.isArray(allChapters)) {
                        console.warn('Saved chapters is not an array, resetting');
                        allChapters = [];
                    }
                } catch (e) {
                    console.error('Error parsing saved chapters:', e);
                    allChapters = [];
                }
            }

            const chapterProgress = progressData ? JSON.parse(progressData) : [];

            const mappedChapters = allChapters.map(set => {
                const progressInfo = chapterProgress.find(c => c.chapter === set.chapter);
                return {
                    chapter: set.chapter,
                    title: progressInfo?.title || `Chapter ${set.chapter}`,
                    cardCount: set.cards?.length || 0,
                    cards: set.cards
                };
            }).sort((a, b) => a.chapter - b.chapter);

            return mappedChapters;
        } catch (error) {
            console.error("Failed to get chapters:", error);
            return [];
        }
    }

    // Writes the current deck to localStorage, or replaces every deck when
    // fullChapterSets is given. Dispatches sr-save-started and
    // sr-save-card-completed on window. Throws when no deck is selected.
    async saveToLocalStorage(fullChapterSets = null) {
        window.dispatchEvent(new CustomEvent('sr-save-started'));
        
        // Yield once so the page can show the saving state.
        await new Promise(resolve => setTimeout(resolve, 0));

        if (!this.inMemoryData.currentChapter) {
            console.error('Cannot save: No current chapter selected');
            throw new Error('No current chapter selected');
        }

        try {
            this.checkAndPruneDuplicates();

            const savedSets = localStorage.getItem('chapter_card_sets');
            
            let allChapters = savedSets ? JSON.parse(savedSets) : [];

            if (fullChapterSets) {
                allChapters = Array.from(fullChapterSets).map(([chapter, cards]) => ({
                    chapter: parseInt(chapter),
                    cards: cards
                }));
            } else {
                const currentChapterIndex = allChapters.findIndex(
                    set => set.chapter === this.inMemoryData.currentChapter.chapter
                );

                if (currentChapterIndex >= 0) {
                    allChapters[currentChapterIndex].cards = [...this.inMemoryData.currentDeck];
                } else {
                    allChapters.push({
                        chapter: this.inMemoryData.currentChapter.chapter,
                        cards: [...this.inMemoryData.currentDeck]
                    });
                }
            }

            allChapters.sort((a, b) => a.chapter - b.chapter);

            const saveData = JSON.stringify(allChapters);
            localStorage.setItem('chapter_card_sets', saveData);

            window.dispatchEvent(new CustomEvent('sr-save-card-completed', {
                detail: { success: true }
            }));

            return true;
        } catch (error) {
            console.error("Failed to save to localStorage:", error);
            window.dispatchEvent(new CustomEvent('sr-save-card-completed', {
                detail: { success: false, error }
            }));
            throw error;
        }
    }

    // Appends the card to the current deck and starts a save without waiting for it.
    updateCard(newCard) {
        
        if (!this.inMemoryData.currentChapter) {
            console.error('No current chapter selected');
            throw new Error('No current chapter selected');
        }

        if (!this.inMemoryData.currentDeck) {
            this.inMemoryData.currentDeck = [];
        }

        this.inMemoryData.currentDeck.push(newCard);

        if (newCard.tags) {
            newCard.tags.forEach(tag => this.inMemoryData.allTags.add(tag));
        }

        this.saveToLocalStorage()
            .catch(err => console.error('Save failed:', err));

        const updatedState = {
            currentDeck: this.inMemoryData.currentDeck,
            allTags: Array.from(this.inMemoryData.allTags),
            stats: this.getCurrentChapterStats(),
            currentChapter: this.inMemoryData.currentChapter
        };
        return updatedState;
    }

    getCurrentChapterData() {
        return {
            chapter: this.inMemoryData.currentChapter,
            deck: this.inMemoryData.currentDeck,
            stats: this.getCurrentChapterStats(),
            tags: Array.from(this.inMemoryData.allTags)
        };
    }

    // Saves the current deck after one second without further calls.
    queueSave() {
        // Reuse the notification that is already showing.
        if (!this.currentSaveNotificationId) {
            this.currentSaveNotificationId = this.notificationHandler.showLoadingState('Saving...');
        }
        
        this.saveQueue.push({
            timestamp: Date.now(),
            notificationId: this.currentSaveNotificationId
        });
        
        this.debouncedProcessQueue();
    }

    async processQueue() {
        if (this.processingQueue || this.saveQueue.length === 0) return;

        this.processingQueue = true;
        this.saveQueue = [];

        try {
            if (!this.currentSaveNotificationId) {
                this.currentSaveNotificationId = this.notificationHandler.showLoadingState('Saving...');
            }

            await this.saveToLocalStorage();
            
            this.notificationHandler.updateNotification(
                this.currentSaveNotificationId,
                'Saved successfully!',
                'success'
            );
        } catch (error) {
            console.error("Failed to process save queue:", error);
            this.notificationHandler.updateNotification(
                this.currentSaveNotificationId,
                'Failed to save',
                'error'
            );
        } finally {
            this.currentSaveNotificationId = null;
            this.processingQueue = false;
            
            if (this.saveQueue.length > 0) {
                this.debouncedProcessQueue();
            }
        }
    }

    debounce(func, wait) {
        let timeout;
        return function executedFunction(...args) {
            const later = () => {
                clearTimeout(timeout);
                func(...args);
            };
            clearTimeout(timeout);
            timeout = setTimeout(later, wait);
        };
    }

    getAllTags() {
        try {
            const savedSets = localStorage.getItem('chapter_card_sets');
            const allChapters = savedSets ? JSON.parse(savedSets) : [];
            const tags = new Set();
            
            allChapters.forEach(chapter => {
                chapter.cards.forEach(card => {
                    if (card.tags) {
                        card.tags.forEach(tag => tags.add(tag));
                    }
                });
            });
            
            return Array.from(tags);
        } catch (error) {
            console.error("Failed to get tags:", error);
            return [];
        }
    }

    getCurrentChapterStats() {
        try {
            if (!this.inMemoryData.currentDeck) {
                return { total: 0, learned: 0, percentage: 0 };
            }

            const total = this.inMemoryData.currentDeck.length;
            let totalProgress = 0;

            this.inMemoryData.currentDeck.forEach(card => {
                let cardProgress = 0;

                // Factor 1: Last Review Quality (50% weight)
                const lastQualityScore = card.lastReviewQuality >= 3 ? 
                    (card.lastReviewQuality - 2) / 3 : 0;
                
                // Factor 2: Review History (30% weight)
                let historyScore = 0;
                if (card.reviewHistory && card.reviewHistory.length > 0) {
                    // Get last 5 reviews (or less if fewer exist)
                    const recentReviews = card.reviewHistory.slice(-5);
                    const avgQuality = recentReviews.reduce((sum, review) => 
                        sum + (review.quality >= 3 ? (review.quality - 2) / 3 : 0), 0
                    ) / recentReviews.length;
                    historyScore = avgQuality;
                }

                // Factor 3: Repetitions and Interval (20% weight)
                const repetitionScore = Math.min(card.repetitions / 5, 1);
                const intervalScore = card.interval > 0 ? 
                    Math.min(Math.log(card.interval) / Math.log(30), 1) : 0;
                
                cardProgress = (lastQualityScore * 0.5) + 
                             (historyScore * 0.3) + 
                             ((repetitionScore + intervalScore) / 2 * 0.2);

                totalProgress += cardProgress;
            });

            // "learned" is the rounded sum of the per-card progress scores.
            const learned = Math.round(totalProgress);
            const percentage = total > 0 ? (totalProgress / total) * 100 : 0;

            return {
                total,
                learned,
                percentage: Math.round(percentage * 10) / 10
            };
        } catch (error) {
            console.error("Error calculating chapter stats:", error);
            return { total: 0, learned: 0, percentage: 0 };
        }
    }

    getCardsByTag(tag) {
        try {
            const savedSets = localStorage.getItem('chapter_card_sets');
            const allChapters = savedSets ? JSON.parse(savedSets) : [];
            const cards = [];
            
            allChapters.forEach(chapter => {
                chapter.cards.forEach(card => {
                    if (card.tags && card.tags.includes(tag)) {
                        cards.push({
                            ...card,
                            chapter: chapter.chapter
                        });
                    }
                });
            });
            
            return cards;
        } catch (error) {
            console.error("Failed to get cards by tag:", error);
            return [];
        }
    }

    // Loads the current deck only. chapterSets in the result is a promise.
    initializeFromStorage() {
        try {
            
            const currentChapter = localStorage.getItem('current_chapter');
            const savedSets = localStorage.getItem('chapter_card_sets');
            
            const allChapters = savedSets ? JSON.parse(savedSets) : [];
            
            this.inMemoryData.currentChapter = currentChapter ? JSON.parse(currentChapter) : null;

            if (this.inMemoryData.currentChapter) {
                const chapter = allChapters.find(set => 
                    set.chapter === this.inMemoryData.currentChapter.chapter
                );
                this.inMemoryData.currentDeck = chapter?.cards || [];
            }

            return {
                currentChapter: this.inMemoryData.currentChapter,
                chapterSets: this.getAllChapters(),
                flashcards: this.inMemoryData.currentDeck,
                tags: Array.from(this.inMemoryData.allTags),
                stats: this.getCurrentChapterStats()
            };
        } catch (error) {
            console.error("Failed to initialize from storage:", error);
            return {
                currentChapter: null,
                chapterSets: [],
                flashcards: [],
                tags: [],
                stats: { total: 0, learned: 0, percentage: 0 }
            };
        }
    }

    // Loads all decks, tags and review history, and converts stored dates to Date
    // objects.
    async loadFromLocalStorage() {
        let loadingId;
        if (!this.isFirstLoad) {
            loadingId = this.notificationHandler.showLoadingState();
        }
        let chapterMap = new Map();
        
        try {
            // Give the page time to paint before the synchronous reads.
            await new Promise(resolve => setTimeout(resolve, 100));

            const savedChapter = localStorage.getItem('current_chapter');
            
            if (savedChapter) {
                this.inMemoryData.currentChapter = JSON.parse(savedChapter);
            }

            const savedChapterSets = localStorage.getItem('chapter_card_sets');
            
            if (savedChapterSets) {
                const chapterSets = JSON.parse(savedChapterSets);
                
                chapterSets.forEach(set => {
                    const processedCards = set.cards.map(card => ({
                        ...card,
                        nextReviewDate: card.nextReviewDate ? new Date(card.nextReviewDate) : null,
                        reviewHistory: (card.reviewHistory || []).map(history => ({
                            ...history,
                            date: new Date(history.date)
                        }))
                    }));
                    
                    chapterMap.set(set.chapter, processedCards);
                    
                    if (this.inMemoryData.currentChapter && 
                        set.chapter === this.inMemoryData.currentChapter.chapter) {
                        this.inMemoryData.currentDeck = processedCards;
                    }

                    processedCards.forEach(card => {
                        if (card.tags) {
                            card.tags.forEach(tag => this.inMemoryData.allTags.add(tag));
                        }
                    });
                });

            }

            const reviewHistory = localStorage.getItem('review_activity');
            if (reviewHistory) {
                this.inMemoryData.reviewHistory = JSON.parse(reviewHistory);
            } else {
                this.inMemoryData.reviewHistory = {};
            }

            if (!this.isFirstLoad) {
                this.notificationHandler.removeLoadingState(loadingId);
            }
            
            this.isFirstLoad = false;

            return {
                currentChapter: this.inMemoryData.currentChapter,
                chapterSets: chapterMap,
                flashcards: this.inMemoryData.currentDeck,
                allTags: Array.from(this.inMemoryData.allTags),
                reviewHistory: this.inMemoryData.reviewHistory
            };

        } catch (error) {
            console.error("Failed to load from localStorage:", error);
            
            if (!this.isFirstLoad) {
                this.notificationHandler.removeLoadingState(loadingId);
                this.notificationHandler.updateNotification(
                    loadingId,
                    'Failed to load flashcards',
                    'error'
                );
            }
            
            this.isFirstLoad = false;

            this.inMemoryData = {
                currentChapter: null,
                currentDeck: [],
                allTags: new Set(),
                reviewHistory: {}
            };
            return {
                currentChapter: null,
                chapterSets: new Map(),
                flashcards: [],
                allTags: [],
                reviewHistory: {}
            };
        }
    }

    // Adds imported decks to the stored ones. An existing card with the same ID is
    // kept. Both sides are validated before anything is written.
    async mergeImportedData(importedData) {
        try {
            importedData = validateFlashcardImport(importedData);

            const existingSets = validateFlashcardImport({ chapter_card_sets: JSON.parse(localStorage.getItem('chapter_card_sets') || '[]') }).chapter_card_sets;
            const existingMap = new Map(existingSets.map(set => [set.chapter, set]));

            importedData.chapter_card_sets.forEach(importedSet => {
                if (existingMap.has(importedSet.chapter)) {
                    const existingSet = existingMap.get(importedSet.chapter);
                    const existingCards = new Map(existingSet.cards.map(card => [card.id, card]));
                    
                    importedSet.cards.forEach(card => {
                        if (!existingCards.has(card.id)) {
                            existingSet.cards.push(card);
                        }
                    });
                } else {
                    existingMap.set(importedSet.chapter, importedSet);
                }
            });

            const mergedSets = Array.from(existingMap.values());
            localStorage.setItem('chapter_card_sets', JSON.stringify(mergedSets));

            if (this.inMemoryData.currentChapter) {
                this.loadChapter(this.inMemoryData.currentChapter.chapter);
                this.checkAndPruneDuplicates();
            }

            return true;
        } catch (error) {
            console.error('Error merging imported data:', error);
            throw error;
        }
    }

    // Generates cards from the text with the AI service, adds them to the deck in
    // current_chapter and saves. Throws on failure.
    async addFlashcardsFromText2(text) {
        const loadingId = this.notificationHandler.showLoadingState('Processing flashcards...');
        
        try {
            const template = document.createElement('template');
            template.innerHTML = text;
            template.content.querySelectorAll('svg, style, img').forEach((node) => node.remove());
            const cleanedText = (template.content.textContent || text)
                .replace(/[.,\/#!$%\^&\*;:{}=\-_`~()]/g, '')
                .replace(/\s{2,}/g, ' ')
                .trim();

            const currentChapter = localStorage.getItem('current_chapter');
            
            if (!currentChapter) {
                throw new Error('No chapter selected');
            }

            const chapterInfo = JSON.parse(currentChapter);

            this.loadChapter(chapterInfo.chapter);
            
            const duckAI = await DuckAI.getInstance();
            const flashcardsGenerator = duckAI.generateFlashcards(cleanedText);
            
            let flashcardsContent = '';
            for await (const chunk of flashcardsGenerator) {
                flashcardsContent += chunk;
            }

            let flashcards;
            try {
                // The model may return plain JSON or JSON wrapped in other text.
                flashcards = JSON.parse(flashcardsContent);
            } catch {
                
                const jsonPattern = /\[[\s\S]*?\](?=\s*$)/;
                const match = flashcardsContent.match(jsonPattern);
                
                if (match) {
                    try {
                        // Repair common JSON syntax mistakes.
                        const repairedJson = jsonrepair(match[0]);
                        flashcards = JSON.parse(repairedJson);
                    } catch (e) {
                        console.error('Failed to repair/parse JSON:', e);
                        this.notificationHandler.updateNotification(loadingId, 'Failed to process JSON', 'error');
                        throw new Error('Failed to repair JSON array');
                    }
                } else {
                    this.notificationHandler.updateNotification(loadingId, 'No valid JSON found', 'error');
                    throw new Error('No valid JSON array found in content');
                }
            }
            
            if (!Array.isArray(flashcards)) {
                throw new Error('Parsed content is not an array');
            }

            const processedCards = flashcards.map(card => ({
                ...card,
                id: crypto.randomUUID(),
                tags: ['AI-Generated'],
                created: new Date().toISOString(),
                repetitions: 0,
                easeFactor: 2.5,
                interval: 0,
                nextReviewDate: null,
                reviewHistory: []
            }));

            this.inMemoryData.currentDeck = [
                ...this.inMemoryData.currentDeck,
                ...processedCards
            ];

            this.checkAndPruneDuplicates();

            await this.saveToLocalStorage();

            if (this.modal) {
                
                if (!this.modal.flashcards) {
                    this.modal.flashcards = [];
                }
                this.modal.flashcards = [...this.modal.flashcards, ...processedCards];

                const currentChapter = this.inMemoryData.currentChapter.chapter;

                if (!this.modal.chapterSets.has(currentChapter)) {
                    this.modal.chapterSets.set(currentChapter, []);
                }
                const chapterCards = this.modal.chapterSets.get(currentChapter);
                this.modal.chapterSets.set(currentChapter, [...chapterCards, ...processedCards]);

                requestAnimationFrame(() => {
                    this.modal.renderChapters();
                    this.modal.renderTags();
                    if (this.modal.uiHandler) {
                        this.modal.uiHandler.updateProgress();
                    }
                });
            } else {
                console.warn('Modal not available for update');
            }

            this.notificationHandler.updateNotification(loadingId, 'Cards added successfully!', 'success');

            return {
                success: true,
                flashcards: processedCards
            };

        } catch (error) {
            console.error("Failed to add flashcards from text:", error);
            this.notificationHandler.updateNotification(loadingId, 'Failed to add flashcards', 'error');
            throw error;
        }
    }

    // Selects a deck, loads its cards into memory and writes current_chapter.
    switchActiveChapter(chapterNum) {
        try {
            const savedSets = localStorage.getItem('chapter_card_sets');
            
            const allChapters = savedSets ? JSON.parse(savedSets) : [];
            const chapter = allChapters.find(set => set.chapter === chapterNum);
            
            this.inMemoryData.currentChapter = {
                chapter: chapterNum,
                title: this.getChapterTitle(chapterNum)
            };
            this.inMemoryData.currentDeck = chapter ? chapter.cards : [];

            localStorage.setItem('current_chapter', JSON.stringify(this.inMemoryData.currentChapter));

            return {
                currentChapter: this.inMemoryData.currentChapter,
                currentDeck: this.inMemoryData.currentDeck
            };
        } catch (error) {
            console.error("Failed to switch chapter:", error);
            throw error;
        }
    }

    // Adds a card to the current deck and saves it. The card is removed again if the
    // save fails.
    async createNewCard(question, answer, tags = []) {
        if (!this.inMemoryData.currentChapter) {
            console.error('No current chapter selected');
            throw new Error('No current chapter selected');
        }

        const newCard = {
            question,
            answer,
            id: crypto.randomUUID(),
            tags: tags,
            created: new Date().toISOString(),
            repetitions: 0,
            easeFactor: 2.5,
            interval: 0,
            nextReviewDate: new Date(Date.now() + 24 * 60 * 60 * 1000).toISOString(),
            reviewHistory: [],
            lastReviewQuality: 0
        };

        if (!this.inMemoryData.currentDeck) {
            this.inMemoryData.currentDeck = [];
        }

        this.inMemoryData.currentDeck = [...this.inMemoryData.currentDeck, newCard];

        try {
            await this.saveToLocalStorage();
            
            this.dispatchEvent(new CustomEvent('data-updated', {
                detail: {
                    type: 'card-added',
                    card: newCard
                }
            }));

            return newCard;
        } catch (error) {
            console.error('Failed to save new card:', error);
            this.inMemoryData.currentDeck = this.inMemoryData.currentDeck.filter(card => card.id !== newCard.id);
            throw error;
        }
    }

    // Drops repeated IDs and repeated question and answer text (ignoring case) from
    // the current deck, and saves the deck if anything was dropped.
    checkAndPruneDuplicates() {
        if (!this.inMemoryData.currentDeck) {
            return;
        }

        const seenIds = new Set();
        const seenContent = new Set();
        const uniqueCards = [];
        const duplicates = {
            byId: [],
            byContent: []
        };

        this.inMemoryData.currentDeck.forEach(card => {
            const contentSignature = `${card.question}|||${card.answer}`.toLowerCase().trim();
            
            if (seenIds.has(card.id)) {
                console.warn('Duplicate card ID found:', card.id);
                duplicates.byId.push(card);
                return;
            }

            if (seenContent.has(contentSignature)) {
                console.warn('Found a card that repeats the text of another:', card.id);
                duplicates.byContent.push(card);
                return;
            }

            seenIds.add(card.id);
            seenContent.add(contentSignature);
            uniqueCards.push(card);
        });

        if (duplicates.byId.length > 0 || duplicates.byContent.length > 0) {
            console.warn('Found and removed duplicates:', {
                duplicateIds: duplicates.byId.length,
                duplicateContent: duplicates.byContent.length,
                originalCount: this.inMemoryData.currentDeck.length,
                newCount: uniqueCards.length
            });

            this.inMemoryData.currentDeck = uniqueCards;
            
            this.saveToLocalStorage()
                .catch(err => console.error('Failed to save after removing duplicates:', err));

            this.dispatchEvent(new CustomEvent('data-updated', {
                detail: {
                    type: 'duplicates-removed',
                    removedCount: {
                        byId: duplicates.byId.length,
                        byContent: duplicates.byContent.length
                    }
                }
            }));
        }

        return {
            uniqueCards,
            duplicates,
            totalRemoved: duplicates.byId.length + duplicates.byContent.length
        };
    }

    // Counts one activity for today and returns the counts by date.
    addReviewActivity() {
        try {
            const today = new Date().toISOString().split('T')[0]; // UTC date, YYYY-MM-DD
            const reviewData = JSON.parse(localStorage.getItem('sr_review_activity') || '{}');
            
            reviewData[today] = (reviewData[today] || 0) + 1;
            
            localStorage.setItem('sr_review_activity', JSON.stringify(reviewData));
            
            return reviewData;
        } catch (error) {
            console.error("Error updating review activity:", error);
            return {};
        }
    }

    getReviewActivity() {
        try {
            const reviewData = JSON.parse(localStorage.getItem('sr_review_activity') || '{}');
            return reviewData;
        } catch (error) {
            console.error("Error getting review activity:", error);
            return {};
        }
    }

    // The IndexedDB handler implements addChapter and saveInitialDeckAndCards. The
    // localStorage handler cannot create decks.
    async createChapter(chapterData) {
        console.warn("createChapter not implemented in this storage handler");
        throw new Error("createChapter method not implemented");
    }

    async addChapter(chapterData) {
        return this.createChapter(chapterData);
    }

    async saveInitialDeckAndCards(chapter, cards) {
        console.warn("saveInitialDeckAndCards not implemented in this storage handler");
        throw new Error("saveInitialDeckAndCards method not implemented");
    }
}
