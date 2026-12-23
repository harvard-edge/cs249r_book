import { cardTagKey, putCardTag, replaceCardTags } from '../utils/card-tag-storage.js';
import { validateFlashcardImport } from '../utils/import-validation.js';

import { SpacedRepetitionStorageHandler } from "./storage-handler";
import { jsonrepair } from "jsonrepair";
import { DuckAI } from "../../../libs/agents/duck-ai-cloudflare.js";
import { getDBInstance } from "../../../libs/utils/indexDb.js";

// Stores flashcards in IndexedDB. The flashcard modal uses this handler. It
// falls back to the localStorage base class when the database cannot open.
// saveToLocalStorage and loadFromLocalStorage keep the names of the base class
// methods that they override, but they use IndexedDB.

export class SpacedRepetitionIndexDBHandler extends SpacedRepetitionStorageHandler {
  constructor(modal) {
    super(modal);
    this.modal = modal;
    this.inMemoryData = {
      currentChapter: null,
      currentDeck: [],
      allTags: new Set(),
      reviewHistory: {},
    };

    this.saveQueue = [];

    this.processingQueue = false;

    this.currentSaveNotificationId = null;

    this.dbManager = null;

    this.isFirstLoad = true;

    this.useFallback = false;

    this.initPromise = null;

    this.initialDeck = false;
    // This handler shows no notifications, so the base class calls do nothing.

    this.notificationHandler = {
      showLoadingState: (msg = "Loading...") => {
        return Date.now();
      },

      updateNotification: (id, msg, type) => {
      },

      removeLoadingState: (id) => {
      },
    };

    this.initPromise = this.initializeDatabase();
  }

  async initializeDatabase() {
    try {
      this.dbManager = await getDBInstance();
      await this.verifyDatabasePersistence();
      return true;
    } catch (error) {
      console.error("Failed to initialize IndexedDB database:", error);
      this.useFallback = true;
      return false;
    }
  }

  // Returns true when the database is open. It does not throw if opening failed.
  async ensureInitialized() {
    if (!this.dbManager?.db) {
      await this.initPromise;
    }
    return this.dbManager?.db != null;
  }

  // Runs operation(transaction, resolve, reject) in one transaction. The promise
  // resolves after the transaction completes, not when resolve is called. It can
  // reject before an abort has finished.
  performTransaction(storeNames, mode, operation) {
    return new Promise((resolve, reject) => {
      if (!this.dbManager?.db) {
        reject(new Error("Database not initialized"));
        return;
      }
      const transaction = this.dbManager.db.transaction(storeNames, mode);
      let result;
      // Operations may call resolve before the commit. Hold the result until all
      // queued writes, including legacy tag key migration, complete.
      transaction.addEventListener("complete", () => setTimeout(() => resolve(result), 0));
      transaction.addEventListener("abort", () => reject(transaction.error || new Error("Flashcard transaction aborted")));
      transaction.addEventListener("error", () => reject(transaction.error || new Error("Flashcard transaction failed")));
      const fail = error => {
        try { transaction.abort(); } catch {}
        reject(error);
      };
      try { operation(transaction, value => { result = value; }, fail); }
      catch (error) { fail(error); }
    });
  }

  // Saves decks to IndexedDB in one transaction. A Map of deck number to cards
  // saves those decks; otherwise only the current deck is saved.
  // - Each saved deck is replaced. Its stored cards that are missing from the new
  //   list are deleted along with their tags.
  // - Other decks, their cards and the review history are kept.
  // - Stored fields that a supplied card or deck omits, and tag metadata, are kept.
  // - The current deck is marked in chapters and in the current_chapter store.
  // Throws, and writes nothing, if a card is invalid, a card ID repeats, or a card
  // ID belongs to a stored deck outside this save.
  async saveToLocalStorage(fullChapterSets = null) {
    // Older editor callbacks pass a notification boolean as the first argument.
    // It selects a normal current-deck save, never a replacement snapshot.
    if (typeof fullChapterSets === "boolean") fullChapterSets = null;
    try {
      if (fullChapterSets !== null && !(fullChapterSets instanceof Map)) {
        throw new TypeError("Chapter sets must be a Map");
      }
      const currentChapter = this.inMemoryData.currentChapter;
      const chapterSets = fullChapterSets || new Map(currentChapter
        ? [[currentChapter.chapter, this.inMemoryData.currentDeck]] : []);
      const cardIds = new Set();
      // Validate and snapshot before any writes, including before clearing a
      // single deck. Keep the source arrays unchanged if persistence fails.
      const snapshots = Array.from(chapterSets, ([chapter, cards]) => {
        indexedDB.cmp(chapter, chapter);
        if (!Array.isArray(cards)) throw new TypeError("Deck cards must be an array");
        return { chapter, cards: cards.map(card => {
          if (!card || typeof card !== "object") throw new TypeError("Invalid card");
          indexedDB.cmp(card.id, card.id);
          if (cardIds.has(card.id)) throw new Error("Duplicate card ID in chapter sets");
          cardIds.add(card.id);
          if (card.tags !== undefined && (!Array.isArray(card.tags) ||
              card.tags.some(tag => typeof tag !== "string"))) {
            throw new TypeError("Card tags must be strings");
          }
          return { ...card, ...(card.tags ? { tags: [...card.tags] } : {}) };
        }) };
      });
      await this.ensureInitialized();
      if (!this.dbManager?.db) {
        if (this.useFallback) return super.saveToLocalStorage(fullChapterSets);
        throw new Error("Database not initialized");
      }
      const changedChapters = new Set(snapshots.map(set => set.chapter));
      const now = new Date().toISOString();
      await new Promise((resolve, reject) => {
        const tx = this.dbManager.db.transaction(
          ["chapters", "cards", "card_tags", "current_chapter"], "readwrite");
        tx.oncomplete = () => resolve();
        tx.onabort = () => reject(tx.error || new Error("Flashcard save was aborted"));
        tx.onerror = () => reject(tx.error || new Error("Flashcard save failed"));
        const records = {};
        let pending = 4;
        const apply = () => {
          try {
            const chapterStore = tx.objectStore("chapters");
            const cardStore = tx.objectStore("cards");
            const tagStore = tx.objectStore("card_tags");
            const chapters = new Map(records.chapters.map(chapter => [chapter.chapter, chapter]));
            const cards = new Map(records.cards.map(card => [card.id, card]));
            const existingTags = new Map();
            for (const snapshot of snapshots) {
              for (const card of snapshot.cards) {
                const existing = cards.get(card.id);
                if (existing && !changedChapters.has(existing.chapter)) {
                  throw new Error("Card ID belongs to a deck outside this save");
                }
              }
            }
            const affectedCardIds = new Set(cardIds);
            // Replace only the supplied decks. A deck unknown to this snapshot
            // remains intact, as do stores outside this transaction.
            for (const card of records.cards) {
              if (!changedChapters.has(card.chapter)) continue;
              affectedCardIds.add(card.id);
              if (!cardIds.has(card.id)) cardStore.delete(card.id);
            }
            for (const tag of records.card_tags) {
              if (affectedCardIds.has(tag.card_id)) {
                if (typeof tag.tag === "string") {
                  const key = JSON.stringify(cardTagKey(tag.card_id, tag.tag));
                  existingTags.set(key, { ...existingTags.get(key), ...tag });
                }
                tagStore.delete(tag.id);
              }
            }
            for (const snapshot of snapshots) {
              const existing = chapters.get(snapshot.chapter);
              const title = (currentChapter?.chapter === snapshot.chapter && currentChapter.title) ||
                existing?.title || this.getChapterTitle(snapshot.chapter);
              const chapterRecord = { ...existing, chapter: snapshot.chapter, title,
                is_current: currentChapter ? Number(snapshot.chapter === currentChapter.chapter) : existing?.is_current || 0 };
              chapters.set(snapshot.chapter, chapterRecord);
              chapterStore.put(chapterRecord);
              for (const card of snapshot.cards) {
                const existingCard = cards.get(card.id);
                const tags = [...new Set(card.tags ?? existingCard?.tags ?? [])];
                cardStore.put({ ...existingCard, ...card, tags, chapter: snapshot.chapter,
                  created: card.created || existingCard?.created || now });
                for (const tag of tags) {
                  const key = JSON.stringify(cardTagKey(card.id, tag));
                  putCardTag(tagStore, card.id, tag, existingTags.get(key));
                }
              }
            }
            if (currentChapter && chapters.has(currentChapter.chapter)) {
              for (const chapter of chapters.values()) {
                const isCurrent = Number(chapter.chapter === currentChapter.chapter);
                if (chapter.is_current !== isCurrent) chapterStore.put({ ...chapter, is_current: isCurrent });
              }
              const currentStore = tx.objectStore("current_chapter");
              const existing = records.current_chapter.find(chapter => chapter.chapter === currentChapter.chapter);
              currentStore.clear();
              currentStore.put({ ...existing, ...currentChapter,
                title: chapters.get(currentChapter.chapter).title });
            }
          } catch (error) {
            tx.abort();
            reject(error);
          }
        };
        for (const name of ["chapters", "cards", "card_tags", "current_chapter"]) {
          const request = tx.objectStore(name).getAll();
          request.onsuccess = () => {
            records[name] = request.result;
            if (--pending === 0) apply();
          };
        }
      });
      if (fullChapterSets && this.modal?.chapterSets) {
        for (const { chapter, cards } of snapshots) this.modal.chapterSets.set(chapter, cards);
      }
      window.dispatchEvent(new CustomEvent("sr-save-card-completed", { detail: { success: true } }));
      return true;
    } catch (error) {
      console.error("Failed to save flashcards to IndexedDB:", error);
      throw error;
    }
  }

  // Changes memory only. The caller deletes the stored card.
  purgeCardFromMemory(cardId) {
    if (this.inMemoryData.currentDeck) {
      this.inMemoryData.currentDeck = this.inMemoryData.currentDeck.filter(
        (card) => card.id !== cardId
      );
    }

    if (this.modal?.chapterSets) {
      for (const [chapter, cards] of this.modal.chapterSets) {
        this.modal.chapterSets.set(
          chapter,
          cards.filter((card) => card.id !== cardId)
        );
      }
    }

    // The tag set now covers only the current deck.
    const allTags = new Set();
    this.inMemoryData.currentDeck.forEach((card) => {
      if (card.tags && Array.isArray(card.tags)) {
        card.tags.forEach((tag) => allTags.add(tag));
      }
    });
    this.inMemoryData.allTags = allTags;

  }

  async insertCard(card, chapter) {
    try {
      await this.performTransaction(
        ["cards", "card_tags"],
        "readwrite",
        (tx, resolve, reject) => {
          const cardStore = tx.objectStore("cards");

          const tagStore = tx.objectStore("card_tags");

          const req = cardStore.add(card);

          req.onsuccess = () => {
            if (card.tags && Array.isArray(card.tags)) {
              card.tags.forEach((tag) => {
                putCardTag(tagStore, card.id, tag);
              });
            }

            resolve(true);
          };

          req.onerror = () => reject(req.error);
        }
      );
    } catch (error) {
      console.error("Error inserting card:", error);

      throw error;
    }
  }

  async getAllChapters() {
    try {
      await this.ensureInitialized();
      const chapters = await new Promise((resolve, reject) => {
        const tx = this.dbManager.db.transaction("chapters", "readonly");

        const req = tx.objectStore("chapters").getAll();

        req.onsuccess = (event) => resolve(event.target.result);

        req.onerror = (event) => reject(event.target.error);
      });

      const results = await Promise.all(
        chapters.map(async (chapter) => {
          const count = await new Promise((resolve, reject) => {
            const tx = this.dbManager.db.transaction("cards", "readonly");

            const index = tx.objectStore("cards").index("chapter");

            const req = index.count(IDBKeyRange.only(chapter.chapter));

            req.onsuccess = (e) => resolve(e.target.result);

            req.onerror = (e) => reject(e.target.error);
          });

          return {
            chapter: chapter.chapter,

            title: chapter.title || `Chapter ${chapter.chapter}`,

            cardCount: count,
          };
        })
      );

      return results;
    } catch (error) {
      console.error("Failed to get all chapters:", error);

      if (this.useFallback) {
        return super.getAllChapters();
      }

      throw error;
    }
  }

  async switchActiveChapter(chapterNum) {
    try {
      await this.ensureInitialized();

      await this.performTransaction(
        ["chapters", "cards"],
        "readwrite",
        async (tx, resolve, reject) => {
          try {
            const chapterStore = tx.objectStore("chapters");

            const chaptersRequest = chapterStore.getAll();
            chaptersRequest.onsuccess = () => {
              const chapters = chaptersRequest.result;
              chapters.forEach((chapter) => {
                chapter.is_current = chapter.chapter === chapterNum ? 1 : 0;
                chapterStore.put(chapter);
              });
            };

            const cardStore = tx.objectStore("cards");
            const chapterIndex = cardStore.index("chapter");
            const cardsRequest = chapterIndex.getAll(chapterNum);

            cardsRequest.onsuccess = () => {
              const cards = cardsRequest.result;

              this.inMemoryData.currentChapter = {
                chapter: chapterNum,
                title: chaptersRequest.result.find(deck => deck.chapter === chapterNum)?.title || this.getChapterTitle(chapterNum),
              };
              this.inMemoryData.currentDeck = cards;

              if (this.modal?.chapterSets) {
                this.modal.chapterSets.set(chapterNum, cards);
              }

              resolve({
                currentChapter: this.inMemoryData.currentChapter,
                currentDeck: this.inMemoryData.currentDeck,
              });
            };

            cardsRequest.onerror = (error) => {
              console.error("Failed to get cards for chapter:", error);
              reject(error);
            };
          } catch (error) {
            console.error("Error in switch chapter transaction:", error);
            reject(error);
          }
        }
      );
    } catch (error) {
      console.error("Failed to switch active chapter:", error);
      if (this.useFallback) {
        return super.switchActiveChapter(chapterNum);
      }
      throw error;
    }
  }

  getCurrentChapterData() {
    return {
      chapter: this.inMemoryData.currentChapter,

      deck: this.inMemoryData.currentDeck,

      stats: this.getCurrentChapterStats(),

      tags: Array.from(this.inMemoryData.allTags),
    };
  }

  async getAllTags() {
    try {
      const tags = await new Promise((resolve, reject) => {
        const tx = this.dbManager.db.transaction("card_tags", "readonly");

        const req = tx.objectStore("card_tags").getAll();

        req.onsuccess = (e) => {
          const allTags = e.target.result.map((r) => r.tag);

          resolve([...new Set(allTags)]);
        };

        req.onerror = (e) => reject(e.target.error);
      });

      return tags;
    } catch (error) {
      console.error("Failed to get all tags:", error);

      if (this.useFallback) {
        return super.getAllTags();
      }

      return [];
    }
  }

  async getCardsByTag(tag) {
    try {
      const cardIds = await new Promise((resolve, reject) => {
        const tx = this.dbManager.db.transaction("card_tags", "readonly");

        const index = tx.objectStore("card_tags").index("tag");

        const req = index.getAll(IDBKeyRange.only(tag));

        req.onsuccess = (e) => {
          const ids = e.target.result.map((r) => r.card_id);

          resolve(ids);
        };

        req.onerror = (e) => reject(e.target.error);
      });

      const cards = await Promise.all(
        cardIds.map((cardId) => {
          return new Promise((resolve, reject) => {
            const tx = this.dbManager.db.transaction("cards", "readonly");

            const req = tx.objectStore("cards").get(cardId);

            req.onsuccess = (e) => resolve(e.target.result);

            req.onerror = (e) => reject(e.target.error);
          });
        })
      );

      for (let card of cards) {
        card.tags = await new Promise((resolve, reject) => {
          const tx = this.dbManager.db.transaction("card_tags", "readonly");

          const index = tx.objectStore("card_tags").index("card_id");

          const req = index.getAll(IDBKeyRange.only(card.id));

          req.onsuccess = (e) => resolve(e.target.result.map((r) => r.tag));

          req.onerror = (e) => reject(e.target.error);
        });
      }

      return cards;
    } catch (error) {
      console.error("Failed to get cards by tag:", error);

      if (this.useFallback) {
        return super.getCardsByTag(tag);
      }

      return [];
    }
  }

  queueSave() {
    if (!this.currentSaveNotificationId) {
      this.currentSaveNotificationId =
        this.notificationHandler.showLoadingState("Saving...");
    }

    this.saveQueue.push({
      timestamp: Date.now(),
      notificationId: this.currentSaveNotificationId,
    });

    this.debouncedProcessQueue();
  }

  debouncedProcessQueue = this.debounce(() => {
    this.processQueue();
  }, 500);

  async processQueue() {
    if (this.processingQueue || this.saveQueue.length === 0) return;

    this.processingQueue = true;

    this.saveQueue = [];

    try {
      if (!this.currentSaveNotificationId) {
        this.currentSaveNotificationId =
          this.notificationHandler.showLoadingState("Saving...");
      }

      await this.saveToLocalStorage();

      this.notificationHandler.updateNotification(
        this.currentSaveNotificationId,
        "Saved successfully!",
        "success"
      );
    } catch (error) {
      console.error("Failed to process save queue:", error);

      this.notificationHandler.updateNotification(
        this.currentSaveNotificationId,
        "Failed to save",
        "error"
      );
    } finally {
      this.currentSaveNotificationId = null;

      this.processingQueue = false;

      if (this.saveQueue.length > 0) {
        this.debouncedProcessQueue();
      }
    }
  }

  async initializeFromStorage() {
    try {

      let currentChapter = await new Promise((resolve, reject) => {
        const tx = this.dbManager.db.transaction("current_chapter", "readonly");

        const req = tx.objectStore("current_chapter").getAll();

        req.onsuccess = (e) => resolve(e.target.result[0]);

        req.onerror = (e) => reject(e.target.error);
      });

      // Otherwise use the deck marked is_current.
      if (!currentChapter) {
        currentChapter = await new Promise((resolve, reject) => {
            const tx = this.dbManager.db.transaction("chapters", "readonly");
            const req = tx.objectStore("chapters").getAll();
            
            req.onsuccess = (e) => {
                const chapters = e.target.result;
                const active = chapters.find(c => c.is_current === 1);
                resolve(active);
            };
            
            req.onerror = (e) => reject(e.target.error);
        });
      }

      if (currentChapter) {
        this.inMemoryData.currentChapter = currentChapter;

        const cards = await new Promise((resolve, reject) => {
          const tx = this.dbManager.db.transaction("cards", "readonly");

          const index = tx.objectStore("cards").index("chapter");

          const req = index.getAll(IDBKeyRange.only(currentChapter.chapter));

          req.onsuccess = (e) => resolve(e.target.result);

          req.onerror = (e) => reject(e.target.error);
        });

        for (let card of cards) {
          card.tags = await new Promise((resolve, reject) => {
            const tx = this.dbManager.db.transaction("card_tags", "readonly");

            const index = tx.objectStore("card_tags").index("card_id");

            const req = index.getAll(IDBKeyRange.only(card.id));

            req.onsuccess = (e) => resolve(e.target.result.map((r) => r.tag));

            req.onerror = (e) => reject(e.target.error);
          });
        }

        this.inMemoryData.currentDeck = cards;
      }

      const tags = await this.getAllTags();

      this.inMemoryData.allTags = new Set(tags);

      const reviewHistory = await new Promise((resolve, reject) => {
        const tx = this.dbManager.db.transaction("review_history", "readonly");

        const req = tx.objectStore("review_history").getAll();

        req.onsuccess = (e) => {
          const history = e.target.result.reduce((acc, rec) => {
            acc[rec.date] = rec.count;
            return acc;
          }, {});

          resolve(history);
        };

        req.onerror = (e) => reject(e.target.error);
      });

      this.inMemoryData.reviewHistory = reviewHistory;

      if (!this.inMemoryData.currentChapter) {
        await this.initializeDefaultData();
      }

      return {
        currentChapter: this.inMemoryData.currentChapter,

        chapterSets: await this.getAllChapters(),

        flashcards: this.inMemoryData.currentDeck,

        allTags: Array.from(this.inMemoryData.allTags),

        reviewHistory: this.inMemoryData.reviewHistory,

        stats: this.getCurrentChapterStats(),
      };
    } catch (error) {
      console.error("Failed to load from IndexedDB:", error);

      if (this.useFallback) {
        return super.initializeFromStorage();
      }

      this.inMemoryData = {
        currentChapter: null,
        currentDeck: [],
        allTags: new Set(),
        reviewHistory: {},
      };

      return {
        currentChapter: null,
        chapterSets: [],
        flashcards: [],
        allTags: [],
        reviewHistory: {},
      };
    }
  }

  // Merges imported decks into the stored ones in one transaction. An imported
  // card replaces the card with the same ID in the same deck.
  async mergeImportedData(importedData) {
    try {
      importedData = validateFlashcardImport(importedData);
      if (this.useFallback) return super.mergeImportedData(importedData);
      await this.ensureInitialized();

      await this.performTransaction(
        ["chapters", "cards", "card_tags", "current_chapter"],
        "readwrite",
        (tx, resolve, reject) => {
          try {
            importedData.chapter_card_sets.forEach((chapterSet) => {
              const chapterStore = tx.objectStore("chapters");

              // Preserve metadata for chapters that already exist.
              const existing = chapterStore.get(chapterSet.chapter);
              existing.onsuccess = () => {
                const title = chapterSet.title ||
                  (importedData.current_chapter?.chapter === chapterSet.chapter ? importedData.current_chapter.title : null) ||
                  existing.result?.title || this.getChapterTitle(chapterSet.chapter);
                chapterStore.put({ ...existing.result, chapter: chapterSet.chapter, title });
              };

              const cardStore = tx.objectStore("cards");

              const tagStore = tx.objectStore("card_tags");

              chapterSet.cards.forEach((card) => {
                // IDs are global to the card store. A merge may update cards
                // in their own deck, but must never move another deck's card.
                const lookup = cardStore.get(card.id);
                lookup.onsuccess = () => {
                  if (lookup.result && lookup.result.chapter !== chapterSet.chapter) {
                    reject(new Error("An imported card ID belongs to another deck"));
                    return;
                  }
                  try {
                    cardStore.put(card);
                    replaceCardTags(tagStore, card.id, card.tags);
                  } catch (error) { reject(error); }
                };
              });
            });

            if (importedData.current_chapter) {
              const currentStore = tx.objectStore("current_chapter");

              currentStore.clear();

              currentStore.add(importedData.current_chapter);
            }

            tx.oncomplete = () => resolve();
            tx.onabort = () => reject(tx.error || new Error("Flashcard import was aborted"));
          } catch (err) {
            tx.abort();
            reject(err);
          }
        }
      );

      if (this.inMemoryData.currentChapter) {
        await this.switchActiveChapter(
          this.inMemoryData.currentChapter.chapter
        );
      }

      return true;
    } catch (error) {
      console.error("Error merging imported data:", error);

      throw error;
    }
  }

  async updateCard(newCard) {
    if (!this.inMemoryData.currentChapter) {
      console.error("No current chapter selected");

      throw new Error("No current chapter selected");
    }

    try {
      await this.performTransaction(
        ["cards", "card_tags"],
        "readwrite",
        (tx, resolve, reject) => {
          const cardStore = tx.objectStore("cards");

          cardStore.put(newCard);

          const tagStore = tx.objectStore("card_tags");

          replaceCardTags(tagStore, newCard.id, newCard.tags || []);
          for (const tag of newCard.tags || []) this.inMemoryData.allTags.add(tag);

          tx.oncomplete = () => resolve();
        }
      );

      const cardIndex = this.inMemoryData.currentDeck.findIndex(
        (c) => c.id === newCard.id
      );

      if (cardIndex >= 0) {
        this.inMemoryData.currentDeck[cardIndex] = newCard;
      } else {
        this.inMemoryData.currentDeck.push(newCard);
      }

      return {
        currentDeck: this.inMemoryData.currentDeck,

        allTags: Array.from(this.inMemoryData.allTags),

        stats: this.getCurrentChapterStats(),

        currentChapter: this.inMemoryData.currentChapter,
      };
    } catch (error) {
      console.error("Failed to update card:", error);

      throw error;
    }
  }

  async createNewCard(question, answer, tags = []) {
    if (!this.inMemoryData.currentChapter) {
      console.error("No current chapter selected");

      throw new Error("No current chapter selected");
    }

    const newCard = {
      id: crypto.randomUUID(),

      chapter: this.inMemoryData.currentChapter.chapter,

      question,

      answer,

      created: new Date().toISOString(),

      repetitions: 0,

      easeFactor: 2.5,

      interval: 0,

      nextReviewDate: new Date(Date.now() + 24 * 60 * 60 * 1000).toISOString(),

      lastReviewQuality: 0,

      tags,
    };

    try {
      await this.performTransaction(
        ["cards", "card_tags"],
        "readwrite",
        (tx, resolve, reject) => {
          const cardStore = tx.objectStore("cards");

          cardStore.add(newCard);

          if (tags && tags.length > 0) {
            const tagStore = tx.objectStore("card_tags");

            tags.forEach((tag) => {
              putCardTag(tagStore, newCard.id, tag);
            });
          }

          tx.oncomplete = () => resolve();
        }
      );

      this.inMemoryData.currentDeck.push(newCard);

      this.emitDataUpdated && this.emitDataUpdated();

      return newCard;
    } catch (error) {
      console.error("Failed to create new card:", error);

      throw error;
    }
  }

  getCurrentChapterStats() {
    if (!this.inMemoryData.currentDeck) {
      return { total: 0, learned: 0, percentage: 0 };
    }

    const total = this.inMemoryData.currentDeck.length;

    const learned = this.inMemoryData.currentDeck.filter(
      (card) =>
        card.repetitions > 0 &&
        card.nextReviewDate &&
        new Date(card.nextReviewDate) > new Date()
    ).length;

    return {
      total,
      learned,
      percentage: total > 0 ? Math.round((learned / total) * 100) : 0,
    };
  }

  // Drops repeated IDs and repeated question and answer text from the current
  // deck, and deletes the dropped cards from IndexedDB.
  async checkAndPruneDuplicates() {
    const duplicates = { byId: [], byContent: [] };

    const seenIds = new Set();

    const seenContent = new Set();

    const uniqueCards = [];

    this.inMemoryData.currentDeck.forEach((card) => {
      const contentSignature = `${card.question}:${card.answer}`;

      if (seenIds.has(card.id)) {
        duplicates.byId.push(card);
      } else if (seenContent.has(contentSignature)) {
        duplicates.byContent.push(card);
      } else {
        seenIds.add(card.id);

        seenContent.add(contentSignature);

        uniqueCards.push(card);
      }
    });

    if (duplicates.byId.length > 0 || duplicates.byContent.length > 0) {
      await this.performTransaction(
        ["cards", "card_tags"],
        "readwrite",
        (tx, resolve, reject) => {
          const cardStore = tx.objectStore("cards");

          const tagStore = tx.objectStore("card_tags");

          [...duplicates.byId, ...duplicates.byContent].forEach((card) => {
            cardStore.delete(card.id);

            const index = tagStore.index("card_id");

            const req = index.openCursor(IDBKeyRange.only(card.id));

            req.onsuccess = (event) => {
              const cursor = event.target.result;

              if (cursor) {
                tagStore.delete(cursor.primaryKey);

                cursor.continue();
              }
            };
          });

          tx.oncomplete = () => resolve();
        }
      );

      this.inMemoryData.currentDeck = uniqueCards;

      this.dispatchEvent &&
        this.dispatchEvent(
          new CustomEvent("data-updated", {
            detail: {
              type: "duplicates-removed",
              removedCount: {
                byId: duplicates.byId.length,
                byContent: duplicates.byContent.length,
              },
            },
          })
        );
    }

    return {
      uniqueCards,
      duplicates,
      totalRemoved: duplicates.byId.length + duplicates.byContent.length,
    };
  }

  // Returns all stored decks in the import/export format.
  async exportToJSON() {
    await this.ensureInitialized();
    // One read snapshot preserves deck names (including empty decks), card
    // membership and tag associations even while another tab is editing.
    const stores = ["chapters", "cards", "card_tags", "current_chapter"];
    const tx = this.dbManager.db.transaction(stores, "readonly");
    const [chapters, cards, tags, selected] = await Promise.all(stores.map(name =>
      new Promise((resolve, reject) => {
        const request = tx.objectStore(name).getAll();
        request.onsuccess = () => resolve(request.result);
        request.onerror = () => reject(request.error);
      })
    ));
    const decks = new Map(chapters.map(({chapter, title}) => [chapter, {chapter, title, cards: []}]));
    const tagsById = new Map();
    for (const {card_id, tag} of tags) {
      if (!tagsById.has(card_id)) tagsById.set(card_id, new Set());
      tagsById.get(card_id).add(tag);
    }
    for (const card of cards) {
      if (!decks.has(card.chapter)) decks.set(card.chapter, {chapter: card.chapter, cards: []});
      const values = tagsById.get(card.id);
      decks.get(card.chapter).cards.push({...card, tags: values ? [...values] : card.tags || []});
    }
    const active = chapters.find(deck => deck.is_current === 1);
    return {
      chapter_card_sets: Array.from(decks.values()),
      current_chapter: active || selected.find(deck => decks.has(deck.chapter)) || null,
      exported_at: new Date().toISOString(),
    };
  }

  // SQL is not supported. Logs a warning and does nothing.
  async exec(query, params = []) {
    console.warn("exec method is not applicable in IndexedDB implementation");

    return;
  }

  // Throws if the review_history store cannot be read.
  async verifyDatabasePersistence() {
    try {
      await this.ensureInitialized();
      await new Promise((resolve, reject) => {
        const tx = this.dbManager.db.transaction("review_history", "readonly");

        const req = tx.objectStore("review_history").getAll();

        req.onsuccess = (e) => resolve(e.target.result);

        req.onerror = (e) => reject(e.target.error);
      });

      return true;
    } catch (error) {
      console.error("Error verifying database persistence:", error);

      throw error;
    }
  }

  // Creates no deck. Only sets an empty deck 0 in the modal's map.
  async initializeCurrentChapter() {
    try {
      await this.performTransaction(
        ["chapters"],
        "readwrite",
        (tx, resolve, reject) => {
          tx.oncomplete = () => {

            if (this.modal) {
              if (!this.modal.chapterSets) {
                this.modal.chapterSets = new Map();
              }
              this.modal.chapterSets.set(0, []);
            }

            resolve(null);
          };
        }
      );

      return this.inMemoryData.currentChapter;
    } catch (error) {
      console.error("Error initializing current chapter:", error);
      throw error;
    }
  }

  async setCurrentChapter(chapterNumber) {
    try {
      await this.dbManager.performTransaction(
        "chapters",
        "readwrite",
        async (store) => {
          const allChapters = await store.getAll();
          for (const chapter of allChapters) {
            chapter.is_current = 0;
            await store.put(chapter);
          }

          const currentChapter = await store.get(chapterNumber);
          if (currentChapter) {
            currentChapter.is_current = 1;
            await store.put(currentChapter);
          }
        }
      );

      return this.getCurrentChapter();
    } catch (error) {
      console.error("Error setting current chapter:", error);
      throw error;
    }
  }

  async getCurrentChapter() {
    try {
      const currentChapter = await this.dbManager.performTransaction(
        "chapters",
        "readonly",
        async (store) => {
          const chapters = await store.getAll();
          return chapters.find((c) => c.is_current === 1);
        }
      );
      return currentChapter || null;
    } catch (error) {
      console.error("Error getting current chapter:", error);
      return null;
    }
  }

  async addChapter(chapter) {
    try {
        await this.ensureInitialized();
        
        const chapterRecord = {
            chapter: chapter.chapter,
            title: chapter.title || this.getChapterTitle(chapter.chapter),
            is_current: chapter.is_current || 0,
        };
        
        await this.performTransaction("chapters", "readwrite", (tx, resolve, reject) => {
            const store = tx.objectStore("chapters");
            
            if (chapterRecord.is_current === 1) {
                const getAllReq = store.getAll();
                getAllReq.onsuccess = () => {
                    const chapters = getAllReq.result;
                    chapters.forEach((ch) => {
                        if (ch.chapter !== chapterRecord.chapter) {
                            ch.is_current = 0;
                            store.put(ch);
                        }
                    });
                    const request = store.put(chapterRecord);
                    request.onsuccess = () => {
                        resolve();
                    };
                    request.onerror = (event) => {
                        console.error(`Error saving chapter:`, event.target.error);
                        reject(event.target.error);
                    };
                };
                getAllReq.onerror = () => reject(getAllReq.error);
            } else {
                const request = store.put(chapterRecord);
                request.onsuccess = () => {
                    resolve();
                };
                request.onerror = (event) => {
                    console.error(`Error saving chapter:`, event.target.error);
                    reject(event.target.error);
                };
            }
        });
        if (chapterRecord.is_current === 1) {
            await this.dbManager.performTransaction('current_chapter', 'readwrite', (store) => {
                store.clear();
                return store.add({chapter: chapterRecord.chapter, title: chapterRecord.title});
            });
        }
        return true;
    } catch (error) {
        console.error("Error in addChapter:", error);
        // Fall back only if IndexedDB is unavailable.
        if (this.useFallback && !this.dbManager?.db) {
            console.warn("IndexedDB unavailable, falling back to localStorage");
            return super.addChapter(chapter);
        }
        throw error;
    }
  }

  // Returns false on failure instead of throwing.
  async saveInitialDeckAndCards(chapter, cards) {
    if (this.useFallback) {
      return false;
    }

    try {
      await this.performTransaction(
        ["chapters", "current_chapter", "cards", "card_tags"],
        "readwrite",
        (tx, resolve, reject) => {
          if (chapter) {
            const chaptersStore = tx.objectStore("chapters");

            chaptersStore.put({
              chapter: chapter.chapter,
              title: chapter.title,
            });

            const currentStore = tx.objectStore("current_chapter");

            currentStore.clear();

            currentStore.add({
              chapter: chapter.chapter,
              title: chapter.title,
            });
          }

          const cardStore = tx.objectStore("cards");

          const tagStore = tx.objectStore("card_tags");

          cards.forEach((card) => {
            const cardId = card.id || crypto.randomUUID();

            const now = new Date().toISOString();

            const cardRecord = {
              id: cardId,

              chapter: chapter.chapter,

              question: card.question,

              answer: card.answer,

              created: card.created || now,

              repetitions: card.repetitions || 0,

              easeFactor: card.easeFactor || 2.5,

              interval: card.interval || 0,

              nextReviewDate: card.nextReviewDate || now,

              lastReviewQuality: card.lastReviewQuality || 0,

              tags: card.tags || [],
            };

            cardStore.put(cardRecord);

            if (cardRecord.tags && cardRecord.tags.length > 0) {
              cardRecord.tags.forEach((tag) => {
                putCardTag(tagStore, cardId, tag);
              });
            }
          });

          tx.oncomplete = () => resolve();
        }
      );

      return true;
    } catch (error) {
      console.error("Error in saveInitialDeckAndCards:", error);

      return false;
    }
  }

  // Generates cards with the AI service and saves them to the current deck.
  async addFlashcardsFromText(text) {
    const loadingId = this.notificationHandler.showLoadingState(
      "Processing flashcards..."
    );

    try {
      await this.ensureInitialized();
      let chapterInfo = this.inMemoryData.currentChapter;
      if (chapterInfo?.chapter == null) {
        const selected = await this.dbManager.getAll("current_chapter");
        chapterInfo = selected[0] || (await this.dbManager.getAll("chapters"))
          .find(chapter => chapter.is_current === 1);
        if (chapterInfo) this.inMemoryData.currentChapter = chapterInfo;
      }
      if (chapterInfo?.chapter == null) {
        throw new Error("Choose or create a flashcard deck before adding cards.");
      }
      // Keep the destination captured before the model request. Switching decks
      // while generation runs must not move the generated cards elsewhere.
      chapterInfo = { ...chapterInfo };

      let flashcards;

      const duckAI = await DuckAI.getInstance();

      const flashcardsGenerator = duckAI.generateFlashcards(text);

      // The generator may yield text chunks, yield an array of cards, or return one.
      let finalResult = null;
      let accumulatedResponse = '';
      
      for await (const chunk of flashcardsGenerator) {
        
        if (Array.isArray(chunk)) {
          finalResult = chunk;
          break;
        }
        
        if (typeof chunk === 'string') {
          accumulatedResponse += chunk;
        }
      }

      const generatorResult = await flashcardsGenerator.next();
      if (generatorResult.done && generatorResult.value && Array.isArray(generatorResult.value)) {
        finalResult = generatorResult.value;
      }

      if (finalResult) {
        flashcards = finalResult;
      } else {

        let response = accumulatedResponse.trim();
        const fenced = response.match(/^```(?:json)?\s*\n([\s\S]*)\n```$/i);
        if (fenced) response = fenced[1];
        try {
          flashcards = JSON.parse(jsonrepair(response));
        } catch {
          throw new Error("Generated flashcards could not be read. Try again.");
        }
      }

      if (!Array.isArray(flashcards)) {
        throw new Error("Parsed content is not an array");
      }

      const result = await this.processFlashcards(
        flashcards,
        chapterInfo,
        loadingId
      );

      return { success: true, flashcards: result };
    } catch (error) {
      console.error("Failed to add flashcards from text:", error.name);

      this.notificationHandler.updateNotification(
        loadingId,
        "Failed to add flashcards",
        "error"
      );

      throw error;
    }
  }

  async processFlashcards(flashcards, chapterInfo, loadingId) {
    const validated = validateFlashcardImport({ chapter_card_sets: [{
      chapter: chapterInfo.chapter,
      cards: flashcards.map(card => ({ ...card, chapter: chapterInfo.chapter })),
    }] });
    flashcards = validated.chapter_card_sets[0].cards;
    return await this.performTransaction(
      ["cards", "card_tags"],
      "readwrite",
      (tx, resolve, reject) => {
        const cardStore = tx.objectStore("cards");

        const tagStore = tx.objectStore("card_tags");

        const processedCards = [];

        flashcards.forEach((card) => {
          const processedCard = {
            ...card,

            id: crypto.randomUUID(),

            chapter: chapterInfo.chapter,

            tags: ["AI-Generated"],

            created: new Date().toISOString(),

            repetitions: 0,

            easeFactor: 2.5,

            interval: 0,

            nextReviewDate: null,

            reviewHistory: [],
          };

          cardStore.add(processedCard);

          putCardTag(tagStore, processedCard.id, "AI-Generated");

          processedCards.push(processedCard);
        });

        tx.oncomplete = () => {
          const stillSelected = this.inMemoryData.currentChapter?.chapter === chapterInfo.chapter;
          if (stillSelected) this.inMemoryData.currentDeck = [
            ...this.inMemoryData.currentDeck,
            ...processedCards,
          ];

          if (this.modal) {
            if (!this.modal.flashcards) {
              this.modal.flashcards = [];
            }

            if (stillSelected) this.modal.flashcards = [
              ...this.modal.flashcards,
              ...processedCards,
            ];

            if (!this.modal.chapterSets.has(chapterInfo.chapter)) {
              this.modal.chapterSets.set(chapterInfo.chapter, []);
            }

            const chapterCards = this.modal.chapterSets.get(
              chapterInfo.chapter
            );

            this.modal.chapterSets.set(chapterInfo.chapter, [
              ...chapterCards,
              ...processedCards,
            ]);

            requestAnimationFrame(() => {
              this.modal.renderChapters && this.modal.renderChapters();

              this.modal.renderTags && this.modal.renderTags();

              this.modal.uiHandler &&
                this.modal.uiHandler.updateProgress &&
                this.modal.uiHandler.updateProgress();
            });
          }

          this.notificationHandler.updateNotification(
            loadingId,
            "Cards added successfully!",
            "success"
          );

          resolve(processedCards);
        };
      }
    );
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

  // A generic title. Titles chosen by the reader are in the chapters store.
  getChapterTitle(chapter) {
    return `Chapter ${chapter}`;
  }

  async addReviewActivity(date = new Date()) {
    try {
      await this.ensureInitialized();

      const dateStr = date.toISOString().split("T")[0];

      const existingEntries = await this.dbManager.performTransaction(
        "review_history",
        "readonly",
        (store) => {
          return store.get(dateStr);
        }
      );

      if (existingEntries) {
        await this.dbManager.performTransaction(
          "review_history",
          "readwrite",
          (store) => {
            return store.put({
              date: dateStr,
              count: existingEntries.count + 1,
            });
          }
        );
      } else {
        await this.dbManager.performTransaction(
          "review_history",
          "readwrite",
          (store) => {
            return store.add({
              date: dateStr,
              count: 1,
            });
          }
        );
      }

      if (!this.inMemoryData.reviewHistory[dateStr]) {
        this.inMemoryData.reviewHistory[dateStr] = 0;
      }
      this.inMemoryData.reviewHistory[dateStr]++;

      return true;
    } catch (error) {
      console.error("Error updating review activity:", error);
      if (this.useFallback) {
        return super.addReviewActivity(date);
      }
      return false;
    }
  }

  async createInitialDeck() {
    if (this.initialDeck) {
      return null;
    }
    this.initialDeck = true;

    try {
      const currentChapter = {
        chapter: 0,
        title: "Introduction",
        is_current: 1,
      };

      const card = {
        id: crypto.randomUUID(),
        chapter: 0,
        question: "👋 How to Use Spaced Repetition App",
        answer: `# How to Use the Spaced Repetition App

This app helps you learn material by creating flashcards and tracking your progress.

## Key Features

* **Decks:** Each chapter of your textbook can be a separate deck of cards.
* **Cards:**  Each card contains a question or concept to be learned.
* **Progress Tracking**: See total cards, mastered cards and cards needing review.
* **Learning Progress Graph**: See a graph of your learned cards.
* **Review Cards**:  Practice your cards based on a spaced repetition algorithm.
* **Add New Cards:** Create new flashcards to help with memorization.
* **Full Markdown Editor**: Use a full markdown editor to create your cards.
* **Tagging**: Tag your cards to help with organization and filtering by using # : \`#tags\`

## Basic Steps

1. **Create Decks:** The application will create a deck for each chapter, which should happen automatically when you visit. 
2. **Add Cards:** As you study, add a new card for each important fact, concept, or question.
3. **Review Cards:** Periodically review the cards in each deck, making sure to keep up with new cards.
4. **Track Progress**: Look at the learning progress to see what cards are mastered and which are not.
5. **Track Quality**: Look at quality graphs to see how well you are doing in rating your reviews.

#introduction`,
        created: new Date().toISOString(),
        repetitions: 0,
        easeFactor: 2.5,
        interval: 0,
        nextReviewDate: new Date().toISOString(),
        lastReviewQuality: 0,
        chapter_title: "Introduction",
        tags: ["introduction"],
        reviewHistory: [],
      };

      this.inMemoryData.currentChapter = currentChapter;
      this.inMemoryData.currentDeck = [card];
      this.inMemoryData.allTags = new Set(["introduction"]);
      this.inMemoryData.reviewHistory = {
        [card.created.split("T")[0]]: 1,
      };

      const chapterSets = new Map();
      chapterSets.set(0, [card]);

      // Also set directly on the handler.
      this.currentChapter = currentChapter;

      const initialDataset = {
        currentChapter: {
          chapter: currentChapter.chapter,
          title: currentChapter.title,
        },
        chapterSets: chapterSets,
        flashcards: [card],
        allTags: Array.from(this.inMemoryData.allTags),
        reviewHistory: this.inMemoryData.reviewHistory,
      };

      // The stored copy is written in the background.
      this.updateDatabase(currentChapter, card).catch((error) => {
        console.error("Error in background database update:", error);
      });

      return initialDataset;
    } catch (error) {
      console.error("Error creating initial deck:", error);
      return null;
    }
  }

  // Failures are logged, not thrown.
  async updateDatabase(currentChapter, card) {
    try {
      await this.ensureInitialized();

      await Promise.all([
        this.dbManager.performTransaction("chapters", "readwrite", (store) =>
          store.put(currentChapter)
        ),
        this.dbManager.performTransaction("cards", "readwrite", (store) =>
          store.put(card)
        ),
        this.dbManager.performTransaction("card_tags", "readwrite", (store) =>
          putCardTag(store, card.id, "introduction")
        ),
      ]);
    } catch (error) {
      console.error("Background database update failed:", error);
    }
  }

  async loadFromLocalStorage(isNoMessage = false) {
    try {
      await this.ensureInitialized();

      const localStorageChapter = this.getLocalStorageChapter();

      let currentChapter;
      try {
        currentChapter = await this.dbManager.performTransaction(
          "chapters",
          "readwrite",
          (store) => store.getAll()
        );
      } catch (chapterError) {
        console.error("Error loading chapters:", chapterError);
        throw chapterError;
      }

      // A saved deck selection takes priority over legacy page metadata.
      // Never infer the identity of a user deck from a textbook chapter number.
      const selected = currentChapter.find(c => c.is_current === 1)
        || currentChapter.find(c => c.chapter === localStorageChapter?.chapter)
        || currentChapter[0];
      const emptyLibrary = !currentChapter.length;
      currentChapter = selected ? {chapter: selected.chapter, title: selected.title}
        : {chapter: 0, title: "Introduction"};

      this.inMemoryData.currentChapter = currentChapter;
      this.inMemoryData.currentDeck = [];
      this.inMemoryData.allTags = new Set();

      let cards;
      try {
        cards = await this.dbManager.performTransaction(
          "cards",
          "readonly",
          (store) => store.getAll()
        );
      } catch (cardsError) {
        console.error("Error loading cards:", cardsError);
        throw cardsError;
      }

      const tags = await this.dbManager.performTransaction(
        "card_tags",
        "readonly",
        (store) => {
          return store.getAll();
        }
      );

      const chapterMap = new Map();

      cards.forEach((card) => {
        if (!chapterMap.has(card.chapter)) {
          chapterMap.set(card.chapter, []);
        }

        const cardTags = tags
          .filter((t) => t.card_id === card.id)
          .map((t) => t.tag);

        const processedCard = {
          ...card,
          tags: card.tags || [],
          nextReviewDate: card.nextReviewDate
            ? new Date(card.nextReviewDate)
            : null,
        };
        chapterMap.get(card.chapter).push(processedCard);

        if (
          this.inMemoryData.currentChapter &&
          card.chapter === this.inMemoryData.currentChapter.chapter
        ) {
          this.inMemoryData.currentDeck = chapterMap.get(card.chapter);
        }

        cardTags.forEach((tag) => {
          this.inMemoryData.allTags.add(tag);
        });
      });

      const reviewHistory = await this.dbManager.performTransaction(
        "review_history",
        "readonly",
        (store) => {
          return store.getAll();
        }
      );

      this.inMemoryData.reviewHistory = reviewHistory.reduce((acc, review) => {
        acc[review.date] = review.count;
        return acc;
      }, {});

      const returnData = {
        currentChapter: currentChapter,
        chapterSets: chapterMap,
        emptyLibrary: emptyLibrary && cards.length === 0,
        flashcards: cards || [],
        allTags: Array.from(this.inMemoryData.allTags),
        reviewHistory: this.inMemoryData.reviewHistory,
      };

      return returnData;
    } catch (error) {
      console.error("Error in loadFromLocalStorage:", error);
      if (this.useFallback) {
        return super.loadFromLocalStorage();
      }
      return {
        currentChapter: null,
        chapterSets: new Map(),
        flashcards: [],
        allTags: [],
        reviewHistory: {},
      };
    }
  }

  // Deletes the deck, its cards and their tags. The current_chapter store and the
  // deck held in memory do not change, so the caller must select another deck.
  async deleteChapter(chapterNum) {
    const num = Number(chapterNum);
    if (this.useFallback) {
      if (typeof super.deleteChapter === "function") {
        return super.deleteChapter(num);
      }
      return;
    }
    await this.ensureInitialized();
    const cardsInChapter = await new Promise((resolve, reject) => {
      const tx = this.dbManager.db.transaction("cards", "readonly");
      const req = tx.objectStore("cards").index("chapter").getAll(IDBKeyRange.only(num));
      req.onsuccess = (e) => resolve(e.target.result || []);
      req.onerror = (e) => reject(e.target.error);
    });
    const cardIds = cardsInChapter.map((c) => c.id);
    await this.performTransaction(
      ["chapters", "cards", "card_tags"],
      "readwrite",
      (tx, resolve, reject) => {
        try {
          const chapterStore = tx.objectStore("chapters");
          const cardStore = tx.objectStore("cards");
          const tagStore = tx.objectStore("card_tags");
          const tagIndex = tagStore.index("card_id");
          chapterStore.delete(num);
          cardIds.forEach((cardId) => {
            cardStore.delete(cardId);
            const cursorReq = tagIndex.openCursor(IDBKeyRange.only(cardId));
            cursorReq.onsuccess = (event) => {
              const cursor = event.target.result;
              if (cursor) {
                cursor.delete();
                cursor.continue();
              }
            };
          });
          resolve();
        } catch (err) {
          reject(err);
        }
      }
    );
  }

  // Reads the current_chapter key from localStorage, not from IndexedDB.
  getLocalStorageChapter() {
    try {
      const currentChapterData = localStorage.getItem("current_chapter");
      if (!currentChapterData) return null;

      const chapter = JSON.parse(currentChapterData);
      return {
        chapter: chapter.chapter,
        title: chapter.title,
        is_current: 1,
      };
    } catch (error) {
      console.error("Error reading from localStorage:", error);
      return null;
    }
  }
}
