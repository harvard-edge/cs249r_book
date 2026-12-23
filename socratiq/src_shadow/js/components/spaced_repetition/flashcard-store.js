import { jsonrepair } from 'jsonrepair';
import { getDBInstance } from '../../libs/utils/indexDb.js';
import { DuckAI } from '../../libs/agents/duck-ai-cloudflare.js';
import { putCardTag, replaceCardTags } from './utils/card-tag-storage.js';
import { validateFlashcardImport } from './utils/import-validation.js';

// Where earlier versions put the cards made from a quiz. See recoverLocalCards.
const LOCAL_DECKS_KEY = 'chapter_card_sets';

const done = request => new Promise((resolve, reject) => {
  request.onsuccess = () => resolve(request.result);
  request.onerror = () => reject(request.error);
});

// The review_history key for a day, in the reader's time zone.
export function activityDate(date = new Date()) {
  const pad = value => String(value).padStart(2, '0');
  return `${date.getFullYear()}-${pad(date.getMonth() + 1)}-${pad(date.getDate())}`;
}

// Reads and writes flashcards in IndexedDB. It keeps nothing in memory: the
// flashcard window holds the loaded library. Every write is one transaction that
// touches only the cards and decks it names, so a failed write changes nothing.
//
// A deck is {chapter, title}, where chapter is its number. The selected deck is
// marked is_current in the chapters store and copied to current_chapter.
export class FlashcardStore {
  // Runs work(transaction) and resolves with its result once the data is stored.
  // work may await requests on this transaction, but nothing else.
  async transaction(names, mode, work) {
    const manager = await getDBInstance();
    let tx;
    try {
      tx = manager.db.transaction(names, mode);
    } catch (error) {
      // The browser may have closed the connection.
      if (error.name !== 'InvalidStateError') throw error;
      await manager.reconnectDB();
      tx = manager.db.transaction(names, mode);
    }
    return new Promise((resolve, reject) => {
      let result;
      let failure;
      tx.oncomplete = () => resolve(result);
      tx.onabort = () => reject(failure || tx.error || new Error('Flashcard transaction aborted'));
      Promise.resolve().then(() => work(tx)).then(value => { result = value; }, error => {
        failure = error;
        try { tx.abort(); } catch { /* It has already ended. */ }
      });
    });
  }

  // Returns every deck and its cards, in display order. currentChapter is null when
  // there is no deck.
  async loadLibrary() {
    await this.recoverLocalCards();
    return this.transaction(['chapters', 'cards'], 'readonly', async tx => {
      const [chapters, cards] = await Promise.all([
        done(tx.objectStore('chapters').getAll()), done(tx.objectStore('cards').getAll())]);
      const decks = chapters.map(({ chapter, title }) => ({ chapter, title: title || `Deck ${chapter}` }));
      const chapterSets = new Map(decks.map(deck => [deck.chapter, []]));
      for (const card of cards) {
        if (!chapterSets.has(card.chapter)) {
          chapterSets.set(card.chapter, []);
          decks.push({ chapter: card.chapter, title: `Deck ${card.chapter}` });
        }
        chapterSets.get(card.chapter).push(card);
      }
      // Cards that the reader has moved have a position. The rest follow by age.
      const place = card => card.position ?? Infinity;
      const age = card => Date.parse(card.created) || 0;
      for (const set of chapterSets.values()) {
        set.sort((a, b) => place(a) === place(b) ? age(a) - age(b) : place(a) - place(b));
      }
      const selected = chapters.find(deck => deck.is_current === 1);
      return { decks, chapterSets, currentChapter: decks.find(deck => deck.chapter === selected?.chapter) || decks[0] || null };
    });
  }

  // Makes the deck current, creating it if needed.
  async selectDeck(deck) {
    return this.transaction(['chapters', 'current_chapter'], 'readwrite', tx => this.#select(tx, deck));
  }

  async #select(tx, { chapter, title }) {
    const chapters = tx.objectStore('chapters');
    const stored = await done(chapters.getAll());
    for (const deck of stored) {
      if (deck.is_current === 1 && deck.chapter !== chapter) chapters.put({ ...deck, is_current: 0 });
    }
    const existing = stored.find(deck => deck.chapter === chapter);
    const record = { ...existing, chapter, title: existing?.title || title || `Deck ${chapter}`, is_current: 1 };
    chapters.put(record);
    const current = tx.objectStore('current_chapter');
    const previous = await done(current.get(chapter));
    current.clear();
    current.put({ ...previous, chapter, title: record.title });
  }

  // Adds or updates cards. Stored fields that a card omits are kept. A deck that
  // is passed and not stored yet is created and selected. Throws if a card's ID belongs to another deck.
  async saveCards(cards, deck = null) {
    const now = new Date().toISOString();
    return this.transaction(['chapters', 'current_chapter', 'cards', 'card_tags'], 'readwrite', async tx => {
      if (deck && !await done(tx.objectStore('chapters').get(deck.chapter))) await this.#select(tx, deck);
      const cardStore = tx.objectStore('cards');
      for (const card of cards) {
        const existing = await done(cardStore.get(card.id));
        if (existing && existing.chapter !== card.chapter) throw new Error('The card ID belongs to another deck');
        const tags = [...new Set(card.tags ?? existing?.tags ?? [])];
        cardStore.put({ ...existing, ...card, tags, created: card.created || existing?.created || now });
        replaceCardTags(tx.objectStore('card_tags'), card.id, tags);
      }
    });
  }

  async deleteCard(id) {
    return this.transaction(['cards', 'card_tags'], 'readwrite', tx => {
      tx.objectStore('cards').delete(id);
      replaceCardTags(tx.objectStore('card_tags'), id, []);
    });
  }

  // Deletes a deck and its cards. If it was selected, another deck becomes current.
  async deleteDeck(chapter) {
    return this.transaction(['chapters', 'current_chapter', 'cards', 'card_tags'], 'readwrite', async tx => {
      const ids = await done(tx.objectStore('cards').index('chapter').getAllKeys(IDBKeyRange.only(chapter)));
      for (const id of ids) {
        tx.objectStore('cards').delete(id);
        replaceCardTags(tx.objectStore('card_tags'), id, []);
      }
      const chapters = tx.objectStore('chapters');
      chapters.delete(chapter);
      const remaining = await done(chapters.getAll());
      const next = remaining.find(deck => deck.is_current === 1) || remaining[0];
      if (next) await this.#select(tx, next);
      else tx.objectStore('current_chapter').clear();
    });
  }

  // Counts one review for the day. The activity view shows these counts.
  async countReview(date = new Date()) {
    const key = activityDate(date);
    return this.transaction('review_history', 'readwrite', async tx => {
      const store = tx.objectStore('review_history');
      const existing = await done(store.get(key));
      store.put({ ...existing, date: key, count: (existing?.count || 0) + 1 });
    });
  }

  // Returns the number of reviews by date.
  async reviewActivity() {
    return this.transaction('review_history', 'readonly', async tx => Object.fromEntries(
      (await done(tx.objectStore('review_history').getAll())).map(({ date, count }) => [date, count])));
  }

  // Merges imported decks into the stored ones. An imported card replaces the card
  // with the same ID in the same deck. The selected deck changes only if there was none.
  async mergeImportedData(importedData) {
    const { chapter_card_sets: sets, current_chapter: current } = validateFlashcardImport(importedData);
    return this.transaction(['chapters', 'current_chapter', 'cards', 'card_tags'], 'readwrite', async tx => {
      const chapters = tx.objectStore('chapters');
      const cardStore = tx.objectStore('cards');
      const hadDecks = await done(chapters.count()) > 0;
      for (const set of sets) {
        const existing = await done(chapters.get(set.chapter));
        const title = set.title || existing?.title ||
          (current?.chapter === set.chapter && current.title) || `Deck ${set.chapter}`;
        chapters.put({ ...existing, chapter: set.chapter, title, is_current: existing?.is_current || 0 });
        for (const card of set.cards) {
          const stored = await done(cardStore.get(card.id));
          if (stored && stored.chapter !== set.chapter) throw new Error('An imported card ID belongs to another deck');
          cardStore.put(card);
          replaceCardTags(tx.objectStore('card_tags'), card.id, card.tags);
        }
      }
      const selected = sets.find(set => set.chapter === current?.chapter) || sets[0];
      if (!hadDecks && selected) await this.#select(tx, selected);
    });
  }

  // Returns all stored decks in the import/export format.
  async exportToJSON() {
    return this.transaction(['chapters', 'cards', 'card_tags'], 'readonly', async tx => {
      const [chapters, cards, tags] = await Promise.all(['chapters', 'cards', 'card_tags']
        .map(name => done(tx.objectStore(name).getAll())));
      const decks = new Map(chapters.map(({ chapter, title }) => [chapter, { chapter, title, cards: [] }]));
      const tagsById = new Map();
      for (const { card_id, tag } of tags) {
        if (!tagsById.has(card_id)) tagsById.set(card_id, new Set());
        tagsById.get(card_id).add(tag);
      }
      for (const card of cards) {
        if (!decks.has(card.chapter)) decks.set(card.chapter, { chapter: card.chapter, cards: [] });
        decks.get(card.chapter).cards.push({ ...card, tags: [...(tagsById.get(card.id) || card.tags || [])] });
      }
      return {
        chapter_card_sets: [...decks.values()],
        current_chapter: chapters.find(deck => deck.is_current === 1) || null,
        exported_at: new Date().toISOString(),
      };
    });
  }

  // Asks the AI service for cards about the text and adds them to the deck. Returns
  // the new cards.
  async addCardsFromText(text, deck) {
    let generated = '';
    for await (const chunk of (await DuckAI.getInstance()).generateFlashcards(text)) generated += chunk;
    generated = generated.trim().replace(/^```(?:json)?\s*\n([\s\S]*)\n```$/i, '$1');
    let drafts;
    try { drafts = JSON.parse(jsonrepair(generated)); } catch { /* Reported below. */ }
    if (!Array.isArray(drafts)) throw new Error('Generated flashcards could not be read. Try again.');

    const [set] = validateFlashcardImport({ chapter_card_sets: [{ chapter: deck.chapter,
      cards: drafts.map(draft => ({ question: draft?.question, answer: draft?.answer })) }] }).chapter_card_sets;
    const cards = set.cards.map(card => ({ ...card, tags: ['AI-Generated'], created: new Date().toISOString() }));
    await this.saveCards(cards, deck);
    return cards;
  }

  // Before 0.4.0 the flashcard button on a quiz saved to local storage,
  // which the flashcard window never read. Moves those cards into the database. A
  // card whose ID is already stored is left alone.
  async recoverLocalCards() {
    let sets;
    try {
      const saved = localStorage.getItem(LOCAL_DECKS_KEY);
      if (!saved) return;
      sets = validateFlashcardImport({ chapter_card_sets: JSON.parse(saved) }).chapter_card_sets;
    } catch (error) {
      console.warn('Could not read the flashcards in local storage:', error);
      return;
    }
    await this.transaction(['chapters', 'cards', 'card_tags'], 'readwrite', async tx => {
      for (const set of sets) {
        const missing = [];
        for (const card of set.cards) {
          if (!await done(tx.objectStore('cards').get(card.id))) missing.push(card);
        }
        if (!missing.length) continue;
        if (!await done(tx.objectStore('chapters').get(set.chapter))) {
          tx.objectStore('chapters').put({ chapter: set.chapter, title: 'Cards from quizzes', is_current: 0 });
        }
        for (const card of missing) {
          tx.objectStore('cards').put(card);
          for (const tag of new Set(card.tags)) putCardTag(tx.objectStore('card_tags'), card.id, tag);
        }
      }
    });
    localStorage.removeItem(LOCAL_DECKS_KEY);
  }
}
