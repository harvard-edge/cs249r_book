import { jsonrepair } from 'jsonrepair';
import { getDBInstance } from '../../libs/utils/indexDb.js';
import { DuckAI } from '../../libs/agents/duck-ai-cloudflare.js';
import { putCardTag, replaceCardTags } from './utils/card-tag-storage.js';
import { validateFlashcardImport } from './utils/import-validation.js';
import { FlashCard } from './spaced-repetition.js';

// Where earlier versions put the cards made from a quiz. See recoverLocalCards.
const LOCAL_DECKS_KEY = 'chapter_card_sets';

const done = request => new Promise((resolve, reject) => {
  request.onsuccess = () => resolve(request.result);
  request.onerror = () => reject(request.error);
});

// Every stored card with its tags. Some earlier versions wrote tags only to the
// card_tags store, so both places count.
async function readCards(tx) {
  const [cards, rows] = await Promise.all([
    done(tx.objectStore('cards').getAll()), done(tx.objectStore('card_tags').getAll())]);
  const tagsById = new Map();
  for (const { card_id: id, tag } of rows) tagsById.set(id, [...(tagsById.get(id) || []), tag]);
  return cards.map(card => ({
    ...card, tags: [...new Set([...(Array.isArray(card.tags) ? card.tags : []), ...(tagsById.get(card.id) || [])])],
  }));
}

// The review_history key for a day, in the reader's time zone.
export function activityDate(date = new Date()) {
  const pad = value => String(value).padStart(2, '0');
  return `${date.getFullYear()}-${pad(date.getMonth() + 1)}-${pad(date.getDate())}`;
}

// Reads and writes flashcards in IndexedDB. It keeps nothing in memory: the
// flashcard window holds the loaded library. Every write is one transaction that
// touches only the cards and decks it names, so a failed write changes nothing.
// Another tab may have changed or deleted a card since this one loaded it. An update
// therefore starts from the stored card, changes only the fields it is about, and
// fails if the card is gone.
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
    return this.transaction(['chapters', 'current_chapter', 'cards', 'card_tags'], 'readonly', async tx => {
      const [chapters, current, cards] = await Promise.all([
        done(tx.objectStore('chapters').getAll()), done(tx.objectStore('current_chapter').getAll()), readCards(tx)]);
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
      // Some earlier versions recorded the selected deck only in current_chapter.
      const selected = chapters.find(deck => deck.is_current === 1) || current[0];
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

  // Adds new cards. The deck is created and selected if it is not stored yet. With
  // onlyIfEmpty, nothing is added once any deck exists.
  async addCards(cards, deck, { onlyIfEmpty = false } = {}) {
    return this.transaction(['chapters', 'current_chapter', 'cards', 'card_tags'], 'readwrite', async tx => {
      const chapters = tx.objectStore('chapters');
      if (onlyIfEmpty && await done(chapters.count())) return;
      if (!await done(chapters.get(deck.chapter))) await this.#select(tx, deck);
      for (const card of cards) {
        const tags = [...new Set(card.tags ?? [])];
        tx.objectStore('cards').add({ ...card, chapter: deck.chapter, tags });
        replaceCardTags(tx.objectStore('card_tags'), card.id, tags);
      }
    });
  }

  // Changes the given fields of a stored card.
  async updateCard(id, fields) {
    return this.transaction('cards', 'readwrite', tx => this.#update(tx, id, () => fields));
  }

  async #update(tx, id, change) {
    const cards = tx.objectStore('cards');
    const stored = await done(cards.get(id));
    if (!stored) throw new Error('The card has been deleted');
    const fields = change(stored);
    cards.put({ ...stored, ...fields });
    return fields;
  }

  // Applies one rating to the stored card and counts it for the day. Resolves with
  // the new schedule.
  async rateCard(id, quality, date = new Date()) {
    return this.transaction(['cards', 'review_history'], 'readwrite', async tx => {
      const schedule = await this.#update(tx, id, stored => {
        const card = FlashCard.fromData(stored);
        card.review(quality);
        const { repetitions, easeFactor, interval, nextReviewDate, reviewHistory, lastReviewQuality } = card;
        return { repetitions, easeFactor, interval, nextReviewDate, reviewHistory, lastReviewQuality };
      });
      // The activity view shows these counts.
      const days = tx.objectStore('review_history');
      const key = activityDate(date);
      const day = await done(days.get(key));
      days.put({ ...day, date: key, count: (day?.count || 0) + 1 });
      return schedule;
    });
  }

  // Stores the order of a deck, given its card IDs. Cards deleted meanwhile are skipped.
  async saveOrder(ids) {
    return this.transaction('cards', 'readwrite', async tx => {
      const cards = tx.objectStore('cards');
      for (const [position, id] of ids.entries()) {
        const stored = await done(cards.get(id));
        if (stored) cards.put({ ...stored, position });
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

  // Returns all stored decks in the import/export format, ready for JSON. Cards from
  // earlier versions are tidied, so that the import accepts the file.
  async exportToJSON() {
    return this.transaction(['chapters', 'cards', 'card_tags'], 'readonly', async tx => {
      const [chapters, cards] = await Promise.all([done(tx.objectStore('chapters').getAll()), readCards(tx)]);
      const named = ({ chapter, title }) => ({ chapter, title: title || `Deck ${chapter}` });
      const decks = new Map(chapters.map(deck => [deck.chapter, { ...named(deck), cards: [] }]));
      for (const card of cards) {
        if (!decks.has(card.chapter)) decks.set(card.chapter, { ...named(card), title: `Deck ${card.chapter}`, cards: [] });
        decks.get(card.chapter).cards.push(FlashCard.fromData(card));
      }
      const current = chapters.find(deck => deck.is_current === 1);
      return JSON.parse(JSON.stringify({
        chapter_card_sets: [...decks.values()],
        current_chapter: current ? { ...current, ...named(current) } : null,
        exported_at: new Date().toISOString(),
      }));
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
    if (!Array.isArray(drafts) || !drafts.length) throw new Error('The answer contained no flashcards');

    const [set] = validateFlashcardImport({ chapter_card_sets: [{ chapter: deck.chapter,
      cards: drafts.map(draft => ({ question: draft?.question, answer: draft?.answer })) }] }).chapter_card_sets;
    const cards = set.cards.map(card => ({ ...card, tags: ['AI-Generated'], created: new Date().toISOString() }));
    await this.addCards(cards, deck);
    return cards;
  }

  // Before 0.4.0 the flashcard button on a quiz saved to local storage,
  // which the flashcard window never read. Moves those decks into the database. A
  // card whose ID is already stored is left alone, and one that cannot be read stays
  // in local storage.
  async recoverLocalCards() {
    let saved;
    try {
      saved = JSON.parse(localStorage.getItem(LOCAL_DECKS_KEY));
    } catch (error) {
      console.warn('Could not read the flashcards in local storage:', error);
    }
    if (!Array.isArray(saved)) return;
    const readable = [];
    const unreadable = [];
    for (const set of saved) {
      const chapter = set?.chapter;
      const cards = [];
      const rest = [];
      for (const [index, card] of (Array.isArray(set?.cards) ? set.cards : []).entries()) {
        try {
          // A fixed ID, so that two tabs do not both add the card.
          const tidy = JSON.parse(JSON.stringify(FlashCard.fromData({ ...card, id: card.id ?? `recovered-${chapter}-${index}`, chapter })));
          cards.push(...validateFlashcardImport({ chapter_card_sets: [{ chapter, cards: [tidy] }] }).chapter_card_sets[0].cards);
        } catch { rest.push(card); }
      }
      if (cards.length || (set?.title && Number.isSafeInteger(chapter))) readable.push({ chapter, title: set.title, cards });
      if (rest.length) unreadable.push({ ...set, cards: rest });
    }
    if (readable.length) await this.transaction(['chapters', 'cards', 'card_tags'], 'readwrite', async tx => {
      const chapters = tx.objectStore('chapters');
      const store = tx.objectStore('cards');
      for (const { chapter, title, cards } of readable) {
        const missing = [];
        for (const card of cards) {
          if (!await done(store.get(card.id))) missing.push(card);
        }
        if ((missing.length || title) && !await done(chapters.get(chapter))) {
          chapters.put({ chapter, title: title ? String(title) : 'Cards from quizzes', is_current: 0 });
        }
        for (const card of missing) {
          store.put(card);
          for (const tag of card.tags) putCardTag(tx.objectStore('card_tags'), card.id, tag);
        }
      }
    });
    try {
      if (unreadable.length) localStorage.setItem(LOCAL_DECKS_KEY, JSON.stringify(unreadable));
      else localStorage.removeItem(LOCAL_DECKS_KEY);
    } catch (error) {
      console.warn('Could not clear the flashcards in local storage:', error);
    }
  }
}
