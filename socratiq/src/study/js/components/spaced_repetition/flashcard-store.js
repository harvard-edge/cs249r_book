import { jsonrepair } from 'jsonrepair';
import { getDBInstance } from '../../libs/utils/indexDb.js';
import { DuckAI } from '../../libs/agents/duck-ai-cloudflare.js';
import { putCardTag, replaceCardTags } from './utils/card-tag-storage.js';
import { deckNumber, validateFlashcardImport } from './utils/import-validation.js';
import { FlashCard } from './spaced-repetition.js';

// Where earlier versions put the cards made from a quiz. See recoverLocalCards.
const LOCAL_DECKS_KEY = 'chapter_card_sets';
// Where they put the names of those decks.
const LOCAL_NAMES_KEY = 'chapter_progress_data';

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

// The selected deck. Some earlier versions recorded it only in current_chapter.
const selectedOf = (chapters, current) => chapters.find(deck => deck.is_current === 1) || current[0];

const needsNumber = ({ chapter }) => typeof chapter === 'string' && deckNumber(chapter) !== null;

// True if stored already holds everything in card: its deck, text, tags and reviews.
function holdsCard(stored, card) {
  const list = value => (Array.isArray(value) ? value : []);
  const text = review => JSON.stringify(Object.entries(review ?? {}).sort(([a], [b]) => (a < b ? -1 : 1)));
  const reviews = list(stored.reviewHistory).map(text);
  // Each stored review counts once, so a review that is there twice stays twice.
  const holdsReview = review => {
    const index = reviews.indexOf(text(review));
    if (index >= 0) reviews.splice(index, 1);
    return index >= 0;
  };
  return deckNumber(stored.chapter) === card.chapter && stored.question === card.question && stored.answer === card.answer
    && card.tags.every(tag => list(stored.tags).includes(tag)) && card.reviewHistory.every(holdsReview);
}

// Reads JSON from local storage. Returns null if there is none or it cannot be read.
function readLocal(key) {
  try {
    return JSON.parse(localStorage.getItem(key));
  } catch (error) {
    console.warn(`Could not read ${key} in local storage:`, error);
    return null;
  }
}

// The review_history key for a day, in the reader's time zone.
function activityDate(date = new Date()) {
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
    // In this order, so that recovered cards join a deck whose number was text.
    await this.numberDecks();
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
      const place = card => (Number.isFinite(card.position) ? card.position : Infinity);
      const age = card => Date.parse(card.created) || 0;
      for (const set of chapterSets.values()) {
        set.sort((a, b) => place(a) === place(b) ? age(a) - age(b) : place(a) - place(b));
      }
      const selected = selectedOf(chapters, current);
      return { decks, chapterSets, currentChapter: decks.find(deck => deck.chapter === selected?.chapter) || decks[0] || null };
    });
  }

  async createDeck(deck) {
    return this.transaction(['chapters', 'current_chapter'], 'readwrite', tx => this.#select(tx, deck));
  }

  // Makes a stored deck current. One that another tab has deleted is not created again.
  async selectDeck(deck) {
    return this.transaction(['chapters', 'current_chapter'], 'readwrite', async tx => {
      if (await done(tx.objectStore('chapters').get(deck.chapter))) await this.#select(tx, deck);
    });
  }

  // Makes the deck current, creating it if needed.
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
  // onlyIfEmpty, nothing is added once any deck exists. Returns whether cards were added.
  async addCards(cards, deck, { onlyIfEmpty = false } = {}) {
    return this.transaction(['chapters', 'current_chapter', 'cards', 'card_tags'], 'readwrite', async tx => {
      const chapters = tx.objectStore('chapters');
      if (onlyIfEmpty && await done(chapters.count())) return false;
      if (!await done(chapters.get(deck.chapter))) await this.#select(tx, deck);
      for (const card of cards) {
        const tags = [...new Set(card.tags ?? [])];
        tx.objectStore('cards').add({ ...card, chapter: deck.chapter, tags });
        replaceCardTags(tx.objectStore('card_tags'), card.id, tags);
      }
      return true;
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
    return this.transaction(['chapters', 'current_chapter', 'cards', 'card_tags'], 'readonly', async tx => {
      const [chapters, currentRows, cards] = await Promise.all([
        done(tx.objectStore('chapters').getAll()), done(tx.objectStore('current_chapter').getAll()), readCards(tx)]);
      const named = ({ chapter, title }) => ({ chapter, title: title || `Deck ${chapter}` });
      const decks = new Map(chapters.map(deck => [deck.chapter, { ...named(deck), cards: [] }]));
      for (const card of cards) {
        if (!decks.has(card.chapter)) decks.set(card.chapter, { ...named(card), title: `Deck ${card.chapter}`, cards: [] });
        decks.get(card.chapter).cards.push(FlashCard.fromData(card));
      }
      const current = selectedOf(chapters, currentRows);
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

  // Some earlier versions stored deck numbers as text, which the database keeps apart
  // from the same number. Rewrites them as numbers.
  async numberDecks() {
    const names = ['chapters', 'current_chapter', 'cards'];
    const found = await this.transaction(names, 'readonly', async tx =>
      (await Promise.all(names.map(name => done(tx.objectStore(name).getAll())))).flat().some(needsNumber));
    if (!found) return;
    await this.transaction(names, 'readwrite', async tx => {
      for (const name of ['chapters', 'current_chapter']) {
        const store = tx.objectStore(name);
        for (const row of (await done(store.getAll())).filter(needsNumber)) {
          const chapter = deckNumber(row.chapter);
          const existing = await done(store.get(chapter));
          store.delete(row.chapter);
          const merged = { ...row, ...existing, chapter };
          // The reader may have selected either copy.
          if (row.is_current === 1) merged.is_current = 1;
          store.put(merged);
        }
      }
      const cards = tx.objectStore('cards');
      for (const card of (await done(cards.getAll())).filter(needsNumber)) {
        cards.put({ ...card, chapter: deckNumber(card.chapter) });
      }
    });
  }

  // Before 0.4.0 the flashcard button on a quiz saved to local storage, which the
  // flashcard window never read. Moves those decks into the database. What cannot be
  // read stays in local storage.
  async recoverLocalCards() {
    while (true) {
      let before;
      try { before = localStorage.getItem(LOCAL_DECKS_KEY); } catch { return; }
      if (before === null) return;
      const saved = readLocal(LOCAL_DECKS_KEY);
      if (!Array.isArray(saved)) return;
      const { decks, unreadable } = this.#readLocalDecks(saved);
      if (decks.length) await this.#storeLocalDecks(decks);
      try {
        // A tab with an earlier version may have saved another card meanwhile.
        if (localStorage.getItem(LOCAL_DECKS_KEY) !== before) continue;
        if (unreadable.length) localStorage.setItem(LOCAL_DECKS_KEY, JSON.stringify(unreadable));
        else localStorage.removeItem(LOCAL_DECKS_KEY);
      } catch (error) {
        console.warn('Could not clear the flashcards in local storage:', error);
      }
      return;
    }
  }

  // Splits the saved decks into those that can be stored and the rest.
  #readLocalDecks(saved) {
    const names = readLocal(LOCAL_NAMES_KEY);
    const decks = [];
    const unreadable = [];
    for (const set of saved) {
      const chapter = deckNumber(set?.chapter);
      if (chapter === null || !Array.isArray(set.cards)) {
        unreadable.push(set);
        continue;
      }
      const cards = [];
      const rest = [];
      for (const [index, card] of set.cards.entries()) {
        try {
          if (typeof card.question !== 'string' || typeof card.answer !== 'string') throw new Error('Not a card');
          // A fixed ID, so that two tabs do not both add the card.
          const tidy = JSON.parse(JSON.stringify(FlashCard.fromData({ ...card, id: card.id ?? `recovered-${chapter}-${index}`, chapter })));
          cards.push(...validateFlashcardImport({ chapter_card_sets: [{ chapter, cards: [tidy] }] }).chapter_card_sets[0].cards);
        } catch { rest.push(card); }
      }
      // Every chapter that a reader visited got an entry. Without cards or a title of
      // its own, there is nothing to keep.
      if (cards.length || set.title) {
        const name = set.title || (Array.isArray(names) && names.find(row => deckNumber(row?.chapter) === chapter)?.title);
        decks.push({ chapter, title: String(name || 'Cards from quizzes'), cards });
      }
      if (rest.length) {
        // The database has the title now. Without it here, this entry does not bring
        // the deck back after the reader has deleted it.
        const { title, ...untitled } = set;
        unreadable.push({ ...untitled, cards: rest });
      }
    }
    return { decks, unreadable };
  }

  async #storeLocalDecks(decks) {
    await this.transaction(['chapters', 'cards', 'card_tags'], 'readwrite', async tx => {
      const chapters = tx.objectStore('chapters');
      const store = tx.objectStore('cards');
      for (const { chapter, title, cards } of decks) {
        if (!await done(chapters.get(chapter))) chapters.put({ chapter, title, is_current: 0 });
        for (const card of cards) {
          // Another card can have the same ID. Both are kept.
          let id = card.id;
          let stored = await done(store.get(id));
          for (let copy = 1; stored && !holdsCard(stored, card); copy++) {
            // An import accepts IDs of up to 256 characters.
            id = `${String(card.id).slice(0, 200)}-recovered-${copy}`;
            stored = await done(store.get(id));
          }
          if (stored) continue;
          store.put({ ...card, id });
          for (const tag of card.tags) putCardTag(tx.objectStore('card_tags'), id, tag);
        }
      }
    });
  }
}
