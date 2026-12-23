// The flashcard window in a real browser, over constructed decks in IndexedDB.
import test from 'node:test';
import assert from 'node:assert/strict';
import {createServer} from 'vite';
import {fileURLToPath} from 'node:url';
import {expect} from '@playwright/test';
import {testBrowser} from './study-test-browser.mjs';

const card = (id, chapter, question, answer = `Constructed answer for ${id}`, tags = []) =>
  ({id, chapter, question, answer, tags, repetitions: 0, easeFactor: 2.5, interval: 0,
    nextReviewDate: null, reviewHistory: [], created: `2026-01-01T00:00:0${id.length % 10}.000Z`});
const library = {
  chapters: [
    {chapter: 11, title: 'Constructed memory deck', is_current: 1},
    {chapter: 22, title: 'Constructed network deck', is_current: 0},
  ],
  cards: [
    card('a', 11, 'Constructed cache question', undefined, ['shared']),
    card('bb', 11, 'Constructed paging question'),
    card('ccc', 22, 'Constructed latency question', undefined, ['shared']),
    card('dddd', 22, 'Constructed bandwidth question'),
  ],
};

test('flashcard window', {timeout: 180000, concurrency: 4}, async t => {
  const server = await createServer({
    configFile: fileURLToPath(new URL('../vite.config.dev.mjs', import.meta.url)),
    server: {port: 0, open: false}, logLevel: 'error',
  });
  await server.listen();
  const origin = new URL(server.resolvedUrls.local[0]).origin;
  let browser;
  t.after(async () => { await browser?.close(); await server.close(); });
  browser = await testBrowser.launch();

  const readStore = (page, name) => page.evaluate(async name => {
    const {getDBInstance} = await import('/js/libs/utils/indexDb.js');
    return (await getDBInstance()).getAll(name);
  }, name);
  const storedCard = async (page, id) => (await readStore(page, 'cards')).find(row => row.id === id);

  // Each case has its own browser profile, so several can run at once.
  const cases = [];
  const check = (name, run, {data = library, local = {}} = {}) => cases.push([name, async () => {
    const context = await browser.newContext({viewport: {width: 1280, height: 900}});
    const firstPage = await context.newPage(), page = firstPage;
    const errors = [];
    // WebKit reports an error if a page is left while it still imports a module.
    let leaving = false;
    context.on('weberror', error => {
      const {message} = error.error();
      if (!(leaving && /Importing a module script failed/.test(message))) errors.push(message);
    });
    context.on('dialog', dialog => dialog.accept());
    await page.route('**/api/socratiq/**', route => route.abort());
    await page.route('**/blank', route => route.fulfill({contentType: 'text/html', body: '<!doctype html><title>Constructed flashcard library</title>'}));
    try {
      await page.goto(`${origin}/blank`);
      await page.evaluate(async ({data, local}) => {
        const {getDBInstance} = await import('/js/libs/utils/indexDb.js');
        const {putCardTag} = await import('/js/components/spaced_repetition/utils/card-tag-storage.js');
        const db = await getDBInstance();
        for (const row of data.chapters) await db.put('chapters', row);
        for (const row of data.cards) {
          await db.put('cards', row);
          for (const tag of row.tags) await db.performTransaction('card_tags', 'readwrite', store => putCardTag(store, row.id, tag));
        }
        for (const [key, value] of Object.entries(local)) localStorage.setItem(key, JSON.stringify(value));
      }, {data, local});
      const open = async (page = firstPage) => {
        leaving = true;
        await page.goto(`${origin}/test_website/encryption_textbook/index.html`, {waitUntil: 'commit'});
        leaving = false;
        await page.waitForLoadState();
        await page.locator('#flashcards-button').waitFor({state: 'attached', timeout: 60000});
        await page.locator('#newDeckBtn').waitFor({state: 'attached', timeout: 60000});
        await page.locator('#flashcards-button').evaluate(button => button.click());
        await expect(page.locator('#newDeckBtn')).toBeVisible();
      };
      await open();
      await run({page, open});
      assert.deepEqual(errors, []);
    } finally { await context.close(); }
  }]);
  const deck = (page, number) => page.locator(`#chapterList button[data-chapter="${number}"]:not([data-card-index])`);
  const listed = (page, text) => page.locator('#chapterList button[data-card-index]').filter({hasText: text});
  const grid = (page, text) => page.locator('#flashcardList').getByText(text, {exact: true});
  const dialogText = page => page.locator('#cardReviewModal #reviewContent');
  const swapFirstTwo = page => page.evaluate(() => {
    const root = document.querySelector('#widget-chat-container').shadowRoot;
    const [first, second] = root.querySelectorAll('#flashcardList [data-card-index]');
    const dataTransfer = new DataTransfer();
    first.dispatchEvent(new DragEvent('dragstart', {bubbles: true, dataTransfer}));
    second.dispatchEvent(new DragEvent('drop', {bubbles: true, cancelable: true, dataTransfer}));
  });
  const rate = (page, name) => page.locator('#cardReviewModal').getByRole('button', {name, exact: true}).click();

  check('switching decks keeps every deck name and card', async ({page, open}) => {
    await deck(page, 22).click();
    await expect(grid(page, 'Constructed latency question')).toBeVisible();
    await deck(page, 11).click();
    await expect(grid(page, 'Constructed cache question')).toBeVisible();
    await deck(page, 22).click();
    await page.locator('#showAddCard').click();
    await page.locator('#questionEditor [contenteditable=true]').pressSequentially('Constructed added question');
    await page.locator('#answerEditor [contenteditable=true]').pressSequentially('Constructed added answer');
    await page.locator('#saveCard').click();
    await expect(grid(page, 'Constructed added question')).toBeVisible();
    await open();
    await expect(deck(page, 11)).toContainText('Constructed memory deck');
    await expect(deck(page, 22)).toContainText('Constructed network deck');
    assert.deepEqual((await readStore(page, 'chapters')).map(row => [row.title, row.is_current]),
      [['Constructed memory deck', 0], ['Constructed network deck', 1]]);
    assert.equal((await readStore(page, 'cards')).length, library.cards.length + 1);
  });

  check('a rating and an edit made in the tag view reach the real card', async ({page, open}) => {
    await page.locator('#tagList [data-tag="shared"]').click();
    await expect(grid(page, 'Constructed cache question')).toBeVisible();
    await expect(grid(page, 'Constructed latency question')).toBeVisible();
    await expect(grid(page, 'Constructed paging question')).toHaveCount(0);
    const tile = page.locator('#flashcardList [data-card-index]').filter({hasText: 'Constructed latency question'});
    await tile.getByRole('button', {name: 'Good', exact: true}).click();
    await expect.poll(async () => (await storedCard(page, 'ccc')).repetitions).toBe(1);
    const editor = page.locator('#flashcardList [data-card-index]').filter({hasText: 'Constructed cache question'}).locator('[contenteditable=true]').first();
    await editor.click();
    await editor.press('ControlOrMeta+End');
    await editor.pressSequentially(' edited');
    await expect.poll(async () => (await storedCard(page, 'a')).question).toBe('Constructed cache question edited');
    await open();
    assert.deepEqual((await readStore(page, 'chapters')).map(row => row.chapter), [11, 22]);
    assert.equal((await storedCard(page, 'ccc')).chapter, 22);
    assert.equal((await storedCard(page, 'a')).repetitions, 0);
  });

  check('the review dialog opens and rates the card on screen', async ({page, open}) => {
    await page.locator('#startReview').click();
    await expect(dialogText(page)).toContainText('Constructed cache question');
    await page.locator('#nextCardBtn').click();
    await expect(dialogText(page)).toContainText('Constructed paging question');
    await rate(page, 'Good');
    await expect.poll(async () => (await storedCard(page, 'bb')).repetitions).toBe(1);
    assert.equal((await storedCard(page, 'a')).repetitions, 0);
    await page.locator('#prevCardBtn').click();
    await rate(page, 'Memorized');
    await expect.poll(async () => (await storedCard(page, 'a')).lastReviewQuality).toBe(5);
    assert.equal((await storedCard(page, 'bb')).lastReviewQuality, 3);
    await page.locator('#nextCardBtn').click();
    await expect(page.locator('#cardReviewModal').getByRole('button', {name: 'Good', exact: true})).toHaveAttribute('aria-pressed', 'true');
    await page.locator('#closeReviewModal').click();
    await deck(page, 22).click();
    await listed(page, 'Constructed bandwidth question').click();
    await expect(dialogText(page)).toContainText('Constructed bandwidth question');
    await page.locator('#closeReviewModal').click();
    await open();
    await page.locator('#startReview').click();
    await expect(dialogText(page)).toContainText('Constructed latency question');
  });

  check('a rating stays after the window is closed and opened again', async ({page}) => {
    await page.locator('#startReview').click();
    await rate(page, 'Hard');
    await expect.poll(async () => (await storedCard(page, 'a')).lastReviewQuality).toBe(2);
    await page.locator('#closeReviewModal').click();
    await page.locator('#closeModal_sr').click();
    await page.locator('#flashcards-button').evaluate(button => button.click());
    await page.locator('#startReview').click();
    await expect(page.locator('#cardReviewModal').getByRole('button', {name: 'Hard', exact: true})).toHaveAttribute('aria-pressed', 'true');
  });

  // Types at the end of a question in the grid.
  const type = async (page, question, text) => {
    const editor = page.locator('#flashcardList [data-card-index]').filter({hasText: question}).locator('[contenteditable=true]').first();
    await editor.click();
    await editor.press('ControlOrMeta+End');
    await editor.pressSequentially(text);
  };
  const tile = (page, question) => page.locator('#flashcardList [data-card-index]').filter({hasText: question});

  check('two tabs keep each other\'s ratings and edits, and a deleted card stays deleted', async ({page, open}) => {
    const second = await page.context().newPage();
    await open(second);
    await tile(page, 'Constructed cache question').getByRole('button', {name: 'Good', exact: true}).click();
    await expect.poll(async () => (await storedCard(page, 'a')).repetitions).toBe(1);
    await type(second, 'Constructed cache question', ' edited');
    await expect.poll(async () => (await storedCard(page, 'a')).question).toBe('Constructed cache question edited');
    assert.equal((await storedCard(page, 'a')).reviewHistory.length, 1);
    await tile(page, 'Constructed cache question').getByRole('button', {name: 'Hard', exact: true}).click();
    await expect.poll(async () => (await storedCard(page, 'a')).reviewHistory.length).toBe(2);
    assert.equal((await storedCard(page, 'a')).question, 'Constructed cache question edited');
    await tile(second, 'Constructed paging question').locator('.delete-card-btn').click();
    await expect.poll(async () => await storedCard(page, 'bb')).toBe(undefined);
    await tile(page, 'Constructed paging question').getByRole('button', {name: 'Good', exact: true}).click();
    await expect(page.getByText('The rating could not be saved')).toBeVisible();
    await type(page, 'Constructed paging question', '!');
    await expect(page.getByText('This change could not be saved')).toBeVisible();
    assert.equal(await storedCard(page, 'bb'), undefined);
  });

  check('tags that only the card_tags store has are shown and kept', async ({page, open}) => {
    await page.evaluate(async () => {
      const {getDBInstance} = await import('/js/libs/utils/indexDb.js');
      await (await getDBInstance()).put('card_tags', {id: 'bb_older', card_id: 'bb', tag: 'older'});
    });
    await open();
    await expect(page.locator('#tagList [data-tag="older"]')).toBeVisible();
    await tile(page, 'Constructed paging question').getByRole('button', {name: 'Good', exact: true}).click();
    await expect.poll(async () => (await storedCard(page, 'bb')).repetitions).toBe(1);
    await open();
    await expect(page.locator('#tagList [data-tag="older"]')).toBeVisible();
  });

  const odd = [
    {id: 'odd', chapter: 11, question: 'Constructed odd question', answer: 'Constructed odd answer', lastRating: 3, easeFactor: '2.5', repetitions: undefined, interval: NaN, reviewHistory: 'none', tags: 'none', nextReviewDate: 1700000000000},
    {id: 'odder', chapter: 11, question: 'Constructed odder question', answer: null, reviewHistory: [null, {date: 'never', quality: 3}, {date: '2026-01-01T00:00:00.000Z', quality: 3}], tags: ['odd', 'odd', '', 7]},
  ];
  check('odd cards from earlier versions load, can be rated and survive a backup', async ({page}) => {
    await expect(grid(page, 'Constructed odder question')).toBeVisible();
    await page.evaluate(async rows => {
      const {getDBInstance} = await import('/js/libs/utils/indexDb.js');
      for (const row of rows) await (await getDBInstance()).put('cards', row);
    }, odd);
    await page.locator('#flashcards-button').evaluate(button => button.click());
    await expect(grid(page, 'Constructed odd question')).toBeVisible();
    await tile(page, 'Constructed odd question').getByRole('button', {name: 'Good', exact: true}).click();
    await expect.poll(async () => (await storedCard(page, 'odd')).lastReviewQuality).toBe(3);
    const card = await storedCard(page, 'odd');
    assert.deepEqual([card.repetitions, card.interval, card.reviewHistory.length], [1, 3, 1]);
    const restored = await page.evaluate(async () => {
      const {FlashcardStore} = await import('/js/components/spaced_repetition/flashcard-store.js');
      const store = new FlashcardStore();
      const backup = await store.exportToJSON();
      await store.mergeImportedData(backup);
      return backup.chapter_card_sets.find(set => set.chapter === 11);
    });
    assert.deepEqual([restored.title, restored.cards.length], ['Deck 11', 2]);
  }, {data: {chapters: [{chapter: 11, is_current: 1}], cards: [card('odder', 11, 'Constructed odder question')]}});

  check('an edit or a move that cannot be saved is undone', async ({page}) => {
    const order = async () => (await page.locator('#chapterList button[data-chapter="11"][data-card-index]').allTextContents()).map(text => text.trim());
    const before = await order();
    await page.evaluate(() => {
      IDBObjectStore.prototype.put = function() { throw new Error('Constructed write failure'); };
    });
    await type(page, 'Constructed cache question', '!');
    await expect(page.getByText('This change could not be saved')).toBeVisible();
    await expect(grid(page, 'Constructed cache question')).toBeVisible();
    await swapFirstTwo(page);
    await expect(page.getByText('The new order could not be saved')).toBeVisible();
    assert.deepEqual(await order(), before);
  });

  check('the selected deck is found in the older store', async ({page, open}) => {
    await page.evaluate(async () => {
      const {getDBInstance} = await import('/js/libs/utils/indexDb.js');
      const db = await getDBInstance();
      await db.put('chapters', {chapter: 11, title: 'Constructed memory deck'});
      await db.put('current_chapter', {chapter: 22, title: 'Constructed network deck'});
      await db.delete('current_chapter', 11);
    });
    await open();
    await expect(grid(page, 'Constructed latency question')).toBeVisible();
  });

  check('a rating in the review dialog shows in the grid after the library was read again', async ({page}) => {
    await page.locator('#startReview').click();
    await expect(dialogText(page)).toContainText('Constructed cache question');
    await page.locator('#flashcards-button').evaluate(button => button.click());
    await page.waitForTimeout(300);
    await rate(page, 'Good');
    await page.locator('#closeReviewModal').click();
    await expect(tile(page, 'Constructed cache question').getByRole('button', {name: 'Good', exact: true})).toHaveAttribute('aria-pressed', 'true');
  });

  check('a rating that cannot be saved is undone and reported', async ({page}) => {
    await page.locator('#startReview').click();
    await page.evaluate(() => {
      const put = IDBObjectStore.prototype.put;
      window.restorePut = () => { IDBObjectStore.prototype.put = put; };
      IDBObjectStore.prototype.put = function(...args) {
        if (this.name === 'cards') throw new Error('Constructed write failure');
        return put.apply(this, args);
      };
    });
    await rate(page, 'Good');
    await expect(page.getByText('The rating could not be saved')).toBeVisible();
    await expect(page.locator('#cardReviewModal').getByRole('button', {name: 'Good', exact: true})).toHaveAttribute('aria-pressed', 'false');
    await page.evaluate(() => window.restorePut());
    await rate(page, 'Good');
    await expect.poll(async () => (await storedCard(page, 'a')).reviewHistory.length).toBe(1);
    assert.equal((await storedCard(page, 'a')).repetitions, 1);
  });

  const markup = name => `Constructed ${name} "><img src="data:," onerror="window.injected='${name}'">`;
  check('imported names, questions and tags are shown as text', async ({page}) => {
    await expect(deck(page, 5)).toContainText(markup('title'));
    await expect(listed(page, markup('question'))).toHaveCount(1);
    await expect(page.locator('#tagList')).toContainText(markup('tag'));
    await page.locator('#tagList button').click();
    await expect(page.locator('#flashcardList')).toContainText(markup('tag'));
    await page.locator('#sidebarSearch').click();
    await page.locator('#cardSearchInput').fill('question');
    await expect(page.locator('#searchResults')).toContainText(markup('question'));
    assert.equal(await page.locator('#spacedRepetitionModal img:not(.cm-widgetBuffer), #searchModal img').count(), 0);
    assert.equal(await page.evaluate(() => window.injected), undefined);
  }, {data: {chapters: [{chapter: 5, title: markup('title'), is_current: 1}], cards: [card('m', 5, markup('question'), 'Constructed answer', [markup('tag')])]}});

  const twins = {chapters: library.chapters, cards: [...library.cards, card('twin-one', 11, 'Constructed twin'), card('twin-two', 11, 'Constructed twin', 'Constructed answer for twin-one')]};
  check('two cards with the same text both survive a save', async ({page}) => {
    await page.locator('#startReview').click();
    await rate(page, 'Good');
    await expect.poll(async () => (await storedCard(page, 'a')).repetitions).toBe(1);
    assert.equal((await readStore(page, 'cards')).length, twins.cards.length);
    await expect(listed(page, 'Constructed twin')).toHaveCount(2);
  }, {data: twins});

  check('a deleted deck stays deleted and the next deck keeps its name', async ({page, open}) => {
    await deck(page, 11).hover();
    await page.locator('[data-delete-chapter="11"]').click();
    await expect(deck(page, 11)).toHaveCount(0);
    await expect(grid(page, 'Constructed latency question')).toBeVisible();
    await page.locator('#startReview').click();
    await rate(page, 'Good');
    await expect.poll(async () => (await storedCard(page, 'ccc')).repetitions).toBe(1);
    await page.locator('#closeReviewModal').click();
    await open();
    await expect(deck(page, 11)).toHaveCount(0);
    await expect(deck(page, 22)).toContainText('Constructed network deck');
    assert.deepEqual((await readStore(page, 'chapters')).map(row => [row.chapter, row.title, row.is_current]), [[22, 'Constructed network deck', 1]]);
    assert.deepEqual((await readStore(page, 'cards')).map(row => row.id).sort(), ['ccc', 'dddd']);
  });

  check('an empty library offers a deck to add the first card to', async ({page, open}) => {
    await page.locator('#showAddCard').click();
    await page.locator('#questionEditor [contenteditable=true]').pressSequentially('Constructed first question');
    await page.locator('#answerEditor [contenteditable=true]').pressSequentially('Constructed first answer');
    await page.locator('#saveCard').click();
    await expect(grid(page, 'Constructed first question')).toBeVisible();
    await open();
    await expect(grid(page, 'Constructed first question')).toBeVisible();
  }, {data: {chapters: [], cards: []}});

  check('the filter shows only matches, or a message when there are none', async ({page}) => {
    await page.locator('#dashboardSearch').fill('paging');
    await expect(grid(page, 'Constructed cache question')).toBeHidden();
    await expect(grid(page, 'Constructed paging question')).toBeVisible();
    await page.locator('#dashboardSearch').fill('zzzzqqqq');
    await expect(page.getByText('No cards match your search')).toBeVisible();
    await expect(grid(page, 'Constructed paging question')).toBeHidden();
    await page.locator('#dashboardSearch').fill('');
    await expect(grid(page, 'Constructed cache question')).toBeVisible();
    await expect(page.getByText('No cards match your search')).toHaveCount(0);
  });

  check('search opens a card from another deck', async ({page}) => {
    await page.locator('#sidebarSearch').click();
    await page.locator('#cardSearchInput').fill('bandwidth');
    await page.locator('#searchResults button').first().click();
    await expect(dialogText(page)).toContainText('Constructed bandwidth question');
  });

  check('Escape closes one layer at a time', async ({page}) => {
    const window = page.locator('#sr-modal-content_inner');
    await page.locator('#showAddCard').click();
    await page.keyboard.press('Escape');
    await expect(page.locator('#addCardForm')).toBeHidden();
    await expect(window).toBeVisible();
    await page.locator('#startReview').click();
    await page.keyboard.press('Escape');
    await expect(page.locator('#cardReviewModal')).toHaveCount(0);
    await expect(window).toBeVisible();
    for (let round = 0; round < 2; round++) {
      await page.locator('#newDeckBtn').click();
      await expect(page.locator('#deckNameInput')).toBeVisible();
      await page.keyboard.press('Escape');
      await expect(page.locator('#deckNameInput')).toHaveCount(0);
      await expect(window).toBeVisible();
    }
    await page.locator('#sr-download-btn').click();
    await page.keyboard.press('Escape');
    await expect(page.locator('.format-dialog')).toHaveCount(0);
    await expect(window).toBeVisible();
    await page.keyboard.press('Escape');
    await expect(window).toBeHidden();
    await page.locator('#flashcards-button').evaluate(button => button.click());
    await expect(window).toBeVisible();
    await page.keyboard.press('Escape');
    await expect(window).toBeHidden();
  });

  check('a new deck cannot take the name of an existing one', async ({page}) => {
    await page.locator('#newDeckBtn').click();
    await page.locator('#deckNameInput').fill('constructed NETWORK deck');
    await expect(page.locator('#deckNameError')).toHaveText('A deck with this name already exists');
    await expect(page.locator('#createDeck')).toBeDisabled();
  });

  check('the activity view counts reviews, not visits', async ({page}) => {
    await page.locator('#startReview').click();
    await rate(page, 'Good');
    await expect.poll(async () => (await storedCard(page, 'a')).repetitions).toBe(1);
    await page.locator('#closeReviewModal').click();
    await page.locator('#showViz').click();
    await page.locator('#viewHeatmap').click();
    await expect(page.locator('#visualization-container rect.day title').filter({hasText: /\n1 reviews?$/})).toHaveCount(1);
  });

  check('a dragged card keeps its new place', async ({page, open}) => {
    const order = async () => (await page.locator('#chapterList button[data-chapter="11"][data-card-index]').allTextContents()).map(text => text.trim());
    await expect(grid(page, 'Constructed cache question')).toBeVisible();
    const before = await order();
    await swapFirstTwo(page);
    await expect.poll(order).toEqual([...before].reverse());
    await page.waitForTimeout(300);
    await open();
    await expect.poll(order).toEqual([...before].reverse());
  });

  check('sharing sends the open deck as text, not the whole library', async ({page}) => {
    const link = await page.evaluate(async () => {
      let href = '';
      HTMLAnchorElement.prototype.click = function() { href = this.href; };
      document.querySelector('#widget-chat-container').shadowRoot.querySelector('#sr-share-btn').click();
      for (let wait = 0; wait < 100 && !href; wait++) await new Promise(resolve => setTimeout(resolve, 20));
      return href;
    });
    const mail = decodeURIComponent(link);
    assert.match(mail, /^mailto:/);
    assert.match(mail, /Constructed memory deck/);
    assert.match(mail, /Constructed cache question[\s\S]*Constructed answer for a/);
    assert.doesNotMatch(mail, /latency|network|easeFactor/);
  });

  const unreadable = [null, {}, 'corrupt', {front: 'Q', back: 'A'}, {question: 'Constructed question only'}];
  check('recovered decks keep their names, and a card that cannot be read stays where it is', async ({page}) => {
    await expect(deck(page, 33)).toContainText('Constructed named deck');
    await expect(deck(page, 44)).toContainText('Constructed empty deck');
    const kept = await page.evaluate(() => JSON.parse(localStorage.getItem('chapter_card_sets')));
    assert.deepEqual(kept, [{chapter: 33, cards: unreadable}, {chapter: 55, cards: {broken: true}}]);
    const cards = await readStore(page, 'cards');
    for (const question of ['Constructed card without an ID', 'Constructed second list']) assert.ok(cards.some(row => row.question === question), question);
    assert.ok(cards.every(row => row.question));
    // This deck had its name in another key.
    await expect(deck(page, 66)).toContainText('Constructed chapter name');
    await expect(deck(page, 77)).toHaveCount(0);
    // The unreadable rest does not bring back a deck that the reader deletes.
    const left = await page.evaluate(async () => {
      const {FlashcardStore} = await import('/js/components/spaced_repetition/flashcard-store.js');
      const store = new FlashcardStore();
      await store.deleteDeck(33);
      return (await store.loadLibrary()).decks.map(deck => deck.chapter);
    });
    assert.ok(!left.includes(33) && left.includes(44));
  }, {local: {chapter_card_sets: [
    {chapter: 33, title: 'Constructed named deck', cards: [{question: 'Constructed card without an ID', answer: 'Constructed answer', tags: null, reviewHistory: null}, ...unreadable]},
    {chapter: 44, title: 'Constructed empty deck', cards: []},
    {chapter: 33, cards: [{question: 'Constructed second list', answer: 'Constructed answer'}]},
    {chapter: 55, cards: {broken: true}},
    {chapter: '66', cards: [{question: 'Constructed chapter card', answer: 'Constructed answer'}]},
    {chapter: 77, cards: []},
  ], chapter_progress_data: [{chapter: 66, title: 'Constructed chapter name'}]}});

  check('a card saved by an older tab during recovery is recovered too', async ({page}) => {
    await page.evaluate(async () => {
      const {FlashcardStore} = await import('/js/components/spaced_repetition/flashcard-store.js');
      const save = (...cards) => localStorage.setItem('chapter_card_sets', JSON.stringify([{chapter: 5, cards: cards.map(id => ({id, question: `Constructed ${id}`, answer: 'A'}))}]));
      save('first');
      const store = new FlashcardStore(), run = store.transaction;
      store.transaction = async function(...args) {
        store.transaction = run;
        const result = await run.apply(store, args);
        save('first', 'second');
        return result;
      };
      await store.recoverLocalCards();
    });
    assert.deepEqual((await readStore(page, 'cards')).filter(row => row.chapter === 5).map(row => row.id).sort(), ['first', 'second']);
    assert.equal(await page.evaluate(() => localStorage.getItem('chapter_card_sets')), null);
  });

  check('decks whose number was stored as text join the numbered ones', async ({page}) => {
    await expect(deck(page, 11)).toHaveCount(1);
    await deck(page, 11).click();
    await expect(grid(page, 'Constructed cache question')).toBeVisible();
    await expect(grid(page, 'Constructed text deck question')).toBeVisible();
    await expect(deck(page, 88)).toContainText('Constructed text deck');
    const rows = [...await readStore(page, 'chapters'), ...await readStore(page, 'cards')];
    assert.ok(rows.every(row => typeof row.chapter === 'number'));
  }, {data: {
    chapters: [...library.chapters, {chapter: '11', title: 'Constructed copy', is_current: 0}, {chapter: '88', title: 'Constructed text deck', is_current: 0}],
    cards: [...library.cards, card('text', '11', 'Constructed text deck question')],
  }});

  check('a recovered card joins a deck stored under a text number, which keeps its name and selection', async ({page}) => {
    const [row] = (await readStore(page, 'chapters')).filter(row => row.chapter === 12);
    assert.deepEqual(row, {chapter: 12, title: 'Constructed text name', is_current: 1});
    await expect(grid(page, 'Constructed local question')).toBeVisible();
  }, {data: {chapters: [{chapter: '12', title: 'Constructed text name', is_current: 1}], cards: []},
    local: {chapter_card_sets: [{chapter: 12, cards: [{question: 'Constructed local question', answer: 'A'}]}]}});

  check('recovery keeps a card that differs from the stored one only in deck, tags or reviews', async ({page}) => {
    // The odd field is valid JSON that breaks code which turns it into text.
    const review = {date: '2026-01-02T00:00:00.000Z', quality: 3, note: {toString: null}};
    const result = await page.evaluate(async review => {
      const {FlashcardStore} = await import('/js/components/spaced_repetition/flashcard-store.js');
      const {validateFlashcardImport} = await import('/js/components/spaced_repetition/utils/import-validation.js');
      const store = new FlashcardStore(), id = 'x'.repeat(256), text = {question: 'Constructed twin', answer: 'A'};
      const recover = async (chapter, card) => {
        localStorage.setItem('chapter_card_sets', JSON.stringify([{chapter, cards: [{id, ...text, ...card}]}]));
        await store.recoverLocalCards();
      };
      await recover(71, {});
      await recover(72, {reviewHistory: [review]});
      await recover(71, {reviewHistory: [review]});
      // Each differs from the cards before it in one way only.
      await recover(71, {reviewHistory: [{...review, quality: 5}]});
      await recover(71, {reviewHistory: [{...review, interval: 6}]});
      await recover(71, {reviewHistory: [review, review]});
      await recover(71, {tags: ['constructed']});
      // Nothing new, so nothing is added.
      await recover(71, {});
      await recover(72, {reviewHistory: [review]});
      const backup = await store.exportToJSON();
      validateFlashcardImport(JSON.parse(JSON.stringify(backup)));
      return backup.chapter_card_sets.flatMap(set => set.cards).filter(card => card.question === text.question)
        .map(card => [card.chapter, card.tags.length, ...card.reviewHistory.map(row => `${row.quality}/${row.interval ?? ''}`)].join(' ')).sort();
    }, review);
    assert.deepEqual(result, ['71 0', '71 0 3/', '71 0 3/ 3/', '71 0 3/6', '71 0 5/', '71 1', '72 0 3/']);
  });

  check('a backup keeps a selection that only current_chapter holds', async ({page}) => {
    const selected = await page.evaluate(async () => {
      const {FlashcardStore} = await import('/js/components/spaced_repetition/flashcard-store.js');
      const {getDBInstance} = await import('/js/libs/utils/indexDb.js');
      const db = await getDBInstance();
      for (const row of await db.getAll('chapters')) await db.put('chapters', {...row, is_current: 0});
      await new Promise(resolve => {
        const tx = db.db.transaction('current_chapter', 'readwrite');
        tx.objectStore('current_chapter').clear();
        tx.objectStore('current_chapter').put({chapter: 22, title: 'Constructed network deck'});
        tx.oncomplete = resolve;
      });
      return (await new FlashcardStore().exportToJSON()).current_chapter?.chapter;
    });
    assert.equal(selected, 22);
  });

  check('selecting a deck that another tab deleted does not bring it back', async ({page}) => {
    await page.evaluate(async () => {
      const {FlashcardStore} = await import('/js/components/spaced_repetition/flashcard-store.js');
      const store = new FlashcardStore();
      await store.deleteDeck(22);
      await store.selectDeck({chapter: 22, title: 'Constructed network deck'});
    });
    assert.deepEqual((await readStore(page, 'chapters')).map(row => row.chapter), [11]);
  });

  check('deleting the last card with a tag leaves the tag view', async ({page}) => {
    const state = await page.evaluate(async () => {
      const {SpacedRepetitionModal} = await import('/js/components/spaced_repetition/spaced-repetition-modal-handler.js');
      const modal = SpacedRepetitionModal.instance;
      modal.showTag('single');
      await modal.confirmDeleteCard(modal.visibleCards()[0]);
      return [modal.tag, modal.visibleCards().length];
    });
    assert.deepEqual(state, [null, 2]);
  }, {data: {...library, cards: [...library.cards, card('eeeee', 22, 'Constructed tagged question', undefined, ['single'])]}});

  // Puts the quiz buttons on a constructed quiz and presses the flashcard one.
  const quizFlashcards = page => page.evaluate(async () => {
    const {DuckAI} = await import('/js/libs/agents/duck-ai-cloudflare.js');
    const {createButtonGroup} = await import('/js/components/quiz/create_quiz_button_grp.js');
    DuckAI.getInstance = async () => ({async *generateFlashcards() { yield '[{"question":"Constructed quiz question","answer":"Constructed quiz answer"}]'; }});
    const root = document.querySelector('#widget-chat-container').shadowRoot;
    const quiz = document.createElement('div');
    quiz.className = 'socratiq-quiz';
    quiz.textContent = 'Constructed quiz text';
    quiz.append(createButtonGroup(root));
    root.append(quiz);
    quiz.querySelector('#sr-btn-group').click();
    for (let wait = 0; wait < 200; wait++) {
      const message = root.querySelector('.popover-socratiq')?.textContent;
      if (message) return message;
      await new Promise(resolve => setTimeout(resolve, 20));
    }
    return '';
  });
  check('quiz flashcards go to the selected deck', async ({page, open}) => {
    assert.equal(await quizFlashcards(page), 'Created 1 flashcard!');
    const made = (await readStore(page, 'cards')).find(row => row.question === 'Constructed quiz question');
    assert.equal(made?.chapter, 11);
    await open();
    await expect(grid(page, 'Constructed quiz question')).toBeVisible();
  });
  check('quiz flashcards create the first deck when there is none', async ({page, open}) => {
    assert.equal(await quizFlashcards(page), 'Created 1 flashcard!');
    await open();
    await expect(grid(page, 'Constructed quiz question')).toBeVisible();
    assert.deepEqual((await readStore(page, 'chapters')).map(row => [row.title, row.is_current]), [['Introduction', 1]]);
  }, {data: {chapters: [], cards: []}});

  // Earlier versions saved quiz cards in local storage, where nothing showed them.
  const stranded = [{chapter: 0, cards: [
    {id: 'stranded', question: 'Constructed stranded question', answer: 'Constructed stranded answer', tags: ['AI-Generated'], created: '2026-02-01T00:00:00.000Z', repetitions: 0, easeFactor: 2.5, interval: 0, nextReviewDate: null, reviewHistory: []},
    {id: 'a', question: 'Constructed outdated copy', answer: 'Constructed outdated answer', tags: []},
  ]}];
  check('cards left in local storage by earlier versions are recovered once', async ({page, open}) => {
    await expect(deck(page, 0)).toBeVisible();
    await deck(page, 0).click();
    await expect(grid(page, 'Constructed stranded question')).toBeVisible();
    assert.equal((await storedCard(page, 'a')).question, 'Constructed cache question');
    // The other card with this ID is kept as well.
    assert.equal((await storedCard(page, 'a-recovered-1')).question, 'Constructed outdated copy');
    await deck(page, 0).hover();
    await page.locator('[data-delete-chapter="0"]').click();
    await expect(deck(page, 0)).toHaveCount(0);
    await open();
    await expect(deck(page, 11)).toBeVisible();
    await expect(deck(page, 0)).toHaveCount(0);
  }, {local: {chapter_card_sets: stranded, current_chapter: {chapter: 0, title: 'Introduction'}}});

  await Promise.all(cases.map(([name, run]) => t.test(name, run)));
});
