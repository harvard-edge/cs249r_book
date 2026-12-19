import test from 'node:test';
import assert from 'node:assert/strict';
import {createServer} from 'vite';
import {fileURLToPath} from 'node:url';
import {testBrowser} from './legacy-test-browser.mjs';

test('flashcard exports, imports, active selections and starter cards preserve user decks', {timeout: 60000}, async t => {
  const port = Number(process.env.STUDY_DECK_PORT || 4268);
  const origin = 'http://127.0.0.1:' + port;
  const server = await createServer({
    configFile:fileURLToPath(new URL('../vite.config.dev.mjs',import.meta.url)),
    server:{host:'127.0.0.1',port,strictPort:true,open:false},logLevel:'error'
  });
  t.after(() => server.close());
  await server.listen();
  const browser = await testBrowser.launch();
  t.after(() => browser.close());
  const page = await browser.newPage();
  await page.route('**/01_introduction.html', route => route.fulfill({contentType:'text/html',body:'<!doctype html><main><h2>Introduction</h2></main>'}));
  await page.goto(origin + '/vol1/01_introduction/01_introduction.html');
  const summary = await page.evaluate(async () => {
    const {formatProgressSummary} = await import('/js/components/progressReport/progressReport.js');
    return formatProgressSummary({'Chapter 1 (/vol1/)':[{}],'Chapter 1 (/vol2/)':[{},{}]});
  });
  assert.ok(summary.includes('Chapter 1 (/vol1/) — 1 attempt'));
  assert.ok(summary.includes('Chapter 1 (/vol2/) — 2 attempts'));
  assert.doesNotMatch(summary,/remaining chapters/i);
  const result = await page.evaluate(async () => {
    const {getDBInstance} = await import('/js/libs/utils/indexDb.js');
    const {SpacedRepetitionIndexDBHandler: Handler} = await import('/js/components/spaced_repetition/handlers/spaced-repetition-indexdb.js');
    const {SpacedRepetitionModal: Modal} = await import('/js/components/spaced_repetition/spaced-repetition-modal-handler.js');
    const db = await getDBInstance();
    const handler = Object.assign(Object.create(Handler.prototype), {
      dbManager: db, inMemoryData: {currentDeck: [], allTags: new Set()}, useFallback: false,
      ensureInitialized: async () => true
    });
    const modal = {
      immediateUpdate() {}, uiHandler:{updateProgress() {}}, storageHandler:handler,
      questionEditor:{update(){}}, answerEditor:{update(){}}, shadowRoot:{querySelector(){return null;}},
      extractTags: () => [], chapterSets:new Map()
    };
    const starters = [];
    for (const volume of ['vol1','vol2']) {
      history.replaceState({}, '', '/' + volume + '/01_introduction/01_introduction.html');
      const initial = {currentChapter:{chapter:0}, chapterSets:new Map(), immediateUpdate(){},
        storageHandler:{inMemoryData:{}, saveToLocalStorage:async()=>true}};
      Modal.prototype.seedStarterChapterCardsIfNeeded.call(initial);
      starters.push(initial.currentChapter);
    }
    const empty = {chapter:5555, title:'My empty deck', is_current:1};
    await db.put('chapters', empty);
    await db.put('chapters', {chapter:1111,title:'Old deck', is_current:0});
    await db.put('cards', {chapter:1111,id:'old',question:'Old',answer:'Answer',tags:['one']});
    handler.inMemoryData.currentDeck = [{id:'stale'}];
    const loaded = await handler.loadFromLocalStorage(true);
    Object.assign(modal, loaded);
    const selection = [loaded.emptyLibrary, handler.inMemoryData.currentDeck.length];
    Modal.prototype.seedStarterChapterCardsIfNeeded.call(modal);
    const before = await handler.exportToJSON();
    const deck = [];
    modal.chapterSets.set(empty.chapter,deck);
    handler.inMemoryData.currentDeck = deck;
    await Modal.prototype.saveNewCard.call(modal,'New','Answer');
    const after = await handler.exportToJSON();
    let rejected = false;
    try {
      await handler.mergeImportedData({chapter_card_sets:[{chapter:5555,title:'Wrong target',cards:[
        {id:'early',question:'New',answer:'New'}, {id:'old',question:'Changed',answer:'Changed'}
      ]}]});
    } catch { rejected = true; }
    const final = await handler.exportToJSON();
    return {starters,selection,before,after,rejected,final};
  });
  assert.match(result.starters[0].title,/Vol\. 1/);
  assert.match(result.starters[1].title,/Vol\. 2/);
  assert.notEqual(result.starters[0].chapter,result.starters[1].chapter);
  assert.deepEqual(result.selection,[false,0]);
  assert.deepEqual(result.before.chapter_card_sets.map(d=>[d.title,d.cards.length]),[['Old deck',1],['My empty deck',0]]);
  assert.deepEqual(result.before.chapter_card_sets[0].cards[0].tags,['one']);
  assert.deepEqual(result.after.chapter_card_sets[1].cards.map(c=>c.question),['New']);
  assert.equal(result.rejected,true);
  assert.deepEqual(result.final.chapter_card_sets,result.after.chapter_card_sets);
});
