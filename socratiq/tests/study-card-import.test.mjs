import test from 'node:test';
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';

const validatorURL = new URL('../src_shadow/js/components/spaced_repetition/utils/import-validation.js', import.meta.url);
const validatorSource = await readFile(validatorURL, 'utf8');
const validatorModule = `data:text/javascript;base64,${Buffer.from(validatorSource).toString('base64')}`;
const { validateFlashcardImport } = await import(validatorModule);
const { FlashCard } = await import('../src_shadow/js/components/spaced_repetition/spaced-repetition.js');
const ankiSource = (await readFile(new URL('../src_shadow/js/components/spaced_repetition/utils/anki-converter.js', import.meta.url), 'utf8')).replace("'./import-validation.js'", JSON.stringify(validatorModule));
const { AnkiConverter } = await import(`data:text/javascript;base64,${Buffer.from(ankiSource).toString('base64')}`);
const backup = () => ({ chapter_card_sets: [{ chapter: 1, cards: [{ id: 'constructed-card', question: 'Constructed question', answer: 'Constructed answer', customField: { source: 'constructed fixture' } }] }] });

test('legacy backup defaults preserve content and unknown compatibility fields without mutating input', () => {
  const input = backup();
  const before = JSON.stringify(input);
  const output = validateFlashcardImport(input);
  assert.equal(JSON.stringify(input), before);
  assert.equal(output.chapter_card_sets[0].cards[0].chapter, 1);
  assert.deepEqual(output.chapter_card_sets[0].cards[0].tags, []);
  assert.deepEqual(output.chapter_card_sets[0].cards[0].customField, { source: 'constructed fixture' });
});

test('import validation rejects an invalid final record before the input can be written', () => {
  for (const badCard of [null, { question: {}, answer: 'A' }, { question: 'Q', answer: 'A', tags: {} }, { question: 'Q', answer: 'A', chapter: 2 }, { question: 'Q', answer: 'A', interval: Infinity }, { question: 'Q', answer: 'A', interval: 1e300 }, { question: 'Q', answer: 'A', repetitions: 0.5 }, { question: 'Q', answer: 'A', reviewHistory: [{ quality: 7, date: '2026-01-01' }] }, { question: 'Q', answer: 'A', answer2: JSON.parse('{"__proto__":{"polluted":true}}') }]) {
    const input = backup();
    input.chapter_card_sets[0].cards.push(badCard);
    assert.throws(() => validateFlashcardImport(input));
  }
  for (const data of [null, [], {}, { chapter_card_sets: {} }, { chapter_card_sets: [{ chapter: -1, cards: [] }] }, { chapter_card_sets: [{ chapter: 0, cards: Array.from({ length: 10001 }, (_, id) => ({ id, question: 'Q', answer: 'A' })) }] }]) assert.throws(() => validateFlashcardImport(data));
});

test('import accepts 1,000 decks and 10,000 cards, and rejects one more of either', () => {
  const decks = count => ({ chapter_card_sets: Array.from({ length: count }, (_, chapter) => ({ chapter, cards: [] })) });
  const cards = count => ({ chapter_card_sets: [{ chapter: 0, cards: Array.from({ length: count }, (_, id) => ({ id, question: 'Q', answer: 'A' })) }] });
  assert.equal(validateFlashcardImport(decks(1000)).chapter_card_sets.length, 1000);
  assert.throws(() => validateFlashcardImport(decks(1001)));
  assert.equal(validateFlashcardImport(cards(10000)).chapter_card_sets[0].cards.length, 10000);
  assert.throws(() => validateFlashcardImport(cards(10001)));
});

test('Anki parsing keeps the first headerless card and round trips quoted multiline content', t => {
  t.mock.method(console, 'error', () => {});
  const parsed = AnkiConverter.parseAnkiCSV('\n#separator:tab\n\nFront one\tBack one\n# Constructed ignored comment\nFront two\tBack two');
  assert.equal(parsed.chapter_card_sets[0].cards.length, 2);
  assert.equal(parsed.chapter_card_sets[0].cards[0].question, 'Front one');
  assert.equal(AnkiConverter.parseAnkiCSV('First front\tFirst back\nSecond front\tSecond back').chapter_card_sets[0].cards.length, 2);
  const input = backup();
  input.current_chapter = { chapter: 1, title: 'Constructed: deck' };
  input.chapter_card_sets[0].cards[0].question = 'Line one; "quote"\nLine two';
  input.chapter_card_sets[0].cards[0].answer = '<p>Answer; more</p>';
  input.chapter_card_sets[0].cards[0].tags = ['tag;one'];
  const output = AnkiConverter.parseAnkiCSV(AnkiConverter.convertToAnkiFormat(input));
  assert.equal(output.current_chapter.title, input.current_chapter.title);
  for (const field of ['question', 'answer', 'tags']) assert.deepEqual(output.chapter_card_sets[0].cards[0][field], input.chapter_card_sets[0].cards[0][field]);
  assert.throws(() => AnkiConverter.parseAnkiCSV('#separator:Semicolon\n"Unclosed;answer'));
  assert.throws(() => AnkiConverter.parseAnkiCSV('not a valid row'));
});

test('import validation rejects duplicate card ids across chapters', () => {
  const input = backup();
  input.chapter_card_sets.push({ chapter: 2, cards: [{ id: 'constructed-card', question: 'Other question', answer: 'Other answer' }] });
  assert.throws(() => validateFlashcardImport(input), /Invalid or oversized flashcard import/);
  const numeric = { chapter_card_sets: [{ chapter: 1, cards: [{ id: 7, question: 'Q1', answer: 'A1' }, { id: 7, question: 'Q2', answer: 'A2' }] }] };
  assert.throws(() => validateFlashcardImport(numeric));
  const distinct = { chapter_card_sets: [{ chapter: 1, cards: [{ id: 7, question: 'Q1', answer: 'A1' }, { id: 8, question: 'Q2', answer: 'A2' }] }] };
  assert.equal(validateFlashcardImport(distinct).chapter_card_sets[0].cards.length, 2);
});

test('import shortens intervals that earlier versions let grow without limit', () => {
  const input = backup();
  Object.assign(input.chapter_card_sets[0].cards[0], { interval: 2000000, nextReviewDate: '+007500-01-01T00:00:00.000Z' });
  const [card] = validateFlashcardImport(input).chapter_card_sets[0].cards;
  assert.equal(card.interval, 3650);
  assert.ok(Date.parse(card.nextReviewDate) - Date.now() <= 3650 * 86400000);
});

test('Anki cards that start with # survive import and a round trip', () => {
  const cards = text => AnkiConverter.parseAnkiCSV(text).chapter_card_sets[0].cards.map(card => card.question);
  assert.deepEqual(cards('#separator:tab\n#html:true\n#tag one\tBack one\nFront two\tBack two'), ['#tag one', 'Front two']);
  assert.deepEqual(cards('#include <stdio.h>\tA C header\nFront two\tBack two'), ['#include <stdio.h>', 'Front two']);
  // Without a header, the first other line tells the separator.
  assert.deepEqual(cards('#hash,answer\nFront two,Back two'), ['#hash', 'Front two']);
  assert.deepEqual(cards('#hash,answer'), ['#hash']);
  assert.deepEqual(cards('# A comment, with a comma\nFront one\tBack one'), ['Front one']);
  const input = backup();
  input.chapter_card_sets[0].cards[0].question = '#hashtag question';
  assert.deepEqual(cards(AnkiConverter.convertToAnkiFormat(input)), ['#hashtag question']);
  input.chapter_card_sets[0].cards[0].question = 'a < b && c';
  assert.deepEqual(cards(AnkiConverter.convertToAnkiFormat(input)), ['a < b && c']);
});

test('import reads deck numbers stored as text and ignores a position that is no number', () => {
  const card = {id: 'a', question: 'Q', answer: 'A', chapter: '7', position: {toString: null, valueOf: null}};
  const result = validateFlashcardImport({chapter_card_sets: [{chapter: '7', title: 'Constructed', cards: [card]}],
    current_chapter: {chapter: '7', title: 'Constructed'}});
  assert.deepEqual([result.chapter_card_sets[0].chapter, result.chapter_card_sets[0].cards[0].chapter, result.current_chapter.chapter], [7, 7, 7]);
  assert.ok(!('position' in result.chapter_card_sets[0].cards[0]));
  // The window checks a file, and the store checks it again.
  assert.deepEqual(validateFlashcardImport(result), result);
  const bare = validateFlashcardImport({chapter_card_sets: [{chapter: 1, cards: [{question: 'Q', answer: 'A'}]}]});
  assert.deepEqual(validateFlashcardImport(bare), bare);
  assert.throws(() => validateFlashcardImport({chapter_card_sets: [{chapter: '7', cards: []}, {chapter: 7, cards: []}]}));
  assert.throws(() => validateFlashcardImport({chapter_card_sets: [{chapter: 'seven', cards: []}]}));
});

test('a stored field cannot replace a method of the card', () => {
  const card = FlashCard.fromData({question: 'Q', answer: 'A', review: null, lastRating: 5, isDue: 1, note: 'kept'});
  card.review(3);
  assert.equal(card.lastRating, 3);
  assert.equal(card.reviewHistory.length, 1);
  assert.equal(card.note, 'kept');
});
