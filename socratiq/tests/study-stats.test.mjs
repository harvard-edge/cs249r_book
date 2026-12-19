import test from 'node:test';
import assert from 'node:assert/strict';
import {createServer} from 'vite';
import {fileURLToPath} from 'node:url';
import {testBrowser} from './legacy-test-browser.mjs';

test('Study counts attempts separately from local practice days and consecutive perfect scores', {timeout:60000}, async t => {
  const server = await createServer({
    configFile:fileURLToPath(new URL('../vite.config.dev.mjs', import.meta.url)),
    server:{host:'127.0.0.1', port:0, strictPort:true, open:false}, logLevel:'error'
  });
  t.after(() => server.close());
  await server.listen();
  const browser = await testBrowser.launch();
  t.after(() => browser.close());
  const page = await browser.newPage({timezoneId:'Europe/Zurich'});
  await page.route('**/stats-test/', route => route.fulfill({contentType:'text/html', body:'<!doctype html><title>Stats</title>'}));
  await page.goto('http://127.0.0.1:' + server.httpServer.address().port + '/stats-test/');
  await page.clock.setFixedTime(new Date('2026-04-20T00:10:00+02:00'));
  const result = await page.evaluate(async () => {
    const {getQuizStats, enhanceQuizSubmit} = await import('/js/components/quiz/quiz-storage.js');
    const {processStatsData, perfectQuizLabel, getQuizStreak, successRateDisplay} = await import('/js/components/quiz/showQuizStats.js');
    const empty = processStatsData(await getQuizStats());
    const form = document.createElement('form');
    form.dataset.contextUrl = location.href;
    form.innerHTML = '<div class="mb-8"><h4>What is latency?</h4><ul><li><input type="radio" name="q0" value="0" data-correct="true" checked><label>Delay</label><p class="explanation">Elapsed time.</p></li><li><input type="radio" name="q0" value="1" data-correct="false"><label>Throughput</label><p class="explanation">Work per unit time.</p></li></ul></div>';
    const submit = enhanceQuizSubmit(() => {}, form, 'Section Quiz');
    await submit(new Event('submit', {cancelable:true}));
    await submit(new Event('submit', {cancelable:true}));
    const stats = await getQuizStats();
    const today = processStatsData(stats);
    // Older date-only records span a daylight saving transition and a gap.
    const history = ['2026-03-28','2026-03-29','2026-03-30','2026-04-19']
      .map(date => ({date, score:{correct:1, total:1}}));
    const combined = {...stats, allStats:[...history, ...stats.allStats]};
    return {
      empty, neutral: successRateDisplay(empty.avgScore), zero: successRateDisplay('0.0'),
      today, badge: perfectQuizLabel(getQuizStreak()),
      full:processStatsData(combined),
      tomorrow:processStatsData(combined, new Date(2026, 3, 21)),
      gap:processStatsData(combined, new Date(2026, 3, 22)),
    };
  });
  assert.equal(result.empty.totalQuizzes, 0);
  assert.ok(result.empty.dailyStats.every(day => day.correctRate === null));
  assert.deepEqual(result.neutral.labels, ['No quizzes yet']);
  assert.equal(result.neutral.average, '—');
  assert.deepEqual(result.zero.data, [0, 100]);
  assert.equal(result.zero.average, '0.0%');
  assert.equal(result.today.totalQuizzes, 2);
  assert.equal(result.today.currentStreak, 1);
  assert.equal(result.today.bestStreak, 1);
  assert.deepEqual(result.today.dailyStats.at(-1), {date:'2026-04-20', count:2, correctRate:1});
  assert.equal(result.badge, '2 consecutive perfect quizzes');
  assert.equal(result.full.bestStreak, 3);
  assert.equal(result.full.currentStreak, 2);
  assert.equal(result.tomorrow.currentStreak, 2);
  assert.equal(result.gap.currentStreak, 0);
  assert.equal(result.gap.bestStreak, 3);
});
