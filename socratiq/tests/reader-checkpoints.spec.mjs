import {test, expect} from '@playwright/test';

test.beforeEach(async ({page}) => {
  await page.goto('/vol1/chapter/');
  await page.evaluate(async () => {
    const {mountChecks, syncChecks} = await import('/checkpoints.js');
    const section = document.querySelector('#bandwidth');
    const reveal = '<details class="quiz-reveal"><summary>Answer</summary><p>Explanation</p></details>';
    section.innerHTML = `<div class="quiz-item" data-key="2">
      <p>Which metric measures transfer rate?</p>
      <ol type="a"><li>Latency</li><li><em>Bandwidth</em></li></ol>${reveal}</div>
      <div class="quiz-item"><p>Explain the difference.</p>${reveal}</div>`;
    const original = section.innerHTML;
    const answers = {};
    const ledger = {
      get: () => ({answers}),
      answer: (sectionKey, id, result) => { answers[id] = result; },
    };
    window.sync = answers => syncChecks(section, answers);
    window.historyLog = [];
    window.mount = () => mountChecks(section, 'bandwidth', ledger, () => window.historyLog.push({...answers}));
    window.keys = window.mount();
    window.restore = () => { section.innerHTML = original; return window.mount(); };
  });
});

test('keyboard attempt, retry, restore and remount', async ({page}) => {
  const check = page.getByRole('button', {name: 'Check answer'});
  await check.click();
  await expect(page.getByRole('radio', {name: 'Latency'})).toBeFocused();
  await page.keyboard.press('Space');
  await check.click();
  await expect(page.getByText(/Not quite/)).toBeVisible();
  await page.getByRole('button', {name: 'Try again'}).click();
  await page.getByText('Bandwidth', {exact: true}).click();
  await check.click();
  await expect(page.getByText('Correct.', {exact: true})).toBeVisible();
  const keys = await page.evaluate(() => window.keys);
  await expect.poll(() => page.evaluate(() => window.historyLog.length)).toBe(2);
  expect(await page.evaluate(() => window.mount())).toEqual(keys);
  expect(await page.evaluate(() => window.restore())).toEqual(keys);
  await expect(page.getByRole('radio')).toHaveCount(2);
  await expect(page.getByText('Correct.', {exact: true})).toBeVisible();
  expect(await page.evaluate(() => window.historyLog)).toEqual([{[keys[0]]: 'missed'}, {[keys[0]]: 'correct'}]);
});

test('revealing only records review, and free response requires explicit self-assessment', async ({page}) => {
  const keys = await page.evaluate(() => window.keys);
  await page.locator('#bandwidth summary').first().click();
  await expect(page.getByText('Answer viewed.')).toBeVisible();
  await expect(page.getByRole('radio').first()).toBeDisabled();
  await page.locator('#bandwidth summary').last().click();
  await page.getByRole('button', {name: 'Review later'}).click();
  await expect(page.getByText('Saved for review.')).toBeVisible();
  await page.getByRole('button', {name: 'Try again'}).last().click();
  await expect(page.getByRole('button', {name: 'I recalled it'})).toBeHidden();
  await page.locator('#bandwidth summary').last().click();
  await page.getByRole('button', {name: 'I recalled it'}).click();
  await expect.poll(() => page.evaluate(() => window.historyLog)).toEqual([
    {[keys[0]]: 'reviewed'},
    {[keys[0]]: 'reviewed', [keys[1]]: 'reviewed'},
    {[keys[0]]: 'reviewed', [keys[1]]: 'deferred'},
    {[keys[0]]: 'reviewed', [keys[1]]: 'practice'},
  ]);
});

test('external changes reconcile attempts and reset without interrupting an unchanged retry', async ({page}) => {
  await page.evaluate(() => window.sync({[window.keys[0]]: 'missed'}));
  await expect(page.getByText(/Not quite/)).toBeVisible();
  await page.getByRole('button', {name: 'Try again'}).click();
  const choice = page.getByRole('radio', {name: 'Bandwidth'});
  await choice.check();
  await page.evaluate(() => window.sync({[window.keys[0]]: 'missed', [window.keys[1]]: 'practice'}));
  await expect(choice).toBeChecked();
  await expect(choice).toBeEnabled();
  await expect(page.getByText('You marked this as recalled.')).toBeVisible();
  await page.evaluate(() => window.sync({[window.keys[0]]: 'correct'}));
  await expect(page.getByText('Correct.', {exact: true})).toBeVisible();
  await expect(choice).not.toBeChecked();
  await expect(choice).toBeDisabled();
  await page.locator('#bandwidth summary').first().click();
  await page.evaluate(() => window.sync({}));
  await expect(page.getByText('Correct.', {exact: true})).toBeHidden();
  await expect(choice).toBeEnabled();
  await expect(page.locator('#bandwidth details[open]')).toHaveCount(0);
  expect(await page.evaluate(() => window.historyLog)).toEqual([]);
});

test('a collapsed quiz reports attempts and pending review without exposing the answer', async ({page}) => {
  await page.setViewportSize({width: 360, height: 740});
  await page.evaluate(() => {
    const section = document.querySelector('#bandwidth');
    const box = document.createElement('details');
    box.className = 'callout-quiz-question';
    box.innerHTML = '<summary>Self-check</summary>';
    box.append(...section.children);
    section.append(box);
    window.mount();
  });
  const summary = page.locator('.callout-quiz-question > summary');
  await expect(summary).toContainText('2 questions');
  await summary.click();
  await page.getByRole('radio', {name:'Latency'}).check();
  await page.getByRole('button', {name:'Check answer'}).click();
  await expect(page.locator('details.quiz-reveal[open]')).toHaveCount(0);
  await expect(page.getByText('Answer and explanation', {exact:true})).toBeVisible();
  await summary.click();
  await expect(summary).toContainText('1 to review');
  await page.evaluate(() => window.sync({[window.keys[0]]: 'correct', [window.keys[1]]: 'reviewed'}));
  await expect(summary).toContainText('1/2 practiced');
  await page.evaluate(() => window.sync({}));
  await expect(summary).toContainText('2 questions');
});

test('review clears a late fixed header and preserves the miss during a keyboard retry', async ({page}) => {
  await page.goto('/vol1/progress/');
  await page.locator('details.callout-quiz-question > summary').click();
  await page.getByRole('radio', {name: 'Largest batch size'}).check();
  await page.getByRole('button', {name: 'Check answer', exact: true}).click();
  const link = page.getByRole('link', {name: /^Review /});
  await link.press('Enter');
  const question = page.locator('.quiz-item').first();
  await expect(question).toBeFocused();
  // Emulate the host's delayed announcement and fragment scroll.
  await question.evaluate(item => {
    const header = document.createElement('header');
    header.id = 'quarto-header';
    header.style.cssText = 'position:fixed;inset:0 0 auto;height:170px;z-index:100;background:white';
    document.body.append(header);
    window.scrollBy(0, item.getBoundingClientRect().top - 40);
  });
  await expect.poll(() => question.evaluate(item => {
    const {left, top} = item.getBoundingClientRect();
    return item.contains(document.elementFromPoint(left + 8, top + 10));
  })).toBe(true);
  await expect(question.locator('input:checked')).toHaveCount(0);
  await expect(question).toBeFocused();
  const first = page.getByRole('radio', {name: 'Largest batch size'});
  await expect(first).toBeEnabled();
  await first.press('Space');
  await expect(first).toBeChecked();
  await expect(page.locator('.sq-check-progress')).toHaveText('1 to review');
});
