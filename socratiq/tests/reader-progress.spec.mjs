import {expect, test} from '@playwright/test';

const chapter = '/vol1/progress/';
const read = page => page.locator('#sec-inversion').getByRole('button', {name: 'Mark as read'});
const undo = page => page.locator('#sec-inversion').getByRole('button', {name: 'Mark as unread'});

test('a section mark survives reload, is reversible and stays in its volume', async ({page}) => {
  await page.goto(chapter);
  const note = page.locator('.sq-overview .sq-note');
  await expect(note).toContainText('Mark as read');
  await read(page).click();
  await expect(note).toHaveText('Saved in this browser');
  await expect(undo(page)).toBeVisible();
  await page.reload();
  await expect(undo(page)).toBeVisible();
  for (const volume of ['vol2', 'vol3', 'vol4']) {
    await page.goto('/' + volume + '/');
    await expect(page.getByRole('link', {name: /^Resume/i})).toHaveCount(0);
    await page.goto('/' + volume + '/progress/');
    await expect(read(page)).toBeVisible();
    await read(page).click();
    await expect(undo(page)).toBeVisible();
    await page.reload();
    await expect(undo(page)).toBeVisible();
  }
  await page.goto(chapter);
  await undo(page).click();
  await expect(read(page)).toBeVisible();
  await page.reload();
  await expect(read(page)).toBeVisible();
});

test('a learner can resume from the volume home page', async ({page}) => {
  await page.goto(chapter);
  await read(page).click();
  await expect(undo(page)).toBeVisible();
  await page.goto('/vol1/');
  const resume = page.getByRole('link', {name: /^Resume/i});
  await expect(resume).toBeVisible();
  await resume.click();
  await expect(page).toHaveURL(/\/vol1\/progress\/#sec-queuing$/);
  await expect(undo(page)).toBeVisible();
});

test('a correct self-check survives navigation without marking the section read', async ({page}) => {
  await page.goto(chapter);
  const open = page.getByText('Self-Check: Question', {exact: true});
  await open.click();
  await page.getByRole('radio', {name: /Headroom/}).check();
  await page.getByRole('button', {name: 'Check answer', exact: true}).click();
  const result = page.locator('.quiz-item').first().getByRole('status');
  await expect(result).toHaveText('Correct.');
  await page.goto('/vol1/');
  await page.goto(chapter);
  await open.click();
  await expect(result).toHaveText('Correct.');
  await expect(page.getByText(/Your choice was not saved/).first()).toBeVisible();
  await expect(read(page)).toBeVisible();
});

test('a phone learner can inspect the dashboard and leave by keyboard without network activity', async ({page}) => {
  await page.setViewportSize({width: 360, height: 740});
  await page.goto(chapter);
  const requests = [];
  page.on('request', request => requests.push(request.url()));
  await read(page).click();
  const trigger = page.getByRole('button', {name: 'My progress'});
  await trigger.click();
  const dialog = page.getByRole('dialog');
  await expect(dialog).toBeVisible();
  await expect(dialog).toContainText(/streak/i);
  await expect(dialog).toContainText(/badges/i);
  await dialog.getByText('Weekly leaderboard', {exact: true}).click();
  await dialog.getByLabel('Choose an alias').fill('Ada');
  await dialog.getByRole('button', {name: 'Start leaderboard'}).click();
  const code = await dialog.getByLabel('Your weekly code').inputValue();
  await dialog.getByLabel(/Paste a friend/).fill(code.replace('/Ada/', '/Grace/'));
  await dialog.getByRole('button', {name: 'Add score'}).click();
  const ranks = dialog.getByRole('table', {name: 'Weekly leaderboard'}).locator('tbody tr td:first-child');
  await expect(ranks).toHaveText(['1', '1']);
  expect(await dialog.evaluate(node => node.scrollWidth <= node.clientWidth)).toBe(true);
  await page.keyboard.press('Escape');
  await expect(dialog).toBeHidden();
  await expect(trigger).toBeFocused();
  expect(requests).toEqual([]);
});

test('on consecutive local days a returning learner earns the streak badge', async ({page}) => {
  for (const [index, id] of ['sec-inversion', 'sec-queuing', 'sec-summary'].entries()) {
    await page.clock.setFixedTime(new Date(2026, 11, 14 + index, 12));
    await page.goto(chapter);
    const section = page.locator('#' + id);
    await section.getByRole('button', {name: 'Mark as read'}).click();
    await expect(section.getByRole('button', {name: 'Mark as unread'})).toBeVisible();
  }
  await page.reload();
  await page.getByRole('button', {name: 'My progress'}).click();
  const dialog = page.getByRole('dialog');
  await expect(dialog.getByRole('button', {name: 'Share On a roll'})).toBeVisible();
  await expect(dialog).toContainText(/3[ -]days?/i);
});

test('a review opens the missed check after reload and a second tab sees the recovery', async ({page, context}) => {
  await page.goto(chapter);
  await page.getByText('Self-Check: Question', {exact:true}).click();
  await page.getByRole('radio', {name:'Largest batch size'}).check();
  await page.getByRole('button', {name:'Check answer', exact:true}).click();
  await expect(page.locator('.sq-check-progress')).toHaveText('1 to review');
  await page.reload();
  await page.getByRole('link', {name:'Review The Serving Inversion'}).click();
  await expect(page.getByRole('radio', {name:'Headroom'})).toBeEnabled();
  await expect(page.locator('.sq-check-progress')).toHaveText('1 to review');
  const other = await context.newPage();
  await other.goto(chapter);
  await other.getByRole('button', {name:'My progress'}).click();
  await other.getByRole('dialog').getByRole('link', {name:'Review The Serving Inversion'}).click();
  await expect(other.locator('.quiz-item').first()).toBeFocused();
  await expect(other.getByRole('radio', {name:'Headroom'})).toBeEnabled();
  await other.getByRole('radio', {name:'Headroom'}).check();
  await other.getByRole('button', {name:'Check answer', exact:true}).click();
  await expect(page.getByText('Correct.', {exact:true})).toBeVisible();
  await read(other).click();
  await expect(undo(page)).toBeVisible();
  await other.close();
});

test('a section without a quiz supports voluntary recall, review and reset', async ({page}) => {
  await page.goto('/vol4/progress/');
  const section = page.locator('#sec-queuing');
  await section.getByText('Practice recall').click();
  await section.getByRole('button',{name:'Review later'}).click();
  await expect(section.getByText('Saved for review.')).toBeVisible();
  await page.reload();
  await page.getByRole('link',{name:'Review Queuing Theory'}).click();
  await section.getByRole('button',{name:'I recalled it'}).click();
  await expect(section.getByText('Self-assessed as recalled.')).toBeVisible();
  await page.getByRole('button',{name:'My progress'}).click();
  const dialog = page.getByRole('dialog');
  await expect(dialog).toContainText('5 XP · 1-day streak');
  page.once('dialog', d => d.accept());
  await Promise.all([page.waitForEvent('load'), dialog.getByText('Reset volume progress').click()]);
  await expect(section.getByText('0/1 practiced')).toBeVisible();
});

test('the volume home page brings a returning learner back to practice and a shareable recovery', async ({page}) => {
  await page.clock.setFixedTime(new Date(2026, 11, 14, 12));
  await page.goto(chapter);
  await page.getByText('Self-Check: Question', {exact:true}).click();
  await page.getByRole('radio', {name:'Largest batch size'}).check();
  await page.getByRole('button', {name:'Check answer', exact:true}).click();
  await expect(page.locator('.sq-check-progress')).toHaveText('1 to review');
  await page.clock.setFixedTime(new Date(2026, 11, 15, 12));
  await page.goto('/vol1/');
  await page.getByRole('link', {name:'Review The Serving Inversion'}).click();
  await expect(page.getByRole('radio', {name:'Headroom'})).toBeEnabled();
  await page.getByRole('radio', {name:'Headroom'}).check();
  await page.getByRole('button', {name:'Check answer', exact:true}).click();
  await expect(page.getByText('Correct.', {exact:true})).toBeVisible();
  await page.getByRole('button',{name:'My progress'}).click();
  await page.getByRole('button',{name:'Share Second look'}).click();
  await expect(page.getByRole('dialog',{name:'Share badge'}).getByLabel('Caption')).toHaveValue(/Second look/);
  await page.keyboard.press('Escape');
  await expect(page.getByRole('dialog', {name:'My progress'})).toContainText('10 XP · 2-day streak');
  await page.goto('/vol1/');
  await expect(page.getByRole('link',{name:/^Review /})).toHaveCount(0);
});

test('a phone review goes straight to the missed second prompt from the dashboard and home', async ({page}) => {
  await page.setViewportSize({width: 375, height: 640});
  await page.route('**/vol1/progress/', async route => {
    const response = await route.fetch();
    const body = (await response.text()).replace('<li><div class="quiz-item">', '<li style="margin-top:160vh"><div class="quiz-item">');
    await route.fulfill({response, body});
  });
  await page.goto(chapter);
  const question = page.locator('.quiz-item').nth(1);
  await page.locator('details.callout-quiz-question > summary').click();
  await question.locator('summary').click();
  await question.getByRole('button', {name: 'Review later'}).click();
  await expect(page.locator('.sq-check-progress')).toHaveText('1 to review');
  await page.reload();
  await page.getByRole('button', {name:'My progress'}).click();
  for (const link of [page.getByRole('dialog').getByRole('link', {name:/^Review /}),
    page.getByRole('main').getByRole('link', {name:/^Review /})]) {
    await link.press('Enter');
    await expect(question).toBeFocused();
    await expect(question.locator('p').first()).toBeInViewport();
    await expect(question.locator('details')).not.toHaveAttribute('open', '');
    await page.goto('/vol1/');
  }
});

test('reading links move keyboard focus and practice preserves the next unread bookmark', async ({page}) => {
  await page.goto(chapter);
  await read(page).click();
  await page.locator('details.callout-quiz-question > summary').click();
  await page.getByRole('radio', {name:'Headroom'}).check();
  await page.getByRole('button', {name:'Check answer', exact:true}).click();
  const next = page.locator('#sec-queuing > h2');
  await page.getByRole('link', {name:/Continue .*Queuing Theory/}).press('Enter');
  await expect(next).toBeFocused();
  await page.goto('/vol1/');
  await page.getByRole('link', {name:'Resume Queuing Theory'}).press('Enter');
  await expect(next).toBeFocused();
  await page.getByText('Section checklist').click();
  await page.locator('.sq-map a').last().press('Enter');
  await expect(page.locator('#sec-summary > h2')).toBeFocused();
});

test('finishing out of order offers the next chapter at the point of completion', async ({page}) => {
  await page.route('**/vol1/progress/', async route => {
    const response = await route.fetch();
    const body = (await response.text()).replace('</main>',
      '</main><div class="nav-page-next"><a class="pagination-link" href="../next/"><span class="nav-page-text">Next chapter</span></a></div>');
    await route.fulfill({response, body});
  });
  await page.goto(chapter);
  for (const id of ['sec-queuing', 'sec-summary', 'sec-inversion']) {
    await page.locator('#' + id).getByRole('button', {name:'Mark as read'}).click();
  }
  const selector = {name: 'Continue → Next chapter'};
  await expect(page.locator('#sec-inversion').getByRole('link', selector)).toBeVisible();
  await expect(page.locator('.sq-overview').getByRole('link', selector)).toBeVisible();
  for (const container of ['#sec-inversion', '.sq-overview']) {
    const next = page.locator(container).getByRole('link', selector);
    await next.focus();
    await page.evaluate(() => window.dispatchEvent(new Event('pageshow')));
    await expect(next).toBeFocused();
  }
  await page.getByRole('button', {name:'My progress'}).click();
  await expect(page.getByRole('dialog').getByRole('link', selector)).toHaveAttribute('href', /vol1\/next\/$/);
  await page.keyboard.press('Escape');
  await undo(page).click();
  await expect(page.getByRole('link', selector)).toHaveCount(0);
});

test('old book HTML offers recall and retains a pending review through a book upgrade', async ({page}) => {
  await page.route('**/vol1/progress/', async route => {
    const response = await route.fetch();
    const body = (await response.text()).replace(/<ol type="1">[\s\S]*?<\/ol>\s*<\/div><\/details><\/div><\/section>/,
      '<ol><li>How much headroom?</li></ol><a href="#answer">See answers</a></div></details></div></section>');
    await route.fulfill({response, body});
  }, {times: 1});
  await page.goto(chapter);
  const section = page.locator('#sec-inversion');
  await expect(section.locator('.quiz-item')).toHaveCount(0);
  await section.locator('details.callout-quiz-question > summary').click();
  await expect(section.getByRole('link', {name:'See answers'})).toBeVisible();
  await section.getByText('Practice recall').click();
  await section.getByRole('button', {name:'Review later'}).click();
  await expect(section.locator('.sq-recall [role=status]')).toHaveText('Saved for review.');
  await page.goto('/vol1/');
  await page.getByRole('link', {name:/Review The Serving/}).click();
  await expect(section.locator('.sq-recall summary')).toBeFocused();
  await section.getByRole('button', {name:'I recalled it'}).click();
  await section.locator('details.callout-quiz-question > summary').click();
  await section.getByRole('radio', {name:'Largest batch size'}).check();
  await section.getByRole('button', {name:'Check answer', exact:true}).click();
  await page.getByRole('link', {name:/Review The Serving/}).click();
  await expect(section.locator('.quiz-item').first()).toBeFocused();
});

test('a revised question retires an obsolete reminder without erasing participation', async ({page}) => {
  await page.goto(chapter);
  const quiz = page.locator('details.callout-quiz-question > summary');
  await quiz.click();
  await page.getByRole('radio', {name:'Largest batch size'}).check();
  await page.getByRole('button', {name:'Check answer', exact:true}).click();
  await expect(page.locator('.sq-check-progress')).toHaveText('1 to review');
  await page.route('**/vol1/progress/', async route => {
    const response = await route.fetch();
    await route.fulfill({response, body:(await response.text()).replace('What operating target', 'Which operating target')});
  }, {times:1});
  await page.reload();
  await quiz.click();
  await page.getByRole('radio', {name:'Headroom'}).check();
  await page.getByRole('button', {name:'Check answer', exact:true}).click();
  await expect(page.locator('.sq-activity')).toHaveText('10 XP');
  await page.goto('/vol1/');
  await expect(page.locator('.sq-activity')).toHaveText('10 XP');
  await expect(page.getByRole('link', {name:/^Review /})).toHaveCount(0);
  await page.goto(chapter);
  await expect(page.getByRole('link', {name:/^Review /})).toBeVisible();
  await expect(page.locator('.sq-activity')).toHaveText('10 XP');
});

test('completion keeps a next chapter after returning home and restoring a backup', async ({page}) => {
  await page.setViewportSize({width: 390, height: 844});
  await page.route('**/vol1/progress/', async route => {
    const response = await route.fetch();
    const body = (await response.text()).replace('</main>',
      '</main><div class="nav-page-next"><a class="pagination-link" href="../next/?private=token"><span class="nav-page-text">ML Operations</span></a></div>');
    await route.fulfill({response, body});
  });
  await page.goto(chapter);
  for (const id of ['sec-inversion', 'sec-queuing', 'sec-summary']) {
    await page.locator('#' + id).getByRole('button', {name:'Mark as read'}).click();
  }
  await expect(page.locator('.sq-overview')).toContainText('Reading complete');
  await page.locator('.sq-overview').getByRole('link', {name:/Practice The Serving/}).click();
  await expect(page.locator('.quiz-item').first()).toBeFocused();
  await page.goto('/vol1/');
  const continuation = page.locator('.sq-overview').getByRole('link', {name:'Continue → ML Operations'});
  await expect(continuation).toHaveAttribute('href', /\/vol1\/next\/$/);
  async function backup() {
    await page.getByRole('button', {name:'My progress'}).click();
    await page.getByText('Back up or restore progress', {exact:true}).click();
  }
  await backup();
  const download = page.waitForEvent('download');
  await page.getByRole('button', {name:'Download backup'}).click();
  const file = await (await download).path();
  await page.evaluate(() => localStorage.clear());
  await page.reload();
  await backup();
  await page.getByLabel('Choose backup').setInputFiles(file);
  page.once('dialog', dialog => dialog.accept());
  await Promise.all([page.waitForEvent('load'), page.getByRole('button', {name:'Restore selected volumes'}).click()]);
  await expect(continuation).toHaveAttribute('href', /\/vol1\/next\/$/);
});

test('a collapsed mobile sidebar still offers a working chapter chooser', async ({page}) => {
  await page.setViewportSize({width: 320, height: 640});
  await page.route('**/vol1/', async route => {
    const response = await route.fetch();
    const body = (await response.text()).replace('</body>',
      '<nav hidden id="quarto-sidebar"><a class="sidebar-link" href="./progress/">Model Serving</a></nav></body>');
    await route.fulfill({response, body});
  });
  await page.goto('/vol1/');
  await page.getByRole('button', {name:'My progress'}).click();
  const dialog = page.getByRole('dialog');
  await dialog.getByText('Choose a chapter').press('Enter');
  await dialog.getByRole('link', {name:'Model Serving'}).press('Enter');
  await expect(page).toHaveURL(/\/vol1\/progress\/$/);
  await read(page).click();
  await page.locator('details.callout-quiz-question > summary').click();
  await page.getByRole('radio', {name:'Largest batch size'}).check();
  await page.getByRole('button', {name:'Check answer', exact:true}).click();
  await expect(page.locator('.sq-check-progress')).toHaveText('1 to review');
  await page.goto('/vol1/');
  await page.getByRole('button', {name:'My progress'}).click();
  await expect(dialog.getByRole('link', {name:/Review The Serving/})).toBeVisible();
  await expect(dialog.getByRole('link', {name:/Resume Queuing Theory/})).toBeVisible();
});

test('a part boundary resumes the next readable chapter and skips shared guides', async ({page}) => {
  await page.route('**/vol1/progress/', async route => {
    const response = await route.fetch();
    const body = (await response.text()).replace('</main>', `</main>
      <nav id="quarto-sidebar">
        <a class="sidebar-link" href="./">Serving</a>
        <a class="sidebar-link" href="../parts/next.html">Part II</a>
        <a class="sidebar-link" href="../shared/frontmatter/socratiq/socratiq.html">Guide</a>
        <a class="sidebar-link" href="../next/">Next chapter</a>
      </nav>
      <div class="nav-page-next"><a class="pagination-link" href="../parts/next.html">Part II</a></div>`);
    await route.fulfill({response, body});
  });
  await page.goto(chapter);
  for (const id of ['sec-inversion', 'sec-queuing', 'sec-summary']) {
    await page.locator('#' + id).getByRole('button', {name:'Mark as read'}).click();
  }
  await expect(page.locator('.sq-overview')).toContainText('Continue → Next chapter');
  await page.goto('/vol1/');
  await expect(page.getByRole('link', {name:'Continue → Next chapter'})).toHaveAttribute('href', /vol1\/next\/$/);
});

test('a first-try success earns the same optional return as an immediate correction', async ({page}) => {
  await page.clock.setFixedTime(new Date(2026, 11, 14, 12));
  await page.goto(chapter);
  await page.getByText('Self-Check: Question', {exact: true}).click();
  const answer = page.getByRole('radio', {name: 'Headroom'});
  const check = page.getByRole('button', {name: 'Check answer', exact: true});
  await answer.check();
  await check.click();
  await expect(page.getByText('Correct.', {exact: true})).toBeVisible();
  const practice = page.getByRole('link', {name: /Practice again/});
  await expect(practice).toHaveCount(0);
  await page.clock.setFixedTime(new Date(2026, 11, 15, 12));
  await page.goto('/vol1/');
  await practice.click();
  await expect(answer).toBeEnabled();
  await answer.check();
  await check.click();
  await expect(page.getByText('Correct.', {exact: true})).toBeVisible();
  await expect(practice).toHaveCount(0);
  await page.getByRole('button', {name: 'My progress'}).click();
  await page.getByRole('button', {name: 'Share Second look'}).click();
  const card = page.getByRole('dialog', {name: 'Share badge'});
  await expect(card.locator('canvas')).toHaveAttribute('aria-label', /Practiced again on a later day/);
  await expect(card.getByLabel('Caption')).toHaveValue(/Second look/);
});

test('a queued quiz save keeps the focused Continue link usable', async ({page}) => {
  await page.goto(chapter);
  await read(page).click();
  const next = page.getByRole('link', {name:/Continue .*Queuing Theory/});
  await expect(next).toBeVisible();
  await page.locator('details.callout-quiz-question > summary').click();
  await page.getByRole('radio', {name:'Headroom'}).check();
  // Move focus in the same turn, before the asynchronous ledger write finishes.
  await next.evaluate(link => {
    document.querySelector('.sq-check button[data-primary]').click();
    link.focus();
  });
  await expect(page.locator('.sq-check[data-result="correct"]').first()).toBeVisible();
  await expect(next).toBeFocused();
  await page.keyboard.press('Enter');
  await expect(page.locator('#sec-queuing > h2')).toBeFocused();
});
