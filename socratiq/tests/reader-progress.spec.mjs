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
    await page.reload();
    await expect(undo(page)).toBeVisible();
  }
  await page.goto(chapter);
  await undo(page).click();
  await page.reload();
  await expect(read(page)).toBeVisible();
});

test('a learner can resume from the volume home page', async ({page}) => {
  await page.goto(chapter);
  await read(page).click();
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
  await page.reload();
  await page.getByRole('link', {name:'Review The Serving Inversion'}).click();
  await expect(page.getByText('Not quite. Saved for review.')).toBeVisible();
  const other = await context.newPage();
  await other.goto(chapter);
  await other.getByRole('button', {name:'My progress'}).click();
  await other.getByRole('dialog').getByRole('link', {name:'Review The Serving Inversion'}).click();
  await expect(other.locator('details.callout-quiz-question > summary')).toBeFocused();
  await other.getByRole('button', {name:'Try again'}).click();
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
  await page.clock.setFixedTime(new Date(2026, 11, 15, 12));
  await page.goto('/vol1/');
  await page.getByRole('link', {name:'Review The Serving Inversion'}).click();
  await page.getByRole('button', {name:'Try again'}).click();
  await page.getByRole('radio', {name:'Headroom'}).check();
  await page.getByRole('button', {name:'Check answer', exact:true}).click();
  await page.getByRole('button',{name:'My progress'}).click();
  await page.getByRole('button',{name:'Share Second look'}).click();
  await expect(page.getByRole('dialog',{name:'Share badge'}).getByLabel('Caption')).toHaveValue(/Second look/);
  await page.keyboard.press('Escape');
  await expect(page.getByRole('dialog', {name:'My progress'})).toContainText('10 XP · 2-day streak');
  await page.goto('/vol1/');
  await expect(page.getByRole('link',{name:/^Review /})).toHaveCount(0);
});
