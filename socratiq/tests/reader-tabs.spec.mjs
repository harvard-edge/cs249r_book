import {expect, test} from '@playwright/test';

const serving = '/vol1/13_model_serving/13_model_serving.html';
const button = (page, name) => page.getByRole('button', {name, exact: true});

async function mark(page, section) {
  const target = page.locator('#sec-' + section);
  await button(target, 'Mark as read').click();
  await expect(button(target, 'Mark as unread')).toBeVisible();
}

async function practice(page) {
  await page.locator('details.callout-quiz-question > summary').click();
  await page.getByRole('radio', {name: 'Headroom'}).check();
  await button(page, 'Check answer').click();
  await expect(page.getByText('Correct.', {exact: true})).toBeVisible();
}

test('another tab updates reading, the shelf and weekly scores without losing dashboard drafts', async ({page, context}) => {
  const other = await context.newPage();
  await Promise.all([page.goto(serving), other.goto(serving)]);
  await button(page, 'My progress').click();
  const panel = page.locator('.sq-panel');
  await panel.locator('.sq-chapters > summary').click();
  await panel.getByText('Weekly leaderboard', {exact: true}).click();
  const alias = panel.getByLabel('Choose an alias');
  await alias.fill('Ada');
  await mark(other, 'inversion');
  await expect(panel.locator('.sq-hero')).toContainText('1 section read');
  await expect(panel.locator('.sq-dash-next')).toContainText('1 of 3 sections read');
  await expect(panel.locator('.sq-dash-next')).toContainText('Resume Queuing Theory');
  await expect(alias).toHaveValue('Ada');
  await button(panel, 'Start leaderboard').click();
  const friend = panel.getByLabel(/Paste a friend/);
  await friend.fill('SQ1/vol1/');
  await mark(other, 'queuing');
  await mark(other, 'summary');
  await expect(button(panel.locator('.sq-chapters'), 'Share Request Router')).toBeVisible();
  await expect(panel.locator('.sq-dash-next')).toContainText('Reading complete');
  await expect(panel.getByLabel('Your weekly code')).toHaveValue(/\/Ada\/30$/);
  await expect(friend).toHaveValue('SQ1/vol1/');
  const share = button(panel.locator('.sq-chapters'), 'Share Request Router');
  await share.click();
  await practice(other);
  await expect(panel.locator('.sq-hero')).toContainText('35 XP');
  await expect(page.getByRole('dialog', {name: 'Share badge'})).toBeVisible();
  await page.keyboard.press('Escape');
  await expect(share).toBeFocused();
});

test('cross-volume practice updates the award while the same guide remains open', async ({page, context}) => {
  await page.setViewportSize({width: 360, height: 640});
  await page.goto(serving);
  await practice(page);
  await button(page, 'My progress').click();
  const panel = page.locator('.sq-panel');
  await button(panel, 'Guides').click();
  const guide = page.getByRole('dialog', {name: 'SocratiQ guides'});
  await guide.getByLabel('Search guides').fill('chapter badges');
  const topic = guide.locator('details').filter({hasText: 'Collect chapter badges'});
  await topic.locator('summary').click();
  const other = await context.newPage();
  await other.goto('/vol2/progress/');
  await practice(other);
  await expect(panel.locator('button[aria-label="Share Beyond the chapter"]')).toBeVisible();
  await expect(panel.locator('.sq-hero')).toContainText('5 XP');
  await expect(guide.getByLabel('Search guides')).toHaveValue('chapter badges');
  await button(topic, 'Show me').click();
  await expect(panel.locator('.sq-chapters > summary')).toBeFocused();
  await other.evaluate(() => localStorage.clear());
  await expect(panel.locator('.sq-hero')).toContainText('0 XP');
  await expect(button(panel, 'Share Beyond the chapter')).toHaveCount(0);
  await expect(panel).toBeVisible();
});

test('an open restore preview keeps its original snapshot and refuses to overwrite newer activity', async ({page, context}) => {
  await page.goto(serving);
  await mark(page, 'inversion');
  await button(page, 'My progress').click();
  await page.locator('.sq-backup > summary').click();
  const download = page.waitForEvent('download');
  await button(page, 'Download backup').click();
  await page.getByLabel('Choose backup').setInputFiles(await (await download).path());
  const restore = button(page, 'Restore selected volumes');
  await expect(restore).toBeVisible();
  const other = await context.newPage();
  await other.goto(serving);
  await mark(other, 'queuing');
  await expect(page.locator('.sq-panel .sq-hero')).toContainText('2 sections read');
  await expect(page.locator('.sq-restore')).toContainText('Current · 1 read');
  page.once('dialog', dialog => dialog.accept());
  await restore.click();
  await expect(page.locator('.sq-backup [role=status]')).toContainText('Progress changed');
  await page.reload();
  await expect(button(page, 'Mark as unread')).toHaveCount(2);
});

test('All volumes follows a bookmark-only update while the leaderboard keeps focus', async ({page, context}) => {
  const other = await context.newPage();
  const chapter = '/vol2/05_collective_communication/05_collective_communication.html';
  await Promise.all([page.goto(serving), other.goto(chapter)]);
  await button(page, 'My progress').click();
  const panel = page.locator('.sq-panel');
  await panel.locator('.sq-series-overview > summary').click();
  await panel.getByText('Weekly leaderboard', {exact: true}).click();
  const alias = panel.getByLabel('Choose an alias');
  await alias.fill('Ada');
  await other.evaluate(path => localStorage.setItem('socratiq_resume_v1:vol2',
    JSON.stringify({path, id: 'sec-queuing', title: 'Queuing Theory'})), chapter);
  await expect(panel.locator('.sq-book[data-volume="vol2"] a').first()).toHaveAttribute('href', chapter + '#sec-queuing');
  await expect(alias).toBeFocused();
  await expect(alias).toHaveValue('Ada');
  await expect(panel.locator('.sq-hero')).toContainText('0 XP');
});
