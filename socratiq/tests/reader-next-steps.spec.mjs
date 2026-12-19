import {test, expect} from '@playwright/test';

const serving = '/vol1/13_model_serving/13_model_serving.html';
const dashboard = page => page.getByRole('button', {name: 'My progress', exact: true}).click();

test('a locked badge guides the learner to the next unread section without marking it', async ({page}) => {
  await page.setViewportSize({width: 320, height: 660});
  await page.goto(serving + '?private=secret');
  await page.locator('#sec-inversion').getByRole('button', {name: 'Mark as read'}).click();
  await expect(page.locator('#sec-inversion .sq-undo')).toBeVisible();
  await dashboard(page);
  await page.locator('.sq-chapters > summary').click();
  const step = page.getByRole('link', {name: '2 sections left · Continue for Request Router'});
  await expect(step).toHaveAttribute('href', '#sec-queuing');
  await step.press('Enter');
  await expect(page.locator('.sq-panel')).toBeHidden();
  await expect(page.locator('#sec-queuing h2')).toBeFocused();
  await expect(page.getByRole('progressbar', {name: 'Chapter sections read'})).toHaveAttribute('aria-valuenow', '1');
});

test('locked chapter and collection links use public catalog paths without private context', async ({page}) => {
  await page.goto('/vol1/?private=secret#local');
  await dashboard(page);
  await page.locator('.sq-chapters > summary').click();
  await page.locator('.sq-milestones > summary').click();
  await expect(page.getByRole('link', {name: 'Open chapter for Request Router'})).toHaveAttribute('href', serving);
  const route = page.locator('.sq-milestones .sq-award-step').first();
  await expect(route).toHaveAttribute('href', '/vol1/02_system_paradigms/02_system_paradigms.html');
  await expect(page.locator('.sq-milestones .sq-award-step').last()).toHaveAttribute('href', '/vol1/01_introduction/01_introduction.html');
  await page.getByRole('link', {name: 'Open chapter for Request Router'}).click();
  expect(new URL(page.url()).search).toBe('');
  await expect(page.getByRole('progressbar', {name: 'Chapter sections read'})).toHaveAttribute('aria-valuenow', '0');
});

test('Curious helps open a prompt and gives no credit until the learner practices', async ({page}) => {
  await page.goto(serving);
  await dashboard(page);
  await page.getByRole('link', {name: 'Try a practice question for Curious'}).click();
  await expect(page.getByRole('radio', {name: 'Headroom'})).toBeVisible();
  await expect(page.locator('.sq-activity')).toHaveText('');
  await expect(page.locator('.sq-unlocked')).toHaveCount(0);
});

test('a new practice suggestion skips attempts, including one with an open retry', async ({page}) => {
  await page.goto(serving);
  await page.locator('details.callout-quiz-question > summary').click();
  await page.getByRole('radio', {name: 'Headroom'}).check();
  await page.getByRole('button', {name: 'Check answer', exact: true}).click();
  const open = page.locator('.quiz-item').last();
  await open.locator('summary').click();
  await open.getByRole('button', {name: 'I recalled it'}).click();
  const recall = page.locator('#sec-queuing .sq-recall');
  await recall.locator('summary').click();
  await recall.getByRole('button', {name: 'I recalled it'}).click();
  await page.locator('.quiz-item').first().getByRole('button', {name: /try again/i}).click();
  await dashboard(page);
  const row = page.locator('.sq-habits ~ .sq-award').filter({hasText: 'In practice'});
  if (!(await row.count())) await page.locator('.sq-badge-more > summary').click();
  const step = page.getByRole('link', {name: 'Practice recall for In practice'});
  await expect(step).toHaveAttribute('href', '#sq-recall-sec-summary');
  await step.click();
  await expect(page.locator('#sec-summary .sq-recall')).toHaveAttribute('open', '');
});
