// Automated WCAG 2.1 A/AA checks (axe-core) on the reader and the study workspace
// in the states learners reach: the open panel, an answer, a check in progress,
// dark mode, and the study chat. Automated rules catch roughly a third of
// accessibility problems; keyboard flows are covered by the other reader specs.
import {test, expect} from '@playwright/test';
import AxeBuilder from '@axe-core/playwright';

const endpoint = 'https://mlsysbook.ai/api/socratiq/ai/stream**';
const answer = '**Bandwidth** is a rate.\n\n$$t = D/B$$\n\n**Think about it:** what limits a single request?';
const sse = text => `data: ${JSON.stringify({choices: [{delta: {content: text}, finish_reason: null}]})}\n\ndata: ${JSON.stringify({choices: [{delta: {}, finish_reason: 'stop'}]})}\n\ndata: [DONE]\n\n`;
const ready = page => expect(page.locator('#socratiq-reader .reader-status')).toHaveText(/ready|Answer shown/);

async function violations(page, include) {
  const builder = new AxeBuilder({page}).withTags(['wcag2a', 'wcag2aa', 'wcag21a', 'wcag21aa']);
  if (include) builder.include(include);
  const {violations: found} = await builder.analyze();
  // Readable failure output: rule, impact, and the first offending targets.
  return found.map(rule => `${rule.impact} ${rule.id}: ${rule.nodes.slice(0, 3).map(node => node.target.join(' ')).join(' | ')}`);
}
async function answered(page) {
  await page.route(endpoint, route => route.fulfill({contentType: 'text/event-stream', body: sse(answer)}));
  await page.goto('/vol1/chapter/');
  await page.locator('#passage').evaluate(node => {
    const range = document.createRange(); range.selectNodeContents(node);
    const selection = window.getSelection(); selection.removeAllRanges(); selection.addRange(range);
    document.dispatchEvent(new Event('selectionchange'));
  });
  await page.getByRole('button', {name: 'Explain this', exact: true}).click();
  await ready(page);
}

test('the open reader with an answer has no WCAG A/AA violations', async ({page}) => {
  await answered(page);
  expect(await violations(page, '#socratiq-reader')).toEqual([]);
});

test('a check in progress has no WCAG A/AA violations', async ({page}) => {
  await answered(page);
  await page.getByRole('group', {name: 'Learning actions'}).getByRole('button', {name: 'Check my understanding', exact: true}).click();
  await ready(page);
  await expect(page.getByRole('button', {name: 'Give me a hint', exact: true})).toBeVisible();
  expect(await violations(page, '#socratiq-reader')).toEqual([]);
});

test('the reader in dark mode has no WCAG A/AA violations', async ({browser}) => {
  const context = await browser.newContext({colorScheme: 'dark', storageState: {cookies: [], origins: [{origin: 'http://127.0.0.1:4176', localStorage: [{name: 'socratiq_reader_tour_v1', value: 'true'}]}]}});
  const page = await context.newPage();
  await answered(page);
  expect(await violations(page, '#socratiq-reader')).toEqual([]);
  await context.close();
});

test('the study chat has no WCAG A/AA violations', async ({page}) => {
  await answered(page);
  await page.getByRole('button', {name: 'Study tools', exact: true}).click();
  const study = page.locator('#widget-chat-container');
  await expect(study.getByRole('button', {name: 'Close study tools', exact: true})).toBeVisible({timeout: 60_000});
  expect(await violations(page, '#widget-chat-container')).toEqual([]);
});

test('reading progress, leaderboard and social badge preview support accessible controls', async ({page}) => {
  await page.goto('/vol1/progress/');
  await page.getByRole('button', {name:'Mark as read'}).first().click();
  expect(await violations(page, '.sq-track')).toEqual([]);
  await page.getByRole('button', {name:'My progress'}).click();
  await page.getByText('Weekly leaderboard', {exact:true}).click();
  await page.getByLabel('Choose an alias').fill('Ada');
  await page.getByRole('button', {name:'Start leaderboard'}).click();
  expect(await violations(page, '.sq-panel')).toEqual([]);
  await page.getByRole('button', {name:'Share First page'}).click();
  expect(await violations(page, '.sq-badge')).toEqual([]);
});

test('chapter celebrations and expanded collections are accessible on a phone', async ({page}) => {
  await page.setViewportSize({width: 360, height: 740});
  await page.goto('/vol1/13_model_serving/13_model_serving.html');
  for (const id of ['inversion', 'queuing', 'summary']) {
    const section = page.locator('#sec-' + id);
    await section.getByRole('button', {name: 'Mark as read', exact: true}).click();
    await expect(section.getByRole('button', {name: 'Mark as unread', exact: true})).toBeVisible();
  }
  await expect(page.getByRole('button', {name: 'Share badge · Request Router'})).toBeVisible();
  expect(await violations(page, '.sq-unlocked')).toEqual([]);
  await page.getByRole('button', {name: 'My progress', exact: true}).click();
  await page.locator('.sq-chapters > summary').click();
  await page.locator('.sq-milestones > summary').click();
  await expect(page.locator('.sq-chapters .sq-award').first()).toContainText('Request Router');
  expect(await violations(page, '.sq-panel')).toEqual([]);
});
