import {expect, test} from '@playwright/test';
import {catalog} from '../src_reader/progress/catalog.mjs';

const key = 'socratiq_reading_plan_v1';
const serving = '/vol1/13_model_serving/13_model_serving.html';
const second = '/vol2/05_collective_communication/05_collective_communication.html';
const button = (root, name) => root.getByRole('button', {name, exact: true});
const stored = page => page.evaluate(key => localStorage.getItem(key), key);

async function open(page) {
  await page.goto(serving + '?private=secret');
  await button(page, 'My progress').click();
  await button(page, 'Reading report').click();
  const dialog = page.getByRole('dialog', {name: 'Reading report', exact: true});
  await dialog.getByLabel('Report scope').selectOption('plan');
  return dialog.locator('.sq-reading-plan');
}

test('a plan previews chapters across books and persists only on Save plan', async ({page}) => {
  await page.setViewportSize({width: 320, height: 640});
  const plan = await open(page);
  await expect(plan).toContainText('0 chapters selected');
  await plan.locator('summary').nth(1).click();
  await plan.getByLabel('Collective Communication', {exact: true}).check();
  await plan.locator('summary').first().click();
  await plan.getByLabel('Model Serving', {exact: true}).check();
  await expect(plan).toContainText('2 chapters selected');
  const preview = page.locator('.sq-report .sq-preview');
  await expect(preview).toContainText('Model Serving');
  await expect(preview).toContainText('Collective Communication');
  await expect(preview).not.toContainText('secret');
  expect(await stored(page)).toBeNull();
  await button(plan, 'Save plan').click();
  await expect(plan.getByRole('status')).toContainText('Plan saved');
  expect(JSON.parse(await stored(page))).toEqual([serving, second]);
  expect(await plan.evaluate(el => el.scrollWidth <= el.clientWidth)).toBe(true);
  await expect(page.locator('main .sq-reading-plan')).toHaveCount(0);
  await open(page);
  await expect(plan).toContainText('2 chapters selected');
  await button(plan, 'Clear selection').click();
  await expect(plan).toContainText('0 chapters selected');
  await expect(button(page, 'Download PDF')).toBeDisabled();
  expect(JSON.parse(await stored(page))).toEqual([serving, second]);
  await button(plan, 'Save plan').click();
  await expect(plan.getByRole('status')).toContainText('Saved plan cleared');
  expect(await stored(page)).toBeNull();
});

test('volume selection supports keyboard toggles, partial selections and catalog-only paths', async ({page}) => {
  await page.goto('/vol1/');
  await page.evaluate(({key, serving}) => localStorage.setItem(key,
    JSON.stringify([serving, serving, 'https://example.org/private', '/vol2/other.html'])), {key, serving});
  const plan = await open(page);
  await expect(plan).toContainText('1 chapter selected');
  await expect(plan).not.toContainText('example.org');
  await plan.locator('summary').first().press('Enter');
  const all = plan.getByLabel('Select all of Volume I', {exact: true});
  await expect(all).toHaveJSProperty('indeterminate', true);
  await all.press('Space');
  const paths = catalog('vol1').map(chapter => chapter.path);
  await expect(plan).toContainText(paths.length + ' chapters selected');
  await plan.getByLabel('Model Serving', {exact: true}).uncheck();
  await expect(all).toHaveJSProperty('indeterminate', true);
  await button(plan, 'Save plan').click();
  await expect(plan.getByRole('status')).toContainText('Plan saved');
  expect(JSON.parse(await stored(page))).toEqual(paths.filter(path => path !== serving));
  await all.check();
  await all.uncheck();
  await expect(plan).toContainText('0 chapters selected');
});

test('saving a draft cannot replace another tab’s newer plan before its storage event arrives', async ({page, context}) => {
  await page.addInitScript(() => window.addEventListener('storage', event => event.stopImmediatePropagation()));
  const plan = await open(page);
  await plan.locator('summary').first().click();
  await plan.getByLabel('Model Serving', {exact: true}).check();
  const other = await context.newPage();
  await other.goto('/vol2/');
  await other.evaluate(({key, second}) => localStorage.setItem(key, JSON.stringify([second])), {key, second});
  await expect.poll(() => stored(page)).toEqual(JSON.stringify([second]));
  await button(plan, 'Save plan').click();
  await expect(plan.getByRole('status')).toContainText('changed in another tab');
  await expect(plan.getByLabel('Model Serving', {exact: true})).toBeChecked();
  expect(await stored(other)).toBe(JSON.stringify([second]));
  await button(plan, 'Reload plan').click();
  await expect(plan.getByLabel('Model Serving', {exact: true})).not.toBeChecked();
  await plan.locator('summary').nth(1).click();
  await expect(plan.getByLabel('Collective Communication', {exact: true})).toBeChecked();
});
