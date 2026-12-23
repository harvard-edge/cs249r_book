import {test, expect} from '@playwright/test';
import AxeBuilder from '@axe-core/playwright';
import {inflateSync} from 'node:zlib';
import {readFile} from 'node:fs/promises';

const path = '/vol1/13_model_serving/13_model_serving.html';
const button = (root, name) => root.getByRole('button', {name, exact:true});
const profileKey = 'socratiq_report_profile_v2:vol1';
const open = async page => {
  await button(page, 'My progress').click();
  await button(page, 'Reading report').click();
  return page.getByRole('dialog', {name:'Reading report'});
};

test('chapter PDF is local, has no hidden chat startup and keeps optional identity out of other exports', async ({page}) => {
  await page.goto(path + '?PRIVATE_QUERY');
  await button(page,'Mark as read').first().click();
  const requests = [];
  page.on('request', request => requests.push([request.url(), request.method(), request.postData()]));
  const report = await open(page);
  await expect(report.locator('.sq-preview')).toContainText('1 of 3 sections read');
  await report.getByLabel('Name', {exact:true}).fill('PRIVATE_STUDENT');
  await report.getByLabel('Student ID').fill('PRIVATE_ID');
  expect(requests).toEqual([]);
  const pending = page.waitForEvent('download');
  await button(report,'Download PDF').click();
  const download = await pending;
  expect(download.suggestedFilename()).toMatch(/^mlsysbook-chapter-\d+\.pdf$/);
  const bytes = await readFile(await download.path());
  expect(bytes.subarray(0,5).toString()).toBe('%PDF-');
  const streams = [...bytes.toString('latin1').matchAll(/\bstream\n([\s\S]*?)\nendstream/g)];
  const text = streams.map(([, raw]) => inflateSync(Buffer.from(raw, 'latin1')).toString('latin1')).join('');
  expect(text).toContain('PRIVATE_STUDENT');
  expect(text).toContain('PRIVATE_ID');
  expect(text).not.toContain('PRIVATE_QUERY');
  await expect(page.locator('#widget-chat-container')).toHaveCount(0);
  expect(requests).toEqual([[new URL('/study.js',page.url()).href, 'GET', null]]);
  expect(await page.evaluate(() => JSON.stringify([localStorage, sessionStorage]))).not.toContain('PRIVATE_STUDENT');
  await button(report,'Save profile').click();
  await expect.poll(() => page.evaluate(key => localStorage.getItem(key), profileKey)).toContain('PRIVATE_STUDENT');
  await page.keyboard.press('Escape');
  await expect(button(page,'Reading report')).toBeFocused();
  const backup = page.waitForEvent('download');
  await button(page,'Download backup').click();
  expect(await readFile(await (await backup).path(),'utf8')).not.toMatch(/PRIVATE_STUDENT|PRIVATE_ID/);
  await button(page,'Reading report').click();
  await expect(report.getByLabel('Name',{exact:true})).toHaveValue('PRIVATE_STUDENT');
  await button(report,'Clear profile').click();
  await expect(report.getByLabel('Name',{exact:true})).toHaveValue('');
  await expect.poll(() => page.evaluate(key => localStorage.getItem(key), profileKey)).toBeNull();
  await page.evaluate(() => window.SocratiqStudy.open().then(() => true));
  await expect(page.locator('#widget-chat-container')).toHaveCount(1);
});

test('a delayed PDF cannot export a removed name', async ({page}) => {
  let release;
  const gate = new Promise(resolve => { release = resolve; });
  await page.route('**/study.js', async route => { await gate; await route.continue(); });
  await page.goto(path);
  const report = await open(page);
  const files = [];
  page.on('download', file => files.push(file.suggestedFilename()));
  const name = report.getByLabel('Name', {exact:true});
  await name.fill('Old Name');
  await button(report,'Download PDF').click();
  await expect(report.locator('.sq-report-status')).toContainText('Preparing');
  await name.fill('');
  release();
  await expect(report.locator('.sq-report-status')).toContainText('Report changed');
  expect(files).toEqual([]);
});

test('the report is keyboard accessible and refreshes after marks or plan changes in another tab', async ({page,context}) => {
  await page.setViewportSize({width:320,height:640});
  await page.goto(path);
  const report = await open(page);
  const other = await context.newPage();
  await other.goto(path);
  await button(other,'Mark as read').first().click();
  await expect(report.locator('.sq-preview')).toContainText('1 of 3 sections read');
  const scope = report.getByLabel('Report scope');
  await expect(scope.locator('option')).toHaveText(['This chapter', 'This volume']);
  await scope.selectOption('volume');
  await report.getByLabel('Assigned chapters only').check();
  await expect(button(report,'Download PDF')).toBeDisabled();
  await other.evaluate(path => localStorage.setItem('socratiq_reading_plan_v1',JSON.stringify([path])), path);
  await expect(report.locator('.sq-preview')).toContainText('Model Serving');
  await expect(button(report,'Download PDF')).toBeEnabled();
  await expect(report.locator('.sq-preview li')).toHaveCount(1);
  await other.evaluate(() => localStorage.removeItem('socratiq_reading_plan_v1'));
  await expect(button(report,'Download PDF')).toBeDisabled();
  await report.getByLabel('Assigned chapters only').uncheck();
  await expect(report.locator('.sq-preview')).toContainText('ML Operations');
  await expect(report.locator('.sq-preview')).not.toContainText('Collective Communication');
  expect(await report.evaluate(el => el.scrollWidth <= el.clientWidth)).toBe(true);
  const audit = await new AxeBuilder({page}).include('.sq-report').withTags(['wcag2a','wcag2aa','wcag21a','wcag21aa']).analyze();
  expect(audit.violations.map(item => item.id)).toEqual([]);
});

test('print fallback is available when PDF tools cannot load', async ({page}) => {
  await page.route('**/study.js', route => route.abort());
  await page.goto('/vol1/');
  const report = await open(page);
  await expect(report.getByLabel('Report scope')).toHaveValue('volume');
  await button(report,'Download PDF').click();
  await expect(report.locator('.sq-report-status')).toContainText('Try Print');
  await expect(button(report,'Print')).toBeEnabled();
});

test('saved plan summary reopens the same selection and reflects earned badges', async ({page}) => {
  await page.goto(path);
  await page.evaluate(path => localStorage.setItem('socratiq_reading_plan_v1',JSON.stringify([path])), path);
  for (const section of await page.locator('section.level2').all()) {
    await button(section, 'Mark as read').click();
    await expect(button(section, 'Mark as unread')).toBeVisible();
  }
  await button(page, 'My progress').click();
  await expect(page.locator('.sq-book-meter')).toHaveAttribute('max','1');
  await expect(page.locator('.sq-book-meter')).toHaveAttribute('value','1');
  await button(page,'Reading report').click();
  await page.getByLabel('Report scope').selectOption('volume');
  await expect(page.getByLabel('Assigned chapters only')).toBeChecked();
  await expect(page.locator('.sq-preview li')).toHaveCount(1);
  await expect(page.locator('.sq-preview')).toContainText('Badge earned');
  await page.keyboard.press('Escape');
  await expect(button(page,'Reading report')).toBeFocused();
});

test('an older global profile requires consent and cannot fill a different book', async ({page}) => {
  await page.goto(path);
  await page.evaluate(() => localStorage.setItem('socratiq_report_profile_v1', JSON.stringify({
    name:'Old profile',course:'Private course',studentId:'PRIVATE-ID',
  })));
  const report = await open(page);
  await expect(report.getByLabel('Student ID')).toHaveValue('');
  await button(report,'Load shared details').click();
  await expect(report.getByLabel('Student ID')).toHaveValue('PRIVATE-ID');
  await button(report,'Save profile').click();
  await expect.poll(() => page.evaluate(key => localStorage.getItem(key),profileKey)).toContain('PRIVATE-ID');
  await page.goto('/vol2/');
  await open(page);
  await expect(report.getByLabel('Student ID')).toHaveValue('');
  await button(report,'Remove shared profile').click();
  await expect.poll(() => page.evaluate(() => localStorage.getItem('socratiq_report_profile_v1'))).toBeNull();
  await page.goto(path);
  await open(page);
  await expect(report.getByLabel('Student ID')).toHaveValue('PRIVATE-ID');
});

test('a damaged plan never silently broadens an assigned report', async ({page}) => {
  await page.goto('/vol1/');
  await page.evaluate(() => localStorage.setItem('socratiq_reading_plan_v2:vol1', '{broken'));
  const report = await open(page);
  await expect(report.getByLabel('Assigned chapters only')).toBeChecked();
  await expect(report.getByText(/Saved plan unavailable/).first()).toBeVisible();
  await expect(button(report,'Download PDF')).toBeDisabled();
  await expect(button(report,'Print')).toBeDisabled();
  await report.getByLabel('Assigned chapters only').uncheck();
  await expect(report.locator('.sq-preview')).toContainText('Model Serving');
  await expect(button(report,'Download PDF')).toBeEnabled();
});

for (const action of ['Print', 'Download PDF']) {
  test(action + ' requires review when the plan changes before the storage event', async ({page, context}) => {
    const key = 'socratiq_reading_plan_v1';
    await page.addInitScript(() => window.addEventListener('storage', event => event.stopImmediatePropagation()));
    await page.goto('/vol1/');
    await page.evaluate(([key, path]) => localStorage.setItem(key, JSON.stringify([path])), [key, path]);
    const report = await open(page);
    await expect(report.locator('.sq-preview li')).toHaveCount(1);
    const other = await context.newPage();
    await other.goto('/vol1/');
    await other.evaluate(key => localStorage.setItem(key, '[]'), key);
    await button(report, action).click();
    await expect(report.getByRole('status').filter({hasText:'Report changed'})).toBeVisible();
    await expect(button(report, action)).toBeDisabled();
    await expect(report.locator('.sq-preview')).toHaveCount(0);
  });
}
