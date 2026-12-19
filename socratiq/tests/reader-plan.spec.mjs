import {expect, test} from '@playwright/test';
import {readFile} from 'node:fs/promises';
import {catalog} from '../src_reader/progress/catalog.mjs';
import {encodeCourse} from '../src_reader/progress/reports/course.mjs';
const planKey = volume => 'socratiq_reading_plan_v2:' + volume;

const legacy = 'socratiq_reading_plan_v1';
const serving = '/vol1/13_model_serving/13_model_serving.html';
const second = '/vol2/05_collective_communication/05_collective_communication.html';
const first = catalog('vol1')[0].path;
const button = (root, name) => root.getByRole('button', {name, exact: true});
const stored = (page, key = planKey('vol1')) => page.evaluate(key => localStorage.getItem(key), key);
const title = plan => plan.getByLabel('Course title', {exact: false});
const chapter = plan => plan.getByRole('checkbox', {name:'Model Serving', exact:true});
const due = plan => plan.getByLabel('Due date for Model Serving');
const status = plan => plan.getByRole('status');
const choose = (plan, raw) => plan.locator('input[type=file]').setInputFiles({
  name:'course.json', mimeType:'application/json', buffer:Buffer.from(raw),
});
const assigned = encodeCourse('vol1', [serving], {title:'ML Systems', due:{[serving]:'2028-02-29'}});

async function open(page, path = serving) {
  await page.goto(path + '?private=secret');
  await button(page, 'My progress').click();
  await button(page, 'Reading plan').click();
  const dialog = page.getByRole('dialog', {name:'Reading plan', exact:true});
  return dialog.locator('.sq-reading-plan');
}

async function save(plan) {
  await button(plan, 'Save plan').click();
  await expect(status(plan)).toHaveText(/Plan saved|Saved plan cleared/);
}

test('export a draft with due dates and preview its import before replacing or saving a plan', async ({page}) => {
  await page.setViewportSize({width:320,height:640});
  const plan = await open(page);
  await page.evaluate(() => localStorage.setItem('socratiq_report_profile_v1', JSON.stringify({name:'Private Name',studentId:'secret'})));
  await expect(plan).toContainText('0 chapters selected');
  await expect(plan).not.toContainText('Collective Communication');
  await title(plan).fill('ML Systems');
  await chapter(plan).check();
  await due(plan).fill('2028-02-29');
  await expect(plan).toContainText('1 chapter selected');
  expect(await stored(page)).toBeNull();
  const download = page.waitForEvent('download');
  await button(plan, 'Download plan').click();
  const raw = await readFile(await (await download).path(), 'utf8');
  expect(JSON.parse(raw)).toEqual(JSON.parse(assigned));
  expect(raw).not.toMatch(/Private Name|secret|studentId|progress|profile/);
  expect(await stored(page)).toBeNull();
  await button(plan, 'Clear selection').click();
  await plan.getByRole('checkbox',{name:'Introduction',exact:true}).check();
  await title(plan).fill('Earlier draft');
  await choose(plan, raw);
  const preview = plan.getByRole('region', {name:'Plan preview'});
  await expect(preview).toContainText('2028-02-29');
  await expect(button(plan, 'Save plan')).toBeDisabled();
  await expect(button(plan, 'Download plan')).toBeDisabled();
  await expect(title(plan)).toHaveValue('Earlier draft');
  await button(plan, 'Cancel import').click();
  await expect(preview).toBeHidden();
  await expect(button(plan, 'Save plan')).toBeEnabled();
  await expect(button(plan, 'Download plan')).toBeEnabled();
  await expect(title(plan)).toHaveValue('Earlier draft');
  await choose(plan, raw);
  await button(plan, 'Use this plan').click();
  await expect(title(plan)).toHaveValue('ML Systems');
  await expect(due(plan)).toHaveValue('2028-02-29');
  expect(await stored(page)).toBeNull();
  await save(plan);
  expect(JSON.parse(await stored(page))).toEqual(JSON.parse(assigned));
  await open(page);
  await expect(due(plan)).toHaveValue('2028-02-29');
  expect(await plan.evaluate(el => el.scrollWidth <= el.clientWidth)).toBe(true);
  await expect(page.locator('main .sq-reading-plan')).toHaveCount(0);
});

test('legacy selections stay separate and clearing one volume never restores its old chapters', async ({page}) => {
  await page.goto('/vol1/');
  const previous = JSON.stringify([serving, serving, 'https://example.org/private', second]);
  await page.evaluate(({legacy, previous}) => localStorage.setItem(legacy, previous), {legacy, previous});
  const plan = await open(page);
  await expect(plan).toContainText('1 chapter selected');
  await expect(chapter(plan)).toBeChecked();
  const all = plan.getByRole('checkbox', {name:'Select all of Volume I', exact:true});
  await expect(all).toHaveJSProperty('indeterminate', true);
  await all.press('Space');
  const paths = catalog('vol1').map(chapter => chapter.path);
  await expect(plan).toContainText(paths.length + ' chapters selected');
  await chapter(plan).uncheck();
  await expect(all).toHaveJSProperty('indeterminate', true);
  await save(plan);
  expect(JSON.parse(await stored(page)).chapters.map(chapter => chapter.path)).toEqual(paths.filter(path => path !== serving));
  await button(plan, 'Clear selection').click();
  await save(plan);
  await open(page);
  await expect(plan).toContainText('0 chapters selected');
  await open(page, second);
  await expect(plan).toContainText('1 chapter selected');
  await expect(plan.getByRole('checkbox',{name:'Collective Communication'})).toBeChecked();
  await expect(plan).not.toContainText('Model Serving');
  expect(await stored(page, legacy)).toEqual(previous);
  expect(await stored(page, planKey('vol2'))).toBeNull();
});

test('wrong volume and unrecognized file fields preserve the working draft and saved plan', async ({page}) => {
  const plan = await open(page);
  await chapter(plan).check();
  await save(plan);
  const before = await stored(page);
  await title(plan).fill('Keep my edits');
  for (const invalid of [encodeCourse('vol2', [second], {title:'Different book',due:{}}),
    JSON.stringify({...JSON.parse(assigned), studentId:'private'}), 'not JSON']) {
    await choose(plan, invalid);
    await expect(status(plan)).toContainText('Cannot import');
    await expect(button(plan, 'Save plan')).toBeEnabled();
    await expect(button(plan, 'Download plan')).toBeEnabled();
    await expect(button(plan, 'Use this plan')).toBeHidden();
    await expect(title(plan)).toHaveValue('Keep my edits');
    expect(await stored(page)).toEqual(before);
  }
});

test('a stale draft cannot replace another tab’s newer plan before its storage event arrives', async ({page, context}) => {
  await page.addInitScript(() => window.addEventListener('storage', event => event.stopImmediatePropagation()));
  const plan = await open(page);
  await chapter(plan).check();
  const other = await context.newPage();
  await other.goto('/vol1/');
  const raw = encodeCourse('vol1', [first], {title:'Newer plan',due:{}});
  await other.evaluate(({key,raw}) => localStorage.setItem(key,raw), {key:planKey('vol1'),raw});
  await expect.poll(() => stored(page)).toEqual(raw);
  await button(plan, 'Save plan').click();
  await expect(status(plan)).toContainText('changed in another tab');
  await expect(chapter(plan)).toBeChecked();
  expect(await stored(other)).toBe(raw);
  await button(plan, 'Reload plan').click();
  await expect(chapter(plan)).not.toBeChecked();
  await expect(title(plan)).toHaveValue('Newer plan');
});

test('a phone reader can save from the last chapter and cancel an accidental dismissal', async ({page}) => {
  await page.setViewportSize({width:320,height:640});
  const plan = await open(page);
  const last = plan.locator('input[type=checkbox]').last();
  await last.check();
  await expect(button(plan,'Save plan')).toBeInViewport();
  page.once('dialog', prompt => prompt.dismiss());
  await page.keyboard.press('Escape');
  await expect(last).toBeChecked();
  await save(plan);
  await page.keyboard.press('Escape');
  await expect(button(page, 'Reading plan')).toBeFocused();
});

test('instructor hands a plan to a fresh mobile reader who completes it and downloads a report', async ({page, browser}) => {
  const plan = await open(page);
  await title(plan).fill('Serving seminar');
  await chapter(plan).check();
  await due(plan).fill('2028-02-29');
  await save(plan);
  const file = page.waitForEvent('download');
  await button(plan, 'Download plan').click();
  const syllabus = await (await file).path();

  const student = await browser.newContext({
    baseURL: new URL(page.url()).origin, viewport: {width:375, height:812},
    storageState: {cookies:[], origins:[]},
  });
  try {
    const phone = await student.newPage();
    const editor = await open(phone, '/vol1/');
    await expect(title(editor)).toHaveValue('');
    const picker = phone.waitForEvent('filechooser');
    await button(editor, 'Import plan').click();
    await (await picker).setFiles(syllabus);
    await expect(button(editor, 'Use this plan')).toBeVisible();
    await expect(button(editor, 'Save plan')).toBeDisabled();
    await button(editor, 'Use this plan').click();
    await save(editor);
    await phone.keyboard.press('Escape');
    await phone.getByRole('link', {name:/Next assignment · Model Serving/}).click();
    for (const id of ['inversion', 'queuing', 'summary']) {
      const section = phone.locator('#sec-' + id);
      await button(section, 'Mark as read').click();
      await expect(button(section, 'Mark as unread')).toBeVisible();
    }
    await phone.reload();
    await button(phone, 'My progress').click();
    await expect(phone.getByText(/1 of 1 assigned chapter complete/)).toBeVisible();
    await button(phone, 'Reading report').click();
    await phone.getByLabel('Report scope').selectOption('volume');
    await expect(phone.getByLabel('Assigned chapters only')).toBeChecked();
    await expect(phone.locator('.sq-preview li')).toHaveCount(1);
    await expect(phone.locator('.sq-preview li')).toContainText('Model Serving');
    await phone.getByLabel('Name', {exact:true}).fill('Sample Student');
    const pdf = phone.waitForEvent('download');
    await button(phone, 'Download PDF').click();
    const bytes = await readFile(await (await pdf).path());
    expect(bytes.subarray(0, 5).toString()).toBe('%PDF-');
    expect(await page.evaluate(() => JSON.stringify(localStorage))).not.toContain('Sample Student');
  } finally {
    await student.close();
  }
});
