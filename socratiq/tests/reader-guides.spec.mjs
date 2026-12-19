import {test, expect} from '@playwright/test';
import AxeBuilder from '@axe-core/playwright';

const guide = page => page.getByRole('dialog', {name:'SocratiQ guides'});
const launch = page => page.getByRole('button', {name:'Ask SocratiQ', exact:true});
const opener = page => page.getByRole('button', {name:'Guides', exact:true});

test('feature guides are opt-in, searchable and replayable without restarting onboarding', async ({page}) => {
  await page.goto('/vol1/chapter/');
  await launch(page).click();
  await expect(guide(page)).toHaveCount(0);
  await opener(page).click();
  const panel = guide(page);
  await expect(panel.getByText('New', {exact:true}).first()).toBeVisible();
  await panel.getByLabel('Search guides').fill('backup');
  await panel.getByText('Back up and restore progress').click();
  await expect(panel.getByText(/Without a backup/)).toBeVisible();
  await panel.getByText('Save progress to a private folder').click();
  await expect(panel.getByText(/Reloading, leaving the page/)).toBeVisible();
  await panel.getByRole('button',{name:'Mark all seen'}).click();
  await page.keyboard.press('Escape');
  await expect(opener(page)).toBeFocused();
  await page.reload();
  await launch(page).click();
  await opener(page).click();
  await expect(panel.getByText('New', {exact:true}).first()).toBeHidden();
  await expect(page.getByRole('dialog',{name:'SocratiQ guided tour'})).toBeHidden();
  await panel.getByText('Learning preferences',{exact:true}).click();
  await panel.getByRole('button',{name:'Show me'}).click();
  await expect(page.locator('.reader-preferences > summary')).toBeFocused();
  await expect(page.locator('.reader-preferences')).not.toHaveAttribute('open','');
});

test('dashboard guides fit a narrow screen and do not dismiss the dashboard', async ({page}) => {
  await page.setViewportSize({width:320,height:600});
  await page.goto('/vol1/progress/');
  await page.getByRole('button',{name:'My progress'}).click();
  await opener(page).click();
  const panel = guide(page);
  await expect(panel.locator('summary').first()).toContainText('Mark a section');
  expect(await panel.evaluate(el => el.scrollWidth <= el.clientWidth)).toBe(true);
  await panel.getByText('Weekly leaderboard with friends').click();
  const {violations} = await new AxeBuilder({page}).include('.sq-guides').withTags(['wcag2a','wcag2aa','wcag21a','wcag21aa']).analyze();
  expect(violations.map(rule => rule.id)).toEqual([]);
  await page.keyboard.press('Escape');
  await expect(opener(page)).toBeFocused();
});

test('switching provider clears the draft key and consent before connecting', async ({page}) => {
  await page.goto('/vol1/chapter/');
  await launch(page).click();
  await page.locator('.reader-footnote-link').click();
  const draft = page.locator('.reader-byok-key');
  const remember = page.locator('.reader-byok-remember');
  await draft.fill('example-entry-for-this-test');
  await remember.check();
  await page.locator('.reader-byok-provider').selectOption('anthropic');
  await expect(draft).toHaveValue('');
  await expect(remember).not.toBeChecked();
});

test('the opt-in chapter guide highlights the shelf without expanding it', async ({page}) => {
  await page.goto('/vol1/13_model_serving/13_model_serving.html');
  await page.getByRole('button', {name: 'My progress'}).click();
  await opener(page).click();
  const topic = guide(page).locator('details').filter({hasText: 'Collect chapter badges'});
  await topic.locator('summary').click();
  await topic.getByRole('button', {name: 'Show me'}).click();
  await expect(page.locator('.sq-chapters > summary')).toBeFocused();
  await expect(page.locator('.sq-chapters')).not.toHaveAttribute('open', '');
});
