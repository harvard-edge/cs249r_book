import {test, expect} from '@playwright/test';
import {readFile} from 'node:fs/promises';
import {achievements} from '../src_reader/progress/achievements.mjs';

test('badge preview and explicit PNG export omit the browsing URL and private data', async ({page}) => {
  await page.setViewportSize({width: 320, height: 640});
  await page.goto('/vol1/chapter/?private=secret#passage');
  await page.evaluate(async () => {
    const {showBadge} = await import('/badge.js');
    const badge = {name: 'First page', description: 'Mark a section as read', earned: true};
    showBadge({...badge, earned: false}, 'vol1');
    showBadge({...badge, name: 'Private draft'}, 'vol1');
    showBadge({...badge, name: '__proto__'}, 'vol1');
    showBadge(badge, 'vol1/?private=secret');
    showBadge(badge, 'vol1');
  });
  const modal = page.getByRole('dialog', {name: 'Share badge'});
  await expect(modal).toHaveCount(1);
  await expect(modal.getByLabel('Caption')).toHaveValue('I marked my first section as read and earned the “First page” badge!\nMachine Learning Systems, Volume I\nhttps://mlsysbook.ai/vol1/');
  expect(await modal.evaluate(el => el.scrollWidth <= el.clientWidth)).toBeTruthy();
  const pending = page.waitForEvent('download');
  await modal.getByText('Download PNG').click();
  const download = await pending;
  expect(download.suggestedFilename()).toBe('mlsysbook-vol1-first-page.png');
  const png = await readFile(await download.path());
  expect(png.toString('ascii', 1, 4)).toBe('PNG');
  expect([png.readUInt32BE(16), png.readUInt32BE(20)]).toEqual([1200, 630]);
  await page.keyboard.press('Escape');
  await expect(modal).toHaveCount(0);
});

test('native sharing requires a click, and denied actions leave manual options', async ({page}) => {
  await page.goto('/vol4/chapter/');
  await page.evaluate(async () => {
    window.shares = [];
    navigator.canShare = data => data.files[0].type === 'image/png';
    navigator.share = async data => { window.shares.push({text: data.text, title: data.title}); throw new Error('Denied'); };
    Object.defineProperty(navigator, 'clipboard', {value: null});
    const {showBadge} = await import('/badge.js');
    showBadge({name: 'On a roll', description: 'Earn XP on three consecutive days', earned: true}, 'vol4');
  });
  const dialog = page.getByRole('dialog', {name: 'Share badge'});
  await expect(dialog.getByText('Share', {exact: true})).toBeVisible();
  expect(await page.evaluate(() => window.shares)).toEqual([]);
  await dialog.getByText('Share', {exact: true}).click();
  await expect(dialog.getByRole('status')).toContainText('Could not share');
  expect(await page.evaluate(() => window.shares)).toEqual([{
    title: 'On a roll · Machine Learning Systems, Volume IV',
    text: 'I kept a three-day study streak and earned the “On a roll” badge!\nMachine Learning Systems, Volume IV\nhttps://mlsysbook.ai/vol4/'
  }]);
  await dialog.getByText('Copy caption').click();
  await expect(dialog.getByLabel('Caption')).toBeFocused();
  await dialog.getByText('Close').click();
  await expect(dialog).toHaveCount(0);
});

test('each earned badge has a distinct medal and a complete phone caption', async ({page}) => {
  await page.setViewportSize({width: 320, height: 640});
  await page.goto('/vol1/chapter/');
  // Wire the entire catalog so an added badge must have matching artwork.
  const names = achievements({everRead:false, attempted:0, best:0, practiceDays:0, chapters:0, recoveryDays:0})
    .map(badge => badge.name);
  const medals = await page.evaluate(async names => {
    const {showBadge} = await import('/badge.js');
    const designs = new Set();
    for (const name of names) {
      showBadge({name, earned: true}, 'vol1');
      const dialog = document.querySelector('dialog.sq-badge[open]');
      const caption = dialog.querySelector('textarea');
      if (!caption.value.includes('“' + name + '”') || caption.value.includes('SocratiQ') ||
          !caption.value.endsWith('Machine Learning Systems, Volume I\nhttps://mlsysbook.ai/vol1/')) {
        throw new Error('Unexpected caption for ' + name);
      }
      if (caption.scrollHeight > caption.clientHeight || dialog.scrollWidth > dialog.clientWidth) {
        throw new Error('Clipped badge preview for ' + name);
      }
      const medal = document.createElement('canvas');
      // Isolate the symbol from the badge name so text cannot mask duplicated icons.
      medal.getContext('2d').drawImage(dialog.querySelector('canvas'), 790, 200, 220, 230, 0, 0, 100, 100);
      designs.add(medal.toDataURL());
      dialog.close();
    }
    return designs.size;
  }, names);
  expect(medals).toBe(names.length);
});
