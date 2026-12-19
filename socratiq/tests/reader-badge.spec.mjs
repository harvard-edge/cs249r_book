import {test, expect} from '@playwright/test';
import {readFile} from 'node:fs/promises';
import {collection} from '../src_reader/progress/collection.mjs';
import {createLedger} from '../src_reader/progress/ledger.mjs';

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
  await expect(dialog.getByText('Share image…', {exact: true})).toBeVisible();
  expect(await page.evaluate(() => window.shares)).toEqual([]);
  await dialog.getByText('Share image…', {exact: true}).click();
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
  const open = volume => createLedger(volume, {storage: null});
  const names = collection('vol1', open('vol1'), open)().habits.map(badge => badge.name);
  expect(names).toEqual(expect.arrayContaining(['Welcome back', 'Debugged it', 'Beyond the chapter']));
  const medals = await page.evaluate(async names => {
    const {showBadge} = await import('/badge.js');
    const designs = new Set();
    for (const name of names) {
      showBadge({name, earned: true}, 'vol1');
      const dialog = document.querySelector('dialog.sq-badge[open]');
      const details = dialog.querySelector('details');
      if (details.open) throw new Error('Caption should start collapsed');
      const toggled = new Promise(resolve => details.addEventListener('toggle', resolve, {once:true}));
      details.open = true;
      await toggled;
      const caption = dialog.querySelector('textarea');
      const target = name === 'Beyond the chapter'
        ? 'Machine Learning Systems\nhttps://mlsysbook.ai/'
        : 'Machine Learning Systems, Volume I\nhttps://mlsysbook.ai/vol1/';
      if (!caption.value.includes('“' + name + '”') || caption.value.includes('SocratiQ') ||
          !caption.value.endsWith(target)) {
        throw new Error('Unexpected caption for ' + name);
      }
      if (caption.scrollHeight > caption.clientHeight || dialog.scrollWidth > dialog.clientWidth) {
        throw new Error('Clipped badge preview for ' + name);
      }
      const medal = document.createElement('canvas');
      // Isolate the symbol from the badge name so text cannot mask duplicated icons.
      medal.getContext('2d').drawImage(dialog.querySelector('canvas'), 770, 152, 326, 326, 0, 0, 100, 100);
      designs.add(medal.toDataURL());
      dialog.close();
    }
    return designs.size;
  }, names);
  expect(medals).toBe(names.length);
});

test('content shares use the public catalog even on another page with a private URL', async ({page}) => {
  await page.setViewportSize({width: 320, height: 640});
  await page.goto('/vol1/chapter/?PRIVATE_QUERY#PRIVATE_ANCHOR');
  await page.evaluate(async () => {
    const {showBadge} = await import('/badge.js');
    const input = {kind: 'chapter', id: '13_model_serving', name: 'PRIVATE_NAME', title: 'PRIVATE_TITLE',
      path: 'https://example.org/PRIVATE_PATH', earned: true, practiced: true, revisited: true};
    showBadge({...input, earned: false}, 'vol1');
    showBadge({...input, id: '__proto__'}, 'vol1');
    showBadge({...input, kind: 'other'}, 'vol1');
    showBadge(input, 'vol2');
    showBadge(input, 'vol1');
  });
  const modal = page.getByRole('dialog', {name: 'Share badge'});
  await expect(modal).toHaveCount(1);
  await expect(modal.getByLabel('Caption')).toHaveValue(
    'I earned the “Request Router” badge! I read, practiced and revisited this chapter.\n' +
    'Model Serving · Machine Learning Systems, Volume I\nhttps://mlsysbook.ai/vol1/13_model_serving/13_model_serving.html');
  await expect(modal.locator('canvas')).toHaveAttribute('aria-label', /^Request Router\. Model Serving/);
  await expect(modal.getByText('Download PNG')).toBeEnabled();
  await modal.getByText('Preview caption').click();
  await expect.poll(() => modal.evaluate(el => {
    const field = el.querySelector('textarea');
    return el.scrollWidth <= el.clientWidth && field.scrollHeight <= field.clientHeight;
  })).toBeTruthy();
});

test('collection shares honor scope, with caption fallback if encoding fails', async ({page}) => {
  await page.goto('/vol1/chapter/');
  const results = await page.evaluate(async () => {
    const {showBadge} = await import('/badge.js');
    HTMLCanvasElement.prototype.toBlob = callback => callback(null);
    return [['part', 'vol1-foundations'], ['volume', 'vol1'], ['series', 'series']].map(([kind, id]) => {
      showBadge({kind, id, earned: true}, 'vol1');
      const modal = document.querySelector('dialog.sq-badge[open]');
      const caption = modal.querySelector('textarea').value;
      if (!modal.querySelector('[role=status]').textContent.includes('Image unavailable')) {
        throw new Error('Missing fallback for ' + kind);
      }
      modal.close();
      return caption;
    });
  });
  expect(results[0]).toContain('https://mlsysbook.ai/vol1/parts/foundations_principles.html');
  expect(results[1]).toMatch(/Volume I complete[\s\S]*https:\/\/mlsysbook.ai\/vol1\/$/);
  expect(results[2]).toMatch(/Systems Scholar[\s\S]*https:\/\/mlsysbook.ai\/$/);
});

test('chapter illustrations are distinct and both upgrade pins fit at shelf and export sizes', async ({page}) => {
  await page.goto('/vol1/chapter/');
  const issues = await page.evaluate(async () => {
    const {catalog, volumes} = await import('/catalog.mjs');
    const {drawAward} = await import('/enamel.js');
    const issues = [];
    for (const volume of volumes.keys()) {
      const designs = new Set();
      for (const chapter of catalog(volume)) {
        for (const size of [44, 326]) {
          const canvas = document.createElement('canvas');
          canvas.width = canvas.height = size + 4;
          const ctx = canvas.getContext('2d', {willReadFrequently: true});
          ctx.translate(2, 2);
          const badge = {...chapter, kind: 'chapter', earned: true, practiced: true, revisited: true};
          drawAward(ctx, size, badge, volume);
          const id = [volume, chapter.id, size].join('/');
          const pixels = ctx.getImageData(0, 0, size + 4, size + 4).data;
          if (!pixels.some(value => value)) issues.push('empty ' + id);
          for (let y = 0; y < size + 4; y++) {
            for (let x = 0; x < size + 4; x++) {
              if (x >= 2 && x < size + 2 && y >= 2 && y < size + 2) continue;
              if (pixels[((size + 4) * y + x) * 4 + 3]) issues.push('overflow ' + id);
            }
          }
          if (size === 44) {
            const image = canvas.toDataURL();
            if (designs.has(image)) issues.push('duplicate ' + id);
            designs.add(image);
          }
        }
      }
    }
    return [...new Set(issues)];
  });
  expect(issues).toEqual([]);
});

test('social drafts open only on request with public data, even without a PNG', async ({page, context}) => {
  const requests = [];
  await context.route(/^https:\/\/(x\.com|www\.linkedin\.com)\//, async route => {
    requests.push(route.request().headers().referer);
    await route.fulfill({contentType: 'text/html', body: '<title>Draft</title>'});
  });
  await page.setViewportSize({width:320, height:568});
  await page.goto('/vol1/chapter/?PRIVATE#private');
  await page.evaluate(async () => {
    HTMLCanvasElement.prototype.toBlob = callback => callback(null);
    const {showBadge} = await import('/badge.js');
    showBadge({kind:'chapter', id:'13_model_serving', earned:true, title:'PRIVATE', path:'/PRIVATE'}, 'vol1');
  });
  const modal = page.getByRole('dialog', {name:'Share badge'});
  await expect(modal.getByRole('status')).toContainText('Image unavailable');
  const link = 'https://mlsysbook.ai/vol1/13_model_serving/13_model_serving.html';
  const caption = await modal.getByLabel('Caption').inputValue();
  expect(requests).toEqual([]);
  for (const [name, destination, fields] of [
    [/Share on X/, 'https://x.com/intent/tweet', {text: caption.slice(0, -link.length - 1), url:link}],
    [/Share on LinkedIn/, 'https://www.linkedin.com/sharing/share-offsite/', {url:link}],
  ]) {
    const [popup] = await Promise.all([context.waitForEvent('page'), modal.getByRole('link', {name}).click()]);
    await popup.waitForLoadState();
    const url = new URL(popup.url());
    expect(url.origin + url.pathname).toBe(destination);
    expect(Object.fromEntries(url.searchParams)).toEqual(fields);
    expect(url.href).not.toContain('PRIVATE');
    expect(await popup.evaluate(() => window.opener === null)).toBe(true);
    await popup.close();
    await expect(modal).toBeVisible();
  }
  expect(requests).toEqual([undefined, undefined]);
});

test('Copy link uses only the canonical URL and caption preview stays optional', async ({page}) => {
  await page.setViewportSize({width:320, height:568});
  await page.goto('/vol1/chapter/?PRIVATE#private');
  await page.evaluate(async () => {
    Object.defineProperty(navigator, 'clipboard', {configurable:true, value:{
      writeText: async text => { window.copied = text; },
    }});
    const {showBadge} = await import('/badge.js');
    showBadge({kind:'chapter', id:'13_model_serving', earned:true}, 'vol1');
  });
  const modal = page.getByRole('dialog', {name:'Share badge'});
  const url = 'https://mlsysbook.ai/vol1/13_model_serving/13_model_serving.html';
  const caption = modal.getByLabel('Caption', {exact:true});
  await expect(caption).toBeHidden();
  await modal.getByText('Copy link').click();
  expect(await page.evaluate(() => window.copied)).toBe(url);
  await modal.getByText('Copy caption').click();
  expect(await page.evaluate(() => window.copied)).toBe(await caption.inputValue());
  await expect(caption).toBeHidden();
  await modal.getByText('Preview caption').click();
  await expect(caption).toBeVisible();
  await expect.poll(() => caption.evaluate(el => el.scrollHeight <= el.clientHeight)).toBe(true);
  await page.evaluate(() => { navigator.clipboard.writeText = () => Promise.reject(); });
  await modal.getByText('Copy link').click();
  await expect(modal.getByLabel('Public link')).toHaveValue(url);
  await expect(modal.getByLabel('Public link')).toBeFocused();
});
