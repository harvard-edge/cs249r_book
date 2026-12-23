import {expect, test} from '@playwright/test';

test('an unpublished volume under a mirror prefix keeps local identity across the reader and Study tools', async ({page}) => {
  const path = '/preview/course/vol5/chapter/';
  await page.route('**' + path, async route => {
    const fixture = await route.fetch({url: new URL('/vol1/progress/', route.request().url()).href});
    const body = (await fixture.text()).replace('data-volume="vol1"', 'data-volume=" VOL5 "');
    await route.fulfill({response: fixture, body});
  });
  await page.goto(path);
  await expect(page.locator('.reader-shell')).toHaveAttribute('data-volume', 'vol5');
  await page.getByRole('button', {name:'Mark as read', exact:true}).first().click();
  await expect(page.getByRole('button', {name: 'Mark as unread', exact: true}).first()).toBeVisible();
  const activity = await page.evaluate(async () => {
    const {captureParagraph} = await import('/context.js');
    return {
      book: captureParagraph(document.querySelector('#sec-inversion p')).volume,
      saved: JSON.parse(localStorage.getItem('socratiq_ledger_v1:vol5'))[0].key,
      other: localStorage.getItem('socratiq_ledger_v1:vol1'),
    };
  });
  expect(activity).toEqual({book:'vol5', saved:path + '#sec-inversion', other:null});
  await page.getByRole('button', {name:'Ask SocratiQ', exact:true}).click();
  await page.getByRole('button', {name:'Study tools', exact:true}).click();
  const study = page.locator('#widget-chat-container');
  await expect(study).toHaveAttribute('data-socratiq-volume', 'vol5');
  await study.locator('#help-btn').click();
  await expect(study.getByRole('link', {name:'SocratiQ User Guide'}))
    .toHaveAttribute('href', '/preview/course/vol5/shared/frontmatter/socratiq/socratiq.html');
});
