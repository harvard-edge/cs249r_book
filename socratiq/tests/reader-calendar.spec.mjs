import {expect, test} from '@playwright/test';

// Local Monday begins while UTC still says Sunday.
test.use({timezoneId: 'Europe/Zurich'});

async function begin(page) {
  await page.goto('/vol1/progress/');
  await page.getByRole('button', {name:'Mark as read', exact:true}).first().click();
  await page.getByRole('button', {name:'My progress'}).click();
  await page.getByText('Weekly leaderboard', {exact:true}).click();
  await page.getByLabel('Choose an alias').fill('Ada');
  await page.getByRole('button', {name:'Start leaderboard'}).click();
  await expect(page.getByLabel('Your weekly code')).toHaveValue('SQ1/vol1/2026-12-14/Ada/10');
}

test('an open leaderboard rolls over at local midnight with the volume and alias intact', async ({page}) => {
  await page.clock.install({time:new Date('2026-12-20T23:55:00+01:00')});
  await begin(page);
  const friend = page.getByLabel(/Paste a friend/);
  await friend.fill('SQ1/vol1/2026-12-14/Grace/15');
  await friend.press('Enter');
  await expect(page.getByRole('table')).toContainText('Grace');
  await page.clock.fastForward('06:00');
  await expect(page.getByLabel('Your weekly code')).toHaveValue('SQ1/vol1/2026-12-21/Ada/0');
  await expect(page.locator('.sq-dash-board > summary span')).toHaveText('0 XP this week');
  await expect(page.getByRole('table')).not.toContainText('Grace');
  await expect(friend).toBeFocused();
  await friend.fill('SQ1/vol1/2026-12-14/Grace/15');
  await friend.press('Enter');
  await expect(page.locator('.sq-league [role=status]')).toContainText('this volume and week');
});

test('returning after sleep refreshes streak and week without closing the dashboard', async ({page}) => {
  await page.clock.setFixedTime(new Date('2026-12-20T12:00:00+01:00'));
  await begin(page);
  await expect(page.locator('.sq-streak')).toHaveText('1-day streak');
  await page.clock.setFixedTime(new Date('2026-12-22T12:00:00+01:00'));
  await page.evaluate(() => window.dispatchEvent(new Event('focus')));
  await expect(page.locator('.sq-streak')).toBeEmpty();
  await expect(page.locator('.sq-hero')).toContainText('Personal best · 1 day');
  await expect(page.locator('.sq-hero')).toContainText('Start a streak');
  await expect(page.getByLabel('Your weekly code')).toHaveValue('SQ1/vol1/2026-12-21/Ada/0');
});
