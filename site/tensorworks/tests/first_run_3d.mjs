// Run against a freshly built 3D HTML file, with Playwright on NODE_PATH.
import assert from "node:assert/strict";
import { createRequire } from "node:module";
import { pathToFileURL } from "node:url";
const { chromium } = createRequire(import.meta.url)("playwright");
const browser = await chromium.launch({ channel: process.env.CHANNEL });
try {
  for (const width of [1360, 390, 320]) {
    const touch = width <= 390;
    const page = await browser.newPage({
      viewport: { width, height: 844 },
      hasTouch: touch,
    });
    const errors = [];
    page.on("pageerror", (e) => errors.push(e.message));
    await page.goto(pathToFileURL(process.argv[2]).href);
    await page.evaluate(() => document.fonts.ready);
    assert.ok(
      await page.evaluate(() =>
        [...document.fonts].some(
          (f) => f.family === "Inter" && f.status === "loaded",
        ),
      ),
    );
    const press = (selector) =>
      touch ? page.tap(selector) : page.click(selector);
    await press("#ribbon");
    assert.equal(await page.evaluate(() => tool), "gpu");
    assert.ok(await page.isVisible("#brief"));
    const [x, y] = await page.evaluate((off) => {
      const [u, v] = iso(...(off ? [2, 3] : guide()));
      return [ox + u * scale, oy + v * scale];
    }, width === 320);
    if (touch) await page.touchscreen.tap(x, y);
    else await page.mouse.click(x, y);
    await page.waitForFunction(() => line.rate > 0);
    const text = await page.innerText("#brief");
    if (width === 320) assert.match(text, /Move the GPU/);
    else {
      const capacity = await page.evaluate(
        () => line.sites[state.built.findIndex((b) => b.k === "gpu")].capacity,
      );
      assert.ok(text.includes(String(capacity)));
    }
    if (touch) {
      await press("#more");
      await page.waitForSelector('#shop[data-scroll="back"]');
      await press("#more");
      await page.waitForSelector('#shop[data-scroll="more"]');
    }
    assert.deepEqual(errors, []);
    await page.close();
  }
} finally {
  await browser.close();
}
