// Regressions from playtesting the offline build in multiple tabs.
import assert from "node:assert/strict";
import { createRequire } from "node:module";
import { pathToFileURL } from "node:url";
const engine = createRequire(import.meta.url)("playwright")[
  process.env.ENGINE || "chromium"
];
const url = process.argv[2]
  ? pathToFileURL(process.argv[2]).href
  : new URL("../../assets/games/copper-valley.html", import.meta.url).href;
const browser = await engine.launch({ channel: process.env.CHANNEL });
try {
  const context = await browser.newContext({ offline: true });
  context.setDefaultTimeout(6000);
  const errors = [];
  context.on("weberror", (e) => errors.push(e.error().message));
  const a = await context.newPage(),
    b = await context.newPage();
  await a.goto(url);
  await a.click("#pause");
  // A first purchase can exhaust the budget before production starts.
  const install = async (k) => {
    await a.click('[data-k="' + k + '"]');
    await a.mouse.click(
      ...(await a.evaluate(() => [ox + scale * 96, oy + scale * 96])),
    );
  };
  const balance = () => a.evaluate(() => state.cash);
  const initial = await balance();
  await install("cpu");
  const paid = await balance();
  assert.ok(paid < initial);
  await a.waitForFunction(() => $("ribbon").textContent.includes("undo"));
  assert.ok(await a.evaluate(() => !guide()));
  await a.click("#rewind");
  assert.equal(await balance(), initial);
  await a.keyboard.press("z");
  assert.equal(await balance(), paid);
  await a.reload();
  await a.click("#pause");
  await a.click("#rewind");
  assert.equal(await balance(), initial);
  assert.equal(await a.evaluate(() => state.built.length), 2);
  console.log("First-purchase recovery, redo and reload passed.");
  await b.goto(url + "#game=silicon");
  await b.click("#returnMap");
  assert.equal(b.url(), url);
  await b.click('[data-trip="brakes"]');
  await b.reload();
  await b.locator("iframe[data-id=brakes]").waitFor();
  await b.goto(url + "#game=checkpoint");
  await b.locator("iframe[data-id=checkpoint]").waitFor();
  await a.click("[data-k=gpu]");
  await a.mouse.click(
    ...(await a.evaluate(() => [ox + scale * 96, oy + scale * 96])),
  );
  assert.equal(await a.evaluate(() => state.built.length), 3);
  const f = b.frameLocator("iframe");
  for (const choice of [6, 14, 0, 0, 0, 6, 4, 0, 0])
    await f
      .locator(
        choice ? '[aria-label="Checkpoint at step ' + choice + '"]' : "#action",
      )
      .click();
  await a.waitForFunction(() => state.stamps.includes("checkpoint"));
  await b.click("#returnMap");
  await b.reload();
  assert.equal(await b.evaluate(() => state.built.length), 3);
  assert.deepEqual(await b.evaluate(() => state.stamps), ["checkpoint"]);
  console.log(
    "Shared layout and stamp retained. Hash return, reload and navigation passed.",
  );
  await context.close();
  const p = await browser.newPage({ viewport: { width: 320, height: 568 } });
  await p.addInitScript(() =>
    Object.defineProperty(window, "localStorage", {
      get() {
        throw Error("Storage denied");
      },
    }),
  );
  await p.goto(url);
  await p.click("#atlas");
  await p.click("#guide");
  for (const id of await p
    .locator("#stop option")
    .evaluateAll((items) => items.map((it) => it.value))) {
    await p.selectOption("#stop", id);
    await p.locator("details").last().locator("summary").click();
    assert.ok(
      await p
        .locator("#modal")
        .evaluate((m) => m.scrollWidth <= m.clientWidth + 1),
      id,
    );
  }
  await p.click("#backMap");
  await p.click("[data-close]");
  await p.click("#menu");
  assert.match(await p.innerText("#modal"), /Session only/);
  assert.deepEqual(errors, []);
  console.log(
    "Guide entries fit narrow viewport. Storage disabled fallback passed.",
  );
} finally {
  await browser.close();
}
