import assert from "node:assert/strict";
import { createRequire } from "node:module";
import { pathToFileURL } from "node:url";
const engine = createRequire(import.meta.url)("playwright")[
  process.env.ENGINE || "chromium"
];
const url = process.argv[2]
  ? pathToFileURL(process.argv[2]).href
  : new URL("../../assets/games/copper-valley.html", import.meta.url).href;
(async () => {
  const b = await engine.launch({ channel: process.env.CHANNEL });
  try {
    for (const mobile of [false, true]) {
      const p = await b.newPage({
        viewport: mobile
          ? { width: 390, height: 844 }
          : { width: 1360, height: 840 },
        hasTouch: mobile,
      });
      const capture = (name) =>
        process.env.SHOTS
          ? p.screenshot({
              path: process.env.SHOTS + "/" + name + mobile + ".png",
            })
          : Promise.resolve();
      const errors = [];
      p.on("pageerror", (e) => errors.push(e.message));
      await p.addInitScript(() => {
        const raf = requestAnimationFrame;
        let time = performance.now();
        window.requestAnimationFrame = (fn) => raf(() => fn((time += 120)));
      });
      await p.goto(url);
      p.setDefaultTimeout(7000);
      const click = (s) => (mobile ? p.locator(s).tap() : p.locator(s).click());
      const tile = async (i, j) => {
        const [x, y] = await p.evaluate(
          ([i, j]) => {
            const [x, y] = iso(i, j);
            return [ox + x * scale, oy + y * scale];
          },
          [i, j],
        );
        if (mobile) await p.touchscreen.tap(x, y);
        else await p.mouse.click(x, y);
      };
      async function build(k, i, j) {
        await p.waitForFunction((k) => state.cash >= parts[k].cost, k);
        await click('[data-k="' + k + '"]');
        await tile(i, j);
        assert.equal(await p.evaluate(([i, j]) => used(i, j)?.k, [i, j]), k);
      }
      // A change can complete an order immediately if its volume has been
      // delivered. Hold the clock until the floor plan is closed.
      async function editTile(i, j, action) {
        await click("#pause");
        await click("#plan");
        await tile(i, j);
        await action();
        await click("#plan");
        await click("#pause");
      }
      async function upgrade(i, j) {
        await p.waitForFunction(
          ([i, j]) => state.cash >= upgradeCost(used(i, j)),
          [i, j],
        );
        await editTile(i, j, () => click("#upgrade"));
      }
      async function policy(i, j, mode) {
        await editTile(i, j, async () => {
          await click("#pop > button.primary");
          await click('[data-mode="' + mode + '"]');
        });
      }
      async function next() {
        assert.ok(await p.evaluate(() => line.rate >= order(state.level).pace));
        console.log(
          mobile,
          await p.evaluate(() => [
            state.level,
            line.rate,
            state.cash,
            state.shipped,
            document.querySelector("#ribbon").innerText,
          ]),
        );
        await p.waitForSelector("#claim", { timeout: 18000 });
        await capture("lv" + (await p.evaluate(() => state.level)));
        if (await p.locator("#detour").count()) {
          const before = await p.evaluate(() => [
            state.level,
            state.cash,
            state.shipped,
            state.prize,
          ]);
          await click("#detour");
          await p.waitForSelector("#modal iframe");
          await click("#returnMap");
          assert.deepEqual(
            await p.evaluate(() => [
              state.level,
              state.cash,
              state.shipped,
              state.prize,
            ]),
            before,
          );
          assert.equal(new URL(p.url()).hash, "");
        }
        await click("#claim");
      }
      try {
        await click("#speed");
        await click("#speed");
        await build("gpu", 3, 1);
        await next();
        await build("power", 1, 3);
        await upgrade(2, 1);
        await upgrade(3, 1);
        await next();
        await build("net", 4, 2);
        await upgrade(1, 1);
        await upgrade(3, 1);
        await next();
        await build("agent", 5, 3);
        await upgrade(5, 3);
        await upgrade(1, 3);
        await next();
        await build("bot", 5, 4);
        await upgrade(5, 4);
        await upgrade(4, 2);
        await upgrade(2, 1);
        await build("gpu", 2, 2);
        await upgrade(1, 3);
        await next();
        await build("data", 1, 2);
        await upgrade(1, 2);
        await upgrade(1, 1);
        await upgrade(4, 2);
        await upgrade(2, 2);
        await build("power", 4, 4);
        await capture("final");
        await next();
        await upgrade(2, 2);
        await policy(5, 3, "cache");
        await capture("midnight");
        await next();
        await upgrade(4, 4);
        await build("cpu", 0, 1);
        await upgrade(0, 1);
        await policy(5, 3, "batch");
        await capture("storm");
        await next();
        await policy(5, 3, "steady");
        await build("net", 3, 2);
        await policy(5, 4, "remote");
        await capture("frost");
        await next();
        await p.waitForSelector("#guide");
        await capture("complete");
        await click("[data-close]");
        await p.reload();
        assert.equal(await p.evaluate(() => state.level), 10);
        await click("#atlas");
        await click("#history");
        await capture("log");
        assert.ok(
          await p.evaluate(() =>
            state.history.some(
              (h) =>
                h.action === "New contract" && h.level === 9 && h.from && h.to,
            ),
          ),
        );
        assert.deepEqual(errors, []);
      } catch (e) {
        console.log(
          errors,
          await p.evaluate(() => [state, line.rate, line.speeds]),
        );
        await capture("fail");
        throw e;
      }
      await p.close();
    }
  } finally {
    await b.close();
  }
})();
