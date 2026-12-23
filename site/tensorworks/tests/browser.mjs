// Run with Node and Playwright installed. Set CHANNEL=chrome for system Chrome.
// An optional first argument supplies the path to an exported single-file build.
import assert from "node:assert/strict";
import { createRequire } from "node:module";
import { pathToFileURL } from "node:url";
const engine = createRequire(import.meta.url)("playwright")[
  process.env.ENGINE || "chromium"
];
const url = process.argv[2]
  ? pathToFileURL(process.argv[2])
  : new URL("../../assets/games/copper-valley.html", import.meta.url);
const key = "tensorworks.copper-valley.v1";

const routes = {
  async freight({ hit }) {
    await hit(
      "#wait",
      "#ship4",
      "#next",
      "#ship1",
      "#ship3",
      "#next",
      "#ship2",
      "#ship4",
      "#ship2",
    );
  },
  async silicon({ hit, game }) {
    await hit("#ship", "#resume"); // Recover from an empty design.
    for (const layout of ["CCCCMMMMCCCC", "MMMMCCCCMMMM", "CMCMCMMCMCMC"]) {
      for (const [kind, tool] of [
        ["C", "#core"],
        ["M", "#port"],
      ]) {
        await hit(tool);
        for (const [i, tile] of [...layout].entries()) {
          if (tile === kind) await hit(game.locator("#slots button").nth(i));
        }
      }
      await hit("#ship", "#resume");
    }
  },
  async dispatch({ hit }) {
    await hit(".tools .ram", "#run", "#step", "#run");
    await hit(".tools .ram", ".tools .disk", "#run", "#step", "#run");
    await hit(".tools .file", ".rail .print", ".tools .read", "#run", "#step");
  },
  async brakes({ hit, game }) {
    for (const [meters, shift] of [
      [1.8, []],
      [3.6, ["#eye"]],
      [3.7, ["#motor", "#motor"]],
    ]) {
      const start = parseFloat(await game.locator("#trigger").textContent());
      const clicks = Math.round((meters - start) * 10);
      for (let i = 0; i < Math.abs(clicks); i++)
        await hit(clicks > 0 ? "#left" : "#right");
      assert.equal(
        parseFloat(await game.locator("#trigger").textContent()),
        meters,
      );
      await hit(...shift, "#go");
      if (meters !== 3.7)
        await hit(game.getByRole("button", { name: /Next dock/ }));
    }
  },
  async switchyard({ hit }) {
    await hit("#go", "#skip", "#stall", "#edit"); // Trace the first stall, then retry.
    for (const routes of ["001122", "000122", "011220", "001122", "021012"]) {
      for (const [camera, worker] of [...routes].entries()) {
        await hit(
          '[data-cam="' + camera + '"]',
          '[data-worker="' + worker + '"]',
        );
      }
      await hit("#go", "#skip");
      if (routes !== "021012") await hit("#go.next");
    }
  },
  async checkpoint({ hit }) {
    const flag = (step) => '[aria-label="Checkpoint at step ' + step + '"]';
    await hit(flag(6), flag(14), "#action", "#action", "#action");
    await hit(flag(6), flag(4), "#action", "#action");
  },
};

// Wait for the same message event as the host, then inspect the saved game.
// This probes rejection and replay handling only. Wins always come from play.
async function notify(page, sender, id) {
  const observed = page.evaluate(
    (id) =>
      new Promise((resolve) => {
        function seen(event) {
          if (event.data?.type === "valley-clear" && event.data.id === id) {
            removeEventListener("message", seen);
            resolve();
          }
        }
        addEventListener("message", seen);
        setTimeout(() => resolve("message timeout"), 3000);
      }),
    id,
  );
  await sender.evaluate(
    (_, id) => parent.postMessage({ type: "valley-clear", id }, "*"),
    id,
  );
  assert.equal(await observed, undefined);
}

async function tour(browser, viewport, hasTouch) {
  const context = await browser.newContext({
    viewport,
    hasTouch,
    offline: true,
  });
  context.setDefaultTimeout(10000);
  const errors = [];
  context.on("weberror", (error) => errors.push(error.error().message));
  const stamps = [];
  const read = (page) =>
    page.evaluate(
      (key) => JSON.parse(localStorage.getItem(key))?.stamps ?? [],
      key,
    );
  try {
    for (const [id, solve] of Object.entries(routes)) {
      const page = await context.newPage();
      await page.goto(url.href + "#game=" + id);
      const frame = page.locator("#modal iframe");
      await frame.waitFor();
      const game = page.frameLocator("#modal iframe");
      const hit = async (...targets) => {
        for (const target of targets) {
          const locator =
            typeof target === "string" ? game.locator(target) : target;
          if (hasTouch) await locator.tap();
          else await locator.click();
        }
      };
      // Neither a message from the host nor an unrelated ID should win.
      await notify(page, page.locator("body"), id);
      const child = game.locator("body");
      await notify(page, child, id === "checkpoint" ? "silicon" : "checkpoint");
      assert.deepEqual((await read(page)).sort(), [...stamps].sort());
      await solve({ hit, game });
      await page.waitForFunction(
        ({ key, id }) =>
          JSON.parse(localStorage.getItem(key))?.stamps?.includes(id),
        { key, id },
      );
      assert.ok(
        await page.evaluate((id) => state.finals[id], id),
        "Missing decision for " + id,
      );
      stamps.push(id);
      assert.deepEqual((await read(page)).sort(), [...stamps].sort());
      const balance = () =>
        page.evaluate((key) => JSON.parse(localStorage.getItem(key)).cash, key);
      const cash = await balance();
      await notify(page, child, id);
      assert.equal(await balance(), cash, "Duplicate victory paid twice");
      assert.deepEqual((await read(page)).sort(), [...stamps].sort());
      await hit(page.locator("#returnMap"));
      await frame.waitFor({ state: "detached" });
      await page.close();
      assert.deepEqual(errors, []);
      console.log(JSON.stringify({ viewport, id, stamps }));
    }
    const home = await context.newPage();
    await home.goto(url.href);
    assert.deepEqual((await read(home)).sort(), [...stamps].sort());
    assert.deepEqual(errors, []);
  } finally {
    await context.close();
  }
}
const browser = await engine.launch({ channel: process.env.CHANNEL });
try {
  await Promise.all([
    tour(browser, { width: 1360, height: 840 }, false),
    tour(browser, { width: 390, height: 844 }, true),
  ]);
} finally {
  await browser.close();
}
