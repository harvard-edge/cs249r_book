import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";
import vm from "node:vm";

const html = readFileSync(
  new URL("../src/checkpoint.html", import.meta.url),
  "utf8",
);
const source = html.match(/<script id="model">([\s\S]+?)<\/script>/)[1];
const { finish, restore, routes, sites, journey } = vm.runInNewContext(
  source + "\n({finish,restore,routes,sites,journey})",
);

test("Every plan finishes, with exactly one charge per save and per storm", () => {
  for (const route of routes) {
    for (let mask = 0; mask < 2 ** sites.length; mask++) {
      const flags = new Set(sites.filter((_, i) => mask & (1 << i)));
      const events = journey(route, flags);
      const result = events.at(-1);
      // Independent accounting from the nearest preceding checkpoint.
      const lost = route.storms.reduce((sum, hit) => {
        const checkpoint = Math.max(0, ...[...flags].filter((s) => s < hit));
        return sum + hit - checkpoint;
      }, 0);
      assert.equal(result.step, finish);
      assert.equal(result.lost, lost);
      assert.equal(result.writing, flags.size * route.write);
      assert.equal(result.down, route.storms.length * restore);
      assert.equal(
        result.elapsed,
        finish + lost + result.writing + result.down,
      );
      assert.equal(
        events.filter((e) => e.kind === "train").length,
        finish + lost,
      );
      assert.equal(
        events.filter((e) => e.kind === "recover").length,
        route.storms.length,
      );
      assert.deepEqual(events, journey(route, flags));
    }
  }
});

test("A different plan is needed when the forecast and storage change", () => {
  const [first, second] = routes;
  const wins = (r, f) => journey(r, f).at(-1).elapsed <= r.limit;
  for (const route of routes) {
    assert.ok(!wins(route, new Set()));
    assert.ok(!wins(route, new Set(sites)));
  }
  assert.ok(wins(first, new Set([6, 14])));
  assert.ok(wins(second, new Set([4, 14])));
  assert.ok(!wins(second, new Set([4, 6, 14])));
  for (let mask = 0; mask < 2 ** sites.length; mask++) {
    const flags = new Set(sites.filter((_, i) => mask & (1 << i)));
    assert.ok(!(wins(first, flags) && wins(second, flags)));
  }
});
