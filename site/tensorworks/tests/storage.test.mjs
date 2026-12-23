import assert from "node:assert/strict";
import test from "node:test";
import { readFileSync } from "node:fs";
import { runInNewContext } from "node:vm";

const source = ["core", "storage"]
  .map((name) =>
    readFileSync(new URL("../src/" + name + ".js", import.meta.url), "utf8"),
  )
  .join("\n");
const { fresh, restore, order, step, workshop, invested, snapshot } =
  runInNewContext(
    source + "\n({fresh,restore,order,step,workshop,invested,snapshot})",
    { catalog: [{ id: "lights" }, { id: "switchyard", game: true }] },
  );
const load = (value) =>
  JSON.parse(JSON.stringify(restore(JSON.stringify(value))));

test("Legacy workshop resumes, preserving pending contract payment", () => {
  const s = fresh();
  s.built.push({ k: "gpu", i: 3, j: 1, rank: 1 });
  s.cash -= invested(s.built.at(-1));
  step(s, order(s.level).units / workshop(s).rate, workshop(s));
  assert.ok(s.prize);
  const restored = load(s);
  assert.deepEqual(restored, {
    ...JSON.parse(JSON.stringify(s)),
    stamps: [],
    finals: {},
    history: [],
  });
  assert.deepEqual(load(restored), restored);
  assert.equal(load({ ...s, shipped: 0 }).prize, false);
  assert.equal(load({ ...s, built: [] }).prize, false);
});

test("Corrupt saves, invalid tiles, locked machines and duplicate cells cannot enter the workshop", () => {
  const reset = load(null);
  assert.deepEqual(JSON.parse(JSON.stringify(restore("{"))), reset);
  const s = fresh();
  const first = s.built[0];
  for (const patch of [
    { cash: -1 },
    { cash: "10" },
    { level: 1.1 },
    { level: 0 },
    { built: [null] },
    { built: [first, first] },
    ...[
      { i: 5 },
      { j: -1 },
      { i: 1.5 },
      { k: "net" },
      { k: "constructor" },
      { k: ["gpu"] },
      { rank: 4 },
    ].map((change) => ({ built: [{ ...first, ...change }] })),
  ])
    assert.deepEqual(load({ ...s, cash: 1000, ...patch }), reset);
});

test("Optional fields are filtered without discarding valid workshop progress", () => {
  const entry = {
    level: 1,
    action: "+25% linked",
    before: 0,
    after: 1,
    limit: "gpu",
    previous: "cpu",
  };
  const s = load({
    ...fresh(),
    level: 3,
    cash: 1000,
    shipped: 99999,
    planner: "<script>",
    challenge: [],
    control: {},
    bonus: -1,
    history: [
      entry,
      { ...entry, action: "<img>" },
      { ...entry, limit: "&lt;" },
      { ...entry, previous: [] },
      { ...entry, after: -1 },
    ],
    stamps: ["lights", "switchyard", "switchyard", "invented"],
    extra: 1,
  });
  assert.equal(s.shipped, order(3).units);
  assert.equal(s.planner, "steady");
  assert.equal(s.control, "local");
  assert.equal(s.challenge, "standard");
  assert.equal(s.bonus, 0);
  assert.equal(s.extra, undefined);
  assert.deepEqual(s.stamps, ["switchyard"]);
  assert.deepEqual(s.history, [entry]);
  const longer = Array.from({ length: 40 }, (_, before) => ({
    ...entry,
    before,
  }));
  assert.deepEqual(load({ ...s, history: longer }).history, longer.slice(-25));
});

test("Reject an insolvent empty save but retain a full liquidation", () => {
  const s = fresh();
  assert.deepEqual(load({ ...s, built: [], cash: 0 }), load(null));
  const proceeds = s.built.reduce(
    (total, item) => total + invested(item),
    s.cash,
  );
  const empty = load({ ...s, built: [], cash: proceeds });
  assert.deepEqual(empty.built, []);
  assert.equal(empty.cash, proceeds);
});

test("Snapshots retain the previous contract and rebuild derived values from the layout", () => {
  const s = fresh();
  s.level = 2;
  s.built.push({ k: "gpu", i: 3, j: 1, rank: 1 });
  const line = workshop(s);
  const from = snapshot(s, line);
  s.level++;
  const next = workshop(s);
  const to = snapshot(s, next);
  s.built.at(-1).rank++;
  line.speeds[0][1] = -1;
  assert.equal(from.layout.at(-1).rank, 1);
  assert.ok(from.speeds[0][1] > 0);
  const h = {
    level: s.level,
    action: "New contract",
    before: 999,
    after: 999,
    limit: "cpu",
    previous: "net",
    from: { ...from, speeds: [], power: -1, supply: -2 },
    to: { ...to, limits: ["bogus"] },
  };
  const restored = load({ ...s, history: [h] }).history[0];
  assert.deepEqual(restored.from, JSON.parse(JSON.stringify(from)));
  assert.deepEqual(restored.to, JSON.parse(JSON.stringify(to)));
  assert.equal(restored.before, line.rate);
  assert.equal(restored.after, next.rate);
  assert.equal(restored.previous, line.limit);
  assert.equal(restored.limit, next.limit);
});

test("Invalid snapshot or partial pair preserves the legacy summary alone", () => {
  const s = { ...fresh(), level: 3, cash: 1000 };
  const summary = {
    level: 3,
    action: "New contract",
    before: 0,
    after: 0,
    limit: "gpu",
    previous: "gpu",
  };
  const to = snapshot(s, workshop(s));
  for (const from of [
    null,
    { ...to, planner: "bad" },
    { ...to, control: "bad" },
    { ...to, layout: [{ k: "net", rank: 1, i: 0, j: 0 }] },
    { ...to, layout: [{ k: "data", rank: 1, i: 5, j: 0 }] },
  ]) {
    assert.deepEqual(
      load({ ...s, history: [{ ...summary, from, to }] }).history,
      [summary],
    );
  }
});
