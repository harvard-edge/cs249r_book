// node --test site/scripts/test_copper_valley.mjs
import assert from "node:assert/strict";
import test from "node:test";
import { readFileSync } from "node:fs";
import { runInNewContext } from "node:vm";
const html = readFileSync(
  new URL("../assets/games/copper-valley.html", import.meta.url),
  "utf8",
);
const source = html.match(/\/\/ ENGINE START([\s\S]*?)\/\/ ENGINE END/);
assert.ok(source);
const { fresh, workshop, step, target, order, invested, upgradeCost } =
  runInNewContext(
    source[1] + "\n({fresh,workshop,step,target,order,invested,upgradeCost})",
  );
const machine = (k, i, j, rank = 1) => ({ k, i, j, rank });
test("A CPU neighbor improves the first GPU. Diagonal placement does not.", () => {
  const state = fresh();
  assert.equal(workshop(state).rate, 0);
  const gpu = machine("gpu", 3, 2);
  state.built.push(gpu);
  const raw = workshop(state).rate;
  gpu.j = 1;
  assert.equal(workshop(state).rate, raw * 1.25);
  assert.ok(raw >= order(1).pace);
});
test("Power throttles the entire line. Faster racks alone cannot fix it.", () => {
  const state = fresh();
  state.built.push(machine("gpu", 3, 1, 3));
  const cold = workshop(state);
  assert.equal(cold.rate, (cold.maximum * cold.supply) / cold.used);
  state.built.push(machine("power", 0, 0));
  assert.equal(workshop(state).rate, cold.maximum);
});
test("Selling a tier three machine returns exactly its purchase and upgrade costs", () => {
  const m = machine("gpu", 2, 2);
  const cost = invested(m) + upgradeCost(m);
  m.rank = 2;
  const full = cost + upgradeCost(m);
  m.rank = 3;
  assert.equal(invested(m), full);
});
test("The last partial delivery is paid once. Sending too slowly cannot earn a reward.", () => {
  const s = fresh();
  s.shipped = order(1).units - 1;
  const before = s.cash;
  for (let n = 0; n < 4; n++) step(s, 1, { rate: 2, used: 3 });
  assert.equal(s.prize, false);
  assert.equal(s.cash, before + 0.93);
  step(s, 1, { rate: 5, used: 7 });
  assert.equal(s.prize, true);
});
test("Each contract has an affordable layout within the energy bonus, even without rush pay", () => {
  const s = fresh();
  let available = s.cash + s.built.reduce((a, m) => a + invested(m), 0);
  const ranks = [
    [1, 1, 1, 0, 0, 0, 0],
    [1, 2, 2, 1, 0, 0, 0],
    [2, 2, 3, 1, 1, 0, 0],
    [2, 2, 3, 2, 1, 2, 0],
    [2, 2, 3, 3, 2, 2, 2],
    [3, 3, 3, 3, 3, 2, 2],
  ];
  for (let i = 0; i < ranks.length; i++) {
    const level = i + 1;
    const [d, c, g, p, n, a, b] = ranks[i];
    const built = [
      machine("data", 1, 1, d),
      machine("cpu", 2, 1, c),
      machine("gpu", 3, 1, g),
      machine("power", 1, 3, p),
      machine("net", 4, 2, n),
      machine("agent", 5, 3, a),
      machine("bot", 5, 4, b),
    ].filter((x) => x.rank);
    if (level >= 5) built.push(machine("gpu", 2, 2, level === 6 ? 2 : 1));
    if (level === 6)
      built.push(machine("data", 1, 2, 2), machine("power", 4, 4));
    const run = { ...fresh(), level, built, challenge: "green" };
    const line = workshop(run),
      goal = order(level);
    assert.ok(line.rate >= goal.pace, "rate level " + level);
    const cost = built.reduce((sum, b) => sum + invested(b), 0);
    assert.ok(cost <= available, "investment level " + level);
    step(run, goal.units / line.rate + 1, line);
    assert.ok(run.prize && target(run).ok, "green level " + level);
    assert.ok(target({ ...run, challenge: "rush" }).ok);
    available += goal.prize + goal.units * 0.93;
  }
});

test("Remote robot control can move the bottleneck onto the network", () => {
  const s = {
    ...fresh(),
    level: 5,
    built: [
      machine("data", 1, 1, 3),
      machine("cpu", 2, 1, 3),
      machine("gpu", 3, 1, 3),
      machine("net", 4, 2),
      machine("power", 1, 3, 3),
      machine("agent", 6, 3, 2),
      machine("bot", 4, 4),
    ],
  };
  assert.equal(workshop(s).limit, "bot");
  s.control = "remote";
  assert.equal(workshop(s).limit, "net");
  const constrained = workshop(s).rate;
  s.built.find((b) => b.k === "net").rank++;
  assert.ok(workshop(s).rate > constrained);
});

test("Cache planning saves reads at a compute cost", () => {
  const s = { ...fresh(), level: 4, built: [machine("agent", 1, 2)] };
  const before = workshop(s);
  s.planner = "cache";
  const after = workshop(s);
  assert.ok(
    after.need.data < before.need.data && after.need.gpu > before.need.gpu,
  );
});

test("Moving the switch out of range doubles shared link traffic until another switch is added", () => {
  const s = {
    ...fresh(),
    level: 3,
    built: [
      machine("data", 1, 1, 2),
      machine("cpu", 2, 1, 2),
      machine("gpu", 3, 1, 3),
      machine("power", 1, 3, 3),
      machine("net", 4, 2),
    ],
  };
  const local = workshop(s);
  assert.equal(local.remote, 0);
  s.built.at(-1).i = 5;
  const distant = workshop(s);
  assert.equal(distant.remote, 1);
  assert.equal(distant.need.net, local.need.net * 2);
  assert.ok(
    distant.rate < order(s.level).pace && local.rate >= order(s.level).pace,
  );
  s.built.push(machine("net", 3, 2));
  assert.equal(workshop(s).remote, 0);
});

test("Mixed rack traffic is weighted by compute capacity, independently of placement order", () => {
  const s = {
    ...fresh(),
    level: 3,
    built: [
      machine("gpu", 3, 1, 3),
      machine("gpu", 8, 5),
      machine("net", 3, 3),
    ],
  };
  assert.equal(workshop(s).need.net, 1 + 1 / 4);
  s.built.reverse();
  assert.equal(workshop(s).need.net, 1 + 1 / 4);
});

test("Peak power is retained after a player reduces demand", () => {
  const s = { ...fresh(), level: 2, challenge: "green" };
  const cap = target(s).budget;
  step(s, 1, { rate: 1, used: cap + 1 });
  step(s, 1, { rate: 1, used: cap - 1 });
  assert.equal(target(s).ok, false);
});
