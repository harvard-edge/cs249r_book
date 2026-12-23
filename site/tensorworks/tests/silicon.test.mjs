import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { runInNewContext } from "node:vm";
const source = readFileSync(
  new URL("../src/silicon.html", import.meta.url),
  "utf8",
);
const { orders, evaluateDie } = runInNewContext(
  source.match(/<script id="model">([\s\S]*?)<\/script>/)[1] +
    "\n;({orders,evaluateDie})",
);
const die = (str) => Array.from(str, (v) => ({ C: "core", M: "port" })[v]);
const check = (str, i) => evaluateDie(die(str), orders[i].jobs);
test("Sockets cannot connect around corners, across rows or diagonally", () => {
  const state = check("...CM.......", 0);
  assert.equal(state.peak, 0);
  assert.equal(check("C....M......", 1).bandwidth, 0);
  assert.equal(check("CCCCCCCCCCCC", 0).pass, false);
});
test("Reusing bytes reverses the preferred layout", () => {
  const compute = "CCCCMMMMCCCC",
    bandwidth = "MMMMCCCCMMMM";
  const a = check(compute, 2),
    b = check(bandwidth, 2);
  assert.equal(a.peak, 8 * 8);
  assert.equal(a.bandwidth, 4 * 0.5);
  assert.equal(a.results[1].bound, a.bandwidth * 8);
  assert.ok(a.results[0].bound > b.results[0].bound);
  assert.ok(a.results[1].bound < b.results[1].bound);
  assert.ok(check(compute, 0).pass && check(bandwidth, 1).pass);
  assert.ok(!a.pass && !b.pass);
  assert.ok(check("CMCMCMMCMCMC", 2).pass);
});
test("Multiple layouts win each order and none wins all orders", () => {
  const wins = orders.map(() => 0);
  for (let m = 0; m < 2 ** 12; m++) {
    const blocks = Array.from({ length: 12 }, (_, i) =>
      m & (1 << i) ? "core" : "port",
    );
    const pass = orders.map(({ jobs }, i) => {
      const state = evaluateDie(blocks, jobs);
      for (const j of state.results)
        assert.equal(
          j.bound,
          Math.min(state.peak, state.bandwidth * j.intensity),
        );
      if (state.pass) wins[i]++;
      return state.pass;
    });
    assert.ok(pass.filter(Boolean).length <= 1);
  }
  assert.ok(wins.every((n) => n > 1));
});
