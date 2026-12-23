import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";
import vm from "node:vm";
const source = readFileSync(
  new URL("../src/freight.html", import.meta.url),
  "utf8",
).match(/<script id="model">([\s\S]+?)<\/script>/)[1];
const { routes, start, moves, outcome, step } = vm.runInNewContext(
  source + "\n({routes,start,moves,outcome,step})",
);
test("Compare every reachable dispatch and wait to independent FIFO accounting", () => {
  for (const route of routes) {
    const wins = [];
    function visit(s, t, ends, actions) {
      assert.equal(t, s.time);
      assert.deepEqual([...s.delivered], ends);
      const failed = route.due.some((due, i) =>
        i < ends.length ? ends[i] > due : t >= due,
      );
      const status = failed
        ? "lost"
        : ends.length === route.due.length
          ? "won"
          : "playing";
      assert.equal(outcome(route, s).status, status);
      if (status === "won") wins.push(actions);
      for (let n = 0; n <= 5; n++) {
        const a = step(route, s, n);
        const arrival = route.arrivals.find((x) => x > t);
        if (
          status !== "playing" ||
          n > 4 ||
          (!n
            ? arrival === undefined
            : !(route.arrivals[ends.length + n - 1] <= t))
        ) {
          assert.equal(a, s);
          continue;
        }
        const end = n ? t + 2 + n : arrival;
        assert.equal(moves(route, s)[n], end);
        visit(a, end, ends.concat(Array(n).fill(end)), actions.concat(n));
      }
    }
    visit(start(), 0, [], []);
    assert.ok(wins.length);
    if (route === routes[0]) assert.ok(wins.every((x) => x[0] === 0));
    if (route === routes[1]) assert.ok(wins.every((x) => x[0] === 1));
    if (route === routes[2]) assert.ok(wins.every((x) => x[0] === 2));
  }
});
test("An arrival at completion can board the next launch immediately", () => {
  const s = step(routes[1], start(), 1);
  assert.equal(moves(routes[1], s)[3], routes[1].due.at(-1));
  assert.equal(outcome(routes[1], step(routes[1], s, 3)).status, "won");
});
