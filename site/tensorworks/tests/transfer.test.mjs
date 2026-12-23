import assert from "node:assert/strict";
import test from "node:test";
import { readFileSync } from "node:fs";
import { runInNewContext } from "node:vm";
const html = readFileSync(
  new URL("../../assets/games/copper-valley.html", import.meta.url),
  "utf8",
);
const core = html.match(/\/\/ ENGINE START([\s\S]*?)\/\/ ENGINE END/)[1];
const { workshop, fresh, chapters, order, step, target } = runInNewContext(
  core + "\n({workshop,fresh,chapters,order,step,target})",
);
test("Every contract has an ordered field guide entry and every side trip has a playable bundle", () => {
  const manifest = html.match(/const catalog=([^\n]*);\n/)[0];
  const { catalog, adventures } = runInNewContext(
    manifest + "\n({catalog,adventures})",
  );
  const units = catalog.filter((t) => !t.game);
  assert.equal(units.length, chapters.length);
  for (const t of units) assert.equal(t.title, order(t.level).title);
  for (const t of catalog.filter((t) => t.game))
    assert.ok(adventures[t.id].includes("valley-clear"));
});
const part = (k, i, j, rank) => ({ k, i, j, rank });
const built = [
  part("data", 1, 1, 3),
  part("data", 1, 2, 2),
  part("cpu", 2, 1, 3),
  part("gpu", 3, 1, 3),
  part("gpu", 2, 2, 3),
  part("agent", 5, 3, 2),
  part("net", 4, 2, 3),
  part("bot", 5, 4, 2),
  part("power", 1, 3, 3),
  part("power", 4, 4, 2),
];
function shift(level, extra, planner = "steady", control = "local") {
  return {
    ...fresh(),
    level,
    planner,
    control,
    challenge: "green",
    built: [...built, ...extra],
  };
}
test("The same fleet and dispatch policy fail under a new workload. Each remedy fits its bonus envelope.", () => {
  for (const [level, extra, planner, control] of [
    [7, [], "cache", "local"],
    [8, [part("cpu", 0, 1, 2)], "batch", "local"],
    [9, [part("net", 3, 2, 1)], "steady", "remote"],
  ]) {
    const s = shift(level, extra, planner, control),
      goal = order(level);
    assert.ok(workshop(shift(level, extra)).rate < goal.pace);
    const line = workshop(s);
    assert.ok(line.rate >= goal.pace);
    step(s, goal.units / line.rate + 1, line);
    assert.ok(s.prize && target(s).ok);
  }
});
test("Grouping can lose throughput to CPU work even with dispatch initially limiting", () => {
  const base = shift(8, []);
  base.built.find((b) => b.k === "cpu").rank = 2;
  const original = workshop(base);
  assert.equal(original.limit, "agent");
  const trial = workshop({ ...base, planner: "batch" });
  assert.equal(trial.limit, "cpu");
  assert.ok(trial.rate < original.rate);
});
