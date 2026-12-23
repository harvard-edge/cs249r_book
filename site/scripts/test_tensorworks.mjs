// Run with node --test site/scripts/test_tensorworks.mjs.
// The offline build keeps the complete teaching model in the HTML file.
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import { runInNewContext } from "node:vm";

const source = readFileSync(
  new URL("../assets/games/tensorworks.html", import.meta.url),
  "utf8",
);
const model = source.match(/\/\/ MODEL START([\s\S]*?)\/\/ MODEL END/);
assert.ok(model, "Missing inline simulation");
const { jobs, simulate, ticks, buffer } = runInNewContext(
  model[1] + "\n({ jobs, simulate, ticks, buffer })",
);
const total = (xs) => xs.reduce((a, b) => a + b, 0);
const assignments = Array.from({ length: 3 ** 6 }, (_, n) =>
  Array.from({ length: 6 }, (_, i) => Math.floor(n / 3 ** i) % 3),
);

test("The GPU waits for the first worker output and drains the last one", () => {
  const { trace, won } = simulate(jobs[0], [0, 0, 1, 1, 2, 2]);
  assert.equal(trace[0].gpu, 0);
  assert.equal(trace[1].gpu, total(jobs[0].feeds));
  assert.equal(total(trace.at(-1).input), 0);
  assert.ok(won);
});

test("Balanced averages alone cannot guarantee a deadline", () => {
  const burst = jobs.find((j) => j.pulse);
  const pair = [0, 1, 1, 0, 2, 2]; // Cameras 1 and 4 peak together.
  assert.ok(simulate({ ...burst, pulse: null }, pair).won);
  assert.ok(!simulate(burst, pair).won);
});

for (const [index, job] of jobs.entries()) {
  test(job.name + " conserves frames and requires a new layout", () => {
    let winners = 0;
    for (const routes of assignments) {
      const run = simulate(job, routes);
      let arrivals = 0;
      let ready = 0,
        finished = 0,
        lost = 0;
      let held = job.caps.map(() => 0);
      assert.equal(run.trace.length, ticks + 1);
      assert.equal(run.demand, total(job.feeds));
      for (const [t, step] of run.trace.entries()) {
        // Independently account for arrivals and service on each link. Only
        // frames present at the start of the tick can reach the GPU.
        const incoming = job.caps.map(() => 0);
        for (const [i, route] of routes.entries()) {
          const delta = job.pulse?.[i] ?? 0;
          const expected =
            t === ticks ? 0 : job.feeds[i] + (t % 2 ? -delta : delta);
          assert.equal(step.input[i], expected);
          incoming[route] += expected;
        }
        const gpu = Math.min(ready, total(job.feeds));
        assert.equal(step.gpu, gpu);
        ready -= gpu;
        finished += gpu;
        for (const [j, limit] of job.caps.entries()) {
          assert.equal(step.load[j], incoming[j]);
          const available = held[j] + incoming[j];
          const processed = Math.min(limit, available);
          held[j] = Math.min(buffer, available - processed);
          const dropped = available - processed - held[j];
          assert.equal(step.out[j], processed);
          assert.equal(step.queued[j], held[j]);
          assert.equal(step.drop[j], dropped);
          ready += processed;
          lost += dropped;
        }
        assert.equal(step.ready, ready);
        assert.equal(step.finished, finished);
        assert.equal(step.lost, lost);
        arrivals += total(step.input);
        assert.ok(step.input.every((n) => n >= 0));
        assert.equal(
          arrivals,
          step.finished + step.lost + step.ready + total(step.queued),
        );
        assert.ok(
          step.gpu <= run.demand &&
            step.queued.every((q) => q >= 0 && q <= buffer),
        );
        assert.ok(step.out.every((n, i) => n <= job.caps[i]));
      }
      assert.equal(arrivals, ticks * total(job.feeds));
      assert.equal(run.goal, arrivals);
      assert.equal(run.finished, finished);
      assert.equal(run.lost, lost);
      assert.equal(run.won, !lost && !ready && !total(held));
      if (run.won) {
        winners++;
        if (index) assert.ok(!simulate(jobs[index - 1], routes).won);
      }
    }
    assert.ok(winners > 0 && winners < assignments.length);
  });
}

test("A full queue can recover, but an output on the drain tick is late", () => {
  const job = jobs.at(-1);
  const routes = [0, 2, 1, 0, 1, 2];
  const onTime = simulate(job, routes);
  assert.ok(onTime.won);
  assert.equal(onTime.trace[0].queued[0], buffer);
  assert.equal(onTime.trace[1].queued[0], 0);
  // Reversing the bursts preserves total work, but leaves no CPU tick
  // after the final peak to send the excess to the GPU in time.
  const late = simulate({ ...job, pulse: job.pulse.map((x) => -x) }, routes);
  assert.equal(late.lost, 0);
  assert.ok(late.trace.at(-1).ready > 0);
  assert.equal(late.finished + late.trace.at(-1).ready, late.goal);
  assert.equal(late.won, false);
});
