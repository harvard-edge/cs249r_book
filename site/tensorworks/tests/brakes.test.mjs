import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { runInNewContext } from "node:vm";

const source = readFileSync(
  new URL("../src/brakes.html", import.meta.url),
  "utf8",
);
const physics = source.match(/<script id="physics">([\s\S]+?)<\/script>/)[1];
const { routes, pose, plan, startGap, bumper, tolerance } = runInNewContext(
  physics + "\n({routes, pose, plan, startGap, bumper, tolerance})",
);
const close = (value, expected) => assert.ok(Math.abs(value - expected) < 1e-9);

test("the rack coasts through both stages, then decelerates uniformly", () => {
  for (const route of routes) {
    const p = plan(route, route.reach, 2);
    const { speed, brake } = route;
    const latency = route.vision / 2 + route.control / 2;
    const arrival = (startGap - route.reach) / speed;
    close(pose(p, arrival).x, -route.reach);
    close(pose(p, arrival + latency).x, -route.reach + speed * latency);
    assert.equal(pose(p, arrival + route.vision / 4).phase, "Perception");
    assert.equal(
      pose(p, arrival + latency - route.control / 4).phase,
      "Control",
    );
    const half = speed / (2 * brake);
    close(
      pose(p, arrival + latency + half).x,
      -route.reach + speed * latency + speed * half - (brake * half ** 2) / 2,
    );
    close(p.end, arrival + latency + speed / brake);
  }
});

test("all available controls agree with the stopping envelope and bumper", () => {
  for (const route of routes) {
    for (let cores = 1; cores <= 3; cores++) {
      for (let tick = 2; tick <= Math.round(route.reach * 10); tick++) {
        const gap = tick / 10;
        const p = plan(route, gap, cores);
        const duration = route.vision / cores + route.control / (4 - cores);
        const stop =
          route.speed * duration + route.speed ** 2 / (2 * route.brake) - gap;
        close(p.miss, stop);
        assert.equal(p.hit, Math.abs(stop) <= tolerance);
        close(pose(p, p.end + 1).x, Math.min(stop, bumper));
        assert.ok(pose(p, p.end).done);
      }
    }
  }
});

test("each route is solvable and the two changed routes require opposite allocations", () => {
  const viable = routes.map((route) =>
    [1, 2, 3].filter((cores) => {
      for (let tick = 2; tick <= Math.round(route.reach * 10); tick++) {
        if (plan(route, tick / 10, cores).hit) return true;
      }
      return false;
    }),
  );
  assert.ok(viable[0].includes(2));
  assert.deepEqual([...viable[1]], [3]);
  assert.deepEqual([...viable[2]], [1]);
  for (const route of routes) {
    assert.ok(!plan(route, 0.2, 2).hit);
    assert.ok(!plan(route, route.reach, 2).hit);
  }
});
