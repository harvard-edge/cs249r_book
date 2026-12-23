import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { runInNewContext } from "node:vm";

const html = readFileSync(
  new URL("../src/dispatch.html", import.meta.url),
  "utf8",
);
const model = html.match(/<script id="model">([\s\S]*?)<\/script>/)[1];
const { simulate, shifts } = runInNewContext(model + "\n;({simulate,shifts})");
const play = (level, code) => simulate(code.split(" "), shifts[level]);
const disk = "print disk send";

test("same timeout, distinct external outcomes", () => {
  const frames = play(0, "print send");
  const timeouts = frames.filter((frame) => frame.kind === "timeout");
  assert.equal(timeouts[0].shipped[0], 0);
  assert.equal(timeouts[1].shipped[1], 1);
  assert.equal(frames.at(-1).shipped[1], 2);
  assert.equal(frames.at(-1).kind, "fail");
});
test("volatile identity handles timeouts but cannot survive a crash", () => {
  const code = "print ram send";
  const fog = play(0, code);
  assert.equal(fog.at(-1).kind, "win");
  assert.equal(fog.filter((f) => f.kind === "hit").length, 1);
  const crash = play(1, code);
  assert.equal(crash.at(-1).kind, "fail");
  assert.equal(crash.at(-1).shipped[0], 2);
});
test("saved identity must precede dispatch", () => {
  assert.equal(play(1, "print send disk").at(-1).kind, "fail");
  assert.equal(play(1, disk).at(-1).kind, "win");
  assert.equal(play(0, disk).at(-1).kind, "fail");
});
test("restart replays receipts to save calls and coins", () => {
  const paid = play(2, disk).at(-1);
  assert.equal(paid.kind, "fail");
  assert.ok(paid.cost > shifts[2].budget);
  const frames = play(2, "read print disk send file");
  assert.equal(frames.filter((f) => f.kind === "replay").length, 1);
  assert.equal(frames.at(-1).kind, "win");
  assert.equal(frames.at(-1).cost, shifts[2].budget);
  assert.deepEqual([...frames.at(-1).shipped], [1, 1, 1]);
  assert.equal(play(2, "print disk read send file").at(-1).kind, "fail");
});
test("incomplete circuits cannot report success", () => {
  for (const program of [
    [],
    ["print"],
    ["send"],
    ["file", "send"],
    ["disk", "send"],
  ]) {
    assert.equal(simulate(program, shifts[0]).at(-1).kind, "fail");
  }
});
