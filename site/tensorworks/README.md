# Tensorworks · Copper Valley

Open [Copper Valley](../assets/games/copper-valley.html) in a browser. All play runs locally. Start with a GPU beside the CPU. Use **↶** or **Z** to undo or redo the last layout or policy change. Production and peak demand stay on the record. Open **Inspect flow** to compare both results. Select **Map** in the upper left for the side trips, a field guide and a shift log. An internet connection is needed only for the external reading links.

## Why this game

How should we teach engineering judgment when generative AI can increasingly perform the implementation?

The workshop gives players a budget and a production target. Most decisions are reversible. A player can add compute, see a new limit, sell the machine for its full cost and try a different arrangement. The workshop persists as the job changes. A plan built around plentiful CPU time can fail when the scheduler starts grouping requests. The final contracts bring back earlier choices under new constraints.

The side trips isolate effects that a steady-state workshop cannot represent. Their opening cases give direct feedback. Later cases change the trace, cost or workload. The field guide asks players to explain what would change again. These are design choices informed by the [IES practice guide on organizing instruction](https://ies.ed.gov/ncee/wwc/PracticeGuide/1), especially its recommendations on interleaving worked examples with practice and asking explanatory questions. They are hypotheses to test with students.

| Map stop | Player decision | What the model leaves out |
|---|---|---|
| Switchyard | Rewire camera feeds across finite queues and replay the tick that starved the GPU. | Short scripted traces and fixed worker speeds |
| Silicon Foundry | Balance memory ports and cores as arithmetic intensity changes. | Ideal overlap and fictional adjacency rules. The minimum of peak compute and bandwidth times intensity is an upper bound. |
| Blackout Ridge | Trade blocking checkpoint writes against lost work after a storm. | Known one-time failures. This does not estimate the optimal stochastic checkpoint interval. |
| Ghost Dispatch | Preserve operation identity when requests, replies or volatile state disappear. | The depot records a shipment and its receipt atomically and retains records for a shift. [Retry semantics](https://aws.amazon.com/builders-library/making-retries-safe-with-idempotent-APIs/) depend on this endpoint contract. |
| Runaway Rack | Set the detection point and divide cores between perception and control. | Idealized latency scaling and constant deceleration. No hardware safety claim. |
| Night Freight | Launch the waiting inference requests or hold for a larger batch. | A single FIFO queue, known arrivals, shared launch cost and linear compute time. |

For a direct start, append `#game=switchyard`, `#game=silicon`, `#game=checkpoint`, `#game=dispatch`, `#game=brakes` or `#game=freight`. Leaving a side trip resets its unfinished rounds. A first win awards a permanent star and a one-time workshop payment until the valley is reset. The separate [Switchyard](../assets/games/tensorworks.html) has its own save.

## Simulation boundary

`src/core.js` uses game units. For each active stage, divide available slots per second by slots required per batch. Take the minimum and multiply by the smaller of one and available power divided by requested power. The model assumes overlapped steady flow. A contract checks cumulative shipments and the final rate. It does not require sustaining that rate throughout the run. The power bonus uses the highest requested power during positive production. Rush clocks use simulation time and can be paused.

Placement bonuses, prices, cache savings, agent reservations and power ratios are constructed rules. Network demand weights distant GPUs by capacity. A distant path consumes an extra transfer. Offloading adds a fixed surcharge after this calculation. Actual admission deadlines and latency distributions require separate analysis.

## Extending the game

1. Choose a decision from a chapter's `*_concepts.yml`. Identify the learner passage, the underlying field IDs in [the taxonomy](../../taxonomy/taxonomy.yml) and the assumptions connecting them.
2. Add a record to [curriculum.yml](curriculum.yml) in play order. Specify what the player can change, an observable consequence, a case where an earlier strategy fails, and an unseen transfer question. Keep the decision playable without opening the guide.
3. Update the contract in `src/core.js` or add a standalone side game. For a side game, add a token in `src/expeditions.js`, a browser solver and an independent model test. Only the active sandboxed frame can award its own star. Its victory message carries the mission ID and final decision.
4. Rebuild and run the checks. The compiler resolves the active chapter, claim, learner-graph passage and section, then checks draft related-passage links. An unmatched pairing is marked as a game proposal. The game never writes to the taxonomy or declares prerequisites on its behalf.
5. Ask someone unfamiliar with the design to play without hints. Check both whether they voluntarily replay and whether they explain the cause on a new example.

The game includes selected labels and definitions from the [ML Systems Taxonomy](https://mlsysbook.ai/taxonomy/) by MLSysBook, [CC BY 4.0](../../taxonomy/LICENSE.md). The guide displays the source version. Mission order and mappings are proposed for this game.

## Rebuild and verify

From the repository root, use Python with PyYAML, Node, Playwright with a browser, and the local MLSysIM Python environment. The browser needs none of those dependencies to play.

```sh
python3 -B site/tensorworks/build.py
python3 -B site/tensorworks/build.py --check
python3 -B site/tensorworks/map_curriculum.py
node --test site/scripts/test_copper_valley.mjs site/scripts/test_tensorworks.mjs site/tensorworks/tests/*.test.mjs
(cd site/tensorworks && python3 -B -m unittest discover tests)
PYTHONPATH=mlsysim python3 -B site/tensorworks/tests/reference_check.py
CHANNEL=chrome bash site/tensorworks/tests/verify.sh
```

Set `MLSYS_PYTHON` for a separate simulator environment. Set `NODE_PATH` for an external Playwright install. The full runner accepts an absolute path to an exported copy and verifies byte equality. `ENGINE=webkit` or `ENGINE=firefox` without `CHANNEL` selects other Playwright browsers. Set `SHOTS` to an existing directory for campaign screenshots. The campaign test accelerates animation time and uses UI actions. The side-trip solver runs offline.

The MLSysIM comparison covers normalized full-power pipeline and roofline cases with spare support capacity. It cannot validate fictional hardware ratios or student outcomes. Local progress belongs to the browser and file location. The optional JSON log contains recent paired workshop layouts, modeled rates, stage limits, requested power, policies and final side-trip choices. No log is sent anywhere by the game.
