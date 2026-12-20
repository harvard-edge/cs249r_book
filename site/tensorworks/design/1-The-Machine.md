# I · The Machine

**East Pier · Morning**

From the inspection arch, the eye follows a split belt to a waiting ferry. The copper shed occupies the left third. Keep the ramp clear on the right. The blue crate and ferry share a diagonal stripe and an island emblem. Show the wrong gate turning before a line of text appears.

### 01–04 · Stop and investigate

Start on a live belt. Hold a crate, replay a frame, place compute and negotiate a service ticket. The shed opens to expose a separate recorded-data training line. Introduce one control with each new problem.

### 05–11 · Build the reader

Lift the GPU lid, pack memory, choose an architecture and race training recipes. The handheld reader appears in a crew member’s hands after compression. Keep a small live view of the waiting boat during component work.

### 12–16 · Earn the sailing

Bring two vendors to the quay, run a fair trial and operate a live queue. The last release can exclude an unsupported route. A blind replay removes hint colors and renames the fault as a missed sailing.

**World handoff.** Open on one shed, an unlit tower foundation and a single ferry. End with a busy review lane, a versioned reader and a second pier requesting service. Follow the cable spool across the water. Keep the first shed selectable.

## I.01 · The wrong ferry

**Introduction** · Training data

**Opening shot.** The cobalt crate slides from the foreground toward a fork. Its white stripe matches the ferry ramp at right. The gate to the left opens instead. Mara reaches for the brake.

**Player action.** Press Hold belt. Turn the crate to see the island seal, then scrub the camera view to dusk. Spend the labeling allowance on easy duplicates or fill gaps in the reader’s training tray. Test the candidate on the side track. Manually correcting this crate gets it home but leaves the next one vulnerable.

**Simulation.** A frozen reader assigns destinations. Candidate readers come from a documented set of training runs. Hold evaluation images outside the tray and score each lighting condition separately. Mark illustrative outcomes until validated runs exist.

**Clear condition.** Deliver the crate and meet the posted day and dusk error limits on unseen shipments. Retain manual review for uncertain cases.

**Transfer run.** Turn on rain reflections for a different ferry. Let players identify the missing condition before requesting new examples. Reject a fix that memorizes the first crate.

**Handoff.** The ferry carries the accepted reader and a log of difficult cases out beyond the breakwater.

**Instructor prompt.** Which images changed your next decision about what to label?

Source · `books/vol1/01_introduction/01_introduction.qmd#sec-introduction-datacentric-paradigm-shift-4eca`
Passage · vol1.data.dataset
Field links · chapter only

## I.02 · Cut the cable

**System Paradigms** · Data locality invariant

**Opening shot.** The ferry pulls away. A dotted line stretches from its mast to the shed. The scan reaches the shore after the gate has already chosen a lane.

**Player action.** Slide a reader between the deck computer and shore rack. Pin a departure deadline to the trace, then split the upload, inference and reply intervals. Rent a faster rack and see which parts of the trip stay the same.

**Simulation.** Replay the same images. Include upload bytes, link rate, propagation, queueing, compute and reply. The initial link is working but its minimum transit time exceeds the deadline. The deck unit has a smaller power allowance.

**Clear condition.** Decide locally or reduce transmitted work enough to finish before the fork. Preserve the quality floor and stay within the deck battery budget.

**Transfer run.** Sail behind the cliff. Try a local fallback with deferred logs. Check both decisions made offline and the power spent before docking.

**Handoff.** Bring the route trace to the crew meeting at Pier Six. The crew now knows which promises depend on a link.

**Instructor prompt.** What was the earliest possible shore response even with instant inference?

Source · `books/vol1/02_system_paradigms/02_system_paradigms.qmd#sec-ml-systems-data-locality-invariant`
Passage · vol1.system.locality
Field links · mlsys.placement

## I.03 · A promise to Pier Six

**ML Lifecycle** · Problem framing

**Opening shot.** A wall at Pier Six holds yesterday’s manual sorting tickets. A queue of uncertain crates occupies the only review spur. The captain and dock lead disagree about reopening it.

**Player action.** Replay the human shift and pin its outcome as the reference. Drag a boundary between automatic routing and review. Negotiate a release ticket with acceptable errors, response time and staffing. Sending everything to a person fills the spur.

**Simulation.** Freeze the baseline and evaluation population before the trial. The visible manifest records wrong routes, decision delay, review arrivals and crew capacity. Apply the declared acceptance rules to an unseen matched shift.

**Clear condition.** Release only a configuration that meets the promise and improves the stated objective over manual sorting. If none qualifies, keep manual operation and identify the failed condition.

**Transfer run.** Remove a reviewer. Ask which condition will break first. Try narrowing automated service to a supported route and publish its scope before replaying.

**Handoff.** The signed service ticket becomes the test applied to future readers. Mara sends recent footage to the training shed.

**Instructor prompt.** Which requirement would a single accuracy number have hidden?

Source · `books/vol1/03_ml_lifecycle/03_ml_lifecycle.qmd#sec-ml-workflow-balancing-competing-constraints-b92a`
Passage · vol1.lifecycle.requirements
Field links · mlsys.requirements

## I.04 · The hungry GPU

**Data Engineering** · Input pipeline

**Opening shot.** The live gate keeps working in a small dock view. Inside the shed, copies of yesterday’s frames stack up at decoder A. B and C stand still. The training GPU waits behind an empty chute.

**Player action.** Follow a recorded frame, pin the first growing queue and reconnect camera feeds by dragging plugs or selecting both endpoints. Try the suggested faster GPU against the same trace. It still waits. Split steady feeds among decoders and watch the idle gaps disappear.

**Simulation.** Retain Switchyard’s source fixture. Six feeds offer two frames each per tick. Three decoders can each serve four. The GPU accepts twelve. Queue arrivals, serve up to capacity, carry bounded excess and record overflow. Advance decoded frames on the next tick. Separate warm-up from sustained delivery.

**Clear condition.** Meet the training input target after warm-up without dropped frames. Reconcile every arrival with delivered, queued, in-flight or dropped IDs.

**Transfer run.** Synchronize bursts at unchanged averages. Separate correlated feeds or buffer a short peak. Then sustain overload and show when any finite buffer fills.

**Handoff.** The replay rig now feeds real batches into a memory cutaway. The live classifier stays unchanged until release.

**Instructor prompt.** Which queue filled first, and why did a faster GPU leave it full?

Source · `books/vol1/04_data_engineering/04_data_engineering.qmd#sec-data-engineering-ml-storage-requirements-performance-1b0d`
Passage · vol1.data.pipeline
Field links · mlsys.input-pipeline

## I.05 · Room on the bench

**Neural Computation** · Training holds four kinds of state

**Opening shot.** The GPU lid lifts. A memory timeline unfolds under the board. Weight blocks stay fixed while a bright ribbon of saved activations expands and pushes the last gradient block over the lip.

**Player action.** Drag the batch handle through forward, backward and update phases. Reserve slots for weights, saved activations, gradients and optimizer state. A successful inference layout appears to fit until backward begins. Shrink a microbatch or schedule recomputation.

**Simulation.** For this fixed model and precision, batch size changes saved activation volume. Hold parameter and optimizer sizes fixed. Count concurrent live allocations, including declared temporaries. Show extra work for recomputation and label unmodeled allocator overhead.

**Clear condition.** Complete a training update inside capacity with the requested effective batch. If accumulating gradients, include the additional passes in elapsed time.

**Transfer run.** Increase image resolution. Replay the peak and choose whether to save fewer intermediates or split the batch again under a time limit.

**Handoff.** The board retains a visible memory ceiling for comparing two candidate readers.

**Instructor prompt.** Why was the peak larger than the installed model file?

Source · `books/vol1/05_nn_computation/05_nn_computation.qmd#sec-neural-computation-memory-training-vs-inference`
Passage · vol1.computation.state
Field links · mlsys.training-state

## I.06 · The long label

**Network Architectures** · Inductive bias buys data and cost

**Opening shot.** A long crate passes under the lens. A stamped mark on one end changes the meaning of a symbol on the other. A narrow inspection window sees only one at a time.

**Player action.** Slide the window over an image. Fit a local pattern reader, extend its receptive field or add a path connecting distant regions. Run a race on common short labels and split codes. The most expensive reader spends extra time even on simple marks.

**Simulation.** Use matched candidate runs with explicit input sizes, training data and compute costs. Highlight the available receptive field separately from evidence that a trained model used a feature. Never treat a connection as proof of learning.

**Clear condition.** Meet the quality requirement on both label formats within the memory and latency limits carried from the bench.

**Transfer run.** Replace the long labels with local textures and reduce available examples. Compare which architectural assumption now pays off on a held-out set.

**Handoff.** The chosen reader becomes an operation graph in the shed’s glass inspection cabinet.

**Instructor prompt.** When did seeing farther justify its extra cost?

Source · `books/vol1/06_nn_architectures/06_nn_architectures.qmd#sec-network-architectures-architectural-principles-engineering-tradeoffs-362e`
Passage · vol1.architecture.bias
Field links · mlsys.inductive-bias

## I.07 · The glassworks

**ML Frameworks** · Kernel fusion

**Opening shot.** Through the glass, tiles move from the image reader to a memory bank and back between every operation. Most of the visible travel is the same intermediate image.

**Player action.** Join compatible crop, scale and normalization steps on the graph. Hover over an edge to trace its consumers. Fusing everything hides an intermediate needed by the archive lane. Restore the branch or materialize it once.

**Simulation.** Only allow declared legal rewrites. Compare values against reference outputs within the stated tolerance. Display kernel launches, bytes written and read, plus a modeled cost for extra resource pressure.

**Clear condition.** Reduce avoidable transfers on the fixed trace while preserving all requested outputs and the workspace limit.

**Transfer run.** A second reader requests the intermediate at another resolution. Replay a shared write against duplicate computation. Keep whichever meets the new contract.

**Handoff.** The validated execution graph becomes a training recipe that can be timed end to end.

**Instructor prompt.** Which removed write had a consumer you still needed?

Source · `books/vol1/07_frameworks/07_frameworks.qmd#sec-ml-frameworks-hybrid-approaches-jit-compilation-8954`
Passage · vol1.framework.fusion
Field links · mlsys.fusion | mlsys.graph-break

## I.08 · Before the tide turns

**Model Training** · Time to target quality

**Opening shot.** Two model launches race along the tide clock. One update drum spins quickly while its held-out quality flag barely moves.

**Player action.** Choose a batch recipe and checkpoint cadence, then pull the start lever. Scrub the first point each run reaches the release line. A fast step can lose when the recipe needs more steps. Save the earliest qualifying checkpoint.

**Simulation.** Use reproducible learning traces with validation at declared intervals. Count data stalls, updates, evaluations and checkpoint time. Keep a final test split sealed. Do not extrapolate unmeasured learning curves.

**Clear condition.** Reach the posted validation criterion in time to load the ferry and confirm the chosen checkpoint on the reserved test split.

**Transfer run.** Change the learning trace and cost of validation. The old checkpoint cadence can miss an early qualifying model. Compare total elapsed time using the same observation rules.

**Handoff.** The trace identifies the training allowance available for tomorrow’s much larger labeled archive.

**Instructor prompt.** What happened between a fast update and a usable model?

Source · `books/vol1/08_training/08_training.qmd#sec-model-training-learning-rate-scheduling-integration-451b`
Passage · vol1.training.quality-time
Field links · mlsys.time-to-train

## I.09 · The rare red stamp

**Data Selection** · Training subset

**Opening shot.** Already labeled cargo photos spill across a long sorting table. Repeated white cartons crowd a small stack of rare red island seals.

**Player action.** Select a training subset by sweeping out duplicates, reserving route coverage or paying for example scoring. Sorting only by frequency erases the red seal. Open the discard drawer to see which labeled cases the rule removed.

**Simulation.** Every image already has a label. Charge scoring and training against the same budget. Compare reviewed subset runs against the same untouched evaluation slices. Mark minimum retained support before selection.

**Clear condition.** Fit the budget, preserve required coverage and meet held-out quality by slice. If the minimum itself exceeds the allowance, show the conflict and request a narrower trial.

**Transfer run.** Make the rare stack full of near duplicates. Compare keeping many similar examples against a smaller varied selection at equal cost.

**Handoff.** A versioned training manifest travels with the new reader to the handheld bench.

**Instructor prompt.** What did the discarded images have in common besides their score?

Source · `books/vol1/09_data_selection/09_data_selection.qmd#sec-data-selection-informationcompute-ratio-8c0b`
Passage · vol1.selection.subset
Field links · mlsys.data-selection

## I.10 · Pocket reader

**Model Compression** · Quantization regimes and the cliff

**Opening shot.** A deckhand opens a handheld reader. The model fills the storage gauge before the last layer arrives. A tray of faded labels waits beside the charger.

**Player action.** Assign precision by layer and choose representative calibration samples. Apply uniform low precision for a quick fit, then replay the faded marks. Restore precision only where comparison shows a damaging change.

**Simulation.** Use supported formats, packing overhead, calibration ranges and quality results from matched trials. Track resident memory separately from transfer size. A smaller file earns no automatic speed bonus.

**Clear condition.** Fit the device and clear the agreed quality floors on each label family. Check actual supported operator paths for the proposed format.

**Transfer run.** Replace the calibration tray with bright samples and test at dusk. Recalibrate before buying a larger device and compare the same cases.

**Handoff.** A precision map changes how much data fits into the accelerator workspace.

**Instructor prompt.** Which layer earned its larger allocation?

Source · `books/vol1/10_model_compression/10_model_compression.qmd#sec-model-compression-quantization-precision-cd46`
Passage · vol1.compression.quantization
Field links · mlsys.quantization | mlsys.post-training-quantization | mlsys.quantization-aware-training

## I.11 · A shorter trip

**Hardware Acceleration** · Tiling

**Opening shot.** The view dives into the handheld chip. A small illuminated workbench sits between a slow freight lift and a grid of multiply units. Tiles keep returning to the lift.

**Player action.** Arrange input and weight tiles, reserve space for partial sums and choose the order in which the bench advances. Make the tile too large and a striped spill path opens. Reuse a loaded tile before evicting it.

**Simulation.** Count reads, writes, boundary fragments and useful operations for the same matrix product. Show the on-chip capacity and modeled bandwidth ceiling. Distinguish reduced traffic from elapsed time when arithmetic already dominates.

**Clear condition.** Return the correct product within numerical tolerance and reduce external bytes against the untiled baseline without exceeding workspace.

**Transfer run.** Change the matrix shape. Replay the old tile plan, count partially used tiles and rearrange the traversal. Check whether compute has become the limit.

**Handoff.** Save both the winning trace and its awkward counterexample for the public race.

**Instructor prompt.** Which transfer disappeared because a tile stayed on the bench?

Source · `books/vol1/11_hw_acceleration/11_hw_acceleration.qmd#sec-hardware-acceleration-performance-benefits-tiling-e7bd`
Passage · vol1.hardware.tiling
Field links · mlsys.tiling

## I.12 · The dockyard derby

**Benchmarking** · Benchmark specification

**Opening shot.** Two vendors set up racing lanes on the quay. One starts its stopwatch after decoding. The other counts from the camera shutter. Both claim victory.

**Player action.** Move start and finish flags to common boundaries. Lock input mix, warm-up, quality and concurrency before you see the rerun. A dazzling kernel demo loses its lead when the entire route is timed.

**Simulation.** Use identical request IDs, distinguish cold starts from steady state and expose the latency distribution, misses and denominators. Keep discarded or timed-out work in the accounting. Mark inconclusive results when runs cannot separate candidates.

**Clear condition.** Produce a reproducible comparison and choose a device that meets the original service ticket, or decline both with the failing condition visible.

**Transfer run.** Run a shift with frequent restarts. Check whether the original winner still wins when startup is part of the declared workload.

**Handoff.** The chosen device receives a live queue beside the ferry clock and retains its benchmark ticket.

**Instructor prompt.** Where did the two clocks disagree?

Source · `books/vol1/12_benchmarking/12_benchmarking.qmd#sec-benchmarking-benchmark-components-97cc`
Passage · vol1.measurement.protocol
Field links · mlsys.benchmark | mlsys.host-device-sync

## I.13 · Last boat out

**Model Serving** · Batching

**Opening shot.** Lanterns come on at the pier. Each live scan carries a small departure pennant. The GPU launch lever can send a partial batch or wait for more work.

**Player action.** Pull the lever yourself for one sailing, then set a maximum wait and batch size. A full batch looks efficient until the first pennant fades in the queue. Compare your policy with immediate launch on the same arrivals.

**Simulation.** Replay arrival, formation, service and reply times separately. Batch service time comes from a declared table. Count only correct results returned by their own deadlines. This is live serving, distinct from the training shed.

**Clear condition.** Meet the service promise and improve on-time completions or reduce idle cost at equal accepted work. Show the earliest expired request.

**Transfer run.** A quiet night brings sparse priority cargo. Shorten the wait or send it separately, then retest the daytime rush to expose the tradeoff.

**Handoff.** Keep the dispatch policy and its deadline trace for the staged release and the future fleet.

**Instructor prompt.** Which scan lost most of its time before inference began?

Source · `books/vol1/13_model_serving/13_model_serving.qmd#sec-model-serving-batching-helps-f1dc`
Passage · vol1.serving.batching
Field links · mlsys.batching

## I.14 · A new coat of paint

**ML Operations** · Safe release and tested rollback

**Opening shot.** One lane receives a new reader. Shiny replacement labels start bouncing into review there while the old lane looks calm. The release lever is halfway across the quay.

**Player action.** Split comparable traffic between versions, inspect label cohorts and decide whether to expand, pause or restore the old bundle. Rolling back only the weights leaves the new preprocessing rule active.

**Simulation.** Track model, transforms, configuration and observation time as a release unit. Distinguish early changes in input mix from confirmed errors when labels arrive. Show affected cargo since rollout.

**Clear condition.** Contain exposure to the affected lane, restore a compatible version and verify recovery on matched examples. Account for outstanding cargo before reopening.

**Transfer run.** Both versions deteriorate when fog arrives. Check the shared input before repeating a rollback and invoke the manual fallback if needed.

**Handoff.** The release log now records which island each incorrect decision affected.

**Instructor prompt.** Which evidence implicated a release rather than a change in the weather?

Source · `books/vol1/14_ml_ops/14_ml_ops.qmd#sec-ml-operations-rollback-strategies-safety-mechanisms-7707`
Passage · vol1.operations.rollback
Field links · mlsys.rollback

## I.15 · The outer islands

**Responsible Engineering** · Subgroup fairness

**Opening shot.** On the harbor map nearly every ferry glows green. At one small island the review cage is full. Open its ledger to see missed island crates and wrongly diverted mainland crates side by side.

**Player action.** Select a release rule with the crew before viewing outcomes. Compare destination-specific misses and false alarms, adjust review resources and test the rule. Matching shipment counts can still leave radically different error burdens.

**Simulation.** For each island show false negatives among actual positives and false positives among actual negatives, with sample sizes and different base rates. Offer insufficient evidence for sparse slices. Keep the crew’s stated priorities and capacity visible.

**Clear condition.** Meet the agreed error constraints and review budget on supported routes. Document any unresolved tradeoff and restrict rollout where evidence is inadequate.

**Transfer run.** The smallest island opens an infrequent route. Request targeted observations or keep manual handling there. Never report a missing denominator as zero errors.

**Handoff.** The signed release conditions and evidence gaps become binding on the final sailing.

**Instructor prompt.** Who bears the cost when the threshold moves?

Source · `books/vol1/15_responsible_engr/15_responsible_engr.qmd#sec-responsible-engineering-testing-across-populations-9f20`
Passage · vol1.responsibility.fairness
Field links · mlsys.fairness | mlsys.fairness-incompatibility | mlsys.group-fairness-metric

## I.16 · One last sailing

**Conclusion** · World synthesis

**Opening shot.** Mara returns the original blue crate. The harbor lights dim behind a departure board. The only visible symptom is a missed sailing in last night’s replay.

**Player action.** Draw a hidden shift with a decoding backlog, memory spill or changed label mix. Pin the first failing stage and spend a limited repair window on one intervention. Buying compute loses time when the failure lies elsewhere.

**Simulation.** Compose earlier traces with shared units, inventory and release rules. Freeze the workload for the before-and-after replay. Reveal the injected cause only after the player has committed a diagnosis. Accept alternate valid repairs.

**Clear condition.** Deliver the required cargo under the single-node limits while respecting the route guarantees. Retain a trace that distinguishes the chosen repair from an ineffective alternative.

**Transfer run.** Change the binding constraint without announcing the chapter. Reuse the original repair on a ghost run and adapt the live plan. Reject a claimed win based on fewer admitted crates.

**Handoff.** A second pier requests a copy of the working shed. Save the reader, traces, power bill and release agreement before the camera crosses the inlet.

**Instructor prompt.** Which cost will remain even if you copy the entire machine?

Source · `books/vol1/16_conclusion/16_conclusion.qmd`
Passage · Synthesis
Field links · synthesis
