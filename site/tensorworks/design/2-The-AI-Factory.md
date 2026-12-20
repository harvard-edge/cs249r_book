# II · The AI Factory

**Across the inlet · Daylight**

Pull back from the first shed at lower left. Follow an overhead cable bridge into a glass hall on the far bank. Faces of racks glow only when doing useful work. The same ferry provides scale. The player can still trace a crate back to its camera.

### 01–05 · Cross the water

Copy the shed and meet the first synchronization stall. Wire power zones, shape traffic, prefetch images and overlap reductions. Expose waiting as empty gaps in the rack rhythm, with a trace on selection.

### 06–11 · Share the fleet

Open rack doors for memory placement. Lose a rack, recover a job, allocate gangs and balance live requests. Bring the handheld reader back as an intermittently connected client. Keep training updates and serving requests visually distinct.

### 12–17 · Run a public service

Version releases, limit data use, route uncertain cases, shift power use and hear appeals. During the festival capstone, activate a previously unseen outage and traffic mix. Keep promises visible by route.

**World handoff.** Bring up the far bank one building at a time. A refused booking leaves a real empty berth. At the end, a line of unanswered dispatch tickets runs up to the newly glazed tower. Send the oldest one upstairs.

## II.01 · A second shed

**Introduction** · Distributed step time

**Opening shot.** The island crews want a reader trained on their labels before the next crossing. Your original shed is still working when its new neighbor finishes a practice batch and falls silent.

**Player action.** Drag a copy of your machine to an empty berth and split the same global batch between sheds. Follow an update across the water. Rent another worker and watch the fast crews wait even longer for the last contribution.

**Simulation.** The trace separates local work, waiting for the slowest worker and exposed exchange time. Replays hold the example order, global batch, update boundaries and optimizer recipe fixed. The exercise assumes synchronous updates and a fixed quality trajectory for that recipe.

**Clear condition.** Reach the same held-out quality before the original run under the posted rental ceiling. Point to the interval that limited the winning layout.

**Transfer run.** The remote shed now shares a busy crossing. Compare moving work closer with adding a worker on the far bank. Check elapsed time at the same quality marker.

**Handoff.** Keep the leased machines and their simulated work traces for the electrical crew.

**Instructor prompt.** Which part of the training step refused to shrink when you split the work?

Source · `books/vol2/01_introduction/01_introduction.qmd#sec-vol2-introduction-fleet-law`
Passage · vol2.fleet.step-time
Field links · mlsys.parallel-efficiency

## II.02 · The lights dim

**Compute Infrastructure** · Rack power envelope

**Opening shot.** Pier lights flicker whenever the training shift starts. A refrigeration crew rolls a cart past dark racks while the port still appears to have spare power.

**Player action.** Snap power leads onto zone boards. Offset start times, redistribute racks or cap a training run. Packing the fastest machines beside the shortest cable sends a single zone into throttling as their peaks coincide.

**Simulation.** Each rack draws from a scenario power trace. A zone has an electrical limit and a cooling limit expressed as allowable load. The lower active limit governs. The board records concurrent demand and the useful updates lost to throttling. Thermal behavior is simplified.

**Clear condition.** Keep every zone inside its active limits through the shift and complete the scheduled priority updates by departure.

**Transfer run.** A cooling unit drops out while the electrical meter stays green. Replay the same workload with staggered starts and then with a rack moved. Check which limit was binding.

**Handoff.** The live power map now constrains where you can place the next network connections.

**Instructor prompt.** Why did spare power at the other pier fail to keep this rack running?

Source · `books/vol2/02_compute_infrastructure/02_compute_infrastructure.qmd#sec-compute-power-wall`
Passage · vol2.hardware.power-envelope
Field links · mlsys.rack-power-density

## II.03 · Across the inlet

**Network Fabrics** · Bisection bandwidth and topology economics

**Opening shot.** Two bridge spans light up as the sheds trade model updates. The first pair finishes promptly. When the full fleet begins, a line of waiting transfers stretches to the warehouses.

**Player action.** Pull talking racks onto the same bank, move a cable or lease another crossing. Widening the fastest local spur makes a dramatic animation but leaves the shared crossing just as busy.

**Simulation.** Each flow follows a fixed path and shares capacity on its contested links. A cut view sums traffic that must cross the inlet in each direction. Queue ribbons show demand that has yet to clear. This exercise omits adaptive routing.

**Clear condition.** Complete the synchronized round within the bridge budget and clear the crossing queues before the next round starts.

**Transfer run.** A different job talks to every bank. Replay the previous layout and compare the bytes that must cross with the feasible capacity of the cut. Test a wider bridge against regrouping.

**Handoff.** Keep the installed links and the traffic overlay for the storage boats.

**Instructor prompt.** When did moving a rack save more time than buying a faster local cable?

Source · `books/vol2/03_network_fabrics/03_network_fabrics.qmd#sec-network-fabrics-topology`
Passage · vol2.network.bisection-bandwidth
Field links · mlsys.network-topology | mlsys.bisection-bandwidth

## II.04 · Cold store

**Data Storage** · Prefetching

**Opening shot.** A pallet of training images reaches the cold store. Across the quay, readers repeatedly empty their staging shelves and wait for the next crate of data.

**Player action.** Drag future shards onto each reader’s staging timeline. Make room by evicting old shards and reserve a slot for urgent reads. Pulling the entire archive early leaves current work competing with speculative traffic.

**Simulation.** Shelf space represents finite memory. A fetch occupies link time and takes space on arrival. Readers stall only when their next required shard is absent. A replay distinguishes helpful prefetches, unused arrivals and repeated reads. The storage trace is fixed.

**Clear condition.** Finish the epoch in the announced window without exceeding shelf capacity or consuming a stale shard. Beat the original blocked-reader time.

**Transfer run.** The next epoch shuffles shard order. Compare a deep speculative queue with a short queue driven by the announced order. Look for evictions immediately followed by another fetch.

**Handoff.** Staging reservations stay on the shared crossing when gradient traffic arrives.

**Instructor prompt.** What made a successful early fetch become wasted traffic on the next run?

Source · `books/vol2/04_data_storage/04_data_storage.qmd#sec-storage-pipelining`
Passage · vol2.storage.prefetch
Field links · mlsys.input-prefetching

## II.05 · Pass the baton

**Collective Communication** · Exposed communication under overlap

**Opening shot.** The last training ferry waits under a crane. Every rack has finished computing gradients, but the update cannot leave until the network finishes combining them.

**Player action.** Arrange ready gradients into matching buckets across workers. Launch a bucket while later layers still compute. Sending each tiny result immediately creates a long procession of message startups. Waiting for everything leaves the link unused early.

**Simulation.** A bucket starts after its last required contribution is ready. The network charges startup plus transfer time and processes a common collective order. The update waits for every required reduction. Colored bands distinguish hidden work from the exposed tail.

**Clear condition.** Shorten the step against the all-at-once baseline while matching the reference reduced gradients within the specified numerical tolerance.

**Transfer run.** A replacement link has higher startup cost. Group early results and compare the last completion marker with the smallest-bucket schedule under identical data.

**Handoff.** Save the communication timeline and bucket layout as the starting point for a larger model.

**Instructor prompt.** Which early launch actually advanced the update, and which only added overhead?

Source · `books/vol2/05_collective_communication/05_collective_communication.qmd#sec-communication-overlap-limits`
Passage · vol2.collective.overlap
Field links · mlsys.communication-overlap

## II.06 · Too big for one rack

**Distributed Training** · Sharded data parallelism

**Opening shot.** The new reader recognizes long island codes. Its training state spills beyond the memory line on every rack before the first update can finish.

**Player action.** Separate parameter, gradient and optimizer trays. Choose which to replicate and which to partition across a worker group. Watch workers gather missing pieces. Dividing every tray as finely as possible frees space but fills the uplink with repeated exchanges.

**Simulation.** Track resident shards, temporarily gathered parameters, activation peaks and communication buffers by phase. The visible high-water mark includes overlaps. The simulator offers fixed sharding recipes with documented exchanges rather than arbitrary partition schedules.

**Clear condition.** Complete a synchronized update within the time and per-worker memory limits. Compare the reconstructed state against a small reference update.

**Transfer run.** Reduce uplink capacity and replay the most heavily sharded recipe. Try replicating a frequently fetched component or keeping a group on one bank. Confirm both peak memory and elapsed time.

**Handoff.** The selected shard ownership map becomes the inventory required for a complete checkpoint.

**Instructor prompt.** Why did a model that fit at rest run out of room during computation?

Source · `books/vol2/06_distributed_training/06_distributed_training.qmd#sec-distributed-training-systems-systems-memoryefficient-data-parallelism-zero-fsdp-0e69`
Passage · vol2.training.state-sharding
Field links · mlsys.state-sharding

## II.07 · Blackout Ridge

**Fault Tolerance** · Recovery

**Opening shot.** A ridge substation goes dark. Most of the new reader survives on disk, but a missing shard leaves the newest save unusable. Cargo waits under the training shed clock.

**Player action.** Set save points along the timeline, inspect the manifest and choose a restore generation. Revoke the failed writer’s authority before resuming. Grabbing the newest individual files mixes training steps and the loader refuses the snapshot.

**Simulation.** A committed generation binds model shards, optimizer state and data position. Writes contend with training reads. Recovered progress starts at the last complete committed point. A timeline separates failure detection, reload, warmup and replay of lost work. Failure times come from scenario traces.

**Clear condition.** Reach the quality target after the outage without mixing generations or accepting stale writes. Reconcile replayed work with the ledger.

**Transfer run.** A slower storage shift makes frequent saves expensive. Sweep the same candidate schedules across unseen outage traces and compare completion time including unsuccessful runs. The missing rack returns during recovery. Verify its stale write is refused.

**Handoff.** Retain the recovery manifest and resource requirements for scheduling replacement workers.

**Instructor prompt.** What did the most recent usable save contain that the newest files lacked?

Source · `books/vol2/07_fault_tolerance/07_fault_tolerance.qmd#sec-fault-tolerance-reliability-reliability-recovery-procedures-002d`
Passage · vol2.reliability.recovery
Field links · mlsys.fencing

## II.08 · The berth puzzle

**Fleet Orchestration** · Gang scheduling

**Opening shot.** A long training job waits outside an apparently empty berth. Available GPUs appear as scattered lights among racks running short jobs for island crews.

**Player action.** Slide job blocks across the rack calendar. Reserve a compatible group for the long run and fit short jobs into gaps that end before the reservation. Giving each arriving job any free slot fragments the only suitable group.

**Simulation.** The gang starts together on a valid connected set. Jobs hold their slots until completion and use declared durations in the opening replay. A second view shows age in the waiting queue, including time before admission.

**Clear condition.** Launch the gang inside its reservation and meet the posted service windows for the smaller jobs. Explain any intentionally idle slot.

**Transfer run.** A backfilled job now has an uncertain finish. Compare a conservative reservation with allowing a checkpointable job into the gap. Include the cost of evacuation.

**Handoff.** The resource calendar and waiting-time trace become the baseline for judging fleet efficiency.

**Instructor prompt.** When did leaving a GPU idle let more crews finish on time?

Source · `books/vol2/08_fleet_orchestration/08_fleet_orchestration.qmd#sec-fleet-orchestration-gang-scheduling`
Passage · vol2.scheduling.gang
Field links · mlsys.gang-scheduling | mlsys.backfill-scheduling | mlsys.resource-deadlock

## II.09 · The busy factory

**Fleet Efficiency** · ML goodput

**Opening shot.** Every shed shines green on the utilization map. The captain opens the quality log and finds that the latest reader has barely improved since the previous sailing.

**Player action.** Choose a global batch and a supported training recipe. Race the same data budget on the shared fleet. Chase the largest examples-per-second display and watch the quality buoy advance less per example.

**Simulation.** Use documented learning traces for each supported recipe. Plot examples processed, elapsed rental time and held-out quality together. Compare useful statistical progress at comparable training stages. Avoid extrapolating one batch-size curve to every model. A separate capacity ledger assigns each lost interval once to scheduling, runtime or program inefficiency.

**Clear condition.** Reach the posted quality target sooner than the busiest reference run under the same rental ceiling. Keep the held-out evaluation protocol fixed.

**Transfer run.** A new trace changes how quickly additional examples stop helping. Compare smaller batches with a scheduled change and check the first quality crossing rather than the busiest interval.

**Handoff.** Publish the accepted reader and its resource profile to the serving quay.

**Instructor prompt.** Which recipe processed fewer images but delivered a useful reader earlier?

Source · `books/vol2/09_performance_engineering/09_performance_engineering.qmd#sec-performance-engineering-goodput-family`
Passage · vol2.goodput.statistical
Field links · mlsys.statistical-goodput

## II.10 · Night Freight

**Serving at Scale** · SLO goodput and the serving tax

**Opening shot.** The evening ferry unloads a crowd while the archive crew submits a bulk scan. The GPU finishes impressive piles of work as impatient passengers watch their tickets expire.

**Player action.** Separate urgent scans from bulk requests. Reserve a replica, change the dispatch timer or allow unused capacity to flow between lanes. Waiting for every batch to fill strands the last urgent requests.

**Simulation.** Tickets retain arrival time, deadline, correctness and completion time. Count a correct reply once only if it meets its own deadline. Dropped tickets remain in the arrival ledger. Service times follow fixed batch profiles for the selected reader.

**Clear condition.** Improve correct on-time responses over the bulk-first schedule while honoring the bulk completion promise and replica budget.

**Transfer run.** The next ferry arrives nearly empty and the archive queue grows. Compare a rigid reservation with borrowing spare capacity. Check both lanes when a sudden urgent arrival interrupts borrowing.

**Handoff.** The serving pool and per-route deadline traces travel with the ferries.

**Instructor prompt.** Why did the schedule with the highest raw throughput lose the departure race?

Source · `books/vol2/10_inference/10_inference.qmd#sec-inference-scale-fundamental-inversion-training-vs-inference-8834`
Passage · vol2.serving.slo-goodput
Field links · mlsys.slo-goodput

## II.11 · Ferries offline

**Edge Intelligence** · Client participation

**Opening shot.** The closest ferry delivers a fresh reader update every time it docks. The outer islands return after the aggregation window closes, and their uncommon stamps keep failing.

**Player action.** Pin upload slots to docking windows. Choose participating crews, reserve link space for late routes and set the round cutoff. Taking only the first replies fills the update board quickly but repeatedly excludes distant routes.

**Simulation.** Local examples stay aboard. Fixed local-update fixtures depend on the initial model version. Aggregate only compatible contributions with declared weights. Show invited and completed participation by route alongside separate route evaluation results. The lesson makes no confidentiality guarantee.

**Clear condition.** Meet the service floor on every held-out route within the radio allowance and complete the round before release.

**Transfer run.** The outer boat docks early but has little bandwidth. Compare a new invitation order with reserving airtime. Check actual uploads rather than the invitation list.

**Handoff.** Carry the route cohorts and accepted model version into the deployment registry.

**Instructor prompt.** Which crews influenced the model, and how could you tell from the return log?

Source · `books/vol2/11_edge_intelligence/11_edge_intelligence.qmd#sec-edge-intelligence-client-scheduling-f675`
Passage · vol2.federated.participation
Field links · mlsys.client-sampling

## II.12 · The split fleet

**ML Operations at Scale** · Staged rollout exposure budget

**Opening shot.** A new reader works at headquarters. At the island shed, a stack of upside-down labels grows beside a scanner whose status lamp says the update succeeded.

**Player action.** Route a limited share to the candidate and retain a comparable control. Inspect a misread crate’s model, image transform and schema. Replacing only the model leaves a stale preprocessing package active at the island.

**Simulation.** A release manifest binds compatible components. The port records exposure by site and route, including requests served before delayed labels arrive. A rollout gate compares matched cohorts against the announced error and exposure policy.

**Clear condition.** Contain the regression within the exposure allowance, restore a compatible bundle everywhere and verify recovery with fresh labeled scans.

**Transfer run.** A rare route disappears from a random canary. Replay with targeted route representation and compare which error would have escaped a fleet average.

**Handoff.** Keep the version and exposure record for later appeals. Statistics requests now arrive from port management.

**Instructor prompt.** Which evidence distinguished a faulty model from an incompatible deployment?

Source · `books/vol2/12_ops_scale/12_ops_scale.qmd#sec-ml-operations-scale-staged-rollout-strategies-2d1f`
Passage · vol2.operations.rollout
Field links · mlsys.rollout

## II.13 · The privacy ledger

**Security & Privacy** · Privacy budget

**Opening shot.** Several harbor offices request slightly different counts of passengers using the island ferry. The dispatch desk has a finite allowance for releasing statistics about the same travelers.

**Player action.** Choose an approved summary, reuse an existing result or decline a request. Handing every office a freshly randomized answer looks responsive but consumes the shared allowance. Let offices derive compatible totals from the same released table.

**Simulation.** Use a declared adjacency definition and a library of preconfigured pure differential privacy mechanisms with bounded contributions. The exercise adds their stated privacy costs conservatively for overlapping populations. Reusing released output without new data access consumes no extra budget. Display utility over repeated simulated draws. Score policies on the same concealed bank of simulated draws so one lucky sample cannot win.

**Clear condition.** Provide the required planning statistic within the declared utility criterion and stay inside the ledger allowance across offices.

**Transfer run.** The next request needs a finer breakdown unavailable from the released table. Replay with an earlier joint release or defer the optional report. Compare retained utility.

**Handoff.** The remaining allowance constrains what diagnostic summaries can be released during fog.

**Instructor prompt.** When did two reports use the same release, and when did they spend again?

Source · `books/vol2/13_security_privacy/13_security_privacy.qmd#sec-security-privacy-privacy-budget-composition-edbe`
Passage · vol2.privacy.budget
Field links · mlsys.dp-sgd

## II.14 · Fog bank

**Robust AI** · Per-request competence contract

**Opening shot.** Fog rolls over the quay. The reader sends uncertain parcels to a review desk until crates block the aisle and the ferry crew stops loading.

**Player action.** Adjust the acceptance threshold by supported condition. Assign reviewers or pause intake at a lane. Sending every difficult frame to a person reduces automated mistakes while letting the review queue exceed its physical space.

**Simulation.** Held-out fog traces supply confidence and correctness. Human review uses finite service times and a bounded queue. Display accepted coverage, errors among accepted scans, waiting cargo and eventual wrong deliveries. Confidence can become misleading when the scene changes.

**Clear condition.** Stay within the wrong-delivery and review limits while completing the promised service. Declining every scan cannot satisfy the job.

**Transfer run.** A new camera produces confident mistakes in glare. Compare threshold changes with suspending that input and routing parcels to a covered lane. Inspect different conditions separately.

**Handoff.** The fallback staffing plan and minimum serving capacity become fixed commitments for energy scheduling.

**Instructor prompt.** What happened to the work your model declined?

Source · `books/vol2/14_robust_ai/14_robust_ai.qmd#sec-robust-ai-selective-prediction`
Passage · vol2.robustness.selective-prediction
Field links · mlsys.selective-prediction | mlsys.conformal-prediction

## II.15 · Wind window

**Sustainable AI** · Carbon-aware placement and time-shifting

**Opening shot.** Wind turbines start turning on the far shore just as the archive requests a new training run. Ferry scanners still need prompt service at the home pier.

**Player action.** Move flexible jobs along the tide clock or across the inlet. Reserve capacity for the scanners. Sending everything to the greenest hour creates a queue and may force a late run under a different power mix.

**Simulation.** For each site and interval, combine modeled energy with the corresponding electricity carbon intensity. Count transfer energy using the declared boundary. Track workload completion separately. The comparison covers operations only and excludes manufacturing impacts.

**Clear condition.** Reduce modeled operating emissions against the same-work baseline while retaining quality, delivery deadlines and protected serving capacity.

**Transfer run.** The wind forecast slips during a transfer. Replay with a local fallback and compare realized emissions and missed promises against the original plan.

**Handoff.** Save the schedule, energy assumptions and decision records for the port’s public review.

**Instructor prompt.** Why could moving a job to a cleaner site increase total emissions?

Source · `books/vol2/15_sustainable_ai/15_sustainable_ai.qmd#sec-sustainable-ai-carbonaware-scheduling-c2db`
Passage · vol2.sustainability.carbon-scheduling
Field links · mlsys.carbon-aware-scheduling

## II.16 · The missing manifest

**Responsible AI** · Contestability

**Opening shot.** A dockworker brings a rejected crate with an intact island seal. Other crews remember similar rejections but cannot tell who can reverse the decision.

**Player action.** Attach a receipt and a challenge route to each rejection. Assign an authorized reviewer, inspect the original release manifest and restore a valid booking. Closing the complaint after sending a polite reply leaves the crate on the dock.

**Simulation.** A case links a decision, version, available evidence, review authority and recorded remedy. Fixtures provide independent adjudications. Track time to actual restoration separately from acknowledgment. The exercise represents a port policy, not a legal determination.

**Clear condition.** Resolve the valid cases, retain justified rejections with explanations and verify that the repaired route accepts eligible cargo on replay.

**Transfer run.** A crew with intermittent connectivity cannot submit the standard form. Add an offline appeal channel and compare cases reaching review against the original rejection ledger.

**Handoff.** The appeals channel, decision records and override authority remain available during the festival.

**Instructor prompt.** How would you detect a route whose crew never managed to complain?

Source · `books/vol2/16_responsible_ai/16_responsible_ai.qmd#sec-responsible-ai-transparency-contestability-2f2c`
Passage · vol2.governance.contestability
Field links · mlsys.contestability

## II.17 · All ports open

**Conclusion** · World synthesis

**Opening shot.** Festival lanterns come on across every pier. An island boat arrives early, the reader update is halfway through deployment and a rack disappears from the power map.

**Player action.** Set a reservation for urgent scans, decide whether to freeze the rollout and choose a recovery window for training. Chasing full utilization can leave no connected capacity to restore the job. Follow one delayed crate through the serving and review queues.

**Simulation.** Replay the inherited network, storage, serving, release and power rules on a shared event clock. Record active constraints at each event. Review service, recovery and governance separately so a high aggregate score cannot erase a violated commitment.

**Clear condition.** Protect the published service promises, recover from a consistent snapshot, reconcile disputed cargo and finish required work inside the operating budget.

**Transfer run.** A second festival swaps the order of the outage and arrival rush. Replay the original schedule, then revise the reservation or defer a release. Identify the first divergent event.

**Handoff.** The harbor hands its service catalog, authority limits and unresolved overnight requests to the first dispatcher in World III.

**Instructor prompt.** Which decision would you delegate overnight, and what evidence would you require before accepting it?

Source · `books/vol2/17_conclusion/17_conclusion.qmd`
Passage · Synthesis
Field links · synthesis
