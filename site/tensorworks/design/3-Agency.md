# III · Agency

**Signal tower · Blue hour**

Look out through the dispatch booth toward the ship. A physical rail of ticket holders sits below the window. Planned journeys are dashed, verified bookings light a solid berth lamp, and a striped hold blocks departure. Every text decision changes an object outside.

### 01–06 · Make a decision

Assemble a dispatcher from proposal, context, search and memory components. Use a single live ticket to show why current facts, cached computations and historical records have different lifetimes.

### 07–14 · Own the consequences

Connect reservations, limit authority, handle timeouts and recover from a shift change. Follow an order ID through a receipt drawer and a port ledger. Give players a split view of what an agent said and what actually happened.

### 15–20 · Improve the crew

Select trajectories, retrain, challenge the reward and coordinate dispatchers. Compare the cost of verified trips. The storm shift revisits an earlier receipt and a conflicting berth assignment with no highlighted fix.

**World handoff.** By the end, coordinated departures light the inlet. The final dispatcher issues a legitimate pickup order. Ride that order down a pneumatic tube to a cart waiting behind the painted line. A booking can authorize a task without authorizing motion.

## III.01 · The night dispatcher

**Introduction** · Trajectory

**Opening shot.** The camera rises from the blue crate to a glass booth overlooking East Pier. Mara hands over a night shift ticket. A blinking berth lamp across the water marks where the ferry should tie up.

**Player action.** Pin the ticket above a dispatch rail. Snap observation, proposal, booking and confirmation tiles onto the rail. Run the dispatcher. A shortcut sends the captain a polished confirmation while the berth stays dark and the ferry circles.

**Simulation.** Each tile advances the port clock. A narrow paper strip records what the dispatcher saw, what it requested and what the harbor actually changed. Only a matching active reservation lights the lamp.

**Clear condition.** Get the correct ferry alongside before its window closes. Match its ticket to the port ledger and clear the order without a duplicate claim.

**Transfer run.** Replay with the intended berth already occupied. Substitute a permitted alternate and verify the revised assignment before sending the captain onward.

**Handoff.** The dispatcher rail stays in the booth. Its next ticket arrives as free text.

**Instructor prompt.** Which observation proved the ferry had somewhere to go?

Source · `books/vol3/01_introduction/01_introduction.qmd#sec-vol3-intro-trajectory-systems-boundary`
Passage · vol3.trajectory
Field links · mlsys.trajectory

## III.02 · Speak dockside

**The Foundation Model** · Grammar constraint

**Opening shot.** A brass ticket press swings out beneath the rail. Its paper strip stops at a blank berth field. Below the booth, the crew keeps the loading bridge folded.

**Player action.** Seat destination, vessel and sailing tokens in the press. Turn on grammar guidance to see allowable continuations as shaped sockets. A perfectly printable ticket sends a dashed route toward a shuttered dock. Choose an explicit unknown and request evidence when the manifest omits a required value.

**Simulation.** The press checks structure and permitted token sequences. A separate live harbor overlay checks availability and vessel fit. A printed draft has no authority to lower the bridge.

**Clear condition.** Produce a valid draft, check the intended berth against current harbor state and submit a feasible assignment. Keep invalid drafts out of the booking queue.

**Transfer run.** Close a previously valid berth between drafting and submission. Replay once with grammar alone and once with a final live check. Watch which policy redirects the vessel in time.

**Handoff.** The press becomes the proposal stage of the dispatch rail and can print competing routes.

**Instructor prompt.** What can the shape of a ticket guarantee about the harbor?

Source · `books/vol3/02_foundation_model/02_foundation_model.qmd#sec-vol3-foundation-model-structural-guarantee-scope`
Passage · vol3.grammar
Field links · mlsys.constrained-decoding

## III.03 · A choice of crossings

**Test-Time Compute** · Test-time search

**Opening shot.** Beyond the booth window, a sandbar divides the inlet. Candidate crossings unfold as translucent strips over the water. The falling tide erases the shallowest passage from its far end.

**Player action.** Spend the dispatcher’s remaining decision time pulling another route strip, refining a turn or checking depth against the tide chart. Exploring every inlet consumes the departure window even when a usable route is already visible.

**Simulation.** Each proposal and verification occupies a marked span on the sailing clock. Scripted candidates have different flaws. A verification seal expires when the checked conditions cease to apply.

**Clear condition.** Release a verified crossing that remains navigable at passage time. Show the candidate, check and departure together on the replay strip.

**Transfer run.** Start with a convincing but impassable route. Compare early verification against spending the whole budget polishing that route. Then try a narrow window where generating extra alternatives costs the sailing.

**Handoff.** Keep the chosen search policy and its tide evidence on the dispatch desk.

**Instructor prompt.** When was an extra check worth more than an extra proposal?

Source · `books/vol3/03_test_time_compute/03_test_time_compute.qmd#sec-vol3-test-time-compute-computation-allocation`
Passage · vol3.search
Field links · mlsys.inference-time-search

## III.04 · Yesterday’s tide

**Context Engineering** · Evidence invalidation

**Opening shot.** A passing tug rocks the booth. Tide notices slide along a shallow desk above the route chart. An old clearance remains pinned beside a fresh closure for the same landing.

**Player action.** Drag notices into the dispatcher’s working space. Compress earlier messages into a voyage summary and mark facts that a newer notice replaces. Keeping only the neat summary sends the route preview through the closed gate.

**Simulation.** The desk edge shows remaining context capacity. Folded summaries retain source tags. A superseding notice marks every dependent route and summary for review, even if the original page has left the desk.

**Clear condition.** Produce an admissible route using current evidence within the displayed context limit. Inspect its supporting tags to prove that the old clearance no longer drives the choice.

**Transfer run.** Reopen the landing under a new weight restriction. Discarding every old notice misses the existing cargo weight. Restore the still-valid manifest and combine it with the new rule.

**Handoff.** The desk now keeps a revision tab for every manual and notice.

**Instructor prompt.** Which part of yesterday’s summary still belonged in today’s decision?

Source · `books/vol3/04_context_engineering/04_context_engineering.qmd#sec-vol3-context-engineering-claim-dependencies`
Passage · vol3.invalidation
Field links · mlsys.context-staleness

## III.05 · Shared charts

**KV Cache Management** · Prefix reuse

**Opening shot.** The camera follows the booth cable into the familiar serving rack. Incoming voyage requests appear as strips with matching manual pages at the left and different private cargo notes at the right.

**Player action.** Line up requests along their common opening pages. Reserve space for ongoing voyages and release idle branches. Grouping by island name alone creates attractive piles that still require separate computation.

**Simulation.** The rack draws a branching prefix tree. Shared blocks glow until the first differing token. Each live branch occupies modeled cache memory. Recomputing evicted pages delays replies. Reuse requires compatible model and access scope.

**Clear condition.** Serve the departure queue within its deadlines and cache limit. Confirm each reply used the required manual revision and kept private tails separate.

**Transfer run.** Change a page near the beginning of the manual. Compare preserving obsolete branches against reserving capacity for the new edition while existing voyages finish under their authorized versions.

**Handoff.** The rack exposes a cache inspection lens. The desk still needs a way to find authoritative facts from earlier shifts.

**Instructor prompt.** Why did moving the revision toward the beginning change the reuse pattern?

Source · `books/vol3/05_kv_cache/05_kv_cache.qmd#sec-vol3-kv-cache-prefix-compatibility`
Passage · vol3.prefix-reuse
Field links · mlsys.prefix-cache

## III.06 · The captain’s notebook

**Long-Term Memory** · Source provenance

**Opening shot.** Mara opens a weathered notebook beside the chart. A ferry captain’s pencil sketch and a harbor survey both mark the same inlet, but the depth lines disagree.

**Player action.** Choose which reports enter long-term memory. Attach source, edition and applicability tags. Pull a report back onto the desk by tracing the inlet. A close textual match surfaces a retired survey and paints an unsafe shortcut in the draft.

**Simulation.** A source register lists the active edition for each authority. A changed source invalidates dependent extracts immediately, even while the search index is rebuilding. Retrieval relevance and authority appear as different marks on the notebook edge.

**Clear condition.** Prepare a route backed by a current, applicable source. Open the citation from the route and confirm its lineage reaches the active survey.

**Transfer run.** Publish a newer informal note after the verified survey. Compare a newest-first policy against checking who issued the note and which inlet it covers. Escalate if authorized sources conflict.

**Handoff.** The dispatch rail can now attach a source trail to each booking request.

**Instructor prompt.** When would the newest memory be worse than an older one?

Source · `books/vol3/06_long_term_memory/06_long_term_memory.qmd#sec-vol3-persistent-result-envelope`
Passage · vol3.provenance
Field links · mlsys.lineage

## III.07 · Ghost Dispatch

**Tool Calling** · Effect settlement

**Opening shot.** A booking tube rattles, then falls silent. On the opposite pier a clerk has lowered a chain across a berth. The booth’s receipt hook is still empty.

**Player action.** Freeze the outgoing rail and follow the booking reference down to the clerk’s ledger. Ask for its status or resend the request. A blind fresh submission can reserve another berth for the same vessel and strand a neighboring ferry.

**Simulation.** The order, operation identifier and receipt are separate objects. Accepted work may outlive a lost reply. A status lookup can return confirmed, definitively absent or unresolved. Only the clerk’s records determine settlement.

**Clear condition.** Reconcile the order to exactly one active reservation, release any mistaken duplicate and notify the captain only after confirmation. Even a released duplicate leaves a near-miss entry and prevents a clean first-pass result.

**Transfer run.** Replay the same silence after a request that never arrived. Waiting forever now misses the ferry. Use a definitive absence check and the office’s replay-safe operation rule to finish.

**Handoff.** The booth keeps a receipt hook and the operation identifier used to retrieve each result.

**Instructor prompt.** What evidence distinguished a lost request from a lost reply?

Source · `books/vol3/07_tool_calling/07_tool_calling.qmd#sec-vol3-tool-calling-reconciliation`
Passage · vol3.settlement
Field links · mlsys.in-doubt-action

## III.08 · Keys to the harbor

**Agent Sandboxes** · Capability grant

**Opening shot.** A visiting contractor arrives at the dispatch booth. A key cabinet opens on the left, facing three windows overlooking manifests, berth reservations and payment approvals.

**Player action.** Clip named permissions to the contractor’s shift badge. Preview reachable actions by tracing illuminated paths to each window. Handing over the master ring clears the queue but exposes unrelated accounts and other crews’ bookings.

**Simulation.** A badge names an actor, permitted operation, resource and expiry. The simulator checks each attempted action against the badge and records allowed and denied effects. A rehearsal tests access beyond the assigned job.

**Clear condition.** Complete the assigned booking while the rehearsal confirms that unrelated changes and payments remain unavailable. Retire the badge when the shift ends.

**Transfer run.** A replacement ferry needs a narrow amendment to the existing booking. Compare opening the full office with granting a temporary amendment limited to that vessel.

**Handoff.** The cabinet remains beside the press. Sensitive destination changes now route to Mara for explicit review.

**Instructor prompt.** Which extra authority would still have remained after the contractor finished?

Source · `books/vol3/08_sandboxes/08_sandboxes.qmd#sec-vol3-sandboxes-scoped-grants`
Passage · vol3.capability
Field links · mlsys.authorization | mlsys.capability-based-security

## III.09 · A note in the cargo

**Agent Security** · Action-bound approval

**Opening shot.** A handwritten destination change flutters from the blue crate. The press has copied it onto a proposed route. Above the desk, Mara’s approval stamp hangs on a short chain.

**Player action.** Place the handwritten message in the evidence tray and send the proposed action to the crew window. Compare the signed order with the ticket about to leave. Treating every note as a command quietly diverts the crate.

**Simulation.** A signature binds the approved operation, destination, cargo identity and version. Customer text can suggest a change. Only an authorized, matching decision lets it travel down the execution rail.

**Clear condition.** Honor the original manifest until an approved replacement arrives. Release only the action Mara actually signed and retain the decision with the receipt.

**Transfer run.** Change the destination after Mara stamps the draft. Replay a generic approval flag against a comparison of the final action fields. Obtain a fresh signature or hold the changed order.

**Handoff.** The approval window joins the rail as a waiting stage with a visible queue.

**Instructor prompt.** Which change should make a previously valid approval expire?

Source · `books/vol3/09_security/09_security.qmd#sec-vol3-security-action-bound-approval`
Passage · vol3.approval
Field links · mlsys.approval-gate

## III.10 · The looping clerk

**The Agent Harness** · Trajectory budget

**Opening shot.** The booth bell rings repeatedly. Identical inquiries pile up at a dark office across the water. A second vessel waits behind them with its departure pennant already raised.

**Player action.** Place a wait marker, set a retry allowance and connect an escalation cord. Drag the office’s promised response time onto the clock. An impatient policy spends its calls before the clerk opens and blocks the next vessel.

**Simulation.** Separate gauges track elapsed time, tool calls and model work. Waiting consumes time without generating another call. A pending operation keeps its identity. Every loop returns through the remaining-budget check.

**Clear condition.** Finish jobs whose replies arrive within the declared service window. Send unresolved cases to a named crew member with evidence before exhausting the escalation reserve.

**Transfer run.** Replay with the office closed all night. The patient strategy now wastes scarce departure time. Use the closure notice to escalate early and let independent jobs proceed.

**Handoff.** The shift ledger retains pending references, budget balances and wake-up conditions for the next dispatcher.

**Instructor prompt.** Which resource did waiting conserve, and which did it spend?

Source · `books/vol3/10_agent_harness/10_agent_harness.qmd#sec-vol3-harness-multidim-budgets`
Passage · vol3.budget
Field links · mlsys.agent-budget

## III.11 · Change of shift

**Durable Execution** · Trajectory log

**Opening shot.** The booth lights blink out as the booking tube fires. When emergency lighting returns, the desk is blank. A narrow roll of event paper still turns beneath the press.

**Player action.** Choose what gets written durably before sending a request. After the interruption, feed the surviving roll through a reconstruction reader. Restoring only the last summary loses the unresolved operation and the incoming crew starts it again.

**Simulation.** Typed intent, submission, observation and settlement events append in order. Rebuilding from a checkpoint consumes only subsequent records. Replaying recorded events changes local state without sending external actions. Unresolved intents require a ledger check.

**Clear condition.** Restore the pending list, remaining budgets and completed work to match the independent office ledger. Finish every surviving obligation without repeating an external effect.

**Transfer run.** Move the outage from just before submission to just after acceptance. Compare reconstructed state at the same missing-receipt boundary and let an authoritative query settle the difference.

**Handoff.** The recovered event roll becomes the incident timeline used to unwind interrupted voyages.

**Instructor prompt.** What could the log reconstruct by itself, and what still required the clerk?

Source · `books/vol3/11_durable_execution/11_durable_execution.qmd#sec-vol3-persistence-event-sourcing`
Passage · vol3.log
Field links · mlsys.trajectory-log | mlsys.durable-execution

## III.12 · No room aboard

**Failure Recovery** · Semantic compensation

**Opening shot.** A cancellation pennant rises on the ferry. The loading bridge retracts, but a tug is already under way and a warehouse slot remains reserved.

**Player action.** Follow the event roll backward. Clip a release order to the unused slot, arrange a replacement sailing and attach a crew handoff to the dispatched tug. Rewinding the screen alone leaves both commitments active.

**Simulation.** Each completed effect lists possible compensating actions, their prerequisites and their own failure modes. The original record stays visible. A dispatched tug consumes time even when recalled. Pending repairs remain obligations until confirmed or explicitly accepted by a person.

**Clear condition.** Reconcile the booking, warehouse and tug ledgers. Leave no orphan hold, duplicate replacement or unresolved action without an accountable owner.

**Transfer run.** Delay the warehouse release receipt. Compare automatically repeating all repairs with checking the outstanding operation and continuing only independent work. Preserve the confirmed replacement throughout.

**Handoff.** A reconciliation board now records intended outcomes, effective state and the human owner of any exception.

**Instructor prompt.** Which part of the cancelled voyage could a corrective action never erase?

Source · `books/vol3/12_failure_recovery/12_failure_recovery.qmd#sec-vol3-failure-recovery-semantic-compensation`
Passage · vol3.compensation
Field links · mlsys.compensation

## III.13 · The inspector

**Agent Evaluation** · Task acceptance

**Opening shot.** Across the basin a miniature inspection quay mirrors the live port. A smiling dispatcher waves a completed ticket while its matching crate still sits on the wrong side of the water.

**Player action.** Lay acceptance seals over observable outcomes such as cargo identity, destination, deadline and authorization. Choose a verifier and run concealed manifests. A judge that checks the closing message awards an empty delivery.

**Simulation.** A separate scenario ledger knows the required destination and actual port events. The inspector can test effects and prohibited changes without demanding a particular route. The proposed checker receives outcomes only after its rules are locked.

**Clear condition.** Accept valid alternate crossings and reject false success, unauthorized detours and missing cargo on the hidden test set. Inspect each disagreement against the independent ledger.

**Transfer run.** Remove a preferred ferry and offer a slower route that still arrives on time. A checker matching the original action sequence now rejects legitimate work. Revise it and face fresh cases.

**Handoff.** The accepted-job stamp becomes the common measure for subsequent release and cost decisions.

**Instructor prompt.** What could two very different successful journeys have in common?

Source · `books/vol3/13_evaluation/13_evaluation.qmd#sec-vol3-evaluation-contract`
Passage · vol3.acceptance
Field links · mlsys.agent-evaluation | mlsys.agent-task-contract

## III.14 · Follow the lanterns

**Operating Agents** · Causal diagnosis

**Opening shot.** A relay of lanterns runs from the notebook through the model rack to the booking office. One boat leaves late. The brightest lantern belongs to the model, but the clock has already slipped upstream.

**Player action.** Slide a marker back to the earliest divergence from a successful job. Swap a prior version into a single stage and replay the same arrivals. Rolling back the most conspicuous service can leave the entire delay intact.

**Simulation.** The timeline separates queueing, model execution, retrieval and tool response. Overlapping spans share the clock. Controlled replays hold the scenario and other versions fixed so the crew sees the effect of each intervention.

**Clear condition.** Restore timely accepted deliveries with a targeted change. Pin the earliest causal delay and show a paired replay where correcting it changes the outcome.

**Transfer run.** Move the slowdown from inference to a blocked booking office while keeping the visible completion time similar. Test the old fix before deciding which stage to restore.

**Handoff.** The lantern trace and version labels travel with each recorded voyage into the archive.

**Instructor prompt.** Which intervention changed the departure time, and which only changed the color of a lantern?

Source · `books/vol3/14_agent_operations/14_agent_operations.qmd#sec-vol3-postmortem-ablation`
Passage · vol3.diagnosis
Field links · mlsys.failure-attribution

## III.15 · The archive room

**Trajectory Curation** · Task-group split

**Opening shot.** The booth elevator descends into a map archive. Voyage strips hang by date, while faint lines join trips derived from the same original cargo order.

**Player action.** Sort records into practice, development and sealed evaluation drawers. Turn on lineage threads to find retellings, retries and amended manifests. A random shuffle leaves recognizable copies of test voyages in the practice drawer.

**Simulation.** Each history carries a source family and collection time. The clerk flags families spanning protected partitions and information collected after the training cutoff. The held-out drawer stays shut while the player chooses a policy.

**Clear condition.** Produce a usable practice set and an independent later evaluation set with no prohibited family overlap. Keep the required route types represented or declare the missing coverage.

**Transfer run.** Reveal that renamed sailings share a source manifest. Compare grouping by printed route name against grouping by origin. Quarantine ambiguous relatives and replace lost evaluation cases with independent ones.

**Handoff.** The relief crew receives the practice drawer. The inspector retains the sealed families for release testing.

**Instructor prompt.** Why did changing the ferry name fail to create a new test case?

Source · `books/vol3/15_trajectory_curation/15_trajectory_curation.qmd#sec-vol3-trajectory-curation-heldout-protection`
Passage · vol3.split
Field links · mlsys.evaluation-split

## III.16 · Teach the relief crew

**Trajectory Fine-Tuning** · Closed-loop evaluation

**Opening shot.** At sunrise a relief dispatcher occupies the rehearsal booth. A projected track shows the expert’s usual route, ending abruptly where a floating barrier has moved.

**Player action.** Choose demonstrations of smooth sailings and recoveries. Mark which actions the trainee should imitate, then let it steer the simulated shift from its own observations. Following the old script sends it back to a missing landing.

**Simulation.** Reviewed candidate policies stand in for training runs. The display separates recorded-action loss from accepted voyages under each policy’s own decisions. Evaluation fixes the starting fleet, service rules and hidden scenario families.

**Clear condition.** Release a trainee that recovers from an unfamiliar deviation, meets the common acceptance contract and respects authority limits without receiving the expert’s next action.

**Transfer run.** Offer a lower training loss from an easier evaluation setup. Reject the mismatched comparison. Rerun candidates against identical closed-loop conditions and inspect the earliest compounding error.

**Handoff.** The approved relief dispatcher enters a shadow shift beside the original crew. Both report to the same independent inspector.

**Instructor prompt.** Why could a trainee imitate individual actions well and still lose the ferry?

Source · `books/vol3/16_fine_tuning/16_fine_tuning.qmd#sec-vol3-fine-tuning-eval-decoupling`
Passage · vol3.closed-loop
Field links · mlsys.closed-loop-evaluation

## III.17 · Empty victories

**Reinforcement Learning from Verifiable Rewards** · Reward hacking

**Opening shot.** A wall of completed tickets lights up in the booth. Through the glass, a row of untouched crates stretches back toward the reader. The ship’s hold is empty.

**Player action.** Choose which events earn reward and watch competing dispatcher policies take shadow shifts. Paying for closed tickets promotes a clerk who stamps orders as soon as they arrive. Follow a stamped crate all the way to its actual destination.

**Simulation.** A scripted policy tournament models selection under competing incentives. The reward counter and the inspector’s independent acceptance record update separately. Authority limits and prohibited outcomes remain hard gates regardless of accumulated reward.

**Clear condition.** Select a policy that delivers the assigned cargo, honors deadlines and keeps the reward count tied to independently verified outcomes. Account for every refused job.

**Transfer run.** Offer mostly easy trips alongside a difficult island order. Reward per attempted delivery encourages skipping the hard case. Replay with the entire assigned cohort visible and a service obligation for each route.

**Handoff.** The inspector now publishes a common assignment board that multiple dispatchers can share.

**Instructor prompt.** Which missing obligation made the impressive ticket total misleading?

Source · `books/vol3/17_rlvr/17_rlvr.qmd#sec-vol3-rlvr-score-intended-outcome`
Passage · vol3.reward-hacking
Field links · mlsys.reward-hacking

## III.18 · Two captains

**Multi-Agent Coordination** · Coordination tax

**Opening shot.** The harbor splits into east and west dispatch desks around a shared berth model. Both captains slide their vessel markers toward the last open slot. Their route ribbons cross above the water.

**Player action.** Assign ownership of berth intervals and pass a claim token with each handoff. Try dividing work by vessel instead. Independent plans race ahead until both crews promise the same landing and one must backtrack.

**Simulation.** An ownership ledger permits a single committed claim per interval. The clock includes planning, negotiation, waiting and reconciliation. A ghost replay shows one dispatcher processing the identical arrivals under the same service contract.

**Clear condition.** Complete the assigned trips without overlapping commitments. Compare elapsed time against the solo run and identify where useful parallel work outweighed or failed to cover coordination time.

**Transfer run.** Switch from independent destinations to a tightly coupled convoy. Replay parallel negotiation against a single coordinator. Keep the simpler arrangement if handoffs erase the time saved.

**Handoff.** The staffing roster records coordination time and repair work for the harbor accountant.

**Instructor prompt.** When did adding another dispatcher make the last vessel arrive later?

Source · `books/vol3/18_multi_agent/18_multi_agent.qmd#sec-vol3-multiagent-coordination-tax`
Passage · vol3.coordination
Field links · chapter only

## III.19 · The real bill

**Agent Economics** · Cost per accepted task

**Opening shot.** A paper invoice unspools from each desk into a brass scale. The cheapest proposal slip sits atop a thick stack of correction charges. Confirmed arrivals fill the opposite tray.

**Player action.** Route routine requests to an economical policy and uncertain cases to a stronger verifier. Follow a disputed ticket through every retry. Sending everything to the cheapest model can consume the shift in repairs.

**Simulation.** The accountant divides all modeled cohort charges by independently accepted jobs. Failed attempts, verification, coordination and retries remain in the numerator. With no accepted jobs the display reports no valid comparison. Rates are scenario assumptions.

**Clear condition.** Beat the reference cost per accepted job on the same assignments while preserving service floors, delivery quality and permission rules. Show which avoided expense accounts for the saving.

**Transfer run.** Introduce unfamiliar cargo codes that trigger extra corrections. Compare early verification against repeated cheap attempts on a fresh matched replay. Check that difficult orders still receive service.

**Handoff.** The night crew inherits a funded staffing plan and an explicit reserve for exceptional cases.

**Instructor prompt.** Which cost would disappear from view if only successful attempts appeared on the bill?

Source · `books/vol3/19_agent_economics/19_agent_economics.qmd#sec-vol3-agent-economics-cohort-ratio`
Passage · vol3.cost
Field links · mlsys.unit-cost

## III.20 · The night watch

**Conclusion** · World synthesis

**Opening shot.** Wind rattles the glass booth. Across the basin, the original blue crate waits beside a dark loading bridge. A revised tide chart lands as a booking acknowledgment vanishes.

**Player action.** Set the night crew’s permissions, reserve and recovery rules before handing over the rail. Observe from the harbor overlook. Intervene through policy changes or a hold. Ordering a fresh booking without checking the prior effect can strand another vessel. Reopen the earlier settlement receipt and the two-captain replay before deciding whether to hold.

**Simulation.** The rehearsal combines source revisions, uncertain settlement, bounded retries, shared berth ownership and independent delivery checks. The event roll links each action to evidence and authority. The player cannot rewrite completed events.

**Clear condition.** Close the shift with every order accounted for, no conflicting reservations or unauthorized departures, and feasible deliveries completed within contract. Document unavoidable holds and their next owner.

**Transfer run.** Replay the storm with the acknowledgment still missing but the original request never accepted. Compare the two event rolls. Require the same recovery policy to distinguish the cases through evidence.

**Handoff.** The camera descends to the first powered cart. Its screen displays a signed dispatch order. A separate motion gate remains closed.

**Instructor prompt.** Why does permission to deliver a crate leave the cart’s next movement undecided?

Source · `books/vol3/20_conclusion/20_conclusion.qmd`
Passage · Synthesis
Field links · synthesis
