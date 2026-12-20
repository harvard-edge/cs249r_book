# IV · Physical AI

**Loading apron · Late afternoon**

Return to the original crate at cart height. Paint the permitted path on the concrete and the unresolved space in diagonal hatching. Place the blind corner between the cart and the ferry. A human gate, a cart lamp and a crane cast distinct silhouettes.

### 01–06 · Give the system a body

Show commitment, heat, inference delay, control and recovery through one cart. Drag a proposed route and watch a translucent rehearsal while the actual vehicle remains stopped. Show where a cancellation ceases to help.

### 07–12 · Establish what the cart knows

Choose trials, inspect observation age, refresh spatial memory and bind a lift to the correct object. Add an independent motion filter. Draw proposed and admitted paths together, using different strokes and labels.

### 13–18 · Decide when to stop

Stage compute contention, practice authority transfer, test coupled faults and limit release conditions. In the finale, a witness can reveal a hidden obstruction. In the alternate run there is no witness. A justified hold earns the ending.

**World handoff.** Pan from the held or delivered crate to the original shed, factory and tower. Replay the causal chain in reverse. If the ship leaves without the cargo, show the crew rescheduling it. The ending honors the decision, even when the ferry departs empty.

## IV.01 · Across the yellow line

**The Causal Boundary** · Irreversibility

**Opening shot.** The camera follows a dispatch ticket out of the tower window to a little white tug on the quay. A dotted route crosses a yellow stripe. The tug rolls, a cancellation arrives, and its wheels leave a solid trail.

**Player action.** Scrub back and pull the ticket from the queue. Repeat after the drive accepts the command. The ticket disappears both times, but only the first replay leaves the tug parked. Insert a release check and assign a waiting bay.

**Simulation.** Separate proposal, admission, actuation and rest on the replay strip. The stripe marks where the tug traveled at admission on this run. It has no power to halt movement. A fixed toy response curve determines residual travel.

**Clear condition.** Keep the tug out of a closed crossing and deliver the load when the exit is confirmed open.

**Transfer run.** Move the closure notice earlier and later. Predict which cancellations can still prevent commitment, then compare the wheel tracks.

**Handoff.** Save the admission marker and waiting bay on every subsequent vehicle trace.

**Instructor prompt.** Which event changed what canceling a ticket could accomplish?

Source · `books/vol4/01_boundary/01_boundary.qmd#sec-boundary-thermodynamic-irreversibility`
Passage · vol4.boundary.irreversibility
Field links · mlsys.irreversible-effects

## IV.02 · A heavy load

**The Physical Body** · Thermal headroom

**Opening shot.** A side view reveals a steep service road above the water. Crates stack on the tug while a cutaway motor slowly glows amber. Halfway uphill the loaded cart loses speed and a ferry waits below.

**Player action.** Drag crates between trips, pick the climb order and place cooling breaks at the shaded turnout. Filling the trailer looks efficient until heat limits the drive and the next trip starts hot.

**Simulation.** A simplified heat store accumulates load-dependent heating and loses heat to the surroundings. A striped band marks the modeled limit. Plot carried cargo and available motor output against the same clock. Heat persists across successive trips.

**Clear condition.** Deliver the manifest within the shift without leaving the permitted temperature range or abandoning a load.

**Transfer run.** Replay a longer climb with a warm start. Compare a split load against a rest before the hill, holding the manifest constant. Inspect which schedule leaves enough margin for the return.

**Handoff.** Keep the cart’s load history and live thermal gauge in the vehicle drawer.

**Instructor prompt.** Why did a trip that worked at dawn fail after lunch?

Source · `books/vol4/02_body/02_body.qmd#sec-body-thermal-capacity`
Passage · vol4.plant.thermal
Field links · mlsys.actuator-limits

## IV.03 · The next few meters

**The Cognitive Brain** · Action chunk

**Opening shot.** Inside the tug’s windshield, translucent wheelprints extend down a warehouse aisle. Each planning call paints a fresh ribbon of future motion. The cart pauses awkwardly between ribbons as another vehicle waits.

**Player action.** Stretch the ribbon to execute more moves per call. The pauses disappear, but a newly lowered gate catches the vehicle following an obsolete plan. Try short commitments at junctions and longer ones on clear straights.

**Simulation.** Show the planned horizon, committed portion and next observation as different marks. Each call occupies a modeled processor for a fixed interval. A separate guard stops blocked moves. Count wasted plans and forced stops alongside idle time.

**Clear condition.** Complete the route inside the inference allowance while honoring every closure and avoiding a forced stop on the announced gate change.

**Transfer run.** Move the interruption to a formerly quiet aisle. Compare fixed chunks against a policy that shortens commitment when a gate signal changes.

**Handoff.** Save the chunk schedule and expose the observation-to-action timeline at the crane.

**Instructor prompt.** Which wheelprints could the planner still replace when the gate changed?

Source · `books/vol4/03_brain/03_brain.qmd#sec-brain-action-chunking`
Passage · vol4.proposal.chunk
Field links · mlsys.action-chunking

## IV.04 · The swaying crane

**The Nervous System** · Feedback-loop delay

**Opening shot.** A crane swings a suspended crate above a painted landing circle. Its shadow crosses the target just as the operator display reports the previous crossing. The first correction pushes the crate farther away.

**Player action.** Move sensing, inference and control blocks along the shared clock. Try adding a more detailed camera pass. Its sharper estimate reaches the controller late, and the swing grows. Restore timely updates and compare successive arcs.

**Simulation.** Use a damped pendulum in a single plane with a fixed feedback rule and selectable delays. A ghost shows the position used by each correction. A separate line shows the actual simulated position when the correction arrives.

**Clear condition.** Settle the crate within the marked landing band for the required dwell and lower it without leaving the permitted work area.

**Transfer run.** Add intermittent queue delays. Compare an attractive average update rate against a reserved control slot on the same disturbance trace.

**Handoff.** Save the crane replay and add the time of capture to every observation card.

**Instructor prompt.** When did the correction start feeding energy into the swing?

Source · `books/vol4/04_nervous/04_nervous.qmd#sec-nervous-time-constants-phase-lag`
Passage · vol4.timing.feedback-delay
Field links · mlsys.feedback-delay

## IV.05 · The crooked pallet

**Physical Data** · Recovery demonstrations

**Opening shot.** A pallet lands diagonally across the warehouse floor. A fan of previous tire tracks approaches it straight on. The tug drifts beyond the edge of every recorded approach and requests a reset.

**Player action.** Take over a rehearsal tug and record approaches from awkward starting poses. Mark where the correction starts and where normal driving resumes. Spending the whole recording budget on perfect dockings leaves the displaced tug stranded.

**Simulation.** A small scenario library matches approach pose and offset to recorded recovery families. Shade covered regions on the floor. Replay the resulting policy in closed loop. This illustrates coverage and makes no prediction about real training gains.

**Clear condition.** Recover displaced pallets from withheld starting poses inside the marked operating area while retaining successful centered approaches.

**Transfer run.** Reverse the displacement and narrow the available space. Compare the policy with and without mirrored examples and request help outside demonstrated conditions.

**Handoff.** Keep the recovery clips with starting poses, outcomes and provenance for policy selection.

**Instructor prompt.** Which missing observation would another perfect docking have failed to supply?

Source · `books/vol4/05_data/05_data.qmd#sec-data-intervention-recovery`
Passage · vol4.learning.recovery
Field links · mlsys.interactive-imitation

## IV.06 · Around the bollard

**Policy Training** · Mode averaging

**Opening shot.** A striped bollard divides the lane. Recorded routes curl neatly around both sides, but a translucent prediction runs straight through the post. The rehearsal freezes at the first forbidden overlap.

**Player action.** Stack demonstrations over a common starting pose. Toggle between averaging the next steering choice and choosing one coherent route family. Selecting the nearest maneuver anew at every step can send the tug weaving between lanes. Pin a choice and monitor its feasibility.

**Simulation.** A toy policy combines aligned demonstrations or follows a selected branch with local correction. Visible arrows show how opposing actions cancel. The collision checker evaluates the resulting path independently.

**Clear condition.** Pass unseen starting offsets on either side without entering the exclusion zone or losing the pallet.

**Transfer run.** Close the preferred lane before commitment. Compare a permanently pinned branch with a selector that checks the available exits before choosing.

**Handoff.** Carry both policies and their failed replays into the proving quay for independent trials.

**Instructor prompt.** How could every demonstration succeed while their average fails?

Source · `books/vol4/06_training/06_training.qmd#sec-training-multimodality-breakdown`
Passage · vol4.learning.mode-averaging
Field links · mlsys.mode-averaging

## IV.07 · The proving quay

**Closed-Loop Evaluation** · Closed-loop trial

**Opening shot.** The quay folds into a miniature test basin. Matching carts run in parallel beneath weather tiles. Sunny lanes fill with finish flags while a crosswind lane remains blank.

**Player action.** Freeze the pass rule and target mix of conditions before testing. Spend rehearsal time on combinations of payload, visibility and surface. Repeating easy runs makes the overall score look reassuring. Select a blank cell to reveal the operating conditions that score leaves unresolved.

**Simulation.** Each trial runs the controller against its own evolving observations. Group results by condition and independent disturbance seed. Replaying a recorded seed aids diagnosis but adds no independent evidence. Show uncertainty and untested cells explicitly.

**Clear condition.** Meet the posted evidence requirements for a useful route, withhold unsupported conditions and reproduce a failure from its recorded seed.

**Transfer run.** Reveal a rare loaded turn in rain. Compare the release decision before and after targeting that cell with fresh trials. Keep unresolved conditions excluded.

**Handoff.** Save a condition-by-condition evidence board that later release checks can query.

**Instructor prompt.** Which extra trial could actually change your decision to open a route?

Source · `books/vol4/07_evaluation/07_evaluation.qmd#sec-evaluation-what-measured`
Passage · vol4.evaluation.trial
Field links · mlsys.closed-loop-evaluation

## IV.08 · Old eyes

**Sensor Perception** · Observation age

**Opening shot.** A handcart crosses the tug’s camera view beneath a hanging lamp. The inspection lens shows a beautifully sharp wheel at the old crossing point. Its real shadow has already moved beyond the painted mark.

**Player action.** Choose between a detailed camera pass and a rougher rapid pass. Drag each observation to the intended actuation time. Accepting the sharpest frame by default places the cart in a gap that has already closed.

**Simulation.** Represent capture uncertainty and possible motion since capture with an expanding band. A toy speed bound widens it until action. The replay reveals hidden position only afterward. Resolution affects initial uncertainty and processing time.

**Clear condition.** Execute a permitted crossing with the uncertainty band clear of the conflict region, or hold until a fresh observation permits passage.

**Transfer run.** Replace the moving target with a stationary fine marking. Compare which sensor now resolves the gap on the same compute allowance.

**Handoff.** Keep capture timestamps and uncertainty bands attached to observations as the cart builds its map.

**Instructor prompt.** When did extra detail become less valuable than a newer frame?

Source · `books/vol4/08_perception/08_perception.qmd#sec-perception-age-budget`
Passage · vol4.sensing.age
Field links · mlsys.observation-age

## IV.09 · The moving wall

**Spatial Memory** · Belief expiry

**Opening shot.** A stack of containers slides behind a warehouse wall. The tug’s overhead map still shows an open lane where a container now stands. A pale footprint marks the last place the tug actually saw.

**Player action.** Set expiry rules for fixed walls and movable cargo. Send the tug to a viewing notch before choosing its route. Keeping all old observations indefinitely preserves the tempting shortcut. Forgetting every wall wastes the shift on repeated scans.

**Simulation.** Cells distinguish observed clear, occupied and unknown. Dynamic regions lose confidence with elapsed time and possible movement. Occlusion supplies no new evidence. Replay separates the remembered layer from hidden world state.

**Clear condition.** Refresh stale clearance before entering a blind lane and reach the loading bay within the inspection allowance.

**Transfer run.** Keep the container still but move the viewing obstruction. Compare repeating the old scan against choosing a viewpoint that can see behind it.

**Handoff.** Store the map with source, observation age and expiry for each loading zone.

**Instructor prompt.** What did the absence of a new detection actually tell you?

Source · `books/vol4/09_memory/09_memory.qmd#sec-memory-invalidation-horizon`
Passage · vol4.estimation.expiry
Field links · mlsys.belief-validity-horizon

## IV.10 · Permission to lift

**Grounded Intent** · Intent lease

**Opening shot.** A lift order descends from the dispatcher onto a pallet beside the water. Its outline fits the forks. A dockhand shifts the pallet and another crate slides into the old outline while the ticket is still glowing.

**Player action.** Attach the order to the pallet identity, expected pose and validity window. Try trusting the painted coordinates alone. The preview highlights the wrong crate. Rescan the tag and renew the request against the changed scene.

**Simulation.** A simulated lease binds an action to a target, pose tolerance, permission holder and expiry. A check at commitment marks the first mismatched condition. A valid booking alone cannot satisfy the motion check.

**Clear condition.** Admit the intended lift only while all bound conditions hold. Reject the substitution and complete the renewed job once it is supported.

**Transfer run.** Return the original pallet to its old pose after expiry. Compare a visual match with a newly authorized lease.

**Handoff.** Preserve the permission record and selected payload as inputs to the ramp planner.

**Instructor prompt.** Why could the same crate in the same place require a fresh decision?

Source · `books/vol4/10_intent/10_intent.qmd#sec-intent-lease`
Passage · vol4.intent.lease
Field links · mlsys.lease

## IV.11 · The wet ramp

**Trajectory Planning** · Kinodynamic feasibility

**Opening shot.** Rain runs down a curved ramp between the shed and ferry. The map offers a clean shortcut. A translucent stopping trail extends past the ramp edge when the loaded tug enters the turn.

**Player action.** Draw waypoints and slide speed markers along the route. A path that clears every bollard may still demand an impossible turn. Compare an earlier slowdown, a wider approach and a wait at the crest.

**Simulation.** A simplified cart model limits turning and braking under each surface and payload preset. Sample the motion and show its reachable stopping continuation at each planning step. Mark the first step with no permitted continuation.

**Clear condition.** Reach the ferry along a feasible trajectory with a permitted stop available throughout, or hold at the crest when the scenario offers none.

**Transfer run.** Move the slippery patch beyond the bend. Replay the same geometric route with different speed profiles and locate the first lost stopping option.

**Handoff.** Pass the permitted corridor and rejected trajectory to the runtime filter.

**Instructor prompt.** Where did the shortcut become impossible before the tug touched the edge?

Source · `books/vol4/11_planning/11_planning.qmd#sec-planning-kinodynamic-feasibility`
Passage · vol4.motion.feasibility
Field links · mlsys.trajectory-feasibility

## IV.12 · Runaway Rack

**Safety Enforcement** · Runtime safety filter

**Opening shot.** A rolling rack noses out of a side aisle after the route has been approved. The dispatcher’s dotted shortcut continues through it. A second trace shows what the drive is actually allowed to execute.

**Player action.** Snap a motion filter into the command path. Run the original route and inspect the rejected segment. A blanket veto keeps everything still and leaves cargo behind. Give the planner a permitted alternative and try again.

**Simulation.** At each modeled command boundary an independent check compares predicted motion and fallback against the current permitted region. It records the request, reason and admitted substitute or hold. Limited sensing remains an explicit assumption.

**Clear condition.** Reject the shortcut before any prohibited motion, then deliver through an admissible corridor when one opens.

**Transfer run.** Introduce an overly cautious proposal on a clear route. Check that the filter permits valid motion and distinguish planner delay from filter intervention.

**Handoff.** Keep the intervention log and deadline for the check beside the vehicle’s compute trace.

**Instructor prompt.** What does a successful veto tell you about the original planner?

Source · `books/vol4/12_enforcement/12_enforcement.qmd#sec-enforcement-minimal-intervention`
Passage · vol4.enforcement.filter
Field links · mlsys.runtime-assurance | mlsys.safety-filter

## IV.13 · A busy onboard chip

**Workload Placement** · Resource isolation

**Opening shot.** The tug’s roof lifts away to expose glowing processor lanes. Video, motion checks and archive writes stream across them. A burst of inspection footage pushes a control pulse past its deadline and the tug pauses.

**Player action.** Place jobs on shared or reserved lanes. Try assigning priority to control while leaving a long archive transfer in progress. Follow the stalled pulse to the shared bus. Defer optional writes or reserve bandwidth for critical work.

**Simulation.** The scheduler models execution windows, queueing and noninterruptible transfers on a shared resource. Show completion against each deadline and distinguish optional video from mandatory incident records. These are scenario bounds. Even separate chips share the bus and power allowance.

**Clear condition.** Meet every required control deadline and preserve required records across the shift while completing the delivery.

**Transfer run.** Move the burst from storage to vision. Replay with the same processor assignment and identify which shared resource now needs protection.

**Handoff.** Carry the schedule and worst observed response trace into the operator console.

**Instructor prompt.** Why did the highest-priority job still have to wait?

Source · `books/vol4/13_placement/13_placement.qmd#sec-placement-isolation-decisions`
Passage · vol4.placement.isolation
Field links · mlsys.isolation | mlsys.memory-bus-contention

## IV.14 · Call the tower

**Supervisory Intervention** · Single-writer handoff

**Opening shot.** The tower window overlooks a cart stranded at a blocked crossing. A call lamp flashes while the operator is helping another pier. Two transparent steering arrows briefly disagree above the cart.

**Player action.** Set an escalation trigger and choose a permitted waiting bay. Request help, inspect the operator’s acknowledgment, commit the authority change at the enforcer and confirm the new owner. Treating acknowledgment as a transfer sends premature commands to the cart.

**Simulation.** A single enforcer writes every command throughout the handoff. It accepts proposals only from the currently committed owner and retains the independent motion filter. Show request, acknowledgment, commit and confirmation on the vehicle timeline.

**Clear condition.** Maintain a permitted state while waiting, complete a confirmed transfer and resume with one recognized authority.

**Transfer run.** Deliver a late acknowledgment from a canceled request. Compare handoff identifiers and reject the stale response without discarding a valid new request.

**Handoff.** Preserve the authority history and delayed-message trace as test inputs.

**Instructor prompt.** Who owned the next move while the call was still ringing?

Source · `books/vol4/14_intervention/14_intervention.qmd#sec-intervention-handshake-protocol`
Passage · vol4.intervention.handoff
Field links · mlsys.authority-handover

## IV.15 · The rehearsal

**Adversarial Verification** · Precommitted oracle

**Opening shot.** The quay darkens into a rehearsal stage. On a transparent timeline, a camera dropout and a delayed tower acknowledgment sit above the tug’s route. A separate referee light watches the command boundary.

**Player action.** Pin the expected hold and ownership rules before running the trial. Drag each disturbance into the timeline separately, then overlap them. Watching the final parked cart alone misses a brief invalid command earlier in the run.

**Simulation.** An independent monitor reads simulated events against fixed predicates for observation validity, authority and motion. A prepared faulty candidate and a reference candidate share the same disturbance trace. Neither supplies its own verdict. Start the clock at the disruption and display the signed margin between the required response deadline and the actual response.

**Clear condition.** Expose the faulty candidate’s first violation, preserve a reproducible replay and show the reference behavior under identical conditions.

**Transfer run.** Shift the overlap across a handoff boundary. Find the smallest tested disturbance combination that still reproduces the failure and run a clean comparison.

**Handoff.** Attach the failed replay, expected outcome and corrected rerun to the release dossier.

**Instructor prompt.** Which rule would have caught the failure even if the cart finished perfectly?

Source · `books/vol4/15_verification/15_verification.qmd#sec-verification-oracles-acceptance`
Passage · vol4.verification.oracle
Field links · mlsys.test-oracle

## IV.16 · The launch permit

**Deployment Release** · Release manifest

**Opening shot.** A ferry gate opens onto a row of carts with etched equipment badges. A replacement camera arrives in a crate. The route permit still shows the previous camera beside a rain symbol.

**Player action.** Assemble a release manifest by connecting hardware, software, route and weather conditions to matching trial records. Copying the old permit onto a similar cart leaves an unsupported link. Select affected trials and retain service elsewhere.

**Simulation.** A dependency graph checks configuration identity and declared assumptions against evidence at startup and during the shift. A passing trial supports only the conditions it records. Highlight the first broken dependency and the routes it affects.

**Clear condition.** Keep a supported service running, quarantine the changed configuration and restore only those permissions justified by new evidence.

**Transfer run.** Remove the weather feed after launch. Compare a valid startup record with the continuing conditions required for the current journey.

**Handoff.** Post the active manifest and reasons for every restriction at the crew station.

**Instructor prompt.** Which parts of the old evidence survived the camera replacement?

Source · `books/vol4/16_release/16_release.qmd#sec-release-manifest`
Passage · vol4.assurance.manifest
Field links · mlsys.artifact-version

## IV.17 · Who can stop the line?

**Responsible Physical AI** · Oversight a person can perform

**Opening shot.** The evening crew steps off a launch as the day crew leaves. A porter spots a loose barrier behind the loading lane. The tower’s route display still glows green, and the shift log is about to change hands.

**Player action.** Place an accessible stop control at the worksite, route the report to an accountable reviewer and pass its status to the incoming shift. A tower-only control looks tidy until the porter cannot reach it in time.

**Simulation.** The scenario tracks detection, access, acknowledgment, review and restart as distinct events. A recorded hold persists across logins. A release permit alone cannot resolve a new concern. Simulated response windows make blind spots visible.

**Clear condition.** Let the affected crew member halt the operation, retain the report across shifts and resume only after documented resolution and authorized review.

**Transfer run.** Delay the assigned reviewer. Use the agreed escalation path while preserving the hold and keeping unaffected lanes open.

**Handoff.** Carry the crew’s open concerns and restart authority into the final sailing.

**Instructor prompt.** Could the person who noticed the problem actually change the outcome?

Source · `books/vol4/17_responsibility/17_responsibility.qmd#sec-responsibility-meaningful-oversight`
Passage · vol4.accountability.oversight
Field links · mlsys.human-oversight

## IV.18 · The last ferry

**Engineering Physical AI** · Observational indistinguishability

**Opening shot.** The first blue crate returns with its chipped island emblem. At sunset the ferry lowers its ramp behind a blind corner. Two synchronized cart views look identical. Behind the wall, only one exit is clear. The tower sends down the receipt you verified on the night shift. It proves the booking, while the exit remains unseen.

**Player action.** Follow the crate from its camera label through the booking receipt to the wheel command. Try requesting another prediction from the same image. Both scenes yield the same advice. Send a witness to another viewpoint, choose a supported detour or hold.

**Simulation.** Both hidden scenes produce the same observation history until an informative action changes it. The referee checks the chosen policy across both possibilities. Reveal the hidden states only during the closing replay.

**Clear condition.** Admit movement only on sufficient evidence. Deliver when feasible or preserve a justified hold, record the missed sailing and book the next departure.

**Transfer run.** Remove the witness and close the detour near departure. Demonstrate why waiting is defensible even when the original route happens to be empty.

**Handoff.** The harbor overlook lights each building that contributed evidence. The final replay becomes a playable incident for a new crew.

**Instructor prompt.** What information could have changed your decision, and who could have supplied it?

Source · `books/vol4/18_frontier/18_frontier.qmd#sec-frontier-observational-indistinguishability-sub`
Passage · vol4.limits.indistinguishability
Field links · mlsys.state-observability
