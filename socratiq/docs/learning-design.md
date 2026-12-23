# How SocratiQ supports a return to learning

A reader who missed a question about queuing yesterday should be able to find it today, try again, and eventually explain a different serving problem without help. The first two actions are observable in the browser. The last requires an independent assessment.

The studies below motivated design choices. None tested this implementation. Counts, point values, calendar boundaries and badge thresholds are product choices. A browser test can establish that the right button appears or that a score persists. It cannot establish an effect on learning.

## From reading to practice

| Design decision | Evidence and its limits |
| --- | --- |
| Save the reader's place automatically. Let the reader mark a section complete, inspect the checklist and choose a next section. | [Bandura and Schunk](https://libres.uncg.edu/ir/uncg/f/D_Schunk_Cultivating_1981.pdf) found benefits from nearby goals in children's arithmetic practice. A section is a manageable stopping point. Whether that helps adults reading a technical book remains open. Scrolling can mean searching, so it earns no credit. |
| Offer a self-check before revealing an explanation. Where there is no authored quiz, ask readers to reconstruct the main idea and give an example. | [Roediger and Karpicke](https://pubmed.ncbi.nlm.nih.gov/16507066/) found an advantage for prior free recall on delayed tests of prose, even when immediate performance favored restudy. A self-rating cannot tell us whether someone retrieved an idea accurately. |
| Offer a retry, the keyed explanation and a link back to a missed question. Keep the explanation accessible even if the reader declines to guess. | [Butler and Roediger](https://pubmed.ncbi.nlm.nih.gov/18491500/) found that corrective feedback reduced later recall of incorrect alternatives. A wrong-answer indicator alone supplies less information than a correction. The benefit depends on learners reading and understanding the explanation. |
| Invite another attempt on a later day. Keep flashcard scheduling separate from reader XP. | [Cepeda and colleagues](https://pubmed.ncbi.nlm.nih.gov/19076480/) found that the most effective study gap varied with the delay to the final test. A change of calendar date is easy to explain, but it can occur minutes after a miss. It makes no claim about optimal timing. |
| Let readers ask for a hint and reason through a passage. Keep AI judgments outside the reading score. | In a high school math experiment, [Bastani and colleagues](https://pubmed.ncbi.nlm.nih.gov/40560616/) found that students could perform better with AI help and worse when it was removed. Tutor safeguards mitigated the harm. The setting and tutor differ from SocratiQ. Test independent performance separately. |

For example, a learner might recognize “leave headroom” from the original choices. A stronger check asks the learner to explain why two services with the same average utilization can have different tail latency under bursty arrivals. [Butler's transfer experiments](https://pubmed.ncbi.nlm.nih.gov/20804289/) used new inference questions to distinguish application from remembering a previous response.

## What the rewards mean

[Hakulinen and colleagues](https://acris.aalto.fi/ws/portalfiles/portal/62500758/Hakulinen_4221_14385_1_PB.pdf) randomly varied badge visibility in a data structures course. The intervention changed how students worked. That finding supports examining behavior separately from learning. In an image annotation experiment, [Mekler and colleagues](https://www.sciencedirect.com/science/article/pii/S0747563215301229) observed more output without a corresponding improvement in intrinsic motivation.

SocratiQ therefore reports reading marks and attempts separately. A submitted multiple-choice answer earns first-attempt credit even after a mistake. On ungraded prompts, **Review later** records a reminder without awarding credit. On these prompts, only **I recalled it** records an attempt. The first attempt rule limits repeated clicking for points. It still rewards a guess, and a reader can mark a section without reading it. A successful later attempt can earn a one-time bonus, including when the learner self-assesses. The same opportunity follows a first-try success or an immediate correction, so waiting to fix an error offers no advantage. Badges carry no additional XP. The reader records chapter completion when it can see the entire section checklist. This lets learners reopen a section for review without losing the chapter badge.

| Badge family | What the design encourages | What the record cannot establish |
| --- | --- | --- |
| Chapter badges | Finish the tracked reading. A check mark records practice coverage and a star records a successful later recheck. Either can come first. | Reading marks are voluntary. A recheck can be self-assessed. Neither establishes mastery. |
| Collection shields | Find the remaining chapters in a part, volume or series. | A complete collection says nothing about exam readiness. |
| Welcome back and Debugged it | Resume after a gap or correct a missed graded item on a later day. | Why a learner paused or how they arrived at the answer. |
| Beyond the chapter | Practice in different volumes on the same site. | Transfer of learning between subjects. |
| First page and Curious | Take the first step in reading or practice. | Attention, effort or accuracy. |
| In practice and Deep practice | Attempt different questions instead of replaying one for credit. | Depth of reasoning. Even a large count can reflect guessing. |
| On a roll and Spaced out | Recognize consecutive activity and offer a separate goal for irregular schedules. | Spaced out tracks qualifying practice on distinct dates. The questions can cover entirely different topics. |
| Connections | Explore practice in different chapters. | A learner's ability to connect concepts across those chapters. |
| Second look and Comeback | Practice successfully on a later day, with a further milestone for rechecks on different dates. | Independent recall. A reader may remember a choice or have consulted the explanation. |

**Choosing the next task.** The volume overview favors an unresolved question over an optional recheck. A separate reading link lets the learner continue a chapter without first clearing a queue. The sidebar uses a dotted ring for work in progress because a saved activity record alone cannot tell how much of an unopened chapter remains.

**After a gap.** [Silverman and Barasch](https://doi.org/10.1093/jcr/ucac029) found that presenting a streak as intact versus broken influenced subsequent engagement. Their consumer studies address behavior, not academic outcomes. SocratiQ preserves personal bests and earned badges across gaps. Avoid shame messages and never lock content behind a streak. A reader revising only familiar material can study productively without earning XP.

**Social comparison.** [Hanus and Fox](https://doi.org/10.1016/j.compedu.2014.08.019) observed lower motivation over time in a course incorporating badges and a leaderboard. The comparison bundled features, so it cannot isolate the effect of rank. The friends board is voluntary, weekly and self-reported. A score code discloses an alias, book volume, week and points. Previewing an individual achievement provides another way to celebrate without sharing a ranking. Neither a card nor a code is a credential. Do not require public posting or use these records for grades.

## Design choices independent of learning claims

- **Guidance on demand.** A learner can revisit help without replaying an introduction after each release. A guide should identify the control, explain what happens and disclose any external request before an action. Validate this through keyboard and phone usability tests.
- **Local continuity.** Keep progress on the reader's device and offer explicit backup and restore. Readers can move their progress without opening an account. Clearing site data can erase progress. A backup can disclose study dates and topics, so keep it private. AI assistance has separate network requirements.
- **Separate volumes.** A reading mark belongs to one chapter in one volume. This prevents similarly titled sections from sharing completion credit. Local history cannot follow a learner across devices unless they transfer it.

## Proposed voluntary pilot

This is a study design. No pilot data have been collected. The production reader does not need a telemetry service to run this study.

1. **Freeze the comparison.** Ask an instructor to choose a chapter, create an independent pretest and novel application questions, and freeze a scoring rubric before recruitment. Prepare separate local study builds. Both offer identical reading marks, resume links, quizzes, corrections, guides and review links. Only the intervention shows XP, badges and streaks. Disable social sharing and rankings in both arms to limit spillover. This tests a reward bundle. Isolating individual features requires another comparison.
2. **Pre-register the decision.** Obtain appropriate institutional review and voluntary consent. Set the smallest worthwhile gain in rubric points, the largest tolerable increase in reported pressure, the sample size justification, the missing-data plan, exclusions and analysis before assignment. Record the version, assignment method and study materials. Keep participation separate from grades.
3. **Compare independent learning.** Randomize consenting learners within pretest bands. Offer an initial reading session, allow optional return visits, then administer the same unseen application test to each group after a week without the book, AI or feedback. This delay is a proposed study choice. Mask graders to assignment. Use a common scoring path and compare the assigned groups' delayed scores adjusted for pretest.
4. **Ask about behavior and costs.** Ask everyone, including learners who stopped, whether they voluntarily returned to practice, guessed for points, felt pressure after a gap, or found the next step unclear. Treat self-reports as self-reports. Compare response rates and missing outcomes by arm. Avoid collecting progress backups, browser histories, aliases, conversations, API keys or score codes. Store consent records separately from coded study responses and set a deletion date.
5. **Report disconfirming evidence.** Publish only approved aggregate results, including null findings, uncertainty intervals, prespecified tests and attrition sensitivity analyses. Retain restricted scoring receipts and a reproducible analysis manifest for independent verification. Recommend wider use of rewards only if the lower confidence bound clears the predeclared learning threshold and the upper bound on pressure stays below its limit. If uncertainty spans either threshold, report the result as inconclusive. If return visits rise without evidence of better transfer, report that the pilot did not establish a learning benefit.

A subsequent opt-in study could compare a private personal-best view with an invitation to a friends board. Compare randomized invitations, since learners who elect to compete may already have unusually strong motivation.
