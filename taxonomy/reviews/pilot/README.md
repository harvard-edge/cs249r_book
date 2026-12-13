# Independent tagging and retrieval pilot

Use the [study protocol](../human-review.md). These are blank forms. The pilot has no participants or outcomes yet.

## Coordinator

Freeze a public ZIP and calculate its SHA-256 digest. Enter that digest in every row as `candidate_sha256`. Record the version and source revision from its manifest separately. Give all participants the same candidate. Do not use the changing public site for a frozen trial. Save the rendered page or pin the commit, browser and build instructions used for navigation.

Before recruitment, record the planned reviewer roles, experience, prior involvement, item count, sampling frame, stopping rule, exceptions, and analysis plan. Choose items independently of the editors. Cover the five groups, include unfamiliar applications, and sample material that might fall outside the vocabulary. Record permissions and exact source locators in [items.csv](items.csv). Hash the UTF-8 passage as distributed, including whitespace. Keep permission records and identifying details separate. Exclude previously inspected material from the fresh trial and account for all excluded items.

Assign the same passage independently to at least two reviewers. Use random participant codes and record the assignment list and task-order seed separately. Retain the original responses. Share only the next section and the relevant blank forms with participants. Keep the adjudication sheet, candidate changes and proposed mappings out of the task packet.

## Instructions for participants

1. Read the passage. In [tags.csv](tags.csv), describe the decision or mechanism in your own words before opening the taxonomy. Record the first search you actually try.
2. Choose the subject that best explains the central decision. Use permanent identifiers. Choose one concept when possible. Add a second or third only if the item requires them. Choose the subject alone for a broad lesson. Never add a term solely because the passage mentions it.
3. Record `tagged`, `subject-only`, `missing`, `outside`, or `abandoned`. Describe any missing mechanism without inventing an ID. Give a reason and confidence of `low`, `medium`, or `high`. Leave unmeasured time blank.
4. For a retrieval task, use [navigation.csv](navigation.csv). Record what you tried, where you ended up, whether you needed help, and what prevented completion. If asked to recover a release, record the digest of the file you downloaded.
5. For an expert task, use [expert.csv](expert.csv). Identify the two endpoints and direction for a relationship. Read the condition. Supply a reason, locator, and a counterexample if one exists. Choose `retain`, `revise`, `remove`, or `insufficient-evidence`.

## Evaluation plan

Freeze the success criteria for each task before assigning it. The coordinator should have a domain reviewer specify acceptable answers independently of search rankings. The following are proposed criteria for a diagnostic pilot.

| Task | Successful unassisted outcome |
|---|---|
| Find and reuse a tag | The participant chooses an acceptable concept or subject and another reader opens the same entry from its ID. |
| Explain a relationship | The participant gets the direction right and identifies the assumption that makes the statement hold. |
| Recover the edition | The retrieved ZIP has the assigned digest. A matching display version alone is insufficient. |
| Identify a gap | The participant describes a distinct mechanism and explains why the nearest existing record fails. Independent adjudication determines whether the gap is supported. |

Report pre-adjudication counts for every outcome, including missing, assisted and abandoned tasks. For each reviewer pair, report subject agreement among jointly assigned subjects and its denominator. Report exact concept-set agreement and intersection size divided by union size when either set is nonempty. Report jointly empty sets separately. Show the full disagreement table for outside, missing and subject-only choices. Keep task success separate from agreement. For navigation, report unassisted completion over all assigned tasks, with assisted success, abandonment, and missing responses broken out. Report missing durations separately. Do not pool roles or task types without a prespecified rationale.

An independent adjudicator records decisions in [adjudication.csv](adjudication.csv) after initial responses are locked. A wrong permanent identifier, a contradictory relationship, or a failure to recover the assigned snapshot requires correction and a fresh retest before recommending release. Retain unresolved disagreements with reasons. This pilot can locate defects. It cannot by itself establish field-wide adoption or standards conformance.
