# Reading assignments and signed receipts

The current workflow is [local reading reports](../README.md#reading-reports-for-class). Students download and submit an unsigned PDF themselves. No course service is required. The proposal below describes a possible future pilot with institutional verification.
The public reader, its illustrated badges and its local backups remain independent of course enrollment.

## What earns credit

Award low-stakes preparation credit for submitting a chapter-specific response by the deadline. Label reading marks as self-reported. An authenticated receipt can establish which course account submitted which work and when. It cannot establish attention, independent authorship or mastery. The existing Study tools PDF checksum is public and only checks consistency.

For example, assign Volume II, sections 5.4 through 5.6, before class. Ask students to explain when a tree could outperform a ring for AllReduce. Invite a question for discussion. Start class by changing the message size and asking students to reconsider their answer. This gives the work a purpose beyond collecting a file. [Research on classroom retrieval practice](https://pubmed.ncbi.nlm.nih.gov/33683913/) motivates the preparation check. It does not validate this particular workflow.

Suggested syllabus wording

> Open the reading from the course site. Review the assigned sections and answer the preparation question in your own words. You may submit partial work. Before class, select **Submit preparation** and check for **Received**. Download your receipt for your records. If the assignment asks for a file, upload the original PDF. Contact the teaching team if you cannot submit.

## Student and instructor journey

1. **Assign.** The instructor chooses a book, edition, chapter or selected sections, an instructor-approved prompt or equivalent variants, the due time and course time zone. Show the completion rule, extensions, allowed help, retry policy and whether an LMS upload is required. Freeze the book revision and section IDs when published. Preview in student view before assigning.
2. **Read.** An authenticated course launch adds a quiet **For class** checklist beside My progress. Show the deadline, remaining sections and a direct resume link. Use the catalog's volume and chapter IDs and the ledger's section IDs. Preexisting local marks can prefill the checklist. Students can confirm print or offline reading. A missing or changed section goes to the instructor for remapping without penalty.
3. **Prepare.** Keep everyday self-checks private. Offer a separate course prompt tied to the assigned concepts, with a clear distinction between practice and submitted work. Acknowledge an incomplete reading honestly. A blank response or **Review later** cannot satisfy the prompt. Record receipt of a response separately from any assessment of its quality. Give a retry with feedback for an objective check. Route free text to the teaching team under a short published rubric.
4. **Review and submit.** Show exactly which section declarations, response and optional question will leave the device. Require an explicit submit action. Return a durable confirmation and course-local receipt ID. Display submission time and status even while the PDF is being prepared. Never show **Submitted** for an offline draft.
5. **Collect.** Under **My course receipts**, list assignments by week with missing, partial, received or late status and separate grading status. Support re-download after browser data loss and an end-of-term export of the student's original signed files. Keep course identity, responses, receipt IDs and course URLs out of public badge sharing.
6. **Teach.** The instructor sees a roster for each assignment, with filters for missing, partial, late and pending review. Show questions grouped by section privately. Use de-identified examples in class with permission. Avoid a public class ranking. Preserve an accessible LMS response path for students using print, assistive technologies or unsupported browsers.

## Two submission modes

**Recommended course mode.** Launch through [LTI 1.3](https://www.imsglobal.org/spec/lti/v1p3/) when available. The institution authenticates the account. Resolve the course, role, learner and assignment from the validated launch and course configuration. Record the first qualifying submission at the course service in UTC and display it in the course time zone. The PDF is a personal receipt. An optional [Assignment and Grade Services](https://www.imsglobal.org/spec/lti-ags/v2p0/) integration returns credit after the grading rule is satisfied. A failed grade sync is retryable and does not erase work.

**File upload mode.** Students download a personalized, signed preparation report and upload it to the LMS. The LMS submission timestamp determines timeliness. PDF creation time alone never establishes submission. When issuing the PDF, label the time **Report issued** and leave LMS status pending. Match the authenticated uploader, course and assignment during bulk verification. Support a roster-bound institutional sign-in if LTI is unavailable. Without trusted identity and a signing service, use a clearly labeled self-report plus an LMS response. Never present an anonymous local export as verified.

## Receipt and trust boundary

- Create a separate course service. No signing credentials, roster data or grading rules that require trust belong in the static reader. The service authorizes each action and applies assignment rules to submitted evidence. It never signs arbitrary uploaded PDFs or accepts a browser-supplied score, identity, time or completion flag as authoritative.
- Store only the course-scoped account reference, assignment and prompt revision, book and section IDs, declared marks, submitted response, applicable deadline, receipt ID, attempt version and server acceptance time. Keep the identity mapping restricted to the course. Do not collect dwell time, scrolling, device history, chats, unrelated quizzes or the local backup.
- Commit the submission before generating the PDF. Deduplicate retries with a submission ID bound to the learner and assignment. Preserve each intentional revision, the first qualifying time and any original on-time version. Reopening a report never resets a deadline. If signing fails, queue another attempt and let staff see the accepted record.
- Generate a tagged, selectable-text PDF from that record. Show a course-local learner reference, assignment and edition, self-reported sections, the submitted response or an authorized reference to it, timestamps with zone, receipt ID and revision. Give longer responses an accessible continuation page. Provide equivalent HTML.
- Use an institution-approved PDF signing service with a managed, non-exportable signing key, a certificate trusted by the verifier and a trusted timestamp. Select a PAdES profile with the campus identity team. Retain the exact signed bytes. Test trust and timestamp display against [Adobe's signature validation guidance](https://helpx.adobe.com/acrobat/using/validating-digital-signatures.html).
- For uploaded originals, compare the file with the stored signed artifact and validate the signature, trusted issuer, timestamp, document revision and receipt status. Check roster ownership and assignment separately. A QR code or printed seal is only a locator. Require course authorization to view records. Return an actionable status for a mismatch, unknown issuer, superseded receipt or unavailable verification service. Never infer misconduct from a technical failure.
- Publish retention, access, deletion and appeals rules before enrollment. Let students export before the retention window closes. Explain when online verification will end. No contact with the course service during ordinary public reading.

## Pilot and release gates

Start with one ungraded assignment and a print-reader alternative. Review a sample of answers with the teaching team. Compare on-time submissions, response quality under the rubric, unresolved support requests and instructor grading time against a comparable existing reading. Ask students whether the prompt helped them prepare. Treat completion and learning as separate outcomes.

| Rehearsal | Required outcome |
|---|---|
| Mark every section without answering | Reading is self-reported. The course prompt remains incomplete. |
| Submit from a phone, keyboard or screen reader | The same requirements and confirmation are accessible without a PDF viewer. |
| Clear site data or switch devices after acceptance | Sign back in and download the same receipt. Unsent local drafts may be lost. |
| Submit near the deadline with an extension, changed device clock or delayed signature | Apply the configured authority's timestamp and individual deadline. Keep acceptance independent of rendering. |
| Retry during an outage or submit an intentional revision | No duplicate credit. Preserve earlier qualifying work and surface the current version. |
| Upload another student's file, another assignment, an edited PDF or a reprinted copy | Do not auto-credit. Show the mismatch privately and offer re-download or staff review. |
| Lose the signing service, roster link or gradebook connection | Keep accepted work, display pending status and reconcile without silent penalties. |
| Open the public book, share a badge or download a personal backup | No course identifiers, responses or receipt links appear. No course requests fire. |

Before enabling credit, the teaching team must approve the rubric and deadline authority. Campus IT must confirm identity integration, certificate trust, accessible alternatives, data retention and incident handling. Keep the course feature disabled until the rehearsals pass.
