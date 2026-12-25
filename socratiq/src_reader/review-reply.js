// Decides what the reader sees of a finished reply. A hint must not give the answer
// away, and "correct" must rest on the reader's own words. Both rules are enforced
// here, not only in the prompt.
import {
  HELP_WITHHELD,
  HINT_LADDER_ATTEMPTS,
  isGraderCommand,
  modeHasNotes,
  NEUTRAL_HINT,
  normalizeCheckKey,
  normalizeVerdict,
  redactKeyTermLeaks,
  scrubKeyEchoes,
  splitTutorReply,
  UNCONFIRMED_FEEDBACK,
  verifyCorrectVerdict,
} from '../src_shared/tutor-policy.mjs';

/**
 * `sentCheck` is the check state that went with the request, `check` the current one,
 * and `protectedKey` the key of an open question that this mode helps with.
 *
 * Returns the text to show, `dueAnswer` (the key's answer, to show after the text), the
 * verdict and notes, and two flags: `uncounted` when the try does not count, and
 * `answerWithheld` when the last try ended without an answer.
 */
export function reviewReply(answer, { mode, question, hintRequest, check, sentCheck, protectedKey, passage }) {
  const reply = splitTutorReply(answer, { notesMode: modeHasNotes(mode) });
  if (mode === 'check') reply.visible = checkQuestion(reply, passage);
  if (protectedKey) reply.visible = guardHelp(reply.visible, protectedKey, { question: check?.current?.question, passage });

  const decision = mode === 'check-respond'
    ? reviewAttempt(reply, { question, hintRequest, check, sentCheck })
    : mode === 'check-restate' && isGraderCommand(question)
      ? { verdict: 'wrong', replacement: UNCONFIRMED_FEEDBACK.request }
      : { verdict: normalizeVerdict(reply.notes) };
  const { verdict, replacement = null, dueAnswer = '', uncounted = false, answerWithheld = false } = decision;

  // Feedback that confirms a correct answer or gives the full answer may use the key's terms.
  const mayUseKey = verdict === 'correct' || verdict === 'revealed' || mode !== 'check-respond';
  const text = replacement || (mayUseKey ? reply.visible : guardHint(reply.visible, sentCheck, { attempt: question, passage }));
  return {
    text: text.trim(),
    dueAnswer,
    verdict,
    notes: reply.notes || verdict ? { ...reply.notes, verdict } : reply.notes,
    uncounted,
    answerWithheld,
  };
}

// A key written out in another format (a table, YAML, "Answer: ...") never reaches the
// page; the question itself is kept. Words from the selected passage are already on the
// reader's screen: a question that quotes them gives nothing away.
function checkQuestion({ visible, notes }, passage) {
  const text = scrubKeyEchoes(visible, notes, { keepQuestions: true, keyTerms: true, question: passage }).text;
  // A reply sent as one object with a "question" field still has its question.
  return !text.trim() && typeof notes?.question === 'string' ? notes.question.trim() : text;
}

// Help during an open question (Simplify, an example, the taxonomy map) must not give
// its answer away either.
function guardHelp(text, key, { question, passage }) {
  // Words already on screen (the question and the selected passage) give nothing away.
  const known = `${question || ''} ${passage}`;
  const redacted = redactKeyTermLeaks(text, key, { question: known, nudge: false }).text;
  const scrubbed = scrubKeyEchoes(redacted, key, { question: known, glossary: true });
  const body = scrubbed.text.replace(HELP_WITHHELD, '').trim();
  // Whatever was left out, the reader is told so.
  return scrubbed.removed || redacted.includes(HELP_WITHHELD) ? `${body}${body ? '\n\n' : ''}${HELP_WITHHELD}` : scrubbed.text;
}

// The reader's own count decides when the answer is due, so the full answer on the last
// try is never redacted, whatever verdict the model writes.
function guardHint(text, sentCheck, { attempt, passage }) {
  if (!sentCheck?.key || sentCheck.attempt > HINT_LADDER_ATTEMPTS) return text;
  const { key, question } = sentCheck;
  const redacted = redactKeyTermLeaks(text, key, { question, attempt, attemptNumber: sentCheck.attempt }).text;
  // Naming a listed misconception is asked for, and the reader's own words are theirs.
  return scrubKeyEchoes(redacted, key, { question, attempt, passage, misconceptions: false }).text || NEUTRAL_HINT;
}

// Returns the verdict on a try. `replacement` is shown instead of the model's feedback.
function reviewAttempt(reply, { question, hintRequest, check, sentCheck }) {
  const verdict = normalizeVerdict(reply.notes);
  const lastTry = (sentCheck?.attempt || 0) > HINT_LADDER_ATTEMPTS;
  // A hint request gets a hint: it is never graded, and never turned into an early reveal.
  if (hintRequest && !lastTry) return { verdict: 'asked for a hint' };

  const keyAnswer = normalizeCheckKey(sentCheck?.key)?.answer;
  if (verdict !== 'correct') {
    if (!lastTry) return { verdict };
    // On the last try the answer is due. Word matching cannot tell a hint from a stated
    // answer, so the key's answer is always shown after the model's reply, which is left
    // as written. Showing it twice is harmless; hiding it is not. The status line and the
    // answer box ask for the restatement. A last-try hint request gets the answer too.
    if (keyAnswer) return { verdict, dueAnswer: keyAnswer };
    // Without a key, an answer the model did not mark as given is not claimed as shown:
    // the question stays open and Show the answer asks for it.
    return { verdict, answerWithheld: verdict !== 'revealed' };
  }

  // "Correct" stands only if the model's quotes of the reader's words are really in
  // the attempt and the attempt is not a request to the grader. Otherwise the
  // reader sees a neutral message, never praise for words they did not write.
  // A hint request on the last try cannot be correct.
  const { accepted, reason } = hintRequest
    ? { accepted: false, reason: 'evidence' }
    : verifyCorrectVerdict(question, reply.notes, { question: sentCheck?.question });
  if (accepted) return { verdict };
  if (lastTry && keyAnswer) {
    // The answer is due: show it from the key rather than unconfirmed praise.
    return {
      verdict: 'revealed',
      replacement: `That could not be confirmed as correct. Here is the answer:\n\n${keyAnswer}\n\nRestate the key step in your own words.`,
    };
  }
  if (!lastTry && check?.current && !check.current.recheckUsed) {
    // The model may have paraphrased the reader instead of quoting them (or an honest
    // answer looked like a request to the grader). The first time on a question, the
    // try is not counted.
    return {
      verdict,
      uncounted: true,
      replacement: reason === 'request'
        ? `${UNCONFIRMED_FEEDBACK.request} This try was not counted.`
        : 'I could not check that answer against your exact words, so this try was not counted. Please send it again in a sentence or two.',
    };
  }
  // "Correct" never stands once rejected. Without a key, Show the answer asks for it.
  return {
    verdict: 'not confirmed',
    answerWithheld: lastTry,
    replacement: lastTry ? 'That could not be confirmed as correct.' : UNCONFIRMED_FEEDBACK[reason],
  };
}
