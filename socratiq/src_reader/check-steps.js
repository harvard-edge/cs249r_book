// The steps of Check my understanding. The application, not the model, keeps count.
//
// A check is null, or {phase, current, log, asked}. phase is 'asking' (answers are
// graded), 'restate' (the answer was shown; the next message is a restatement), or
// 'done' (finished; offer Next question). current is the open or last question, log
// holds the finished ones, and asked lists recent questions so none is repeated.
import { HINT_LADDER_ATTEMPTS, normalizeCheckKey, normalizeVerdict } from '../src_shared/tutor-policy.mjs';

// Check steps change state only on a complete reply; a cut-off one is retried.
export const CHECK_STEP_MODES = new Set(['check', 'check-respond', 'check-restate', 'reveal']);
// Modes that start a new line of explanation and therefore end a check exchange.
// Simplify, Show an example, and Map to taxonomy are help during a check and keep it open.
export const CHECK_ENDING_MODES = new Set(['explain', 'more', 'reflect']);
const CHECK_HELP_MODES = new Set(['simplify', 'example', 'taxonomy']);
const HELP_LABELS = Object.freeze({ simplify: 'Simplify', example: 'an example', taxonomy: 'the taxonomy map' });
export const HINT_REQUEST = 'Give me a hint.';

export const triesUsed = check => (check?.current?.attempts || 0) > HINT_LADDER_ATTEMPTS;

/** The key of the open question if this mode asks for help with it, or null. */
export const keyToProtect = (check, mode) => (CHECK_HELP_MODES.has(mode) && check?.phase === 'asking' ? check.current?.key : null);

// Typed text never chooses a mode; the state of a check exchange does.
export function composerMode(check) {
  // With every try used (the answer was withheld), what the reader sends asks for the answer.
  if (check?.phase === 'asking' && triesUsed(check)) return 'reveal';
  if (check?.phase === 'asking') return 'check-respond';
  if (check?.phase === 'restate') return 'check-restate';
  return 'followup';
}

// The check state sent with a request.
export function checkPayload(check, mode, { hintRequest, confidence }) {
  if (!check && mode !== 'check') return undefined;
  const current = check?.current;
  const log = [...(check?.log || [])];
  if (mode === 'reflect' && current && !current.logged && current.attempts > 0) log.push(current);
  return {
    question: current?.question || '',
    key: current?.key || null,
    attempt: mode === 'check-respond' ? (current?.attempts || 0) + 1 : current?.attempts || 0,
    // A hint request is not an answer, so no confidence goes with it.
    confidence: mode === 'check-respond' && !hintRequest ? confidence : null,
    // Help prompts guard the question only while it is still open.
    open: check?.phase === 'asking',
    asked: check?.asked || [],
    log: log.map(({ question: asked, attempts, outcome, confidences, verdicts, restated, help, key }) => ({ question: asked, attempts, outcome, confidences, verdicts, restated, help, key })),
  };
}

function finishCurrentQuestion(check, outcome) {
  const current = check?.current;
  if (!current || current.logged) return;
  current.outcome = outcome;
  current.logged = true;
  check.log = [...check.log, current].slice(-6);
}

/**
 * Returns the check after a complete reply. `uncounted` is feedback that could not be
 * matched to the reader's words, and `answerWithheld` a last try without an answer.
 */
export function advanceCheck(check, mode, reply, notes, { hintRequest = false, uncounted = false, answerWithheld = false, confidence = null } = {}) {
  if (uncounted) {
    check.current.recheckUsed = true;
    return check;
  }
  if (mode === 'check') {
    if (check?.current && check.current.attempts > 0) finishCurrentQuestion(check, 'open');
    check = {
      phase: 'asking',
      log: check?.log || [],
      asked: [...(check?.asked || []), reply].filter(Boolean).slice(-4),
      current: { question: reply, key: normalizeCheckKey(notes), attempts: 0, confidences: [], verdicts: [], restated: false, help: [], outcome: 'open', logged: false },
    };
  } else if (mode === 'check-respond' && check?.current) {
    const current = check.current;
    current.attempts += 1;
    // A hint request leaves the reader's confidence choice for their real answer.
    current.confidences = [...current.confidences, hintRequest ? null : confidence].slice(-6);
    const verdict = ['asked for a hint', 'not confirmed'].includes(notes?.verdict) ? notes.verdict : normalizeVerdict(notes);
    // An unsuccessful last try shows the answer, unless there was no key and the model
    // gave none.
    const shown = verdict === 'revealed' || (current.attempts > HINT_LADDER_ATTEMPTS && !answerWithheld);
    current.verdicts = [...(current.verdicts || []), verdict === 'correct' ? 'correct' : shown ? 'revealed' : verdict].slice(-6);
    if (verdict === 'correct') {
      finishCurrentQuestion(check, 'correct');
      check.phase = 'done';
    } else if (shown) {
      finishCurrentQuestion(check, 'revealed');
      check.phase = 'restate';
    }
  } else if (mode === 'reveal' && check) {
    finishCurrentQuestion(check, 'revealed');
    check.phase = 'restate';
  } else if (mode === 'check-restate' && check) {
    if (check.current) {
      const how = normalizeVerdict(notes);
      check.current.restated = ['correct', 'partial', 'wrong'].includes(how) ? how : true;
    }
    check.phase = 'done';
  } else if (CHECK_HELP_MODES.has(mode) && check?.phase === 'asking' && check.current) {
    check.current.help = [...(check.current.help || []), HELP_LABELS[mode]].slice(-3);
  } else if (CHECK_ENDING_MODES.has(mode)) {
    return null;
  }
  return check;
}

export function busyMessage(mode, hintRequest) {
  if (mode === 'check') return 'Writing a question…';
  if (mode === 'check-respond') return hintRequest ? 'Getting a hint…' : 'Checking your answer…';
  if (mode === 'check-restate') return 'Checking your restatement…';
  if (mode === 'reveal') return 'Getting the answer…';
  if (mode === 'reflect') return 'Summarizing your check…';
  return 'Generating an explanation…';
}

// Step-specific status text, announced once, so a screen-reader user hears the result.
export function readyMessage(check, mode, verdict) {
  if (mode === 'check') return 'Question ready. Type your answer.';
  if (mode === 'check-respond') {
    if (check?.phase === 'done') return 'Feedback ready: correct.';
    const label = verdict === 'partial' ? ': partly right' : verdict === 'wrong' ? ': not yet' : verdict === 'not confirmed' ? ': not confirmed' : '';
    if (check?.phase === 'asking' && triesUsed(check)) return verdict === 'not confirmed' ? 'Not confirmed. Your tries are used.' : `Feedback ready${label}. Your tries are used.`;
    if (check?.phase === 'restate') return 'Answer shown. Restate it in your own words.';
    const tries = check?.current?.attempts || 0;
    const last = tries >= HINT_LADDER_ATTEMPTS ? ' Your next try shows the answer.' : '';
    if (verdict === 'not confirmed') return `Not confirmed: your answer did not clearly cover the key idea yet.${last}`;
    if (verdict === 'asked for a hint') return `Hint ${Math.min(tries, HINT_LADDER_ATTEMPTS)} of ${HINT_LADDER_ATTEMPTS} ready.${last}`;
    return `Feedback ready${label}. Hint ${Math.min(tries, HINT_LADDER_ATTEMPTS)} of ${HINT_LADDER_ATTEMPTS}.${last}`;
  }
  if (mode === 'reveal') return 'Answer shown. Restate it in your own words.';
  if (mode === 'check-restate') return 'Feedback on your restatement is ready.';
  if (mode === 'reflect') return 'Check summary ready.';
  if (check && CHECK_HELP_MODES.has(mode)) return 'Explanation ready. Answer the check question when you are ready.';
  return 'Explanation ready.';
}
