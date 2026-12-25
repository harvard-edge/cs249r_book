// The turns of a conversation: their markup, the Copy button, and how much of the
// conversation goes with the next question.
const MAX_HISTORY_MESSAGES = 12;
const MAX_HISTORY_CHARACTERS = 12000;
const MAX_MESSAGE_CHARACTERS = 6000;

export function createTurn(role, text) {
  const turn = document.createElement('article');
  turn.className = `reader-turn reader-turn-${role}`;
  const label = document.createElement('p');
  label.className = 'reader-turn-label';
  label.textContent = role === 'user' ? 'You' : 'SocratiQ';
  const content = document.createElement(role === 'user' ? 'p' : 'div');
  content.className = role === 'user' ? 'reader-user-text' : 'reader-answer';
  content.textContent = text;
  turn.append(label, content);
  return turn;
}

/** Copies the answer as Markdown with its source. `status` announces the result. */
export function createCopyButton(markdown, source, status) {
  const title = String(source.section || source.title || 'Textbook passage');
  const url = safeSourceUrl(source.url);
  const quote = String(source.quote || '').split('\n').map(line => `> ${line}`).join('\n');
  const notes = `SocratiQ AI explanation — check against the source.\n\n${markdown}\n\nSource: ${title}${url ? ` — ${url}` : ''}\n\n${quote}`;
  const button = document.createElement('button');
  button.type = 'button';
  button.className = 'reader-copy';
  button.textContent = 'Copy answer';
  button.setAttribute('aria-label', 'Copy answer as Markdown');
  button.addEventListener('click', async () => {
    button.disabled = true;
    try {
      if (!navigator.clipboard?.writeText) throw new Error('Clipboard unavailable');
      await navigator.clipboard.writeText(notes);
      if (!button.isConnected) return;
      status.textContent = 'Answer copied as Markdown.';
    } catch {
      if (!button.isConnected) return;
      status.textContent = 'Could not copy the answer. Select the answer text and copy it manually.';
    } finally {
      button.disabled = false;
    }
  });
  return button;
}

export function safeSourceUrl(value) {
  try {
    const url = new URL(String(value || ''), window.location.href);
    return ['http:', 'https:'].includes(url.protocol) ? url.href : '';
  } catch {
    return '';
  }
}

// Keeps the newest messages that fit, and shortens the oldest of them if needed.
export function boundHistory(turns) {
  const bounded = [];
  let totalCharacters = 0;
  for (const turn of turns.slice(-MAX_HISTORY_MESSAGES).reverse()) {
    const content = String(turn.content || '').slice(0, MAX_MESSAGE_CHARACTERS);
    const remaining = MAX_HISTORY_CHARACTERS - totalCharacters;
    if (remaining <= 0) break;
    const keptContent = content.length > remaining ? content.slice(0, remaining) : content;
    bounded.push({ role: turn.role, content: keptContent });
    totalCharacters += keptContent.length;
  }
  return bounded.reverse();
}

export function getReadableError(error, captureFailure = false) {
  const rawMessage = String(error?.message || '');
  if (captureFailure && /large|length|too many|limit|maximum|exceed|shorter passage/i.test(rawMessage)) {
    return 'That passage is too long to explain at once. Select a shorter passage and try again.';
  }
  if (captureFailure) return 'That passage could not be captured. Select a shorter passage and try again.';
  return rawMessage && rawMessage.length < 180
    ? rawMessage
    : 'The explanation could not be completed. Check your connection and try again.';
}
