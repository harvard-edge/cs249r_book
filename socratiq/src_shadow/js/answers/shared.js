// Parts that several kinds of answer use.
import { updateMarkdownPreview } from "../components/markdown/streamdown_markdown.js";

export const loaderMarkdown = `::: loader
:::
`;

// Returns the text to copy or save for an answer that stopped early, with a note
// that says so. The note goes before %%%, where the follow-up questions start.
export function withIncompleteNote(answer, message) {
  const end = answer.includes("%%%") ? answer.indexOf("%%%") : answer.length;
  return `${answer.slice(0, end)}\n\n> ${message}\n\n---\n---\n---\n${answer.slice(end)}`;
}

// On screen the note is added after rendering, because Markdown that stops
// halfway, such as an open link or image, can swallow text that follows it.
export async function showIncompleteAnswer(answer, message, clone, userInput) {
  await updateMarkdownPreview(answer, clone, '', userInput);
  const note = document.createElement("blockquote");
  note.textContent = message;
  clone.querySelector(".streamdown-wrapper")?.append(note);
}

// One answer at a time writes to a message. The lock is a property, so it is
// not copied with the message, and an older answer cannot release a newer one.
// save_chats.js also reads it, to mark an answer that the reader does not wait for.
export function lockMessage(message) {
  const lock = message.answering = {};
  return () => { if (message.answering === lock) message.answering = null; };
}

// Marks a message that is still being filled in, for save_chats.js. Unlike the lock, it
// does not keep the reader from asking for the message again. Returns a function that
// removes the mark.
export function markPreparing(message) {
  const mark = message.preparing = {};
  return () => { if (message.preparing === mark) message.preparing = null; };
}
