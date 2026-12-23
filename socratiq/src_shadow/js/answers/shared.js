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
// never saved with the chat, and an older answer cannot release a newer one.
export function lockMessage(message) {
  const lock = message.answering = {};
  return () => { if (message.answering === lock) message.answering = null; };
}
