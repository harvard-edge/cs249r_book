// Shows a message that someone shared. The link carries it in the address.
import { updateMarkdownPreview } from "../components/markdown/streamdown_markdown.js";
import { removeFromAddress } from "../components/tooltip/followed-link.js";
import { get_message_element, get_reference_buttons } from "../libs/messaging/messages.js";
import { replaceElementsWithErrorNotice } from "../libs/utils/cleanup.js";
import {
  add_copy_paste_share_buttons,
  alert,
  assignUniqueIdsToElementAndChildren,
  make_links_load_new_page,
  scrollToBottom,
} from "../libs/utils/utils.js";
import { saveChatHistory, session } from "../session.js";
import { removeElementById } from "../components/progress/progress.js";

const MAX_SHARED_MESSAGE_LENGTH = 32768;

function parseSharedPayload(rawParam) {
  if (typeof rawParam !== "string" || !rawParam || rawParam.length > MAX_SHARED_MESSAGE_LENGTH) {
    throw new Error("Shared message payload is missing or exceeds size limit.");
  }
  let parsed = null;
  try {
    parsed = JSON.parse(rawParam);
  } catch {
    // Support older double-encoded links produced before URLSearchParams fix.
    parsed = JSON.parse(decodeURIComponent(rawParam));
  }
  if (!parsed || typeof parsed !== "object" || typeof parsed.markdown !== "string") {
    throw new Error("Invalid shared message format.");
  }
  return parsed.markdown.slice(0, MAX_SHARED_MESSAGE_LENGTH);
}

export async function showSharedMessage() {
  const sharedContent = new URLSearchParams(window.location.search).get("shared_messages");
  if (!sharedContent) return;
  try {
    removeFromAddress('shared_messages');
    const markdown = parseSharedPayload(sharedContent);
    await appendNewMessage(markdown);
    scrollToBottom(session.root);
  } catch (error) {
    console.error("Error handling shared message:", error);
    alert(session.root, "Failed to load shared message", "error");
  }
}

async function appendNewMessage(text) {
  const clone = get_message_element(session.root, "ai");
  clone.setAttribute("data-type", "shared");
  clone.querySelector(".difficulty-dropdown")?.remove();

  const formattedContent = formatSharedContent(text);

  await updateMarkdownPreview(formattedContent, clone, '', '', { parseIncomplete: false });

  const ref_buttons_container = get_reference_buttons(session.root, clone, []);
  add_copy_paste_share_buttons(
    session.root,
    clone,
    ref_buttons_container,
    formattedContent
  );

  await removeElementById(clone, "progress");
  assignUniqueIdsToElementAndChildren(clone);
  make_links_load_new_page(clone);
  scrollToBottom(session.root);
  replaceElementsWithErrorNotice("skeleton-loader", clone);
  // Shared URL messages are displayed for inspection only and do not overwrite
  // the recipient's saved IndexedDB chat without explicit conversation activity.
}

function formatSharedContent(text) {
  // Older shared messages can contain this leaked style sheet as text.
  const cleanedText = text.replace(
    /ul,\s*ol\s*{\s*list-style-position:\s*outside\s*!important;\s*}\s*ul\s*{\s*list-style-type:\s*disc;\s*}\s*p\s*{\s*margin-bottom:\s*1\.5em;\s*}/g,
    ""
  );

  const currentDate = new Date().toLocaleDateString("en-US", {
    year: "numeric",
    month: "long",
    day: "numeric",
    hour: "2-digit",
    minute: "2-digit",
  });

  return `
::: info Shared Content
*Shared on ${currentDate}*
:::

${cleanedText}

---
`;
}
