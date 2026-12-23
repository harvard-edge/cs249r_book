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

export async function showSharedMessage() {
  const sharedContent = new URLSearchParams(window.location.search).get("shared_messages");
  if (!sharedContent) return;
  try {
    removeFromAddress('shared_messages');
    appendNewMessage(JSON.parse(decodeURIComponent(sharedContent)).markdown);
    await new Promise((resolve) => setTimeout(resolve, 500));
    scrollToBottom(session.root);
  } catch (error) {
    console.error("Error handling shared message:", error);
    alert(session.root, "Failed to load shared message", "error");
  }
}

function appendNewMessage(text) {
  const clone = get_message_element(session.root, "ai");

  const formattedContent = formatSharedContent(text);

  updateMarkdownPreview(formattedContent, clone);

  const ref_buttons_container = get_reference_buttons(session.root, clone, []);
  add_copy_paste_share_buttons(
    session.root,
    clone,
    ref_buttons_container,
    formattedContent
  );

  removeElementById(clone, "progress");
  assignUniqueIdsToElementAndChildren(clone);
  make_links_load_new_page(clone);
  scrollToBottom(session.root);
  replaceElementsWithErrorNotice("skeleton-loader", session.root);

  saveChatHistory();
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
