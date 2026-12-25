// What the parts of Study tools share while they are open. index.js fills it in at
// startup. Settings and preferences update level, blooms, and model through
// aiActionCompleted events (see actions.js).
import { saveOpenChat } from "./libs/utils/save_chats.js";

export const session = {
  root: null, // The shadow root that holds the interface.
  model: undefined,
  level: 'intermediate',
  blooms: false,
};

// message is the answer or quiz that is ready to be saved, if there is one. If the reader
// has left its chat, there is nothing to save: the chat that is open now did not change.
export async function saveChatHistory(message) {
  if (message && !message.isConnected) return;
  await saveOpenChat(session.root);
}
