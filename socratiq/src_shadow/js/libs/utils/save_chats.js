// Saves, opens and deletes chats in the tinyMLDB_chats store. A chat is stored as the
// HTML of #message-container, and that HTML is sanitized again when the chat is opened.

import DOMPurify from 'dompurify';
import { getTopics } from "../agents/key_terms_summary.js"; 
import { getDBInstance } from './indexDb.js';
import { alert } from './utils.js';
import { reinitializeButtonListeners } from '../../components/quiz/create_quiz_button_grp.js';
import { initializeAllMessageButtons } from '../../components/settings/copy_download.js'
import { reinitializeEditableInputs } from '../../components/markdown/streamdown_markdown.js';

async function openDB(dbName = "socratiqDB", storeName = "tinyMLDB_chats") {
  if (dbName === 'socratiqDB') return (await getDBInstance()).db;
  return new Promise((resolve, reject) => {
    const request = indexedDB.open(dbName);
    request.onerror = () => reject(request.error);
    request.onsuccess = () => resolve(request.result);
    request.onupgradeneeded = () => {
      if (!request.result.objectStoreNames.contains(storeName)) {
        request.result.createObjectStore(storeName, { keyPath: 'id' });
      }
    };
  });
}

async function firstTimeSaveHtmlContent(title, htmlContent, storeName = "tinyMLDB_chats") {
  const manager = await getDBInstance();
  return new Promise((resolve, reject) => {
    const transaction = manager.db.transaction(storeName, 'readwrite');
    const store = transaction.objectStore(storeName);
    let id;
    const version = crypto.randomUUID();
    transaction.oncomplete = () => resolve({ id, version });
    transaction.onabort = () => reject(transaction.error || new Error('Chat save aborted'));
    transaction.onerror = () => reject(transaction.error);
    // Choose the next numeric key inside the same write transaction. Counting
    // rows reuses IDs after deletion and put() would overwrite a surviving chat.
    const cursorRequest = store.openKeyCursor(null, 'prev');
    cursorRequest.onsuccess = () => {
      const cursor = cursorRequest.result;
      if (cursor && typeof cursor.key !== 'number') {
        cursor.continue();
        return;
      }
      id = cursor ? cursor.key + 1 : 1;
      if (!Number.isSafeInteger(id) || id <= 0) {
        transaction.abort();
        return;
      }
      store.add({ id, title, html_content: htmlContent, date: new Date().toISOString(), version });
    };
  });
}

function extractVisibleText(element) {
  let text = '';
  const walker = document.createTreeWalker(
    element,
    NodeFilter.SHOW_TEXT, 
    {
      acceptNode: function(node) {
        if (!node.parentNode.tagName.match(/SCRIPT|STYLE/i) && node.nodeValue.trim() !== '') {
          return NodeFilter.FILTER_ACCEPT;
        }
        return NodeFilter.FILTER_REJECT;
      }
    },
    false
  );

  let node;
  while (node = walker.nextNode()) {
    text += node.textContent + ' ';
  }
  return text.trim();
}

// Returns every row of a store. The socratiqDB database uses the shared connection.
export async function listAllRows(dbName, storeName) {
  const db = await openDB(dbName);
  const transaction = db.transaction([storeName], "readonly");
  const objectStore = transaction.objectStore(storeName);
  const request = objectStore.openCursor();
  const entries = [];

  return new Promise((resolve, reject) => {
    request.onsuccess = (event) => {
      const cursor = event.target.result;
      if (cursor) {
        entries.push(cursor.value);
        cursor.continue();
      } else {
        resolve(entries);
      }
    };

    request.onerror = (event) => {
      reject("Error in listing rows: " + event.target.errorCode);
    };
  });
}

// The chat in #message-container. Opening or starting a chat replaces this object,
// so a save that is still waiting cannot write one chat over another.
// version is the one this tab last read or wrote. requests counts calls of
// saveOpenChat, and waiting those still in their pause.
let openChat = newChat();

function newChat(id = null, version = null) {
  return { id, version, requests: 0, waiting: 0, saved: null, failed: false };
}

// Every save gives a chat a new version. Chats from earlier versions have only a date.
const versionOf = chat => chat.version ?? chat.last_updated ?? null;

// Deletions so far, and the one still running, so that a chat cannot be opened
// while it is being deleted.
let deletions = 0;
let deleting = Promise.resolve();

// Counts the chats that the reader has opened or started. A slow one gives up when
// the reader has chosen another.
let choices = 0;

function saveNow(shadowEle, chat) {
  // Copy the messages now, because the reader may open another chat meanwhile.
  const messages = shadowEle.querySelector("#message-container").cloneNode(true);
  if (chat.id === null && !messages.firstElementChild) return Promise.resolve();
  const previous = chat.saved;
  chat.saved = (async () => {
    // One save at a time, so a new chat is created once and then updated.
    await previous?.catch(() => {});
    try {
      Object.assign(chat, await saveMessages(messages, chat.id, { version: chat.version }), { failed: false });
    } catch (error) {
      chat.failed = true;
      throw error;
    }
    if (chat === openChat) saveRecentIDToLocal(chat.id);
  })();
  return chat.saved;
}

/** Save the open chat after a pause that lets its buttons and diagrams appear. */
export async function saveOpenChat(shadowEle) {
  const chat = openChat;
  chat.requests += 1;
  chat.waiting += 1;
  await new Promise(resolve => setTimeout(resolve, 2000));
  chat.waiting -= 1;
  // A reader who left this chat meanwhile already had it saved.
  await (chat === openChat ? saveNow(shadowEle, chat) : chat.saved);
}

// Saves the open chat, then runs work, which may read the database. Starts again if a
// new save began meanwhile, so the caller can replace the chat at once afterwards.
// Resolves with work's result, or with false, after telling the reader, if the chat
// could not be saved.
async function saveBeforeLeaving(shadowEle, work = () => true) {
  while (true) {
    const chat = openChat;
    const { requests } = chat;
    const save = chat.waiting || chat.failed ? saveNow(shadowEle, chat) : chat.saved;
    try {
      await save;
    } catch (error) {
      console.error("Could not save the chat:", error);
      alert(shadowEle, "The last messages could not be saved, so this chat stays open.", "error");
      return false;
    }
    const { saved } = chat;
    const result = await work();
    if (chat === openChat && chat.requests === requests && chat.saved === saved) return result;
  }
}

// CSS that would load a file from another site. url(#name) points into the chat itself.
const REMOTE_CSS = /(?:url|src|image|image-set|cross-fade)\(\s*(?!["']?#)|\\/i;
const CSS_ATTRIBUTES = ['style', 'fill', 'stroke', 'filter', 'mask', 'clip-path', 'cursor', 'marker-start', 'marker-mid', 'marker-end'];

// Returns the stored messages as a fragment. They keep their quiz forms, but nothing
// that loads remote resources or submits anywhere (a saved beacon or phishing form).
function safeMessages(html) {
  const messages = DOMPurify.sanitize(html, {
    RETURN_DOM_FRAGMENT: true,
    FORBID_TAGS: ['script', 'iframe', 'object', 'embed', 'style', 'img', 'image', 'feimage', 'link', 'meta', 'base', 'video', 'audio', 'source'],
    FORBID_ATTR: ['action', 'formaction', 'src', 'srcset', 'poster', 'background'],
  });
  for (const element of messages.querySelectorAll('*')) {
    for (const name of CSS_ATTRIBUTES) {
      if (REMOTE_CSS.test(element.getAttribute(name) ?? '')) element.removeAttribute(name);
    }
  }
  return messages;
}

/**
 * Close the open chat without saving it, if it is one the reader is deleting.
 * It also leaves the screen, or an answer or diagram that finishes late would
 * save it again. Both happen before any wait, so no other save can start.
 */
export async function forgetOpenChat(shadowEle, isDeleted = () => true) {
  const chat = openChat;
  if (!isDeleted(chat)) return;
  openChat = newChat();
  shadowEle?.querySelector("#message-container")?.replaceChildren();
  await chat.saved?.catch(() => {});
}

// Accepts a number, a numeric string, or an object with an id. Returns null unless the
// id is a positive whole number.
function validateAndConvertId(id) {
  if (id === null || id === undefined) {
    return null;
  }
  
  if (typeof id === 'object' && id !== null) {
    id = id.id;
  }
  
  const numId = typeof id === 'string' && id.trim() !== '' ? Number(id) : id;
  
  if (!Number.isSafeInteger(numId) || numId <= 0) {
    return null;
  }
  
  return numId;
}

// Saves the open chat, then replaces it with the stored one. If it cannot be saved it
// stays open, so that nothing is lost. Resolves with true, with false if the chat was
// not opened, or with null if the reader has chosen another one meanwhile.
export async function loadChat(shadowEle, id) {
  const choice = ++choices;
  try {
    const validId = validateAndConvertId(id);
    
    if (validId === null) {
      console.warn("Invalid chat ID:", id);
      return false;
    }

    const element = shadowEle.querySelector("#message-container");
    if (!element) {
      console.warn("Message container not found");
      return false;
    }

    const dbManager = await getDBInstance();
    if (!dbManager || !dbManager.db) {
      console.warn('Database not properly initialized');
      return false;
    }

    const data = await saveBeforeLeaving(shadowEle, async () => {
      let stored;
      let deletionsBefore;
      do {
        // Count first: another deletion can start while this one is awaited.
        deletionsBefore = deletions;
        await deleting;
        stored = await dbManager.getByKey('tinyMLDB_chats', validId);
      } while (deletions !== deletionsBefore);
      return stored;
    });
    if (choice !== choices) return null;
    if (data === false) return false;
    if (!data?.html_content) {
      console.warn(`No data found for chat ID: ${validId}`);
      return false;
    }

    const messages = safeMessages(data.html_content);
    openChat = newChat(validId, versionOf(data));
    element.replaceChildren(messages);
    saveRecentIDToLocal(validId);

    const { reinitializeQuizButtons } = await import('../../components/quiz/load_quiz.js');
    
    initializeAllMessageButtons(shadowEle);
    reinitializeEditableInputs(shadowEle);
    reinitializeButtonListeners(shadowEle);
    reinitializeQuizButtons(shadowEle);

    return true;
  } catch (error) {
    console.error("Error loading chat:", error);
    return false;
  }
}

// Close the open chat if it is being deleted, then run `remove` on the database.
function deleteChats(shadowEle, remove, isDeleted) {
  deletions += 1;
  const closed = forgetOpenChat(shadowEle, isDeleted);
  const previous = deleting;
  const work = (async () => {
    await Promise.all([closed, previous]);
    const dbManager = await getDBInstance();
    if (!dbManager) throw new Error('Database not initialized');
    await remove(dbManager);
  })();
  deleting = work.catch(() => {});
  return work;
}

export async function deleteChat(key, shadowEle) {
  try {
    await deleteChats(shadowEle, db => db.delete('tinyMLDB_chats', key), chat => chat.id === key);
    return true;
  } catch (error) {
    console.error(`Error deleting chat with key ${key}:`, error);
    return false;
  }
}

export async function clearAllRows(shadowEle) {
  try {
    await deleteChats(shadowEle, async db => {
      for (const chat of await db.getAll('tinyMLDB_chats')) await db.delete('tinyMLDB_chats', chat.id);
    });
    return true;
  } catch (error) {
    console.error('Error clearing rows:', error);
    throw error;
  }
}

// Opens the chat used last, or the newest saved one. Never rejects. Resolves to
// { id }, where id is null if no chat was opened.
export async function loadLastSavedRowIntoElement(shadowEle) {
  try {
    const recentId = retrieveRecentIDFromLocal();
    if (recentId !== null) {
      const opened = await loadChat(shadowEle, recentId);
      if (opened) return { id: recentId };
      if (opened === null) return { id: null };
    }

    const db = await openDB();
    const transaction = db.transaction(["tinyMLDB_chats"], "readonly");
    const objectStore = transaction.objectStore("tinyMLDB_chats");
    const request = objectStore.openCursor(null, "prev");

    const latest = await new Promise((resolve, reject) => {
      request.onsuccess = () => resolve(request.result?.value || null);
      request.onerror = () => reject(request.error);
    });
    if (latest && await loadChat(shadowEle, latest.id)) return { id: latest.id };
    return { id: null };
  } catch (error) {
    console.error("Error loading last saved row:", error);
    return { id: null };
  }
}

// Saves the messages as chat id, or as a new chat if id is null or that chat is gone.
// Returns the id that was used. topic is the title of a new chat.
export async function determineAndSaveChat(shadowEle, id, topic = null) {
  return (await saveMessages(shadowEle.querySelector("#message-container"), id, { topic })).id;
}

// The words a chat is listed under.
function chatTitle(element) {
  return getTopics(extractVisibleText(element)).slice(0, 5).join(", ").slice(0, 80) || "Untitled conversation";
}

// Returns { id, version }. With a version, a chat that another tab has changed since is
// left alone, and these messages are saved as a new chat.
async function saveMessages(element, id, { topic = null, version } = {}) {
  try {
    if (!element) {
      throw new Error("Element '#message-container' not found.");
    }

    const htmlContent = element.innerHTML;
    
    const dbManager = await getDBInstance();
    if (!dbManager || !dbManager.db) {
      throw new Error('Database not properly initialized');
    }
    
    if (typeof id === "undefined" || id === null) {
      return await firstTimeSaveHtmlContent(topic || chatTitle(element), htmlContent);
    }
    
    const actualId = validateAndConvertId(id);
    const result = await saveChatWithId(actualId, htmlContent, version);
    if (result.success) return { id: result.id, version: result.version };
    return await firstTimeSaveHtmlContent(topic || chatTitle(element), htmlContent);
  } catch (error) {
    console.error("Error in determineAndSaveChat:", error);
    throw error;
  }
}

// Updates a chat only if it still exists and, given a version, still has that version.
async function saveChatWithId(id, htmlContent, version) {
  if (id === null) return { success: false, id };
  const manager = await getDBInstance();
  return new Promise((resolve, reject) => {
    const transaction = manager.db.transaction('tinyMLDB_chats', 'readwrite');
    const store = transaction.objectStore('tinyMLDB_chats');
    const saved = { success: false, id, version: crypto.randomUUID() };
    transaction.oncomplete = () => resolve(saved);
    transaction.onabort = () => reject(transaction.error || new Error('Chat update aborted'));
    transaction.onerror = () => reject(transaction.error);
    const request = store.get(id);
    request.onsuccess = () => {
      if (!request.result) return;
      if (version !== undefined && versionOf(request.result) !== version) return;
      saved.success = true;
      store.put({ ...request.result, html_content: htmlContent,
        last_updated: new Date().toISOString(), version: saved.version });
    };
  });
}

// Remembers which chat to open next time, in localStorage under mostRecentID.
export function saveRecentIDToLocal(id) {
  if (id !== null && id !== undefined) {
    try { localStorage.setItem("mostRecentID", id.toString()); }
    catch (error) { console.warn('Could not save recent chat preference:', error); }
  }
}

// Returns null if no id is stored, it is not valid, or storage is blocked.
export function retrieveRecentIDFromLocal() {
  try { return validateAndConvertId(localStorage.getItem("mostRecentID")); }
  catch { return null; }
}

// Starts a new, unsaved chat once the open one is saved. If that fails, the open chat
// stays.
export async function clearMessageContainer(shadowEle) {
  const choice = ++choices;
  if (!await saveBeforeLeaving(shadowEle) || choice !== choices) return;
  openChat = newChat();
  shadowEle.querySelector("#message-container").replaceChildren();
}

export {listAllRows as listAllRows_search};
