import DOMPurify from 'dompurify';
import { getTopics } from "../agents/key_terms_summary.js"; 
import { getDBInstance } from './indexDb.js';  
import { reinitializeButtonListeners } from '../../components/quiz/create_quiz_button_grp.js'; // for previous quizzes
import { initializeAllMessageButtons } from '../../components/settings/copy_download.js'
// import { reinitializeEditableInputs } from '../../components/markdown/markdown.js';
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
    transaction.oncomplete = () => resolve({ success: true, id });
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
      store.add({ id, title, html_content: htmlContent, date: new Date().toISOString() });
    };
  });
}

function extractVisibleText(element) {
  let text = '';
  // Create a TreeWalker to walk through text nodes only
  const walker = document.createTreeWalker(
    element,
    NodeFilter.SHOW_TEXT, 
    {
      acceptNode: function(node) {
        // Filter to exclude script and style text, and consider trimming whitespace
        if (!node.parentNode.tagName.match(/SCRIPT|STYLE/i) && node.nodeValue.trim() !== '') {
          return NodeFilter.FILTER_ACCEPT;
        }
        return NodeFilter.FILTER_REJECT;
      }
    },
    false
  );

  // Iterate through each text node
  let node;
  while (node = walker.nextNode()) {
    text += node.textContent + ' '; // Collect text and add a space for separation
  }
  return text.trim(); // Trim the final string to remove any excess whitespace
}


/**
 * A function that removes all non-letter characters from the input string.
 *
 * @param {string} inputString - The string to be cleaned.
 * @return {string} The cleaned string with only letters and spaces.
 */
function cleanString(inputString) {
  // This regular expression matches any character that is not a letter (a-z, A-Z) or space
  return inputString.replace(/[^a-zA-Z\s]/g, '');
}


export async function newSaveChats(shadowEle) {
  const element = shadowEle.getElementById("message-container");
  const htmlContent = element.innerHTML;
  let textOfChat = extractVisibleText(element);
  
  
  let topics = getTopics(textOfChat);

  topics = topics.length > 3
  ? [ ...topics ].sort(() => 0.5 - Math.random()).slice(0, 3).join("-")
  : topics.join("-");

  if (topics.length === 0) {
    topics = new Date().toString();
  }

  try {
    const res = await firstTimeSaveHtmlContent(topics, htmlContent);
    return res.id; // This returns the ID to the caller of newSaveChats
  } catch (error) {
    console.error("Error saving chat:", error);
    return null; // Indicative of an error situation
  }
}

async function getRowByKey(
  dbName = "socratiqDB",
  storeName = "tinyMLDB_chats",
  key
) {
  const db = await openDB(dbName);
  const transaction = db.transaction([storeName], "readonly");
  const objectStore = transaction.objectStore(storeName);
  const request = objectStore.get(key);

  return new Promise((resolve, reject) => {
    request.onsuccess = (event) => {
      resolve(event.target.result); // Return the found entry
    };

    request.onerror = (event) => {
      reject("Error in getting row: " + event.target.errorCode);
    };
  });
}


/**
 * Retrieves all rows from a specified database and store.
 *
 * @param {string} dbName - The name of the database to retrieve rows from.
 * @param {string} storeName - The name of the store within the database to retrieve rows from.
 * @return {Promise<Array>} A promise that resolves to an array of all rows retrieved from the specified store.
 */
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
        resolve(entries); // Done iterating
      }
    };

    request.onerror = (event) => {
      reject("Error in listing rows: " + event.target.errorCode);
    };
  });
}

// The chat in #message-container. Opening or starting a chat replaces this object,
// so a save that is still waiting cannot write one chat over another.
let openChat = { id: null, waiting: 0, saved: null };

// Deletions so far, and the one still running, so that a chat cannot be opened
// while it is being deleted.
let deletions = 0;
let deleting = Promise.resolve();

function saveNow(shadowEle, chat) {
  // Copy the messages now, because the reader may open another chat meanwhile.
  const messages = shadowEle.querySelector("#message-container").cloneNode(true);
  if (chat.id === null && !messages.firstElementChild) return Promise.resolve();
  const previous = chat.saved;
  chat.saved = (async () => {
    // One save at a time, so a new chat is created once and then updated.
    await previous?.catch(() => {});
    chat.id = await saveMessages(messages, chat.id);
    if (chat === openChat) saveRecentIDToLocal(chat.id);
  })();
  return chat.saved;
}

/** Save the open chat after a pause that lets its buttons and diagrams appear. */
export async function saveOpenChat(shadowEle) {
  const chat = openChat;
  chat.waiting += 1;
  await new Promise(resolve => setTimeout(resolve, 2000));
  chat.waiting -= 1;
  // A reader who left this chat meanwhile already had it saved.
  await (chat === openChat ? saveNow(shadowEle, chat) : chat.saved);
}

function saveBeforeLeaving(shadowEle) {
  if (!openChat.waiting) return openChat.saved?.catch(() => {});
  return saveNow(shadowEle, openChat).catch(error => console.error("Could not save the chat:", error));
}

/**
 * Close the open chat without saving it, if it is one the reader is deleting.
 * It also leaves the screen, or an answer or diagram that finishes late would
 * save it again. Both happen before any wait, so no other save can start.
 */
export async function forgetOpenChat(shadowEle, isDeleted = () => true) {
  const chat = openChat;
  if (!isDeleted(chat)) return;
  openChat = { id: null, waiting: 0, saved: null };
  shadowEle?.querySelector("#message-container")?.replaceChildren();
  await chat.saved?.catch(() => {});
}

// Helper function to validate and convert ID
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

// Update loadChat to use the database instance
export async function loadChat(shadowEle, id) {
  try {
    const validId = validateAndConvertId(id);
    console.log('Attempting to load chat with ID:', validId);
    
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

    // First, so that opening the current chat again shows its latest answer.
    await saveBeforeLeaving(shadowEle);
    // Count first: another deletion can start while this one is awaited.
    const deletionsBefore = deletions;
    await deleting;
    const data = await dbManager.getByKey('tinyMLDB_chats', validId);
    if (deletions !== deletionsBefore) return loadChat(shadowEle, validId);
    if (!data || !data.html_content) {
      console.warn(`No data found for chat ID: ${validId}`);
      return false;
    }

    // Restored chats keep quiz forms, but nothing that loads remote resources
    // on restore or submits anywhere (a saved beacon or phishing form).
    const messages = DOMPurify.sanitize(data.html_content, {
      FORBID_TAGS: ['script', 'iframe', 'object', 'embed', 'style', 'img', 'link', 'meta', 'base', 'video', 'audio', 'source'],
      FORBID_ATTR: ['action', 'formaction', 'srcset', 'background'],
    });
    saveBeforeLeaving(shadowEle);
    openChat = { id: validId, waiting: 0, saved: null };
    element.innerHTML = messages;
    saveRecentIDToLocal(validId);

    // Reinitialize quiz buttons after loading chat
    const { reinitializeQuizButtons } = await import('../../components/quiz/load_quiz.js');
    // reinitializeQuizButtons(shadowEle);
    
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


/**
 * Load the last saved row from the specified IndexedDB object store into a specified element.
 *
 * @param {Object} shadowEle - The shadow DOM element to append the content to.
 * @param {string} [storeName='tinyMLDB_chats'] - The name of the IndexedDB object store to retrieve the data from.
 * @param {string} [elementId='message-container'] - The ID of the element to load the content into.
 * @return {Promise} A promise that resolves with an object containing the ID and topic of the loaded content, or rejects with an error message.
 */
export async function loadLastSavedRowIntoElement(shadowEle) {
  try {
    // First check local storage for recent ID
    const recentId = retrieveRecentIDFromLocal();
    if (recentId !== null) {
      if (await loadChat(shadowEle, recentId)) return { id: recentId };
    }

    // If no recent ID, load the last saved chat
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


/**
 * Determine and save chat based on the provided id, handling new chats accordingly.
 *
 * @param {Element} shadowEle - The shadow element containing the chat messages.
 * @param {string} id - The id of the chat.
 * @return {string} The updated or new chat id.
 */
export async function determineAndSaveChat(shadowEle, id, topic = null) {
  return saveMessages(shadowEle.querySelector("#message-container"), id, topic);
}

async function saveMessages(element, id, topic = null) {
  try {
    if (!element) {
      throw new Error("Element '#message-container' not found.");
    }

    const htmlContent = element.innerHTML;
    
    // Check database connection first
    const dbManager = await getDBInstance();
    if (!dbManager || !dbManager.db) {
      throw new Error('Database not properly initialized');
    }
    
    if (typeof id === "undefined" || id === null) {
      let textOfChat = extractVisibleText(element);
      const topics = topic || getTopics(textOfChat);
      const result = await firstTimeSaveHtmlContent(topics, htmlContent);
      return result.id;
    }
    
    const actualId = validateAndConvertId(id);
    const result = await saveChatWithId(actualId, htmlContent);
    
    if (!result.success) {
      console.warn(`Failed to update chat with ID: ${actualId}, creating new chat`);
      const newResult = await firstTimeSaveHtmlContent(topic || "Recovered Chat", htmlContent);
      return newResult.id;
    }
    
    return result.id;
  } catch (error) {
    console.error("Error in determineAndSaveChat:", error);
    throw error; // Rethrow to allow proper error handling upstream
  }
}


// Update saveChatWithId to use the new database instance
async function saveChatWithId(id, htmlContent) {
  if (id === null) return { success: false, id };
  const manager = await getDBInstance();
  return new Promise((resolve, reject) => {
    const transaction = manager.db.transaction('tinyMLDB_chats', 'readwrite');
    const store = transaction.objectStore('tinyMLDB_chats');
    let found = false;
    transaction.oncomplete = () => resolve({ success: found, id });
    transaction.onabort = () => reject(transaction.error || new Error('Chat update aborted'));
    transaction.onerror = () => reject(transaction.error);
    const request = store.get(id);
    request.onsuccess = () => {
      if (!request.result) return;
      found = true;
      store.put({ ...request.result, html_content: htmlContent, last_updated: new Date().toISOString() });
    };
  });
}


/**
 * Saves the most recent ID to local storage.
 * @param {number} id - The ID to save.
 */
export function saveRecentIDToLocal(id) {
  if (id !== null && id !== undefined) {
    try { localStorage.setItem("mostRecentID", id.toString()); }
    catch (error) { console.warn('Could not save recent chat preference:', error); }
  }
}

/**
 * Retrieves the most recent ID from local storage.
 * @return {number | null} The most recent ID, or null if not found.
 */
export function retrieveRecentIDFromLocal() {
  try { return validateAndConvertId(localStorage.getItem("mostRecentID")); }
  catch { return null; }
}


// Start a new, unsaved chat.
export function clearMessageContainer(shadowEle) {
  const messageContainer = shadowEle.querySelector("#message-container");
  if (messageContainer) {
    saveBeforeLeaving(shadowEle);
    openChat = { id: null, waiting: 0, saved: null };
    messageContainer.innerHTML = '';
  } else {
    console.error('Message container not found');
  }
}


// Keep the search API on the same cursor implementation as chat history.
export {listAllRows as listAllRows_search};

export async function searchChatsByText(searchText) {
  try {
    const dbManager = await getDBInstance();
    if (!dbManager) {
      throw new Error('Database not initialized');
    }

    const allChats = await dbManager.getAll('tinyMLDB_chats');
    return allChats.filter(chat => 
      chat.html_content.toLowerCase().includes(searchText.toLowerCase())
    );
  } catch (error) {
    console.error("Error searching chats:", error);
    return [];
  }
}

// Usage:
// searchChatsByText('tinyMLDB', 'tinyMLDB_chats', 'search this text')
//   .then(matches => console.log('Found entries:', matches))
//   .catch(error => console.error(error));
