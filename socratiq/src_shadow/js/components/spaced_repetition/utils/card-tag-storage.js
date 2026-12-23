// Reads and writes for the card_tags store, used by the IndexedDB handler.
// Compound IndexedDB keys keep numeric and string card IDs distinct and avoid
// delimiter collisions. Legacy string keys remain readable through the indexes.
export function cardTagKey(cardId, tag) {
  if ((typeof cardId !== 'string' && typeof cardId !== 'number') ||
      (typeof cardId === 'number' && !Number.isFinite(cardId)) || typeof tag !== 'string') {
    throw new TypeError('Card tags require a string or numeric card ID and a string tag');
  }
  return [typeof cardId, cardId, tag];
}

// Moves this card's matching records to compound keys and writes the given tags.
// With replaceAll, tags missing from the list are deleted. The work continues in
// request callbacks, so callers must wait for the transaction to complete.
function writeTags(store, cardId, tags, replaceAll, metadata = {}) {
  const distinctTags = [...new Set(tags)];
  for (const tag of distinctTags) cardTagKey(cardId, tag);
  const previous = new Map();
  // Touch only this card's records, inside the caller's transaction. An old key
  // that collided with another card is never deleted by its spelling.
  const request = store.index('card_id').openCursor(IDBKeyRange.only(cardId));
  request.addEventListener('success', () => {
    try {
      const cursor = request.result;
      if (cursor) {
        const record = cursor.value;
        if (replaceAll || distinctTags.includes(record.tag)) {
          previous.set(record.tag, { ...previous.get(record.tag), ...record });
          cursor.delete();
        }
        cursor.continue();
      } else {
        for (const tag of distinctTags) {
          store.put({ ...previous.get(tag), ...metadata,
            id: cardTagKey(cardId, tag), card_id: cardId, tag });
        }
      }
    } catch {
      store.transaction.abort();
    }
  });
  return request;
}

// Adds one tag and leaves the card's other tags alone.
export function putCardTag(store, cardId, tag, metadata = {}) {
  return writeTags(store, cardId, [tag], false, metadata);
}

// Makes the given list the card's complete set of tags.
export function replaceCardTags(store, cardId, tags) {
  return writeTags(store, cardId, tags, true);
}
