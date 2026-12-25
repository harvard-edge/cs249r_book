// Escapes text for the flashcard sidebar and other HTML built from strings.
// Deck names, tags and questions are plain text, including those from imported
// decks. The result is safe in element content and in quoted attributes.
export function escapeSidebarText(value) {
  return String(value ?? '').replace(/[&<>"']/g, character => ({
    '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;',
  })[character]);
}
