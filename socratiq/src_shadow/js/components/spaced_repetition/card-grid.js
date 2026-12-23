import { ink } from "ink-mde";
import { showPopover } from "../../libs/utils/utils.js";
import { escapeSidebarText } from "./utils/sidebar-text.js";
import { SpacedRepetitionDragHandler } from "./handlers/drag-handler.js";

const icon = path => `<svg class="w-4 h-4 flex-none" fill="none" stroke="currentColor" viewBox="0 0 24 24"><path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="${path}" /></svg>`;

// The four ratings, in button order. The quality is what FlashCard.review expects.
export const RATINGS = [
  { quality: 0, label: "Reset", message: "Card reset. You will see it again soon.", icon: icon("M4 4v5h.582m15.356 2A8.001 8.001 0 004.582 9m0 0H9m11 11v-5h-.581m0 0a8.003 8.003 0 01-15.357-2m15.357 2H15") },
  { quality: 2, label: "Hard", message: "Marked as hard. You will review it more often.", icon: icon("M12 9v2m0 4h.01m-6.938 4h13.856c1.54 0 2.502-1.667 1.732-3L13.732 4c-.77-1.333-2.694-1.333-3.464 0L3.34 16c-.77 1.333.192 3 1.732 3z") },
  { quality: 3, label: "Good", message: "Marked as good.", icon: icon("M14 10h4.764a2 2 0 011.789 2.894l-3.5 7A2 2 0 0115.263 21h-4.017c-.163 0-.326-.02-.485-.06L7 20m7-10V5a2 2 0 00-2-2h-.095c-.5 0-.905.405-.905.905 0 .714-.211 1.412-.608 2.006L7 11v9m7-10h-2M7 20H5a2 2 0 01-2-2v-6a2 2 0 012-2h2.5") },
  { quality: 5, label: "Memorized", message: "Marked as memorized.", icon: icon("M9 12l2 2 4-4m6 2a9 9 0 11-18 0 9 9 0 0118 0z") },
];

// Rating buttons for one card. The latest rating is shown as pressed.
export function ratingButtons(card, isDark) {
  return RATINGS.map(({ quality, label, icon }) => {
    const chosen = card.lastRating === quality;
    const colors = chosen
      ? `background-color: ${isDark ? "rgba(142, 21, 55, 0.35)" : "#f7e6ea"}; border: 1px solid rgba(142, 21, 55, 0.4);`
      : `background-color: ${isDark ? "#21262d" : "#f9fafb"}; border: 1px solid transparent;`;
    return `<button data-quality="${quality}" aria-pressed="${chosen}" class="px-2 py-2 text-xs rounded flex flex-auto items-center gap-1"
      style="${colors} color: ${isDark ? "#e6edf3" : "#1f2328"};">${icon}<span class="font-medium">${label}</span></button>`;
  }).join("");
}

export const deleteIcon = `<svg xmlns="http://www.w3.org/2000/svg" fill="none" viewBox="0 0 24 24" stroke-width="1.5" stroke="currentColor" class="w-5 h-5"><path stroke-linecap="round" stroke-linejoin="round" d="m14.74 9-.346 9m-4.788 0L9.26 9m9.968-3.21c.342.052.682.107 1.022.166m-1.022-.165L18.16 19.673a2.25 2.25 0 0 1-2.244 2.077H8.084a2.25 2.25 0 0 1-2.244-2.077L4.772 5.79m14.456 0a48.108 48.108 0 0 0-3.478-.397m-12 .562c.34-.059.68-.114 1.022-.165m0 0a48.11 48.11 0 0 1 3.478-.397m7.5 0v-.916c0-1.18-.91-2.164-2.09-2.201a51.964 51.964 0 0 0-3.32 0c-1.18.037-2.09 1.022-2.09 2.201v.916m7.5 0a48.667 48.667 0 0 0-7.5 0" /></svg>`;

// The cards on screen, with editable text. Editing a card saves it.
export class CardGrid {
  constructor(modal) {
    this.modal = modal;
    this.list = modal.shadowRoot.querySelector("#flashcardList");
    this.editors = [];
    // The sides being saved, by card.
    this.saving = new Map();
    this.dragHandler = new SpacedRepetitionDragHandler(modal, this.list);
    this.list.addEventListener("click", event => {
      const id = event.target.closest("[data-card-index]")?.dataset.cardIndex;
      const card = this.cards?.[id];
      if (!card) return;
      const rating = event.target.closest("button[data-quality]");
      if (rating) this.modal.rateCard(card, Number(rating.dataset.quality));
      else if (event.target.closest(".delete-card-btn")) this.modal.confirmDeleteCard(card);
    });
  }

  render(cards) {
    const isDark = this.modal.themeManager.isDark();
    for (const editor of this.editors) editor.destroy();
    this.cards = cards;
    const columns = cards.length > 1 ? "md:grid-cols-2" : "";
    this.list.innerHTML = `
      <div class="grid grid-cols-1 ${columns} gap-4">
        ${cards.map((card, index) => `
          <div class="flashcard-tile rounded-lg relative" data-card-index="${index}"
               style="background-color: ${isDark ? "#0d1117" : "#ffffff"}; color: ${isDark ? "#e6edf3" : "#1f2328"};">
            <button class="delete-card-btn absolute top-2 right-2 p-1.5 text-gray-400 hover:text-red-500 rounded-md z-10" aria-label="Delete card">${deleteIcon}</button>
            <div class="p-4 space-y-2">
              <div id="question-${index}" class="min-h-[120px]"></div>
              <hr class="editor-separator" />
              <div id="answer-${index}" class="min-h-[200px]"></div>
              <div class="grid grid-cols-2 gap-2 mt-4">${ratingButtons(card, isDark)}</div>
              ${card.tags.length ? `<div class="flex flex-wrap gap-1 mt-3">${card.tags.map(tag => `
                <span class="inline-flex items-center px-2 py-1 rounded-full text-xs bg-blue-100 text-blue-700 dark:bg-blue-900/30 dark:text-blue-400">#${escapeSidebarText(tag)}</span>`).join("")}</div>` : ""}
            </div>
          </div>`).join("")}
      </div>`;
    this.editors = cards.flatMap((card, index) => ["question", "answer"].map(side =>
      ink(this.list.querySelector(`#${side}-${index}`), {
        doc: card[side],
        interface: { toolbar: false, attribution: false, readonly: false },
        hooks: { afterUpdate: text => this.edit(card, side, text) },
      })));
    // The tag view mixes decks, so it has no order of its own to change.
    this.dragHandler.update(this.modal.tag === null);
    this.modal.searchHandler?.filterCards();
  }

  // Saves a side of a card as the reader types. Typing during a save starts another
  // when it ends. If one fails, the card goes back to the text that was last saved.
  async edit(card, side, text) {
    if (card[side] === text) return;
    let stored = card[side];
    card[side] = text;
    if (side === "question") this.modal.sidebar.renderDecks();
    const sides = this.saving.get(card) || new Set();
    if (sides.has(side)) return;
    this.saving.set(card, sides.add(side));
    const saved = await this.modal.attempt("This change could not be saved", async () => {
      while (stored !== card[side]) {
        const next = card[side];
        await this.modal.store.updateCard(card.id, { [side]: next });
        stored = next;
      }
    });
    sides.delete(side);
    if (!sides.size) this.saving.delete(card);
    if (saved) return;
    card[side] = stored;
    this.modal.render();
  }

  // The text of a card that is still being saved, as {question, answer} or part of it.
  unsavedText(id) {
    for (const [card, sides] of this.saving) {
      if (card.id === id) return Object.fromEntries([...sides].map(side => [side, card[side]]));
    }
    return {};
  }
}
