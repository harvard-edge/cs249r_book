import { ink } from "ink-mde";
import { showPopover } from "../../libs/utils/utils.js";
import { deleteIcon, ratingButtons } from "./card-grid.js";

// Shows one card at a time to rate, over the flashcard window. It exists only while
// it is open.
export class ReviewDialog {
  constructor(modal) {
    this.modal = modal;
    this.shadowRoot = modal.shadowRoot;
  }

  get isOpen() { return Boolean(this.element); }
  get card() { return this.cards[this.index]; }

  open(cards, index = 0) {
    if (!cards[index]) return;
    this.close();
    // A copy, so that changes to the deck do not move the reader to another card.
    this.cards = [...cards];
    this.index = index;
    const isDark = this.modal.themeManager.isDark();
    const muted = `color: ${isDark ? "#9ca3af" : "#6b7280"};`;
    const plain = `background-color: ${isDark ? "#374151" : "#f3f4f6"}; color: ${isDark ? "#e5e7eb" : "#374151"};`;
    const holder = document.createElement("div");
    holder.innerHTML = `
      <div id="cardReviewModal" role="dialog" aria-modal="true" aria-label="Review cards"
           class="fixed inset-0 bg-black bg-opacity-50 flex items-center justify-center" style="z-index: 10000; backdrop-filter: blur(100px);">
        <div class="rounded-lg p-6 w-full max-w-2xl relative flex flex-col max-h-[90vh]"
             style="background-color: ${isDark ? "#1f2937" : "#ffffff"}; color: ${isDark ? "#f9fafb" : "#111827"};">
          <button id="closeReviewModal" class="absolute top-4 right-4 flex items-center rounded-md" aria-label="Close" style="${muted}">
            <kbd class="mt-1 px-1 text-xs rounded" style="${plain}">ESC</kbd>
          </button>
          <button id="deleteCardBtn" class="absolute top-5 right-16 z-10 rounded-md" aria-label="Delete card" style="${muted}">${deleteIcon}</button>
          <p id="reviewPosition" class="text-xs" style="${muted}"></p>
          <div class="flex-1 overflow-y-auto min-h-0">
            <div id="reviewContent" class="min-h-[200px] mb-4 mt-4"></div>
          </div>
          <div id="reviewRatings" class="flex flex-wrap gap-2 mt-4"></div>
          <div class="flex justify-between mt-4">
            <button id="prevCardBtn" class="px-4 py-2 text-sm rounded-md" style="${plain}">← Previous</button>
            <button id="flipCardBtn" class="px-4 py-2 text-sm rounded-md"
                    style="background-color: ${isDark ? "rgba(142, 21, 55, 0.35)" : "#f7e6ea"}; color: ${isDark ? "#dfaab8" : "#681029"};"></button>
            <button id="nextCardBtn" class="px-4 py-2 text-sm rounded-md" style="${plain}">Next →</button>
          </div>
        </div>
      </div>`;
    this.element = holder.firstElementChild;
    this.shadowRoot.appendChild(this.element);
    this.editor = ink(this.find("#reviewContent"), {
      doc: "", interface: { toolbar: false, attribution: false, readonly: true },
    });
    this.find("#closeReviewModal").addEventListener("click", () => this.close());
    this.find("#deleteCardBtn").addEventListener("click", () => this.deleteCard());
    this.find("#prevCardBtn").addEventListener("click", () => this.show(this.index - 1));
    this.find("#nextCardBtn").addEventListener("click", () => this.show(this.index + 1));
    this.find("#flipCardBtn").addEventListener("click", () => this.show(this.index, !this.showsAnswer));
    this.find("#reviewRatings").addEventListener("click", event => {
      const button = event.target.closest("button[data-quality]");
      if (button) this.rate(Number(button.dataset.quality));
    });
    this.show(index);
  }

  find(selector) { return this.element.querySelector(selector); }

  show(index, answer = false) {
    this.index = index;
    this.showsAnswer = answer;
    this.editor.update(answer ? this.card.answer : this.card.question);
    this.find("#flipCardBtn").textContent = answer ? "Show Question" : "Show Answer";
    this.find("#reviewPosition").textContent = `Card ${index + 1} of ${this.cards.length}`;
    for (const [selector, atEnd] of [["#prevCardBtn", index === 0], ["#nextCardBtn", index === this.cards.length - 1]]) {
      this.find(selector).disabled = atEnd;
      this.find(selector).classList.toggle("opacity-50", atEnd);
    }
    this.showRating();
  }

  showRating() {
    this.find("#reviewRatings").innerHTML = ratingButtons(this.card, this.modal.themeManager.isDark());
  }

  async rate(quality) {
    const isLast = this.index === this.cards.length - 1;
    if (!await this.modal.rateCard(this.card, quality) || !this.isOpen) return;
    this.showRating();
    if (isLast) showPopover(this.shadowRoot, "That was the last card.", "success");
  }

  async deleteCard() {
    const { card } = this;
    if (!await this.modal.confirmDeleteCard(card) || !this.isOpen) return;
    this.cards = this.cards.filter(other => other !== card);
    if (this.cards.length) this.show(Math.min(this.index, this.cards.length - 1));
    else this.close();
  }

  close() {
    this.editor?.destroy();
    this.element?.remove();
    this.editor = this.element = null;
  }
}
