import { escapeSidebarText } from "./utils/sidebar-text.js";

const isPhone = () => window.innerWidth <= 640;

// The left side of the flashcard window: the decks with their cards, and the tags.
export class FlashcardSidebar {
  constructor(modal) {
    this.modal = modal;
    this.deckList = modal.shadowRoot.querySelector("#chapterList");
    this.tagList = modal.shadowRoot.querySelector("#tagList");
    // The deck whose cards are listed. Only the selected deck can be open.
    this.isDeckOpen = !isPhone();

    for (const [name, list] of [["chapters", this.deckList], ["tags", this.tagList]]) {
      const arrow = modal.shadowRoot.querySelector(`[data-dropdown="${name}"]`);
      arrow.closest("button").addEventListener("click", () => {
        const hidden = list.classList.toggle("hidden");
        arrow.style.transform = hidden ? "rotate(0deg)" : "rotate(180deg)";
      });
    }
    this.deckList.addEventListener("click", event => this.handleDeckClick(event));
    this.tagList.addEventListener("click", event => {
      const button = event.target.closest("button[data-tag]");
      if (button) this.modal.showTag(button.dataset.tag);
    });
  }

  handleDeckClick(event) {
    if (event.target.closest("#newDeckBtn")) {
      this.modal.deckCreationHandler.open();
      return;
    }
    const button = event.target.closest("button[data-chapter]");
    if (!button) return;
    // Some earlier versions stored the deck number as text.
    const chapter = this.modal.decks.find(deck => String(deck.chapter) === button.dataset.chapter)?.chapter;
    if (event.target.closest("[data-delete-chapter]")) {
      this.modal.confirmDeleteDeck(chapter);
    } else if (button.dataset.cardIndex) {
      this.modal.reviewDialog.open(this.modal.cardsIn(chapter), Number(button.dataset.cardIndex));
    } else if (chapter === this.modal.currentChapter?.chapter && !this.modal.tag) {
      this.isDeckOpen = !this.isDeckOpen;
      this.renderDecks();
    } else {
      this.isDeckOpen = true;
      this.modal.selectDeck(chapter);
    }
  }

  render() {
    this.renderDecks();
    this.renderTags();
  }

  renderDecks() {
    const { decks, currentChapter, tag } = this.modal;
    const theme = this.modal.themeManager.getThemeClasses();
    this.modal.shadowRoot.querySelector("#chapterCount").textContent = decks.length;
    this.deckList.innerHTML = decks.map(({ chapter, title }) => {
      const selected = chapter === currentChapter?.chapter;
      const cards = this.modal.cardsIn(chapter);
      const open = selected && this.isDeckOpen;
      const number = escapeSidebarText(chapter);
      return `
        <div class="chapter-container group">
          <button class="w-full flex justify-between gap-2 px-3 py-2 text-sm text-gray-600 dark:text-gray-300 ${theme.buttonHover} rounded-md ${selected && !tag ? theme.buttonActive : ""} min-h-[2.5rem]"
                  data-chapter="${number}" aria-expanded="${open}">
            <span class="flex gap-2 text-left">
              <svg class="w-4 h-4 flex-none transform transition-transform duration-200" style="transform: rotate(${open ? 180 : 0}deg);" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                <path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M19 9l-7 7-7-7"></path>
              </svg>
              <span>${escapeSidebarText(title)}</span>
            </span>
            <span class="flex flex-col items-center justify-center">
              <span class="text-xs text-gray-400">${cards.length}</span>
              <span class="opacity-0 group-hover:opacity-100 transition-opacity duration-200 cursor-pointer text-red-500 dark:text-red-400" data-delete-chapter="${number}" title="Delete deck">
                <svg class="w-3 h-3" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                  <path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M19 7l-.867 12.142A2 2 0 0116.138 21H7.862a2 2 0 01-1.995-1.858L5 7m5 4v6m4-6v6m1-10V4a1 1 0 00-1-1h-4a1 1 0 00-1 1v3M4 7h16"></path>
                </svg>
              </span>
            </span>
          </button>
          <div class="chapter-cards ml-6 mt-1 space-y-0 ${open ? "" : "hidden"}">
            ${cards.map((card, index) => `
              <button class="w-full text-left px-3 py-2 text-sm text-gray-500 dark:text-gray-400 hover:bg-gray-50 dark:hover:bg-zinc-800/50 rounded-md flex items-start"
                      data-chapter="${number}" data-card-index="${index}">
                <svg fill="none" stroke-width="1.5" stroke="currentColor" viewBox="0 0 24 24" class="w-4 h-4 mr-2 flex-none">
                  <path stroke-linecap="round" stroke-linejoin="round" d="M19.5 14.25v-2.625a3.375 3.375 0 0 0-3.375-3.375h-1.5A1.125 1.125 0 0 1 13.5 7.125v-1.5a3.375 3.375 0 0 0-3.375-3.375H8.25m0 12.75h7.5m-7.5 3H12M10.5 2.25H5.625c-.621 0-1.125.504-1.125 1.125v17.25c0 .621.504 1.125 1.125 1.125h12.75c.621 0 1.125-.504 1.125-1.125V11.25a9 9 0 0 0-9-9Z"></path>
                </svg>
                <span>${escapeSidebarText(card.question)}</span>
              </button>`).join("")}
          </div>
        </div>`;
    }).join("") + `
      <button id="newDeckBtn" class="mt-2 w-full flex items-center justify-center px-3 py-2 text-sm text-blue-600 dark:text-blue-400 hover:bg-blue-50 dark:hover:bg-blue-900/20 rounded-md transition-colors">+ New Deck</button>`;
  }

  renderTags() {
    const theme = this.modal.themeManager.getThemeClasses();
    const counts = new Map();
    for (const card of this.modal.allCards()) {
      for (const tag of card.tags) counts.set(tag, (counts.get(tag) || 0) + 1);
    }
    this.modal.shadowRoot.querySelector("#totalTagCount").textContent = counts.size;
    this.tagList.innerHTML = [...counts].sort(([a], [b]) => a.localeCompare(b)).map(([tag, count]) => `
      <button class="w-full text-left px-3 py-2 text-sm text-gray-500 dark:text-gray-400 ${theme.buttonHover} ${tag === this.modal.tag ? theme.buttonActive : ""} rounded-md flex items-center justify-between"
              data-tag="${escapeSidebarText(tag)}">
        <span class="flex items-center">
          <svg class="w-4 h-4 mr-2" fill="none" stroke="currentColor" viewBox="0 0 24 24">
            <path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M7 7h.01M7 3h5c.512 0 1.024.195 1.414.586l7 7a2 2 0 010 2.828l-7 7a2 2 0 01-2.828 0l-7-7A2 2 0 013 12V7a4 4 0 014-4z"></path>
          </svg>
          ${escapeSidebarText(tag)}
        </span>
        <span class="text-xs ${theme.bgButton} px-2 py-1 rounded-full">${count}</span>
      </button>`).join("");
  }
}
