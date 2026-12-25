import uFuzzy from '@leeoniya/ufuzzy';
import { escapeSidebarText } from './utils/sidebar-text.js';

const MAX_RESULTS = 100;

// Card search for the flashcard window: a dialog that searches the questions of all
// decks, and the field that filters the cards on screen.
export class SpacedRepetitionInnerSearchModal {
  constructor(modal) {
    this.modal = modal;
    this.uf = new uFuzzy();
    this.element = null;
    for (const type of ['click', 'focus']) modal.find('#sidebarSearch').addEventListener(type, () => this.open());

    this.filterInput = modal.find('#dashboardSearch');
    let timer;
    this.filterInput.addEventListener('input', () => {
      clearTimeout(timer);
      timer = setTimeout(() => this.filterCards(), 150);
    });
  }

  get isOpen() { return Boolean(this.element); }

  open() {
    if (this.isOpen) return;
    const isDark = this.modal.themeManager.isDark();
    const [background, control, text, muted, border] = isDark
      ? ['#0d1117', '#21262d', '#e6edf3', '#9ca3af', '#30363d']
      : ['#ffffff', '#ffffff', '#1f2328', '#6b7280', '#d0d7de'];
    this.element = document.createElement('div');
    this.element.id = 'searchModal';
    this.element.className = 'fixed inset-0 bg-black bg-opacity-50 z-[99999]';
    this.element.innerHTML = `
      <div role="dialog" aria-modal="true" aria-label="Search cards"
           class="relative top-20 mx-auto p-5 border w-[90%] max-w-md shadow-lg rounded-md"
           style="background-color: ${background}; color: ${text}; border-color: ${border};">
        <button id="closeSearchModal" aria-label="Close" class="absolute top-3 right-3 flex items-center z-10">
          <kbd class="px-1 text-xs border" style="background-color: ${control}; color: ${muted}; border-color: ${border};">ESC</kbd>
        </button>
        <div class="relative mt-6">
          <input type="text" id="cardSearchInput" placeholder="Search cards..."
            class="w-full pl-10 pr-4 py-2 text-sm border rounded-md focus:outline-none focus:ring-2 focus:ring-blue-500"
            style="background-color: ${control} !important; color: ${text} !important; border-color: ${border} !important;">
          <svg class="absolute left-3 top-2.5 h-4 w-4 text-blue-500" fill="none" viewBox="0 0 24 24" stroke-width="2" stroke="currentColor">
            <path stroke-linecap="round" stroke-linejoin="round" d="m21 21-5.197-5.197m0 0A7.5 7.5 0 1 0 5.196 5.196a7.5 7.5 0 0 0 10.607 10.607Z" />
          </svg>
        </div>
        <div id="searchResults" class="mt-4 max-h-[400px] overflow-y-auto"></div>
      </div>`;
    this.modal.shadowRoot.appendChild(this.element);

    const input = this.element.querySelector('#cardSearchInput');
    const results = this.element.querySelector('#searchResults');
    this.element.addEventListener('click', event => {
      if (event.target === this.element || event.target.closest('#closeSearchModal')) this.close();
    });
    input.addEventListener('input', () => this.showResults(results, input.value));
    results.addEventListener('click', event => {
      const button = event.target.closest('button[data-result]');
      if (!button) return;
      const card = this.found[button.dataset.result];
      const deck = this.modal.cardsIn(card.chapter);
      this.close();
      this.modal.reviewDialog.open(deck, deck.indexOf(card));
    });
    input.focus();
  }

  close() {
    this.element?.remove();
    this.element = null;
  }

  showResults(results, needle) {
    if (!needle.trim()) {
      results.innerHTML = '';
      return;
    }
    const cards = this.modal.allCards();
    const [matches, info, order] = this.uf.search(cards.map(card => card.question), needle);
    if (!matches?.length) {
      results.innerHTML = '<p class="text-sm text-gray-500 dark:text-gray-400 p-2">No results found</p>';
      return;
    }
    // With very many matches uFuzzy does not rank them or say what to highlight.
    const ranked = order
      ? order.map(i => ({ card: cards[info.idx[i]], ranges: info.ranges[i] }))
      : matches.map(i => ({ card: cards[i], ranges: [] }));
    const shown = ranked.slice(0, MAX_RESULTS);
    this.found = shown.map(({ card }) => card);
    const mark = (part, matched) => matched
      ? `<mark class="bg-yellow-100 dark:bg-yellow-900/30">${escapeSidebarText(part)}</mark>` : escapeSidebarText(part);
    results.innerHTML = shown.map(({ card, ranges }, index) => `
      <button class="w-full text-left p-2 text-sm hover:bg-gray-100 dark:hover:bg-zinc-700/50 rounded-md" data-result="${index}">
        ${uFuzzy.highlight(card.question, ranges, mark)}
      </button>`).join('');
  }

  // Hides the cards on screen that do not match the filter field.
  filterCards() {
    const list = this.modal.find('#flashcardList');
    const cards = this.modal.visibleCards();
    const needle = this.filterInput.value.trim();
    const matches = needle
      ? new Set(this.uf.filter(cards.map(card => `${card.question} ${card.answer}`), needle)) : null;
    for (const tile of list.querySelectorAll('[data-card-index]')) {
      tile.style.display = !matches || matches.has(Number(tile.dataset.cardIndex)) ? '' : 'none';
    }
    list.querySelector('.no-results-message')?.remove();
    if (matches && !matches.size) {
      const message = document.createElement('p');
      message.className = 'no-results-message text-center py-8 text-gray-500 dark:text-gray-400';
      message.textContent = 'No cards match your search';
      list.appendChild(message);
    }
  }
}
