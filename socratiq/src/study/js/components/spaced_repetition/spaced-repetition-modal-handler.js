import { ink } from "ink-mde";
import { DuckAI } from "../../libs/agents/duck-ai-cloudflare.js";
import { showPopover } from "../../libs/utils/utils.js";
import { getThemeManager } from "../../libs/utils/theme-manager.js";
import { enableTooltip } from "../tooltip/tooltip.js";
import { FlashCard, deckProgress } from "./spaced-repetition.js";
import { FlashcardStore } from "./flashcard-store.js";
import { FlashcardVisualization } from "./spaced-repetition-visualization.js";
import { FlashcardStats } from "./spaced-repetition-stats.js";
import { SpacedRepetitionInnerSearchModal } from "./spaced-repetition-inner-search-modal.js";
import { SpacedRepetitionInteractionHandler } from "./handlers/interaction-button-handler.js";
import { FloatingControlsHandler } from "./handlers/floating-controls-handler.js";
import { DeckCreationHandler } from "./handlers/deck-creation-handler.js";
import { CardGrid, RATINGS } from "./card-grid.js";
import { FlashcardSidebar } from "./sidebar.js";
import { ReviewDialog } from "./review-dialog.js";
import { buildStarterDeck } from "./starter-cards.js";
import { windowMarkup, windowStyles } from "./window-markup.js";

const STARTER_DECKS_KEY = "socratiq_starter_cards_seeded_v1";
// Offered when there is no deck. It is stored with its first card.
const FIRST_DECK = { chapter: 0, title: "Introduction" };

const isMac = /Mac|iPhone|iPad|iPod/.test(navigator.platform || navigator.userAgent);
const saveLabel = `Save Card <span class="inline-flex items-center gap-1 ml-2 text-xs">${isMac ? "⌘" : "Ctrl"} ↵</span>`;
const spinner = `<svg class="animate-spin h-5 w-5 inline" xmlns="http://www.w3.org/2000/svg" fill="none" viewBox="0 0 24 24"><circle class="opacity-25" cx="12" cy="12" r="10" stroke="currentColor" stroke-width="4"></circle><path class="opacity-75" fill="currentColor" d="M4 12a8 8 0 018-8V0C5.373 0 0 5.373 0 12h4zm2 5.291A7.962 7.962 0 014 12H0c0 3.042 1.135 5.824 3 7.938l3-2.647z"></path></svg>`;

// The flashcard window. index.js creates the single instance.
//
// This class holds the only copy of the library in memory: decks, chapterSets (cards
// by deck number), currentChapter (the selected deck) and tag (set while the cards
// of one tag are shown). An action saves through FlashcardStore first and then
// changes the copy here, so a failed save changes nothing. There are two exceptions:
// typing in a card (see CardGrid.edit) and selecting a deck.
export class SpacedRepetitionModal {
  static instance = null;

  static initialize(shadowRoot) {
    if (!SpacedRepetitionModal.instance) {
      SpacedRepetitionModal.instance = new SpacedRepetitionModal(shadowRoot);
      shadowRoot.addEventListener("click", event => {
        if (event.target.closest("#spaced-repetition-btn, #spaced-repetition-btn2, #flashcards-button")) {
          SpacedRepetitionModal.instance.show();
        }
      });
    }
    return SpacedRepetitionModal.instance;
  }

  constructor(shadowRoot) {
    this.shadowRoot = shadowRoot;
    this.store = new FlashcardStore();
    this.themeManager = getThemeManager(shadowRoot);
    this.decks = [];
    this.chapterSets = new Map();
    this.currentChapter = null;
    this.tag = null;

    this.createWindow();
    this.sidebar = new FlashcardSidebar(this);
    this.grid = new CardGrid(this);
    this.reviewDialog = new ReviewDialog(this);
    this.deckCreationHandler = new DeckCreationHandler(this);
    this.searchHandler = new SpacedRepetitionInnerSearchModal(this);
    this.interactionHandler = new SpacedRepetitionInteractionHandler(this);
    this.floatingControlsHandler = new FloatingControlsHandler(this);
    this.setupAddCardForm();
    this.setupControls();
    this.setupTooltips();
    this.themeManager.onThemeChange(() => this.render());

    this.readyPromise = this.loadLibrary().catch(error => {
      console.error("Could not load the flashcards:", error);
    });
  }

  find(selector) { return this.shadowRoot.querySelector(selector); }

  createWindow() {
    const holder = document.createElement("div");
    holder.innerHTML = windowMarkup(this.themeManager.isDark());
    this.window = holder.firstElementChild;
    const styles = document.createElement("style");
    styles.textContent = windowStyles;
    this.shadowRoot.append(this.window, styles);
  }

  // The library

  async loadLibrary() {
    let library = await this.store.loadLibrary();
    if (!library.decks.length && await this.addStarterDeck()) library = await this.store.loadLibrary();
    // A card keeps its object, because the review dialog and the grid hold on to it.
    const known = new Map(this.allCards().map(card => [card.id, card]));
    const refresh = data => {
      const card = FlashCard.fromData(data);
      return known.has(card.id) ? Object.assign(known.get(card.id), card, this.grid.unsavedText(card.id)) : card;
    };
    this.decks = library.decks;
    this.chapterSets = new Map([...library.chapterSets].map(([chapter, cards]) => [chapter, cards.map(refresh)]));
    // Another tab may have selected a different deck. This tab stays where it is.
    this.currentChapter = this.decks.find(deck => deck.chapter === this.currentChapter?.chapter) || library.currentChapter;
    this.clearUnusedTag();
    if (!this.decks.length) {
      this.decks = [FIRST_DECK];
      this.currentChapter = FIRST_DECK;
    }
    this.render();
  }

  // Leaves the tag view when no card has the tag any more.
  clearUnusedTag() {
    if (!this.allCards().some(card => card.tags.includes(this.tag))) this.tag = null;
  }

  // Gives a reader without decks a few cards about the open chapter, once per chapter.
  // Returns true if the library has to be read again.
  async addStarterDeck() {
    const starter = buildStarterDeck();
    if (!starter) return false;
    let seeded = {};
    try { seeded = JSON.parse(localStorage.getItem(STARTER_DECKS_KEY)) || {}; } catch { /* Start over. */ }
    if (seeded[starter.slug] || seeded[`${starter.volume}:0`]) return false;
    // Another tab may have added a deck first.
    if (!await this.store.addCards(starter.cards, starter.deck, { onlyIfEmpty: true })) return true;
    try { localStorage.setItem(STARTER_DECKS_KEY, JSON.stringify({ ...seeded, [starter.slug]: true })); } catch { /* It may be offered again. */ }
    return true;
  }

  cardsIn(chapter) { return this.chapterSets.get(chapter) || []; }
  allCards() { return [...this.chapterSets.values()].flat(); }
  visibleCards() {
    return this.tag === null ? this.cardsIn(this.currentChapter?.chapter)
      : this.allCards().filter(card => card.tags.includes(this.tag));
  }

  // Shows a deck. It stays open even if the browser cannot remember the choice.
  async selectDeck(chapter) {
    const deck = this.decks.find(other => other.chapter === chapter);
    if (!deck) return;
    this.currentChapter = deck;
    this.tag = null;
    this.render();
    await this.attempt("This deck may not be selected the next time", () => this.store.selectDeck(deck));
  }

  // Shows the cards with a tag from every deck. New cards still go to the selected deck.
  showTag(tag) {
    this.tag = tag;
    this.render();
  }

  async createDeck(title) {
    const deck = { chapter: Date.now(), title };
    await this.store.createDeck(deck);
    this.currentChapter = deck;
    this.tag = null;
    await this.loadLibrary();
  }

  async confirmDeleteDeck(chapter) {
    const deck = this.decks.find(other => other.chapter === chapter);
    if (!deck) return;
    const count = this.cardsIn(chapter).length;
    if (!confirm(`Delete "${deck.title}" and its ${count} card${count === 1 ? "" : "s"}?\n\nThis cannot be undone.`)) return;
    await this.attempt("The deck could not be deleted", async () => {
      await this.store.deleteDeck(chapter);
      await this.loadLibrary();
    });
  }

  // Resolves with true if the card was deleted.
  async confirmDeleteCard(card) {
    if (!confirm(`Delete this card?\n\n${card.question.slice(0, 80)}`)) return false;
    return this.attempt("The card could not be deleted", async () => {
      await this.store.deleteCard(card.id);
      this.chapterSets.set(card.chapter, this.cardsIn(card.chapter).filter(other => other.id !== card.id));
      this.clearUnusedTag();
      this.render();
      showPopover(this.shadowRoot, "Card deleted", "success");
    });
  }

  // Records a rating. Resolves with false if it could not be saved. A click while
  // another rating is being saved is ignored.
  async rateCard(card, quality) {
    if (this.isRating) return false;
    this.isRating = true;
    const saved = await this.attempt("The rating could not be saved", async () => {
      Object.assign(card, await this.store.rateCard(card.id, quality));
    });
    this.isRating = false;
    if (!saved) return false;
    this.render();
    showPopover(this.shadowRoot, RATINGS.find(rating => rating.quality === quality).message, "success");
    if (this.visualization?.currentView === "heatmap") await this.attempt("The activity could not be loaded", () => this.showActivity());
    return true;
  }

  // Exchanges two cards of the selected deck and keeps the new order.
  async swapCards(from, to) {
    if (this.tag !== null) return;
    const ids = this.cardsIn(this.currentChapter.chapter).map(card => card.id);
    if (!(from in ids) || !(to in ids)) return;
    [ids[from], ids[to]] = [ids[to], ids[from]];
    await this.attempt("The new order could not be saved", async () => {
      await this.store.saveOrder(ids);
      await this.loadLibrary();
    });
  }

  // Resolves with the selected deck once the library is loaded.
  async selectedDeck() {
    await this.readyPromise;
    if (!this.currentChapter) await this.loadLibrary();
    return this.currentChapter;
  }

  // Makes cards from a message, a quiz or a highlight, adds them to the selected deck,
  // and tells the reader the result.
  async addCardsFromText(text) {
    await this.attempt("The flashcards could not be created", async () => {
      // Selecting another deck during the request does not move the cards.
      const { length: count } = await this.store.addCardsFromText(text, await this.selectedDeck());
      await this.loadLibrary();
      showPopover(this.shadowRoot, `Created ${count} flashcard${count === 1 ? "" : "s"}!`, "success");
    });
  }

  // Runs an action and reports a failure to the reader. Resolves with true on success.
  async attempt(failure, action) {
    try {
      await action();
      return true;
    } catch (error) {
      console.error(`${failure}:`, error);
      showPopover(this.shadowRoot, failure, "error");
      return false;
    }
  }

  // Drawing

  render() {
    const theme = this.themeManager.getThemeClasses();
    for (const key of this.window.querySelectorAll("kbd")) {
      key.className = `px-2 py-1 text-xs ${theme.kbdBg} ${theme.kbdBorder} ${theme.kbdText} border`;
    }
    this.sidebar.render();
    this.grid.render(this.visibleCards());
    const { learned, total, percentage } = deckProgress(this.visibleCards());
    this.find("#progressBar").style.width = `${percentage}%`;
    this.find("#progressText").textContent = `${learned}/${total} Cards Learned`;
    if (!this.find("#statsView").classList.contains("hidden")) this.stats?.showStats(this.allCards());
    if (!this.find("#flashcardViz").classList.contains("hidden")) this.visualization?.setLibrary(this.decks, this.chapterSets);
  }

  async showActivity() {
    this.visualization.setActivity(await this.store.reviewActivity());
  }

  // Controls

  setupControls() {
    const statsView = this.find("#statsView");
    const vizView = this.find("#flashcardViz");
    const label = () => {
      this.find("#showStats").textContent = statsView.classList.contains("hidden") ? "Show Stats" : "Hide Stats";
      this.find("#showViz").textContent = vizView.classList.contains("hidden") ? "Show Interactive UI" : "Hide Interactive UI";
    };
    this.find("#showStats").addEventListener("click", () => {
      statsView.classList.toggle("hidden");
      vizView.classList.add("hidden");
      label();
      if (statsView.classList.contains("hidden")) return;
      this.stats ??= new FlashcardStats(this.shadowRoot);
      this.stats.showStats(this.allCards());
    });
    this.find("#showViz").addEventListener("click", () => {
      vizView.classList.toggle("hidden");
      statsView.classList.add("hidden");
      label();
      if (vizView.classList.contains("hidden")) return;
      this.visualization ??= new FlashcardVisualization(this.shadowRoot, card =>
        this.reviewDialog.open(this.cardsIn(card.chapter), this.cardsIn(card.chapter).indexOf(card)));
      this.visualization.setLibrary(this.decks, this.chapterSets);
      this.visualization.showNetworkView();
    });
    this.find("#viewNetwork").addEventListener("click", () => this.visualization.showNetworkView());
    this.find("#viewHeatmap").addEventListener("click", () => this.attempt("The activity could not be loaded", async () => {
      await this.showActivity();
      this.visualization.showHeatmapView();
    }));
    this.find("#startReview").addEventListener("click", () => {
      if (this.visibleCards().length) this.reviewDialog.open(this.visibleCards());
      else showPopover(this.shadowRoot, "No cards available to review", "info");
    });
    this.find("#closeModal_sr").addEventListener("click", () => this.hide());
    this.window.addEventListener("click", event => {
      if (event.target === this.window) this.hide();
    });
    // Inside the reader, escape-key.js handles Escape first and calls closeTopLayer.
    document.addEventListener("keydown", event => {
      if (event.key === "Escape" && this.closeTopLayer()) event.preventDefault();
    });
  }

  setupTooltips() {
    for (const [selector, text] of Object.entries({
      "#showStats": "View statistics about your learning progress",
      "#showViz": "View interactive visualization of your flashcards",
      "#startReview": "Review the cards on screen",
      "#showAddCard": "Create a new flashcard",
      "#generateAnswer": "Generate an AI-powered answer",
      "#sr-download-btn": "Download your flashcards",
      "#sr-import-btn": "Import flashcards from a file",
      "#sr-share-btn": "Email the cards on screen",
      "#copyButton": "Copy flashcards to clipboard",
    })) enableTooltip(this.find(selector), text, this.shadowRoot);
  }

  show() {
    this.window.classList.remove("hidden");
    this.window.style.display = "";
    // Another tab may have changed the library.
    this.readyPromise = this.readyPromise.then(() => this.attempt("The flashcards could not be loaded", () => this.loadLibrary()));
  }

  hide() {
    this.reviewDialog.close();
    this.window.classList.add("hidden");
  }

  // Closes the dialog or form on top, or the window itself. Returns false if the
  // window is not open.
  closeTopLayer() {
    if (this.window.classList.contains("hidden")) return false;
    const dialog = [this.interactionHandler.formatDialog, this.reviewDialog, this.deckCreationHandler, this.searchHandler]
      .find(({ isOpen }) => isOpen);
    if (dialog) dialog.close();
    else if (!this.addCardForm.classList.contains("hidden")) this.closeAddCardForm();
    else this.hide();
    return true;
  }

  // The form for a new card

  setupAddCardForm() {
    this.addCardForm = this.find("#addCardForm");
    // Tab moves between the editors instead of indenting.
    const editor = (selector, placeholder) => ink(this.find(selector), {
      interface: { appearance: "dark", toolbar: false }, placeholder,
      trapTab: false, keybindings: { tab: false, shiftTab: false },
    });
    this.questionEditor = editor("#questionEditor", "Front of flashcard...");
    this.answerEditor = editor("#answerEditor", "Back of flashcard... (Optional: generate with AI)");
    this.find("#saveCard").innerHTML = saveLabel;
    this.find("#showAddCard").addEventListener("click", () => this.addCardForm.classList.remove("hidden"));
    this.find("#cancelAdd").addEventListener("click", () => this.closeAddCardForm());
    this.find("#saveCard").addEventListener("click", () => this.saveNewCard());
    this.find("#generateAnswer").addEventListener("click", () => this.generateAnswer());
    this.addCardForm.addEventListener("keydown", event => {
      if (event.key === "Enter" && (event.ctrlKey || event.metaKey)) {
        event.preventDefault();
        event.stopPropagation();
        this.saveNewCard();
      }
    }, true);
  }

  closeAddCardForm() {
    this.questionEditor.update("");
    this.answerEditor.update("");
    this.addCardForm.classList.add("hidden");
  }

  async saveNewCard() {
    const button = this.find("#saveCard");
    if (button.disabled) return;
    const question = this.questionEditor.getDoc().trim();
    const answer = this.answerEditor.getDoc().trim();
    if (!question || !answer) {
      showPopover(this.shadowRoot, "A card needs a question and an answer", "error");
      return;
    }
    button.disabled = true;
    button.innerHTML = `${spinner} Saving...`;
    await this.attempt("The card could not be saved", async () => {
      const deck = await this.selectedDeck();
      const card = Object.assign(new FlashCard(question, answer), {
        chapter: deck.chapter, tags: [...new Set([...extractTags(question), ...extractTags(answer)])],
      });
      await this.store.addCards([card], deck);
      this.chapterSets.set(deck.chapter, [...this.cardsIn(deck.chapter), card]);
      this.tag = null;
      this.closeAddCardForm();
      this.render();
      showPopover(this.shadowRoot, "Card saved", "success");
    });
    button.disabled = false;
    button.innerHTML = saveLabel;
  }

  async generateAnswer() {
    const button = this.find("#generateAnswer");
    const question = this.questionEditor.getDoc().trim();
    if (!question) {
      showPopover(this.shadowRoot, "Enter a question first", "info");
      return;
    }
    const label = button.innerHTML;
    button.disabled = true;
    button.innerHTML = spinner;
    await this.attempt("The answer could not be generated", async () => {
      let answer = "";
      for await (const chunk of (await DuckAI.getInstance()).generateAnswer(question)) {
        answer += chunk;
        this.answerEditor.update(answer);
      }
    });
    button.disabled = false;
    button.innerHTML = label;
  }
}

// A tag is "#" followed by letters, digits, "_" or "-". It must start the text or
// follow whitespace, so the end of a web address is not a tag.
function extractTags(content) {
  return [...content.matchAll(/(?:^|\s)#([a-zA-Z0-9_-]+)/g)].map(match => match[1]);
}
