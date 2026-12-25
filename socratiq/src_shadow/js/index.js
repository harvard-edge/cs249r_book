/**
 * Entry point of the Study tools (study.js): the chat, quizzes, flashcards, stats
 * and knowledge map that open beside a chapter.
 *
 * The reader (src_reader/study.js) loads this file and calls window.SocratiqStudy.
 * Nothing starts until the page calls open() or reads `ready`. Making a
 * reading-report PDF does neither, so it never starts the chat or opens its database.
 */
import { completeOpenRouterPKCE } from "../../src_shared/byok-provider.js";
import { styles } from "../cssStyles.js";
import { htmlContent } from "../indexHtml.js";
import { listenForActions } from "./actions.js";
import { showSharedMessage } from "./answers/shared-message.js";
import { injectFeedback, openFeedback } from "./components/feedback/openFeedback.js";
import { showHelpModal } from "./components/help_modal/showHelpModal.js";
import { highlight } from "./components/highlight/highlight.js";
import { insertContextButton } from "./components/highlight_menu/context-button.js";
import { initializeImageZoom } from "./components/img_modals/imageModal.js";
import { initiateMarkdown } from "./components/markdown/streamdown_markdown.js";
import { parseNavigation } from "./components/quiz/navParser.js";
import { initStatsDisplay } from "./components/quiz/showQuizStats.js";
import { get_text_ref } from "./components/quizBtns/create_text_ref.js";
import { indexPageSections } from "./components/quizBtns/page-sections.js";
import { setupAtMentions } from "./components/quizBtns/smartInput.js";
import { initializeAllMessageButtons } from "./components/settings/copy_download.js";
import { injectLoad_chats, setupModal_loadchats } from "./components/settings/previous_conversations.js";
import { SettingsManager, setupModal } from "./components/settings/settings.js";
import { SpacedRepetitionModal } from "./components/spaced_repetition/spaced-repetition-modal-handler.js";
import { scrollToLinkedPassage } from "./components/tooltip/followed-link.js";
import { enableTooltip } from "./components/tooltip/tooltip.js";
import { initKnowledgeGraph } from "./components/visualizations/KnowledgeGraph.js";
import { handleEscapeKey } from "./escape-key.js";
import { precomputeParagraphFingerprints } from "./libs/agents/fuzzy_match.js";
import { initializeSocratiqDB } from "./libs/utils/indexDb.js";
import { MessageObserver } from "./libs/utils/observers/message_observer.js";
import { loadChat, retrieveRecentIDFromLocal } from "./libs/utils/save_chats.js";
import { getThemeManager } from "./libs/utils/theme-manager.js";
import { extractTOCWithDebug, shouldExtractTOC } from "./libs/utils/tocExtractor.js";
import { reportPDF } from "./reports/reading-pdf.js";
import { session } from "./session.js";
import { setupToolbar } from "./toolbar.js";
import { getCurrentPageUrl } from "./utils/textExtractor.js";

// main() runs once. Calls made while it is starting share one promise.
let mainExecuted = false;
let initializationPromise = null;
let visible = false;

const studyAPI = {
  reportPDF,
  version: import.meta.env.SOCRATIQ_STUDY_VERSION,
  // PDF exports reuse this bundle without starting chat or opening its stores.
  // Reading `ready` starts everything without showing it, for a page that wants to
  // wait before it calls open().
  get ready() { return main().then(() => studyAPI); },
  async open() {
    await main();
    const host = document.getElementById("widget-chat-container");
    if (!host?.shadowRoot) throw new Error("SocratiQ Study did not initialize");
    host.hidden = false;
    visible = true;
    window.dispatchEvent(new CustomEvent("socratiq:open"));
    window.dispatchEvent(new CustomEvent("socratiq:study-open"));
    const readerHost = document.getElementById("socratiq-reader");
    const readerPanel = readerHost?.shadowRoot?.querySelector(".reader-panel:not([hidden])");
    if (readerPanel) readerPanel.hidden = true;
    const readerShell = readerHost?.shadowRoot?.querySelector(".reader-shell");
    if (readerShell) readerShell.hidden = true;
    return studyAPI;
  },
  close() {
    document.getElementById("socratiq-more-dropdown")?.classList.add("hidden");
    const host = document.getElementById("widget-chat-container");
    if (host) host.hidden = true;
    if (visible) {
      visible = false;
      window.dispatchEvent(new CustomEvent("socratiq:close"));
    }
  },
};
window.SocratiqStudy = studyAPI;

async function main() {
  if (mainExecuted) return;
  if (initializationPromise) return initializationPromise;
  initializationPromise = initializeApplication();
  try {
    await initializationPromise;
    mainExecuted = true;
  } finally {
    initializationPromise = null;
  }
}

async function initializeApplication() {
  try {
    await initializeSocratiqDB();

    setTimeout(saveTableOfContents, 500);
    if (document.readyState === "loading") {
      await new Promise(resolve => document.addEventListener("DOMContentLoaded", resolve, { once: true }));
    }
    await inject();
  } catch (error) {
    document.getElementById("widget-chat-container")?.remove();
    session.root = null;
    console.error("Failed to initialize application:", error);
    throw error;
  }
}

// The knowledge graph and the statistics use the saved table of contents.
async function saveTableOfContents() {
  try {
    if (await shouldExtractTOC(getCurrentPageUrl())) await extractTOCWithDebug();
  } catch (error) {
    console.error("Could not save the table of contents:", error);
  }
}

async function inject() {
  const hostElement = document.createElement("div");
  hostElement.id = "widget-chat-container";
  hostElement.hidden = true;
  hostElement.style.position = "fixed";
  hostElement.style.zIndex = "9999";
  document.body.appendChild(hostElement);
  const shadowRoot = session.root = hostElement.attachShadow({ mode: "open" });

  const styleElement = document.createElement("style");
  styleElement.textContent = styles;
  shadowRoot.appendChild(styleElement);
  shadowRoot.innerHTML += htmlContent;

  precomputeParagraphFingerprints();
  new MessageObserver(shadowRoot);
  listenForActions();
  setupToolbar();
  // Despite its name, highlight only sets up the message box in Study tools.
  highlight(shadowRoot);
  initiateMarkdown(shadowRoot);
  setupModal(shadowRoot);
  addCloseButton();
  handleEscapeKey(() => studyAPI.close());
  parseNavigation();

  injectFeedback(shadowRoot);
  openFeedback(shadowRoot);
  const settingsManager = new SettingsManager(shadowRoot);
  settingsManager.init();
  // In standalone embeds without Focused Reader, complete OpenRouter OAuth PKCE here.
  if (!document.getElementById("socratiq-reader") && window.location.search.includes("code=")) {
    await completeOpenRouterPKCE().catch(() => {});
  }
  await openLastChat();
  await showSharedMessage();
  showHelpModal(shadowRoot);
  // The flashcard window uses this same theme manager.
  shadowRoot.themeManager = getThemeManager(shadowRoot);

  indexPageSections();
  get_text_ref();
  initStatsDisplay(shadowRoot);
  insertContextButton(shadowRoot);
  setupAtMentions(shadowRoot);
  initializeAllMessageButtons(shadowRoot);
  // Again after a second, for messages that were still rendering.
  setTimeout(() => initializeAllMessageButtons(shadowRoot), 1000);
  injectLoad_chats(shadowRoot);
  setupModal_loadchats(shadowRoot);
  initKnowledgeGraph(shadowRoot);

  SpacedRepetitionModal.initialize(shadowRoot);
  initializeImageZoom(shadowRoot);

  enableTooltip(shadowRoot.querySelector("#spaced-repetition-btn"), "Create flashcards", shadowRoot);
  enableTooltip(shadowRoot.querySelector("#new-chat-btn"), "Start a new chat", shadowRoot);

  scrollToLinkedPassage().catch(error => console.error("Could not scroll to the source:", error));
}

function addCloseButton() {
  const closeStudyButton = document.createElement("button");
  closeStudyButton.id = "socratiq-study-close";
  closeStudyButton.type = "button";
  closeStudyButton.className = "w-9 h-9 min-w-[38px] min-h-[38px] inline-flex items-center justify-center";
  closeStudyButton.setAttribute("aria-label", "Close study tools");
  closeStudyButton.title = "Return to reading";
  closeStudyButton.textContent = "×";
  closeStudyButton.style.cssText = "font-size:24px;line-height:24px;width:38px;height:38px;min-width:38px;min-height:38px;color:inherit;cursor:pointer;flex-shrink:0";
  closeStudyButton.addEventListener("click", () => studyAPI.close());
  session.root.querySelector("#text-selection-menu h2")?.parentElement.appendChild(closeStudyButton);
}

async function openLastChat() {
  const id = retrieveRecentIDFromLocal();
  if (id !== null) await loadChat(session.root, id);
}
