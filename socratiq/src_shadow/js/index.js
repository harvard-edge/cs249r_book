/**
 * Entry point of the Study tools (study.js): the chat, quizzes, flashcards, stats
 * and knowledge map that open beside a chapter.
 *
 * It runs in one of two modes:
 * - Embedded: the reader (src_reader/study.js) sets window.__SOCRATIQ_EMBEDDED__,
 *   loads this file, and calls window.SocratiqStudy. Nothing starts until the page
 *   calls open() or reads `ready`. Making a reading-report PDF does neither, so it
 *   never starts the chat or opens its database. This is how the book uses it.
 * - Standalone: the page loads this file itself. checkWidgetAccess() decides from
 *   the address or a cookie whether it starts at once. Otherwise a
 *   #socratiq-toggle on the page can start it.
 */
import { getCurrentPageUrl } from "./utils/textExtractor.js";
import { DEFAULT_PROVIDER } from "../configs/env_configs.js";
import { htmlContent } from "../indexHtml.js";
import { styles } from "../cssStyles.js";
import {
  updateMarkdownPreview,
  initiateMarkdown,
  reinitializeEditableInputs,
} from "./components/markdown/streamdown_markdown.js";
import { highlight, showQuiz } from "./components/highlight/highlight.js";
import {
  alert,
  ANSWER_IN_PROGRESS,
  scrollToBottom,
  scrollToTopSmooth,
  assignUniqueIdsToElementAndChildren,
  add_copy_paste_share_buttons,
  make_links_load_new_page,
  assignAndTrackUniqueIds,
  updateCloneAttributes,
  insertDiagramElements,
  removeSkeletonLoaders,
  insertAtProportionalPoints,
  injectOfflineWarning,
  extractQuestion,
} from "./libs/utils/utils.js";
import {
  SYSTEM_PROMPT_ORIG,
  QUERYAGENTPROCESS,
  PROGRESSREPORTAGENTPROCESS,
  GENERALAGENTPROCESS,
  QUIZAGENTPROCESS,
  getConfigs,
  NO_QUIZZES_MESSAGE,
  NO_NEW_QUIZZES_MESSAGE,
  OFFLINE_PROCESS,
} from "../configs/client.config.js";
import { query_agent } from "./libs/agents/chat_agent_yield.js";
import { query_agent_groq_serverless } from "./libs/agents/chat_agent_json_serverless.js";
import { ini_quiz, reinitializeQuizButtons } from "./components/quiz/load_quiz.js";
import { SettingsManager, setupModal } from "./components/settings/settings.js";
import {
  loadChat,
  retrieveRecentIDFromLocal,
  saveOpenChat,
  clearMessageContainer,
} from "./libs/utils/save_chats.js";
import { get_message_element, get_reference_buttons } from "./libs/messaging/messages.js";
import {
  injectProgress,
  addProgress,
  removeElementById,
  showProgressItem,
  toggleProgress,
} from "./components/progress/progress.js";
import { validQuiz } from "./components/quiz/validation.js";
import { createQuiz } from "./components/quiz/backupQuiz.js";
import { injectFeedback, openFeedback } from "./components/feedback/openFeedback.js";
import { showHelpModal } from "./components/help_modal/showHelpModal.js";
import { replaceElementsWithErrorNotice } from "./libs/utils/cleanup.js";
import { getThemeManager } from "./libs/utils/theme-manager.js";
import { injectSvgButtons, indexPageSections } from "./components/quizBtns/injectQuizBtn.js";
import { initStatsDisplay } from "./components/quiz/showQuizStats.js";
import { parseNavigation } from "./components/quiz/navParser.js";
import { highlight_click } from "./components/highlight_menu/send_text_highlight.js";
import { insertContextButton } from "./components/highlight_menu/context-button.js";
import { initializeMenuSlide, shortcutKeys, menu_slide_on } from "./components/menu/open_close_menu.js";
import { get_text_ref } from "./components/quizBtns/create_text_ref.js";
import { setupAtMentions } from "./components/quizBtns/smartInput.js";
import { initializeAllMessageButtons } from "./components/settings/copy_download.js";
import {
  precomputeParagraphFingerprints,
  findSimilarParagraphsNonBlocking,
} from "./libs/agents/fuzzy_match.js";
import { injectLoad_chats, setupModal_loadchats } from "./components/settings/previous_conversations.js";
import { MessageObserver } from "./libs/utils/observers/message_observer.js";
import { initKnowledgeGraph } from "./components/visualizations/KnowledgeGraph.js";
import { fillPromptTemplate } from "./libs/utils/prompt_templater.js";
import {
  tryMultipleProvidersStream,
  tryMultipleProvidersSingle,
  currentService,
} from "./libs/agents/cloudflareAgent.js";
import { renderMermaidDiagram, renderMermaidFlow } from "./libs/diagram/mermaid.js";
import { initializeSocratiqDB, setDBInstance, verifyStores, getDBInstance } from "./libs/utils/indexDb.js";
import { SpacedRepetitionModal } from "./components/spaced_repetition/spaced-repetition-modal-handler.js";
import { initializeImageZoom } from "./components/img_modals/imageModal.js";
import { initializeOnboarding } from "./components/onboarding/socratiq-onboarding.js";
import { enableTooltip } from "./components/tooltip/tooltip.js";
import { reinitializeButtonListeners } from "./components/quiz/create_quiz_button_grp.js";
import { extractTOCWithDebug, getTOCFromChapterMap, shouldExtractTOC } from "./libs/utils/tocExtractor.js";
import { reportPDF } from "./reports/reading-pdf.js";

const loaderMarkdown = `::: loader
:::
`;
let token;
let getConfig_explain = getConfigs("explain");
let getConfig_quiz = getConfigs("quiz");
let getConfig_query = getConfigs("query");
let getConfig_progress_report = getConfigs("progress_report");
let getConfig_summative = getConfigs("summative");
let getConfig_mermaid = getConfigs("mermaid_diagram");
let accumulatedResponse = "";
let shadowRoot;

let SYSTEM_PROMPT = SYSTEM_PROMPT_ORIG;
let llm_model;
let tempQuizTitle = "";

let mermaidCache = new Map();
const diagramElementMap = new Map();

let dbInstance = null;

async function initializeDatabase() {
  // indexDb.js handles schema upgrades. Do not clear the database when a setting
  // changes, or readers lose their saved chats, quizzes and flashcards.
  dbInstance = await initializeSocratiqDB();
  setDBInstance(dbInstance);
  await verifyStores();
  return dbInstance;
}

// main() runs once. Calls made while it is starting share one promise.
let mainExecuted = false;
let toggleInitialized = false;
let initializationPromise = null;
const embeddedMode = window.__SOCRATIQ_EMBEDDED__ === true;
let embeddedVisible = false;
let listenersInitialized = false;

// Opening Study tools from the reader never sets or clears the standalone cookie.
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
    menu_slide_on(shadowRoot, true);
    embeddedVisible = true;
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
    const host = document.getElementById("widget-chat-container");
    if (host) host.hidden = true;
    if (embeddedVisible) {
      embeddedVisible = false;
      window.dispatchEvent(new CustomEvent("socratiq:close"));
    }
  },
};
if (embeddedMode) {
  window.SocratiqStudy = studyAPI;
  window.SocratiQStudyTools = studyAPI;
}

function showSocratiqLoader() {
  const loader = document.createElement("div");
  loader.id = "socratiq-init-loader";
  loader.style.cssText = `
    position: fixed;
    top: 0;
    left: 0;
    width: 100%;
    height: 100%;
    background: rgba(255, 255, 255, 0.8);
    display: flex;
    flex-direction: column;
    justify-content: center;
    align-items: center;
    z-index: 999999;
    font-family: Inter, system-ui, -apple-system, sans-serif;
  `;

  const spinner = document.createElement("div");
  spinner.style.cssText = `
    width: 50px;
    height: 50px;
    border: 5px solid #f3f3f3;
    border-top: 5px solid var(--socratiq-accent, #8e1537);
    border-radius: 50%;
    animation: socratiq-spin 1s linear infinite;
    margin-bottom: 20px;
  `;

  const style = document.createElement("style");
  style.textContent = `
    @keyframes socratiq-spin {
      0% { transform: rotate(0deg); }
      100% { transform: rotate(360deg); }
    }
  `;
  document.head.appendChild(style);

  const text = document.createElement("div");
  text.textContent = "Initializing SocratiQ...";
  text.style.cssText = `
    font-size: 18px;
    font-weight: 600;
    color: #1f2328;
  `;

  loader.appendChild(spinner);
  loader.appendChild(text);
  document.body.appendChild(loader);
}

function hideSocratiqLoader() {
  const loader = document.querySelector("#socratiq-init-loader");
  if (loader) {
    loader.remove();
  }
}

async function main(isReEntry = false) {
  if (mainExecuted) return;
  if (initializationPromise) return initializationPromise;
  if (!embeddedMode) {
    initializeSocratiqToggle();
    if (!checkWidgetAccess()) return;
  }
  initializationPromise = initializeApplication(isReEntry);
  try {
    await initializationPromise;
    mainExecuted = true;
  } finally {
    initializationPromise = null;
  }
}

async function initializeApplication(isReEntry) {
  try {
    if (isReEntry) showSocratiqLoader();
    await initializeDatabase();


    setTimeout(async () => {
      try {
        const db = await getDBInstance();
        if (!db) {
          console.error("The table of contents needs the database, which is not ready.");
          return;
        }

        const currentUrl = getCurrentPageUrl();
        const shouldExtract = await shouldExtractTOC(currentUrl);

        if (shouldExtract) {
          await extractTOCWithDebug();
        } else {
          const existingTOC = await getTOCFromChapterMap(currentUrl);
          if (existingTOC) {
            window.pageTOC = existingTOC.tocData;
          }
        }
      } catch (error) {
        console.error("Could not check the saved table of contents:", error);
        try {
          await extractTOCWithDebug();
        } catch (fallbackError) {
          console.error("Could not read the table of contents:", fallbackError);
        }
      }
    }, 500);
    const params = new URLSearchParams(embeddedMode ? "" : window.location.search);
    const x = params.get("x");
    const y = params.get("y");
    const scrollTo = params.get("scroll-to");

    window.scrollParams = { x, y, scrollTo };

    if (document.readyState === "loading") {
      await new Promise(resolve => document.addEventListener("DOMContentLoaded", resolve, { once: true }));
    }
    await inject();
  } catch (error) {
    document.getElementById("widget-chat-container")?.remove();
    shadowRoot = null;
    console.error("Failed to initialize application:", error);
    throw error;
  } finally {
    if (isReEntry) hideSocratiqLoader();
  }
}

if (!embeddedMode) main().catch(() => {});

function initializeSocratiqToggle() {
  if (toggleInitialized) return;
  toggleInitialized = true;
  // Returns false while the page has no toggle button yet.
  const setupButton = () => {
    const toggleButton = document.querySelector("#socratiq-toggle");

    if (!toggleButton) {
      return false;
    }

    if (checkWidgetAccess()) {
      toggleButton.classList.add("on");
    } else {
      toggleButton.classList.remove("on");
    }

    toggleButton.addEventListener("click", () => {
      // The page's own click handler changes the button first; read its state afterward.
      setTimeout(() => {
        const isEnabled = toggleButton.classList.contains("on") || toggleButton.textContent.toLowerCase().includes("on");

        if (isEnabled) {
          document.cookie =
            "socratiq=true; path=/; max-age=" + 60 * 60 * 24 * 365;

          if (!localStorage.getItem('current_chapter')) {
              localStorage.setItem('current_chapter', JSON.stringify({
                  chapter: 0,
                  title: "Introduction",
                  is_current: 1
              }));
          }

          const existingHost = document.querySelector("#widget-chat-container");
          if (existingHost) {
            existingHost.hidden = false;
          } else {
            main(true).catch(() => {});
          }
        } else {
          document.cookie = "socratiq=true; path=/; max-age=0";
          const widgetContainer = document.querySelector(
            "#widget-chat-container"
          );
          if (widgetContainer) {
            widgetContainer.hidden = true;
          }
        }
      }, 100);
    });

    return true;
  };

  if (!setupButton()) {
    if (document.readyState === "loading") {
      document.addEventListener("DOMContentLoaded", setupButton);
    } else {
      let attempts = 0;
      const checkInterval = setInterval(() => {
        attempts++;
        if (setupButton() || attempts >= 5) {
          clearInterval(checkInterval);
        }
      }, 1000);
    }
  }
}

function checkWidgetAccess() {
  if (embeddedMode) return true;
  const params = new URLSearchParams(window.location.search);

  const widgetAccess = params.get("widget_access");
  const socratiqAccess = params.get("socratiq");

  // The address wins over the cookie. True is remembered for a year, and false
  // deletes the cookie.
  if (widgetAccess === "true" || socratiqAccess === "true") {
    document.cookie = "socratiq=true; path=/; max-age=" + 60 * 60 * 24 * 365;
    return true;
  } else if (widgetAccess === "false" || socratiqAccess === "false") {
    document.cookie = "socratiq=true; path=/; max-age=0";
    return false;
  }

  const cookies = document.cookie.split("; ");
  return cookies.some((cookie) => cookie.trim().startsWith("socratiq=true"));
}

async function inject() {
  try {
    const hostElement = document.createElement("div");
    hostElement.id = "widget-chat-container";
    hostElement.hidden = embeddedMode;
    hostElement.style.position = "fixed";
    hostElement.style.zIndex = "9999";
    document.body.appendChild(hostElement);
    shadowRoot = hostElement.attachShadow({ mode: "open" });

    const styleElement = document.createElement("style");

    styleElement.textContent = `
      ${styles}
    `;

    shadowRoot.appendChild(styleElement);

    shadowRoot.innerHTML += htmlContent;
    precomputeParagraphFingerprints();
    new MessageObserver(shadowRoot);
    setListeners();
    // Despite its name, highlight only sets up the message box in Study tools.
    highlight(shadowRoot);
    initiateMarkdown(shadowRoot);
    setupModal(shadowRoot);
    if (embeddedMode) {
      shadowRoot.getElementById("toggleButton").style.display = "none";
      const closeStudyButton = document.createElement("button");
      closeStudyButton.id = "socratiq-study-close";
      closeStudyButton.type = "button";
      closeStudyButton.className = "w-9 h-9 min-w-[38px] min-h-[38px] inline-flex items-center justify-center";
      closeStudyButton.setAttribute("aria-label", "Close study tools");
      closeStudyButton.title = "Return to reading";
      closeStudyButton.textContent = "×";
      closeStudyButton.style.cssText = "font-size:24px;line-height:24px;width:38px;height:38px;min-width:38px;min-height:38px;color:inherit;cursor:pointer;flex-shrink:0";
      closeStudyButton.addEventListener("click", () => studyAPI.close());
      shadowRoot.querySelector("#text-selection-menu h2")?.parentElement.appendChild(closeStudyButton);
      // Escape closes one thing at a time: the first open dialog or menu in this list,
      // and Study tools only when none is open.
      document.addEventListener(
        "keydown",
        (e) => {
          if (e.key !== "Escape" || !embeddedMode || hostElement.hidden ||
              document.querySelector("dialog[data-sq-ui][open]")) return;
          const overlaySelectors = [
            "#cardReviewModal",
            "#deckCreationModal",
            "#searchModal",
            "#editCardModal",
            ".format-dialog-overlay",
            "#modal1",
            "#helpModalContainer",
            "#helpModalOverlay",
            "#myModal",
            "#quizModal",
            "#conversationHistoryModal",
            "#load_chats #popover-container",
            ".image-modal-overlay",
            "#socratiq-meditation-modal",
            ".stats-modal",
            "#socratiq-knowledge-graph-modal",
            "#spacedRepetitionModal",
            "#context-menu",
            ".at-mentions-dropup",
          ];
          const isVisibleOverlay = (el) => {
            if (!el || el.hidden || el.classList.contains("hidden")) return false;
            const style = window.getComputedStyle(el);
            if (style.display === "none" || style.visibility === "hidden" || style.opacity === "0") {
              return false;
            }
            const rect = el.getBoundingClientRect();
            return rect.width > 2 && rect.height > 2;
          };
          let openOverlay = null;
          for (const selector of overlaySelectors) {
            const match = Array.from(shadowRoot.querySelectorAll(selector)).find(isVisibleOverlay);
            if (match) {
              openOverlay = match;
              break;
            }
          }
          if (openOverlay) {
            e.preventDefault();
            e.stopPropagation();
            if (openOverlay.id === "context-menu") {
              openOverlay.classList.remove("show", "open", "active", "hidden");
              openOverlay.style.display = "none";
              return;
            }
            if (openOverlay.classList.contains("at-mentions-dropup")) {
              openOverlay.classList.remove("show", "open", "active");
              openOverlay.classList.add("hidden");
              openOverlay.style.display = "";
              return;
            }
            if (openOverlay.id === "spacedRepetitionModal") {
              openOverlay.classList.add("hidden");
              openOverlay.classList.remove("open", "show", "active");
              openOverlay.style.display = "none";
              return;
            }
            const closeBtn =
              openOverlay.id === "socratiq-knowledge-graph-modal"
                ? openOverlay.querySelector(":scope > div > button")
                : openOverlay.querySelector(
                    "#close-btn, #close-btn2, #closeModal, #close-quiz-modal, #closeModal_sr, #closeButtonHelpModal, #closeHelpModal, #closeQuizModal, #closeReviewModal, #closeDeckModal, #closeSearchModal, #closeEditModal, .close-button, .close-modal, .modal-close, [data-close-modal], .close-modal-btn, .close"
                  );
            if (closeBtn && typeof closeBtn.click === "function") {
              closeBtn.click();
            }
            openOverlay.classList.remove("show", "open", "active");
            openOverlay.classList.add("hidden");
            openOverlay.style.display = "none";
            if (openOverlay.id === "modal1") {
              const settingsOverlay = shadowRoot.querySelector(".settings-modal-overlay");
              if (settingsOverlay) settingsOverlay.style.display = "none";
            }
            document.body.style.overflow = "";
            return;
          }
          e.preventDefault();
          studyAPI.close();
        },
        true
      );
    } else {
      initializeMenuSlide(shadowRoot);
    }
    parseNavigation();

    injectFeedback(shadowRoot);
    openFeedback(shadowRoot);
    const settingsManager = new SettingsManager(shadowRoot);
    settingsManager.init();
    SYSTEM_PROMPT = settingsManager.generateSystemPrompt();
    await loadContentAndRetrieveDetails(shadowRoot);
    showHelpModal(shadowRoot);
    // The flashcard window uses this same theme manager.
    shadowRoot.themeManager = getThemeManager(shadowRoot);

    if (embeddedMode) indexPageSections();
    else injectSvgButtons(shadowRoot);
    get_text_ref();
    initStatsDisplay(shadowRoot);
    if (!embeddedMode) {
      highlight_click(shadowRoot);
    }
    insertContextButton(shadowRoot);
    if (!embeddedMode) shortcutKeys(shadowRoot);
    setupAtMentions(shadowRoot);
    ensureButtonsInitialized();
    injectLoad_chats(shadowRoot);
    setupModal_loadchats(shadowRoot);
    initKnowledgeGraph(shadowRoot);

    SpacedRepetitionModal.initialize(shadowRoot);
    initializeImageZoom(shadowRoot);
    if (!embeddedMode) initializeOnboarding(shadowRoot);

    addToolTips();

    handleScrollToElement();
  } catch (error) {
    throw error;
  }
}

function addToolTips() {
  const spacedRepBtn = shadowRoot.querySelector('#spaced-repetition-btn');
  const newChatBtn = shadowRoot.querySelector('#new-chat-btn');
  enableTooltip(spacedRepBtn, "Create flashcards", shadowRoot);
  enableTooltip(newChatBtn, "Start a new chat", shadowRoot);
}

// Remove the query, so a reload or a copied link does not scroll again. This also
// removes any #fragment.
function normalizeUrlAfterScroll() {
  setTimeout(() => {
    const currentUrl = window.location.href;
    const cleanUrl = window.location.pathname;

    if (currentUrl.includes('?')) {
      window.history.replaceState({}, '', cleanUrl);
    }
  }, 10);
}

// Scroll to the place a link asked for: ?x=&y= is a position, ?scroll-to= a paragraph ID.
// Paragraph IDs are added while the page loads, so look for one several times.
function handleScrollToElement() {
  if (!window.scrollParams) {
    return;
  }

  const { x, y, scrollTo } = window.scrollParams;

  if (x && y) {
    window.scrollTo(parseInt(x, 10), parseInt(y, 10));

    normalizeUrlAfterScroll();

    return;
  }

  if (scrollTo) {
    const attemptScroll = (attempts = 0, maxAttempts = 15) => {
      const escapedScrollTo = typeof CSS !== "undefined" && CSS.escape ? CSS.escape(String(scrollTo)) : String(scrollTo);
      const targetElement = document.querySelector(`[data-fuzzy-id="${escapedScrollTo}"]`);

      if (targetElement) {
        targetElement.scrollIntoView({
          behavior: 'smooth',
          block: 'center'
        });

        normalizeUrlAfterScroll();

        return;
      }

      if (attempts < maxAttempts) {
        setTimeout(() => attemptScroll(attempts + 1, maxAttempts), 10);
      } else {
        console.warn(`Could not find element with ID: ${scrollTo} after ${maxAttempts} attempts`);
        // Older links may hold an element ID, a name or a class instead.
        const byId = document.getElementById(scrollTo);
        const fallbackElement =
          byId ||
          document.querySelector(`[name="${escapedScrollTo}"]`) ||
          document.querySelector(`.${escapedScrollTo}`);
        if (fallbackElement) {
          fallbackElement.scrollIntoView({
            behavior: 'smooth',
            block: 'center'
          });

          normalizeUrlAfterScroll();

          return;
        }

        console.warn(`No element found with any selector for: ${scrollTo}`);
      }
    };

    attemptScroll();
  }
}

function ensureButtonsInitialized() {
  initializeAllMessageButtons(shadowRoot);

  // Again after a second, for messages that were still rendering.
  setTimeout(() => {
    initializeAllMessageButtons(shadowRoot);
  }, 1000);
}

async function loadContentAndRetrieveDetails(shadowEle) {
  let lastSavedID;
  try {
    lastSavedID = retrieveRecentIDFromLocal();

    if (lastSavedID !== null) {
      await loadChat(shadowEle, lastSavedID)
        .then(() => {
          reinitializeQuizButtons(shadowRoot);
          initializeAllMessageButtons(shadowRoot);
          reinitializeEditableInputs(shadowRoot);
          reinitializeButtonListeners(shadowRoot);
        })
        .catch((error) => console.error("Error loading chat:", error));
    }
  } catch (error) {
    console.error("Failed to load content:", error);
  }

  await new Promise((resolve) => setTimeout(resolve, 1000));

  // A share link carries the message in the address.
  const params = new URLSearchParams(window.location.search);
  const sharedContent = params.get("shared_messages");

  if (sharedContent) {
    try {
      window.history.replaceState({}, "", window.location.pathname);

      const decodedContent = JSON.parse(decodeURIComponent(sharedContent));

      appendNewMessage(decodedContent.markdown);

      await new Promise((resolve) => setTimeout(resolve, 500));

      menu_slide_on(shadowRoot, true);
      scrollToBottom(shadowRoot);
    } catch (error) {
      console.error("Error handling shared message:", error);
      alert(shadowRoot, "Failed to load shared message", "error");
    }
  }
}

// Returns the text to copy or save for an answer that stopped early, with a note
// that says so. The note goes before %%%, where the follow-up questions start.
function withIncompleteNote(answer, message) {
  const end = answer.includes("%%%") ? answer.indexOf("%%%") : answer.length;
  return `${answer.slice(0, end)}\n\n> ${message}\n\n---\n---\n---\n${answer.slice(end)}`;
}

// On screen the note is added after rendering, because Markdown that stops
// halfway, such as an open link or image, can swallow text that follows it.
async function showIncompleteAnswer(answer, message, clone, userInput) {
  await updateMarkdownPreview(answer, clone, 0, '', userInput);
  const note = document.createElement("blockquote");
  note.textContent = message;
  clone.querySelector(".streamdown-wrapper")?.append(note);
}

// One answer at a time writes to a message. The lock is a property, so it is
// never saved with the chat, and an older answer cannot release a newer one.
function lockMessage(message) {
  const lock = message.answering = {};
  return () => { if (message.answering === lock) message.answering = null; };
}

async function handleGeneralAction(
  text,
  links = ["https://mlsysbook.ai/"],
  ele = "",
  tempDifficultyLevel,
  isDiagram = false,
  understanding = 3,
  power_up = 3
) {
  getConfig_explain.set_field("quote", "");
  getConfig_explain.set_field("understanding", understanding);
  getConfig_explain.set_field("power_up", power_up);
  let prompt = text; //getConfig_explain.get_field("prompt");

  if (tempDifficultyLevel) {
    prompt = `${tempDifficultyLevel} \n\n ${prompt}`;

    getConfig_explain.set_field(
      "prompt",
      prompt +
        " For important keywords or phrases with wikipedia pages, you can surround them with double slashes. For example '\\machine learning\\'. At the end of your response, place '%%%' 3 percent signs, and then write 2 to 3 followup questions that the user might ask to expand their knowledge."
    );
  } else {
    getConfig_explain.set_field(
      "prompt",
      SYSTEM_PROMPT +
        " " +
        prompt +
        " For important keywords or phrases with wikipedia pages, you can surround them with double slashes. For example '\\machine learning\\'. At the end of your response, place '%%%' 3 percent signs, and then write 2 to 3 followup questions that the user might ask to expand their knowledge."
    );
  }

  const params = getConfig_explain.return_all_fields();
  params.model = llm_model;

  let accumulatedResponse = "";

  const clone = get_message_element(shadowRoot, "ai");
  updateCloneAttributes(clone, text, "general");

  const progress = injectProgress(clone);
  addProgress(GENERALAGENTPROCESS, progress);
  let progressCount = 0;
  showProgressItem(progress, progressCount);

  updateMarkdownPreview(accumulatedResponse + loaderMarkdown, clone);

  progressCount += 1;
  showProgressItem(progress, progressCount);

  progressCount += 1;
  showProgressItem(progress, progressCount);

  const userInput = extractQuestion(text);
  const unlock = lockMessage(clone);

  try {
    for await (let chunk of query_agent(params, token)) {
      accumulatedResponse += chunk;
      updateMarkdownPreview(accumulatedResponse, clone, 0, '', userInput);
    }

    accumulatedResponse += "\n\n---\n---\n---\n\n";
  } catch (error) {
    console.error("Error processing streamed response:", error);
    if (error.incomplete) {
      await showIncompleteAnswer(accumulatedResponse, error.message, clone, userInput);
      accumulatedResponse = withIncompleteNote(accumulatedResponse, error.message);
      alert(shadowRoot, error.message, "error");
    } else {
      accumulatedResponse += "\n\n---\n---\n---\n\n";
      alert(shadowRoot, error + ". Please try again.", "error");
    }
  }
  try {
    progressCount += 1;
    showProgressItem(progress, progressCount);
    const ref_buttons_container = get_reference_buttons(shadowRoot, clone, []);
    add_copy_paste_share_buttons(
      shadowRoot,
      clone,
      ref_buttons_container,
      accumulatedResponse
    );

    removeElementById(clone, "progress");

    assignUniqueIdsToElementAndChildren(clone);
    if (!ele) scrollToTopSmooth(shadowRoot);
    replaceElementsWithErrorNotice("skeleton-loader", shadowRoot);
  } finally {
    unlock();
  }
  await saveChatHistory();
}

function appendNewMessage(text) {
  const clone = get_message_element(shadowRoot, "ai");

  const formattedContent = formatSharedContent(text);

  updateMarkdownPreview(formattedContent, clone);

  const ref_buttons_container = get_reference_buttons(shadowRoot, clone, []);
  add_copy_paste_share_buttons(
    shadowRoot,
    clone,
    ref_buttons_container,
    formattedContent
  );

  removeElementById(clone, "progress");
  assignUniqueIdsToElementAndChildren(clone);
  make_links_load_new_page(clone);
  menu_slide_on(shadowRoot, true);
  scrollToBottom(shadowRoot);
  replaceElementsWithErrorNotice("skeleton-loader", shadowRoot);

  saveChatHistory();
}

function formatSharedContent(text) {
  // Older shared messages can contain this leaked style sheet as text.
  const cleanedText = text.replace(
    /ul,\s*ol\s*{\s*list-style-position:\s*outside\s*!important;\s*}\s*ul\s*{\s*list-style-type:\s*disc;\s*}\s*p\s*{\s*margin-bottom:\s*1\.5em;\s*}/g,
    ""
  );

  const currentDate = new Date().toLocaleDateString("en-US", {
    year: "numeric",
    month: "long",
    day: "numeric",
    hour: "2-digit",
    minute: "2-digit",
  });

  return `
::: info Shared Content
*Shared on ${currentDate}*
:::

${cleanedText}

---
`;
}

async function handleQueryActionStream(
  text,
  fromRightClickMenu = false,
  ele = "",
  tempDifficultyLevel,
  diagramId = ""
) {
  accumulatedResponse = "";
  let clone = get_message_element(shadowRoot, "ai", ele);

  // A repeated request reuses its message, so reset that message to the template.
  if (ele) {
    const templateMessage = shadowRoot.querySelector(
      "#bag-of-stuff #ai-message"
    );

    if (!templateMessage) {
      console.error("Could not find the AI message template");
      return;
    }

    const templateContent = templateMessage.cloneNode(true);

    clone.innerHTML = "";
    while (templateContent.firstChild) {
      clone.appendChild(templateContent.firstChild);
    }
  }

  updateCloneAttributes(clone, text, "query");

  const progress = injectProgress(clone);

  addProgress(QUERYAGENTPROCESS, progress);
  let progressCount = 0;

  showProgressItem(progress, progressCount);


  updateMarkdownPreview(loaderMarkdown, clone);
  if (!ele) scrollToTopSmooth(shadowRoot);

  let relatedConversations = [];

  progressCount += 1;
  showProgressItem(progress, progressCount);

  let new_ans = "";

  let prompt = getConfig_query.get_field("prompt");
  let messages = relatedConversations;
  let newprompt;

  const relevantParagraphs = await findSimilarParagraphsNonBlocking(text, 3);

  let backgroundContext = "";
  if (relevantParagraphs.length > 0) {
    backgroundContext = relevantParagraphs.map((match, index) => {
      const refId = `ref-${index + 1}`;
      const paragraphId = match.selector.match(/data-fuzzy-id="([^"]+)"/)?.[1] || 'unknown-id';
      return `[${refId}] (id=${paragraphId}:url=${getCurrentPageUrl()}) ${match.text}`;
    }).join('\n\n');
  } else {
    backgroundContext = "No relevant content found on current page.";
  }

  const enhancedPrompt = prompt.replace('{{background_context}}', backgroundContext);

  if (tempDifficultyLevel) {
    newprompt = `${tempDifficultyLevel} \n\n ${SYSTEM_PROMPT} \n\n QUESTION: ${text} \n\n ${enhancedPrompt}`;
  } else {
    newprompt = `${SYSTEM_PROMPT} \n\n QUESTION: ${text} \n\n ${enhancedPrompt}`;
  }

  const params = { prompt: newprompt, messages };
  params.model = llm_model;

  progressCount += 1;
  showProgressItem(progress, progressCount);

  let count = 0;

  progressCount += 1;
  showProgressItem(progress, progressCount);

  const unlock = lockMessage(clone);
  try {
    for await (let chunk of query_agent(params, token, true, true)) {
      if (count === 0) {
        progressCount += 1;
        showProgressItem(progress, progressCount);
      }
      count += 1;
      new_ans += chunk;
      updateMarkdownPreview(new_ans, clone, 0, '', text);
    }

    const ref_buttons_container = get_reference_buttons(shadowRoot, clone, []);

    add_copy_paste_share_buttons(
      shadowRoot,
      clone,
      ref_buttons_container,
      new_ans
    );

    await removeElementById(clone, "progress");

    const idsTracked = assignAndTrackUniqueIds(clone, ["markdown-preview"]);

    // The answer and its diagram are requested together, and either can finish first.
    // A diagram that is ready waits in mermaidCache. An answer that is ready waits in
    // diagramElementMap, and handleMermaidDiagramAction adds the diagram to it.
    if (diagramId) {
      const diagramData = mermaidCache.get(diagramId);
      if (diagramData?.failed) {
        mermaidCache.delete(diagramId);
      } else if (diagramData) {
        const updatedContent = `${new_ans}\n\n### Diagram:\n\n`;

        accumulatedResponse = updatedContent;

        await updateMarkdownPreview(accumulatedResponse, clone, 0, idsTracked[0], text);

        const messageContent = `
          ${diagramData.result}
        `;

        insertDiagramElements(messageContent, clone);

        mermaidCache.delete(diagramId);
      } else {
        console.warn(`No diagram found in cache for ID: ${diagramId}`);

        const tempAccumulatedResponse =
          new_ans +
          "\n\n ### Diagram: \n" +
          loaderMarkdown +
          "\n\n---\n---\n---\n";

        await updateMarkdownPreview(tempAccumulatedResponse, clone, 0, idsTracked[0], text);

        // The diagram may have arrived, or failed, during that render.
        const late = mermaidCache.get(diagramId);
        if (late) {
          removeSkeletonLoaders(clone);
          if (!late.failed) insertDiagramElements(late.result, clone);
          mermaidCache.delete(diagramId);
        } else {
          diagramElementMap.set(diagramId, {
            clone: clone,
            previewId: idsTracked[0],
            text: accumulatedResponse,
            timestamp: Date.now(),
          });
        }
      }
    }

    accumulatedResponse = new_ans + "\n\n---\n---\n---\n";

    if (!ele) scrollToTopSmooth(shadowRoot);

    if (!diagramId) {
      replaceElementsWithErrorNotice("skeleton-loader", shadowRoot);
    }
    // Saving waits two seconds. A resend need not, and a failed save must not
    // replace this answer, or a newer one, with the offline message.
    unlock();
    await saveChatHistory().catch(error => console.error("Could not save the chat:", error));
  } catch (error) {
    console.error("Error processing streamed response:", error);
    if (error.incomplete) {
      // The connection worked, so keep what arrived instead of going offline.
      const partial = withIncompleteNote(new_ans, error.message);
      alert(shadowRoot, error.message, "error");
      await showIncompleteAnswer(new_ans, error.message, clone, text);
      add_copy_paste_share_buttons(shadowRoot, clone, get_reference_buttons(shadowRoot, clone, []), partial);
      await removeElementById(clone, "progress");
      assignAndTrackUniqueIds(clone, ["markdown-preview"]);
      unlock();
      await saveChatHistory().catch(error => console.error("Could not save the chat:", error));
      return;
    }
    alert(shadowRoot, error + ". Network error.", "error");

    await handleOfflineResponse(text, clone, unlock);
  } finally {
    unlock();
  }
}

async function handleProgressReport(text, xyChart, quadrantChart, ele = "") {
  try {
    const dbManager = await getDBInstance();
    if (!dbManager || !dbManager.db) {
      throw new Error("Database not properly initialized");
    }

    accumulatedResponse = "";
    let clone = get_message_element(shadowRoot, "ai", ele);

    updateCloneAttributes(clone, text, "query");

    let lastReport;
    try {
      lastReport = await dbManager.getLatest("progressReports");
    } catch (error) {
      console.error("Error getting latest report:", error);
      lastReport = null;
    }

    const progress = injectProgress(clone);
    addProgress(PROGRESSREPORTAGENTPROCESS, progress);

    let progressCount = 0;
    showProgressItem(progress, progressCount);


    updateMarkdownPreview(loaderMarkdown, clone);
    if (!ele) scrollToTopSmooth(shadowRoot);

    progressCount += 1;
    showProgressItem(progress, progressCount);

    let new_ans = "";

    if (text.includes("No new quiz attempts since last report")) {
      updateMarkdownPreview(NO_NEW_QUIZZES_MESSAGE, clone);
      new_ans = NO_NEW_QUIZZES_MESSAGE;
    } else if (
      text.includes("It looks like you haven't taken any quizzes yet!")
    ) {
      updateMarkdownPreview(NO_QUIZZES_MESSAGE, clone);
      new_ans = NO_QUIZZES_MESSAGE;
    } else {
      let prompt = getConfig_progress_report.get_field("prompt");
      prompt = fillPromptTemplate(prompt, {
        progress_report: text,
        previous_evaluation:
          lastReport?.content || "This is your first progress report.",
      });

      let messages = [];
      let newprompt = `${SYSTEM_PROMPT} \n\n ${prompt}`;

      const params = { prompt: newprompt, messages };
      params.model = llm_model;

      progressCount += 1;
      showProgressItem(progress, progressCount);

      let count = 0;

      progressCount += 1;
      showProgressItem(progress, progressCount);

      try {
        for await (let chunk of tryMultipleProvidersStream(
          params,
          token,
          true
        )) {
          if (count === 0) {
            progressCount += 1;
            showProgressItem(progress, progressCount);
          }
          count += 1;
          new_ans += chunk;

          updateMarkdownPreview(new_ans, clone);
        }

        const reportData = {
          id: Date.now(),
          date: new Date().toISOString(),
          content: new_ans,
          originalText: text,
          metadata: {
            model: llm_model,
            timestamp: Date.now(),
          },
        };

        await dbManager.add("progressReports", reportData);
      } catch (error) {
        console.error("Error processing streamed response:", error);
        updateMarkdownPreview(new_ans || "The progress report could not be generated. Please try again.", clone);
        alert(shadowRoot, error + ". Please try again.", "error");
      }
    }

    const markdownContainer = clone.querySelector(
      ".markdown-preview-container"
    );

    if (markdownContainer && xyChart && quadrantChart) {
      const xyChartResult = await createXYChart(xyChart);
      const quadrantChartResult = await createQuadrantChart(quadrantChart);

      if (xyChartResult.success && quadrantChartResult.success) {
        insertAtProportionalPoints(
          markdownContainer,
          xyChartResult.element,
          quadrantChartResult.element
        );
      }
    }

    accumulatedResponse = new_ans + "\n\n---\n---\n---\n";
    const ref_buttons_container = get_reference_buttons(shadowRoot, clone, []);

    add_copy_paste_share_buttons(
      shadowRoot,
      clone,
      ref_buttons_container,
      accumulatedResponse
    );

    await removeElementById(clone, "progress");

    assignUniqueIdsToElementAndChildren(clone);
    if (!ele) scrollToTopSmooth(shadowRoot);
    replaceElementsWithErrorNotice("skeleton-loader", shadowRoot);
    await saveChatHistory();
  } catch (error) {
    console.error("Error in handleProgressReport:", error);
    alert(
      shadowRoot,
      "An error occurred while processing the progress report",
      "error"
    );
  }
}

async function createXYChart(data) {
  try {
    const result = await renderMermaidDiagram(data);

    if (result.success) {
      const container = document.createElement("div");
      container.className = "chart-container xy-chart";
      container.style.cssText = `
        margin: 1.5rem 0;
        padding: 1rem;
        border-radius: 8px;
        background-color: #f8f9fa;
        border: 1px solid #e9ecef;
        width: 100%;
        max-width: 600px;
        min-height: 400px;
        display: flex;
        flex-direction: column;
        align-items: center;
      `;

      const title = document.createElement("h3");
      title.textContent = "Quiz Performance Trends";
      title.style.cssText = `
        margin-bottom: 1rem;
        font-weight: 600;
        color: #1f2937;
        width: 100%;
        text-align: center;
      `;
      container.appendChild(title);

      const chartWrapper = document.createElement("div");

      chartWrapper.style.cssText = `
        width: 100%;
        height: 350px;
        position: relative;
        display: flex;
        justify-content: center;
        align-items: center;
      `;

      const chart = result.element;
      chart.classList.add("zoomable-image");
      chart.classList.add("chart-svg");
      chart.style.cssText = `
        max-width: 100%;
        max-height: 100%;
        width: auto;
        height: auto;
      `;

      chartWrapper.appendChild(chart);
      container.appendChild(chartWrapper);

      return {
        success: true,
        element: container,
      };
    }

    throw new Error(result.error || "Failed to render XY chart");
  } catch (error) {
    console.error("Error in createXYChart:", error);
    return {
      success: false,
      error: error.message,
    };
  }
}

async function createQuadrantChart(data) {
  try {
    const result = await renderMermaidDiagram(data);

    if (result.success) {
      const container = document.createElement("div");
      container.className = "chart-container quadrant-chart";
      container.style.cssText = `
        margin: 1.5rem 0;
        padding: 1rem;
        border-radius: 8px;
        background-color: #f8f9fa;
        border: 1px solid #e9ecef;
        width: 100%;
        max-width: 600px;
        min-height: 400px;
        display: flex;
        flex-direction: column;
        align-items: center;
      `;

      const chartWrapper = document.createElement("div");
      chartWrapper.style.cssText = `
        width: 100%;
        height: 440px;
        position: relative;
        display: flex;
        justify-content: center;
        align-items: center;
      `;

      const chart = result.element;
      chart.classList.add("zoomable-image");
      chart.classList.add("chart-svg");
      chart.style.cssText = `
        max-width: 100%;
        max-height: 100%;
        width: auto;
        height: auto;
      `;

      chartWrapper.appendChild(chart);
      container.appendChild(chartWrapper);

      return {
        success: true,
        element: container,
      };
    }

    throw new Error(result.error || "Failed to render quadrant chart");
  } catch (error) {
    console.error("Error in createQuadrantChart:", error);
    return {
      success: false,
      error: error.message,
    };
  }
}

// The answer waiting for this diagram, unless its question was sent again since.
function takeWaitingAnswer(id) {
  const waiting = diagramElementMap.get(id);
  diagramElementMap.delete(id);
  return waiting?.clone.querySelector(`#${waiting.previewId}`) ? waiting : null;
}

async function handleMermaidDiagramAction(text, id) {
  try {
    const prompt = getConfig_mermaid.get_field("prompt") + "\n" + text;
    let response = "";

    const preferredOrder = [DEFAULT_PROVIDER];
    let lastError = null;

    for (const provider of preferredOrder) {
      try {
        response = await tryMultipleProvidersSingle({prompt, provider});

        const result = await renderMermaidFlow(response);

        if (result.success) {
          const messageContent = `${result.element.outerHTML}`;
          const answered = diagramElementMap.has(id);
          const storedData = takeWaitingAnswer(id);

          if (storedData) {
            removeSkeletonLoaders(storedData.clone);
            insertDiagramElements(messageContent, storedData.clone);
            await saveChatHistory().catch(error => console.error("Could not save the chat:", error));
          } else if (!answered) {
            mermaidCache.set(id, {
              code: result.code,
              content: messageContent,
              caption: result.caption,
              timestamp: Date.now(),
              result: result.element.outerHTML,
            });
          }

          return { success: true };
        }

        throw new Error(result.error || "Failed to render diagram");
      } catch (error) {
        lastError = error;
        continue;
      }
    }

    throw new Error(`All providers failed. Last error: ${lastError.message}`);
  } catch (error) {
    console.error("Error in handleMermaidDiagramAction:", error);
    // Do not leave the answer waiting for a diagram that will not come.
    if (diagramElementMap.has(id)) {
      const waiting = takeWaitingAnswer(id);
      if (waiting) {
        removeSkeletonLoaders(waiting.clone);
        await saveChatHistory().catch(error => console.error("Could not save the chat:", error));
      }
    } else mermaidCache.set(id, { failed: true, timestamp: Date.now() });
    return {
      success: false,
      error: error.message,
    };
  }
}

// A viewport summary is a model prompt. It includes labels, instructions and
// scroll metadata which must never become local fill-in-the-blank questions.
function quizPassage(text, sources) {
  if (!sources) return text;
  return sources
    .filter(source => !/^h[1-6]$/i.test(source.elementTag))
    .map(source => source.content?.trim())
    .filter(content => content && !content.endsWith('Content: Please visit this section to generate content.'))
    .join('\n\n');
}

async function generateQuiz(params, passage) {
  // Retry only generation. Re-rendering a failed submission or retrying an
  // entire chat action could duplicate a quiz or leave stale loading cards.
  // Only the service that was asked first may be asked again. The reader decides
  // whether to send the passage to, or pay for, a different one.
  const service = currentService();
  for (let attempt = 0; attempt < 3; attempt++) {
    if (attempt) await new Promise(resolve => setTimeout(resolve, 1000));
    if (currentService() !== service) break;
    try {
      const response = await query_agent_groq_serverless(params, token);
      const questions = Array.isArray(response) ? response : Object.values(response ?? {})[0];
      if (validQuiz(questions)) return {questions, offline: false};
    } catch (error) {
      // An unavailable provider leaves the captured passage usable offline.
      // A refused or cut-off answer was already paid for, so do not ask again.
      if (error.incomplete) break;
    }
  }
  const questions = passage ? createQuiz(passage) : [];
  return {questions, offline: true};
}

// Difficulty changes reuse the captured sources without persisting the full
// viewport metadata in chat history. The saved prompt is passage text only.
const quizCaptures = new WeakMap();

// The flashcard deck that was selected when Study tools loaded. New section
// quizzes carry its title as a label. The quiz history does not use it.
let selectedChapter = {};
setTimeout(() => {
  try {
    selectedChapter = JSON.parse(localStorage.getItem('current_chapter') || '{}');
  } catch (error) {
    console.error('Error loading chapter info:', error);
  }
}, 100);

async function handleQuizAction({text, title, ele, tempDifficultyLevel, type, context, contentWithSources}) {
  const summative = type === 'summative';
  const capture = quizCaptures.get(ele) ?? {context, sources: contentWithSources ?? context?.content?.sources};
  const passage = quizPassage(text, capture.sources);
  const config = summative ? getConfig_summative : getConfig_quiz;
  config.reset_fields();
  config.set_field('prompt', (tempDifficultyLevel || SYSTEM_PROMPT) + '\n\n' + config.get_field('prompt'));
  config.set_field('quote', text);
  const params = config.return_all_fields();
  const chapterInfo = selectedChapter || {};
  const chapterTitle = summative ? '' : 'Chapter ' + (chapterInfo.chapter || '1') + ': ' + (chapterInfo.title || 'UNKNOWN');
  if (!summative) {
    if (capture.context) params.context = capture.context;
    params.chapterId = chapterTitle;
    params.sectionId = title || chapterInfo.title || 'UNKNOWN';
  }

  const clone = get_message_element(shadowRoot, 'ai', ele);
  quizCaptures.set(clone, capture);
  updateCloneAttributes(clone, passage, type, title);
  clone.querySelector('.offline-warning')?.remove();
  const progress = injectProgress(clone);
  addProgress(QUIZAGENTPROCESS, progress);
  showProgressItem(progress, 0);
  await updateMarkdownPreview(loaderMarkdown, clone);
  showProgressItem(progress, 1);
  showProgressItem(progress, 2);

  const {questions, offline} = await generateQuiz(params, passage);
  showProgressItem(progress, 3);
  if (validQuiz(questions)) {
    showQuiz(clone);
    if (!ele) scrollToTopSmooth(shadowRoot);
    await ini_quiz(clone, questions, title, chapterTitle, '', capture.sources, capture.context);
    if (offline) injectOfflineWarning(clone);
  } else {
    // Do not render a submit button or record an empty quiz as an attempt.
    await updateMarkdownPreview('Could not build a quiz from this passage. Try a longer paragraph or reconnect and try again.', clone);
  }
  await removeElementById(clone, 'progress');
  await saveChatHistory();
}

export function setListeners() {
  if (listenersInitialized) return;
  listenersInitialized = true;
  window.addEventListener("resetAIChat", (e) => {
    if (e.detail && e.detail.containerId) {
      clearMessageContainer(shadowRoot);
    } else {
      console.error("No container ID provided in event details");
    }
  });

  window.addEventListener("quizSubmitted", async () => {
    await saveChatHistory();
  });

  window.addEventListener("aiActionCompleted", async (e) => {
    const actionType = e.detail.type;
    const text = e.detail.text;
    const links = e.detail.links;
    const settings = e.detail.settings;
    const ele = e.detail.ele;
    const tempDifficultyLevel = e.detail.tempDifficultyLevel;
    const xyChart = e.detail.xyChart;
    const quadrantChart = e.detail.quadrantChart;
    const diagramId = e.detail.diagramId;

    if (ele?.answering) {
      alert(shadowRoot, ANSWER_IN_PROGRESS, "info");
      return;
    }

    if (!ele) {
      scrollToBottom(shadowRoot);
    }

    // A quiz can be requested again without its title, for example at another difficulty.
    // Reuse the last title until another kind of action starts.
    const quizTitle = e.detail.title || e.detail.quizTitle || tempQuizTitle;
    if (e.detail.title) {
      tempQuizTitle = e.detail.title;
    }

    if (
      actionType !== "quiz" &&
      actionType !== "quiz-study" &&
      actionType !== "summative"
    ) {
      tempQuizTitle = "";
    }

    const fromRightClickMenu = e.detail.fromRightClickMenu || false;

    switch (actionType) {
      case "query":
        await handleQueryActionStream(
          text,
          fromRightClickMenu,
          ele,
          tempDifficultyLevel,
          diagramId
        );

        break;
      case "quiz":
      case "summative":
        await handleQuizAction({...e.detail, title: quizTitle});
        break;

      case "progress_report":
        await handleProgressReport(text, xyChart, quadrantChart);

        break;

      case "mermaid_diagram":
        await handleMermaidDiagramAction(text, diagramId);

        break;
      case "general":
        await handleGeneralAction(
          text,
          links,
          ele,
          tempDifficultyLevel,
          diagramId
        );

        break;

      case "system_prompt":
        SYSTEM_PROMPT = SYSTEM_PROMPT_ORIG + text;
        break;
      case "settings":
        toggleProgress(settings.show_progress);
        llm_model = settings.llm_model;

        if (settings.customAPI) {
          window.customAPISettings = settings.customAPI;
        } else {
          window.customAPISettings = null;
        }
        break;

      default:
        console.error("Unhandled action type:", actionType);
        alert(shadowRoot, "Unhandled action type: " + actionType, "Error");
    }
  });

  window.addEventListener("editedTextSubmitted", (event) => {
    const newText = event.detail.text;
    handleQueryActionStream(newText);
  });

  // Clicks on source links are handled in components/tooltip/persistentTooltip.js.

  function scrollToPosition(position) {
    if (position && position > 0) {
      window.scrollTo({
        top: position,
        behavior: 'smooth'
      });
    }
  }

  // A source link to another page passes its scroll position in the address, or in
  // session storage if the address has none.
  window.addEventListener('load', () => {
    const urlParams = new URLSearchParams(window.location.search);
    const scrollToParam = urlParams.get('scrollTo');

    if (scrollToParam) {
      const position = parseFloat(scrollToParam);

      if (position > 0) {
        waitForPageReady(position, () => {
          scrollToPosition(position);
          const newUrl = new URL(window.location);
          newUrl.searchParams.delete('scrollTo');
          window.history.replaceState({}, '', newUrl.toString());
        });
      }
    } else {
      const storedPosition = sessionStorage.getItem('scrollToPosition');

      if (storedPosition) {
        const position = parseFloat(storedPosition);

        if (position > 0) {
          waitForPageReady(position, () => {
            scrollToPosition(position);
            sessionStorage.removeItem('scrollToPosition');
          });
        }
      }
    }
  });

  // Wait about ten seconds for the page to be tall enough to scroll that far, then
  // scroll anyway.
  function waitForPageReady(position, callback) {
    let attempts = 0;
    const maxAttempts = 20;
    const checkInterval = 500;

    function checkReady() {
      attempts++;

      const documentHeight = document.documentElement.scrollHeight;
      const bodyHeight = document.body.scrollHeight;
      const windowHeight = window.innerHeight;
      const hasContent = documentHeight > windowHeight || bodyHeight > windowHeight;

      if (hasContent && position < documentHeight && position > 0) {
        callback();
        return;
      }

      if (attempts >= maxAttempts) {
        callback();
        return;
      }

      setTimeout(checkReady, checkInterval);
    }

    setTimeout(checkReady, 1000);
  }

  const quizButton = shadowRoot.querySelector('#quiz-button');
  const quizModal = shadowRoot.querySelector('#quizModal');
  const closeQuizModal = shadowRoot.querySelector('#close-quiz-modal');
  const sectionQuizBtn = shadowRoot.querySelector('#section-quiz-btn');
  const cumulativeQuizBtn = shadowRoot.querySelector('#cumulative-quiz-btn');

  if (quizButton && quizModal) {
    quizButton.addEventListener('click', () => {
      quizModal.style.display = 'flex';
    });
  } else if (quizButton) {
    // Without the quiz picker in the template, start a section quiz directly.
    quizButton.addEventListener('click', startSectionQuiz);
  }

  if (closeQuizModal && quizModal) {
    closeQuizModal.addEventListener('click', () => {
      quizModal.style.display = 'none';
    });
  }

  if (quizModal) {
    quizModal.addEventListener('click', (e) => {
      if (e.target === quizModal) {
        quizModal.style.display = 'none';
      }
    });
  }

  async function startSectionQuiz() {
    if (quizModal) quizModal.style.display = 'none';
    const reportError = text => alert(shadowRoot, text, "error");
    try {
      const { ViewportContextCapture } = await import('./utils/viewportContextCapture.js');
      const context = ViewportContextCapture.captureCurrentContext();
      const validation = ViewportContextCapture.validateContext(context);
      if (!validation.isValid) return reportError(validation.message);

      const summary = ViewportContextCapture.createContextSummary(context);
      window.dispatchEvent(new CustomEvent('aiActionCompleted', {
        detail: {
          type: 'quiz',
          text: `Generate a section quiz based on the current page content. Here's the context:\n\n${summary}`,
          title: 'Section Quiz',
          sectionId: 'current-section',
          context,
          metadata: {
            url: context.url, title: context.title, contentLength: context.content.totalLength,
            sourceCount: context.content.sourceCount, scrollPosition: context.position.scrollPercentage.y
          }
        }
      }));
    } catch {
      reportError('Could not read this section. Scroll to a paragraph and try Section Quiz again.');
    }
  }

  sectionQuizBtn?.addEventListener('click', startSectionQuiz);

  if (cumulativeQuizBtn) {
    cumulativeQuizBtn.addEventListener('click', async () => {
      if (quizModal) quizModal.style.display = 'none';

      const { extractPageTextWithSourcesForQuiz, logTextExtraction, getCurrentPageTitle } = await import('./utils/textExtractor.js');

      const extractionResult = extractPageTextWithSourcesForQuiz();
      logTextExtraction(extractionResult);

      // Tooltips in the quiz use these fields to link back to the source.
      const contentWithSources = extractionResult.sources.map((source, index) => ({
        sourceId: source.sourceId,
        label: source.label,
        content: source.content,
        pageUrl: source.pageUrl,
        domain: source.domain,
        level: source.level,
        position: source.position,
        elementId: source.elementId,
        elementClass: source.elementClass,
        elementTag: source.elementTag
      }));

      const title = `Cumulative Quiz - ${getCurrentPageTitle()}`;

      const aiActionEvent = new CustomEvent('aiActionCompleted', {
        detail: {
          type: 'summative',
          text: extractionResult.text,
          title: title,
          sectionId: 'cumulative-content',
          extractedText: extractionResult.text,
          tokenCount: extractionResult.tokens,
          wasSampled: extractionResult.sampled,
          contentWithSources: contentWithSources,
          sources: extractionResult.sources
        }
      });
      window.dispatchEvent(aiActionEvent);
    });
  }

  const moreOptionsButton = shadowRoot.querySelector('#more-options-button');
  const dropdownTemplate  = shadowRoot.querySelector('#more-options-dropdown');

  // Fixed positioning is relative to the panel inside the shadow root, so the menu
  // moves to the page body.
  let moreOptionsDropdown = null;
  if (dropdownTemplate) {
    if (!document.getElementById('socratiq-dropdown-style')) {
      const ds = document.createElement('style');
      ds.id = 'socratiq-dropdown-style';
      ds.textContent = `
        #socratiq-more-dropdown {
          position: fixed;
          background: #ffffff;
          border: 1px solid #e5e7eb;
          border-radius: 10px;
          box-shadow: 0 8px 28px rgba(0,0,0,0.18);
          min-width: 190px;
          z-index: 2147483640;
          overflow: hidden;
          padding: 4px;
          font-family: system-ui, sans-serif;
        }
        #socratiq-more-dropdown.hidden { display: none !important; }
        #socratiq-more-dropdown .dropdown-item {
          display: flex;
          align-items: center;
          gap: 8px;
          width: 100%;
          padding: 9px 12px;
          border-radius: 7px;
          font-size: 0.82rem;
          color: #374151;
          background: none;
          border: none;
          cursor: pointer;
          text-align: left;
          transition: background 0.12s;
          box-sizing: border-box;
        }
        #socratiq-more-dropdown .dropdown-item:hover {
          background: rgba(142, 21, 55,0.09);
          color: #8e1537;
        }
        #socratiq-more-dropdown .dropdown-item.active {
          background: rgba(142, 21, 55,0.13);
          color: #8e1537;
          font-weight: 600;
        }
        @keyframes sqDropRise {
          from { opacity:0; transform:translateY(6px); }
          to   { opacity:1; transform:translateY(0); }
        }
        #socratiq-more-dropdown:not(.hidden) { animation: sqDropRise 0.14s ease-out; }
      `;
      document.head.appendChild(ds);
    }

    moreOptionsDropdown = document.createElement('div');
    moreOptionsDropdown.id = 'socratiq-more-dropdown';
    moreOptionsDropdown.classList.add('hidden');
    moreOptionsDropdown.innerHTML = dropdownTemplate.querySelector('.dropdown-content').innerHTML;
    document.body.appendChild(moreOptionsDropdown);
    dropdownTemplate.remove();
  }

  const _hideDropdown = () => moreOptionsDropdown?.classList.add('hidden');
  const _showDropdown = () => {
    if (!moreOptionsDropdown) return;
    const rect = moreOptionsButton.getBoundingClientRect();
    moreOptionsDropdown.style.left = `${Math.max(4, rect.right - 190)}px`;
    moreOptionsDropdown.style.top  = `${rect.top - 8}px`;
    moreOptionsDropdown.style.transform = 'translateY(-100%)';
    moreOptionsDropdown.classList.remove('hidden');
  };

  if (moreOptionsButton) {
    moreOptionsButton.addEventListener('click', (e) => {
      e.stopPropagation();
      moreOptionsDropdown?.classList.contains('hidden') ? _showDropdown() : _hideDropdown();
    });
  }

  document.addEventListener('click', (e) => {
    if (moreOptionsDropdown && !moreOptionsDropdown.contains(e.target) && !moreOptionsButton?.contains(e.target)) {
      _hideDropdown();
    }
  });

  const meditationBtn = moreOptionsDropdown?.querySelector('#meditation-btn');
  if (meditationBtn) {
    meditationBtn.addEventListener('click', async () => {
      _hideDropdown();
      const { openMeditationTimer } = await import('./components/meditation/meditationTimer.js');
      openMeditationTimer(shadowRoot);
    });
  }

  const drawSelectBtn = moreOptionsDropdown?.querySelector('#draw-select-btn');
  if (drawSelectBtn) {
    drawSelectBtn.addEventListener('click', async () => {
      _hideDropdown();

      const { startDrawSelect, stopDrawSelect, isDrawSelectActive } = await import('./components/draw-select/drawSelect.js');

      if (isDrawSelectActive()) {
        stopDrawSelect();
        drawSelectBtn.classList.remove('active');
        moreOptionsButton.classList.remove('draw-active');
        return;
      }

      drawSelectBtn.classList.add('active');
      moreOptionsButton.classList.add('draw-active');

      // The drawing canvas lives on document.body, outside the workspace host.
      // Reveal the page on phones and restore the same host after every exit,
      // including Escape and a lasso that captured no text.
      const workspaceHost = shadowRoot.host;
      const wasHidden = workspaceHost.hidden;
      const restoreWorkspace = () => {
        workspaceHost.hidden = wasHidden;
        drawSelectBtn.classList.remove('active');
        moreOptionsButton.classList.remove('draw-active');
        drawLifecycleObserver.disconnect();
      };
      const drawLifecycleObserver = new MutationObserver(() => {
        if (!isDrawSelectActive()) restoreWorkspace();
      });
      drawLifecycleObserver.observe(document.body, { childList: true });
      workspaceHost.hidden = true;

      try {
      startDrawSelect((capturedText) => {
        restoreWorkspace();

        if (!capturedText) return;

        import('./components/menu/open_close_menu.js').then(({ menu_slide_on }) => {
          menu_slide_on(shadowRoot, true);
        });

        window.dispatchEvent(new CustomEvent('aiActionCompleted', {
          detail: {
            type: 'query',
            text: capturedText,
            title: 'Draw to Select',
            sectionId: 'draw-select',
          }
        }));
      });
      } catch (error) {
        restoreWorkspace();
        throw error;
      }
    });
  }
}

export async function saveChatHistory() {
  await saveOpenChat(shadowRoot);
}

async function handleOfflineResponse(text, clone, unlock) {
  try {
    const progress = injectProgress(clone);
    addProgress(OFFLINE_PROCESS, progress);
    let progressCount = 0;

    showProgressItem(progress, progressCount);

    let offlineResponse = `::: network-warning
We are currently unable to connect to our servers. Showing relevant content from the page instead.
:::

`;

    progressCount += 1;
    showProgressItem(progress, progressCount);

    offlineResponse += `### Related Content Found:

`;

    progressCount += 1;
    showProgressItem(progress, progressCount);

    updateMarkdownPreview(offlineResponse + loaderMarkdown, clone, 0, '', text);

    const similarParagraphs = await findSimilarParagraphsNonBlocking(text, 3);

    progressCount += 1;
    showProgressItem(progress, progressCount);

    similarParagraphs.forEach((match, index) => {
      offlineResponse += `#### Match ${index + 1} (${Math.round(
        match.similarity * 100
      )}% similar):\n\n${match.text}\n\n---\n\n`;
    });

    progressCount += 1;
    showProgressItem(progress, progressCount);

    offlineResponse += "\n\n---\n---\n---\n";

    updateMarkdownPreview(offlineResponse, clone, 0, '', text);

    const ref_buttons_container = get_reference_buttons(shadowRoot, clone, []);
    add_copy_paste_share_buttons(
      shadowRoot,
      clone,
      ref_buttons_container,
      offlineResponse
    );

    await removeElementById(clone, "progress");

    assignAndTrackUniqueIds(clone, ["markdown-preview"]);
    unlock();
    await saveChatHistory();

    scrollToTopSmooth(shadowRoot);
  } catch (error) {
    console.error("Error in offline response:", error);
    alert(shadowRoot, "Failed to generate offline response", "error");
  }
}
