// Escape closes one thing at a time: the first open dialog or menu in the list below,
// and Study tools only when none is open.
import { SpacedRepetitionModal } from "./components/spaced_repetition/spaced-repetition-modal-handler.js";
import { session } from "./session.js";

const OVERLAYS = [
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
  "#context-menu",
  ".at-mentions-dropup",
];

const CLOSE_BUTTONS = "#close-btn, #close-btn2, #closeModal, #close-quiz-modal, #closeButtonHelpModal, #closeHelpModal, #closeQuizModal, .close-button, .close-modal, .modal-close, [data-close-modal], .close-modal-btn, .close";

let closeStudy = () => {};

export function handleEscapeKey(close) {
  closeStudy = close;
  document.addEventListener("keydown", handleKey, true);
}

function isVisible(el) {
  if (el.hidden || el.classList.contains("hidden")) return false;
  const style = window.getComputedStyle(el);
  if (style.display === "none" || style.visibility === "hidden" || style.opacity === "0") return false;
  const rect = el.getBoundingClientRect();
  return rect.width > 2 && rect.height > 2;
}

function handleKey(e) {
  if (e.key !== "Escape" || !session.root || session.root.host.hidden ||
      document.querySelector("dialog[data-sq-ui][open]")) return;
  // The flashcard window covers everything else and closes its own dialogs.
  if (SpacedRepetitionModal.instance?.closeTopLayer()) {
    e.preventDefault();
    e.stopPropagation();
    return;
  }
  const openOverlay = OVERLAYS.flatMap(selector => [...session.root.querySelectorAll(selector)]).find(isVisible);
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
    const closeBtn =
      openOverlay.id === "socratiq-knowledge-graph-modal"
        ? openOverlay.querySelector(":scope > div > button")
        : openOverlay.querySelector(CLOSE_BUTTONS);
    closeBtn?.click();
    openOverlay.classList.remove("show", "open", "active");
    openOverlay.classList.add("hidden");
    openOverlay.style.display = "none";
    if (openOverlay.id === "modal1") {
      const settingsOverlay = session.root.querySelector(".settings-modal-overlay");
      if (settingsOverlay) settingsOverlay.style.display = "none";
    }
    document.body.style.overflow = "";
    return;
  }
  e.preventDefault();
  closeStudy();
}
