// Escape closes one thing at a time: the topmost open dialog or menu,
// and Study tools only when none is open.
import { SpacedRepetitionModal } from "./components/spaced_repetition/spaced-repetition-modal-handler.js";
import { session } from "./session.js";

const OVERLAYS = [
  ".verification-modal",
  "#socratiq-meditation-modal",
  ".image-modal-overlay",
  "#modal1",
  "#helpModal",
  "#myModal",
  "#quizModal",
  "#conversationHistoryModal",
  "#load_chats #popover-container",
  ".stats-modal",
  "#socratiq-knowledge-graph-modal",
  "#context-menu",
  ".at-mentions-dropup",
];

const CLOSE_BUTTONS = [
  ".close-verification-modal",
  "#med-close",
  "#close-btn",
  "#close-btn2",
  "#closeModal",
  "#close-quiz-modal",
  "#closeButtonHelpModal",
  "#closeHelpModal",
  "#closeQuizModal",
  ".close-button",
  ".close-modal",
  ".modal-close",
  "[data-close-modal]",
  ".close-modal-btn",
  ".close",
].join(", ");

let closeStudy = () => {};

export function handleEscapeKey(close) {
  closeStudy = close;
  document.addEventListener("keydown", handleKey, true);
}

function isElementHidden(node) {
  for (let current = node; current && current !== session.root; current = current.parentElement) {
    if (current.hidden || current.classList?.contains("hidden")) return true;
    const style = window.getComputedStyle(current);
    if (style.display === "none" || style.visibility === "hidden" || style.opacity === "0") return true;
  }
  return false;
}

function isVisible(el) {
  if (!el || isElementHidden(el)) return false;
  let rect = el.getBoundingClientRect();
  if ((rect.width <= 2 || rect.height <= 2) && el.firstElementChild && !isElementHidden(el.firstElementChild)) {
    rect = el.firstElementChild.getBoundingClientRect();
  }
  return rect.width > 2 && rect.height > 2;
}

function findCloseButton(overlay) {
  if (overlay.id === "socratiq-knowledge-graph-modal") {
    return overlay.querySelector(":scope > div > button");
  }
  if (overlay.classList.contains("image-modal-overlay")) {
    return overlay.querySelector(":scope > button") || overlay.querySelector(CLOSE_BUTTONS);
  }
  return overlay.querySelector(CLOSE_BUTTONS);
}

function handleKey(e) {
  if (e.key !== "Escape" || !session.root || session.root.host.hidden ||
      document.querySelector("dialog[data-sq-ui][open]")) return;

  // Body-mounted More Options menu closes before any dialog or workspace.
  const moreDropdown = document.getElementById("socratiq-more-dropdown");
  if (moreDropdown && !moreDropdown.classList.contains("hidden")) {
    e.preventDefault();
    e.stopPropagation();
    moreDropdown.classList.add("hidden");
    return;
  }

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
    const closeBtn = findCloseButton(openOverlay);
    if (closeBtn) {
      // Delegate closing to the modal's own close handler so its class/display/listener
      // lifecycle stays clean for future reopens.
      closeBtn.click();
    } else {
      openOverlay.classList.remove("show", "open", "active");
      openOverlay.classList.add("hidden");
      openOverlay.style.display = "none";
    }
    document.body.style.overflow = "";
    return;
  }
  e.preventDefault();
  closeStudy();
}
