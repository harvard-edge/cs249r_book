// The buttons under the message box: the quiz picker and the More options menu.
import { alert } from "./libs/utils/utils.js";
import { session } from "./session.js";

const dropdownStyles = `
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

export function setupToolbar() {
  setupQuizPicker();
  setupMoreOptions();
}

function requestAction(detail) {
  window.dispatchEvent(new CustomEvent("aiActionCompleted", { detail }));
}

function setupQuizPicker() {
  const picker = session.root.querySelector("#quizModal");
  const close = () => { picker.style.display = "none"; };
  session.root.querySelector("#quiz-button").addEventListener("click", () => { picker.style.display = "flex"; });
  session.root.querySelector("#close-quiz-modal").addEventListener("click", close);
  picker.addEventListener("click", event => {
    if (event.target === picker) close();
  });
  session.root.querySelector("#section-quiz-btn").addEventListener("click", () => {
    close();
    return requestSectionQuiz();
  });
  session.root.querySelector("#cumulative-quiz-btn").addEventListener("click", () => {
    close();
    return requestCumulativeQuiz();
  });
}

// A quiz on what is on screen.
async function requestSectionQuiz() {
  const reportError = text => alert(session.root, text, "error");
  try {
    const { ViewportContextCapture } = await import("./utils/viewportContextCapture.js");
    const context = ViewportContextCapture.captureCurrentContext();
    const validation = ViewportContextCapture.validateContext(context);
    if (!validation.isValid) return reportError(validation.message);

    const summary = ViewportContextCapture.createContextSummary(context);
    requestAction({
      type: "quiz",
      text: `Generate a section quiz based on the current page content. Here's the context:\n\n${summary}`,
      title: "Section Quiz",
      context,
    });
  } catch {
    reportError("Could not read this section. Scroll to a paragraph and try Section Quiz again.");
  }
}

// A quiz on the whole page.
async function requestCumulativeQuiz() {
  const { extractPageTextWithSourcesForQuiz, getCurrentPageTitle } = await import("./utils/textExtractor.js");
  const { text, sources, error } = extractPageTextWithSourcesForQuiz();
  if (error) console.error("Could not read the page:", error);
  requestAction({
    type: "summative",
    quizType: "cumulative",
    text,
    title: `Cumulative Quiz - ${getCurrentPageTitle()}`,
    // Tooltips in the quiz link back to these passages.
    contentWithSources: sources,
  });
}

function setupMoreOptions() {
  const button = session.root.querySelector("#more-options-button");
  const template = session.root.querySelector("#more-options-dropdown");

  // Fixed positioning is relative to the panel inside the shadow root, so the menu
  // moves to the page body.
  // A start that failed earlier may have left its copy behind.
  document.querySelectorAll("#socratiq-dropdown-style, #socratiq-more-dropdown").forEach(element => element.remove());
  const style = document.createElement("style");
  style.id = "socratiq-dropdown-style";
  style.textContent = dropdownStyles;
  document.head.appendChild(style);
  const menu = document.createElement("div");
  menu.id = "socratiq-more-dropdown";
  menu.dataset.sqUi = "";
  menu.dataset.socratiqIgnore = "";
  menu.classList.add("hidden");
  menu.innerHTML = template.querySelector(".dropdown-content").innerHTML;
  document.body.appendChild(menu);
  template.remove();

  const hide = () => menu.classList.add("hidden");
  const show = () => {
    const rect = button.getBoundingClientRect();
    menu.style.left = `${Math.max(4, rect.right - 190)}px`;
    menu.style.top = `${rect.top - 8}px`;
    menu.style.transform = "translateY(-100%)";
    menu.classList.remove("hidden");
  };
  button.addEventListener("click", event => {
    event.stopPropagation();
    if (menu.classList.contains("hidden")) show();
    else hide();
  });
  document.addEventListener("click", event => {
    if (!menu.contains(event.target) && !button.contains(event.target)) hide();
  });

  menu.querySelector("#meditation-btn").addEventListener("click", async () => {
    hide();
    const { openMeditationTimer } = await import("./components/meditation/meditationTimer.js");
    openMeditationTimer(session.root);
  });
  const drawButton = menu.querySelector("#draw-select-btn");
  drawButton.addEventListener("click", () => {
    hide();
    return toggleDrawSelect(drawButton, button);
  });
}

// Lets the reader draw around text on the page and asks about it.
async function toggleDrawSelect(drawButton, menuButton) {
  const { startDrawSelect, stopDrawSelect, isDrawSelectActive } = await import("./components/draw-select/drawSelect.js");
  const mark = active => {
    drawButton.classList.toggle("active", active);
    menuButton.classList.toggle("draw-active", active);
  };
  if (isDrawSelectActive()) {
    stopDrawSelect();
    mark(false);
    return;
  }
  mark(true);

  // The drawing canvas lives on document.body, outside the workspace host.
  // Reveal the page on phones and restore the same host after every exit,
  // including Escape and a lasso that captured no text.
  const { host } = session.root;
  const wasHidden = host.hidden;
  const observer = new MutationObserver(() => {
    if (!isDrawSelectActive()) restore();
  });
  const restore = () => {
    host.hidden = wasHidden;
    mark(false);
    observer.disconnect();
  };
  observer.observe(document.body, { childList: true });
  host.hidden = true;

  try {
    startDrawSelect(text => {
      restore();
      if (text) requestAction({ type: "query", text });
    });
  } catch (error) {
    restore();
    throw error;
  }
}
