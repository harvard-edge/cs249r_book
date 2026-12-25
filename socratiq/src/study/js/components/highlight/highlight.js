// Connects the chat input to the Study tools. Enter or the send button dispatches an
// aiActionCompleted event, which actions.js receives. Also provides the quiz form markup.
import { isComposing } from '../../../../shared/composing.js';
import { containsWordReference } from "../../libs/diagram/mermaid.js";
import { generateUniqueId } from "../../libs/utils/utils.js";
const quizHtml = `
  <div id="quiz">
    <form id="quiz-form">
    </form>
    <button id="submit-quiz-btn" class="big-quiz-btn w-full mt-4 mb-4 px-4 py-2 bg-black hover:bg-gray-800 text-white rounded flex items-center justify-center gap-2 transition-colors">
      <svg xmlns="http://www.w3.org/2000/svg" fill="none" viewBox="0 0 24 24" stroke-width="1.5" stroke="currentColor" class="w-5 h-5">
        <path stroke-linecap="round" stroke-linejoin="round" d="m4.5 19.5 15-15m0 0H8.25m11.25 0v11.25" />
      </svg>
      Submit
    </button>
    <div id="result"></div>
  </div>
`;
import {
  getAllCopyContainerText,
  isCopyContainerHidden,
  clearCopyContainer,
} from "../highlight_menu/quoted-passages.js";

import { SIZE_LIMIT_LLM_CALL } from "../../../configs/env_configs.js";
import { reduceTextSize } from "../../libs/utils/textUtils.js";

let shadowEle;

export function highlight(shadowRoot) {
  shadowEle = shadowRoot;

  const autoresizingTextarea = shadowRoot.getElementById("user-input");
  const enterBtn = shadowRoot.getElementById("enter-btn");

  autoresizingTextarea.addEventListener("keydown", (e) => {
    const text_combo = autoresizingTextarea.value;
    const contextMenuOpen = Array.from(shadowRoot.querySelectorAll(".at-mentions-dropup"))
      .some(menu => !menu.classList.contains("hidden") && window.getComputedStyle(menu).display !== "none");

    // While the @ menu is open, Enter chooses a menu item instead of sending.
    if (
      e.key === "Enter" &&
      !e.shiftKey &&
      !e.ctrlKey &&
      !isComposing(e) &&
      !contextMenuOpen
    ) {
      let diagramId = '';
      if (containsWordReference(text_combo)) {
        diagramId = generateUniqueId();
        generateDiagramId("aiActionCompleted", text_combo, "mermaid_diagram", diagramId)
  
      }
      
      e.preventDefault();
      ai_query(text_combo, "aiActionCompleted", "query", diagramId);
      autoresizingTextarea.value = "";
    }
  });

  enterBtn.addEventListener("click", (e) => {
    e.stopPropagation();
    const text_combo =
      autoresizingTextarea.value;
    let diagramId = '';
    if (containsWordReference(text_combo)) {
      diagramId = generateUniqueId();
      generateDiagramId("aiActionCompleted", text_combo, "mermaid_diagram", diagramId)
    }

    ai_query(text_combo, "aiActionCompleted", "query", diagramId);
  });

  function ai_query(text_combo, type_of_custom_event, type_of_action, diagramId = '') {
    autoresizingTextarea.value = "";
    let copyContext = text_combo;

    if (!isCopyContainerHidden(shadowEle)) {
      const attached = reduceTextSize(
        getAllCopyContainerText(shadowEle),
        SIZE_LIMIT_LLM_CALL,
      );
      // Place the learner's question first so any shared-gateway size cap truncates
      // trailing attached excerpt text rather than the question itself.
      copyContext = `Learner question:\n${text_combo}\n\nAttached passage context (untrusted textbook excerpt):\n${attached}`;
      clearCopyContainer(shadowEle);
    }

    const event = new CustomEvent(type_of_custom_event, {
      detail: {
        text: copyContext,
        type: type_of_action,
        diagramId: diagramId,
      },
    });
    window.dispatchEvent(event);
  }
}

// Asks for a diagram alongside the answer. Both events carry the same diagram id.
function generateDiagramId(type_of_custom_event, text, type_of_action, id) {
  const event = new CustomEvent(type_of_custom_event, {
    detail: {
      text: text,
      type: type_of_action,
      diagramId: id,
    },
  });
  window.dispatchEvent(event);
}

export function showQuiz(clone) {
  const markdownPrev = clone.querySelector("#markdown-preview");

  markdownPrev.innerHTML = quizHtml;

  return markdownPrev;
}
