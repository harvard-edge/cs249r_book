// Carries out what the interface asks for. Buttons, the message box and settings send
// aiActionCompleted events on the window. Despite its name, the event asks for work.
//
// Fields of event.detail: type, text, ele (a message to answer again), title and
// quizType (quizzes), context or contentWithSources (the passages of a quiz),
// tempDifficultyLevel (a prompt for this answer only), diagramId (joins an answer and
// its diagram), xyChart and quadrantChart (reports), and settings.
import { SYSTEM_PROMPT_ORIG } from "../configs/client.config.js";
import { drawDiagram } from "./answers/diagram.js";
import { reportProgress } from "./answers/progress-report.js";
import { answerGeneral, answerQuestion } from "./answers/question.js";
import { makeQuiz } from "./answers/quiz.js";
import { toggleProgress } from "./components/progress/progress.js";
import { alert, ANSWER_IN_PROGRESS, scrollToBottom } from "./libs/utils/utils.js";
import { saveChatHistory, session } from "./session.js";

// A quiz can be requested again without its title, for example at another difficulty.
// Reuse the last title until another kind of action starts.
let lastQuizTitle = "";

async function handleAction({ detail }) {
  const { type, text, ele, tempDifficultyLevel, diagramId } = detail;
  if (ele?.answering) {
    alert(session.root, ANSWER_IN_PROGRESS, "info");
    return;
  }
  if (!ele) scrollToBottom(session.root);
  const title = detail.title || lastQuizTitle;
  lastQuizTitle = ["quiz", "summative"].includes(type) ? title : "";

  switch (type) {
    case "query":
      await answerQuestion(text, ele, tempDifficultyLevel, diagramId);
      break;
    case "quiz":
    case "summative":
      await makeQuiz({ ...detail, title });
      break;
    case "progress_report":
      await reportProgress(text, detail.xyChart, detail.quadrantChart);
      break;
    case "mermaid_diagram":
      await drawDiagram(text, diagramId);
      break;
    case "quiz_explain":
      await answerGeneral(text, ele, tempDifficultyLevel, { task: "quizExplain" });
      break;
    case "general":
      await answerGeneral(text, ele, tempDifficultyLevel);
      break;
    case "system_prompt":
      if (detail.level) session.level = detail.level;
      if (typeof detail.blooms === "boolean") session.blooms = detail.blooms;
      session.systemPrompt = [SYSTEM_PROMPT_ORIG, text].filter(Boolean).join(" ");
      break;
    case "settings":
      toggleProgress(detail.settings.show_progress);
      session.model = detail.settings.llm_model;
      // CustomAPIAdapter reads this, because a key for one session is not stored.
      window.customAPISettings = detail.settings.customAPI || null;
      break;
    default:
      console.error("Unhandled action type:", type);
      alert(session.root, "Unhandled action type: " + type, "Error");
  }
}

// event.detail.form is the quiz that was submitted.
function saveQuiz({ detail }) {
  return saveChatHistory(detail?.form);
}

export function listenForActions() {
  window.addEventListener("aiActionCompleted", handleAction);
  window.addEventListener("quizSubmitted", saveQuiz);
}
