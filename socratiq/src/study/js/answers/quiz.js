// Makes a quiz from a passage, a section or the whole page.
import { bookVolume } from "../../../shared/volume.mjs";
import { buildStudySystemPrompt, resolveStudyDifficulty } from "../../../shared/tutor-policy.mjs";
import { getConfigs, QUIZAGENTPROCESS } from "../../configs/client.config.js";
import { showQuiz } from "../components/highlight/highlight.js";
import { updateMarkdownPreview } from "../components/markdown/streamdown_markdown.js";
import { addProgress, injectProgress, removeElementById, showProgressItem } from "../components/progress/progress.js";
import { createQuiz } from "../components/quiz/backupQuiz.js";
import { ini_quiz } from "../components/quiz/load_quiz.js";
import { quizTypeOf } from "../components/quiz/quiz-storage.js";
import { validQuiz } from "../components/quiz/validation.js";
import { query_agent_groq_serverless } from "../libs/agents/chat_agent_json_serverless.js";
import { currentService } from "../libs/agents/cloudflareAgent.js";
import { get_message_element } from "../libs/messaging/messages.js";
import { injectOfflineWarning, scrollToTopSmooth, updateCloneAttributes } from "../libs/utils/utils.js";
import { saveChatHistory, session } from "../session.js";
import { getCurrentPageUrl } from "../utils/textExtractor.js";
import { loaderMarkdown, markPreparing } from "./shared.js";

const quizConfig = getConfigs("quiz");
const summativeConfig = getConfigs("summative");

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
      const response = await query_agent_groq_serverless(params);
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

export async function makeQuiz({text, title, ele, tempDifficultyLevel, type, quizType, context, contentWithSources}) {
  const summative = type === 'summative';
  // A quiz that is made again at another difficulty keeps its type.
  const oldForm = ele?.querySelector('form[data-quiz]');
  quizType ??= oldForm ? quizTypeOf(oldForm, title) : 'section';
  const capture = quizCaptures.get(ele) ?? {context, sources: contentWithSources ?? context?.content?.sources};
  const passage = quizPassage(text, capture.sources);
  const cleanedQuote = String(text ?? '')
    .replace(/^[^\n]*Content: Please visit this section to generate content\.[^\n]*$/gm, '')
    .trim();
  const hasReadableMaterial = capture.sources ? Boolean(passage) : Boolean(cleanedQuote);
  const config = summative ? summativeConfig : quizConfig;
  config.reset_fields();
  config.set_field('quote', cleanedQuote);
  const resolved = resolveStudyDifficulty(tempDifficultyLevel, session.level, session.blooms);
  const params = {
    ...config.return_all_fields(),
    systemPrompt: buildStudySystemPrompt({
      task: summative ? 'cumulativeQuiz' : 'sectionQuiz',
      level: resolved.level,
      blooms: resolved.blooms,
      url: getCurrentPageUrl(),
      volume: bookVolume(),
    }),
    includePreferences: false,
  };
  if (!summative && capture.context) params.context = capture.context;

  const clone = get_message_element(session.root, 'ai', ele);
  quizCaptures.set(clone, capture);
  updateCloneAttributes(clone, passage, type, title);
  const prepared = markPreparing(clone);
  try {
    clone.querySelector('.offline-warning')?.remove();
    const progress = injectProgress(clone);
    addProgress(QUIZAGENTPROCESS, progress);
    showProgressItem(progress, 0);
    await updateMarkdownPreview(loaderMarkdown, clone);
    showProgressItem(progress, 1);
    showProgressItem(progress, 2);

    const {questions, offline} = hasReadableMaterial
      ? await generateQuiz(params, passage)
      : {questions: [], offline: true};
    showProgressItem(progress, 3);
    if (validQuiz(questions)) {
      showQuiz(clone);
      if (!ele && clone.isConnected) scrollToTopSmooth(session.root);
      await ini_quiz(clone, questions, title, {sources: capture.sources, context: capture.context, quizType});
      if (offline) injectOfflineWarning(clone);
    } else {
      // Do not render a submit button or record an empty quiz as an attempt.
      await updateMarkdownPreview('Could not build a quiz from this passage. Try a longer paragraph or reconnect and try again.', clone, '', '', { parseIncomplete: false });
    }
    await removeElementById(clone, 'progress');
  } finally {
    prepared();
  }
  await saveChatHistory(clone);
}
