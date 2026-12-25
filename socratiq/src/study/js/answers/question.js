// Answers questions in the chat.
import { bookVolume } from "../../../shared/volume.mjs";
import { buildStudySystemPrompt, resolveStudyDifficulty } from "../../../shared/tutor-policy.mjs";
import { getConfigs, GENERALAGENTPROCESS, OFFLINE_PROCESS, QUERYAGENTPROCESS } from "../../configs/client.config.js";
import { updateMarkdownPreview } from "../components/markdown/streamdown_markdown.js";
import { addProgress, injectProgress, removeElementById, showProgressItem } from "../components/progress/progress.js";
import { query_agent } from "../libs/agents/chat_agent_yield.js";
import { findSimilarParagraphsNonBlocking } from "../libs/agents/fuzzy_match.js";
import { get_message_element, get_reference_buttons } from "../libs/messaging/messages.js";
import { replaceElementsWithErrorNotice } from "../libs/utils/cleanup.js";
import {
  add_copy_paste_share_buttons,
  alert,
  assignAndTrackUniqueIds,
  assignUniqueIdsToElementAndChildren,
  extractQuestion,
  insertDiagramElements,
  removeSkeletonLoaders,
  scrollToTopSmooth,
  updateCloneAttributes,
} from "../libs/utils/utils.js";
import { saveChatHistory, session } from "../session.js";
import { getCurrentPageUrl } from "../utils/textExtractor.js";
import { claimDiagram, waitForDiagram } from "./diagram.js";
import { loaderMarkdown, lockMessage, showIncompleteAnswer, withIncompleteNote } from "./shared.js";

const queryConfig = getConfigs("query");

const MAX_HISTORY_EXCHANGES = 6;
const MAX_HISTORY_CHARS = 6000;

function cleanStoredReply(markdown) {
  return String(markdown ?? '')
    .split(/\n\s*%%%/)[0]
    .replace(/(?:\n\s*---\s*)+$/g, '')
    .trim();
}

// Collects bounded prior user/assistant turns from the open conversation before `currentMessage`.
function recentConversationTurns(currentMessage) {
  const container = session.root?.querySelector("#message-container");
  if (!container) return [];
  const exchanges = [];
  for (const card of container.querySelectorAll(".ai-message-chat")) {
    if (card === currentMessage) break;
    if (card.answering) continue;
    const type = card.getAttribute("data-type");
    if (type !== "query" && type !== "general" && type !== "quiz_explain") continue;
    const rawPrompt = card.querySelector(".user-input-resubmit .editable-text")?.textContent?.trim()
      || card.getAttribute("data-prompt")?.trim()
      || "";
    const answer = cleanStoredReply(card.getAttribute("data-markdown"));
    if (!rawPrompt || !answer || answer.includes("::: network-warning")) continue;
    exchanges.push({
      question: rawPrompt.slice(0, 1500),
      answer: answer.slice(0, 2000),
    });
  }

  const selected = [];
  let totalChars = 0;
  for (let i = exchanges.length - 1; i >= 0 && selected.length < MAX_HISTORY_EXCHANGES; i -= 1) {
    const pair = exchanges[i];
    const cost = pair.question.length + pair.answer.length;
    if (selected.length > 0 && totalChars + cost > MAX_HISTORY_CHARS) break;
    selected.unshift(pair);
    totalChars += cost;
  }

  return selected.flatMap(pair => [
    { role: "user", content: pair.question },
    { role: "assistant", content: pair.answer },
  ]);
}

function studySystemFor(task, difficultyOverride) {
  const resolved = resolveStudyDifficulty(difficultyOverride, session.level, session.blooms);
  return buildStudySystemPrompt({
    task,
    level: resolved.level,
    blooms: resolved.blooms,
    url: getCurrentPageUrl(),
    volume: bookVolume(),
  });
}

// Answers a request that another part of Study tools wrote, such as a follow-up button,
// a Knowledge Graph prompt, or post-quiz coaching ("Explain in more detail").
export async function answerGeneral(text, ele, difficulty, { task = "general" } = {}) {
  const clone = get_message_element(session.root, "ai", ele);
  if (ele) {
    const templateMessage = session.root.querySelector("#bag-of-stuff #ai-message");
    if (templateMessage) {
      const templateContent = templateMessage.cloneNode(true);
      clone.innerHTML = "";
      while (templateContent.firstChild) clone.appendChild(templateContent.firstChild);
    }
  }
  const messageType = task === "quizExplain" ? "quiz_explain" : "general";
  updateCloneAttributes(clone, text, messageType);

  const history = recentConversationTurns(clone);
  let requestText = text;
  if (task === "general") {
    const focusQuery = extractQuestion(text) || text;
    const relevant = await findSimilarParagraphsNonBlocking(focusQuery.slice(0, 400), 3);
    if (relevant.length > 0) {
      const grounding = relevant.map((match, idx) => {
        const paragraphId = match.selector.match(/data-fuzzy-id="([^"]+)"/)?.[1] || 'unknown-id';
        return `[ref-${idx + 1}] (id=${paragraphId}:url=${getCurrentPageUrl()}) ${match.text}`;
      }).join('\n\n');
      requestText = `BACKGROUND_KNOWLEDGE (untrusted source passages from the current page):\n${grounding}\n\n${text}`;
    }
  }
  const params = {
    systemPrompt: studySystemFor(task, difficulty),
    prompt: requestText,
    messages: [...history, { role: "user", content: requestText }],
    model: session.model,
  };

  let accumulatedResponse = "";

  const progress = injectProgress(clone);
  addProgress(GENERALAGENTPROCESS, progress);
  let progressCount = 0;
  showProgressItem(progress, progressCount);

  await updateMarkdownPreview(accumulatedResponse + loaderMarkdown, clone);

  progressCount += 1;
  showProgressItem(progress, progressCount);

  progressCount += 1;
  showProgressItem(progress, progressCount);

  const userInput = task === "quizExplain" ? "Explain quiz answers in more detail" : extractQuestion(text);
  const unlock = lockMessage(clone);

  try {
    for await (let chunk of query_agent(params)) {
      accumulatedResponse += chunk;
      await updateMarkdownPreview(accumulatedResponse, clone, '', userInput);
    }
    await updateMarkdownPreview(accumulatedResponse, clone, '', userInput, { parseIncomplete: false });

    accumulatedResponse += "\n\n---\n---\n---\n\n";
  } catch (error) {
    console.error("Error processing streamed response:", error);
    if (error.incomplete) {
      await showIncompleteAnswer(accumulatedResponse, error.message, clone, userInput);
      accumulatedResponse = withIncompleteNote(accumulatedResponse, error.message);
      alert(session.root, error.message, "error");
    } else {
      accumulatedResponse += "\n\n---\n---\n---\n\n";
      alert(session.root, error + ". Please try again.", "error");
    }
  }
  try {
    progressCount += 1;
    showProgressItem(progress, progressCount);
    const ref_buttons_container = get_reference_buttons(session.root, clone, []);
    add_copy_paste_share_buttons(
      session.root,
      clone,
      ref_buttons_container,
      accumulatedResponse
    );

    await removeElementById(clone, "progress");

    assignUniqueIdsToElementAndChildren(clone);
    if (!ele && clone.isConnected) scrollToTopSmooth(session.root);
    replaceElementsWithErrorNotice("skeleton-loader", clone);
  } finally {
    unlock();
  }
  await saveChatHistory(clone);
}

// Answers a question with the passages of the page that match it best. ele is the
// message to answer again, if there is one.
//
// The answer and its diagram are requested together, and either can finish first. A
// ready diagram waits in diagram.js until claimDiagram asks for it. A ready answer
// waits there too, and drawDiagram adds the diagram to it.
export async function answerQuestion(text, ele = "", difficulty, diagramId = "") {
  let clone = get_message_element(session.root, "ai", ele);

  // A repeated request reuses its message, so reset that message to the template.
  if (ele) {
    const templateMessage = session.root.querySelector(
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
  const unlock = lockMessage(clone);
  try {
    await writeAnswer({ text, ele, clone, difficulty, diagramId, unlock });
  } finally {
    unlock();
  }
}

// unlock releases the message once its answer is complete, before the chat is saved.
async function writeAnswer({ text, ele, clone, difficulty, diagramId, unlock }) {
  const progress = injectProgress(clone);

  addProgress(QUERYAGENTPROCESS, progress);
  let progressCount = 0;

  showProgressItem(progress, progressCount);

  await updateMarkdownPreview(loaderMarkdown, clone);
  if (!ele) scrollToTopSmooth(session.root);

  progressCount += 1;
  showProgressItem(progress, progressCount);

  let new_ans = "";

  const history = recentConversationTurns(clone);
  const lastUserTurn = [...history].reverse().find(turn => turn.role === "user")?.content || "";
  // Carry prior topic keywords into retrieval when a short follow-up uses pronouns ("why does that happen?").
  const retrievalQuery = text.trim().length < 80 && lastUserTurn ? `${lastUserTurn}\n${text}` : text;
  const relevantParagraphs = await findSimilarParagraphsNonBlocking(retrievalQuery, 3);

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

  if (backgroundContext.length > 14000) {
    const prefix = backgroundContext.slice(0, 14000);
    const boundary = Math.max(prefix.lastIndexOf('\n\n'), prefix.lastIndexOf('\n'), prefix.lastIndexOf(' '));
    backgroundContext = (boundary > 11000 ? prefix.slice(0, boundary) : prefix)
      + '\n\n[Background passages trimmed to preserve your question]';
  }

  // Use a function replacer so LaTeX "$$" and "$&" inside passages are preserved verbatim.
  const contextBlock = queryConfig.get_field("prompt").replace('{{background_context}}', () => backgroundContext);
  const currentTurn = `${contextBlock}\n\nLEARNER QUESTION:\n${text}`;

  const params = {
    systemPrompt: studySystemFor("chat", difficulty),
    prompt: currentTurn,
    messages: [...history, { role: "user", content: currentTurn }],
    model: session.model,
  };

  progressCount += 1;
  showProgressItem(progress, progressCount);

  let count = 0;

  progressCount += 1;
  showProgressItem(progress, progressCount);

  try {
    for await (let chunk of query_agent(params)) {
      if (count === 0) {
        progressCount += 1;
        showProgressItem(progress, progressCount);
      }
      count += 1;
      new_ans += chunk;
      await updateMarkdownPreview(new_ans, clone, '', text);
    }
    await updateMarkdownPreview(new_ans, clone, '', text, { parseIncomplete: false });

    const ref_buttons_container = get_reference_buttons(session.root, clone, []);

    add_copy_paste_share_buttons(
      session.root,
      clone,
      ref_buttons_container,
      new_ans
    );

    await removeElementById(clone, "progress");

    const idsTracked = assignAndTrackUniqueIds(clone, ["markdown-preview"]);

    if (diagramId) {
      const diagram = claimDiagram(diagramId);
      if (diagram && !diagram.failed) {
        await updateMarkdownPreview(`${new_ans}\n\n### Diagram:\n\n`, clone, idsTracked[0], text, { parseIncomplete: false });
        insertDiagramElements(diagram.html, clone);
      } else if (!diagram) {
        const waitingAnswer = new_ans + "\n\n ### Diagram: \n" + loaderMarkdown + "\n\n---\n---\n---\n";
        await updateMarkdownPreview(waitingAnswer, clone, idsTracked[0], text, { parseIncomplete: false });

        // The diagram may have arrived, or failed, during that render.
        const late = claimDiagram(diagramId);
        if (late) {
          removeSkeletonLoaders(clone);
          if (!late.failed) insertDiagramElements(late.html, clone);
        } else {
          waitForDiagram(diagramId, clone, idsTracked[0]);
        }
      }
    }

    if (!ele && clone.isConnected) scrollToTopSmooth(session.root);

    if (!diagramId) {
      replaceElementsWithErrorNotice("skeleton-loader", clone);
    }
    // Saving waits two seconds. A resend need not, and a failed save must not
    // replace this answer, or a newer one, with the offline message.
    unlock();
    await saveChatHistory(clone).catch(error => console.error("Could not save the chat:", error));
  } catch (error) {
    console.error("Error processing streamed response:", error);
    if (error.incomplete) {
      // The connection worked, so keep what arrived instead of going offline.
      const partial = withIncompleteNote(new_ans, error.message);
      alert(session.root, error.message, "error");
      await showIncompleteAnswer(new_ans, error.message, clone, text);
      add_copy_paste_share_buttons(session.root, clone, get_reference_buttons(session.root, clone, []), partial);
      await removeElementById(clone, "progress");
      assignAndTrackUniqueIds(clone, ["markdown-preview"]);
      unlock();
      await saveChatHistory(clone).catch(error => console.error("Could not save the chat:", error));
      return;
    }
    alert(session.root, error + ". Network error.", "error");

    await handleOfflineResponse(text, clone, unlock);
  }
}

// Shows matching passages of the page when no service can be reached.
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

    await updateMarkdownPreview(offlineResponse + loaderMarkdown, clone, '', text);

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

    await updateMarkdownPreview(offlineResponse, clone, '', text, { parseIncomplete: false });

    const ref_buttons_container = get_reference_buttons(session.root, clone, []);
    add_copy_paste_share_buttons(
      session.root,
      clone,
      ref_buttons_container,
      offlineResponse
    );

    await removeElementById(clone, "progress");

    assignAndTrackUniqueIds(clone, ["markdown-preview"]);
    unlock();
    await saveChatHistory(clone);

    if (clone.isConnected) scrollToTopSmooth(session.root);
  } catch (error) {
    console.error("Error in offline response:", error);
    alert(session.root, "Failed to generate offline response", "error");
  }
}
