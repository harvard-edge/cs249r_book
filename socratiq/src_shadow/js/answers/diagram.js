// Draws the diagram that a question asked for. The answer and the diagram are requested
// together, and either can finish first, so each waits here for the other.
import { bookVolume } from "../../../src_shared/volume.mjs";
import { buildStudySystemPrompt } from "../../../src_shared/tutor-policy.mjs";
import { DEFAULT_PROVIDER } from "../../configs/env_configs.js";
import { getConfigs } from "../../configs/client.config.js";
import { tryMultipleProvidersSingle } from "../libs/agents/cloudflareAgent.js";
import { renderMermaidFlow } from "../libs/diagram/mermaid.js";
import { insertDiagramElements, removeSkeletonLoaders } from "../libs/utils/utils.js";
import { saveChatHistory, session } from "../session.js";
import { getCurrentPageUrl } from "../utils/textExtractor.js";

const diagramConfig = getConfigs("mermaid_diagram");

// By request ID: diagrams without an answer yet, as {html} or {failed}, and answers
// without a diagram yet, as {message, previewId}.
const readyDiagrams = new Map();
const waitingAnswers = new Map();

// Returns the diagram and forgets it, or undefined if it is not ready.
export function claimDiagram(id) {
  const diagram = readyDiagrams.get(id);
  readyDiagrams.delete(id);
  return diagram;
}

export function waitForDiagram(id, message, previewId) {
  waitingAnswers.set(id, { message, previewId });
}

// The message waiting for this diagram, unless its question was sent again since.
function takeWaitingMessage(id) {
  const waiting = waitingAnswers.get(id);
  waitingAnswers.delete(id);
  return waiting?.message.querySelector(`#${waiting.previewId}`) ? waiting.message : null;
}

export async function drawDiagram(text, id) {
  let diagram;
  try {
    const prompt = `${diagramConfig.get_field("prompt")}\n${text}`;
    const systemPrompt = buildStudySystemPrompt({
      task: "diagram",
      level: session.level,
      blooms: session.blooms,
      url: getCurrentPageUrl(),
      volume: bookVolume(),
    });
    const result = await renderMermaidFlow(
      await tryMultipleProvidersSingle({
        systemPrompt,
        prompt,
        provider: DEFAULT_PROVIDER,
        includePreferences: false,
      })
    );
    if (!result.success) throw new Error(result.error || "Failed to render diagram");
    diagram = { html: result.element.outerHTML };
  } catch (error) {
    console.error("Could not draw the diagram:", error);
    // Kept, so that the answer does not wait for a diagram that will not come.
    diagram = { failed: true };
  }
  if (!waitingAnswers.has(id)) {
    readyDiagrams.set(id, diagram);
    return;
  }
  const message = takeWaitingMessage(id);
  if (!message) return;
  removeSkeletonLoaders(message);
  if (!diagram.failed) insertDiagramElements(diagram.html, message);
  await saveChatHistory(message).catch(error => console.error("Could not save the chat:", error));
}
