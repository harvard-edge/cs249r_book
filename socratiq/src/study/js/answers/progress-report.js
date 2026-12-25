// Writes the progress report: an evaluation of quiz results with two charts.
import { bookVolume } from "../../../shared/volume.mjs";
import { buildStudySystemPrompt } from "../../../shared/tutor-policy.mjs";
import {
  getConfigs, NO_NEW_QUIZZES_MESSAGE, NO_QUIZZES_MESSAGE, PROGRESSREPORTAGENTPROCESS,
} from "../../configs/client.config.js";
import { updateMarkdownPreview } from "../components/markdown/streamdown_markdown.js";
import { recordEvaluatedReportHistory } from "../components/progressReport/progressReport.js";
import { addProgress, injectProgress, removeElementById, showProgressItem } from "../components/progress/progress.js";
import { serviceName, tryMultipleProvidersStream } from "../libs/agents/cloudflareAgent.js";
import { renderMermaidDiagram } from "../libs/diagram/mermaid.js";
import { get_message_element, get_reference_buttons } from "../libs/messaging/messages.js";
import { replaceElementsWithErrorNotice } from "../libs/utils/cleanup.js";
import { getDBInstance } from "../libs/utils/indexDb.js";
import { fillPromptTemplate } from "../libs/utils/prompt_templater.js";
import {
  add_copy_paste_share_buttons,
  alert,
  assignUniqueIdsToElementAndChildren,
  insertAtProportionalPoints,
  scrollToTopSmooth,
  updateCloneAttributes,
} from "../libs/utils/utils.js";
import { saveChatHistory, session } from "../session.js";
import { getCurrentPageUrl } from "../utils/textExtractor.js";
import { loaderMarkdown, markPreparing, showIncompleteAnswer, withIncompleteNote } from "./shared.js";

const reportConfig = getConfigs("progress_report");

// Evaluates the quiz results in text and adds the two charts, if there are any.
export async function reportProgress(text, xyChart, quadrantChart) {
  let prepared;
  try {
    const dbManager = await getDBInstance();
    if (!dbManager || !dbManager.db) {
      throw new Error("Database not properly initialized");
    }

    const clone = get_message_element(session.root, "ai");

    updateCloneAttributes(clone, text, "progress_report");
    clone.querySelector(".difficulty-dropdown")?.remove();
    prepared = markPreparing(clone);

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

    await updateMarkdownPreview(loaderMarkdown, clone);
    if (clone.isConnected) scrollToTopSmooth(session.root);

    progressCount += 1;
    showProgressItem(progress, progressCount);

    let new_ans = "";
    let interruption = "";

    if (text.includes("No new quiz attempts since last report")) {
      await updateMarkdownPreview(NO_NEW_QUIZZES_MESSAGE, clone, '', '', { parseIncomplete: false });
      new_ans = NO_NEW_QUIZZES_MESSAGE;
    } else if (
      text.includes("No Study quiz attempts saved yet") ||
      text.includes("It looks like you haven't taken any quizzes yet!")
    ) {
      await updateMarkdownPreview(NO_QUIZZES_MESSAGE, clone, '', '', { parseIncomplete: false });
      new_ans = NO_QUIZZES_MESSAGE;
    } else {
      // An evaluation that one AI service wrote is not sent to another.
      const service = serviceName();
      const previousEvaluation = lastReport?.metadata?.service === service && typeof lastReport.content === "string"
        ? lastReport.content.trim()
        : "";
      const previousBlock = previousEvaluation
        ? `PREVIOUS EVALUATION (same service):\n${previousEvaluation}\n\n!! End of previous evaluation !!`
        : "Note: This is the learner's first progress report on this AI service.";
      const prompt = fillPromptTemplate(reportConfig.get_field("prompt"), {
        progress_report: text,
        previous_evaluation_block: previousBlock,
      });

      const params = {
        systemPrompt: buildStudySystemPrompt({
          task: "progressReport",
          level: session.level,
          blooms: session.blooms,
          url: getCurrentPageUrl(),
          volume: bookVolume(),
          hasPreviousEvaluation: Boolean(previousEvaluation),
        }),
        prompt,
        messages: [{ role: "user", content: prompt }],
        model: session.model,
      };

      progressCount += 1;
      showProgressItem(progress, progressCount);

      let count = 0;

      progressCount += 1;
      showProgressItem(progress, progressCount);

      try {
        for await (let chunk of tryMultipleProvidersStream(params)) {
          if (count === 0) {
            progressCount += 1;
            showProgressItem(progress, progressCount);
          }
          count += 1;
          new_ans += chunk;

          await updateMarkdownPreview(new_ans, clone);
        }
        await updateMarkdownPreview(new_ans, clone, '', '', { parseIncomplete: false });

        const reportData = {
          id: Date.now(),
          date: new Date().toISOString(),
          content: new_ans,
          originalText: text,
          metadata: {
            model: session.model,
            service,
            timestamp: Date.now(),
          },
        };

        await dbManager.add("progressReports", reportData);
        await recordEvaluatedReportHistory(text);
      } catch (error) {
        console.error("Error processing streamed response:", error);
        if (error.incomplete && new_ans) {
          interruption = error.message;
          await showIncompleteAnswer(new_ans, interruption, clone);
          alert(session.root, interruption, "error");
        } else {
          await updateMarkdownPreview(new_ans || "The progress report could not be generated. Please try again.", clone, '', '', { parseIncomplete: false });
          alert(session.root, error + ". Please try again.", "error");
        }
      }
    }

    const markdownContainer = clone.querySelector(
      ".markdown-preview-container"
    );

    if (markdownContainer && xyChart && quadrantChart) {
      const trends = await createChart(xyChart, { className: "xy-chart", height: 350, title: "Quiz Performance Trends" });
      const quadrants = await createChart(quadrantChart, { className: "quadrant-chart", height: 440 });
      if (trends && quadrants) insertAtProportionalPoints(markdownContainer, trends, quadrants);
    }

    const ref_buttons_container = get_reference_buttons(session.root, clone, []);

    add_copy_paste_share_buttons(
      session.root,
      clone,
      ref_buttons_container,
      interruption ? withIncompleteNote(new_ans, interruption) : new_ans + "\n\n---\n---\n---\n"
    );

    await removeElementById(clone, "progress");

    assignUniqueIdsToElementAndChildren(clone);
    if (clone.isConnected) scrollToTopSmooth(session.root);
    replaceElementsWithErrorNotice("skeleton-loader", clone);
    prepared();
    await saveChatHistory(clone);
  } catch (error) {
    console.error("Could not write the progress report:", error);
    alert(
      session.root,
      "An error occurred while processing the progress report",
      "error"
    );
  } finally {
    prepared?.();
  }
}

// Draws a chart in a framed box. Returns null if it cannot be drawn.
async function createChart(data, { className, height, title: heading }) {
  try {
    const result = await renderMermaidDiagram(data);
    if (!result.success) throw new Error(result.error || "The chart was not rendered");

    const container = document.createElement("div");
    container.className = `chart-container ${className}`;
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

    if (heading) {
      const title = document.createElement("h3");
      title.textContent = heading;
      title.style.cssText = `
        margin-bottom: 1rem;
        font-weight: 600;
        color: #1f2937;
        width: 100%;
        text-align: center;
      `;
      container.appendChild(title);
    }

    const chartWrapper = document.createElement("div");

    chartWrapper.style.cssText = `
      width: 100%;
      height: ${height}px;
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
    return container;
  } catch (error) {
    console.error(`Could not draw the ${className}:`, error);
    return null;
  }
}
