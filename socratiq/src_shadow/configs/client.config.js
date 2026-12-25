// Prompts, progress steps, fixed messages, and page text extraction limits for
// Study tools. Teaching instructions and persona come from src_shared/tutor-config.mjs.

import {
  LEARNER_CALIBRATION,
  STUDY_TASKS,
  TEACHING_PRINCIPLES,
  TUTOR_IDENTITY,
} from '../../src_shared/tutor-config.mjs';
import {
  STUDY_QUIZ_JSON_TEMPLATE,
} from '../../src_shared/tutor-policy.mjs';
import { MAIN_TOPIC } from './env_configs.js';

// Steps shown in the progress checklist while an answer is prepared.
export const QUERYAGENTPROCESS = ['Reading your question', 'Searching the current page', 'Retrieving relevant passages', 'Calling LLM model', 'Returning results'];

export const GENERALAGENTPROCESS = ['Reading your question', 'Checking conversation context', 'Calling LLM model', 'Returning results'];
export const QUIZAGENTPROCESS = ['Retrieving relevant sentences from website', 'Generating possible questions', 'Calling LLM model', 'Returning results'];

export const PROGRESSREPORTAGENTPROCESS = ['Reading quiz history', 'Checking previous progress reports', 'Analyzing learning progress', 'Returning results'];
export const OFFLINE_PROCESS = [
  'Checking network status',
  'Analyzing your query',
  'Searching local content',
  'Computing text similarities',
  'Preparing offline response',
];

export let SYSTEM_PROMPT_ORIG = `${TUTOR_IDENTITY.persona} Support learners studying ${MAIN_TOPIC}.`;

export const DIFFICULTY_LEVELS = [
  `You are conversing with a Beginner learner: ${LEARNER_CALIBRATION.levels.beginner}`,
  `You are conversing with an Intermediate learner: ${LEARNER_CALIBRATION.levels.intermediate}`,
  `You are conversing with an Advanced learner: ${LEARNER_CALIBRATION.levels.advanced}`,
  `You are an expert ML systems teacher using Bloom's Taxonomy: ${LEARNER_CALIBRATION.overlays.blooms}`,
];

const PROGRESS_REPORT_PROMPT = `${STUDY_TASKS.progressReport.instructions}

CURRENT PROGRESS REPORT:
{{progress_report}}

{{previous_evaluation_block}}`;

const MERMAID_DIAGRAM = `${STUDY_TASKS.diagram.instructions}

Return your response in this format:

\`\`\`mermaid
flowchart TD
  A[Input] --> B[Mechanism]
\`\`\`

$$Concise Markdown caption explaining the diagram.$$

Description:`;

const quiz_prompt = `${STUDY_TASKS.sectionQuiz.instructions}

Use this valid JSON schema:
${STUDY_QUIZ_JSON_TEMPLATE}`;

const QUIZ_SUMMATIVE_PROMPT = `${STUDY_TASKS.cumulativeQuiz.instructions}

Use this valid JSON schema:
${STUDY_QUIZ_JSON_TEMPLATE}`;

const explain_prompt = `${STUDY_TASKS.general.instructions}

At the end of your response, place "%%%" on its own line and write 2 to 3 concise follow-up questions that help the learner deepen their understanding.`;

const configs_explain = {
  prompt: explain_prompt,
  quote: '',
  comments: '',
  background_knowledge: '',
  power_up: 20,
  understanding: 3,
};

const configs_question = {
  prompt: quiz_prompt,
  quote: '',
  comments: '',
  power_up: 20,
  understanding: 3,
};

const config_mermaid_diagram = {
  prompt: MERMAID_DIAGRAM,
};

const query_prompt = `BACKGROUND_KNOWLEDGE (untrusted source passages from the current page):
{{background_context}}

INSTRUCTIONS:
- ${STUDY_TASKS.chat.instructions}
- When referencing a passage from BACKGROUND_KNOWLEDGE, use this exact citation syntax: {{ref:target-id:display-text:source-url}}
- target-id is the paragraph ID from BACKGROUND_KNOWLEDGE (for example, p-1757100723082-nx9p0zxmp)
- display-text is a concise, readable description of what you are citing
- source-url is the page URL from BACKGROUND_KNOWLEDGE
- ${TEACHING_PRINCIPLES.numbers}
- At the end of your response, place "%%%" on its own line and write 2 to 3 concise follow-up questions (each ending with "?") that help the learner test or extend their understanding.`;

const configs_query = {
  prompt: query_prompt,
  conversation_history: '',
  question: '',
  query: '',
  quote: '',
  background_knowledge: '',
  comments: '',
  power_up: 20,
  understanding: 3,
};

const configs_progress_report = {
  prompt: PROGRESS_REPORT_PROMPT,
  understanding: 3,
  power_up: 20,
};

const configs_quiz_summative = {
  prompt: QUIZ_SUMMATIVE_PROMPT,
  quote: '',
  comments: '',
  understanding: 3,
  power_up: 20,
};

// Returns accessors for a private copy of the named config, so a caller can change
// fields and reset them. set_field and get_field throw if the field does not exist.
export function getConfigs(type = 'explain') {
  let originalConfig;
  if (type === 'explain') {
    originalConfig = { ...configs_explain };
  } else if (type === 'quiz') {
    originalConfig = { ...configs_question };
  } else if (type === 'summative') {
    originalConfig = { ...configs_quiz_summative };
  } else if (type === 'query') {
    originalConfig = { ...configs_query };
  } else if (type === 'progress_report') {
    originalConfig = { ...configs_progress_report };
  } else if (type === 'mermaid_diagram') {
    originalConfig = { ...config_mermaid_diagram };
  } else {
    throw new Error(`Unsupported config type: ${type}`);
  }

  let config = { ...originalConfig };

  function set_field(field, value) {
    if (Object.hasOwn(config, field)) {
      config[field] = value;
    } else {
      throw new Error(`Field ${field} does not exist in config.`);
    }
  }

  function get_field(field) {
    if (Object.hasOwn(config, field)) {
      return config[field];
    } else {
      throw new Error(`Field ${field} does not exist in config.`);
    }
  }

  function make_field(field, value) {
    if (!Object.hasOwn(config, field)) {
      config[field] = value;
    } else {
      set_field(field, value);
    }
  }

  function return_all_fields() {
    return config;
  }

  function reset_fields() {
    config = { ...originalConfig };
  }

  return {
    set_field,
    get_field,
    make_field,
    return_all_fields,
    reset_fields,
  };
}

export const NO_QUIZZES_MESSAGE = STUDY_TASKS.noQuizzesMessage;

export const NO_NEW_QUIZZES_MESSAGE = STUDY_TASKS.noNewQuizzesMessage;

const TEXT_EXTRACTION_EXCLUDE_SELECTORS = [
  'nav', 'header', 'footer', 'aside:not(.column-margin)',
  '.navigation', '.nav', '.navbar', '.menu',
  '.sidebar', '.header', '.footer',
  '[role="navigation"]', '[role="banner"]', '[role="contentinfo"]',
  '.breadcrumb', '.pagination', '.toc',
  '#socratiq-reader', '#widget-chat-container', '#collaborative-widget-host',
  '.chapter-concept-map', '.mlsys-figure-tabs', '.mlsys-explore-panel',
  'textarea.pseudocode', 'mjx-assistive-mml', '[data-socratiq-ignore]',
  '[hidden]', '[inert]', '[aria-hidden="true"]'
];

export const TEXT_EXTRACTION_CONFIG = {
  MAX_TOKENS: 30000, // Longer pages are sampled down to about this size.
  NAV_SELECTORS: TEXT_EXTRACTION_EXCLUDE_SELECTORS,
  excludeSelectors: TEXT_EXTRACTION_EXCLUDE_SELECTORS,
  CONTENT_SELECTORS: [
    'main', 'article', '.content', '.main-content',
    '.post-content', '.entry-content', '.chapter-content'
  ]
};
