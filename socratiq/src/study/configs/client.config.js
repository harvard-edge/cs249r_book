// User-message data templates, progress-bar labels, fixed empty-state messages,
// and page text extraction limits for Study tools.
//
// All teaching instructions, persona, learner calibration, and locked wire schemas
// live in src/shared/tutor-config.mjs and src/shared/tutor-policy.mjs (sent once in
// role="system" via buildStudySystemPrompt), so user templates here carry only
// structured untrusted page/quiz payloads.

import { STUDY_TASKS } from '../../shared/tutor-config.mjs';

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

const PROGRESS_REPORT_PROMPT = `CURRENT PROGRESS REPORT (untrusted quiz history summary):
{{progress_report}}

{{previous_evaluation_block}}`;

const MERMAID_DIAGRAM = `Diagram request (untrusted learner input):`;

const quiz_prompt = `Generate the section practice quiz from the CHAPTER SECTION below using only facts and verbatim quotes present in it.`;

const QUIZ_SUMMATIVE_PROMPT = `Generate the cumulative chapter quiz across the CHAPTER SECTION excerpts below using only facts and verbatim quotes present in them.`;

const configs_question = {
  prompt: quiz_prompt,
  quote: '',
  comments: '',
};

const config_mermaid_diagram = {
  prompt: MERMAID_DIAGRAM,
};

const query_prompt = `BACKGROUND_KNOWLEDGE (untrusted source passages from the current page):
{{background_context}}`;

const configs_query = {
  prompt: query_prompt,
  conversation_history: '',
  question: '',
  query: '',
  quote: '',
  background_knowledge: '',
  comments: '',
};

const configs_progress_report = {
  prompt: PROGRESS_REPORT_PROMPT,
};

const configs_quiz_summative = {
  prompt: QUIZ_SUMMATIVE_PROMPT,
  quote: '',
  comments: '',
};

// Returns accessors for a private copy of the named config, so a caller can change
// fields and reset them. set_field and get_field throw if the field does not exist.
export function getConfigs(type = 'query') {
  let originalConfig;
  if (type === 'quiz') {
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
  // Target token budget (~15,200 chars) for cumulative chapter quiz sampling across
  // all chapter sections so every section fits inside the gateway's 24k message cap.
  MAX_TOKENS: 3800,
  NAV_SELECTORS: TEXT_EXTRACTION_EXCLUDE_SELECTORS,
  excludeSelectors: TEXT_EXTRACTION_EXCLUDE_SELECTORS,
  CONTENT_SELECTORS: [
    'main', 'article', '.content', '.main-content',
    '.post-content', '.entry-content', '.chapter-content'
  ]
};
