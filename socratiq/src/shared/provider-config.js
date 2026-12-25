// Public routing, model names, and shared gateway sampling defaults only.
// Provider credentials belong exclusively to the Cloudflare Worker gateway.
export const SOCRATIQ_API_BASE = 'https://mlsysbook.ai/api/socratiq';
export const MAX_OUTPUT_TOKENS = 2048;

// Default sampling for the shared gateway: lower temperature for strict JSON
// assessments (quizzes and flashcard decks) and balanced temperature for chat.
export const SHARED_SAMPLING = Object.freeze({
  chatTemperature: 0.4,
  structuredTemperature: 0.2,
});

// The public gateway currently supports this provider. Adding a provider requires
// a server adapter and verification before it can become a browser default.
export const SHARED_PROVIDER = Object.freeze({
  name: 'groq',
  target: 'https://api.groq.com/openai/v1/chat/completions',
  readerModel: 'openai/gpt-oss-120b',
  studyModel: 'openai/gpt-oss-20b',
  reasoningEffort: 'low',
  stream: true,
});
