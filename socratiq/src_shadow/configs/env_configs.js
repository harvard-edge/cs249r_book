// Site settings for the Study tools: gateway URLs, storage keys and AI models.
// The production gateway address and shared model live in src_shared/provider-config.js.
import { SOCRATIQ_API_BASE, SHARED_PROVIDER, MAX_OUTPUT_TOKENS } from '../../src_shared/provider-config.js';
export { MAX_OUTPUT_TOKENS };

export const WORKER_URL_AI = SOCRATIQ_API_BASE + "/ai"
export const WORKER_URL_AI_STREAM = SOCRATIQ_API_BASE + "/ai/stream"

export const SIZE_LIMIT_LLM_CALL = 6000;
export const STORAGE_KEY_CHAPTERS = 'chapter_progress_data';
// Public checksum salt for PDF progress reports. It is visible in this source,
// so the checksum detects accidental edits; it cannot prove who made a report.
export const APP_SECRET = 'MyS1SML_v!_report';
// Older reports added the generating browser's local year to this prefix.
export const LEGACY_APP_SECRET_PREFIX = 'MyS1SML_v!_';

// The subject named in the AI prompts. Change it for another textbook.
export const MAIN_TOPIC = 'MLSysBook.AI: Principles and Practices of Machine Learning Systems Engineering';

// Model used for each provider. The shared gateway supports only DEFAULT_PROVIDER.
export const DEFAULT_PROVIDER = SHARED_PROVIDER.name.toUpperCase();
export const PROVIDER_MODELS = {
  GROQ:        { model: SHARED_PROVIDER.studyModel,                        stream: SHARED_PROVIDER.stream },
  GEMINI:      { model: 'gemini-2.5-flash',                                  stream: true  },
  CEREBRAS:    { model: 'gpt-oss-120b',                                      stream: true  },
  SAMBANOVA:   { model: 'gpt-oss-120b',                                      stream: true  },
  MISTRAL:     { model: 'mistral-tiny',                                      stream: true  },
  OPENAI:      { model: 'deepseek/deepseek-chat-v3.1:free',                  stream: true  },
  HUGGINGFACE: { model: 'meta-llama/Llama-3.1-8B-Instruct:featherless-ai',  stream: false },
  AWAN:        { model: 'Meta-Llama-3.1-70B-Instruct',                       stream: true  },
};
