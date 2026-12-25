// Sends chat and quiz requests to the learner's own AI service if one is enabled,
// and to the shared Cloudflare gateway otherwise. The shared path uses one provider.

import { TokenCounter } from "../utils/tokenCounter.js";
import { CustomAPIAdapter } from "./custom-api-adapter.js";
import { WORKER_URL_AI, WORKER_URL_AI_STREAM, PROVIDER_MODELS, DEFAULT_PROVIDER, MAX_OUTPUT_TOKENS } from "../../../configs/env_configs.js";
import { SHARED_PROVIDER, SHARED_SAMPLING } from '../../../../shared/provider-config.js';
import { readLearnerPreferences } from '../../../../shared/preferences.js';
import { withLearnerCalibration } from '../../../../shared/calibration.mjs';

const providerConfigs = PROVIDER_MODELS;
const MAX_STUDY_USER_MESSAGE_CHARS = 18_000;
const MAX_STUDY_TOTAL_CHARS = 30_000;
const MAX_STUDY_MESSAGES = 24;
const LEARNER_QUESTION_MARKER = '\n\nLEARNER QUESTION:\n';

function boundUserTurnPreservingQuestion(content, maxChars = MAX_STUDY_USER_MESSAGE_CHARS) {
  if (typeof content !== 'string' || content.length <= maxChars) return content;
  const note = '\n\n[Content truncated due to size limits]';
  const markerIndex = content.lastIndexOf(LEARNER_QUESTION_MARKER);
  if (markerIndex !== -1) {
    const questionTail = content.slice(markerIndex);
    if (questionTail.length + note.length < maxChars) {
      const budgetForContext = maxChars - questionTail.length - note.length;
      const prefix = content.slice(0, budgetForContext);
      const boundary = Math.max(prefix.lastIndexOf('\n'), prefix.lastIndexOf(' '));
      const trimmedContext = boundary > Math.floor(budgetForContext * 0.8) ? prefix.slice(0, boundary) : prefix;
      return `${trimmedContext}${note}${questionTail}`;
    }
  }
  const budget = Math.max(0, maxChars - note.length);
  const prefix = content.slice(0, budget);
  const boundary = Math.max(prefix.lastIndexOf('\n'), prefix.lastIndexOf(' '));
  return (boundary > Math.floor(budget * 0.85) ? prefix.slice(0, boundary) : prefix) + note;
}

function boundStudyMessages(messages) {
  const bounded = messages.map(msg => ({ ...msg }));
  for (let i = bounded.length - 1; i >= 0; i -= 1) {
    if (bounded[i].role === 'user' && typeof bounded[i].content === 'string' && bounded[i].content.length > MAX_STUDY_USER_MESSAGE_CHARS) {
      bounded[i].content = boundUserTurnPreservingQuestion(bounded[i].content, MAX_STUDY_USER_MESSAGE_CHARS);
    }
  }
  const totalChars = list => list.reduce((sum, msg) => sum + String(msg.content ?? '').length, 0);
  // Drop oldest middle history turns first while preserving system policy and the current user turn.
  while (bounded.length > 2 && (bounded.length > MAX_STUDY_MESSAGES || totalChars(bounded) > MAX_STUDY_TOTAL_CHARS)) {
    const firstNonSystem = bounded.findIndex((msg, idx) => msg.role !== 'system' && idx < bounded.length - 1);
    if (firstNonSystem === -1) break;
    bounded.splice(firstNonSystem, 1);
  }
  return bounded;
}

function getApiUrl(isStreaming = false) {
  return isStreaming ? WORKER_URL_AI_STREAM : WORKER_URL_AI;
}

function serializeResponse(response, isStreaming = false) {
  if (isStreaming) {
    return response.choices?.[0]?.delta?.content ||
      response.candidates?.[0]?.content?.parts?.map(part => part.text || '').join('') || '';
  } else {
    return response.choices?.[0]?.message?.content || 
           response.candidates?.[0]?.content?.parts?.map(part => part.text || '').join('') ||
           response.text || 
           (typeof response.message === 'string' ? response.message : '');
  }
}

function requestMessages(params) {
  const messages = params.messages?.length ? params.messages : [{ role: 'user', content: params.prompt || '' }];
  return params.systemPrompt ? [{ role: 'system', content: params.systemPrompt }, ...messages] : messages;
}

// A length/filter/tool finish is not a completed text answer or quiz.
function validateCompletion(result) {
  const reason = result.choices?.[0]?.finish_reason;
  if (reason && reason !== 'stop') {
    throw new Error(`Provider response did not complete (finish_reason: ${reason})`);
  }
}

// The endpoint follows the requested transport. A provider can still require
// a non-streaming payload and return JSON through the streaming endpoint.
async function sendProviderRequest({prompt, provider, signal, suppliedMessages, learnerPreferences, includePreferences = true, temperature, top_p, streaming}) {
  provider = provider.toUpperCase();
  const config = providerConfigs[provider];
  if (!config) throw new Error(`Unknown provider: ${provider}`);

  // Never truncate a supplied system policy; bound oversized user messages and history below the gateway's 24k/32k limits.
  const messages = boundStudyMessages(
    withLearnerCalibration(
      suppliedMessages?.length ? suppliedMessages : [{role: 'user', content: prompt}],
      learnerPreferences ?? readLearnerPreferences(),
      { includePreferences },
    ),
  );
  TokenCounter.logTokenUsage(messages, `${provider} ${streaming ? 'Streaming' : 'Single'} Request`);
  if (TokenCounter.wouldExceedLimit(messages, TokenCounter.getSafeGroqLimit())) {
    console.warn(`Request too large for ${provider}, attempting to optimize...`);
  }

  const resolvedTemperature = temperature ?? config.temperature ?? SHARED_SAMPLING.chatTemperature;
  const resolvedTopP = top_p ?? config.top_p;
  const apiUrl = getApiUrl(streaming);
  const targetUrl = getTargetUrl(provider);
  const response = await fetch(`${apiUrl}?url=${encodeURIComponent(targetUrl)}&provider=${provider.toLowerCase()}`, {
    method: 'POST',
    referrerPolicy: 'no-referrer',
    credentials: 'omit',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({
      messages,
      model: config.model,
      max_tokens: MAX_OUTPUT_TOKENS,
      temperature: resolvedTemperature,
      ...(resolvedTopP !== undefined ? { top_p: resolvedTopP } : {}),
      ...(config.reasoningEffort ? { reasoning_effort: config.reasoningEffort } : {}),
      stream: streaming && config.stream !== false,
    }),
    signal,
  });
  if (response.ok) return response;
  if (response.status === 429) {
    throw new Error(`Rate limit exceeded for ${provider}. Please try again in a moment or reduce your request size.`);
  }
  throw new Error(`${provider} failed with status ${response.status}: ${response.statusText}`);
}

async function readProviderJSON(response) {
  const result = await response.json();
  validateCompletion(result);
  if (result.error) throw new Error(result.error.message || result.error.code || 'Provider returned an error');
  const content = serializeResponse(result);
  if (!content) throw new Error('No content received from provider');
  return content;
}

// prompt is used only if suppliedMessages is empty.
async function callProviderSingle(prompt, provider = DEFAULT_PROVIDER, signal, suppliedMessages, learnerPreferences, { includePreferences = true, temperature, top_p } = {}) {
  try {
    const response = await sendProviderRequest({prompt, provider, signal, suppliedMessages, learnerPreferences, includePreferences, temperature, top_p, streaming:false});
    return await readProviderJSON(response);
  } catch (error) {
    if (error.name === 'AbortError') throw new Error('Request was cancelled');
    throw error;
  }
}

// Yields text as it arrives. Throws if the stream ends before the provider reports a
// normal finish, even after text was yielded.
async function* callProviderStream(prompt, provider = DEFAULT_PROVIDER, signal, suppliedMessages, learnerPreferences, { includePreferences = true, temperature, top_p } = {}) {
  try {
    const response = await sendProviderRequest({prompt, provider, signal, suppliedMessages, learnerPreferences, includePreferences, temperature, top_p, streaming:true});
    if (response.headers.get('content-type')?.includes('application/json')) {
      yield await readProviderJSON(response);
      return;
    }
    if (!response.body) throw new Error('Provider returned no response body');
    const reader = response.body.getReader();
    const decoder = new TextDecoder();
    let buffer = '';
    let hasContent = false;
    const parseLine = line => {
      if (!line.startsWith('data:')) return null;
      const data = line.slice(5).trim();
      if (!data) return null;
      if (data === '[DONE]') return { done: true };
      const result = JSON.parse(data);
      if (result.error) throw new Error(result.error.message || result.error.code || 'Provider stream returned an error');
      validateCompletion(result);
      return { content: serializeResponse(result, true), done: result.choices?.[0]?.finish_reason === 'stop' };
    };
    try {
      let done = false;
      while (!done) {
        const chunk = await reader.read();
        done = chunk.done;
        buffer += decoder.decode(chunk.value, { stream: !done });
        const lines = buffer.split('\n');
        buffer = done ? '' : lines.pop() || '';
        for (const line of lines) {
          const event = parseLine(line.replace(/\r$/, ''));
          if (event?.content) {
            hasContent = true;
            yield event.content;
          }
          if (event?.done) {
            if (!hasContent) throw new Error('No content received from streaming response');
            return;
          }
        }
      }
      throw new Error('Provider stream ended before completion');
    } finally {
      await reader.cancel().catch(() => {});
      reader.releaseLock();
    }

  } catch (error) {
    if (error.name === 'AbortError') throw new Error('Request was cancelled');
    throw error;
  }
}

function getTargetUrl(provider) {
  provider = provider.toUpperCase();
  const urls = {
    GROQ: SHARED_PROVIDER.target,
    GEMINI: "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent",
  };
  
  if (!urls[provider]) throw new Error(`Unknown provider: ${provider}`);
  return urls[provider];
}

// Returns the whole answer.
async function tryMultipleProvidersSingle(params) {
  // An explicitly selected custom service is a privacy boundary. Never send its
  // failed request to the hosted service without the learner changing settings.
  const settings = getCurrentSettings();
  const includePreferences = params.includePreferences !== false;
  if (settings?.customAPI?.enabled) {
    if (!CustomAPIAdapter.hasCustomAPIConfig(settings)) throw new Error('Complete your custom API settings, or disable the custom API to use the shared service.');
    const byokController = new AbortController();
    const byokTimeout = setTimeout(() => byokController.abort(), 60000);
    try {
      const customResult = CustomAPIAdapter.callCustomAPI(
        params.prompt,
        settings,
        false,
        withLearnerCalibration(requestMessages(params), params.learnerPreferences ?? readLearnerPreferences(), { includePreferences }),
        byokController.signal,
      );
      if (customResult) {
        let fullResponse = '';
        for await (const chunk of customResult) {
          fullResponse += chunk;
        }
        if (!fullResponse) throw new Error('Custom API returned no content');
        return fullResponse;
      }
    } catch (error) {
      if (error.incomplete) throw error;
      throw new Error('Your custom API request failed. Check its endpoint, model, and credentials, or disable the custom API to use the shared service.');
    } finally {
      clearTimeout(byokTimeout);
    }
    throw new Error('Your custom API returned no answer. Check its settings, or disable the custom API to use the shared service.');
  }

  const preferredOrder = [params.provider || DEFAULT_PROVIDER];
  const controller = new AbortController();
  const { signal } = controller;

  let lastError = null;

  for (const provider of preferredOrder) {
    try {
      const result = await callProviderSingle(params.prompt, provider, signal, requestMessages(params), params.learnerPreferences, { includePreferences, temperature: params.temperature, top_p: params.top_p });
      return result;
    } catch (error) {
      lastError = error;
      console.error(`${provider} failed:`, error);
      // A cancelled request must not be sent again.
      if (error.message === "Request was cancelled") {
        throw error;
      }
    }
  }

  throw new Error(`All providers failed. Last error: ${lastError.message}`);
}

// For a stream that broke off after some text had arrived. The caller keeps that text.
function interruptedError(cause) {
  const error = new Error('The connection ended before the answer was complete. Please try again.', { cause });
  error.incomplete = true;
  return error;
}

// Yields the answer in chunks. An error with incomplete set means that the chunks so far
// are part of an answer.
async function* tryMultipleProvidersStream(params) {
  // A custom API failure must not forward the learner's prompt to another service.
  const settings = getCurrentSettings();
  const includePreferences = params.includePreferences !== false;
  if (settings?.customAPI?.enabled) {
    if (!CustomAPIAdapter.hasCustomAPIConfig(settings)) throw new Error('Complete your custom API settings, or disable the custom API to use the shared service.');
    let received = false;
    const byokController = new AbortController();
    const byokTimeout = setTimeout(() => byokController.abort(), 60000);
    try {
      const customResult = CustomAPIAdapter.callCustomAPI(
        params.prompt,
        settings,
        true,
        withLearnerCalibration(requestMessages(params), params.learnerPreferences ?? readLearnerPreferences(), { includePreferences }),
        byokController.signal,
      );
      if (customResult) {
        for await (const chunk of customResult) {
          if (chunk) { received = true; yield chunk; }
        }
        if (!received) throw new Error('Custom API returned no content');
        return;
      }
    } catch (error) {
      if (error.incomplete) throw error;
      if (received) throw interruptedError(error);
      throw new Error('Your custom API request failed. Check its endpoint, model, and credentials, or disable the custom API to use the shared service.');
    } finally {
      clearTimeout(byokTimeout);
    }
    throw new Error('Your custom API returned no answer. Check its settings, or disable the custom API to use the shared service.');
  }

  const preferredOrder = [params.provider || DEFAULT_PROVIDER];
  const controller = new AbortController();
  const { signal } = controller;

  // Stop a stream that has not finished after 60 seconds.
  const timeoutId = setTimeout(() => {
    console.warn('Stream timeout reached, aborting request');
    controller.abort();
  }, 60000);

  let lastError = null;

  try {
  for (const provider of preferredOrder) {
    let hasYieldedContent = false;
    try {
      const generator = callProviderStream(params.prompt, provider, signal, requestMessages(params), params.learnerPreferences, { includePreferences, temperature: params.temperature, top_p: params.top_p });

      for await (const chunk of generator) {
        hasYieldedContent = true;
        yield chunk;
      }

      if (hasYieldedContent) {
        clearTimeout(timeoutId);
        return;
      } else {
        throw new Error(`No content received from ${provider}`);
      }
    } catch (error) {
      lastError = error;
      console.error(`${provider} failed:`, error);
      // Trying again after some text was shown would repeat it.
      if (hasYieldedContent || error.message === "Request was cancelled") {
        clearTimeout(timeoutId);
        throw hasYieldedContent && !error.incomplete ? interruptedError(error) : error;
      }
    }
  }

  throw new Error(`All providers failed. Last error: ${lastError?.message || 'No response'}`);
  } finally {
    clearTimeout(timeoutId);
  }
}

/**
 * Build chat messages from a quiz request: { prompt, quote, systemPrompt, messages, ... }.
 * quote is the chapter section text. The caller uses only the messages and
 * metadata.context of the result, not its model or temperature.
 */
function translateLegacyQuizFormat(legacyParams) {
  // Preserve decimals, formulas and URLs verbatim. Prefer a whitespace
  // boundary near the cap when the final token would otherwise be split.
  let optimizedQuote = legacyParams.quote;
  if (optimizedQuote?.length > 16000) {
    const prefix = optimizedQuote.slice(0, 16000);
    const boundary = Math.max(prefix.lastIndexOf(' '), prefix.lastIndexOf('\n'));
    optimizedQuote = (boundary > 14500 ? prefix.slice(0, boundary) : prefix)
      + '\n\n[Chapter section truncated due to size limits]';
  }

  const fullPrompt = `${legacyParams.prompt}\n\nCHAPTER SECTION: ${optimizedQuote}`;
  
  return {
    messages: requestMessages({ ...legacyParams, prompt: fullPrompt }),
    metadata: {
      context: legacyParams.context
    }
  };
}

// Keep page metadata local even when the provider supplies a source reference.
function annotateQuestion(question, index, context) {
  if (!question.sourceReference || question.sourceReference.includes('not provided by AI')) {
    const source = context ? `"${context.title}"` : 'the current page section';
    question.sourceReference = `Based on content from ${source} (Question ${index + 1})`;
  }
  question.sourceLabel = context ? context.title : 'Current Page Section';
  question.sourceUrl = context ? context.url : window.location.href;
  question.sourcePosition = context ? (context.position?.scrollY || 0) : window.scrollY;

  if (!Array.isArray(question.answers)) return;
  for (const answer of question.answers) {
    answer.explanation ||= answer.correct ? 'This is the correct answer.' : 'This is not the correct answer.';
  }
}

// Fenced and plain JSON share the same question schema. Preserve the legacy
// response envelope on failure without logging private prompts or quiz text.
function parseQuizResponse(response, context = null) {
  try {
    const content = response.choices?.[0]?.message?.content ||
      response.candidates?.[0]?.content?.parts?.map(part => part.text || '').join('');
    if (!content) return response;
    const fenced = content.match(/```json\s*([\s\S]*?)\s*```/);
    const json = (fenced ? fenced[1] : content).trim();
    if (!fenced && !json.startsWith('{') && !json.startsWith('[')) return response;
    const parsed = JSON.parse(json);
    const questions = parsed.questions || parsed;
    if (Array.isArray(questions)) {
      questions.forEach((question, index) => annotateQuestion(question, index, context));
    }
    return questions;
  } catch {
    console.warn('Could not parse quiz response, returning original response');
    return response;
  }
}

/**
 * Request a quiz. Returns the parsed questions, or the raw response object if the
 * answer is not valid JSON, so the caller must check it. With isStreaming, returns
 * the text stream instead.
 */
async function callCloudflareWithLegacyFormat(legacyParams, provider = DEFAULT_PROVIDER, isStreaming = false) {
  const openaiFormat = translateLegacyQuizFormat(legacyParams);
  TokenCounter.logTokenUsage(openaiFormat.messages, `${provider} Legacy Quiz Request`);
  
  if (TokenCounter.wouldExceedLimit(openaiFormat.messages, TokenCounter.getSafeGroqLimit())) {
    console.warn(`Legacy quiz request too large for ${provider}, attempting to optimize...`);
    const originalContent = openaiFormat.messages[0].content;
    if (!legacyParams.messages?.length && !legacyParams.systemPrompt && originalContent.length > 15000) {
      openaiFormat.messages[0].content = originalContent.substring(0, 15000) + "\n\n[Content truncated due to size limits]";
    }
  }
  
  // Every learner-facing quiz respects the selected custom service just as chat
  // does. Clear systemPrompt here because translateLegacyQuizFormat already
  // prepended it into openaiFormat.messages.
  const params = {
    ...legacyParams,
    systemPrompt: undefined,
    provider,
    messages: openaiFormat.messages,
    includePreferences: legacyParams.includePreferences ?? false,
    temperature: legacyParams.temperature ?? SHARED_SAMPLING.structuredTemperature,
  };
  if (isStreaming) return tryMultipleProvidersStream(params);
  const content = await tryMultipleProvidersSingle(params);
  return parseQuizResponse({choices:[{message:{content}}]}, openaiFormat.metadata?.context);
}

function getCurrentSettings() {
  return CustomAPIAdapter.getRuntimeSettings();
}

// A short number for a text, from which the text cannot be read back (cyrb53).
function fingerprint(text) {
  let high = 0xdeadbeef, low = 0x41c6ce57;
  for (let i = 0; i < text.length; i++) {
    const code = text.charCodeAt(i);
    high = Math.imul(high ^ code, 2654435761);
    low = Math.imul(low ^ code, 1597334677);
  }
  high = Math.imul(high ^ (high >>> 16), 2246822507) ^ Math.imul(low ^ (low >>> 13), 3266489909);
  low = Math.imul(low ^ (low >>> 16), 2246822507) ^ Math.imul(high ^ (high >>> 13), 3266489909);
  return (4294967296 * (2097151 & low) + (high >>> 0)).toString(36);
}

// Names the service that the next request would use, so that the name can be stored.
export function serviceName() {
  const { enabled, provider, endpoint, apiKey } = getCurrentSettings().customAPI ?? {};
  if (!enabled) return 'shared';
  if (!URL.canParse(endpoint)) return provider;
  // One host can offer several services, told apart by the rest of the address or by the
  // key. Both can be secret, so only their fingerprint is kept.
  return `${provider} ${new URL(endpoint).host} ${fingerprint(JSON.stringify([endpoint, apiKey ?? '']))}`;
}

// Identifies the service that the next request would use. The result holds the
// reader's key: compare it, but never store or show it.
export function currentService() {
  const { enabled, provider, endpoint, model, apiKey } = getCurrentSettings().customAPI ?? {};
  return enabled ? JSON.stringify([provider, endpoint, model, apiKey]) : 'shared';
}

export {
  callProviderSingle, 
  callProviderStream, 
  tryMultipleProvidersSingle, 
  tryMultipleProvidersStream,
  translateLegacyQuizFormat,
  callCloudflareWithLegacyFormat
};
