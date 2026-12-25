import { TokenCounter } from '../utils/tokenCounter.js';
import { BYOK_PROVIDERS, byokNeedsKey, byokOutputFields, geminiText, geminiThinkingFields, isLoopbackHost, migrateSavedModel, normalizeFinishReason, normalizeProviderId, readActiveByokConfig, validateByokEndpoint } from '../../../../shared/byok-provider.js';

/**
 * Calls the learner's own AI service (OpenAI, Anthropic, Gemini, Groq, OpenRouter,
 * Ollama or a compatible endpoint) directly from the browser. Failed requests are
 * never sent to the shared gateway from here.
 */
export class CustomAPIAdapter {
  // SettingsManager publishes current custom settings after its event reaches
  // the workspace. Use that session value before the persisted, redacted copy.
  static getRuntimeSettings() {
    let saved = {};
    try {
      const raw = globalThis.localStorage?.getItem('userSettings');
      const parsed = raw && raw.length <= 65536 ? JSON.parse(raw) : null;
      if (parsed && typeof parsed === 'object' && !Array.isArray(parsed)) saved = parsed;
    } catch { /* A blocked or damaged local store must not erase session settings. */ }
    const session = globalThis.window?.customAPISettings;
    if (session && typeof session === 'object' && !Array.isArray(session) && typeof session.enabled === 'boolean' && typeof session.provider === 'string' && typeof session.endpoint === 'string') {
      return {...saved, customAPI: {
        enabled: session.enabled, provider: session.provider, endpoint: session.endpoint,
        model: typeof session.model === 'string' ? session.model : '',
        apiKey: typeof session.apiKey === 'string' ? session.apiKey : '',
        saveLocally: session.saveLocally === true,
      }};
    }
    // The reader and Study Tools choose between this tab's service and the saved one the same way.
    const { authMethod, ...active } = readActiveByokConfig();
    if (active.enabled) return {...saved, customAPI: {...active, provider: active.provider === 'openrouter' ? 'open-router' : active.provider}};
    // Honor an opted-out legacy record even if an older version wrote its key.
    if (saved.customAPI && saved.customAPI.saveLocally !== true) {
      saved = {...saved,customAPI:{...saved.customAPI,apiKey:''}};
    }
    if (saved.customAPI) saved = {...saved,customAPI:migrateSavedModel(saved.customAPI)};
    return saved;
  }
  
  /**
   * Yield the answer in chunks. Yields nothing if the service is not configured, so
   * check hasCustomAPIConfig first. prompt is used only without suppliedMessages.
   */
  static async *callCustomAPI(prompt, settings, isStreaming = true, suppliedMessages, signal) {
    if (!this.hasCustomAPIConfig(settings)) {
      return null;
    }
    
    const config = this.getCustomAPIConfig(settings);
    
    try {
      
      if (isStreaming) {
        yield* this._callCustomAPIStreaming(prompt, config, suppliedMessages, signal);
      } else {
        yield* this._callCustomAPINonStreaming(prompt, config, suppliedMessages, signal);
      }
    } catch (error) {
      console.error('Custom API request failed');
      throw error;
    }
  }
  
  static hasCustomAPIConfig(settings) {
    return settings?.customAPI?.enabled &&
           settings?.customAPI?.endpoint && 
           settings?.customAPI?.provider && 
           settings?.customAPI?.endpoint.trim() !== '' &&
           !byokNeedsKey(settings.customAPI);
  }
  
  static getCustomAPIConfig(settings) {
    return {
      endpoint: settings.customAPI.endpoint,
      provider: settings.customAPI.provider,
      model: settings.customAPI.model || this._getDefaultModel(settings.customAPI.provider),
      apiKey: settings.customAPI.apiKey || null
    };
  }
  
  static _getDefaultModel(provider) {
    return BYOK_PROVIDERS[normalizeProviderId(provider)]?.defaultModel || 'default';
  }
  
  static async *_callCustomAPIStreaming(prompt, config, suppliedMessages, signal) {
    const messages = suppliedMessages?.length
      ? suppliedMessages.map(msg => ({ ...msg }))
      : [{ role: 'user', content: prompt }];
    
    TokenCounter.logTokenUsage(messages, `Custom API ${config.provider} Streaming`);
    
    if (TokenCounter.wouldExceedLimit(messages, TokenCounter.getSafeGroqLimit())) {
      console.warn(`Request too large for ${config.provider}, attempting to optimize...`);
      const lastUser = [...messages].reverse().find(msg => msg.role === 'user');
      if (lastUser && typeof lastUser.content === 'string' && lastUser.content.length > 18000) {
        lastUser.content = lastUser.content.substring(0, 18000) + "\n\n[Content truncated due to size limits]";
      }
    }
    
    const response = await this._sendRequest(messages, config, true, signal);
    yield* this._parseStreamingResponse(response, config.provider);
  }
  
  static async *_callCustomAPINonStreaming(prompt, config, suppliedMessages, signal) {
    const messages = suppliedMessages?.length
      ? suppliedMessages.map(msg => ({ ...msg }))
      : [{ role: 'user', content: prompt }];
    
    const response = await this._sendRequest(messages, config, false, signal);
    const data = await response.json();
    this._isFinished(data);
    
    const content = this._extractContentFromNonStreamingResponse(data, config.provider);
    
    if (content) {
      yield content;
    }
  }

  // Streaming changes both the payload and (for Gemini) the endpoint.
  // Keep authentication and HTTP failures identical for both modes.
  static async _sendRequest(messages, config, streaming, signal) {
    const requestBody = this._formatRequestForProvider(messages, config, streaming);
    const endpoint = this._getEndpointForProvider(config, streaming);
    const response = await fetch(endpoint, {
      method: 'POST',
      referrerPolicy: 'no-referrer',
      credentials: 'omit',
      headers: {
        'Content-Type': 'application/json',
        ...this._getHeadersForProvider(config.provider, config.apiKey, config.endpoint)
      },
      body: JSON.stringify(requestBody),
      ...(signal ? { signal } : {}),
    });

    if (!response.ok) {
      if (response.status === 429) {
        console.error(`Rate limit exceeded for ${config.provider}`);
        throw new Error(`Rate limit exceeded for ${config.provider}. Please try again in a moment or reduce your request size.`);
      }
      throw new Error(`Custom API error: ${response.status} ${response.statusText}`);
    }
    return response;
  }

  static _formatRequestForProvider(messages, config, streaming = true) {
    const system = messages.filter(message => message.role === 'system').map(message => message.content).join('\n\n');
    const rawConversation = messages.filter(message => message.role !== 'system');
    const mergeTurns = list => {
      const out = [];
      for (const item of list) {
        const role = item.role === 'assistant' ? 'assistant' : 'user';
        const content = String(item.content ?? '');
        if (out.length && out[out.length - 1].role === role) {
          out[out.length - 1].content = `${out[out.length - 1].content}\n\n${content}`;
        } else {
          out.push({ role, content });
        }
      }
      return out;
    };
    const conversation = mergeTurns(rawConversation);
    switch (config.provider) {
      case 'ollama':
        // Ollama serves its own format and the OpenAI format at different paths.
        if (String(config.endpoint || '').includes('/v1/')) break;
        return {
          model: config.model,
          prompt: rawConversation.length === 1 ? rawConversation[0].content : rawConversation.map(message => `${message.role}: ${message.content}`).join('\n\n'),
          ...(system ? { system } : {}),
          stream: streaming,
          options: {
            temperature: 0.7
          }
        };
        
      case 'google-gemini':
        if (String(config.endpoint || '').includes('/openai/')) break;
        return {
          contents: conversation.map(message => ({
            role: message.role === 'assistant' ? 'model' : 'user',
            parts: [{ text: message.content }],
          })),
          ...(system ? { systemInstruction: { parts: [{ text: system }] } } : {}),
          ...geminiThinkingFields(config)
        };
        
      case 'anthropic':
        return {
          model: config.model,
          ...byokOutputFields(config, 1000),
          messages: conversation,
          ...(system ? { system } : {}),
          stream: streaming
        };
    }
    // Every other service takes the OpenAI format. Current models reject or
    // ignore a custom temperature, so none is sent.
    return {
      messages: messages,
      model: config.model,
      ...byokOutputFields(config),
      stream: streaming
    };
  }
  
  static _getEndpointForProvider(config, streaming = true) {
    const check = validateByokEndpoint(config.endpoint, config.provider, { allowCustomHttps: true });
    const cleanEndpoint = check.url;

    if (config.provider === 'google-gemini' && !cleanEndpoint.includes('/openai/')) {
      // The key goes in the x-goog-api-key header, never in the URL.
      const model = config.model || BYOK_PROVIDERS['google-gemini'].defaultModel;
      const baseUrl = cleanEndpoint.replace(/\/$/, '');
      return `${baseUrl}/models/${encodeURIComponent(model)}:${streaming ? 'streamGenerateContent?alt=sse' : 'generateContent'}`;
    }
    return cleanEndpoint;
  }

  static _getHeadersForProvider(provider, apiKey = null, endpoint = '') {
    const headers = {};
    let isLocal = false;
    try {
      isLocal = isLoopbackHost(new URL(String(endpoint || '').trim()).hostname);
    } catch { /* Non-URL endpoints carry no local override */ }

    if (apiKey && !isLocal) {
      switch (provider) {
        case 'openai':
        case 'open-router':
        case 'groq':
          headers['Authorization'] = `Bearer ${apiKey}`;
          break;
        case 'google-gemini':
          if (String(endpoint || '').includes('/openai/')) {
            headers['Authorization'] = `Bearer ${apiKey}`;
          } else {
            headers['x-goog-api-key'] = apiKey;
          }
          break;
        case 'anthropic':
          headers['x-api-key'] = apiKey;
          headers['anthropic-version'] = '2023-06-01';
          headers['anthropic-dangerous-direct-browser-access'] = 'true';
          break;
        default:
          headers['Authorization'] = `Bearer ${apiKey}`;
      }
    }
    
    return headers;
  }
  
  // Reads server-sent events, or Ollama's JSON lines. Throws if the stream ends
  // without a normal finish, even after text was yielded.
  static async *_parseStreamingResponse(response, provider) {
    const reader = response.body.getReader();
    const decoder = new TextDecoder();
    let buffer = '';
    let pending = '';
    let finished = false;
    let sendsEvents = false;
    let strayLine = false;
    // An event that cannot be read may have held part of the answer.
    const checkComplete = () => {
      if (pending && !finished) throw this._incompleteError();
      pending = '';
    };
    
    try {
      while (true) {
        const { done, value } = await reader.read();
        buffer += decoder.decode(value, { stream: !done });
        const lines = buffer.split('\n');
        // The last line can arrive without a newline.
        buffer = done ? '' : lines.pop();
      
        for (const rawLine of lines) {
          const line = rawLine.trim();
          if (!line) checkComplete();
          const isEvent = line.startsWith('data:');
          // Ollama sends one JSON object per line, without a "data:" prefix.
          // Its other endpoint sends events, whose other lines hold no text.
          sendsEvents ||= isEvent;
          const isObject = !sendsEvents && provider === 'ollama' && line.startsWith('{');
          // Among JSON lines, any other line is damage.
          if (isObject && strayLine) throw this._incompleteError();
          strayLine ||= !isObject && line !== '';
          if (!isEvent && !isObject) continue;
          const data = isEvent ? line.slice(5).trim() : line;
          if (data === '[DONE]') { checkComplete(); return; }
          if (!data) continue;

          // One event can span several data lines. A blank line ends it.
          pending += (pending ? '\n' : '') + data;
          let parsed;
          try { parsed = JSON.parse(pending); } catch {
            if (isObject) throw this._incompleteError();
            continue;
          }
          pending = '';
          if (!parsed) continue;
          const content = this._extractContentFromStreamingResponse(parsed, provider);
          if (content) yield content;
          if (this._isFinished(parsed)) finished = true;
          if (parsed.done === true || parsed.type === 'message_stop') return;
        }
        if (done) break;
      }
      if (!finished) throw this._incompleteError();
    } finally {
      // Also when the caller stops early.
      await reader.cancel().catch(() => {});
      reader.releaseLock();
    }
  }
  
  static _incompleteError() {
    const error = new Error('Your AI provider stopped before the answer was complete. Please try again.');
    error.incomplete = true;
    return error;
  }
  
  // True once the provider reports a normal finish. An error, a cut-off or a
  // refusal throws, so a partial answer is never taken for a whole one.
  static _isFinished(parsed) {
    const reason = normalizeFinishReason(parsed.choices?.[0]?.finish_reason ?? parsed.candidates?.[0]?.finishReason
      ?? parsed.promptFeedback?.blockReason ?? parsed.delta?.stop_reason ?? parsed.stop_reason ?? parsed.done_reason);
    const choice = parsed.choices?.[0];
    const refused = choice?.delta?.refusal || choice?.message?.refusal;
    if (parsed.error || refused || (reason && reason !== 'stop')) throw this._incompleteError();
    return reason === 'stop';
  }
  
  static _extractContentFromStreamingResponse(parsed, provider) {
    switch (provider) {
      case 'ollama':
        return parsed.choices?.[0]?.delta?.content ?? parsed.response;
        
      case 'openai':
      case 'open-router':
      case 'groq':
        return parsed.choices?.[0]?.delta?.content;
        
      case 'google-gemini':
        return parsed.choices?.[0]?.delta?.content ?? geminiText(parsed);
        
      case 'anthropic':
        return parsed.delta?.text;
        
      default:
        return parsed.choices?.[0]?.delta?.content || 
               parsed.response || 
               parsed.text ||
               parsed.delta?.text;
    }
  }
  
  static _extractContentFromNonStreamingResponse(data, provider) {
    switch (provider) {
      case 'ollama':
        return data.choices?.[0]?.message?.content ?? data.response;
        
      case 'openai':
      case 'open-router':
      case 'groq':
        return data.choices?.[0]?.message?.content;
        
      case 'google-gemini':
        return data.choices?.[0]?.message?.content ?? geminiText(data);
        
      case 'anthropic':
        // A thinking block can come before the text.
        return data.content?.find(block => block.type === 'text')?.text;
        
      default:
        return data.choices?.[0]?.message?.content || 
               data.response || 
               data.text ||
               data.content?.[0]?.text;
    }
  }

}
