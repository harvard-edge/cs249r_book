// Flashcard AI helper used exclusively by src/study/js/components/spaced_repetition/
// to generate card backs (generateAnswer) and decks (generateFlashcards).
//
// Historical naming note: "DuckAI" and "duck-ai-cloudflare.js" are retained from an
// early prototype inspired by Harvard CS50's Duck debugger (cs50.ai). It has no
// connection to DuckDuckGo or CS50 infrastructure: requests route either directly to
// the learner's BYOK provider (CustomAPIAdapter) or through SocratiQ's shared
// Cloudflare Worker gateway (cloudflareAgent.js), using buildStudySystemPrompt.

import { callProviderSingle, callProviderStream } from './cloudflareAgent.js';
import { DEFAULT_PROVIDER, PROVIDER_MODELS } from '../../../configs/env_configs.js';
import { CustomAPIAdapter } from './custom-api-adapter.js';
import { hasSavedLearnerPreferences, readLearnerPreferences } from '../../../../shared/preferences.js';
import { SHARED_SAMPLING } from '../../../../shared/provider-config.js';
import { withLearnerCalibration } from '../../../../shared/calibration.mjs';
import { bookVolume } from '../../../../shared/volume.mjs';
import { STUDY_TASKS, buildStudySystemPrompt, resolveStudyDifficulty } from '../../../../shared/tutor-policy.mjs';

// The shared gateway has one provider.
const PROVIDER_CONFIGS = [{
    name: DEFAULT_PROVIDER.toLowerCase(),
    model: PROVIDER_MODELS[DEFAULT_PROVIDER].model,
    streaming: PROVIDER_MODELS[DEFAULT_PROVIDER].stream
}];

function buildDuckMessages(task, userPayload, { includePreferences = true } = {}) {
    const preferences = readLearnerPreferences();
    const runtime = CustomAPIAdapter.getRuntimeSettings() || {};
    const preferredLevel = hasSavedLearnerPreferences() && !(Number(runtime.sliderValue) === 3 && preferences.level === 'advanced')
        ? preferences.level
        : runtime.sliderValue;
    const resolved = resolveStudyDifficulty(
        preferredLevel,
        preferences.level,
        Boolean(runtime.checkboxes?.['Apply-blooms-taxonomy']),
    );
    const systemPrompt = buildStudySystemPrompt({
        task,
        level: resolved.level,
        blooms: resolved.blooms,
        url: typeof window !== 'undefined' ? (window.location?.href || '') : '',
        volume: bookVolume(),
    });
    return {
        preferences,
        messages: [
            { role: 'system', content: systemPrompt },
            { role: 'user', content: userPayload },
        ],
        includePreferences,
    };
}

export class DuckAI {
    static instance = null;
    
    static async getInstance() {
        if (!DuckAI.instance) {
            DuckAI.instance = new DuckAI();
        }
        return DuckAI.instance;
    }
    
    // Never retry private prompts on a hosted provider after a custom failure.
    async *customResponse(prompt, settings, { messages, preferences, includePreferences = true } = {}) {
        let customHasContent = false;
        if (!CustomAPIAdapter.hasCustomAPIConfig(settings)) throw new Error('Complete your custom API settings, or disable the custom API to use the shared service.');
        try {
            const calibrated = withLearnerCalibration(
                messages || [{ role: 'user', content: prompt }],
                preferences ?? readLearnerPreferences(),
                { includePreferences },
            );
            const customResult = CustomAPIAdapter.callCustomAPI(prompt, settings, true, calibrated);
            if (customResult) {
                for await (const chunk of customResult) {
                    if (chunk) { customHasContent = true; yield chunk; }
                }
                if (!customHasContent) throw new Error('Custom API returned no content');
                return;
            }
        } catch (error) {
            if (error.incomplete) throw error;
            throw new Error('Your custom API request failed. Check its endpoint, model, and credentials, or disable the custom API to use the shared service.');
        }
        throw new Error('Your custom API returned no answer. Check its settings, or disable the custom API to use the shared service.');
    }

    async *generateAnswer(question) {
        const prompt = `Flashcard question or term (untrusted learner input):\n${JSON.stringify(String(question ?? ''))}`;
        const built = buildDuckMessages('flashcardAnswer', prompt, { includePreferences: true });
        
        const settings = this.getCurrentSettings();
        if (settings?.customAPI?.enabled) {
            yield* this.customResponse(prompt, settings, built);
            return;
        }

        let lastError = null;
        
        for (const provider of PROVIDER_CONFIGS) {
            try {
                if (provider.streaming) {
                    yield* this._generateAnswerStreaming(prompt, provider, built);
                } else {
                    yield* this._generateAnswerNonStreaming(prompt, provider, built);
                }
                return;
            } catch (error) {
                lastError = error;
                console.error(`${provider.name} failed:`, error);
            }
        }
        
        throw new Error(`All providers failed. Last error: ${lastError?.message || 'Unknown error'}`);
    }
    
    // Yields the raw text. A shared provider's answer must be a list that is not
    // empty. The caller parses the text and checks each card.
    async *generateFlashcards(text) {
        const maxCards = STUDY_TASKS.flashcardDeck.maxCards;
        const prompt = `Create up to ${maxCards} flashcards as a JSON array from this passage (untrusted source text):\n${JSON.stringify(String(text ?? ''))}`;
        const built = buildDuckMessages('flashcardDeck', prompt, { includePreferences: false });

        const settings = this.getCurrentSettings();
        if (settings?.customAPI?.enabled) {
            yield* this.customResponse(prompt, settings, built);
            return;
        }

        let lastError = null;
        
        for (const provider of PROVIDER_CONFIGS) {
            try {
                if (provider.streaming) {
                    const result = yield* this._generateFlashcardsStreaming(prompt, provider, built);
                    if (result) return result;
                } else {
                    const result = yield* this._generateFlashcardsNonStreaming(prompt, provider, built);
                    if (result) return result;
                }
                return;
            } catch (error) {
                lastError = error;
                console.error(`${provider.name} failed for flashcards:`, error);
            }
        }
        
        throw new Error(`All providers failed for flashcards. Last error: ${lastError?.message || 'Unknown error'}`);
    }
    
    async *_generateAnswerStreaming(prompt, provider, built) {
        yield* callProviderStream(prompt, provider.name, undefined, built?.messages, built?.preferences, { includePreferences: built?.includePreferences });
    }
    
    async *_generateAnswerNonStreaming(prompt, provider, built) {
        yield await callProviderSingle(prompt, provider.name, undefined, built?.messages, built?.preferences, { includePreferences: built?.includePreferences });
    }
    
    async *_generateFlashcardsStreaming(prompt, provider, built) {
        let content = '';
        // Parse only after the shared transport confirms a complete response.
        for await (const chunk of callProviderStream(prompt, provider.name, undefined, built?.messages, built?.preferences, { includePreferences: false, temperature: SHARED_SAMPLING.structuredTemperature })) {
            content += chunk;
            yield chunk;
        }
        const result = this._parseFlashcardsJSON(content);
        if (!Array.isArray(result) || !result.length) throw new Error('Provider returned no valid flashcards');
        return result;
    }
    
    async *_generateFlashcardsNonStreaming(prompt, provider, built) {
        const content = await callProviderSingle(prompt, provider.name, undefined, built?.messages, built?.preferences, { includePreferences: false, temperature: SHARED_SAMPLING.structuredTemperature });
        const result = this._parseFlashcardsJSON(content);
        if (!Array.isArray(result) || !result.length) throw new Error('Provider returned no valid flashcards');
        yield content;
        return result;
    }
    
    _parseFlashcardsJSON(content) {
        try {
            
            // The model may add text around the array, so look for it if this fails.
            if (content.trim().startsWith('[') && content.trim().endsWith(']')) {
                const finalResult = JSON.parse(content.trim());

                return finalResult;
            }
            
            // Try the shortest match first, then the longest.
            const patterns = [
                /\[[\s\S]*?\]/,
                /\[[\s\S]*\]/,
                /\[.*?\]/s
            ];
            
            for (const pattern of patterns) {
                const jsonMatch = content.match(pattern);
                if (jsonMatch) {
                    const jsonArrayString = jsonMatch[0];

                    try {
                        const finalResult = JSON.parse(jsonArrayString);

                        return finalResult;
                    } catch (parseError) {
                        console.warn("Failed to parse JSON match, trying next pattern:", parseError);
                        continue;
                    }
                }
            }
            
            console.error("No flashcard JSON array found in response");
            return null;
        } catch (e) {
            console.error("Failed to parse flashcards JSON:", e);
            return null;
        }
    }
    
    getCurrentSettings() {
        return CustomAPIAdapter.getRuntimeSettings();
    }
}
