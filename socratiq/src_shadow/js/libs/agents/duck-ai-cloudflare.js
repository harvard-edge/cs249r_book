// Answers and flashcards for the spaced repetition tools. Despite its name, DuckAI
// uses the learner's own AI service or the shared gateway.

import { callProviderSingle, callProviderStream } from './cloudflareAgent.js';
import { DEFAULT_PROVIDER, PROVIDER_MODELS } from '../../../configs/env_configs.js';
import { CustomAPIAdapter } from './custom-api-adapter.js';
import { readLearnerPreferences } from '../../../../src_shared/preferences.js';
import { withLearnerCalibration } from '../../../../src_shared/calibration.mjs';

// The shared gateway has one provider.
const PROVIDER_CONFIGS = [{
    name: DEFAULT_PROVIDER.toLowerCase(),
    model: PROVIDER_MODELS[DEFAULT_PROVIDER].model,
    streaming: PROVIDER_MODELS[DEFAULT_PROVIDER].stream
}];

export class DuckAI {
    static instance = null;
    
    static async getInstance() {
        if (!DuckAI.instance) {
            DuckAI.instance = new DuckAI();
        }
        return DuckAI.instance;
    }
    
    // Never retry private prompts on a hosted provider after a custom failure.
    async *customResponse(prompt, settings) {
        let customHasContent = false;
        if (!CustomAPIAdapter.hasCustomAPIConfig(settings)) throw new Error('Complete your custom API settings, or disable the custom API to use the shared service.');
        try {
            const customResult = CustomAPIAdapter.callCustomAPI(prompt, settings, true, withLearnerCalibration([{role:'user',content:prompt}], readLearnerPreferences()));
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
        const prompt = `Format your response in markdown. Answer this question or define this term concisely in max 2 to 3 sentences without any meta-commentary or introductory phrases: "${question}"`;
        
        const settings = this.getCurrentSettings();
        if (settings?.customAPI?.enabled) {
            yield* this.customResponse(prompt, settings);
            return;
        }

        let lastError = null;
        
        for (const provider of PROVIDER_CONFIGS) {
            try {
                
                if (provider.streaming) {
                    yield* this._generateAnswerStreaming(prompt, provider);
                } else {
                    yield* this._generateAnswerNonStreaming(prompt, provider);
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
        const prompt = `Create up to 3 flashcards from this text. Format as JSON array with "question" and "answer" fields. Make questions concise but specific. Answers should be clear and informative. Text: "${text}"

Example format:
[
    {"question": "What is X?", "answer": "X is..."},
    {"question": "How does Y work?", "answer": "Y works by..."}
]
 IMPORTANT: OUTPUT ONLY JSON ARRAY, NOTHING ELSE`;

        const settings = this.getCurrentSettings();
        if (settings?.customAPI?.enabled) {
            yield* this.customResponse(prompt, settings);
            return;
        }

        let lastError = null;
        
        for (const provider of PROVIDER_CONFIGS) {
            try {
                
                if (provider.streaming) {
                    const result = yield* this._generateFlashcardsStreaming(prompt, provider);
                    if (result) {
                        return result;
                    }
                } else {
                    const result = yield* this._generateFlashcardsNonStreaming(prompt, provider);
                    if (result) {
                        return result;
                    }
                }
                
                return;
                
            } catch (error) {
                lastError = error;
                console.error(`${provider.name} failed for flashcards:`, error);
            }
        }
        
        throw new Error(`All providers failed for flashcards. Last error: ${lastError?.message || 'Unknown error'}`);
    }
    
    async *_generateAnswerStreaming(prompt, provider) {
        yield* callProviderStream(prompt, provider.name);
    }
    
    async *_generateAnswerNonStreaming(prompt, provider) {
        yield await callProviderSingle(prompt, provider.name);
    }
    
    async *_generateFlashcardsStreaming(prompt, provider) {
        let content = '';
        // Parse only after the shared transport confirms a complete response.
        for await (const chunk of callProviderStream(prompt, provider.name)) {
            content += chunk;
            yield chunk;
        }
        const result = this._parseFlashcardsJSON(content);
        if (!Array.isArray(result) || !result.length) throw new Error('Provider returned no valid flashcards');
        return result;
    }
    
    async *_generateFlashcardsNonStreaming(prompt, provider) {
        const content = await callProviderSingle(prompt, provider.name);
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
