import {SIZE_LIMIT_LLM_CALL} from '../../../configs/env_configs'

/**
 * Shorten text by joining randomly chosen runs of words up to sizeLimit characters.
 * The result differs on each call and does not keep the original order. Used for
 * chat context and quiz input, where a sample of a long passage is enough.
 */
export function reduceTextSize(text, sizeLimit = SIZE_LIMIT_LLM_CALL) {
    if (text.length <= sizeLimit) {
        return text;
    }

    const words = text.split(' ');
    let result = '';
    const chunkSize = Math.ceil(words.length / 10);

    while (result.length < sizeLimit && words.length > 0) {
        const startIndex = Math.floor(Math.random() * words.length);
        const endIndex = Math.min(startIndex + chunkSize, words.length);
        const chunk = words.splice(startIndex, endIndex - startIndex).join(' ');

        if (result.length + chunk.length <= sizeLimit) {
            result += (result ? ' ' : '') + chunk;
        }
    }

    return result.trim();
}
