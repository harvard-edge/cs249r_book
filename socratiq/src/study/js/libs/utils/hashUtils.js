// Checksums for the quiz progress PDF. generateQuizPDF.js writes them and
// verifyReport.js checks them. The salt is public, so they only detect edits.
import CryptoJS from 'crypto-js';
import { APP_SECRET, LEGACY_APP_SECRET_PREFIX } from '../../../configs/env_configs.js';

// Encodes in chunks because passing a large array to apply() can overflow the stack.
export function uint8ArrayToBase64(uint8Array) {
    let binary = '';
    const chunk = 8192;
    for (let i = 0; i < uint8Array.length; i += chunk) {
        binary += String.fromCharCode.apply(
            null,
            uint8Array.subarray(i, i + chunk)
        );
    }
    return btoa(binary);
}

export function generateContentHash(base64Content, timestamp, salt = APP_SECRET) {
    const hashInput = `${base64Content}${salt}${timestamp}`;
    return CryptoJS.SHA256(hashInput)
        .toString(CryptoJS.enc.Hex)
        .substring(0, 16);
}

/**
 * Checksums a report may carry: the current salt, then legacy salts. Older
 * reports salted with the generating browser's local year, read when the page
 * loaded, while the timestamp is UTC; so the neighboring years are accepted too.
 */
export function acceptedContentHashes(base64Content, timestamp) {
    const hashes = [generateContentHash(base64Content, timestamp)];
    const year = Number(/^(\d{4})-/.exec(String(timestamp))?.[1]);
    if (year) {
        for (const legacyYear of [year, year - 1, year + 1]) {
            hashes.push(generateContentHash(base64Content, timestamp, `${LEGACY_APP_SECRET_PREFIX}${legacyYear}`));
        }
    }
    return hashes;
}
