// Finds the book paragraphs most similar to an AI answer or quiz prompt, so the
// search buttons can scroll to them.

import {generateStableId} from '../../utils/paragraph-id.mjs';
import {readableParagraphText} from '../../utils/textExtractor.js';
export {generateStableId};

// Hashes the set of three-letter sequences in the text. Similar text does not
// reliably get a similar number, so matches are always checked again below.
function computeTextFingerprint(text, n = 3) {
    const normalized = text.toLowerCase().replace(/[^a-z0-9]/g, '');
    if (normalized.length < n) return 0;
    
    const ngrams = new Set();
    for (let i = 0; i <= normalized.length - n; i++) {
        ngrams.add(normalized.substring(i, i + n));
    }
    
    let hash = 0;
    for (const ngram of ngrams) {
        for (let i = 0; i < ngram.length; i++) {
            hash = ((hash << 5) - hash + ngram.charCodeAt(i)) & 0xffffffff;
        }
    }
    return Math.abs(hash);
}

// Paragraphs found so far, sorted by fingerprint.
window.textMap = {
    sortedEntries: [], // [{fingerprint: number, id: string, text: string}]
    initialized: false
};

// Indexes the first 1,000 paragraphs of the page and gives each a data-fuzzy-id
// attribute. Calling it again adds only new paragraphs.
export function precomputeParagraphFingerprints() {
    const book = document.querySelector('main#quarto-document-content, main, article, [role="main"]') || document.body;
    const newEntries = [];
    const existingIds = new Set();
    const paragraphsToProcess = [];
    for (const paragraph of book.querySelectorAll('p')) {
        const text = readableParagraphText(paragraph);
        if (text.length < 10) continue;
        paragraphsToProcess.push({paragraph, text});
        if (paragraphsToProcess.length >= 1000) break;
    }

    // Collect the existing ids first so new ones do not repeat them.
    paragraphsToProcess.forEach(({paragraph: p}) => {
        if (p.hasAttribute('data-fuzzy-id')) {
            existingIds.add(p.getAttribute('data-fuzzy-id'));
        }
    });

    paragraphsToProcess.forEach(({paragraph: p, text: textContent}) => {
        if (!p.hasAttribute('data-fuzzy-id')) {
            const stableId = generateStableId(textContent, existingIds);
            const fingerprint = computeTextFingerprint(textContent);
            
            existingIds.add(stableId);
            
            p.setAttribute('data-fuzzy-id', stableId);
            p.setAttribute('data-fingerprint', fingerprint.toString());
            
            newEntries.push({
                fingerprint,
                id: stableId,
                text: textContent
            });
        }
    });

    if (newEntries.length > 0) {
        if (!window.textMap.initialized) {
            window.textMap.sortedEntries = newEntries.sort((a, b) => a.fingerprint - b.fingerprint);
            window.textMap.initialized = true;
        } else {
            window.textMap.sortedEntries = mergeSort(
                window.textMap.sortedEntries,
                newEntries.sort((a, b) => a.fingerprint - b.fingerprint)
            );
        }
    }
    
}

// Returns the entries with the nearest fingerprints, using binary search.
function findClosestFingerprints(targetFingerprint, numMatches = 10) {
    const entries = window.textMap.sortedEntries;
    if (!entries.length) return [];

    let left = 0;
    let right = entries.length - 1;
    let closest = 0;

    while (left <= right) {
        const mid = Math.floor((left + right) / 2);
        if (entries[mid].fingerprint === targetFingerprint) {
            closest = mid;
            break;
        }
        
        if (entries[mid].fingerprint < targetFingerprint) {
            left = mid + 1;
        } else {
            right = mid - 1;
        }
        
        if (Math.abs(entries[mid].fingerprint - targetFingerprint) < 
            Math.abs(entries[closest].fingerprint - targetFingerprint)) {
            closest = mid;
        }
    }

    const results = [];
    let leftPtr = closest;
    let rightPtr = closest + 1;

    while (results.length < numMatches && (leftPtr >= 0 || rightPtr < entries.length)) {
        const leftDiff = leftPtr >= 0 ? 
            Math.abs(entries[leftPtr].fingerprint - targetFingerprint) : Infinity;
        const rightDiff = rightPtr < entries.length ? 
            Math.abs(entries[rightPtr].fingerprint - targetFingerprint) : Infinity;

        if (leftDiff <= rightDiff) {
            results.push(entries[leftPtr]);
            leftPtr--;
        } else {
            results.push(entries[rightPtr]);
            rightPtr++;
        }
    }

    return results;
}

// Share of three-letter sequences that the two texts have in common, from 0 to 1.
function computeNgramSimilarity(text1, text2, n = 3) {
    const getNgrams = (text) => {
        const normalized = text.toLowerCase().replace(/[^a-z0-9]/g, '');
        const ngrams = new Set();
        for (let i = 0; i <= normalized.length - n; i++) {
            ngrams.add(normalized.substring(i, i + n));
        }
        return ngrams;
    };
    
    const ngrams1 = getNgrams(text1);
    const ngrams2 = getNgrams(text2);
    
    if (ngrams1.size === 0 && ngrams2.size === 0) return 1;
    if (ngrams1.size === 0 || ngrams2.size === 0) return 0;
    
    const intersection = new Set([...ngrams1].filter(x => ngrams2.has(x)));
    const union = new Set([...ngrams1, ...ngrams2]);
    
    return intersection.size / union.size;
}

// Compares the text with the 15 paragraphs nearest by fingerprint, not with the whole
// page. Returns up to numMatches, best first, each with a similarity from 0 to 1.
export async function findSimilarParagraphsNonBlocking(aiResponse, numMatches = 5) {
    const responseFingerprint = computeTextFingerprint(aiResponse);
    
    const roughMatches = findClosestFingerprints(responseFingerprint, 15);
    
    const similarities = [];
    
    for (const match of roughMatches) {
        // Read the paragraph again. It may have been removed or hidden since indexing.
        const element = document.querySelector(`[data-fuzzy-id="${match.id}"]`);
        const text = readableParagraphText(element);
        if (!text) continue;

        const similarity = computeNgramSimilarity(aiResponse, text);
        
        similarities.push({
            selector: `[data-fuzzy-id="${match.id}"]`,
            element,
            text,
            similarity
        });
    }

    return similarities
        .sort((a, b) => b.similarity - a.similarity)
        .slice(0, numMatches);
}

// Merges two arrays that are already sorted by fingerprint.
function mergeSort(arr1, arr2) {
    const result = [];
    let i = 0, j = 0;

    while (i < arr1.length && j < arr2.length) {
        if (arr1[i].fingerprint <= arr2[j].fingerprint) {
            result.push(arr1[i]);
            i++;
        } else {
            result.push(arr2[j]);
            j++;
        }
    }

    return result.concat(arr1.slice(i)).concat(arr2.slice(j));
}
