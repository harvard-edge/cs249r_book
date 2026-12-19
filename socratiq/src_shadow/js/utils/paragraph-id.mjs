// Study references, keyword identifiers and paragraph links share this format.
// Preserve the sample boundaries and stride so saved references survive upgrades.
function paragraphId(sample) {
    let hash = 0;
    for (let i = 0; i < sample.length; i += 2) {
        hash = ((hash << 5) - hash + sample.charCodeAt(i)) | 0;
    }
    return 'p-' + Math.abs(hash).toString(36);
}

export function generateStableId(textContent, existingIds = new Set()) {
    const text = textContent.trim();
    const length = text.length;
    // Short labels historically share an identifier even when repeated.
    if (length <= 20) return paragraphId(text.toLowerCase());

    const midpoint = Math.floor(length / 2);
    const start = text.slice(0, 50).toLowerCase();
    const middle = length > 100 ? text.slice(midpoint, midpoint + 20).toLowerCase() : '';
    const end = text.slice(-30).toLowerCase();
    const base = paragraphId(start + middle + end + length);
    let id = base;
    for (let suffix = 1; existingIds.has(id); suffix++) id = base + '-' + suffix;
    return id;
}
