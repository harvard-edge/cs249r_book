// Checks shared by the quiz renderer and the quiz score store.

const text = value => typeof value === 'string' && value.trim().length > 0;

// Reject the whole quiz if any item cannot be graded. Dropping only the invalid
// questions would let a shorter quiz count as a completed one.
export function validQuiz(questions) {
    return Array.isArray(questions) && questions.length > 0 &&
        questions.every(item => text(item?.question) &&
            Array.isArray(item.answers) && item.answers.length >= 2 &&
            item.answers.every(answer => text(answer?.text) && typeof answer.correct === 'boolean') &&
            new Set(item.answers.map(answer => answer.text.trim().replace(/\s+/g, ' '))).size === item.answers.length &&
            item.answers.filter(answer => answer.correct).length === 1);
}

// Question order is independent of source order. An unmatched or repeated
// quotation can still be displayed, but cannot justify a navigation target.
export function sourceForQuote(sources, reference) {
    if (!text(reference) || !Array.isArray(sources)) return null;
    const normalize = value => value.trim().replace(/\s+/g, ' ');
    const quote = normalize(reference);
    const matches = sources.filter(source => text(source?.content) && normalize(source.content).includes(quote));
    return matches.length === 1 ? matches[0] : null;
}
