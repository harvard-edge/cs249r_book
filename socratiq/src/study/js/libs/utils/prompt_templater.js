/**
 * Fill {{variable}} placeholders in a prompt from the matching keys of data.
 * A placeholder with no matching key stays in the prompt and logs a warning.
 * Used by answers/progress-report.js for the progress report prompt.
 */
function escapeRegExp(text) {
    return String(text).replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
}

export function fillPromptTemplate(prompt, data) {
    if (!prompt || !data) {
        console.warn('Missing prompt or data for template filling');
        return prompt;
    }

    let filledPrompt = String(prompt);
    const seen = new Set();
    const templateVariables = filledPrompt.match(/\{\{([^}]+)\}\}/g) || [];

    templateVariables.forEach(template => {
        if (seen.has(template)) return;
        seen.add(template);
        const variableName = template.replace(/^\{\{|\}\}$/g, '').trim();

        if (Object.hasOwn(data, variableName)) {
            const replacement = String(data[variableName] ?? '');
            filledPrompt = filledPrompt.replace(
                new RegExp(escapeRegExp(template), 'g'),
                () => replacement,
            );
        } else {
            console.warn(`No data provided for template variable: ${variableName}`);
        }
    });

    return filledPrompt;
}
