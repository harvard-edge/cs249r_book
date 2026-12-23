/**
 * Fill {{variable}} placeholders in a prompt from the matching keys of data.
 * A placeholder with no matching key stays in the prompt and logs a warning.
 * Used by answers/progress-report.js for the progress report prompt.
 */
export function fillPromptTemplate(prompt, data) {
    if (!prompt || !data) {
        console.warn('Missing prompt or data for template filling');
        return prompt;
    }

    let filledPrompt = prompt;
    
    const templateVariables = prompt.match(/\{\{([^}]+)\}\}/g) || [];
    
    templateVariables.forEach(template => {
        const variableName = template.replace(/\{\{|\}\}/g, '').trim();
        
        if (data.hasOwnProperty(variableName)) {
            filledPrompt = filledPrompt.replace(
                new RegExp(template, 'g'), 
                data[variableName]
            );
        } else {
            console.warn(`No data provided for template variable: ${variableName}`);
        }
    });

    return filledPrompt;
}
