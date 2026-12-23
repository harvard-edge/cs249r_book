import { tryMultipleProvidersStream } from './cloudflareAgent.js';
// Streams a chat answer in chunks from the learner's own AI service or the shared
// gateway. token, isMorePowerful and conversational are accepted but not used.
export async function* query_agent(query, token, isMorePowerful=false, conversational = false) {
  try {
    const promptText = query.prompt || '';

    const formattedPrompt = {
      prompt: promptText,
      systemPrompt: query.systemPrompt,
      learnerPreferences: query.learnerPreferences,
      messages: query.messages?.length ? query.messages : [{
        role: "user",
        content: promptText
      }]
    };

    const generator = tryMultipleProvidersStream(formattedPrompt, null, true);
    
    let hasYieldedContent = false;
    for await (const chunk of generator) {
      hasYieldedContent = true;
      yield chunk;
    }

    if (!hasYieldedContent) {
      throw new Error("No content received from any providers");
    }

  } catch (supaError) {
    console.error("Complete backup system failure:", supaError);
    throw supaError;
  }
}
