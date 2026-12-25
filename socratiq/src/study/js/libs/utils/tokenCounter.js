// Rough token counts, used by the AI clients to warn about large requests and to
// decide when to shorten a prompt. These are estimates, not a real tokenizer.
export class TokenCounter {
  // About four characters per token, a rule of thumb for English text.
  static estimateTokens(text) {
    if (!text || typeof text !== 'string') return 0;
    
    const normalizedText = text.trim().replace(/\s+/g, ' ');
    
    return Math.ceil(normalizedText.length / 4);
  }

  // Adds a small allowance for each message and for the request itself.
  static countMessagesTokens(messages) {
    if (!Array.isArray(messages)) return 0;
    
    let totalTokens = 0;
    
    for (const message of messages) {
      if (message.content) {
        totalTokens += this.estimateTokens(message.content);
      }
      
      totalTokens += 4;
    }
    
    totalTokens += 10;
    
    return totalTokens;
  }

  static wouldExceedLimit(messages, limit = 10000) {
    const tokenCount = this.countMessagesTokens(messages);
    return tokenCount > limit;
  }

  // The Groq on-demand tier allows 12,000 tokens per minute. Stay at half of that
  // to leave room for the response.
  static getSafeGroqLimit() {
    return 6000;
  }

  // Logs only when the estimate is over the safe limit.
  static logTokenUsage(messages, context = 'Request') {
    const tokenCount = this.countMessagesTokens(messages);
    
    if (tokenCount > this.getSafeGroqLimit()) {
      console.warn(`${context} exceeds safe limit (${tokenCount} > ${this.getSafeGroqLimit()})`);
    }
  }
}
