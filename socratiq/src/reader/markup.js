// The reader's HTML, and the few styles it adds to the book page.
import { BYOK_PROVIDERS } from '../shared/byok-provider.js';

export const hostLayoutStyles = `
#tbl-socratiq-controls table.table, #tbl-socratiq-controls table { display: table !important; width: 100% !important; table-layout: fixed !important; }
#tbl-socratiq-controls th, #tbl-socratiq-controls td { white-space: normal !important; overflow-wrap: break-word !important; word-break: normal !important; }
html[data-socratiq-picking="true"] main p:hover,
html[data-socratiq-picking="true"] main li:hover,
html[data-socratiq-picking="true"] main blockquote:hover,
html[data-socratiq-picking="true"] main figcaption:hover,
html[data-socratiq-picking="true"] main dd:hover,
html[data-socratiq-picking="true"] [data-socratiq-candidate] {
  cursor: pointer !important;
  outline: 2px dashed rgba(165, 28, 48, 0.55) !important;
  outline-offset: 4px !important;
  border-radius: 4px !important;
}
@media (max-width: 800px) {
  #quarto-back-to-top { bottom: 4.5rem !important; }
  body { padding-bottom: 4.25rem; }
}
`;

export const readerMarkup = `
<button class="reader-launcher" type="button" aria-expanded="false" aria-controls="reader-panel">
  <span class="reader-mark" aria-hidden="true">S</span>
  <span>Ask SocratiQ</span>
</button>
<div class="selection-clip" role="toolbar" aria-label="Selection actions" hidden>
  <div class="selection-clip-bar">
    <button class="selection-action" type="button" data-clip-action="explain" title="Explain this passage">
      <span class="reader-mark" aria-hidden="true">S</span>
      <span>Explain this</span>
    </button>
    <button class="selection-clip-btn" type="button" data-clip-action="ask" title="Ask a custom question about this passage">Ask…</button>
    <button class="selection-clip-btn" type="button" data-clip-action="check" title="Quiz me on this passage">Check me</button>
    <button class="selection-clip-btn" type="button" data-clip-action="taxonomy" title="Map this passage to the ML Systems Taxonomy">Taxonomy</button>
    <button class="selection-clip-btn" type="button" data-clip-action="simplify" title="Rewrite this passage in simpler terms" hidden>Simplify</button>
    <button class="selection-clip-btn" type="button" data-clip-action="example" title="Give a concrete worked example" hidden>Example</button>
    <button class="selection-clip-btn" type="button" data-clip-action="study" title="Open Study Tools with this passage" hidden>Study tools</button>
    <button class="selection-clip-config-btn" type="button" aria-label="Configure selection actions" aria-expanded="false" title="Configure selection actions">
      <span aria-hidden="true">⚙</span>
    </button>
  </div>
  <div class="selection-clip-menu" role="group" aria-label="Selection clip actions" hidden>
    <p class="selection-clip-menu-title">Selection bar actions</p>
    <div class="selection-clip-options"></div>
  </div>
</div>
<section class="reader-panel" id="reader-panel" role="region" aria-label="SocratiQ focused reader" hidden>
  <header class="reader-header">
    <div class="reader-heading">
      <p class="reader-eyebrow">SocratiQ reader</p>
      <h2 class="reader-title">Ask about the text</h2>
      <p class="reader-header-note">A focused explanation, grounded in this passage.</p>
    </div>
    <button class="reader-icon-button reader-close" type="button" aria-label="Close SocratiQ reader" title="Close">
      <span aria-hidden="true">×</span>
    </button>
  </header>
  <label class="reader-sessions" hidden>Recent passages
    <select class="reader-session-select" aria-label="Recent passages"></select>
  </label>
  <p class="reader-privacy">The selected passage and surrounding section are sent with your learning preferences for AI explanation when you ask.</p>
  <div class="reader-body" role="region" aria-label="Selected passage and answers" tabindex="0">
  <details class="reader-preferences">
    <summary>Learning preferences</summary>
    <div class="reader-preferences-fields">
      <label>Explanation level<select class="reader-level"><option value="beginner">Beginner — define the essentials</option><option value="intermediate" selected>Intermediate — connect concepts</option><option value="advanced">Advanced — examine trade-offs</option></select></label>
      <label>What do you already know? <span>(optional)</span><textarea class="reader-background" rows="1" maxlength="1200" placeholder="For example: I know Python; hardware is new to me."></textarea></label>
      <label>How should explanations help you? <span>(optional)</span><textarea class="reader-teaching" rows="1" maxlength="800" placeholder="For example: Define symbols and use everyday analogies."></textarea></label>
      <fieldset class="reader-clip-prefs">
        <legend>Selection bar actions</legend>
        <div class="reader-clip-prefs-options"></div>
      </fieldset>
      <fieldset class="reader-byok-box">
        <legend>Connect your own AI (optional) <button type="button" class="reader-byok-back-inline">← Learning preferences</button></legend>
        <button type="button" class="reader-byok-sso">Sign in with OpenRouter (Gemini / Claude / GPT)</button>
        <label>Provider<select class="reader-byok-provider"><option value="google-gemini">Google Gemini (${BYOK_PROVIDERS['google-gemini'].defaultModel})</option><option value="anthropic">Anthropic Claude (${BYOK_PROVIDERS.anthropic.defaultModel})</option><option value="openrouter">OpenRouter (Gemini / Claude / GPT)</option><option value="openai">OpenAI (${BYOK_PROVIDERS.openai.defaultModel})</option><option value="groq">Groq (${BYOK_PROVIDERS.groq.defaultModel})</option><option value="atlascloud">Atlas Cloud (${BYOK_PROVIDERS.atlascloud.defaultModel})</option><option value="ollama">Local Ollama (${BYOK_PROVIDERS.ollama.defaultModel})</option></select></label>
        <label>Model<input type="text" class="reader-byok-model" value="${BYOK_PROVIDERS['google-gemini'].defaultModel}" maxlength="160"></label>
        <p class="reader-byok-address" id="reader-byok-address" hidden></p>
        <label>API key <a class="reader-byok-portal" href="https://aistudio.google.com/app/apikey" target="_blank" rel="noopener noreferrer">Get free Gemini key ↗</a><input type="password" class="reader-byok-key" aria-describedby="reader-byok-address" autocomplete="off" spellcheck="false" maxlength="512" placeholder="Paste API key (session-only by default)"></label>
        <label class="selection-clip-option"><input type="checkbox" class="reader-byok-remember"><span>Remember key in this browser</span></label>
        <div class="reader-preference-actions"><button type="button" class="reader-byok-connect">Connect model</button><button type="button" class="reader-byok-disconnect">Use free shared model</button></div>
        <p class="reader-byok-status" role="status" aria-live="polite"></p>
      </fieldset>
      <p>Saved in this browser. Included when you ask AI; avoid sensitive details. Changes apply to your next question.</p>
      <div class="reader-preference-actions"><button type="button" class="reader-preferences-save">Save preferences</button><button type="button" class="reader-preferences-clear">Clear preferences</button><button type="button" class="reader-byok-open-inline" aria-label="Personal AI model (Gemini, Claude, OpenRouter)…" title="Personal AI model (Gemini, Claude, OpenRouter)…">Personal AI model…</button></div>
      <p class="reader-preferences-status" role="status" aria-live="polite"></p>
    </div>
  </details>
  <div class="reader-tools" hidden>
    <button class="reader-study" type="button">Study tools</button>
    <button class="reader-tour-replay" type="button">Replay tour</button>
    <button class="reader-tour-replay reader-guides" type="button" aria-haspopup="dialog">Guides</button>
    <span class="reader-study-status" role="status" aria-live="polite"></span>
  </div>
    <section class="reader-source" aria-label="Selected source" hidden>
      <div class="reader-source-head">
        <p class="reader-source-label">Selected passage</p>
        <span class="reader-taxonomy-badge" hidden></span>
      </div>
      <a class="reader-source-link" target="_blank" rel="noopener noreferrer"></a>
      <p class="reader-quote"></p>
    </section>
    <div class="reader-instruction">
      <strong>Select a passage to begin.</strong>
      Choose a paragraph to preview, or highlight text and select “Explain this.”<span class="reader-keyboard-tip"> For a selection, press <kbd>Ctrl</kbd>+<kbd>Shift</kbd>+<kbd>E</kbd>.</span>
      <button class="reader-choose" type="button">Choose a paragraph</button>
    </div>
    <div class="reader-thread" role="log" aria-label="Explanation conversation" aria-live="off"></div>
    <div class="reader-learning" role="group" aria-label="Learning actions" hidden>
      <button class="reader-explain" type="button">Explain passage</button>
      <button type="button" data-learning="simplify">Simplify</button>
      <button type="button" data-learning="example">Show an example</button>
      <button type="button" data-learning="check">Check my understanding</button>
      <button type="button" data-learning="taxonomy">Map to taxonomy</button>
      <button type="button" data-learning="more" hidden>More detail</button>
      <button type="button" class="reader-reset">Start over</button>
      <button class="reader-choose" type="button">Choose another paragraph</button>
    </div>
  </div>
  <p class="reader-status" role="status" aria-live="polite"></p>
  <div class="reader-error" hidden>
    <span class="reader-error-text" role="alert"></span>
    <span class="reader-retry-countdown" aria-hidden="true"></span>
    <button class="reader-retry" type="button">Retry</button>
  </div>
  <div class="reader-check-bar" role="group" aria-label="Check actions" hidden>
    <p class="reader-check-progress" id="socratiq-reader-check-progress" hidden></p>
    <button type="button" data-learning="hint" hidden>Give me a hint</button>
    <button type="button" data-learning="reveal" hidden>Show the answer</button>
    <button type="button" data-learning="next" hidden>Next question</button>
    <button type="button" data-learning="reflect" hidden>End check</button>
  </div>
  <div class="reader-confidence" role="group" aria-label="How sure are you? Optional" hidden>
    <span class="reader-confidence-label" aria-hidden="true">How sure are you?</span>
    <button type="button" data-confidence="guess" aria-pressed="false">Guessing</button>
    <button type="button" data-confidence="fair" aria-pressed="false">Fairly sure</button>
    <button type="button" data-confidence="sure" aria-pressed="false">Sure</button>
  </div>
  <form class="reader-composer" aria-disabled="true">
    <textarea rows="1" aria-label="Ask a follow-up question" aria-describedby="socratiq-reader-footnote" placeholder="Select a passage to begin" disabled></textarea>
    <button class="reader-send" type="submit" aria-label="Send question" title="Send" disabled>
      <span aria-hidden="true">↑</span>
    </button>
    <button class="reader-stop" type="button" aria-label="Stop explanation" hidden>Stop</button>
  </form>
  <p id="socratiq-reader-footnote" class="reader-footnote">SocratiQ uses AI and can make mistakes. Check claims in the book.</p>
  <p class="reader-model-bar"><span class="reader-model-status">Free shared model</span> · <button type="button" class="reader-footnote-link">Connect your own Gemini or Claude</button></p>
</section>
`;
