// Asks for the file format of a download. It exists only while it is open.
export class FormatDialog {
  constructor(modal) {
    this.modal = modal;
    this.element = null;
  }

  get isOpen() { return Boolean(this.element); }

  // Resolves with "json" or "anki", or with null if the reader closes the dialog.
  choose() {
    this.close();
    this.element = document.createElement("div");
    this.element.className = `format-dialog ${this.modal.themeManager.isDark() ? "dark" : ""}`;
    this.element.innerHTML = markup;
    this.modal.shadowRoot.appendChild(this.element);
    for (const [selector, format] of [[".json-btn", "json"], [".anki-btn", "anki"], [".close-btn", null], [".format-dialog-overlay", null]]) {
      this.element.querySelector(selector).addEventListener("click", () => this.close(format));
    }
    return new Promise(resolve => { this.resolve = resolve; });
  }

  close(format = null) {
    if (!this.element) return;
    this.element.remove();
    this.element = null;
    this.resolve(format);
  }
}

const markup = `
        <div class="format-dialog-overlay"></div>
        <div class="format-dialog-content" role="dialog" aria-modal="true" aria-label="Choose export format">
            <button class="close-btn" aria-label="Close dialog">
                <kbd>ESC</kbd>
            </button>
            <h3 class="text-lg font-semibold mb-4">Choose Export Format</h3>
            <button class="json-btn">
                <span class="flex items-center gap-2">
                    <svg class="w-5 h-5" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                        <path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M8 7H5a2 2 0 00-2 2v9a2 2 0 002 2h14a2 2 0 002-2V9a2 2 0 00-2-2h-3m-1 4l-3 3m0 0l-3-3m3 3V4" />
                    </svg>
                    JSON (App Format)
                </span>
            </button>
            <button class="anki-btn">
                <span class="flex items-center gap-2">
                    <svg class="w-5 h-5" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                        <path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M19 11H5m14 0a2 2 0 012 2v6a2 2 0 01-2 2H5a2 2 0 01-2-2v-6a2 2 0 012-2m14 0V9a2 2 0 00-2-2M5 11V9a2 2 0 012-2m0 0V5a2 2 0 012-2h6a2 2 0 012 2v2M7 7h10" />
                    </svg>
                    Anki Format (TXT)
                </span>
            </button>
        </div>
<style>
    .format-dialog {
        position: fixed;
        top: 0;
        left: 0;
        right: 0;
        bottom: 0;
        z-index: 9999;
        display: flex;
        align-items: center;
        justify-content: center;
    }

    .format-dialog-overlay {
        position: absolute;
        top: 0;
        left: 0;
        right: 0;
        bottom: 0;
        background-color: rgba(0, 0, 0, 0.5);
        backdrop-filter: blur(2px);
    }

    .format-dialog-content {
        position: relative;
        background: white;
        padding: 1.5rem;
        border-radius: 0.75rem;
        box-shadow: 0 20px 25px -5px rgba(0, 0, 0, 0.1), 0 10px 10px -5px rgba(0, 0, 0, 0.04);
        min-width: 300px;
        text-align: center;
        z-index: 10000;
    }

    .close-btn {
        position: absolute;
        top: 0.75rem;
        right: 0.75rem;
        padding: 0.25rem;
        border: none;
        background: transparent;
        color: rgb(156 163 175);
        cursor: pointer;
        border-radius: 0.375rem;
        transition: all 0.2s;
    }

    .close-btn:hover {
        color: rgb(107 114 128);
        background: rgb(243 244 246);
    }

    .format-dialog button:not(.close-btn) {
        display: block;
        width: 100%;
        margin: 0.75rem 0;
        padding: 0.75rem 1rem;
        border: none;
        border-radius: 0.5rem;
        cursor: pointer;
        font-size: 0.875rem;
        font-weight: 500;
        transition: all 0.2s;
    }

    .json-btn {
        background: rgb(59 130 246);
        color: white;
    }

    .json-btn:hover {
        background: rgb(29 78 216);
    }

    .anki-btn {
        background: rgb(34 197 94);
        color: white;
    }

    .anki-btn:hover {
        background: rgb(21 128 61);
    }

    .format-dialog.dark .format-dialog-content {
        background: #0d1117;
        color: #e6edf3;
    }
</style>`;
