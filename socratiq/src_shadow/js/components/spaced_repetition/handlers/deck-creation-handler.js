const MAX_NAME_LENGTH = 50;

// The "New Deck" dialog. It exists only while it is open.
export class DeckCreationHandler {
    constructor(modal) {
        this.modal = modal;
        this.element = null;
        this.isCreating = false;
    }

    get isOpen() { return Boolean(this.element); }

    open() {
        if (this.isOpen) return;
        const isDark = this.modal.themeManager.isDark();
        const text = isDark ? '#e6edf3' : '#1f2328';
        const control = isDark ? '#21262d' : '#ffffff';
        this.element = document.createElement('div');
        this.element.id = 'deckCreationModal';
        this.element.className = 'fixed inset-0 bg-gray-600 bg-opacity-50 z-[10000]';
        this.element.innerHTML = `
            <div role="dialog" aria-modal="true" aria-labelledby="deckCreationTitle"
                 class="relative top-1/2 left-1/2 transform -translate-x-1/2 -translate-y-1/2 rounded-lg p-6 w-96 max-w-[90vw] shadow-xl"
                 style="background-color: ${isDark ? '#0d1117' : '#ffffff'}; color: ${text};">
                <h3 id="deckCreationTitle" class="text-lg font-semibold mb-4" style="color: ${text} !important;">Create New Deck</h3>
                <div class="mb-4">
                    <label for="deckNameInput" class="block text-sm font-medium mb-2" style="color: ${isDark ? '#9ca3af' : '#6b7280'};">Deck Name</label>
                    <input type="text" id="deckNameInput" placeholder="Enter deck name..." maxlength="${MAX_NAME_LENGTH}" autocomplete="off"
                           aria-describedby="deckNameError"
                           class="w-full px-3 py-2 border rounded-md focus:outline-none focus:ring-2 focus:ring-blue-500"
                           style="background-color: ${control} !important; color: ${text} !important; border-color: ${isDark ? '#30363d' : '#d0d7de'} !important;">
                    <div id="deckNameError" class="text-red-500 text-sm mt-1"></div>
                </div>
                <div class="flex justify-end space-x-2">
                    <button id="cancelDeckCreation" class="px-4 py-2 text-sm rounded-md transition-colors"
                            style="background-color: ${isDark ? '#21262d' : '#f3f4f6'}; color: ${text};">Cancel</button>
                    <button id="createDeck" class="px-4 py-2 text-sm bg-blue-600 hover:bg-blue-700 text-white rounded-md transition-colors disabled:opacity-50 disabled:cursor-not-allowed">Create Deck</button>
                </div>
            </div>`;
        this.modal.shadowRoot.appendChild(this.element);
        this.input = this.element.querySelector('#deckNameInput');
        this.createButton = this.element.querySelector('#createDeck');

        this.input.addEventListener('input', () => this.validate());
        this.createButton.addEventListener('click', () => this.create());
        this.element.querySelector('#cancelDeckCreation').addEventListener('click', () => this.close());
        this.element.addEventListener('click', event => {
            if (event.target === this.element) this.close();
        });
        this.element.addEventListener('keydown', event => {
            if (event.key === 'Enter' && event.target === this.input) {
                event.preventDefault();
                this.create();
            } else if (event.key === 'Tab') {
                this.keepFocusInside(event);
            }
        });
        this.input.focus();
    }

    close() {
        this.element?.remove();
        this.element = null;
    }

    // Shows what is wrong with the name, if anything. Returns true for a usable name.
    // Names are compared without regard to case.
    validate() {
        const name = this.input.value.trim();
        let error = '';
        if (!name) error = 'Please enter a deck name';
        else if (this.modal.decks.some(deck => deck.title.toLowerCase() === name.toLowerCase())) {
            error = 'A deck with this name already exists';
        }
        this.element.querySelector('#deckNameError').textContent = error;
        this.createButton.disabled = this.isCreating || Boolean(error);
        return !error;
    }

    async create() {
        if (this.createButton.disabled || !this.validate()) return;
        const name = this.input.value.trim();
        this.isCreating = this.createButton.disabled = true;
        const created = await this.modal.attempt('The deck could not be created', () => this.modal.createDeck(name));
        this.isCreating = this.createButton.disabled = false;
        if (created) this.close();
    }

    keepFocusInside(event) {
        const controls = [...this.element.querySelectorAll('button:not(:disabled), input')];
        const [first, last] = [controls[0], controls.at(-1)];
        const active = this.modal.shadowRoot.activeElement;
        if (active !== (event.shiftKey ? first : last)) return;
        event.preventDefault();
        (event.shiftKey ? last : first).focus();
    }
}
