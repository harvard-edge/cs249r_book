import { showPopover } from '../../../libs/utils/utils.js';
import { FormatDialog } from '../format-dialog.js';
import { MAX_IMPORT_BYTES, validateFlashcardImport } from '../utils/import-validation.js';
import { AnkiConverter } from '../utils/anki-converter.js';

// Mail programs refuse very long links, so longer decks are cut.
const MAX_MAIL_LENGTH = 1500;

function clickLink(properties) {
    Object.assign(document.createElement('a'), properties).click();
}

// Import, download, copy and share buttons of the flashcard window.
export class SpacedRepetitionInteractionHandler {
    constructor(modal) {
        this.modal = modal;
        this.formatDialog = new FormatDialog(modal);
        for (const [selector, action] of [
            ['#sr-import-btn', () => this.chooseImport()], ['#sr-download-btn', () => this.download()],
            ['#copyButton', () => this.copy()], ['#sr-share-btn', () => this.share()],
        ]) modal.find(selector).addEventListener('click', action);
    }

    notify(message, type = 'success') { showPopover(this.modal.shadowRoot, message, type); }

    chooseImport() {
        const input = document.createElement('input');
        input.type = 'file';
        input.accept = '.json,.csv,.txt';
        input.addEventListener('change', () => { if (input.files[0]) this.importFile(input.files[0]); });
        input.click();
    }

    async importFile(file) {
        let data;
        try {
            if (file.size > MAX_IMPORT_BYTES) throw new Error('Import file is too large');
            const text = await file.text();
            data = validateFlashcardImport(/\.json$/i.test(file.name) ? JSON.parse(text) : AnkiConverter.parseAnkiCSV(text));
        } catch (error) {
            console.error('Could not read the imported file:', error);
            this.notify('This file could not be read as flashcards', 'error');
            return;
        }
        if (await this.modal.attempt('The flashcards could not be imported', async () => {
            await this.modal.store.mergeImportedData(data);
            await this.modal.loadLibrary();
        })) this.notify('Flashcards imported');
    }

    async download() {
        const format = await this.formatDialog.choose();
        if (!format) return;
        await this.modal.attempt('The flashcards could not be downloaded', async () => {
            const data = await this.modal.store.exportToJSON();
            const date = new Date().toISOString().split('T')[0];
            const [name, type, content] = format === 'json'
                ? [`flashcards_backup_${date}.json`, 'application/json', JSON.stringify(data, null, 2)]
                : [`flashcards_anki_${date}.txt`, 'text/plain', AnkiConverter.convertToAnkiFormat(data)];
            const href = URL.createObjectURL(new Blob([content], { type }));
            clickLink({ href, download: name });
            setTimeout(() => URL.revokeObjectURL(href), 1000);
            this.notify('Download complete');
        });
    }

    async copy() {
        await this.modal.attempt('The flashcards could not be copied', async () => {
            const data = await this.modal.store.exportToJSON();
            await navigator.clipboard.writeText(JSON.stringify(data, null, 2));
            const showCheck = copied => {
                this.modal.find('#copyButton .copy-icon').classList.toggle('hidden', copied);
                this.modal.find('#copyButton .check-icon').classList.toggle('hidden', !copied);
            };
            showCheck(true);
            setTimeout(() => showCheck(false), 1000);
            this.notify('Copied to clipboard');
        });
    }

    // Opens an email with the cards on screen as text.
    share() {
        const cards = this.modal.visibleCards();
        if (!cards.length) {
            this.notify('There are no cards to share', 'info');
            return;
        }
        const title = this.modal.tag === null ? this.modal.currentChapter.title : `#${this.modal.tag}`;
        let body = '';
        let shared = 0;
        for (const { question, answer } of cards) {
            const next = `Q: ${question}\nA: ${answer}\n\n`;
            if (shared && encodeURIComponent(body + next).length > MAX_MAIL_LENGTH) break;
            body += next;
            shared++;
        }
        if (shared < cards.length) body += `(${cards.length - shared} more cards are not shown. Use Download to send the whole deck.)`;
        clickLink({ href: `mailto:?subject=${encodeURIComponent(`Flashcards: ${title}`)}&body=${encodeURIComponent(body)}` });
        this.notify('Opening your email program');
    }
}
