const dropTarget = ['bg-blue-50', 'dark:bg-blue-900/20'];

// Drag and drop for the card grid. Dropping a card on another swaps the two.
export class SpacedRepetitionDragHandler {
    constructor(modal, list) {
        this.modal = modal;
        this.list = list;
        this.dragged = null;
        const tile = event => event.target.closest?.('[data-card-index]');

        list.addEventListener('dragstart', event => {
            this.dragged = tile(event);
            if (!this.dragged) return;
            this.dragged.classList.add('opacity-50');
            event.dataTransfer.effectAllowed = 'move';
            event.dataTransfer.setData('text/plain', this.dragged.dataset.cardIndex);
        });
        list.addEventListener('dragend', () => {
            this.dragged?.classList.remove('opacity-50');
            this.dragged = null;
        });
        list.addEventListener('dragover', event => {
            const target = tile(event);
            if (!this.dragged || !target) return;
            event.preventDefault();
            event.dataTransfer.dropEffect = 'move';
            if (target !== this.dragged) target.classList.add(...dropTarget);
        });
        list.addEventListener('dragleave', event => tile(event)?.classList.remove(...dropTarget));
        list.addEventListener('drop', event => {
            const target = tile(event);
            if (!this.dragged || !target) return;
            event.preventDefault();
            target.classList.remove(...dropTarget);
            if (target !== this.dragged) {
                this.modal.swapCards(Number(this.dragged.dataset.cardIndex), Number(target.dataset.cardIndex));
            }
        });
    }

    // Marks the cards as draggable, or not, after the grid is drawn.
    update(enabled) {
        for (const tile of this.list.querySelectorAll('[data-card-index]')) {
            tile.draggable = enabled;
            tile.style.cursor = enabled ? 'grab' : '';
        }
    }
}
