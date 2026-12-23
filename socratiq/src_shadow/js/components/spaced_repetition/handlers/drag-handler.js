// Drag-and-drop for the card grid. Dropping a card on another swaps the two and
// saves the deck. The modal calls initialize after each render of the grid.
export class SpacedRepetitionDragHandler {
    constructor(modalHandler) {
        this.modalHandler = modalHandler;
        this.draggedCard = null;
    }

    initialize() {
        const cardContainer = this.modalHandler.shadowRoot.querySelector("#flashcardList");
        if (!cardContainer) {
            console.warn("Card container not found");
            return;
        }

        const cards = cardContainer.querySelectorAll('[data-card-index]');

        cards.forEach((card, index) => {
            
            card.setAttribute('draggable', true);
            
            // Avoid double listeners when initialize runs twice on the same elements.
            card.removeEventListener('dragstart', this._dragStart);
            card.removeEventListener('dragend', this._dragEnd);
            card.removeEventListener('dragover', this._dragOver);
            card.removeEventListener('dragleave', this._dragLeave);
            card.removeEventListener('drop', this._drop);
            
            card.style.cursor = 'grab';
            
            this.addDragListeners(card);
        });
    }

    // Arrow functions keep one stable reference each, so listeners can be removed.
    _dragStart = (e) => {
        
        this.draggedCard = e.target;
        e.target.classList.add('opacity-50');
        e.dataTransfer.effectAllowed = 'move';
        e.dataTransfer.setData('text/plain', e.target.dataset.cardIndex);
        e.target.style.cursor = 'grabbing';
    };

    _dragEnd = (e) => {
        if (this.draggedCard) {
            this.draggedCard.classList.remove('opacity-50');
            this.draggedCard.style.cursor = 'grab';
            this.draggedCard = null;
        }
    };

    _dragOver = (e) => {
        e.preventDefault();
        e.stopPropagation();
        e.dataTransfer.dropEffect = 'move';
        const card = e.target.closest('[data-card-index]');
        if (card && card !== this.draggedCard) {
            card.classList.add('bg-blue-50', 'dark:bg-blue-900/20');
        }
    };

    _dragLeave = (e) => {
        const card = e.target.closest('[data-card-index]');
        if (card) {
            card.classList.remove('bg-blue-50', 'dark:bg-blue-900/20');
        }
    };

    _drop = (e) => {
        e.preventDefault();
        e.stopPropagation();
        const card = e.target.closest('[data-card-index]');
        if (!card) return;

        card.classList.remove('bg-blue-50', 'dark:bg-blue-900/20');

        if (!this.draggedCard || this.draggedCard === card) {
            return;
        }

        const draggedIdx = parseInt(this.draggedCard.dataset.cardIndex);
        const dropIdx = parseInt(card.dataset.cardIndex);

        this.swapCards(draggedIdx, dropIdx);
    };

    addDragListeners(card) {
        card.addEventListener('dragstart', this._dragStart);
        card.addEventListener('dragend', this._dragEnd);
        card.addEventListener('dragover', this._dragOver);
        card.addEventListener('dragleave', this._dragLeave);
        card.addEventListener('drop', this._drop);
    }

    swapCards(fromIndex, toIndex) {
        
        const cards = this.modalHandler.chapterSets.get(
            parseInt(this.modalHandler.currentChapter.chapter)
        );
        
        if (!cards) {
            console.error("No cards found for current chapter");
            return;
        }

        [cards[fromIndex], cards[toIndex]] = [cards[toIndex], cards[fromIndex]];

        // The save is not awaited, so the catch below does not see a failed write.
        try {
            this.modalHandler.storageHandler.saveToLocalStorage();
            
            this.modalHandler.showAllCards();
        } catch (error) {
            console.error("Error during save/render:", error);
        }
    }
}
