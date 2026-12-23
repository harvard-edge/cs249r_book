// A flashcard and its review schedule. The schedule is a variant of SM-2: each
// review updates the ease factor and the number of days until the next review.
export class FlashCard {
    static QUALITY = {
        BLACKOUT: 0,
        INCORRECT: 1,
        INCORRECT_EASY: 2,
        DIFFICULT: 3,
        HESITANT: 4,
        PERFECT: 5
    };

    constructor(question, answer) {
        this.question = question;
        this.answer = answer;
        this.repetitions = 0;
        this.easeFactor = 2.5;
        this.interval = 0;
        this.nextReviewDate = new Date();
        this.reviewHistory = [];
        this.id = crypto.randomUUID();
        this.lastReviewQuality = 0;
    }

    // Rebuilds a card from stored data, which must include nextReviewDate. Null
    // becomes 1970, so the card counts as due. A missing date is not valid.
    static fromData(data) {
        const card = new FlashCard(data.question, data.answer);
        Object.assign(card, data);
        card.nextReviewDate = new Date(data.nextReviewDate);
        return card;
    }

    edit(question, answer) {
        this.question = question;
        this.answer = answer;
        return this;
    }

    // Records one review with a quality from 0 to 5 (see QUALITY) and reschedules
    // the card. This changes the card in memory only; the caller saves it.
    review(quality) {
        this.reviewHistory.push({
            date: new Date(),
            quality: quality,
            interval: this.interval,
            easeFactor: this.easeFactor
        });

        if (quality < 3) {
            this.repetitions = 0;
            // A blackout costs extra ease on top of the adjustment below.
            if (quality === 0) {
                this.easeFactor = Math.max(1.3, this.easeFactor - 0.3);
            }
        } else {
            this.repetitions += 1;
        }

        this.easeFactor = Math.max(1.3, 
            this.easeFactor + (0.1 - (5 - quality) * (0.08 + (5 - quality) * 0.02)));

        if (this.repetitions === 0) {
            this.interval = 1;
        } else if (this.repetitions === 1) {
            this.interval = quality < 3 ? 1 : 3;
        } else if (this.repetitions === 2) {
            this.interval = quality < 3 ? 3 : 7;
        } else {
            const intervalMultiplier = quality < 3 ? 0.75 : (quality === 5 ? 1.2 : 1.0);
            this.interval = Math.round(this.interval * this.easeFactor * intervalMultiplier);
        }

        this.nextReviewDate = new Date();
        this.nextReviewDate.setDate(this.nextReviewDate.getDate() + this.interval);

        this.lastReviewQuality = quality;
    }

}