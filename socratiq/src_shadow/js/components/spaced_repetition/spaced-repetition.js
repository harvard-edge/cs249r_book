import { MAX_INTERVAL_DAYS } from './utils/import-validation.js';

// A flashcard and its review schedule. The schedule is a variant of SM-2: each
// review updates the ease factor and the number of days until the next review.
export class FlashCard {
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
        this.created = new Date().toISOString();
    }

    // Rebuilds a card from stored or imported data, where dates may be text. A
    // missing or unreadable review date becomes null, which counts as due.
    static fromData(data) {
        const card = Object.assign(new FlashCard(data.question, data.answer), data);
        card.nextReviewDate = Number.isFinite(Date.parse(data.nextReviewDate)) ? new Date(data.nextReviewDate) : null;
        card.reviewHistory = (data.reviewHistory || []).map(review => ({ ...review, date: new Date(review.date) }));
        card.tags = data.tags || [];
        return card;
    }

    // The latest rating, or null before the first review.
    get lastRating() {
        return this.reviewHistory.length ? this.reviewHistory.at(-1).quality : null;
    }

    // Records one review, rated 0 (reset), 2 (hard), 3 (good) or 5 (memorized), and
    // reschedules the card. This changes the card in memory only; the caller saves it.
    review(quality) {
        this.reviewHistory.push({
            date: new Date(),
            quality: quality,
            interval: this.interval,
            easeFactor: this.easeFactor
        });

        if (quality < 3) {
            this.repetitions = 0;
            // A reset costs extra ease on top of the adjustment below.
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
            this.interval = 3;
        } else if (this.repetitions === 2) {
            this.interval = 7;
        } else {
            this.interval = Math.round(this.interval * this.easeFactor * (quality === 5 ? 1.2 : 1));
        }
        this.interval = Math.min(this.interval, MAX_INTERVAL_DAYS);

        this.nextReviewDate = new Date();
        this.nextReviewDate.setDate(this.nextReviewDate.getDate() + this.interval);

        this.lastReviewQuality = quality;
    }
}

// Counts the cards that were reviewed successfully and are not due again yet.
export function deckProgress(cards, now = new Date()) {
    const total = cards.length;
    const learned = cards.filter(card =>
        card.repetitions > 0 && card.nextReviewDate && new Date(card.nextReviewDate) > now).length;
    return { total, learned, percentage: total ? Math.round((learned / total) * 100) : 0 };
}
