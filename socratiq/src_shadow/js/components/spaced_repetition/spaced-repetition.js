import { MAX_INTERVAL_DAYS } from './utils/import-validation.js';

// Reads a date from text, a number or a Date. Returns null if it is none of these.
function readDate(value) {
    const date = ['string', 'number'].includes(typeof value) || value instanceof Date ? new Date(value) : null;
    return date && Number.isFinite(date.getTime()) ? date : null;
}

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

    // Rebuilds a card from stored or imported data. Earlier versions stored some
    // fields as text or left them out, so a field that cannot be read gets its
    // default. A missing review date becomes null, which counts as due.
    static fromData(data) {
        // A stored field must not hide a method or getter of this class, such as the
        // lastRating that some versions stored.
        const fields = Object.fromEntries(Object.entries(data).filter(([key]) => !(key in FlashCard.prototype)));
        const number = (key, fallback, least = 0) => {
            const value = typeof data[key] === 'string' && data[key].trim() ? Number(data[key]) : data[key];
            return Number.isFinite(value) ? Math.max(least, value) : fallback;
        };
        const reviews = Array.isArray(data.reviewHistory) ? data.reviewHistory : [];
        return Object.assign(new FlashCard(), fields, {
            question: String(data.question ?? ''),
            answer: String(data.answer ?? ''),
            repetitions: Math.round(number('repetitions', 0)),
            easeFactor: number('easeFactor', 2.5, 1.3),
            interval: Math.min(number('interval', 0), MAX_INTERVAL_DAYS),
            lastReviewQuality: Math.min(5, Math.round(number('lastReviewQuality', 0))),
            nextReviewDate: readDate(data.nextReviewDate),
            created: readDate(data.created)?.toISOString() ?? null,
            reviewHistory: reviews.filter(review => readDate(review?.date) && [0, 1, 2, 3, 4, 5].includes(review.quality))
                .map(review => ({ ...review, date: readDate(review.date) })),
            tags: [...new Set(Array.isArray(data.tags) ? data.tags : [])].filter(tag => tag && typeof tag === 'string'),
        });
    }

    // The latest rating, or null before the first review.
    get lastRating() {
        return this.reviewHistory.length ? this.reviewHistory.at(-1).quality : null;
    }

    // Records one review, rated 0 (reset), 2 (hard), 3 (good) or 5 (memorized), and
    // reschedules the card. FlashcardStore.rateCard saves the result.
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
