// Saves the list of section quiz titles for each page URL in the quizTitles store.
// Quiz scores are kept separately, in components/quiz/quiz-storage.js.
import { getDBInstance } from '../utils/indexDb.js';

export class QuizStorage {
    constructor() {
        this.storeName = 'quizTitles';
        this.dbManager = null;
    }
  
    async initDB() {
        if (!this.dbManager) {
            this.dbManager = await getDBInstance();
        }
        return this.dbManager;
    }
  
    async saveQuizTitles(url, titles) {
        try {
            const dbManager = await this.initDB();
            const data = {
                url,
                titles,
                timestamp: new Date().toISOString()
            };
            
            return await dbManager.update(this.storeName, data);
        } catch (error) {
            console.error('Error saving quiz titles:', error);
            throw error;
        }
    }

}
