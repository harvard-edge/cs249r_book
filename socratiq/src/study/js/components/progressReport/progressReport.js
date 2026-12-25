// Builds the progress report message from quiz history, with charts as Mermaid code.

import { getDBInstance } from '../../libs/utils/indexDb.js';

async function initDB() {
    const dbManager = await getDBInstance();
    if (!dbManager || !dbManager.db) {
        throw new Error('Database not properly initialized');
    }
    return dbManager;
}

async function getLastReportDate() {
    try {
        const dbManager = await initDB();
        const reports = await dbManager.getAll('reportHistory');
        
        if (reports.length === 0) {
            return null;
        }
        
        const lastReport = reports.reduce((latest, current) => 
            latest.date > current.date ? latest : current
        );
        return new Date(lastReport.date);
    } catch (error) {
        console.error('Error getting last report date:', error);
        throw error;
    }
}

async function getNewQuizAttempts(lastReportDate) {
    try {
        const dbManager = await initDB();
        const allQuizzes = await dbManager.getAll('quizHistory');
        const newAttempts = {};

        allQuizzes.forEach(quiz => {
            const filteredAttempts = quiz.attempts.filter(attempt => {
                const attemptDate = new Date(attempt.date);
                return !lastReportDate || attemptDate > lastReportDate;
            });

            if (filteredAttempts.length > 0) {
                newAttempts[quiz.pageUrl ? `${quiz.quizTitle} (${quiz.pageUrl})` : quiz.quizTitle] = filteredAttempts;
            }
        });

        return newAttempts;
    } catch (error) {
        console.error('Error getting new quiz attempts:', error);
        throw error;
    }
}

export async function recordEvaluatedReportHistory(report) {
    try {
        const dbManager = await initDB();
        await dbManager.add('reportHistory', {
            date: new Date().toISOString(),
            schemaVersion: 2,
            report: report
        });
    } catch (error) {
        console.error('Error saving report history:', error);
        throw error;
    }
}

function formatQuizResults(attempts) {
    let report = '';
    
    Object.entries(attempts).forEach(([quizTitle, quizAttempts]) => {
        report += `\n## ${quizTitle}\n\n`;
        
        quizAttempts.forEach((attempt, index) => {
            const date = new Date(attempt.date).toLocaleString();
            const score = `${attempt.score.correct}/${attempt.score.total}`;
            const percentage = ((attempt.score.correct / attempt.score.total) * 100).toFixed(1);
            
            report += `Attempt ${index + 1} (${date})\n`;
            report += `Score: ${score} (${percentage}%)\n\n`;
            
            attempt.answers.forEach(answer => {
                report += `Q: ${answer.question}\n`;
                report += `A: ${answer.selectedAnswerText}\n`;
                report += answer.wasCorrect ? 
                    `Note: Student answered this correctly with "${answer.selectedAnswerText}"\n` :
                    `Note: Student answered this incorrectly with "${answer.selectedAnswerText}"\n`;
                report += '\n';
            });
            report += '---\n\n';
        });
    });

    return report;
}

async function getAllQuizHistory() {
    try {
        const dbManager = await initDB();
        const allQuizzes = await dbManager.getAll('quizHistory');
        const quizHistory = {};
        
        allQuizzes.forEach(quiz => {
            quizHistory[quiz.pageUrl ? `${quiz.quizTitle} (${quiz.pageUrl})` : quiz.quizTitle] = quiz.attempts;
        });
        
        return quizHistory;
    } catch (error) {
        console.error('Error getting quiz history:', error);
        throw error;
    }
}

async function getLastReport() {
    try {
        const dbManager = await initDB();
        const reports = await dbManager.getAll('reportHistory');
        
        if (reports.length === 0) {
            return null;
        }
        
        const lastReport = reports.reduce((latest, current) => 
            latest.date > current.date ? latest : current
        );
        return lastReport;
    } catch (error) {
        console.error('Error getting last report:', error);
        throw error;
    }
}

// Chapter numbers repeat across volumes. Quiz attempts only establish practice
// on their recorded pages and cannot establish a chapter completion count.
export function formatProgressSummary(allQuizHistory) {
    let summary = '## Study quiz history\n\n';
    for (const [label, attempts] of Object.entries(allQuizHistory)) {
        summary += `- ${label} — ${attempts.length} ${attempts.length === 1 ? 'attempt' : 'attempts'}\n`;
    }
    return summary + '\nReading progress is tracked separately.\n';
}

async function processQuizDataForCharts(allQuizHistory) {
    
    const dateAttempts = new Map();
    
    Object.values(allQuizHistory).forEach(quizData => {
        if (Array.isArray(quizData)) {
            quizData.forEach(attempt => {
                const date = new Date(attempt.date).toLocaleDateString('en-US', { 
                    month: 'short',
                    day: 'numeric'
                }).toLowerCase();
                
                if (!dateAttempts.has(date)) {
                    dateAttempts.set(date, { correct: 0, total: 0 });
                }
                
                const stats = dateAttempts.get(date);
                if (attempt.score) {
                    stats.correct += attempt.score.correct || 0;
                    stats.total += attempt.score.total || 0;
                }
            });
        }
    });

    const dates = Array.from(dateAttempts.keys());
    const averageScores = dates.map(date => {
        const stats = dateAttempts.get(date);
        return stats.total > 0 ? Math.round((stats.correct / stats.total) * 100) : 0;
    });
    
    let mermaidXYChart = '```mermaid\n';
    mermaidXYChart += 'xychart-beta\n';
    mermaidXYChart += '    title "Quiz Performance Over Time"\n';
    mermaidXYChart += '    x-axis [' + dates.join(', ') + ']\n';
    mermaidXYChart += '    y-axis "Score %" 0 --> 100\n';
    mermaidXYChart += '    bar [' + averageScores.join(', ') + ']\n';
    mermaidXYChart += '```\n';
    mermaidXYChart += '$$This chart shows your average quiz scores over time. Each bar represents the percentage of correct answers for that day.$$\n';

    let mermaidQuadrantChart = '```mermaid\n';
    mermaidQuadrantChart += 'quadrantChart\n';
    mermaidQuadrantChart += '    title Learning Competency Matrix\n';
    mermaidQuadrantChart += '    x-axis Theory --> Practice\n';
    mermaidQuadrantChart += '    y-axis Basic --> Advanced\n';
    // Mermaid quadrantChart places quadrant-1 at top-right (Practice + Advanced),
    // quadrant-2 at top-left (Theory + Advanced), quadrant-3 at bottom-left
    // (Theory + Basic), and quadrant-4 at bottom-right (Practice + Basic).
    mermaidQuadrantChart += '    quadrant-1 "Practical"\n';
    mermaidQuadrantChart += '    quadrant-2 "Conceptual"\n';
    mermaidQuadrantChart += '    quadrant-3 "Foundational"\n';
    mermaidQuadrantChart += '    quadrant-4 "Implementation"\n';

    const quadrantPositions = {
        conceptual: { x: 0.25, y: 0.75 },       // Top-left (quadrant-2: Analyze/Evaluate)
        practical: { x: 0.75, y: 0.75 },        // Top-right (quadrant-1: Apply/Synthesize)
        theoretical: { x: 0.25, y: 0.25 },      // Bottom-left (quadrant-3: Remember/Understand)
        implementation: { x: 0.75, y: 0.25 }   // Bottom-right (quadrant-4: Operational mechanics)
    };

    let dotIndex = 0;
    Object.values(allQuizHistory).forEach(quizData => {
        if (Array.isArray(quizData)) {
            quizData.forEach(attempt => {
                if (Array.isArray(attempt.answers)) {
                    attempt.answers.forEach(answer => {
                        const category = categorizeQuestion(answer.question);
                        const basePosition = quadrantPositions[category];
                        dotIndex += 1;

                        // Deterministic spiral spread within each quadrant so points never jitter randomly.
                        const angle = dotIndex * 2.399963229728653;
                        const radius = 0.03 + ((dotIndex % 4) * 0.025);
                        const x = Number(Math.max(0.1, Math.min(0.9, basePosition.x + Math.cos(angle) * radius)).toFixed(3));
                        const y = Number(Math.max(0.1, Math.min(0.9, basePosition.y + Math.sin(angle) * radius)).toFixed(3));

                        mermaidQuadrantChart += `    q${dotIndex}: [${x}, ${y}] color: ${answer.wasCorrect ? '#16a34a' : '#dc2626'}\n`;
                    });
                }
            });
        }
    });

    mermaidQuadrantChart += '```\n';
    mermaidQuadrantChart += '$$This matrix shows your performance across different question types. Each dot represents an answer (green=correct, red=incorrect) plotted in its respective category quadrant.$$\n';

    return {
        xyChart: mermaidXYChart,
        quadrantChart: mermaidQuadrantChart
    };
}

function categorizeQuestion(question) {
    const patterns = {
        implementation: /\b(?:code|debug|optimize|configure|deploy|kernel|register|script)\b/i,
        conceptual: /\b(?:compare|contrast|analyze|evaluate|design|trade-?off)\b/i,
        practical: /\b(?:how|implement|build|create|develop|compute|calculate)\b/i,
        theoretical: /\b(?:what|why|describe|explain|define|concept)\b/i,
    };

    const text = String(question || '');
    for (const [category, pattern] of Object.entries(patterns)) {
        if (pattern.test(text)) return category;
    }
    return 'theoretical';
}

export async function generateProgressReport() {
    try {
        const lastReportDate = await getLastReportDate();
        const allQuizHistory = await getAllQuizHistory();

        let report = '# Learning Progress Report\n';
        report += `Generated on: ${new Date().toLocaleString()}\n\n`;

        if (!allQuizHistory || Object.keys(allQuizHistory).length === 0) {
            report += 'No Study quiz attempts saved yet. Try a quiz after reading a section, then revisit it in a few days. Reading progress is tracked separately.\n';

            return {
                success: true,
                report,
                charts: null,
                newAttempts: 0,
                lastReportDate: null,
                isFromCache: false
            };
        }

        const newAttempts = await getNewQuizAttempts(lastReportDate);
        const lastReport = await getLastReport();

        if (Object.keys(newAttempts).length === 0 && lastReport) {
            return {
                success: true,
                report: `${report}No new quiz attempts since last report.\n`,
                charts: lastReport.charts || await processQuizDataForCharts(allQuizHistory),
                newAttempts: 0,
                lastReportDate,
                isFromCache: true
            };
        }

        report += formatProgressSummary(allQuizHistory);

        if (Object.keys(newAttempts).length > 0) {
            report += '\n## Recent Quiz Results\n';
            report += formatQuizResults(newAttempts);
        } else {
            report += '\nNo new quiz attempts since last report.\n';
        }

        const charts = await processQuizDataForCharts(allQuizHistory);

        const result = {
            success: true,
            report,
            charts,
            newAttempts: Object.keys(newAttempts).length,
            lastReportDate,
            isFromCache: false
        };

        return result;

    } catch (error) {
        console.error('Error generating progress report:', error);
        return {
            success: false,
            message: "Error generating report",
            error: error.message
        };
    }
}
