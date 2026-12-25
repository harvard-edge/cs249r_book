// Makes the quiz performance report from the scores in IndexedDB. The PDF includes a
// hidden copy of the scores and a checksum, which verifyReport.js can check.

import { jsPDF } from 'jspdf';
import { autoTable } from 'jspdf-autotable';
import { getAllHighScores, getQuizHistory } from './quiz-storage.js';
import { generateContentHash, uint8ArrayToBase64 } from '../../libs/utils/hashUtils.js';
import { generateUniqueId } from '../../libs/utils/utils.js';

// Downloads the PDF and returns its checksum and timestamp.
async function generateQuizPDF() {
    const doc = new jsPDF();
    const highScores = await getAllHighScores();
    
    const reportId = generateUniqueId();
    
    // A chapter number alone is ambiguous across books. Preserve the recorded
    // page scope, and keep old title-only scores visibly unassigned.
    const chapterQuizzes = highScores.reduce((acc, score) => {
        const chapterMatch = score.quizTitle.match(/^(\d+)\./);
        const chapter = chapterMatch ? chapterMatch[1] : 'Other';
        let sourceUrl = '';
        try {
            const url = new URL(score.pageUrl);
            if (['https:', 'http:'].includes(url.protocol)) {
                sourceUrl = `${url.origin}${url.pathname}`.replace(/\/$/, '');
            }
        } catch {}
        const key = JSON.stringify([sourceUrl, chapter]);
        if (!acc.has(key)) acc.set(key, {chapter, sourceUrl, quizzes: []});
        acc.get(key).quizzes.push(score);
        return acc;
    }, new Map());

    function writeGroupHeading(group, y) {
        if (y > 235) { doc.addPage(); y = 20; }
        doc.setFontSize(16);
        doc.text(`Chapter ${group.chapter}`, 20, y);
        doc.setFontSize(9);
        const sourceLines = doc.splitTextToSize(`Source: ${group.sourceUrl || 'Unassigned source'}`, 170);
        doc.text(sourceLines, 20, y + 7);
        return y + 11 + sourceLines.length * 5;
    }

    doc.setFontSize(20);
    doc.text('Quiz Performance Report', 20, 20);
    doc.setFontSize(12);
    doc.text(`Generated on: ${new Date().toLocaleDateString()}`, 20, 30);

    let yPosition = 40;

    // The hidden copy stores the titles without spaces.
    const normalizedHighScores = highScores.map(score => ({
        ...score,
        quizTitle: score.quizTitle.replace(/\s+/g, '')
    }));

    const verificationData = {
        reportId,
        highScores: normalizedHighScores,
        generatedDate: new Date().toLocaleDateString()
    };
    const contentToHash = JSON.stringify(verificationData);
    // ASCII metadata survives PDF string escaping without altering stored IDs.
    const verificationPayload = `base64:${uint8ArrayToBase64(new TextEncoder().encode(contentToHash))}`;

    // verifyReport.js finds the data by these markers in the text of the PDF.
    doc.setFontSize(1);
    doc.setTextColor(255, 255, 255);
    doc.text('---VERIFY_CONTENT_START---\n', 10, 15, { visible: false });
    doc.text(`${verificationPayload}\n`, 10, 16, { visible: false });
    doc.text('---VERIFY_CONTENT_END---', 10, 17, { visible: false });
    doc.setTextColor(0, 0, 0);
    doc.setFontSize(12);

    const timestamp = new Date().toISOString();
    const hash = generateContentHash(contentToHash, timestamp);

    for (const group of chapterQuizzes.values()) {
        const {quizzes} = group;
        yPosition = writeGroupHeading(group, yPosition);

        for (const quiz of quizzes) {
            if (yPosition > 250) {
                doc.addPage();
                yPosition = 20;
            }

            const history = await getQuizHistory(quiz);
            
            doc.setFontSize(14);
            doc.text(quiz.quizTitle, 25, yPosition);
            yPosition += 10;

            doc.setFontSize(12);
            doc.text(`Best Score: ${quiz.percentageScore}%`, 30, yPosition);
            yPosition += 7;
            doc.text(`Total Attempts: ${history?.length || 0}`, 30, yPosition);
            yPosition += 10;

            if (history && history.length > 0) {
                const tableData = history.map(attempt => [
                    new Date(attempt.date).toLocaleDateString(),
                    `${attempt.score.correct}/${attempt.score.total}`,
                    `${((attempt.score.correct/attempt.score.total) * 100).toFixed(1)}%`
                ]);

                autoTable(doc, {
                    startY: yPosition,
                    head: [['Date', 'Score', 'Percentage']],
                    body: tableData,
                    margin: { left: 30 },
                    tableWidth: 150
                });

                yPosition = doc.lastAutoTable.finalY + 10;
            }
        }
        yPosition += 10;
    }

    doc.addPage();
    doc.setFontSize(18);
    doc.text('Detailed Questions and Answers by Chapter', 20, 20);
    yPosition = 30;

    for (const group of chapterQuizzes.values()) {
        const {quizzes} = group;
        yPosition = writeGroupHeading(group, yPosition);

        for (const quiz of quizzes) {
            const history = await getQuizHistory(quiz);
            if (!history || history.length === 0) continue;

            const latestAttempt = history[history.length - 1];
            
            doc.setFontSize(14);
            doc.text(`${quiz.quizTitle}`, 25, yPosition);
            yPosition += 10;

            const questionTableData = (latestAttempt.answers || []).map(answer => {
                const matchedQuestion = latestAttempt.quizData
                    ?.find(q => q?.question === answer.question);
                const choices = Array.isArray(matchedQuestion?.answers)
                    ? matchedQuestion.answers.map(a => a.text).join('\n')
                    : '';

                return [
                    answer.question,
                    choices,
                    answer.correctAnswer,
                    answer.selectedAnswerText,
                    answer.wasCorrect ? 'Correct' : 'Incorrect'
                ];
            });

            autoTable(doc, {
                startY: yPosition,
                head: [['Question', 'Answer Choices', 'Correct Answer', 'Your Answer', 'Result']],
                body: questionTableData,
                margin: { left: 20 },
                columnStyles: {
                    0: { cellWidth: 50 },
                    1: { cellWidth: 40 },
                    2: { cellWidth: 35 },
                    3: { cellWidth: 35 },
                    4: { cellWidth: 15 }
                },
                styles: {
                    overflow: 'linebreak',
                    cellPadding: 2,
                    fontSize: 8
                },
                headStyles: {
                    fillColor: [66, 135, 245],
                    fontSize: 9,
                    fontStyle: 'bold'
                },
                didDrawCell: (data) => {
                    if (data.section === 'body' && data.column.index === 4) {
                        const cell = data.cell;
                        const isCorrect = cell.raw === 'Correct';
                        doc.setFillColor(isCorrect ? 200 : 255, isCorrect ? 255 : 200, 200);
                        doc.rect(cell.x, cell.y, cell.width, cell.height, 'F');
                        doc.setTextColor(0);
                        doc.text(cell.raw, cell.x + cell.width / 2, cell.y + cell.height / 2, {
                            align: 'center',
                            baseline: 'middle'
                        });
                    }
                }
            });

            yPosition = doc.lastAutoTable.finalY + 10;

            if (yPosition > 250) {
                doc.addPage();
                yPosition = 20;
            }
        }
    }

    doc.addPage();
    doc.setFontSize(16);
    doc.text('Report Metadata Checksum', 20, 20);

    doc.setFontSize(12);
    doc.text('This checksum checks the embedded report metadata for consistency.', 20, 40);
    doc.text('Metadata Checksum:', 20, 60);
    doc.setFont(undefined, 'bold');
    doc.text(hash, 20, 70);
    doc.setFont(undefined, 'normal');
    doc.text('Generated:', 20, 90);
    doc.text(timestamp, 20, 100);

    doc.text('It does not certify authorship, mastery, or the visible PDF contents.', 20, 120);

    doc.save('quiz-performance-report.pdf');

    return { hash, timestamp };
}

export { generateQuizPDF };
