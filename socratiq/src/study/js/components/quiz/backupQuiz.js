// Makes a fill-in-the-blank quiz from the section text without AI. answers/quiz.js uses it
// when the AI service is unavailable.
import nlp from "compromise";

function extractEntitiesAndNouns(text) {
  let doc = nlp(text);
  let sentences = doc.sentences().out("array");
  let data = sentences.map((sentence) => {
    let sentenceDoc = nlp(sentence);
    let entities = sentenceDoc.topics().out("array");
    let nouns = sentenceDoc
      .nouns()
      .out("array")
      .filter((noun) => !entities.includes(noun));
  
    return { sentence, entities, nouns };
  });
  return data;
}

function generateQuestions(data) {
  let questions = [];
  data.forEach(({ sentence, entities, nouns }) => {
    let words = nlp(sentence)
      .terms()
      .out("array")
      .filter((term) => !entities.includes(term) && !nouns.includes(term));
    let primarySource = entities.length > 0 ? entities : nouns;

    primarySource.forEach((entityOrNoun) => {
      let questionText = sentence.replace(entityOrNoun, "______");
      let correctAnswer = entityOrNoun;

      const choices = [...new Set([...primarySource, ...nouns, ...words])]
        .filter((item) => item !== correctAnswer);

      shuffleArray(choices);
      let wrongAnswers = choices.slice(0, 3);

      let question = {
        question: questionText,
        answers: [],
      };

      wrongAnswers.forEach((answer) => {
        question.answers.push({
          text: answer,
          correct: false,
          explanation: "This is not the correct answer for the blank.",
        });
      });

      question.answers.push({
        text: correctAnswer,
        correct: true,
        explanation: "This is the correct answer based on the context.",
      });

      shuffleArray(question.answers);

      questions.push(question);
    });
  });

  return questions;
}

// Returns up to three questions, or an empty array if no sentence is suitable.
export function createQuiz(text) {
  const data = extractEntitiesAndNouns(text);
  const questions = generateQuestions(data);

  const resp = filterAndProcessQuizData(questions);
  return resp["questions"];
}

function removeHTMLTagsAndSpecialPatterns(text) {
  text = text.replace(/<\/?[^>]+(>|$)/g, "");

  // Remove labels of one or two capital letters and a colon, such as "Q:".
  text = text.replace(/\b[A-Z]{1,2}\s*:\s*/g, "");

  return text;
}

function shuffleArray(array) {
  for (let i = array.length - 1; i > 0; i--) {
    const j = Math.floor(Math.random() * (i + 1));
    [array[i], array[j]] = [array[j], array[i]];
  }
}

function isValidQuestion(question) {
  const cleanText = removeHTMLTagsAndSpecialPatterns(question.question);
  const wordsCount = cleanText
    .replace(/______/g, "")
    .trim()
    .split(/\s+/).length;
  return wordsCount >= 3;
}

function filterAndProcessQuizData(quizData) {
  let validQuestions = quizData.filter(isValidQuestion);
  shuffleArray(validQuestions);

  let filteredQuestions = validQuestions
    .slice(0, 3)
    .map((question) => {
      return {
        ...question,
        question: removeHTMLTagsAndSpecialPatterns(question.question),
      };
    });

  return { questions: filteredQuestions };
}
