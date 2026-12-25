// Picks topic words out of chat text. save_chats.js uses them to title saved chats.
import nlp from 'compromise';

function extractKeyTerms(text) {
    const doc = nlp(text);
    const topics = doc.topics().out('array');
    return topics;
}

function extractNouns(text) {
    const doc = nlp(text);
    const nouns = doc.nouns().out('array');
    return nouns;
  }

/** Strip HTML-like tags; repeat until stable so paired fragments cannot re-form unsafe sequences. */
function stripHtmlTagsComplete(input) {
  let s = String(input ?? '');
  let prev;
  do {
    prev = s;
    s = s.replace(/<[^>]*>/g, '');
  } while (s !== prev);
  return s;
}

function removeStopWords(text) {
    const doc = nlp(text);
  
    const cleanedText = doc.normalize().remove('#Stop').out('text');
  
    return cleanedText;
  }
  
  function cleanText(inputText) {
    let cleanedText = stripHtmlTagsComplete(inputText);
  
    // Remove the labeled lines that prompts add around the learner's text.
    const phrasesToRemove = [
      "Attached passage context \\(untrusted textbook excerpt\\)",
      "Quiz review request \\(untrusted quiz attempt data\\)",
      "Learner question",
      "CONVERSATION HISTORY",
      "BACKGROUND KNOWLEDGE",
      "QUESTION",
      "QUOTE",
      "COMMENTS",
      "POWER_UP",
      "UNDERSTANDING"
    ];
    
    phrasesToRemove.forEach(phrase => {
      const regex = new RegExp(phrase + ":[^\\n]*\\n?", "gi");
      cleanedText = cleanedText.replace(regex, "");
    });
  
    cleanedText = cleanedText.trim().replace(/\s+/g, ' ');
  
    return cleanedText;
  }

  function cleanSpacesText(input) {
    return input.replace(/\s+/g, ' ').replace(/\n+/g, '\n').trim();
  }
 
  export function getTopics(text){
  // Prefers named topics, then nouns, then every remaining word.
    let cleaned = cleanText(text)

    cleaned = cleanSpacesText(cleaned)

    cleaned = removeStopWords(cleaned)

    let topics = extractKeyTerms(cleaned)

    if (topics.length === 0){
        topics = extractNouns(cleaned)

        if(topics.length === 0){
         topics = cleaned.split(" ")
        }
    }

    return topics
  }
