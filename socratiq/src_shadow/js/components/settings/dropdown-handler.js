import { DIFFICULTY_LEVELS } from '../../../configs/client.config.js';

// Handles the difficulty menu on an AI message. It repeats the message's original
// request at the chosen level by sending an aiActionCompleted event to index.js.
export class DropdownHandler {
  constructor(shadowRoot) {
    this.shadowRoot = shadowRoot;
  }

  handleDifficultySelection(dropdownElement, selectedIndex, ele) {
    const aiMessage = dropdownElement.closest('.ai-message-chat');
    if (!aiMessage) {
      console.error('Could not find parent AI message');
      return;
    }

    const originalPrompt = aiMessage.getAttribute('data-prompt');
    const messageType = aiMessage.getAttribute('data-type');
    const quizTitle = aiMessage.getAttribute('data-title');

    if (!originalPrompt || !messageType) {
      console.error('Missing required attributes on AI message');
      return;
    }

    aiMessage.setAttribute('data-difficulty', selectedIndex);

    const selectedDifficulty = DIFFICULTY_LEVELS[selectedIndex];

    const newPrompt = `${originalPrompt}`;

    const event = new CustomEvent('aiActionCompleted', {
      detail: {
        type: messageType,
        text: newPrompt,
        ele: aiMessage,
        tempDifficultyLevel: selectedDifficulty,
        quizTitle: quizTitle
      }
    });

    window.dispatchEvent(event);
  }
}
