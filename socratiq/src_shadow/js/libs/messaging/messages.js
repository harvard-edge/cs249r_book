// Creates chat messages by cloning the hidden templates in indexHtml.js.
import {cloneElementById} from '../utils/utils'

function updateDropdownText(element, difficultyIndex) {
    const difficultyLevels = ['🚲 Beginner', '🚗 Intermediate', '🚁 Advanced', '🛸 Bloom\'s Taxonomy'];
    const dropdown = element.querySelector('.difficulty-dropdown');
    if (dropdown) {
          dropdown.setAttribute('title', 'Select a difficulty level to redo the AI response');

        const currentLevel = dropdown.querySelector('.current-difficulty-level');
        if (currentLevel) {
            const index = Math.min(Math.max(parseInt(difficultyIndex, 10), 0), difficultyLevels.length - 1);
            currentLevel.textContent = difficultyLevels[index].slice(2).trim();
        }
    }
}

// Adds a new message to the chat. If ele is given for an AI message, reuses that
// element instead. AI messages get a border that pulses and then disappears.
export function get_message_element(shadowEle, type, ele='') {
    let clone;
    
    if (type === 'ai') {
      if (!ele) {
        clone = cloneElementById(shadowEle, "ai-message", '', 'message-container');
        const currentDifficulty = window.current_difficulty || 1;
        clone.setAttribute('data-difficulty', currentDifficulty);
        updateDropdownText(clone, currentDifficulty);
      } else {
        clone = ele;
        const storedDifficulty = ele.getAttribute('data-difficulty');
        if (storedDifficulty !== null) {
          clone.setAttribute('data-difficulty', storedDifficulty);
          updateDropdownText(clone, storedDifficulty);
        }
      }
  
      Object.assign(clone.style, {
        position: 'relative',
        borderRadius: '15px',
        border: '2px solid rgba(142, 21, 55, 0.2)'
      });
  
      const keyframes = [
        { border: '2px solid rgba(142, 21, 55, 0.2)' },
        { border: '2px solid rgba(142, 21, 55, 0.8)' },
        { border: '2px solid rgba(142, 21, 55, 0.2)' }
      ];
  
      const animation = clone.animate(keyframes, {
        duration: 2000,
        iterations: 3,
        easing: 'ease-in-out'
      });
  
      animation.onfinish = () => {
        clone.style.border = 'none';
      };
  
    } else {
      clone = cloneElementById(shadowEle, "human-message", '', 'message-container');
    }
    
    return clone;
  }

// Returns a container of numbered link buttons. The caller must insert it.
export function get_reference_buttons (shadowEle, clone, links){
const container = cloneElementById(shadowEle, "reference-btn-container", '')

 links.forEach((link, i) => {
    const a = cloneElementById(shadowEle, "reference-btn", '')
    a.setAttribute('href', link)
    a.textContent = i + 1
    container.appendChild(a);
  
 })  

return container

}
