// Shared helpers for the chat: notices, scrolling, element ids, message buttons and
// chart placement.

import { copy_download } from "../../components/settings/copy_download.js";

const copy_buttons = `
          
<div id="utility-btn-container" class="flex space-x-2 p-2" style="color: var(--socratiq-accent, #8e1537);">
<!-- <button id="reference-btn" class="bg-blue-100 text-zinc-900 px-4 py-0.5 rounded-md">1</button> -->
    <!-- Buttons with icons -->

         <button id='highlight-btn' class="w-4 h-4 flex items-center justify-center hover:text-blue-700"
              title="Highlight">
              <svg xmlns="http://www.w3.org/2000/svg" fill="none" viewBox="0 0 24 24" stroke-width="1.5" stroke="currentColor" class="icons">
                <path stroke-linecap="round" stroke-linejoin="round" d="m21 21-5.197-5.197m0 0A7.5 7.5 0 1 0 5.196 5.196a7.5 7.5 0 0 0 10.607 10.607Z" />
              </svg>
            </button>

                <button id='sr-send-btn' type="button" aria-label="Send to flashcards" class="w-4 h-4 mr-2 flex items-center justify-center hover:text-blue-700 st-send-btn">
                <svg xmlns="http://www.w3.org/2000/svg" fill="none" viewBox="0 0 24 24" stroke-width="1.5" stroke="currentColor" class="icons">
  <path stroke-linecap="round" stroke-linejoin="round" d="M17.593 3.322c1.1.128 1.907 1.077 1.907 2.185V21L12 17.25 4.5 21V5.507c0-1.108.806-2.057 1.907-2.185a48.507 48.507 0 0 1 11.186 0Z" />
</svg>
              </button>
<button id='share-btn' class="w-4 h-4 flex items-center justify-center hover:text-blue-700" title="Share"><svg xmlns="http://www.w3.org/2000/svg" fill="none" viewBox="0 0 24 24" stroke-width="1.5" stroke="currentColor" class="icons">
<path stroke-linecap="round" stroke-linejoin="round" d="M7.217 10.907a2.25 2.25 0 1 0 0 2.186m0-2.186c.18.324.283.696.283 1.093s-.103.77-.283 1.093m0-2.186 9.566-5.314m-9.566 7.5 9.566 5.314m0 0a2.25 2.25 0 1 0 3.935 2.186 2.25 2.25 0 0 0-3.935-2.186Zm0-12.814a2.25 2.25 0 1 0 3.933-2.185 2.25 2.25 0 0 0-3.933 2.185Z" />
</svg>
</button>
<button id='copy-btn' class="w-4 h-4 mr-2 flex items-center justify-center hover:text-blue-700" title="Copy"><svg xmlns="http://www.w3.org/2000/svg" fill="none" viewBox="0 0 24 24" stroke-width="1.5" stroke="currentColor" class="icons">
<path stroke-linecap="round" stroke-linejoin="round" d="M15.75 17.25v3.375c0 .621-.504 1.125-1.125 1.125h-9.75a1.125 1.125 0 0 1-1.125-1.125V7.875c0-.621.504-1.125 1.125-1.125H6.75a9.06 9.06 0 0 1 1.5.124m7.5 10.376h3.375c.621 0 1.125-.504 1.125-1.125V11.25c0-4.46-3.243-8.161-7.5-8.876a9.06 9.06 0 0 0-1.5-.124H9.375c-.621 0-1.125.504-1.125 1.125v3.5m7.5 10.375H9.375a1.125 1.125 0 0 1-1.125-1.125v-9.25m12 6.625v-1.875a3.375 3.375 0 0 0-3.375-3.375h-1.5a1.125 1.125 0 0 1-1.125-1.125v-1.5a3.375 3.375 0 0 0-3.375-3.375H9.75" />
</svg>
</button>
<button id='download-btn' class="w-4 h-4 mr-2 flex items-center justify-center hover:text-blue-700" title="Download"><svg xmlns="http://www.w3.org/2000/svg" fill="none" viewBox="0 0 24 24" stroke-width="1.5" stroke="currentColor" class="icons">
<path stroke-linecap="round" stroke-linejoin="round" d="M3 16.5v2.25A2.25 2.25 0 0 0 5.25 21h13.5A2.25 2.25 0 0 0 21 18.75V16.5M16.5 12 12 16.5m0 0L7.5 12m4.5 4.5V3" />
</svg>
</button>
</div>`;

// Picks the learner's question out of longer text, for a heading or a search.
// Returns the text up to the first question mark, or all of it if there is none.
export function extractQuestion(text) {
  text = text.trim();
  
  text = text.replace(/^(Use this question:?\s*)/i, '');
  
  // Drop a leading asterisk left over from a Markdown list or emphasis.
  if (text.startsWith('*')) {
      const match = text.match(/\*(.*?)\?/);
      if (match) return match[1].trim() + '?';
  }
  
  const questionMatch = text.match(/(.*?)\?/);
  if (questionMatch) return questionMatch[0].trim();
  
  return text;
}

export function generateUniqueId() {
  const timestamp = new Date().getTime();

  const randomPart = Math.random().toString(36).substring(2, 10);

  const performance =
    window.performance && window.performance.now
      ? window.performance.now().toString(36).replace(".", "")
      : "";

  return `id-${timestamp}-${performance}-${randomPart}`;
}

export const ANSWER_IN_PROGRESS = 'Wait for this answer to finish, then try again.';

// Shows a small notice at the bottom left for 2 seconds. Every type except
// "success" is shown as an error.
export function alert(shadowElem, text, type) {
  const token = "none";
  try {
    let noticeElement;
    if (type === "success") {
      noticeElement = shadowElem.querySelector("#success-notice");
      if (!noticeElement) {
        noticeElement = document.createElement("div");
        noticeElement.id = "success-notice";
        noticeElement.style.display = "none";
        noticeElement.style.position = "fixed";
        noticeElement.style.bottom = "5px";
        noticeElement.style.left = "5px";
        noticeElement.style.background = "lightgreen";
        noticeElement.style.padding = "5px";
        noticeElement.style.borderRadius = "5px";
        noticeElement.style.zIndex = "9999";

        shadowElem.appendChild(noticeElement);
      }
      noticeElement.textContent = text;
      noticeElement.style.display = "block";

      setTimeout(() => {
        noticeElement.style.display = "none";
      }, 2000);
      return token;
    } else {
      noticeElement = shadowElem.querySelector("#error-notice");
      if (!noticeElement) {
        noticeElement = document.createElement("div");
        noticeElement.id = "error-notice";
        noticeElement.style.display = "none";
        noticeElement.style.position = "fixed";
        noticeElement.style.bottom = "5px";
        noticeElement.style.left = "5px";
        noticeElement.style.background = "lightcoral";
        noticeElement.style.padding = "5px";
        noticeElement.style.borderRadius = "5px";
        noticeElement.style.zIndex = "9999";
        shadowElem.appendChild(noticeElement);
      }
      noticeElement.textContent = text;
      noticeElement.style.display = "block";
      setTimeout(() => {
        noticeElement.style.display = "none";
      }, 2000);
    }
  } catch (error) {
    console.error("Error in alert function:", error);
  }
}

export function scrollToBottom(shadowRoot) {
  const iframeContainer = shadowRoot.querySelector("#message-container");

  if (iframeContainer) {
    // Wait for the next frame, when the new content has been laid out.
    requestAnimationFrame(() => {
      iframeContainer.scrollTop = iframeContainer.scrollHeight;
    });
  }
}

export function scrollToBottomSmooth(shadowRoot) {
  const iframeContainer = shadowRoot.querySelector("#message-container");
  let scrollTarget = shadowRoot.querySelector("#scroll-target");

  if (iframeContainer && scrollTarget) {
    scrollTarget.scrollIntoView({ behavior: "smooth" });
  } else if (iframeContainer && !scrollTarget) {
    scrollTarget = document.createElement("div");
    scrollTarget.id = "scroll-target";
    iframeContainer.appendChild(scrollTarget);
    scrollTarget.scrollIntoView({ behavior: "smooth" });
  }
}

// Scrolls to the latest AI message, found by its difficulty menu.
export function scrollToTopSmooth(shadowRoot) {
  const iframeContainer = shadowRoot.querySelector("#message-container");
  
  const difficultyDropdowns = iframeContainer.querySelectorAll(".difficulty-dropdown");
  const lastDifficultyDropdown = difficultyDropdowns[difficultyDropdowns.length - 1];
  
  if (lastDifficultyDropdown) {
    lastDifficultyDropdown.scrollIntoView({ behavior: "smooth", block: 'start' });
  }
}

function cloneInto(shadowEle, originalElementId, newId, targetContainerId, beforeScrollTarget) {
  const source = shadowEle.querySelector(`#${originalElementId}`);
  if (!source) {
    console.error("Element with ID " + originalElementId + " not found.");
    return null;
  }

  const clone = source.cloneNode(true);
  if (newId !== "") clone.id = newId;
  else clone.removeAttribute("id");

  if (targetContainerId !== "") {
    const target = shadowEle.querySelector(`#${targetContainerId}`);
    if (!target) {
      console.error("Target container with ID " + targetContainerId + " not found.");
    } else if (beforeScrollTarget && targetContainerId === "message-container") {
      target.insertBefore(clone, shadowEle.querySelector("#scroll-target"));
    } else {
      target.appendChild(clone);
    }
  }
  return clone;
}

// Clones a hidden template. An empty newId removes the id from the clone. Returns
// null if the template is missing.
export function cloneElementById(shadowEle, originalElementId, newId = "", targetContainerId = "") {
  return cloneInto(shadowEle, originalElementId, newId, targetContainerId, true);
}

function generateHighPrecisionUniqueId() {
  const perfTime = performance.now().toString().replace(".", "");
  const randomPortion = Math.random().toString(36).substring(2, 15);
  return `id-${perfTime}-${randomPortion}`;
}

export function assignUniqueIdsToElementAndChildren(element) {
  if (!element || element.closest?.('svg')) return;
  element.id = generateHighPrecisionUniqueId();

  for (const child of element.querySelectorAll("*")) {
    if (child.closest?.('svg')) continue;
    child.id = generateHighPrecisionUniqueId();
  }
}

// Gives the element and all its children (outside <svg>, whose internal <style>
// rules and <marker> url(#...) references depend on Mermaid's unique IDs) new ids.
// Returns the new ids of the elements listed in idsToTrack, in that order.
export function assignAndTrackUniqueIds(element, idsToTrack = []) {
  const trackedNewIds = new Array(idsToTrack.length).fill(null);
  if (!element) return trackedNewIds;

  if (!element.closest?.('svg')) {
    const rootIndex = idsToTrack.indexOf(element.id);
    const rootId = generateHighPrecisionUniqueId();
    element.id = rootId;
    if (rootIndex !== -1) {
      trackedNewIds[rootIndex] = rootId;
    }
  }

  element.querySelectorAll("*").forEach(child => {
    if (child.closest?.('svg')) return;
    const originalId = child.id;
    const newId = generateHighPrecisionUniqueId();
    child.id = newId;
    
    const trackIndex = idsToTrack.indexOf(originalId);
    if (trackIndex !== -1) {
      trackedNewIds[trackIndex] = newId;
    }
  });

  return trackedNewIds;
}

export function showPopover(shadowEle, message, type = "info", duration = 3000) {
    const popover = document.createElement('div');
    popover.style.cssText = `
        position: fixed;
        bottom: 20px;
        left: 20px;
        padding: 12px 24px;
        border-radius: 8px;
        opacity: 0;
        transform: translateY(20px);
        transition: all 0.3s ease;
        z-index: 10000;
        font-size: 14px;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
    `;
    popover.classList.add('popover-socratiq');

    switch(type) {
        case "info":
            popover.style.backgroundColor = 'rgba(142, 21, 55, 0.9)';
            popover.style.color = 'white';
            break;
        case "error":
            popover.style.backgroundColor = 'rgba(239, 68, 68, 0.9)';
            popover.style.color = 'white';
            break;
        case "success":
            popover.style.backgroundColor = 'rgba(34, 197, 94, 0.9)';
            popover.style.color = 'white';
            break;
        default:
            popover.style.backgroundColor = 'rgba(142, 21, 55, 0.9)';
            popover.style.color = 'white';
    }

    popover.textContent = message;
    shadowEle.appendChild(popover);

    setTimeout(() => {
        popover.style.opacity = "1";
        popover.style.transform = "translateY(0)";
    }, 10);

    setTimeout(() => {
        popover.style.opacity = "0";
        popover.style.transform = "translateY(-20px)";
        setTimeout(() => popover.remove(), 300);
    }, duration);
}

// Adds the button row to a message. accumulatedResponse is the Markdown that the copy,
// download and flashcard buttons use.
export function add_copy_paste_share_buttons(
  shadowEle,
  clone,
  ref_buttons_element,
  accumulatedResponse = ""
) {
  if (accumulatedResponse) {
    clone.setAttribute("data-markdown", accumulatedResponse);
  }

  const container = document.createElement("div");
  container.setAttribute("class", "flex justify-between");
  container.classList.add("copy-paste-share-btn-container");

  const refButtonsContainer = document.createElement("div");
  refButtonsContainer.setAttribute("class", "flex items-center");

  if (ref_buttons_element instanceof Element) {
    refButtonsContainer.appendChild(ref_buttons_element);
  }

  const copyButtonsContainer = document.createElement("div");
  copyButtonsContainer.innerHTML = copy_buttons;

  container.appendChild(refButtonsContainer);
  container.appendChild(copyButtonsContainer);

  clone.appendChild(container);

  copy_download(shadowEle, clone);

  return clone;
}

// Opens every link in the message in a new tab.
export function make_links_load_new_page(clone) {
  const links = clone.querySelectorAll("a");

  links.forEach((link) => {
    link.setAttribute("target", "_blank");
    link.setAttribute("rel", "noopener noreferrer");
  });
}

// Stores the request on the message so the difficulty menu can repeat it.
export function updateCloneAttributes(clone, prompt, type, title='') {
  if (!(clone instanceof HTMLElement)) {
    throw new Error("Invalid clone element provided.");
  }

  clone.setAttribute('data-prompt', prompt);
  clone.setAttribute('data-type', type);
  clone.setAttribute('data-title', title);
}

export function removeSkeletonLoaders(clone) {
  const skeletonLoaders = clone.querySelectorAll('.skeleton-loader');
  skeletonLoaders.forEach(loader => loader.remove());
  
  const loaderElements = clone.querySelectorAll('.loader');
  loaderElements.forEach(loader => loader.remove());

  return clone;
}

// Adds the diagram before the "Related" questions, or at the end if there are none.
// messageContent is inserted as HTML, so it must already be safe.
export function insertDiagramElements(messageContent, clone) {
  const strongElements = clone.querySelectorAll('strong');
  
  const relatedElement = Array.from(strongElements).find(el => 
    el.textContent.toLowerCase().includes('related')
  );

  const diagramDiv = document.createElement('div');
  diagramDiv.className = 'generated-diagram';
  diagramDiv.style.cssText = `
    margin: 1.5rem 0;
    padding: 1rem;
    border-radius: 8px;
    background-color: #f8f9fa;
    border: 1px solid #e9ecef;
  `;
  
  diagramDiv.innerHTML = `
    <h3 style="margin-bottom: 1rem; font-weight: 600; color: #1f2937;">Generated Diagram</h3>
    ${messageContent}
  `;
          
  if (relatedElement) {
    relatedElement.parentElement.parentElement.insertBefore(
      diagramDiv, 
      relatedElement.parentElement
    );
  } else {
    clone.appendChild(diagramDiv);
  }
}

export function findClosestAIMessage(element) {
  if (!element) {
    console.warn('No element provided to findClosestAIMessage');
    return null;
  }
  
  const selectors = [
    '.ai-message-chat',
    '.message-container[data-type="ai"]',
    '[id^="id-"][class*="text-sm"][class*="markdown-preview-container"]',
    '.markdown-preview-container'
  ];
  
  for (const selector of selectors) {
    const match = element.closest(selector);
    if (match) {
      return match;
    }
  }
  
  console.warn('Could not find parent AI message element. Element:', element);
  return null;
}

// Places two charts about one third and two thirds of the way through a report.
export function insertAtProportionalPoints(parentElement, firstComponent, secondComponent) {
    try {

        // Leave out charts that were already inserted.
        const children = Array.from(parentElement.children).filter(child => 
            !child.classList.contains('chart-wrapper')
        );
        const totalChildren = children.length;

        const oneThirdIndex = Math.round(totalChildren / 3);
        const twoThirdsIndex = Math.round((totalChildren * 2) / 3);

        const firstWrapper = document.createElement('div');
        firstWrapper.className = 'chart-wrapper xy-chart-container';
        firstWrapper.style.cssText = `
            margin: 1.5rem 0;
            padding: 1rem;
            border-radius: 8px;
            background-color: #f8f9fa;
            border: 1px solid #e9ecef;
        `;
        firstWrapper.appendChild(firstComponent);

        const secondWrapper = document.createElement('div');
        secondWrapper.className = 'chart-wrapper quadrant-chart-container';
        secondWrapper.style.cssText = `
            margin: 1.5rem 0;
            padding: 1rem;
            border-radius: 8px;
            background-color: #f8f9fa;
            border: 1px solid #e9ecef;
        `;
        secondWrapper.appendChild(secondComponent);

        const firstInsertionPoint = children[oneThirdIndex];

        if (firstInsertionPoint) {
            firstInsertionPoint.parentNode.insertBefore(firstWrapper, firstInsertionPoint);
        } else {
            parentElement.appendChild(firstWrapper);
        }

        // The children do not include the first chart, so the index is still right.
        const updatedChildren = Array.from(parentElement.children).filter(child => 
            !child.classList.contains('chart-wrapper')
        );
        const newSecondInsertionPoint = updatedChildren[twoThirdsIndex];

        if (newSecondInsertionPoint) {
            newSecondInsertionPoint.parentNode.insertBefore(secondWrapper, newSecondInsertionPoint);
        } else {
            parentElement.appendChild(secondWrapper);
        }

        return true;
    } catch (error) {
        console.error('Error inserting components at proportional points:', error);
        return false;
    }
}

export function injectOfflineWarning(clone) {
  const markdownContainer = clone.querySelector('.markdown-preview-container');
  if (!markdownContainer) return;

  const warningDiv = document.createElement('div');
  warningDiv.className = 'offline-warning';
  warningDiv.style.cssText = `
    background-color: #fff3cd;
    border: 1px solid #ffeeba;
    border-left: 4px solid #ffc107;
    border-radius: 4px;
    padding: 1rem;
    margin-bottom: 1.5rem;
    font-size: 0.95rem;
    color: #856404;
  `;

  warningDiv.innerHTML = `
    <div style="
      display: flex;
      align-items: center;
      gap: 0.5rem;
      margin-bottom: 0.25rem;
    ">
      <span style="font-size: 1.25rem;">⚠️</span>
      <strong>Offline Mode</strong>
    </div>
    <div style="margin-left: 1.75rem;">
      This quiz was generated offline. Some features may be limited.
    </div>
  `;

  markdownContainer.insertBefore(warningDiv, markdownContainer.firstChild);
}

export function cleanupPopovers(shadowEle) {
    const popovers = shadowEle.querySelectorAll('.popover-socratiq');
    popovers.forEach(popover => popover.remove());
}
