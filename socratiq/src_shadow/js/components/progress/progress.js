// Checklist of steps shown in an AI message while the answer is prepared.
// Every function here does nothing when the learner turns progress off in settings.
const progressContent = `
  <div
    id="checklist"
    class="w-full bg-white mx-auto text-blue-400 dark:text-blue-400 p-4 text-sm bg-zinc-200 dark:bg-zinc-800 rounded-lg space-y-2"
  ></div>
`;

let turnOffProgress = false;

// Despite its name, progressOff is the show_progress setting: true shows progress.
export function toggleProgress(progressOff){
  turnOffProgress = !progressOff
}

export function injectProgress(clone) {
  if(turnOffProgress) return null
  if(!clone) {
    console.warn('No clone element provided to injectProgress');
    return null;
  }

  const template = document.createElement("template");
  template.innerHTML = progressContent;
  
  let progress = clone.querySelector("#progress");
  
  if (!progress) {
    progress = document.createElement("div");
    progress.id = "progress";
    progress.className = "w-full";
    
    const messageContent = clone.querySelector(".message-content");
    if (messageContent) {
      messageContent.insertBefore(progress, messageContent.firstChild);
    } else {
      clone.appendChild(progress);
    }
  }

  progress.innerHTML = "";
  progress.appendChild(template.content.cloneNode(true));
  
  return progress;
}

// Removes the element after 500 ms so the last check mark can be seen.
export async function removeElementById(clone, elementId) {
  if (turnOffProgress) return;
  
  if (!clone) {
    console.warn(`No clone provided when removing ${elementId}`);
    return;
  }

  const elementToRemove = clone.querySelector(`#${elementId}`);

  if (elementToRemove) {
    revealSVGs(elementToRemove);
    setTimeout(() => {
      if (elementToRemove.parentNode) {
        elementToRemove.parentNode.removeChild(elementToRemove);
      }
    }, 500);
  } else {
    // The progress element is often already gone, so do not warn about it.
    if (elementId !== 'progress') {
      console.warn(`Element with ID '${elementId}' not found in clone - skipping removal`);
    }
  }
}

// Shows every check mark that is still hidden.
export function revealSVGs(clone) {
  if(turnOffProgress) return

  const svgElements = clone.querySelectorAll("svg.hidden");

  svgElements.forEach((svg) => {
    svg.classList.remove("hidden");
  });
}

function addItem(shadowEle, text, index) {
  if(turnOffProgress) return

  const checklist = shadowEle.querySelector("#checklist");
  if (checklist) {
    const item = document.createElement("div");
    item.className =
      "flex items-center text-blue-400 dark:text-blue-400 bg-transparent p-1 rounded-lg border-b border-zinc-300 dark:border-zinc-700 animate-fadeInUp";
    const row = document.createElement("div");
    row.className = "flex justify-between w-full items-center bg-white";
    const span = document.createElement("span");
    span.className = "font-mono";
    span.textContent = `• ${text}`;
    row.appendChild(span);
    row.insertAdjacentHTML(
      "beforeend",
      `<svg class="w-6 h-6 hidden" id="${"progress" + index}" fill="none" stroke="currentColor" viewBox="0 0 24 24" xmlns="http://www.w3.org/2000/svg"><path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M5 13l4 4L19 7"></path></svg>`
    );
    item.appendChild(row);

    checklist.appendChild(item);
  }
}

// Polls for an element. If the time runs out, the callback is never called.
export function waitForElementToDisplay(
  selector,
  clone,
  callback,
  checkFrequencyInMs,
  timeoutInMs
) {
  if(turnOffProgress) return

  const startTimeInMs = Date.now();
  const interval = setInterval(function () {
    if (Date.now() - startTimeInMs > timeoutInMs) {
      clearInterval(interval);
      return;
    }
    const element = clone.querySelector(selector);
    if (element) {
      clearInterval(interval);
      callback(element);
    }
  }, checkFrequencyInMs);
}

// Shows the check mark of one step, waiting up to 5 seconds for it to be added.
export function showProgressItem(clone, index) {
  if(turnOffProgress) return

  const svgId = `progress${index}`;
  waitForElementToDisplay(
    `#${svgId}`,
    clone,
    function (element) {
      element.classList.remove("hidden");
    },
    100,
    5000
  );
}

export function addProgress(list, shadowEle) {
  if(turnOffProgress) return

  list.forEach((item, index) => {
    setTimeout(() => addItem(shadowEle, item, index), 100 * index);
  });
}
