// The quoted passages shown above the chat input.

export function addToCopyContainer(text, shadowRoot, options = {}) {
  const copyContainer = shadowRoot.getElementById('copy-container');
  if (!copyContainer) return;

  copyContainer.classList.remove('hidden');

  const isReaderPassage = Boolean(options?.activeReaderPassage || String(text || '').startsWith('Current reader passage'));
  if (isReaderPassage) {
    const existing = copyContainer.querySelector('.copy-item[data-active-reader-passage="true"]');
    if (existing) {
      const existingP = existing.querySelector('p');
      if (existingP) existingP.textContent = text;
      return existing;
    }
  }

  const copyItem = document.createElement('div');
  copyItem.className = 'copy-item pulse-effect';
  if (isReaderPassage) {
    copyItem.dataset.activeReaderPassage = 'true';
  }
  
  const contentWrapper = document.createElement('div');
  contentWrapper.style.cssText = `
    display: flex;
    justify-content: space-between;
    align-items: center;
    width: 100%;
  `;
  
  const p = document.createElement('p');
  p.textContent = text;
  p.style.cssText = `
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
    margin: 0;
    flex: 1 1 auto;
    min-width: 0;
  `;
  
  const deleteBtn = document.createElement('button');
  deleteBtn.innerHTML = '×';
  deleteBtn.style.cssText = `
    margin-left: 4px;
    padding: 0 4px;
    color: #560d22;
    font-size: 16px;
    cursor: pointer;
    border: none;
    background: none;
    flex-shrink: 0;
  `;
  
  deleteBtn.addEventListener('click', (e) => {
    e.stopPropagation();
    copyItem.remove();
    if (copyContainer.children.length === 0) {
      copyContainer.classList.add('hidden');
    }
  });
  
  contentWrapper.appendChild(p);
  contentWrapper.appendChild(deleteBtn);
  copyItem.appendChild(contentWrapper);
  
  copyItem.style.cssText = `
    max-width: 260px;
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
    display: flex;
    align-items: center;
    transition: max-width 0.2s ease;
    background-color: #f7e6ea !important;
    color: #560d22 !important;
    border: 1px solid #eed0d7 !important;
    border-radius: 0.25rem !important;
    padding: 2px 6px !important;
    font-size: 13px !important;
    line-height: 1.2 !important;
  `;

  copyItem.addEventListener('click', () => {
    copyContainer.querySelectorAll('.copy-item').forEach(item => {
      if (item !== copyItem) item.classList.remove('expanded');
    });
    copyItem.classList.toggle('expanded');
    
    if (copyItem.classList.contains('expanded')) {
      copyItem.style.maxWidth = '100%';
      copyItem.style.whiteSpace = 'normal';
      p.style.whiteSpace = 'normal';
    } else {
      copyItem.style.maxWidth = '260px';
      copyItem.style.whiteSpace = 'nowrap';
      p.style.whiteSpace = 'nowrap';
    }
  });

  copyContainer.insertBefore(copyItem, copyContainer.firstChild);
  return copyItem;
}

export function clearCopyContainer(shadowRoot) {
  const copyContainer = shadowRoot.getElementById('copy-container');

  if (copyContainer) {
    while (copyContainer.firstChild) {
      copyContainer.removeChild(copyContainer.firstChild);
    }

    copyContainer.classList.add('hidden');

  }
}

export function getAllCopyContainerText(shadowRoot) {
  const copyContainer = shadowRoot.getElementById('copy-container');
  if (!copyContainer) return '';

  const texts = Array.from(copyContainer.querySelectorAll('.copy-item p'))
    .map(item => item.textContent.trim())
    .join('\n');

  return texts;
}

export function isCopyContainerHidden(shadowRoot) {
  const copyContainer = shadowRoot.getElementById('copy-container');
  return copyContainer ? copyContainer.classList.contains('hidden') : true;
}
