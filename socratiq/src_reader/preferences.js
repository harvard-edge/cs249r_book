// Learning preferences, and the choice of buttons on the selection bar.
import {
  readLearnerPreferences,
  saveLearnerPreferences,
  clearLearnerPreferences,
  SELECTION_CLIP_OPTIONS,
  DEFAULT_CLIP_ACTIONS,
  readClipActions,
  saveClipActions,
} from '../src_shared/preferences.js';

/** `onClipChange` runs after the reader turns a selection button on or off. */
export function createPreferences({ shell, hasStudy, onClipChange }) {
  const panel = shell.querySelector('.reader-preferences');
  const levelInput = shell.querySelector('.reader-level');
  const backgroundInput = shell.querySelector('.reader-background');
  const teachingInput = shell.querySelector('.reader-teaching');
  const status = shell.querySelector('.reader-preferences-status');
  const available = action => action !== 'study' || hasStudy;

  // The same check boxes appear on the selection bar and in the panel.
  function renderClipOptions(container) {
    for (const option of SELECTION_CLIP_OPTIONS) {
      if (!available(option.id)) continue;
      const label = document.createElement('label');
      label.className = 'selection-clip-option';
      const checkbox = document.createElement('input');
      checkbox.type = 'checkbox';
      checkbox.value = option.id;
      checkbox.dataset.clipOption = option.id;
      checkbox.addEventListener('change', () => {
        saveClipActions([...container.querySelectorAll('input[data-clip-option]:checked')].map(el => el.value));
        syncClipButtons();
        onClipChange();
      });
      const text = document.createElement('span');
      text.textContent = option.shortLabel;
      label.append(checkbox, text);
      container.appendChild(label);
    }
  }

  function syncClipButtons() {
    const enabled = new Set(readClipActions());
    for (const button of shell.querySelectorAll('[data-clip-action]')) {
      const action = button.dataset.clipAction;
      button.hidden = !available(action) || !enabled.has(action);
    }
    for (const checkbox of shell.querySelectorAll('input[data-clip-option]')) {
      checkbox.checked = enabled.has(checkbox.dataset.clipOption);
    }
  }

  function refresh() {
    const preferences = readLearnerPreferences();
    levelInput.value = preferences.level;
    backgroundInput.value = preferences.background;
    teachingInput.value = preferences.instructions;
    syncClipButtons();
  }

  panel.querySelector('summary').addEventListener('click', () => {
    delete panel.dataset.byokFocus;
    if (!panel.open) {
      refresh();
      status.textContent = '';
    }
  });
  shell.querySelector('.reader-preferences-save').addEventListener('click', () => {
    const { persisted } = saveLearnerPreferences({ level: levelInput.value, background: backgroundInput.value, instructions: teachingInput.value });
    refresh();
    status.textContent = persisted ? 'Preferences saved in this browser.' : 'Preferences apply on this page. Browser storage is unavailable.';
  });
  shell.querySelector('.reader-preferences-clear').addEventListener('click', () => {
    const { persisted } = clearLearnerPreferences();
    saveClipActions([...DEFAULT_CLIP_ACTIONS]);
    refresh();
    status.textContent = persisted ? 'Preferences cleared. Explanation level reset to Intermediate.' : 'Preferences cleared for this page. Browser storage is unavailable.';
  });
  renderClipOptions(shell.querySelector('.selection-clip-options'));
  renderClipOptions(shell.querySelector('.reader-clip-prefs-options'));
  refresh();

  return { refresh, syncClipButtons };
}
