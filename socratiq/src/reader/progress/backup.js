// Portable JSON progress backup, selective volume restore, and optional Chromium
// private-folder automatic backup for per-volume reading and self-check ledgers.
import {DAY_MS} from '../../shared/calendar.mjs';
import {ledgerKey, resumeKey, awardsKey, completionsKey, backupVolume} from './storage-keys.mjs';
import {automaticBackup} from './auto-backup.js';
import {parseLedger, serializeLedger, awardMirror, outcomes, recoverAwards, completionMirror,
  recoverCompletions, rebaseSections, unsupportedUpgrades, validChapter, validCompletion, validCorrection, withProgressLock} from './ledger.mjs';

// The file represents activity, never computed XP or badge claims. Replaying
// the ledger after reload applies the same rules as opening a chapter normally.
const FORMAT = 'socratiq-progress';
const VERSION = 1;
const MAX_BYTES = 8 * 1024 * 1024;
const volumeID = /^vol[1-9]\d{0,2}$/;
const sectionID = /^sec-[\w.-]{1,256}$/;
const itemID = /^(recall|q-[a-z0-9]{1,16})$/;
const keys = volume => [ledgerKey(volume), resumeKey(volume), awardsKey(volume), completionsKey(volume)];
const snapshot = volume => keys(volume).map(key => localStorage.getItem(key));

function requireValid(ok) {
  if (!ok) throw new Error('Invalid progress backup');
}

// Reject unknown fields at each level so future data cannot silently disappear
// on import or include unrelated settings and secrets in a download.
function fields(record, allowed) {
  requireValid(record && typeof record === 'object' && !Array.isArray(record));
  requireValid(Object.keys(record).every(key => allowed.includes(key)));
}
function day(value) {
  return Number.isInteger(value) && value >= 0 && value <= Math.floor(Date.now() / DAY_MS) + 1;
}
function title(text) {
  requireValid(typeof text === 'string' && text.length <= 1024);
}

function validateItem(item) {
  fields(item, ['key', 'result', 'firstAttempt', 'lastMiss', 'recovery', 'inactive', 'recheckAfter', 'corrected']);
  if ('corrected' in item) requireValid(validCorrection(item));
  if ('recheckAfter' in item) requireValid(day(item.recheckAfter) && day(item.firstAttempt));
  if ('inactive' in item) requireValid(item.inactive === true && item.result !== 'reviewed');
  requireValid(typeof item.key === 'string' && itemID.test(item.key) && outcomes.includes(item.result));
  requireValid(item.result === 'reviewed' ? item.firstAttempt === null
    : day(item.firstAttempt) || (item.result === 'deferred' && item.firstAttempt === null));
  if (item.lastMiss != null) requireValid(item.result === 'missed' && day(item.lastMiss));
  if (item.recovery != null) {
    requireValid(day(item.recovery) && day(item.firstAttempt) && item.recovery > item.firstAttempt);
  }
}

function eachUnique(rows, limit, validate) {
  requireValid(Array.isArray(rows) && rows.length <= limit);
  const seen = new Set();
  for (const row of rows) {
    validate(row);
    requireValid(!seen.has(row.key));
    seen.add(row.key);
  }
}

// Rebase only the deployment prefix (e.g. a preview subdirectory). Accept
// chapter paths, never a supplied host, query string or parent traversal.
function chapterPath(path, volume, prefix) {
  requireValid(typeof path === 'string' && path.length <= 1024 && /^\/(?:[\w.-]+\/)+[\w.-]*$/.test(path));
  const parts = path.split('/');
  requireValid(!parts.includes('.') && !parts.includes('..'));
  const volumes = parts.filter(part => volumeID.test(part));
  requireValid(volumes.length === 1 && volumes[0] === volume);
  return prefix + path.slice(path.indexOf('/' + volume + '/'));
}

function validateSection(entry, volume, prefix, lastDay) {
  fields(entry, ['key', 'title', 'read', 'firstRead', 'items', 'chapter', 'completedOn']);
  if ('chapter' in entry) requireValid(day(entry.firstRead) && validChapter(entry.chapter));
  if ('completedOn' in entry) requireValid(validCompletion(entry, lastDay));
  requireValid(typeof entry.key === 'string' && typeof entry.read === 'boolean');
  const [path, id, extra] = entry.key.split('#');
  requireValid(extra === undefined && id && sectionID.test(id));
  entry.key = chapterPath(path, volume, prefix) + '#' + id;
  if ('title' in entry) title(entry.title);
  requireValid(day(entry.firstRead) || (!entry.read && entry.firstRead === null));
  eachUnique(entry.items, 256, validateItem);
}

function validateVolume(book, prefix, lastDay) {
  fields(book, ['key', 'sections', 'resume']);
  requireValid(typeof book.key === 'string' && volumeID.test(book.key));
  eachUnique(book.sections, 5000, entry => validateSection(entry, book.key, prefix, lastDay));
  requireValid(!unsupportedUpgrades(book.sections).length);
  if (book.resume !== null) {
    fields(book.resume, ['path', 'id', 'title']);
    title(book.resume.title);
    requireValid(typeof book.resume.id === 'string' &&
      (book.resume.id === '' || sectionID.test(book.resume.id)));
    book.resume.path = chapterPath(book.resume.path, book.key, prefix);
    if (book.resume.id === '') requireValid(book.resume.path !== prefix + '/' + book.key + '/');
  }
  requireValid(book.sections.length || book.resume);
}

function validate(data, prefix) {
  fields(data, ['format', 'version', 'savedAt', 'volumes']);
  requireValid(data.format === FORMAT && data.version === VERSION &&
    typeof data.savedAt === 'string' && new Date(data.savedAt).toISOString() === data.savedAt);
  // A local calendar day can be ahead of the UTC date of the download.
  const lastDay = Math.floor(Math.min(Date.now(), Date.parse(data.savedAt)) / DAY_MS) + 1;
  eachUnique(data.volumes, 100, book => validateVolume(book, prefix, lastDay));
  requireValid(data.volumes.length);
  return data;
}

function collect(prefix) {
  const volumes = [];
  const skipped = [];
  const names = new Set();
  for (let i = 0; i < localStorage.length; i++) {
    const volume = backupVolume(localStorage.key(i));
    if (volume && volumeID.test(volume)) names.add(volume);
  }
  for (const key of [...names].sort()) {
    const [ledger, resume, mirror, dates] = snapshot(key);
    try {
      const sections = parseLedger(ledger ?? '[]');
      if (Array.isArray(sections) && !sections.length && !resume) continue;
      const bookmark = JSON.parse(resume);
      // Older bookmarks kept the full heading even when the UI shortened it.
      if (typeof bookmark?.title === 'string') bookmark.title = bookmark.title.slice(0, 160);
      // Only merge aliases in the browser's own historical data. Check each
      // original path before rebasing and keep imported files unambiguous.
      const paths = new Set(sections.map(entry => entry.key));
      requireValid(paths.size === sections.length);
      for (const entry of sections) {
        validateSection({...entry}, key, prefix);
      }
      const book = {key, sections: rebaseSections(sections, key, prefix), resume: bookmark};
      recoverAwards(book.sections, key, mirror);
      recoverCompletions(book.sections, key, dates);
      validateVolume(book, prefix);
      volumes.push(book);
    } catch {
      // A damaged volume must not prevent recovery of the other books.
      skipped.push(key);
    }
  }
  if (!volumes.length) return {blob: null, skipped};
  requireValid(volumes.length <= 100);
  const data = {format: FORMAT, version: VERSION, savedAt: new Date().toISOString(), volumes};
  const blob = new Blob([JSON.stringify(data)], {type: 'application/json'});
  requireValid(blob.size <= MAX_BYTES);
  return {blob, skipped};
}

function write(key, value) {
  if (value === null) localStorage.removeItem(key);
  else localStorage.setItem(key, value);
}

// localStorage has no transactions. Check for edits since the preview, write
// shrinking keys first, and undo completed writes in reverse on quota failure.
function replace(selected) {
  const changes = [];
  for (const {book, before} of selected) {
    const after = [serializeLedger(book.sections), book.resume ? JSON.stringify(book.resume) : null,
      awardMirror(book.sections, book.key), completionMirror(book.sections, book.key)];
    for (const [i, key] of keys(book.key).entries()) {
      if (localStorage.getItem(key) !== before[i]) return 'Progress changed. Choose the file again to refresh the preview.';
      changes.push({key, old: before[i], value: after[i], delta: (after[i]?.length || 0) - (before[i]?.length || 0)});
    }
  }
  const done = [];
  try {
    for (const change of changes.sort((a, b) => a.delta - b.delta)) {
      write(change.key, change.value);
      done.push(change);
    }
  } catch {
    let restored = true;
    for (const {key, old, value} of done.reverse()) {
      try {
        if (localStorage.getItem(key) === value) write(key, old);
        else restored = false;
      } catch { restored = false; }
    }
    return restored ? 'Could not save. Check available browser storage. No progress was replaced.'
      : 'Restore interrupted. Some progress may have changed. Keep your backup and check each volume.';
  }
}

function counts(sections) {
  const read = sections.filter(entry => entry.read).length;
  const attempts = sections.reduce((n, entry) => n + entry.items.filter(item => item.firstAttempt != null).length, 0);
  return read + ' read · ' + attempts + ' practiced';
}

const requestKey = 'socratiq_backup_request_v1';
const reminderKey = 'socratiq_backup_reminder_v1';

function lastRequest() {
  try {
    const request = JSON.parse(localStorage.getItem(requestKey));
    if (Number.isSafeInteger(request?.at) && request.at > 0 && request.at <= Date.now()) return request;
  } catch { /* Request history is optional. */ }
}

function requestLabel(request) {
  if (!request) return 'Private JSON · all saved volumes';
  const date = new Date(request.at).toLocaleDateString(undefined, {dateStyle: 'medium'});
  return 'Last requested ' + date + (request.partial ? ' · partial' : '');
}

function downloadBackup(volume, persistent, tell) {
  try {
    const prefix = location.pathname.split('/' + volume + '/')[0];
    const {blob, skipped} = collect(prefix);
    const warning = skipped.length ? ' Could not include ' + skipped.join(', ') + '.' : '';
    if (!blob) return tell(skipped.length ? 'No readable progress.' + warning : 'No saved progress yet.');
    if (skipped.length && !confirm('Incomplete backup.' + warning + ' Download only the remaining volumes?')) {
      return tell('Download canceled.' + warning);
    }
    const anchor = document.createElement('a');
    if (!('download' in anchor)) return tell('This browser does not support downloads.');
    anchor.href = URL.createObjectURL(blob);
    anchor.download = 'socratiq-progress-' + new Date().toISOString().slice(0, 10) + '.json';
    setTimeout(() => URL.revokeObjectURL(anchor.href), 60000);
    let click;
    anchor.onclick = event => { click = event; };
    anchor.hidden = true;
    document.body.append(anchor);
    try { anchor.click(); } finally { anchor.remove(); }
    if (!click || click.defaultPrevented) return tell('Download blocked. Allow downloads and try again.');
    // The browser never confirms a completed download to a page.
    const request = {at: Date.now(), partial: Boolean(!persistent || skipped.length)};
    try { localStorage.setItem(requestKey, JSON.stringify(request)); } catch { /* Storage may be full. */ }
    tell('Check your downloads for the backup file.' + warning +
      (persistent ? '' : ' Unsaved changes on this page are excluded.'));
    return request;
  } catch { tell('Could not prepare a backup. Check browser storage and saved progress.'); }
}

// Closing My progress leaves the opt-in in place until this document exits.
let automatic;
let automaticMessage = '';
let inlineStatus;
function reportAutomatic(message) {
  automaticMessage = message;
  if (inlineStatus) inlineStatus.textContent = message;
  const notice = document.querySelector('.sq-auto-notice');
  if (!notice) return;
  notice.querySelector('span').textContent = message;
  notice.querySelector('button').hidden = !automatic.active;
  document.querySelector('.sq-auto-start').hidden = automatic.active;
}

export function progressChanged(reward, volume, ledger, unlocked) {
  if (automatic?.active) {
    inlineStatus?.remove();
    inlineStatus = document.createElement('div');
    inlineStatus.className = 'sq-auto-inline';
    reward.append(inlineStatus);
    if (ledger.persistent) automatic.changed();
    else automatic.stop('Automatic backup stopped. Changes on this page are unsaved.');
    return;
  }
  if (!ledger.persistent || !unlocked.some(badge => badge.kind === 'chapter')) return;
  const previous = lastRequest();
  const today = new Date().toDateString();
  if (previous && !previous.partial && new Date(previous.at).toDateString() === today) return;
  try { if (sessionStorage.getItem(reminderKey) === today) return; } catch { /* Optional. */ }
  const reminder = document.createElement('div');
  reminder.className = 'sq-new-award sq-backup-reminder';
  reminder.innerHTML = `
    <div style="flex-basis:200px">Keep a private copy of your progress across volumes.</div>
    <button type="button" class="sq-action">Back up now</button>
    <button type="button" class="sq-view">Not now</button>`;
  const [save, dismiss] = reminder.querySelectorAll('button');
  save.onclick = () => {
    const request = downloadBackup(volume, ledger.persistent, text => { reminder.firstElementChild.textContent = text; });
    if (request) {
      dismiss.textContent = 'Dismiss';
      dismiss.focus({preventScroll: true});
      save.remove();
    }
  };
  dismiss.onclick = () => {
    try { sessionStorage.setItem(reminderKey, today); } catch { /* The reminder can still be closed. */ }
    reward.querySelector('.sq-unlocked button')?.focus({preventScroll: true});
    reminder.remove();
  };
  reward.append(reminder);
}

export function mountBackup(container, volume, persistent = true) {
  const prefix = location.pathname.split('/' + volume + '/')[0];
  const stopAutomatic = () => automatic?.stop();
  container.innerHTML = `
    <div class="sq-dash-note sq-dash-row" style="justify-content:flex-start;gap:4px 12px">
      <button class="sq-dash-btn" type="button">Download backup</button>
      <button class="sq-dash-btn" type="button" style="padding-inline:0;border:0;text-decoration:underline;text-underline-offset:3px">Restore backup</button>
      <span></span>
    </div>
    <div role="status" style="font-size:14px"></div>
    <details class="sq-dash-more sq-backup">
      <summary>Back up or restore progress</summary>
      <p>Clearing site data erases progress. Save this private file outside the browser before clearing data or switching devices.</p>
      <p>Includes reading marks, practice results, dates and bookmarks for all saved volumes. XP and badges are recalculated. Reading plans, report profiles, friends, settings and Study tools records are excluded.</p>
      <label style="display:block;margin:12px 0 6px">Choose backup
        <input type="file" accept=".json,application/json" style="display:block;max-width:100%;margin-top:6px;font:inherit">
      </label>
      <div class="sq-restore"></div>
    </details>`;
  const tools = container.querySelector('details');
  const [download, restore] = container.querySelectorAll('button');
  const history = container.querySelector('span');
  const file = tools.querySelector('input');
  const status = container.querySelector('[role=status]');
  const preview = tools.querySelector('.sq-restore');
  const tell = text => { status.textContent = text; };
  tools.ontoggle = () => {
    if (tools.open) preview.before(status);
    else tools.before(status);
  };
  history.textContent = requestLabel(lastRequest());
  let records;
  try {
    [records] = snapshot(volume);
  } catch {
    download.disabled = restore.disabled = file.disabled = true;
    history.textContent = '';
    tell('Browser storage is unavailable. Backup and restore require saved records.');
    stopAutomatic();
    return stopAutomatic;
  }
  restore.onclick = () => {
    tools.open = true;
    file.click();
  };
  if (!persistent) {
    stopAutomatic();
    tell('Unsaved changes on this page are excluded from backups.');
  }
  download.onclick = () => {
    const request = downloadBackup(volume, persistent, tell);
    if (request) {
      history.textContent = requestLabel(request);
      document.querySelector('.sq-backup-reminder')?.remove();
    }
    status.scrollIntoView({block: 'nearest'});
  };

  if (persistent && records && records !== '[]' && document.querySelector('.sq-end') &&
      window.isSecureContext && window.top === window && typeof window.showDirectoryPicker === 'function' &&
      typeof crypto.randomUUID === 'function') {
    automatic ??= automaticBackup(() => withProgressLock(() => collect(prefix)), reportAutomatic);
    tools.insertAdjacentHTML('beforebegin', `
      <div class="sq-dash-note sq-dash-row sq-auto-notice" style="margin:0">
        <span aria-live="polite"></span>
        <button class="sq-dash-btn" type="button">Stop automatic backup</button>
      </div>`);
    tools.insertAdjacentHTML('beforeend', `
      <div class="sq-auto-start" style="margin-top:14px;border-top:1px solid var(--line);padding-top:12px">
        <strong>Automatic backup for this page</strong>
        <p style="font:inherit;margin:4px 0 10px;color:var(--muted)">Allow read and write access to a private folder. This page creates one new file for all saved volumes and updates it after reading marks and practice. Wait for the save before leaving. Leaving or reloading stops updates.</p>
        <button class="sq-dash-btn" type="button">Choose private folder</button>
      </div>`);
    const notice = container.querySelector('.sq-auto-notice');
    const stop = notice.querySelector('button');
    stop.onclick = () => {
      stopAutomatic();
      tools.querySelector('summary').focus({preventScroll: true});
    };
    tools.querySelector('.sq-auto-start button').onclick = async () => {
      await automatic.start();
      if (automatic.active) {
        document.querySelector('.sq-backup-reminder')?.remove();
        stop.focus({preventScroll: true});
      }
      container.scrollIntoView({block: 'start'});
    };
    reportAutomatic(automaticMessage);
  }

  let request = 0;
  file.onchange = async () => {
    const current = ++request;
    preview.replaceChildren();
    const chosen = file.files[0];
    if (!chosen) return tell('');
    file.scrollIntoView({block: 'start'});
    if (chosen.size > MAX_BYTES) {
      file.value = '';
      return tell('Backup exceeds the 8 MiB limit.');
    }
    tell('Reading backup…');
    try {
      const raw = await chosen.text();
      if (current !== request) return;
      const data = validate(JSON.parse(raw), prefix);
      const choices = data.volumes.map(book => {
        const label = document.createElement('label');
        label.style.cssText = 'display:block;padding:8px 0;cursor:pointer';
        const checkbox = document.createElement('input');
        checkbox.type = 'checkbox';
        checkbox.checked = true;
        const before = snapshot(book.key);
        label.append(checkbox, ' Volume ' + book.key.slice(3) + ' · Backup · ' + counts(book.sections));
        if (before.some(Boolean)) {
          const now = document.createElement('span');
          now.style.cssText = 'display:block;margin-inline-start:20px';
          try {
            now.textContent = 'Current · ' + counts(JSON.parse(before[0] ?? '[]'));
          } catch {
            now.textContent = 'Current counts unavailable';
          }
          label.append(now);
        }
        preview.append(label);
        return {book, checkbox, before};
      });
      tell('Backup from ' + new Date(data.savedAt).toLocaleString() + '. Select volumes to replace.');
      const button = document.createElement('button');
      button.type = 'button';
      button.className = 'sq-dash-btn';
      button.textContent = 'Restore selected volumes';
      button.onclick = async () => {
        const selected = choices.filter(choice => choice.checkbox.checked);
        if (!selected.length) return tell('Select at least one volume.');
        const names = selected.map(choice => choice.book.key.slice(3)).join(', ');
        if (!confirm('Replace saved progress and bookmarks in the selected volumes (' + names +
          ')? This overwrites newer work and reloads this page. Download a backup first if you need to keep current progress.')) return;
        try {
          button.disabled = true;
          stopAutomatic();
          const error = await withProgressLock(() => current === request ? replace(selected) : 'Backup selection changed.');
          button.disabled = false;
          if (error) return tell(error);
          button.disabled = true;
          location.reload();
        } catch { button.disabled = false; tell('Could not access browser storage.'); }
      };
      preview.append(button);
    } catch {
      if (current !== request) return;
      file.value = '';
      preview.replaceChildren();
      tell('Cannot read this file. Choose a supported SocratiQ progress backup and check browser storage.');
    }
  };
  return stopAutomatic;
}
