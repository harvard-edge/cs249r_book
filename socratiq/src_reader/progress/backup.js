import {awardMirror, awardsKey, recoverAwards, rebaseSections, unsupportedUpgrades, validChapter, validCorrection, withProgressLock} from './ledger.mjs';

// The file represents activity, never computed XP or badge claims. Replaying
// the ledger after reload applies the same rules as opening a chapter normally.
const FORMAT = 'socratiq-progress';
const VERSION = 1;
const MAX_BYTES = 8 * 1024 * 1024;
const volumeID = /^vol[1-9]\d{0,2}$/;
const sectionID = /^sec-[\w.-]{1,256}$/;
const itemID = /^(recall|q-[a-z0-9]{1,16})$/;
const outcomes = ['reviewed', 'correct', 'missed', 'practice'];
const keys = volume => ['socratiq_ledger_v1:' + volume, 'socratiq_resume_v1:' + volume, awardsKey(volume)];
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
  return Number.isInteger(value) && value >= 0 && value <= Math.floor(Date.now() / 86400000) + 1;
}
function title(text) {
  requireValid(typeof text === 'string' && text.length <= 1024);
}

function validateItem(item) {
  fields(item, ['key', 'result', 'firstAttempt', 'lastMiss', 'recovery', 'inactive', 'recheckAfter', 'corrected']);
  if ('corrected' in item) requireValid(validCorrection(item));
  if ('recheckAfter' in item) requireValid(day(item.recheckAfter) && day(item.firstAttempt));
  if ('inactive' in item) requireValid(item.inactive === true && item.result !== 'reviewed' && item.key !== 'recall');
  requireValid(typeof item.key === 'string' && itemID.test(item.key) && outcomes.includes(item.result));
  requireValid(item.result === 'reviewed' ? item.firstAttempt === null : day(item.firstAttempt));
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

function validateSection(entry, volume, prefix) {
  fields(entry, ['key', 'title', 'read', 'firstRead', 'items', 'chapter']);
  if ('chapter' in entry) requireValid(day(entry.firstRead) && validChapter(entry.chapter));
  requireValid(typeof entry.key === 'string' && typeof entry.read === 'boolean');
  const [path, id, extra] = entry.key.split('#');
  requireValid(extra === undefined && id && sectionID.test(id));
  entry.key = chapterPath(path, volume, prefix) + '#' + id;
  if ('title' in entry) title(entry.title);
  requireValid(day(entry.firstRead) || (!entry.read && entry.firstRead === null));
  eachUnique(entry.items, 256, validateItem);
}

function validateVolume(book, prefix) {
  fields(book, ['key', 'sections', 'resume']);
  requireValid(typeof book.key === 'string' && volumeID.test(book.key));
  eachUnique(book.sections, 5000, entry => validateSection(entry, book.key, prefix));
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
  eachUnique(data.volumes, 100, book => validateVolume(book, prefix));
  requireValid(data.volumes.length);
  return data;
}

function collect(prefix) {
  const volumes = [];
  const skipped = [];
  const names = new Set();
  for (let i = 0; i < localStorage.length; i++) {
    const match = /^socratiq_(?:ledger|resume)_v1:(vol[1-9]\d{0,2})$/.exec(localStorage.key(i));
    if (match) names.add(match[1]);
  }
  for (const key of [...names].sort()) {
    const [ledger, resume, mirror] = snapshot(key);
    try {
      const sections = JSON.parse(ledger ?? '[]');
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
    const after = [JSON.stringify(book.sections), book.resume ? JSON.stringify(book.resume) : null,
      awardMirror(book.sections, book.key)];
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
  const attempts = sections.reduce((n, entry) => n + entry.items.filter(item => item.result !== 'reviewed').length, 0);
  return read + ' read · ' + attempts + ' practiced';
}

export function mountBackup(container, volume, persistent = true) {
  const prefix = location.pathname.split('/' + volume + '/')[0];
  const tools = document.createElement('details');
  tools.className = 'sq-dash-more sq-backup';
  tools.innerHTML = `
    <summary>Back up or restore progress</summary>
    <p>Clearing site data erases progress. Save this private file outside the browser before clearing data or switching devices.</p>
    <p>Includes reading marks, practice results, dates and bookmarks for all saved volumes. XP and badges are recalculated. Friends, settings and Study tools records are excluded.</p>
    <button class="sq-dash-btn" type="button">Download backup</button>
    <label style="display:block;margin:12px 0 6px">Choose backup
      <input type="file" accept=".json,application/json" style="display:block;max-width:100%;margin-top:6px;font:inherit">
    </label>
    <div role="status"></div>
    <div class="sq-restore"></div>`;
  container.append(tools);
  const download = tools.querySelector('button');
  const file = tools.querySelector('input');
  const status = tools.querySelector('[role=status]');
  const preview = tools.querySelector('.sq-restore');
  const tell = text => { status.textContent = text; };
  if (!persistent) {
    // Failed writes (for example, quota exhaustion) can leave earlier
    // progress readable. Offer a download of what is still saved.
    try {
      snapshot(volume);
      tell('Unsaved changes on this page are excluded from backups.');
    } catch {
      download.disabled = file.disabled = true;
      tell('Browser storage is unavailable. Backup and restore require saved records.');
      return;
    }
  }
  download.onclick = () => {
    try {
      const {blob, skipped} = collect(prefix);
      const warning = skipped.length ? ' Could not include ' + skipped.join(', ') + '.' : '';
      if (!blob) return tell(skipped.length ? 'No readable progress.' + warning : 'No saved progress yet.');
      if (skipped.length && !confirm('Incomplete backup.' + warning + ' Download only the remaining volumes?')) {
        return tell('Download canceled.' + warning);
      }
      const anchor = document.createElement('a');
      anchor.href = URL.createObjectURL(blob);
      anchor.download = 'socratiq-progress-' + new Date().toISOString().slice(0, 10) + '.json';
      setTimeout(() => URL.revokeObjectURL(anchor.href), 60000);
      anchor.click();
      tell('Check your downloads for the backup file.' + warning +
        (persistent ? '' : ' Unsaved changes on this page are excluded.'));
    } catch { tell('Could not prepare a backup. Check browser storage and saved progress.'); }
  };

  let request = 0;
  file.onchange = async () => {
    const current = ++request;
    preview.replaceChildren();
    const chosen = file.files[0];
    if (!chosen) return tell('');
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
}
