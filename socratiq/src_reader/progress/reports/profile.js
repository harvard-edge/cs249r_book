import {normalizeVolume} from '../../../src_shared/volume.mjs';
import {withProgressLock} from '../ledger.mjs';

// Independent of reading records, bookmarks and tutor preferences. Only
// the report dialog reads these keys. Older reports shared one profile.
const sharedKey = 'socratiq_report_profile_v1';
const fields = {name: ['Name', 100], course: ['Course', 100], studentId: ['Student ID', 64]};
const unavailable = 'Browser storage unavailable. You can still edit this report.';

function details(input) {
  return Object.fromEntries(Object.entries(fields).map(([id, [, limit]]) => {
    const value = typeof input?.[id] === 'string' ? input[id] : '';
    return [id, value.replace(/[\u0000-\u001f\u007f-\u009f\u2028-\u202e\u2066-\u2069]/g, '')
      .trim().slice(0, limit).replace(/[\ud800-\udbff]$/, '')];
  }));
}

function parse(raw) {
  if (raw.length > 4096) throw new Error();
  const parsed = JSON.parse(raw);
  if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) throw new Error();
  return details(parsed);
}

export function profileDraft(storage, volume) {
  const id = normalizeVolume(volume);
  if (!id) storage = undefined;
  const key = 'socratiq_report_profile_v2:' + id;
  let shared = null;
  function refreshShared() {
    try { shared = storage.getItem(sharedKey); }
    catch { shared = null; }
  }

  let revision, edited = false, conflict = false, message = '';
  let draft = details();

  function refresh(reload = false) {
    let raw;
    try { raw = storage.getItem(key); }
    catch {
      message = unavailable;
      return 'blocked';
    }
    if (!reload && raw === revision) return 'unchanged';
    if (!reload && edited) {
      conflict = true;
      message = 'Profile changed in another tab. This report keeps your edits. Reload profile to discard them before saving or clearing.';
      return 'conflict';
    }
    revision = raw;
    edited = conflict = false;
    draft = details();
    message = reload ? '' : 'Profile updated in another tab.';
    if (raw !== null) {
      try {
        draft = parse(raw);
      } catch { message = 'Could not read the saved profile. Edit these fields for this report or clear the profile.'; }
    }
    return 'updated';
  }

  function commit(clear) {
    // A storage event may still be queued. Compare inside the progress
    // lock before either replacing or removing another tab's profile.
    if (conflict) return;
    const state = refresh();
    if (state === 'conflict' || state === 'updated') return;
    const next = clear ? null : JSON.stringify(draft);
    try {
      if (state === 'blocked') throw new Error();
      if (clear) storage.removeItem(key);
      else storage.setItem(key, next);
      revision = next;
      edited = false;
      message = clear ? 'Profile cleared from this browser.' : 'Profile saved in this browser.';
    } catch {
      message = clear ? 'Fields cleared for this report. Could not clear the saved profile.'
        : 'Could not save the profile. You can still use these details for this report.';
    }
    if (clear) draft = details();
  }

  // Never populate a report from the old key on open, save or reload.
  function useShared(remove) {
    if (conflict || shared === null) return;
    try {
      const current = storage.getItem(sharedKey);
      if (current !== shared) {
        shared = current;
        message = 'The shared profile changed in another tab. Review your options again.';
        return;
      }
      if (remove) {
        storage.removeItem(sharedKey);
        shared = null;
        message = 'Shared profile removed. This report and saved volume profiles are unchanged.';
      } else {
        draft = parse(shared);
        edited = true;
        message = 'Shared details loaded for this report. Save profile to reuse them in this volume.';
      }
    } catch {
      message = remove ? 'Could not remove the shared profile.' : 'Could not read the shared profile.';
    }
  }

  refresh(true);
  refreshShared();
  return {
    key,
    get hasShared() { return shared !== null; },
    refreshShared,
    loadShared: () => useShared(false),
    removeShared: () => useShared(true),
    read: () => ({...draft}),
    get message() { return message; },
    get conflict() { return conflict; },
    edit(values) {
      draft = details(values);
      edited = true;
      if (!conflict) message = revision === undefined ? unavailable : 'Changes apply to this report unless you save them.';
    },
    refresh,
    save: () => commit(false),
    clear: () => commit(true),
  };
}

export function mountProfile(host, onChange = () => {}, volume) {
  let storage;
  try { storage = window.localStorage; } catch { /* Editing still works. */ }
  const profile = profileDraft(storage, volume);
  host.innerHTML = `
    <style>
      .sq-panel .sq-report-profile {min-width:0;padding:0;margin:12px 0;border:0;color:var(--ink);font:14px/1.45 system-ui,sans-serif}
      .sq-panel .sq-report-profile legend {float:none;width:auto;margin:0;padding:0;font:inherit;font-weight:650}
      .sq-panel .sq-report-profile p {font:inherit;font-size:13px;margin:4px 0 8px;color:var(--muted)}
      .sq-panel .sq-report-profile .sq-profile-fields {display:grid;gap:10px;grid-template-columns:repeat(auto-fit,minmax(min(125px,100%),1fr))}
      .sq-panel .sq-report-profile label {font-weight:600;min-width:0}
      .sq-panel .sq-report-profile input {display:block;box-sizing:border-box;width:100%;min-width:0;margin-top:4px;padding:8px;
        font:normal 16px/1.4 system-ui,sans-serif;color:var(--ink);background:white;border:1px solid #798899;border-radius:8px}
      .sq-panel .sq-report-profile .sq-profile-actions {display:flex;flex-wrap:wrap;gap:8px;margin-top:10px}
      .sq-panel .sq-report-profile [role=status]:not(:empty) {font-size:13px;margin-top:8px}
    </style>
    <fieldset class="sq-report-profile" data-sq-ui data-socratiq-ignore>
      <legend>Report profile (optional)</legend>
      <p>These details appear in your report. Save them in this browser for future reports opened from this volume. On a shared device, leave them unsaved. Progress backups exclude your profile.</p>
      <div class="sq-profile-fields"></div>
      <div class="sq-profile-actions">
        <button class="sq-dash-btn" type="button">Save profile</button>
        <button class="sq-dash-btn" type="button">Clear profile</button>
        <button class="sq-dash-btn" type="button" hidden>Reload profile</button>
      </div>
      <div class="sq-shared-profile" hidden>
        <p>An older profile was shared across volumes. Loading it replaces the fields above for this report. Removing it deletes only the shared copy.</p>
        <div class="sq-profile-actions">
          <button class="sq-dash-btn" type="button">Load shared details</button>
          <button class="sq-dash-btn" type="button">Remove shared profile</button>
        </div>
      </div>
      <div role="status"></div>
    </fieldset>`;
  const group = host.querySelector('fieldset');
  const status = group.querySelector('[role=status]');
  const legacy = group.querySelector('.sq-shared-profile');
  const [save, clear, reload, loadShared, removeShared] = group.querySelectorAll('button');
  const inputs = {};
  for (const [id, [title, limit]] of Object.entries(fields)) {
    const label = document.createElement('label');
    const input = inputs[id] = document.createElement('input');
    input.type = 'text';
    input.autocomplete = 'off';
    input.autocapitalize = 'off';
    input.setAttribute('autocorrect', 'off');
    input.spellcheck = false;
    input.dir = 'auto';
    input.maxLength = limit;
    label.append(title, input);
    group.querySelector('.sq-profile-fields').append(label);
  }

  function render(replace) {
    if (replace) {
      const values = profile.read();
      for (const [id, input] of Object.entries(inputs)) input.value = values[id];
    }
    if (status.textContent !== profile.message) status.textContent = profile.message;
    legacy.hidden = !profile.hasShared;
    save.disabled = clear.disabled = loadShared.disabled = removeShared.disabled = profile.conflict;
    reload.hidden = !profile.conflict;
  }
  render(true);
  let generation = 0;
  group.oninput = () => {
    generation++;
    profile.edit(Object.fromEntries(Object.entries(inputs).map(([id, input]) => [id, input.value])));
    render(false);
    onChange();
  };
  function refresh(force = false) {
    const changed = profile.refresh(force) === 'updated';
    render(changed);
    if (changed) {
      generation++;
      onChange();
    }
  }
  reload.onclick = () => {
    refresh(true);
    inputs.name.focus();
  };

  const dialog = host.closest('dialog');
  const onStorage = event => {
    if (event.key === null || event.key === sharedKey) {
      generation++;
      profile.refreshShared();
      render(false);
    }
    if (event.key === null || event.key === profile.key) refresh();
  };
  if (dialog) {
    window.addEventListener('storage', onStorage);
    dialog.addEventListener('close', () => window.removeEventListener('storage', onStorage), {once: true});
  }
  function commit(action) {
    // A queued click belongs only to the fields shown when it was made.
    const submitted = generation;
    return withProgressLock(() => {
      if (!group.isConnected || (dialog && !dialog.open) || submitted !== generation) return;
      generation++;
      action();
      render(!profile.conflict);
      onChange();
    });
  }
  loadShared.onclick = () => commit(profile.loadShared);
  removeShared.onclick = () => commit(profile.removeShared);
  save.onclick = () => commit(profile.save);
  clear.onclick = () => commit(profile.clear);
  return {read: profile.read, refresh: () => refresh()};
}
