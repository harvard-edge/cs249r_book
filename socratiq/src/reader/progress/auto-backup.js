import {isLedgerKey} from './storage-keys.mjs';
// Keep permission scoped to this document. A save picker can truncate an
// existing file before returning it. Use a new name in a chosen folder and
// keep only the handle to that file once the first snapshot starts.
async function createFile(folder) {
  const date = new Date().toISOString().slice(0, 10);
  const name = 'socratiq-progress-' + date + '-' + crypto.randomUUID() + '.json';
  try {
    await folder.getFileHandle(name);
    throw new Error('File exists');
  } catch (error) {
    if (error.name !== 'NotFoundError') throw error;
  }
  return folder.getFileHandle(name, {create: true});
}

// The stream stages changes until close. Stop on an external edit, even
// when the file still has its original name, size and modification time.
async function writeSnapshot(session, blob) {
  const original = session.previous;
  const stream = await session.file.createWritable({mode: 'exclusive'});
  try {
    await stream.write(blob);
    const file = await session.file.getFile();
    if (file.size !== original.size || await file.text() !== await original.text() || session.signal.aborted) {
      throw new Error('File changed or backup stopped');
    }
    await stream.close();
    session.previous = blob;
  } catch (error) {
    try { await stream.abort(); } catch { /* Stream already closed. */ }
    throw error;
  }
}

export function automaticBackup(snapshot, report) {
  let active;

  function stop(message = 'Automatic backup stopped.') {
    if (!active) return;
    clearTimeout(active.timer);
    active.controller.abort();
    active = null;
    report(message);
  }

  // Coalesce bursts of activity. If a change happens while the file is
  // being written, take a fresh snapshot after that write has settled.
  function changed() {
    if (!active) return;
    const session = active;
    session.pending = true;
    clearTimeout(session.timer);
    if (!session.busy) session.timer = setTimeout(() => save(session), 1000);
    report('Automatic backup pending. Wait before leaving this page.');
  }

  async function save(session, folder) {
    session.busy = true;
    session.pending = false;
    try {
      const {blob, skipped} = await snapshot();
      if (session !== active) return;
      if (!blob || skipped.length) return stop('Automatic backup stopped. Check saved progress in My progress.');
      if (!session.file) session.file = await createFile(folder);
      if (session !== active) return;
      await writeSnapshot(session, blob);
      if (session !== active) return;
      session.busy = false;
      if (session.pending) changed();
      else report('Automatic backup saved at ' + new Date().toLocaleTimeString() + ' · This page only.');
    } catch {
      if (session === active) stop('Automatic backup stopped. Check the file, permissions and free space. Use Download backup in My progress.');
    }
  }

  async function start() {
    if (active) return;
    const controller = new AbortController();
    const {signal} = controller;
    const session = active = {controller, signal, previous: new Blob(), busy: true};
    window.addEventListener('pagehide', () => stop(), {signal});
    window.addEventListener('storage', event => {
      if (!event.key || isLedgerKey(event.key)) {
        stop('Automatic backup stopped because progress changed in another tab.');
      }
    }, {signal});
    try {
      const folder = await window.showDirectoryPicker({mode: 'readwrite'});
      if (active !== session) return;
      report('Preparing automatic backup…');
      await save(session, folder);
    } catch (error) {
      if (session === active) stop(error.name === 'AbortError' ? 'Automatic backup canceled.'
        : 'Cannot access this folder. Use Download backup instead.');
    }
  }

  return {get active() { return Boolean(active); }, start, changed, stop};
}
