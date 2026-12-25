import {DAY_MS as DAY, isCalendarDate, localMidnightUTC} from '../../src_shared/calendar.mjs';
import {ledgerKey, awardsKey, completionsKey} from './storage-keys.mjs';
import {achievements} from './achievements.mjs';

// Personal, volume-local activity. Save section titles, dates and outcomes, never the
// passage or the learner's answer. XP is a participation signal, not a grade.
// In a merge, a reminder wins over a self-assessment. Only ungraded
// prompts can be deferred, so a graded result always takes precedence.
export const outcomes = Object.freeze(['reviewed', 'practice', 'deferred', 'correct', 'missed']);
export const needsReview = result => result === 'missed' || result === 'deferred';

// Older tabs reject unfamiliar outcomes and stop saving the entire volume.
// Let them see the underlying activity. If they rewrite the record they may
// drop the reminder, but the original practice credit stays unchanged.
export function serializeLedger(rows) {
  return JSON.stringify(rows.map(row => ({...row, items: row.items.map(item =>
    item.result === 'deferred'
      ? {...item, result: item.firstAttempt === null ? 'reviewed' : 'practice', reviewLater: true}
      : item)})));
}

export function parseLedger(raw) {
  const rows = JSON.parse(raw);
  if (Array.isArray(rows)) for (const row of rows) {
    if (!Array.isArray(row?.items)) continue;
    for (const item of row.items) {
      if (item?.reviewLater !== true) {
        // An older tab can turn a reminder that was set aside into a plain review.
        if (item?.result === 'reviewed') delete item.inactive;
        continue;
      }
      if (item.result === 'reviewed' && item.firstAttempt === null ||
          item.result === 'practice' && validDay(item.firstAttempt)) {
        item.result = 'deferred';
        delete item.reviewLater;
      }
    }
  }
  return rows;
}

// Assign consecutive integers to local calendar dates regardless of DST.
function localDay(date) {
  return localMidnightUTC(date) / DAY;
}

function validDay(day) {
  return Number.isInteger(day) && day >= 0 && day <= 100000000;
}

function browserStorage() {
  try { return globalThis.localStorage; } catch { return null; }
}

// One origin-wide lock covers single-volume changes and multi-volume restores.
// Keep callbacks synchronous. Nested ledger operations in a UI action already
// hold the lock. On hosts without Web Locks we retain same-tab functionality.
let writing = false;
export function withProgressLock(change) {
  if (writing) return change();
  function run() {
    writing = true;
    try { return change(); } finally { writing = false; }
  }
  let locks;
  try { locks = globalThis.navigator?.locks; } catch { return run(); }
  if (!locks?.request || !globalThis.window) return run();
  let entered = false;
  return locks.request('socratiq-progress-v1', async () => {
    entered = true;
    const result = run();
    // WebKit can coalesce storage changes within a task. Keep the lock
    // through the writer's next turn so it flushes before a queued reader.
    await new Promise(resolve => setTimeout(resolve, 16));
    return result;
  }).catch(error => {
    // Sandboxed browsers may expose locks but deny access. Never replay
    // a callback that started and threw after changing a record.
    if (entered) throw error;
    return run();
  });
}

function earlier(a, b) {
  return a == null ? b : b == null ? a : Math.min(a, b);
}

// Chapter completion is observed while the full chapter is mounted. Stored
// sections alone cannot tell us how many other sections were never visited.
export function validChapter(value) {
  return value && typeof value === 'object' && !Array.isArray(value) &&
    Object.keys(value).length === 2 && typeof value.practiced === 'boolean' &&
    typeof value.revisited === 'boolean';
}

// Upgrades may be recorded on a different row than the underlying activity.
// Include retired questions because revising a chapter keeps past credit.
export function unsupportedUpgrades(sections) {
  const attempts = new Set(), recoveries = new Set();
  for (const section of sections) {
    const path = section.key.split('#', 1)[0];
    for (const item of section.items.values()) {
      if (item.firstAttempt != null) attempts.add(path);
      if (item.recovery != null) recoveries.add(path);
    }
  }
  return sections.filter(section => {
    const path = section.key.split('#', 1)[0];
    return (section.chapter?.practiced && !attempts.has(path)) ||
      (section.chapter?.revisited && !recoveries.has(path));
  });
}

export function validCorrection(item) {
  return item.corrected === true && /^q-[a-z0-9]{1,16}$/.test(item.key) &&
    (item.result === 'correct' || (item.result === 'missed' && validDay(item.lastMiss))) &&
    validDay(item.recovery) && validDay(item.firstAttempt) && item.recovery > item.firstAttempt;
}

function combineChapter(a, b) {
  return {practiced: a?.practiced || b.practiced, revisited: a?.revisited || b.revisited};
}

function chapterProgress(entries, sections) {
  const structured = entries.some(e => e.items.some(id => id !== 'recall'));
  let count = 0, practiced = true, revisited = false;
  for (const entry of entries) {
    const section = sections.get(entry.key);
    for (const id of entry.items) {
      const item = section?.items.get(id);
      if (item?.recovery != null) revisited = true;
      if (structured && id === 'recall') continue;
      if (item?.firstAttempt == null) practiced = false;
      count++;
    }
  }
  return {practiced: count > 0 && practiced, revisited};
}

// An older open tab rewrites v1 rows without the optional milestone fields.
// Mirror only those fields, never answers or text. Canonical paths let the
// same record survive both preview and published deployments.
function canonical(key, volume) {
  const i = key.indexOf('/' + volume + '/');
  return i < 0 ? key : key.slice(i);
}

// Keep the two v1 chapter flags unchanged. Older readers reject any
// additional property inside the stamp, but can ignore a sibling date.
export function validCompletion(row, lastDay = Math.floor(Date.now() / DAY) + 1) {
  const value = row.completedOn;
  if (!validChapter(row.chapter) || !validDay(row.firstRead) || !isCalendarDate(value)) return false;
  const day = Date.parse(value + 'T00:00:00Z') / DAY;
  return day >= row.firstRead && day <= lastDay;
}

function chapterReads(rows, volume) {
  const sections = new Map();
  for (const row of rows) {
    if (typeof row?.key !== 'string' || !validDay(row.firstRead)) continue;
    const [path, id] = canonical(row.key, volume).split('#');
    if (!sections.has(path)) sections.set(path, []);
    sections.get(path).push([id, row.firstRead]);
  }
  return sections;
}

// A rollback rewrites both v1 records. An old reset can recreate the
// same badge anchor on the same day. Recover a date only when the entire
// chapter's first-read history matches, independent of row order.
export function completionMirror(rows, volume) {
  const dated = rows.filter(row => row.completedOn);
  if (!dated.length) return null;
  const sections = chapterReads(rows, volume);
  return JSON.stringify(dated.map(row => {
    const key = canonical(row.key, volume);
    return {key, completedOn: row.completedOn, reads: sections.get(key.split('#')[0])};
  }));
}

function sameReads(saved, current) {
  if (!Array.isArray(saved) || !current?.length || saved.length !== current.length) return false;
  const remaining = new Map(current);
  return saved.every(pair => Array.isArray(pair) && typeof pair[0] === 'string' &&
    remaining.get(pair[0]) === pair[1] && remaining.delete(pair[0]));
}

export function recoverCompletions(rows, volume, raw) {
  if (!raw) return;
  let dates;
  try { dates = new Map(JSON.parse(raw).map(d => [d.key, d])); } catch { return; }
  const sections = chapterReads(rows, volume);
  for (const row of rows) {
    if (!row?.chapter || row.completedOn !== undefined || typeof row.key !== 'string') continue;
    const key = canonical(row.key, volume);
    const date = dates.get(key);
    if (date && sameReads(date.reads, sections.get(key.split('#')[0])) &&
        validCompletion({...row, completedOn: date.completedOn})) {
      row.completedOn = date.completedOn;
    }
  }
}

export function awardMirror(rows, volume) {
  const stamps = [];
  // An old tab can reset a volume and recreate the first row on the same
  // calendar day. Require evidence for every previously read section.
  const sections = chapterReads(rows, volume);
  for (const {key, chapter, items} of rows) {
    const corrections = items.filter(i => i.corrected).map(({key, firstAttempt, recovery}) =>
      ({key, firstAttempt, recovery}));
    if (chapter || corrections.length) {
      const path = canonical(key, volume);
      const reads = chapter ? sections.get(path.split('#')[0]) : undefined;
      stamps.push({key: path, reads, chapter, corrections});
    }
  }
  return stamps.length ? JSON.stringify(stamps) : null;
}

// Never create activity or override inline fields. Ignore orphaned or damaged
// hints so they cannot disable the primary ledger or leak extra data on export.
export function recoverAwards(rows, volume, raw) {
  if (!raw) return;
  let stamps;
  try { stamps = new Map(JSON.parse(raw).map(s => [s.key, s])); } catch { return; }
  const recovered = new Set();
  const reads = new Map();
  for (const row of rows) {
    if (typeof row?.key === 'string' && validDay(row.firstRead)) reads.set(canonical(row.key, volume), row.firstRead);
  }
  for (const row of rows) {
    if (typeof row?.key !== 'string' || !Array.isArray(row.items)) continue;
    const stamp = stamps.get(canonical(row.key, volume));
    if (!stamp) continue;
    const path = canonical(row.key, volume).split('#')[0];
    if (row.chapter === undefined && validDay(row.firstRead) && validChapter(stamp.chapter) &&
        Array.isArray(stamp.reads) && stamp.reads.length && stamp.reads.every(pair =>
          Array.isArray(pair) && typeof pair[0] === 'string' && validDay(pair[1]) &&
          reads.get(path + '#' + pair[0]) === pair[1])) {
      row.chapter = stamp.chapter;
      recovered.add(row);
    }
    if (!Array.isArray(stamp.corrections)) continue;
    const corrections = new Map(stamp.corrections.map(i => [i?.key, i]));
    for (const item of row.items) {
      const old = corrections.get(item?.key);
      if (old && item && item.corrected === undefined && old.firstAttempt === item.firstAttempt &&
          old.recovery === item.recovery && validCorrection({...item, corrected: true})) item.corrected = true;
    }
  }
  if (recovered.size) {
    const usable = rows.filter(r => typeof r?.key === 'string' && Array.isArray(r.items) && r.items.every(Boolean));
    for (const row of unsupportedUpgrades(usable)) if (recovered.has(row)) delete row.chapter;
  }
}

// Older records used the full deployment path. A mirror and its root book
// share a ledger, so resolve both to the current path before counting or
// exporting. Distinct aliases can be merged. Exact duplicates remain invalid.
export function rebaseSections(rows, volume, prefix) {
  const names = new Set();
  const result = new Map();
  const segment = '/' + volume + '/';
  for (const row of rows) {
    if (typeof row?.key !== 'string' || names.has(row.key)) return rows;
    // Validate the original claims before merging can replace their evidence.
    if (row.chapter !== undefined && (!validDay(row.firstRead) || !validChapter(row.chapter))) return rows;
    if (row.completedOn !== undefined && !validCompletion(row)) return rows;
    if (!Array.isArray(row.items) || row.items.some(i => i?.corrected !== undefined && !validCorrection(i))) return rows;
    names.add(row.key);
    const start = row.key.indexOf(segment);
    const key = start < 0 ? row.key : prefix + row.key.slice(start);
    const previous = result.get(key);
    if (!previous) {
      result.set(key, {...row, key});
      continue;
    }
    if (row.chapter) previous.chapter = combineChapter(previous.chapter, row.chapter);
    if (row.completedOn && (!previous.completedOn || row.completedOn < previous.completedOn)) {
      previous.completedOn = row.completedOn;
    }
    previous.read ||= row.read;
    previous.firstRead = earlier(previous.firstRead, row.firstRead);
    if (!previous.title && row.title) previous.title = row.title;
    const items = new Map(previous.items.map(item => [item?.key, item]));
    if (items.size !== previous.items.length ||
        new Set(row.items.map(item => item?.key)).size !== row.items.length) return rows;
    for (const item of row.items) {
      const old = items.get(item?.key);
      if (!old) items.set(item?.key, item);
      else {
        // Keep unresolved work if histories disagree. A reveal should never
        // override an attempt, and each first attempt or recovery counts once.
        if (!outcomes.includes(old.result) || !outcomes.includes(item.result)) return rows;
        let chosen = outcomes.indexOf(old.result) > outcomes.indexOf(item.result) ? old : item;
        // A correction can coexist with a dated miss. An undated legacy
        // miss cannot support that combination, so retain the correction.
        const correction = old.corrected ? old : item.corrected ? item : null;
        if (correction && chosen.result === 'missed' && chosen.lastMiss == null) chosen = correction;
        items.set(item.key, {...chosen,
          ...(correction ? {corrected: true} : {}),
          firstAttempt: earlier(old.firstAttempt, item.firstAttempt),
          recovery: earlier(old.recovery, item.recovery) ?? null,
          lastMiss: chosen.result === 'missed' && (old.lastMiss != null || item.lastMiss != null)
            ? Math.max(old.lastMiss ?? 0, item.lastMiss ?? 0) : null});
      }
    }
    previous.items = [...items.values()];
  }
  return [...result.values()];
}

// Keep readable activity available on this page. If anything could not be
// decoded, a later write would discard the original records, so stop saving.
function decode(raw, damaged, volume, prefix, mirror, dates) {
  const sections = new Map();
  if (raw === null) return sections;
  let entries;
  try { entries = parseLedger(raw); } catch { damaged(); return sections; }
  if (!Array.isArray(entries)) { damaged(); return sections; }
  entries = rebaseSections(entries, volume, prefix);
  recoverAwards(entries, volume, mirror);
  recoverCompletions(entries, volume, dates);
  for (const entry of entries) {
    if (typeof entry?.key !== 'string' || !Array.isArray(entry.items) || sections.has(entry.key)) {
      damaged();
      continue;
    }
    const firstRead = validDay(entry.firstRead) ? entry.firstRead : null;
    if ((entry.firstRead != null && firstRead === null) || (entry.read && firstRead === null)) damaged();
    const completed = firstRead !== null && validChapter(entry.chapter);
    if (entry.chapter !== undefined && !completed) damaged();
    const dated = entry.completedOn !== undefined && validCompletion(entry);
    if (entry.completedOn !== undefined && !dated) damaged();
    const items = new Map();
    for (const item of entry.items) {
      const untried = item?.result === 'reviewed' || (item?.result === 'deferred' && item.firstAttempt === null);
      if (typeof item?.key !== 'string' || !outcomes.includes(item.result) || items.has(item.key)
          || (!untried && !validDay(item.firstAttempt))) {
        damaged();
        continue;
      }
      const corrected = validCorrection(item);
      if (item.corrected !== undefined && !corrected) damaged();
      items.set(item.key, {key: item.key, result: item.result,
        ...(validDay(item.recheckAfter) ? {recheckAfter: item.recheckAfter} : {}),
        ...(corrected ? {corrected: true} : {}),
        ...(item.inactive === true ? {inactive: true} : {}),
        firstAttempt: untried ? null : item.firstAttempt,
        lastMiss: item.result === 'missed' && validDay(item.lastMiss) ? item.lastMiss : null,
        recovery: !untried && validDay(item.recovery) && item.recovery > item.firstAttempt
          ? item.recovery : null});
    }
    sections.set(entry.key, {key: entry.key,
      title: typeof entry.title === 'string' ? entry.title.slice(0, 160) : '',
      read: firstRead !== null && entry.read === true, firstRead, items,
      ...(completed ? {chapter: entry.chapter} : {}), ...(dated ? {completedOn: entry.completedOn} : {})});
  }
  for (const section of unsupportedUpgrades([...sections.values()])) {
    damaged();
    delete section.chapter;
    delete section.completedOn;
  }
  return sections;
}

function summarize(sections, today) {
  const monday = today - (new Date(today * DAY).getUTCDay() + 6) % 7;
  const week = new Date(monday * DAY).toISOString().slice(0, 10);
  const days = new Set();
  const practiceDays = new Set();
  const recoveryDays = new Set();
  const chapters = new Set();
  let everRead = false, debugged = false, welcome = false;
  let xp = 0, weeklyXP = 0, read = 0, attempted = 0;
  function credit(day, points) {
    if (day === null) return;
    xp += points;
    days.add(day);
    if (day >= monday && day <= today) weeklyXP += points;
  }
  for (const section of sections.values()) {
    if (section.read) read++;
    if (section.firstRead !== null) everRead = true;
    credit(section.firstRead, 10);
    // One page can have several section anchors. Count the page only once.
    const chapter = section.key.split('#', 1)[0];
    for (const item of section.items.values()) {
      if (item.firstAttempt === null) continue;
      attempted++;
      if (item.corrected) debugged = true;
      if (chapter) chapters.add(chapter);
      practiceDays.add(item.firstAttempt);
      credit(item.firstAttempt, 5);
      if (item.recovery !== null) {
        recoveryDays.add(item.recovery);
        practiceDays.add(item.recovery);
      }
      credit(item.recovery, 5);
    }
  }

  let streak = 0, best = 0, previous;
  for (const day of [...days].filter(day => day <= today).sort((a, b) => a - b)) {
    if (previous !== undefined && day - previous >= 7) welcome = true;
    streak = day === previous + 1 ? streak + 1 : 1;
    best = Math.max(best, streak);
    previous = day;
  }
  if (previous < today - 1) streak = 0;

  const badges = achievements({
    everRead, attempted, best, practiceDays: practiceDays.size,
    chapters: chapters.size, recoveryDays: recoveryDays.size,
  });
  return {streak, best, xp, weeklyXP, week, badges, read, attempted, welcome, debugged};
}

// Reload changed data before each operation so an idle tab does not overwrite
// another tab's progress. Keep working in memory if the browser blocks writes.
export function createLedger(volume, {storage = browserStorage(), now = () => new Date()} = {}) {
  const key = ledgerKey(volume);
  // Cross-volume summaries read other volumes while on the active book's page.
  const pathname = globalThis.location?.pathname ?? '';
  const start = pathname.indexOf('/' + volume + '/');
  const prefix = start < 0 ? '' : pathname.slice(0, start);
  let persistent = Boolean(storage);
  const companion = awardsKey(volume);
  const dateKey = completionsKey(volume);
  let cached = null, mirror = null, dates = null;
  let sections = new Map();

  function refresh() {
    if (!persistent) return;
    try {
      const raw = storage.getItem(key);
      const hints = storage.getItem(companion);
      const completions = storage.getItem(dateKey);
      if (raw !== cached || hints !== mirror || completions !== dates) {
        mirror = hints;
        dates = completions;
        sections = decode(raw, () => { persistent = false; }, volume, prefix, mirror, dates);
        cached = raw;
      }
    } catch { persistent = false; }
  }
  refresh();

  function update(sectionKey, change) {
    if (!writing) return withProgressLock(() => update(sectionKey, change));
    refresh();
    const section = sections.get(sectionKey) ??
      {key: sectionKey, read: false, firstRead: null, items: new Map()};
    if (!change(section)) return;
    sections.set(sectionKey, section);
    if (!persistent) return;
    try {
      const rows = [...sections.values()].map(s => ({...s, items: [...s.items.values()]}));
      cached = serializeLedger(rows);
      try { storage.setItem(key, cached); }
      catch (error) {
        // The primary record contains everything in the optional mirrors.
        if ((!mirror && !dates) || error.name !== 'QuotaExceededError') throw error;
        const copies = [[companion, mirror], [dateKey, dates]].filter(([, raw]) => raw);
        try {
          for (const [id] of copies) storage.removeItem(id);
          storage.setItem(key, cached);
        } catch (retry) {
          for (const [id, raw] of copies) storage.setItem(id, raw);
          throw retry;
        }
        mirror = dates = null;
      }
      const next = awardMirror(rows, volume);
      if (next !== mirror) {
        try {
          if (next) storage.setItem(companion, next);
          else storage.removeItem(companion);
          mirror = next;
        } catch { /* The complete record is already saved inline. */ }
      }
      const nextDates = completionMirror(rows, volume);
      if (nextDates !== dates) {
        try {
          if (nextDates) storage.setItem(dateKey, nextDates);
          else storage.removeItem(dateKey);
          dates = nextDates;
        } catch { /* The date is already saved inline. */ }
      }
    } catch { persistent = false; }
  }

  return {
    get persistent() { return persistent; },
    get(sectionKey) {
      refresh();
      const section = sections.get(sectionKey);
      const answers = section ? Object.fromEntries([...section.items].map(([k, item]) => [k, item.result])) : {};
      return {read: section?.read ?? false, answers};
    },
    attempted(sectionKey, itemKey) {
      refresh();
      return sections.get(sectionKey)?.items.get(itemKey)?.firstAttempt != null;
    },
    startedChapters() {
      refresh();
      const started = new Set();
      for (const section of sections.values()) {
        if (section.read || [...section.items.values()].some(item => item.firstAttempt != null)) {
          started.add(section.key.split('#', 1)[0]);
        }
      }
      return [...started];
    },
    // Call after the marks and checks for the page are reconciled. Preserve
    // milestones across later edits, section reordering and manual unmarks.
    recordChapter(entries) {
      if (!entries.length) return;
      const path = entries[0].key.split('#', 1)[0];
      if (!path || !entries.every(e => e.key.startsWith(path + '#'))) return;
      return withProgressLock(() => {
        refresh();
        const stamp = [...sections.values()].find(s => s.chapter && s.key.startsWith(path + '#'));
        if (!stamp && !entries.every(e => sections.get(e.key)?.read)) return;
        const chapter = combineChapter(stamp?.chapter, chapterProgress(entries, sections));
        if (stamp && stamp.chapter.practiced === chapter.practiced && stamp.chapter.revisited === chapter.revisited) return;
        return update(stamp?.key ?? entries[0].key, section => {
          section.chapter = chapter;
          return true;
        });
      });
    },
    chapterAwards() {
      refresh();
      const awards = new Map();
      for (const section of sections.values()) {
        if (!section.chapter) continue;
        const path = section.key.split('#', 1)[0];
        const previous = awards.get(path);
        const combined = combineChapter(previous, section.chapter);
        const date = previous?.completedOn && (!section.completedOn || previous.completedOn < section.completedOn)
          ? previous.completedOn : section.completedOn;
        if (date) combined.completedOn = date;
        awards.set(path, combined);
      }
      return [...awards].map(([path, flags]) => ({path, ...flags}));
    },
    // Reports need counts for each catalog chapter, never the saved headings,
    // individual outcomes or dates. Retired prompts keep their practice credit.
    chapterActivity() {
      refresh();
      const chapters = new Map();
      for (const section of sections.values()) {
        const [path, id, extra] = canonical(section.key, volume).split('#');
        if (extra !== undefined || !/^sec-[\w.-]+$/.test(id)) continue;
        const counts = chapters.get(path) ?? {read: 0, attempted: 0, review: 0};
        if (section.read) counts.read++;
        for (const item of section.items.values()) {
          if (item.firstAttempt != null) counts.attempted++;
          if (!item.inactive && needsReview(item.result)) counts.review++;
        }
        chapters.set(path, counts);
      }
      return chapters;
    },
    habits() {
      const {welcome, debugged} = this.stats();
      return {welcome, debugged};
    },
    mark(sectionKey, read, entries) {
      return update(sectionKey, section => {
        if (typeof read !== 'boolean' || section.read === read) return false;
        section.read = read;
        if (!read) return true;
        const today = localDay(now());
        section.firstRead ??= today;
        // Only a deliberate final mark on a mounted chapter witnesses a
        // completion. Revisiting legacy marks must never invent a date.
        const path = sectionKey.split('#', 1)[0];
        if (entries?.some(e => e.key === sectionKey) && entries.every(e =>
            e.key.startsWith(path + '#') && (e.key === sectionKey || sections.get(e.key)?.read)) &&
            ![...sections.values()].some(s => s.chapter && s.key.startsWith(path + '#'))) {
          section.chapter = chapterProgress(entries, sections);
          if (today >= section.firstRead) section.completedOn = new Date(today * DAY).toISOString().slice(0, 10);
        }
        return true;
      });
    },
    // Wording changes create a new key. Retain historical credit, but only
    // advertise reviews that can still be opened in this edition. Reversible
    // if a previous version returns, and never infer retirement from a visit
    // to another chapter or an older page with no structured questions.
    reconcileQuestions(sectionKey, keys, { allowEmpty = false } = {}) {
      if (!keys.length && !allowEmpty) return;
      const active = new Set(keys);
      return update(sectionKey, section => {
        let changed = false;
        for (const item of section.items.values()) {
          if (item.result === 'reviewed' || item.key === 'recall') continue;
          const inactive = !active.has(item.key);
          if (inactive === Boolean(item.inactive)) continue;
          if (inactive) item.inactive = true;
          else delete item.inactive;
          changed = true;
        }
        return changed;
      });
    },
    // Only the chapter's own page can show that a section is gone. Set its
    // practice aside so no other page links to it. Credit stays, and the
    // practice returns with the section. Questions return above, by key.
    reconcileSections(sectionKeys) {
      if (!sectionKeys.length) return;
      return withProgressLock(() => {
        refresh();
        const current = new Set(sectionKeys.map(key => canonical(key, volume)));
        const path = canonical(sectionKeys[0], volume).split('#', 1)[0];
        for (const {key} of [...sections.values()]) {
          const place = canonical(key, volume);
          if (place.split('#', 1)[0] !== path) continue;
          const gone = !current.has(place);
          update(key, section => {
            let changed = false;
            for (const item of section.items.values()) {
              if (gone && item.result !== 'reviewed' && !item.inactive) item.inactive = changed = true;
              else if (!gone && item.key === 'recall' && item.inactive) changed = delete item.inactive;
            }
            return changed;
          });
        }
      });
    },
    // Offer one voluntary return per section. A miss has its own review link.
    rechecks() {
      refresh();
      const today = localDay(now());
      const tasks = [];
      for (const section of sections.values()) {
        for (const item of section.items.values()) {
          if (item.inactive || item.recovery !== null || !['correct', 'practice'].includes(item.result)) continue;
          if (today <= (item.recheckAfter ?? item.firstAttempt)) continue;
          tasks.push({key: section.key, title: section.title, itemKey: item.key});
          break;
        }
      }
      return tasks;
    },
    pending() {
      refresh();
      return [...sections.values()].filter(s => [...s.items.values()].some(item => needsReview(item.result) && !item.inactive))
        .map(s => ({key: s.key, title: s.title, recall: !s.items.get('recall')?.inactive && needsReview(s.items.get('recall')?.result)}));
    },
    answer(sectionKey, itemKey, result, title = '') {
      if (!outcomes.includes(result)) return;
      return update(sectionKey, section => {
        if (title) section.title = title.slice(0, 160);
        const previous = section.items.get(itemKey);
        // Looking at the answer later cannot erase a past attempt.
        if (previous && result === 'reviewed') return false;
        // The reader has this practice open, whatever another tab found.
        const returned = Boolean(previous?.inactive);
        if (returned) delete previous.inactive;
        // A reminder has no date of its own. Keep any prior practice credit
        // and leave a pending miss (including older recall records) intact.
        if (result === 'deferred') {
          if (needsReview(previous?.result) || previous?.result === 'correct') return returned;
          section.items.set(itemKey, {key: itemKey, firstAttempt: null, lastMiss: null, recovery: null,
            ...previous, result});
          return true;
        }
        const today = localDay(now());
        const lastMiss = result === 'missed' ? today : null;
        const firstAttempt = result === 'reviewed' ? null : previous?.firstAttempt ?? today;
        // A first-try success and an immediate correction deserve the same
        // opportunity to practice later. Keep the existing recovery field
        // so prior bonuses survive upgrades and each question earns it once.
        const success = result === 'correct' || result === 'practice';
        let recovery = previous?.recovery ?? null;
        const after = previous?.result === 'missed' ? previous.lastMiss : previous?.recheckAfter ?? firstAttempt;
        if (success && after !== null && today > after && today > firstAttempt) recovery ??= today;
        if (previous?.result === result && previous.lastMiss === lastMiss && previous.recovery === recovery) return returned;
        const item = {key: itemKey, result, firstAttempt, lastMiss, recovery};
        // Distinguish a later correction from an ordinary successful recheck.
        // Earlier data does not imply that the learner ever missed a question.
        const correction = result === 'correct' && previous?.result === 'missed' &&
          after !== null && today > after && today > firstAttempt;
        if ((previous?.corrected || correction) && validCorrection({...item, corrected: true})) {
          item.corrected = true;
        }
        if (success && !recovery && today > firstAttempt) item.recheckAfter = today;
        section.items.set(itemKey, item);
        return true;
      });
    },
    stats() {
      refresh();
      return summarize(sections, localDay(now()));
    },
    reset() {
      if (!writing) return withProgressLock(() => this.reset());
      sections.clear();
      cached = mirror = dates = null;
      persistent = true;
      for (const id of [dateKey, companion, key]) {
        try { storage.removeItem(id); } catch { persistent = false; }
      }
      return persistent;
    },
  };
}
