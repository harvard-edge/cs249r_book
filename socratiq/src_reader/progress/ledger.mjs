import {achievements} from './achievements.mjs';

// Personal, volume-local activity. Save section titles, dates and outcomes, never the
// passage or the learner's answer. XP is a participation signal, not a grade.
const outcomes = new Set(['correct', 'missed', 'practice', 'reviewed']);
const DAY = 86400000;

// Assign consecutive integers to local calendar dates regardless of DST.
function localDay(date) {
  return Date.UTC(date.getFullYear(), date.getMonth(), date.getDate()) / DAY;
}

function validDay(day) {
  return Number.isInteger(day) && day >= 0 && day <= 100000000;
}

function browserStorage() {
  try { return globalThis.localStorage; } catch { return null; }
}

// Keep readable activity available on this page. If anything could not be
// decoded, a later write would discard the original records, so stop saving.
function decode(raw, damaged) {
  const sections = new Map();
  if (raw === null) return sections;
  let entries;
  try { entries = JSON.parse(raw); } catch { damaged(); return sections; }
  if (!Array.isArray(entries)) { damaged(); return sections; }
  for (const entry of entries) {
    if (typeof entry?.key !== 'string' || !Array.isArray(entry.items) || sections.has(entry.key)) {
      damaged();
      continue;
    }
    const firstRead = validDay(entry.firstRead) ? entry.firstRead : null;
    if ((entry.firstRead != null && firstRead === null) || (entry.read && firstRead === null)) damaged();
    const items = new Map();
    for (const item of entry.items) {
      if (typeof item?.key !== 'string' || !outcomes.has(item.result) || items.has(item.key)
          || (item.result !== 'reviewed' && !validDay(item.firstAttempt))) {
        damaged();
        continue;
      }
      items.set(item.key, {key: item.key, result: item.result,
        ...(item.inactive === true ? {inactive: true} : {}),
        firstAttempt: item.result === 'reviewed' ? null : item.firstAttempt,
        lastMiss: item.result === 'missed' && validDay(item.lastMiss) ? item.lastMiss : null,
        recovery: item.result !== 'reviewed' && validDay(item.recovery) && item.recovery > item.firstAttempt
          ? item.recovery : null});
    }
    sections.set(entry.key, {key: entry.key, title: typeof entry.title === 'string' ? entry.title.slice(0, 160) : '', read: firstRead !== null && entry.read === true, firstRead, items});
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
  let everRead = false;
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
    streak = day === previous + 1 ? streak + 1 : 1;
    best = Math.max(best, streak);
    previous = day;
  }
  if (previous < today - 1) streak = 0;

  const badges = achievements({
    everRead, attempted, best, practiceDays: practiceDays.size,
    chapters: chapters.size, recoveryDays: recoveryDays.size,
  });
  return {streak, best, xp, weeklyXP, week, badges, read, attempted};
}

// Reload changed data before each operation so an idle tab does not overwrite
// another tab's progress. Keep working in memory if the browser blocks writes.
export function createLedger(volume, {storage = browserStorage(), now = () => new Date()} = {}) {
  const key = 'socratiq_ledger_v1:' + volume;
  let persistent = Boolean(storage);
  let cached = null;
  let sections = new Map();

  function refresh() {
    if (!persistent) return;
    try {
      const raw = storage.getItem(key);
      if (raw !== cached) {
        sections = decode(raw, () => { persistent = false; });
        cached = raw;
      }
    } catch { persistent = false; }
  }
  refresh();

  function update(sectionKey, change) {
    refresh();
    const section = sections.get(sectionKey) ??
      {key: sectionKey, read: false, firstRead: null, items: new Map()};
    if (!change(section)) return;
    sections.set(sectionKey, section);
    if (!persistent) return;
    try {
      cached = JSON.stringify([...sections.values()].map(s => ({...s, items: [...s.items.values()]})));
      storage.setItem(key, cached);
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
    mark(sectionKey, read) {
      update(sectionKey, section => {
        if (typeof read !== 'boolean' || section.read === read) return false;
        section.read = read;
        if (read) section.firstRead ??= localDay(now());
        return true;
      });
    },
    // Wording changes create a new key. Retain historical credit, but only
    // advertise reviews that can still be opened in this edition. Reversible
    // if a previous version returns, and never infer retirement from a visit
    // to another chapter or an older page with no structured questions.
    reconcileQuestions(sectionKey, keys) {
      if (!keys.length) return;
      const active = new Set(keys);
      update(sectionKey, section => {
        let changed = false;
        for (const item of section.items.values()) {
          if (item.result !== 'missed' || item.key === 'recall') continue;
          const inactive = !active.has(item.key);
          if (inactive === Boolean(item.inactive)) continue;
          if (inactive) item.inactive = true;
          else delete item.inactive;
          changed = true;
        }
        return changed;
      });
    },
    pending() {
      refresh();
      return [...sections.values()].filter(s => [...s.items.values()].some(item => item.result === 'missed' && !item.inactive))
        .map(s => ({key: s.key, title: s.title, recall: s.items.get('recall')?.result === 'missed'}));
    },
    answer(sectionKey, itemKey, result, title = '') {
      if (!outcomes.has(result)) return;
      update(sectionKey, section => {
        if (title) section.title = title.slice(0, 160);
        const previous = section.items.get(itemKey);
        // Looking at the answer later cannot erase a past attempt.
        if (previous && result === 'reviewed') return false;
        const today = localDay(now());
        const lastMiss = result === 'missed' ? today : null;
        if (previous?.result === result && previous.lastMiss === lastMiss) return false;
        const firstAttempt = result === 'reviewed' ? null : previous?.firstAttempt ?? today;
        // A new miss restarts the wait. Older ledgers lack the miss date,
        // so do not infer it from a question's initial attempt.
        let recovery = previous?.recovery ?? null;
        if ((result === 'correct' || result === 'practice') && previous?.result === 'missed'
            && previous.lastMiss !== null && today > previous.lastMiss && today > firstAttempt) {
          recovery ??= today;
        }
        section.items.set(itemKey, {key: itemKey, result, firstAttempt, lastMiss, recovery});
        return true;
      });
    },
    stats() {
      refresh();
      return summarize(sections, localDay(now()));
    },
    reset() {
      sections.clear();
      cached = null;
      try { storage.removeItem(key); persistent = true; } catch { persistent = false; }
      return persistent;
    },
  };
}
