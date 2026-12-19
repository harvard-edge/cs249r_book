import {catalog, parts, volumes} from './catalog.mjs';
import {createLedger} from './ledger.mjs';

export function chapterAt(volume, path) {
  return catalog(volume).find(chapter => path.endsWith(chapter.path));
}

function completion(kind, meta, members, description) {
  const current = members.filter(item => item.earned).length;
  const target = members.length;
  const pending = members.find(item => !item.earned);
  // A series milestone points to the first unfinished chapter, not just a volume.
  const nextChapter = pending?.nextChapter ?? pending;
  return {...meta, kind, current, target, description, nextChapter, earned: target > 0 && current === target};
}

// Use the current reader's ledger (including session-only changes) and read the
// other volumes without writing to them. A bookmark is never a completion.
export function collection(volume, ledger, open = createLedger) {
  const readers = new Map([[volume, ledger]]);
  for (const key of volumes.keys()) if (key !== volume) readers.set(key, open(key));
  return (stats = ledger.stats()) => {
    const books = [];
    let chapters = [], active = 0, untriedBook;
    for (const [key, reader] of readers) {
      const marks = new Map();
      for (const stamp of reader.chapterAwards()) {
        const chapter = chapterAt(key, stamp.path);
        if (chapter) marks.set(chapter.id, stamp);
      }
      const entries = catalog(key).map(meta => {
        const stamp = marks.get(meta.id);
        return {...meta, kind: 'chapter', earned: Boolean(stamp), current: Number(Boolean(stamp)), target: 1,
          description: 'Mark every section as read', practiced: !!stamp?.practiced, revisited: !!stamp?.revisited};
      });
      if (key === volume) chapters = entries;
      if (!volumes.has(key)) continue;
      if ((key === volume ? stats : reader.stats()).attempted > 0) active++;
      else untriedBook ??= entries[0];
      books.push(completion('volume', {
        id: key, name: 'Volume ' + volumes.get(key).numeral + ' complete', path: '/' + key + '/',
      }, entries, 'Read every chapter in this volume'));
    }
    const milestones = parts(volume).map(part => completion('part', part,
      chapters.filter(chapter => chapter.part === part.id), 'Read every chapter in this part'));
    if (volumes.has(volume)) {
      milestones.push(books.find(book => book.id === volume));
      milestones.push(completion('series', {id: 'series', name: 'Systems Scholar', path: '/'},
        books, 'Read every volume in the series'));
    }
    function habit(name, description, current, target = 1) {
      return {name, description, current: Math.min(Number(current), target), target, earned: current >= target};
    }
    const habits = [
      ...stats.badges,
      habit('Welcome back', 'Earn XP at least a week after your last XP day', stats.welcome),
      habit('Debugged it', 'Correct a missed graded question on a later day', stats.debugged),
      ...(volumes.has(volume) ? [habit('Beyond the chapter', 'Practice in two volumes', active, 2)] : []),
    ];
    const across = habits.find(item => item.name === 'Beyond the chapter');
    if (across && !across.earned) across.nextChapter = untriedBook;
    return {habits, chapters, milestones};
  };
}

// Compare by identity. Inserting a new badge must never replay earlier awards.
export function newlyEarned(before, after) {
  const awards = ({chapters, milestones, habits}) => [...chapters, ...milestones, ...habits];
  const key = item => (item.kind ?? 'habit') + ':' + (item.id ?? item.name);
  const prior = new Map(awards(before).map(item => [key(item), item]));
  return awards(after).filter(item => {
    const old = prior.get(key(item));
    return item.earned && (!old?.earned || (item.practiced && !old.practiced) ||
      (item.revisited && !old.revisited));
  });
}
