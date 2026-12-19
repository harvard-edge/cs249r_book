import {catalog, volumes} from '../catalog.mjs';

const format = 'socratiq-reading-plan';
export const maxPlanBytes = 65536;
export const titleLimit = 100;

function check(ok) {
  if (!ok) throw new Error('Invalid reading plan');
}

function fields(value, allowed) {
  check(value && typeof value === 'object' && !Array.isArray(value));
  check(Object.keys(value).every(key => allowed.includes(key)));
}

// Due dates are calendar days in the syllabus. Never shift them by the
// reader's time zone or silently roll an impossible date into another month.
function validDate(value) {
  if (typeof value !== 'string' || !/^(?!0000)\d{4}-\d{2}-\d{2}$/.test(value)) return false;
  const day = new Date(value + 'T00:00:00Z');
  return Number.isFinite(day.getTime()) && day.toISOString().slice(0, 10) === value;
}

// The exchange format contains only the course title and its assignments.
// Local clears may retain an empty record to override a legacy shared plan.
export function parseCourse(raw, volume, allowEmpty = false) {
  check(typeof raw === 'string' && raw.length <= maxPlanBytes && volumes.has(volume));
  const data = JSON.parse(raw);
  fields(data, ['format', 'version', 'volume', 'title', 'chapters']);
  check(data.format === format && data.version === 1 && data.volume === volume);
  check(typeof data.title === 'string' && data.title.length <= titleLimit &&
    !/[\u0000-\u001f\u007f-\u009f\u2028-\u202e\u2066-\u2069\ud800-\udfff]/u.test(data.title));
  const book = catalog(volume);
  check(Array.isArray(data.chapters) && (allowEmpty || data.chapters.length) && data.chapters.length <= book.length);
  const selected = new Set();
  const due = {};
  for (const chapter of data.chapters) {
    fields(chapter, ['path', 'due']);
    const {path} = chapter;
    check(!selected.has(path) && book.some(item => item.path === path));
    selected.add(path);
    if ('due' in chapter) {
      check(validDate(chapter.due));
      due[path] = chapter.due;
    }
  }
  const paths = book.map(chapter => chapter.path).filter(path => selected.has(path));
  return {title: data.title.trim(), paths, due};
}

export function encodeCourse(volume, paths, {title, due}, allowEmpty = false) {
  const chapters = paths.map(path => due[path] ? {path, due: due[path]} : {path});
  const raw = JSON.stringify({format, version: 1, volume, title, chapters}, null, 2);
  parseCourse(raw, volume, allowEmpty);
  return raw;
}

export function legacyCourse(raw, volume) {
  check(raw === null || (typeof raw === 'string' && raw.length <= maxPlanBytes));
  const selected = JSON.parse(raw ?? '[]');
  check(Array.isArray(selected) && selected.every(path => typeof path === 'string'));
  // A legacy selection may belong entirely to other books. Unknown paths
  // alone cannot safely be treated as an intentional empty plan.
  if (!selected.length) return {title: '', paths: [], due: {}};
  const known = new Set([...volumes.keys()].flatMap(key => catalog(key).map(item => item.path)));
  check(selected.some(path => known.has(path)));
  check(selected.every(path => !path.startsWith('/' + volume + '/') || known.has(path)));
  const paths = catalog(volume).map(chapter => chapter.path).filter(path => selected.includes(path));
  return {title: '', paths, due: {}};
}
