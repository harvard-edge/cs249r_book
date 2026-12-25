import {legacyCourse, parseCourse} from './course.mjs';

const legacyKey = 'socratiq_reading_plan_v1';
const planKey = volume => 'socratiq_reading_plan_v2:' + volume;

// Leave the shared list from preview build 1.4.0 untouched. Each volume
// independently supersedes its own slice on the first explicit save,
// including a saved empty plan.
export function snapshot(volume) {
  const raw = localStorage.getItem(planKey(volume));
  const legacy = raw === null ? localStorage.getItem(legacyKey) : null;
  return {raw, legacy};
}

// The editor checks its revision under the progress lock before writing.
export function writePlan(volume, raw) {
  localStorage.setItem(planKey(volume), raw);
  return {raw, legacy: null};
}

export function decode({raw, legacy}, volume) {
  return raw === null ? legacyCourse(legacy, volume) : parseCourse(raw, volume, true);
}

export function savedCourse(volume) {
  try { return decode(snapshot(volume), volume); }
  catch { return {paths: [], title: '', due: {}, unavailable: true}; }
}

export function planChanged(key, volume) {
  return key === null || key === planKey(volume) || key === legacyKey;
}
