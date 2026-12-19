// Both workspaces group activity by the learner's local calendar. Use UTC
// arithmetic on date labels so a daylight-saving transition is still one day.
export const DAY_MS = 86400000;

export function localMidnightUTC(date) {
  return Date.UTC(date.getFullYear(), date.getMonth(), date.getDate());
}

// Reject normalized dates such as February 30. A syllabus deadline is a
// calendar label, never an instant that moves with the viewer's time zone.
export function isCalendarDate(value) {
  if (typeof value !== 'string' || !/^(?!0000)\d{4}-\d{2}-\d{2}$/.test(value)) return false;
  const day = new Date(value + 'T00:00:00Z');
  return Number.isFinite(day.getTime()) && day.toISOString().slice(0, 10) === value;
}
