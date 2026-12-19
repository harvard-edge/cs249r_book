// Derive achievements from activity on every read, including after a restore.
// No badge flags, scores or second history are required in local storage.
// The thresholds are product choices. They describe participation, not grades.
function badge(name, description, value, target) {
  return {name, description, current: Math.min(value, target), target, earned: value >= target};
}

export function achievements({everRead, attempted, best, practiceDays, chapters, recoveryDays}) {
  return [
    badge('First page', 'Mark a section as read', Number(everRead), 1),
    badge('Curious', 'Attempt a self-check question', attempted, 1),
    badge('On a roll', 'Earn XP on three consecutive days', best, 3),
    badge('In practice', 'Attempt ten different questions', attempted, 10),
    badge('Second look', 'Practice a question successfully on a later day', recoveryDays, 1),
    // A flexible alternative for learners whose schedules make daily streaks hard.
    badge('Spaced out', 'Try new questions or practice again successfully on four different days', practiceDays, 4),
    badge('Connections', 'Practice in three different chapters', chapters, 3),
    // Reward spaced rechecks. A single question counts once.
    badge('Comeback', 'Complete a later recheck on three different days', recoveryDays, 3),
    badge('Deep practice', 'Attempt 25 different questions', attempted, 25),
  ];
}
