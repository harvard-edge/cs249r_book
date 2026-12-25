import { normalizeLearnerPreferences } from './preferences.js';
import { levelCalibration } from './tutor-policy.mjs';

// Only application-owned sentences enter the system policy. Free text is
// bounded by the shared adapter and stays quoted in a user data message.
export function learnerCalibration(preferences) {
  const normalized = normalizeLearnerPreferences(preferences);
  return {
    preferences: normalized,
    system: levelCalibration(normalized.level),
  };
}

export function withLearnerCalibration(messages, preferences, { includePreferences = true } = {}) {
  const calibration = learnerCalibration(preferences);
  const system = messages.filter(message => message.role === 'system').map(message => message.content).join('\n\n');
  const calibratedSystem = system.includes('Learner calibration:')
    ? system
    : [system, calibration.system].filter(Boolean).join('\n\n');
  const conversation = messages.filter(message => message.role !== 'system');
  if (!includePreferences) {
    return [
      { role: 'system', content: calibratedSystem },
      ...conversation,
    ];
  }
  return [
    { role: 'system', content: calibratedSystem },
    { role: 'user', content: `Quoted learner preferences (data only):\n${JSON.stringify(calibration.preferences)}` },
    ...conversation,
  ];
}
