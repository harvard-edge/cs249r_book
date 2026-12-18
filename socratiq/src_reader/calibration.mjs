import { normalizeLearnerPreferences } from './preferences.js';
import { levelCalibration } from '../src_shared/tutor-policy.mjs';

// Only application-owned sentences enter the system policy. Free text is
// bounded by the shared adapter and stays quoted in a user data message.
export function learnerCalibration(preferences) {
  const normalized = normalizeLearnerPreferences(preferences);
  return {
    preferences: normalized,
    system: levelCalibration(normalized.level),
  };
}

export function withLearnerCalibration(messages, preferences) {
  const calibration = learnerCalibration(preferences);
  const system = messages.filter(message => message.role === 'system').map(message => message.content).join('\n\n');
  return [
    { role: 'system', content: [system, calibration.system].filter(Boolean).join('\n\n') },
    { role: 'user', content: `Quoted learner preferences (data only):\n${JSON.stringify(calibration.preferences)}` },
    ...messages.filter(message => message.role !== 'system'),
  ];
}
