// Keep v1 keys stable for older readers and imported backups. Only ledger
// and resume records identify volumes to export. Mirrors alone are optional.
const prefix = {
  ledger: 'socratiq_ledger_v1:',
  resume: 'socratiq_resume_v1:',
  awards: 'socratiq_awards_v1:',
  completions: 'socratiq_completions_v1:',
};
export const ledgerKey = volume => prefix.ledger + volume;
export const resumeKey = volume => prefix.resume + volume;
export const awardsKey = volume => prefix.awards + volume;
export const completionsKey = volume => prefix.completions + volume;

export const isLedgerKey = key => key?.startsWith(prefix.ledger);
export const isResumeKey = key => key?.startsWith(prefix.resume);

export function backupVolume(key) {
  if (isLedgerKey(key)) return key.slice(prefix.ledger.length);
  if (isResumeKey(key)) return key.slice(prefix.resume.length);
}

// A null key is the browser's storage.clear() event for the entire origin.
export function activityChanged(key, volume) {
  return key === null || key === ledgerKey(volume) || key === awardsKey(volume);
}

export function otherActivityChanged(key) {
  return [prefix.ledger, prefix.awards].some(start =>
    key?.startsWith(start) && /^vol\d+$/.test(key.slice(start.length)));
}
