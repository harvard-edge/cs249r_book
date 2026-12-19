// Callers decide which figure controls and labels are public. Keep traversal
// and privacy exclusions at the UI boundary, and share only the formatting.
export function figureParameter(label, control) {
  const name = label.replace(/[:\s]+$/, '').replace(/\s+/g, ' ').trim();
  const selected = control.tagName === 'SELECT' && control.selectedOptions?.[0]?.textContent;
  const value = String(selected || control.value || '').replace(/\s+/g, ' ').trim();
  return name && value ? name + ' = ' + value : '';
}
