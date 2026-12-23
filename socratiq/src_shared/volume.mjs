// Browser book identity only. Service and publishing allowlists are independent.
// Match the identifiers supported by the portable progress format.
export function normalizeVolume(value) {
  const id = typeof value === 'string' ? value.trim().toLowerCase() : '';
  return /^vol[1-9]\d{0,2}$/.test(id) ? id : '';
}

function volumePath(pathname) {
  // Ignore book-like text in query strings, fragments and chapter names.
  return pathname?.split(/[?#]/, 1)[0].match(/(?:^|\/)(vol[1-9]\d{0,2})(?=\/|$)/i);
}

export function bookVolume(doc = globalThis.document, win = globalThis.window) {
  return normalizeVolume(win?.SocratiqWidgetVolume) ||
    normalizeVolume(doc?.documentElement?.dataset?.socratiqVolume) ||
    normalizeVolume(doc?.body?.dataset?.socratiqVolume) ||
    normalizeVolume(doc?.querySelector?.('script[data-volume]')?.dataset?.volume) ||
    normalizeVolume(volumePath(win?.location?.pathname)?.[1]);
}

// Old pages without an explicit ID used their theme color for presentation.
// Never use that guess for saved activity, links or AI context.
const themes = new Map([
  ['#1f407a', 'vol2'], ['#581c87', 'vol3'], ['#065f46', 'vol4'],
]);

export function themeVolume(doc = globalThis.document, win = globalThis.window) {
  return bookVolume(doc, win) ||
    themes.get(doc?.querySelector?.('meta[name="theme-color"]')?.content?.trim().toLowerCase()) ||
    'vol1';
}

export function guidePath(doc = globalThis.document, win = globalThis.window) {
  const path = win?.location?.pathname;
  const match = volumePath(path);
  // A root-relative path keeps the link on the current site, including mirrors.
  const prefix = match ? path.slice(0, match.index).replace(/^\/+/, '') : '';
  const root = prefix ? '/' + prefix : '';
  return root + '/' + (bookVolume(doc, win) || 'vol1') + '/shared/frontmatter/socratiq/socratiq.html';
}
