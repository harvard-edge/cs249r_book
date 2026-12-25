// Browser book identity only. Service and publishing allowlists are independent.
// Match the identifiers supported by the portable progress format.
/** Normalize a volume identifier (`"vol1"`..`"vol999"`), returning `""` for invalid inputs. */
export function normalizeVolume(value) {
  const id = typeof value === 'string' ? value.trim().toLowerCase() : '';
  return /^vol[1-9]\d{0,2}$/.test(id) ? id : '';
}

function volumePath(pathname) {
  // Ignore book-like text in query strings, fragments and chapter names.
  return pathname?.split(/[?#]/, 1)[0].match(/(?:^|\/)(vol[1-9]\d{0,2})(?=\/|$)/i);
}

/**
 * Authoritative book volume ID (`"vol1"`..`"vol4"`, or `""` when unknown) from explicit
 * globals, `data-socratiq-volume` / `script[data-volume]` attributes, or `/volN/` URL path.
 * Use this for storage keys, links, and AI prompt context.
 */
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

/**
 * Cosmetic-only volume fallback for accent colors: checks `bookVolume()` first, then
 * `<meta name="theme-color">`, defaulting to `'vol1'`. Never use for storage keys or AI prompts.
 */
export function themeVolume(doc = globalThis.document, win = globalThis.window) {
  return bookVolume(doc, win) ||
    themes.get(doc?.querySelector?.('meta[name="theme-color"]')?.content?.trim().toLowerCase()) ||
    'vol1';
}

/** Root-relative path to the active volume's SocratiQ user guide (`/.../volN/shared/frontmatter/socratiq/socratiq.html`). */
export function guidePath(doc = globalThis.document, win = globalThis.window) {
  const path = win?.location?.pathname;
  const match = volumePath(path);
  // A root-relative path keeps the link on the current site, including mirrors.
  const prefix = match ? path.slice(0, match.index).replace(/^\/+/, '') : '';
  const root = prefix ? '/' + prefix : '';
  return root + '/' + (bookVolume(doc, win) || 'vol1') + '/shared/frontmatter/socratiq/socratiq.html';
}
