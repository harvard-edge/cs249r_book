/**
 * Content of the strip under the navbar on StaffML.
 *
 * The Quarto sites each write a one-line context bar in their
 * config/announcement.yml: which part of the family this is on the left, its
 * sibling sites as plain links on the right (shared/styles/_context-bar.scss).
 * StaffML is Next.js rather than Quarto, so the same markup lives here and the
 * same rules are restated in src/app/globals.css. AnnouncementBar.tsx wraps it
 * in the element Quarto emits (#quarto-announcement).
 *
 * The sibling list follows the navbar's Prepare menu.
 */

const BASE = "https://mlsysbook.ai";
export interface AnnouncementConfig {
  /** Bootstrap Icons class suffix, e.g. "megaphone" → "bi-megaphone". Omit for no icon. */
  icon?: string;
  /** Whether the × close button is shown and dismissal is persisted. */
  dismissable: boolean;
  /** Bootstrap alert variant suffix — "primary", "info", "warning", ... */
  type: "primary" | "info" | "warning" | "success" | "danger";
  /**
   * Content as HTML-string lines; the renderer joins them with <br> into
   * one <p> (exactly what Quarto's markdown-to-HTML pipeline produces).
   * Use <strong> for bold and <a href="..."> for links — keep it minimal.
   */
  lines: string[];
}

export const ANNOUNCEMENT: AnnouncementConfig = {
  // Navigation, not news: no icon, and it cannot be dismissed.
  dismissable: false,
  type: "primary",
  lines: [
    `<span class="mls-ctx"><span class="mls-ctx-here"><span class="mls-ctx-group">Prepare</span> <strong>StaffML</strong> <span class="mls-ctx-blurb">ML systems interview practice, with worked problems</span></span><span class="mls-ctx-next" role="navigation" aria-label="Prepare"><a class="mls-ctx-pill" href="${BASE}/taxonomy/">Taxonomy</a><a class="mls-ctx-pill is-current" aria-current="true" href="${BASE}/staffml/">StaffML</a></span></span>`,
  ],
};
