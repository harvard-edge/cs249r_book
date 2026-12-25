/**
 * Content of the strip under the navbar on StaffML.
 *
 * The same one-line context bar as the Quarto sites: which part of the family
 * this is on the left, its sibling sites as plain links on the right.
 * AnnouncementBar.tsx wraps it in the element Quarto emits
 * (#quarto-announcement); the rules are src/app/context-bar.css.
 *
 * GENERATED LINE: the markup in `lines` below is written by
 * shared/scripts/build_context_bar.py from shared/config/context-bar.yml.
 * Change the name, description, or sibling list there and run the script.
 */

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
    `<span class="mls-ctx"><span class="mls-ctx-here"><span class="mls-ctx-group">Prepare</span> <strong>StaffML</strong> <span class="mls-ctx-blurb">ML systems interview practice, with worked problems</span></span><span class="mls-ctx-next" role="navigation" aria-label="Prepare"><a class="mls-ctx-link no-external" href="https://mlsysbook.ai/taxonomy/">Taxonomy</a><a class="mls-ctx-link is-current no-external" aria-current="true" href="https://mlsysbook.ai/staffml/">StaffML</a></span></span>`,
  ],
};
