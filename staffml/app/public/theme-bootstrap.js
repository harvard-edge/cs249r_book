// Theme bootstrap — runs synchronously before paint to avoid FOUC.
//
// This file MUST be loaded via a render-blocking <script src="..."> tag in
// the document <head> (no async, no defer). It reads the user's persisted
// theme preference and applies it to <html data-theme="..."> before the
// body parses, so CSS variables resolve to the right values on first paint.
//
// Lives in /public so it ships as a same-origin static asset, which lets us
// drop 'unsafe-inline' from the document CSP without losing the theme
// bootstrap. See src/app/layout.tsx for the matching <script> tag.
//
// Cross-site interop:
//   The Quarto-built ecosystem subsites (book, labs, kits, slides, ...)
//   persist the user's choice under the localStorage key
//   `quarto-color-scheme`. We read that key as a secondary source when
//   StaffML has no preference of its own, so a user who toggled dark mode
//   on the book lands here in dark mode on first visit.
//
//   The matching write-back lives in the StaffML theme toggle (see
//   src/components/Providers.tsx / theme hook) — when the user toggles
//   here we mirror the choice into `quarto-color-scheme`, so navigating
//   onward to the book inherits the StaffML choice.
(function () {
  function pick() {
    try {
      var t = localStorage.getItem("staffml_theme");
      if (t === "light" || t === "dark") return t;
      // Fall back to the ecosystem-shared key set by Quarto sites.
      var q = localStorage.getItem("quarto-color-scheme");
      // Quarto's own toggle stores "alternate" (dark) or "default" (light).
      if (q === "dark" || q === "alternate") return "dark";
      if (q === "light" || q === "default") return "light";
    } catch (_) {
      /* localStorage unavailable (privacy mode, sandboxed iframe). */
    }
    // No stored choice: follow the device setting, as every Quarto subsite
    // does (shared/config/site-head.html), so crossing between the book and
    // StaffML never flips the theme.
    return window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches
      ? "dark"
      : "light";
  }
  document.documentElement.dataset.theme = pick();
})();

// Release gate — mirrors shared/config/site-head.html. The live host
// (mlsysbook.ai) shows only released volumes; the dev preview and local builds
// show the whole series. `.mls-unreleased` content stays hidden unless the
// <html> element carries `mls-staging` (see globals.css).
(function () {
  if (!/(^|\.)mlsysbook\.ai$/.test(window.location.hostname)) {
    document.documentElement.classList.add("mls-staging");
  }
})();
