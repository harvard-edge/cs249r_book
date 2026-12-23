import katexCss from 'katex/dist/katex.min.css?inline';

export const readerStyles = `
  :host {
    all: initial;
    --reader-bottom-clearance: 0px;
    --reader-visible-height: 100dvh;
    --reader-visible-width: 100vw;
    --reader-right-clearance: 0px;
    color-scheme: light;
    font-family: Inter, ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
  }

  *, *::before, *::after { box-sizing: border-box; }

  .reader-shell {
    --reader-edge: max(16px, env(safe-area-inset-left), env(safe-area-inset-right));
    --reader-accent: #8e1537;
    --reader-accent-strong: #74132f;
    --reader-accent-text: #781632;
    --reader-accent-soft: #fbf1f4;
    --reader-accent-soft-hover: #f3e9ec;
    --reader-accent-border: #dfd2d8;
    --reader-accent-focus: #d88ea4;
    --reader-accent-dark: #E85D75;
    --reader-accent-dark-soft: #382830;
    --reader-accent-dark-border: #60404b;
    position: fixed;
    inset: 0;
    z-index: 10000;
    pointer-events: none;
    color: #272329;
    font-size: 14px;
    line-height: 1.45;
    -webkit-font-smoothing: antialiased;
  }

  .reader-shell[data-volume="vol2"] {
    --reader-accent: #1F407A;
    --reader-accent-strong: #162f59;
    --reader-accent-text: #1F407A;
    --reader-accent-soft: #eef3fa;
    --reader-accent-soft-hover: #dce7f5;
    --reader-accent-border: #c5d6ec;
    --reader-accent-focus: #6B9FD4;
    --reader-accent-dark: #6B9FD4;
    --reader-accent-dark-soft: #1a283d;
    --reader-accent-dark-border: #2f496e;
  }

  .reader-shell[data-volume="vol3"] {
    --reader-accent: #581C87;
    --reader-accent-strong: #431466;
    --reader-accent-text: #581C87;
    --reader-accent-soft: #f5effb;
    --reader-accent-soft-hover: #eadcf8;
    --reader-accent-border: #d8c2ee;
    --reader-accent-focus: #C084FC;
    --reader-accent-dark: #C084FC;
    --reader-accent-dark-soft: #2a1b3d;
    --reader-accent-dark-border: #4e3270;
  }

  .reader-shell[data-volume="vol4"] {
    --reader-accent: #065F46;
    --reader-accent-strong: #044634;
    --reader-accent-text: #065F46;
    --reader-accent-soft: #edf7f4;
    --reader-accent-soft-hover: #d6ede6;
    --reader-accent-border: #b8dfd3;
    --reader-accent-focus: #34D399;
    --reader-accent-dark: #34D399;
    --reader-accent-dark-soft: #122e26;
    --reader-accent-dark-border: #215446;
  }

  .reader-shell[data-theme="dark"] { color: #f5f0f2; color-scheme: dark; }
  .reader-shell [hidden] { display: none !important; }

  button, textarea { font: inherit; }
  button { -webkit-tap-highlight-color: transparent; }

  .reader-launcher,
  .reader-panel,
  .selection-clip,
  .selection-action { pointer-events: auto; }

  .reader-launcher {
    visibility: var(--sq-launcher-visibility, inherit);
    position: fixed;
    right: calc(var(--reader-right-clearance) + var(--reader-edge));
    bottom: calc(var(--reader-bottom-clearance) + max(16px, env(safe-area-inset-bottom)));
    display: inline-flex;
    align-items: center;
    gap: 9px;
    min-height: 44px;
    padding: 0 16px;
    border: 1px solid var(--reader-accent-strong);
    border-radius: 999px;
    background: var(--reader-accent);
    color: #fff;
    box-shadow: 0 5px 18px rgb(0 0 0 / 22%);
    cursor: pointer;
    font-size: 13px;
    font-weight: 650;
    letter-spacing: .01em;
    transition: background-color .16s ease, box-shadow .16s ease, transform .16s ease;
  }

  .reader-launcher[data-over-player]:not(:focus-visible) { opacity: 0; pointer-events: none; }
  .reader-launcher[data-docked] { visibility: hidden; }
  .reader-launcher:hover { background: var(--reader-accent-strong); box-shadow: 0 7px 22px rgb(0 0 0 / 28%); }
  .reader-launcher:active { transform: translateY(1px); }
  .reader-launcher:focus-visible,
  .reader-panel button:focus-visible,
  .reader-panel textarea:focus-visible,
  .selection-clip button:focus-visible,
  .selection-action:focus-visible { outline: 3px solid var(--reader-accent-focus); outline-offset: 3px; }

  .reader-mark {
    display: grid;
    width: 21px;
    height: 21px;
    place-items: center;
    border: 1px solid rgb(255 255 255 / 62%);
    border-radius: 50%;
    font-family: Georgia, serif;
    font-size: 14px;
    font-weight: 700;
    line-height: 1;
  }

  .reader-panel {
    position: fixed;
    right: calc(var(--reader-right-clearance) + var(--reader-edge));
    bottom: calc(var(--reader-bottom-clearance) + max(68px, calc(env(safe-area-inset-bottom) + 64px)));
    display: flex;
    width: min(390px, calc(var(--reader-visible-width) - var(--reader-edge) - var(--reader-edge)));
    max-height: min(695px, calc(var(--reader-visible-height) - 82px));
    flex-direction: column;
    overflow: hidden;
    border: 1px solid #e2d9dc;
    border-radius: 17px;
    background: #fffdfd;
    box-shadow: 0 18px 58px rgb(36 22 28 / 24%), 0 2px 8px rgb(36 22 28 / 9%);
    color: #272329;
  }

  .reader-panel[hidden], .reader-launcher[hidden], .selection-clip[hidden], .selection-action[hidden] { display: none !important; }

  .reader-shell[data-theme="dark"] .reader-panel {
    border-color: #484047;
    background: #211e22;
    color: #f5f0f2;
    box-shadow: 0 18px 58px rgb(0 0 0 / 45%), 0 2px 8px rgb(0 0 0 / 25%);
  }

  .reader-header {
    display: flex;
    align-items: flex-start;
    justify-content: space-between;
    gap: 16px;
    padding: 13px 17px 10px;
    border-bottom: 1px solid #eee7e9;
    background: linear-gradient(110deg, #fff9fa, #fffdfd 65%);
  }

  .reader-shell[data-theme="dark"] .reader-header {
    border-color: #3d373d;
    background: linear-gradient(110deg, #2c252a, #211e22 65%);
  }

  .reader-heading { min-width: 0; }
  .reader-eyebrow {
    margin: 0 0 2px;
    color: var(--reader-accent);
    font-size: 10px;
    font-weight: 750;
    letter-spacing: .12em;
    text-transform: uppercase;
  }
  .reader-shell[data-theme="dark"] .reader-eyebrow { color: var(--reader-accent-dark); }
  .reader-title { margin: 0; font-size: 17px; font-weight: 680; letter-spacing: -.02em; }
  .reader-header-note { margin: 3px 0 0; color: #766e73; font-size: 11px; }
  .reader-shell[data-theme="dark"] .reader-header-note { color: #c0b6bd; }

  .reader-icon-button {
    display: grid;
    width: 38px;
    height: 38px;
    flex: 0 0 auto;
    place-items: center;
    border: 0;
    border-radius: 9px;
    background: transparent;
    color: inherit;
    cursor: pointer;
    font-size: 21px;
    line-height: 1;
  }
  .reader-icon-button:hover { background: var(--reader-accent-soft-hover); }
  .reader-shell[data-theme="dark"] .reader-icon-button:hover { background: #393139; }

  .reader-tools { display: flex; align-items: center; gap: 10px; padding: 3px 17px; border-bottom: 1px solid #eee7e9; }
  .reader-study { min-height: 36px; flex: 0 0 auto; padding: 4px 10px; border: 0; border-radius: 7px; background: transparent; color: var(--reader-accent-text); font-size: 12px; font-weight: 650; cursor: pointer; }
  .reader-study:hover { background: var(--reader-accent-soft-hover); }
  .reader-study:disabled { opacity: .6; cursor: wait; }
  .reader-study-status { font-size: 11px; line-height: 1.4; }
  .reader-shell[data-theme="dark"] .reader-tools { border-color: #3d373d; }
  .reader-shell[data-theme="dark"] .reader-study { color: var(--reader-accent-dark); }
  .reader-shell[data-theme="dark"] .reader-study:hover { background: #393139; }

  .reader-privacy {
    margin: 0;
    padding: 7px 17px;
    border-bottom: 1px solid #f0eaec;
    background: #fbf7f8;
    color: #665b61;
    font-size: 11px;
  }
  .reader-shell[data-theme="dark"] .reader-privacy {
    border-color: #39333a;
    background: #29252a;
    color: #c9bec5;
  }

  .reader-body { min-height: 0; flex: 1 1 auto; overflow: auto; overscroll-behavior: contain; }
  .reader-body:focus-visible { outline: 2px solid var(--reader-accent-focus); outline-offset: -2px; }
  .reader-sessions { display: flex; align-items: center; gap: 8px; padding: 8px 16px; font-size: 12px; }
  .reader-session-select { min-width: 0; flex: 1; height: 44px; min-height: 44px; max-width: 100%; font: inherit; color: inherit; background-color: transparent; border: 1px solid #b9a8b0; border-radius: 8px; padding: 6px 26px 6px 6px; appearance: none; -webkit-appearance: none; background-image: linear-gradient(45deg, transparent 50%, currentColor 50%), linear-gradient(135deg, currentColor 50%, transparent 50%); background-position: calc(100% - 14px) center, calc(100% - 9px) center; background-size: 5px 5px; background-repeat: no-repeat; }
  .reader-picker { position: fixed; right: calc(var(--reader-right-clearance) + var(--reader-edge)); bottom: calc(var(--reader-bottom-clearance) + 12px); width: min(440px, calc(var(--reader-visible-width) - var(--reader-edge) - var(--reader-edge))); padding: 12px; background: #fffdfd; color: #272329; border: 1px solid #b9a8b0; border-radius: 12px; box-shadow: 0 5px 20px #0003; pointer-events: auto; }
  .reader-picker p { margin: 0 0 8px; }
  .reader-picker button, .reader-instruction button { min-height: 36px; padding: 5px 12px; font: inherit; color: var(--reader-accent-text); background: #fffdfd; border: 1px solid #b9a8b0; border-radius: 8px; cursor: pointer; }
  .reader-instruction button { margin-top: 7px; }
  .reader-shell[data-theme="dark"] .reader-picker,
  .reader-shell[data-theme="dark"] .reader-picker button,
  .reader-shell[data-theme="dark"] .reader-instruction button { background: #211e22; color: #f5f0f2; }
  .reader-picker button:focus-visible, .reader-session-select:focus-visible { outline: 3px solid var(--reader-accent-focus); outline-offset: 2px; }
  .reader-source { position: sticky; top: 0; z-index: 1; padding: 13px 16px 12px; border-bottom: 1px solid #eee7e9; background: #fffdfd; }
  .reader-shell[data-theme="dark"] .reader-source { background: #211e22; border-color: #3d373d; }
  .reader-source-head { display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 6px; margin: 0 0 5px; }
  .reader-source-label { margin: 0; color: #6f6469; font-size: 10px; font-weight: 700; letter-spacing: .09em; text-transform: uppercase; }
  .reader-taxonomy-badge { display: inline-flex; align-items: center; padding: 2px 7px; border: 1px solid var(--reader-accent-border); border-radius: 999px; background: var(--reader-accent-soft); color: var(--reader-accent-text); font-size: 10px; font-weight: 650; line-height: 1.2; white-space: nowrap; }
  .reader-shell[data-theme="dark"] .reader-taxonomy-badge { border-color: var(--reader-accent-dark-border); background: var(--reader-accent-dark-soft); color: var(--reader-accent-dark); }
  .reader-source-link { color: var(--reader-accent-text); font-weight: 650; text-decoration: none; }
  .reader-source-link:hover { text-decoration: underline; }
  .reader-shell[data-theme="dark"] .reader-source-link { color: var(--reader-accent-dark); }
  .reader-quote { display: -webkit-box; margin: 7px 0 0; overflow: hidden; color: #60575d; font-size: 12px; line-height: 1.45; -webkit-box-orient: vertical; -webkit-line-clamp: 3; }
  .reader-shell[data-theme="dark"] .reader-quote { color: #c6bbc2; }

  .reader-caution { margin: 7px 0 0; color: #766e73; font-size: 10px; }
  .reader-shell[data-theme="dark"] .reader-caution { color: #c0b6bd; }
  .reader-learning { display: flex; flex-wrap: wrap; gap: 6px; padding: 0 16px 14px; }
  .reader-check-bar { display: flex; flex-wrap: wrap; align-items: center; gap: 6px; padding: 6px 13px; border-top: 1px solid #eee7e9; }
  .reader-check-bar[hidden], .reader-check-bar [hidden] { display: none; }
  .reader-shell[data-theme="dark"] .reader-check-bar { border-color: #3d373d; }
  .reader-check-bar button { font-weight: 600; }
  .reader-check-bar[data-tries-used] [data-learning="reveal"] { border-style: solid; background: var(--reader-accent-soft); }
  .reader-check-progress { flex: 1 1 100%; margin: 0; color: #6f6469; font-size: 11.5px; }
  @media (max-height: 700px), (max-width: 520px) {
    .reader-shell[data-checking] .reader-privacy { display: none; }
  }
  .reader-shell[data-theme="dark"] .reader-check-progress { color: #c0b6bd; }
  .reader-learning button, .reader-check-bar button, .reader-copy {
    min-height: 36px; padding: 6px 9px; border: 1px solid var(--reader-accent-border); border-radius: 8px;
    background: transparent; color: var(--reader-accent-text); cursor: pointer; font-size: 11px; line-height: 1.3;
  }
  .reader-learning button:hover, .reader-check-bar button:hover, .reader-copy:hover { background: var(--reader-accent-soft); }
  .reader-learning .reader-reset { color: #665b61; }
  .reader-learning button:disabled, .reader-check-bar button:disabled { opacity: .5; cursor: default; }
  .reader-copy { margin-top: 7px; min-height: 32px; }
  .reader-cutoff { margin: 8px 0 0; color: #6f6469; font-size: 11px; font-style: italic; }
  .reader-shell[data-theme="dark"] .reader-cutoff { color: #c0b6bd; }
  .reader-backup-note { margin: 8px 0 0; color: #6f6469; font-size: 11px; }
  .reader-shell[data-theme="dark"] .reader-backup-note { color: #c0b6bd; }
  .reader-check-bar [data-learning="reveal"], .reader-check-bar [data-learning="reflect"] { border-style: dashed; }
  .reader-shell[data-theme="dark"] .reader-learning button, .reader-shell[data-theme="dark"] .reader-check-bar button,
  .reader-shell[data-theme="dark"] .reader-copy { border-color: var(--reader-accent-dark-border); color: var(--reader-accent-dark); }
  .reader-shell[data-theme="dark"] .reader-learning button:hover, .reader-shell[data-theme="dark"] .reader-check-bar button:hover,
  .reader-shell[data-theme="dark"] .reader-copy:hover { background: var(--reader-accent-dark-soft); }
  .reader-shell[data-theme="dark"] .reader-check-bar[data-tries-used] [data-learning="reveal"] { background: var(--reader-accent-dark-soft); color: #f4eef2; }

  .reader-check-bar [data-learning="next"] { border-width: 2px; font-weight: 600; }
  .reader-confidence { display: flex; flex-wrap: wrap; align-items: center; gap: 6px; padding: 6px 16px 0; font-size: 11px; color: #5f5459; }
  .reader-confidence[hidden] { display: none; }
  .reader-confidence button {
    min-height: 32px; padding: 4px 10px; border: 1px solid var(--reader-accent-border); border-radius: 999px;
    background: transparent; color: var(--reader-accent-text); cursor: pointer; font-size: 11px;
  }
  .reader-confidence button[aria-pressed="true"] { background: var(--reader-accent-text); border-color: var(--reader-accent-text); color: #fff; }
  .reader-confidence button:disabled { opacity: .5; cursor: default; }
  .reader-shell[data-theme="dark"] .reader-confidence { color: #c0b6bd; }
  .reader-shell[data-theme="dark"] .reader-confidence button { border-color: var(--reader-accent-dark-border); color: var(--reader-accent-dark); }
  .reader-shell[data-theme="dark"] .reader-confidence button[aria-pressed="true"] { background: var(--reader-accent-dark); color: #1d1a1e; }

  .reader-instruction { padding: 4px 14px 6px; color: #70666c; font-size: 11.5px; line-height: 1.35; text-align: center; }
  .reader-instruction strong { display: block; margin-bottom: 2px; color: #3d3339; font-size: 12.5px; }
  .reader-instruction button { display:block; margin: 4px auto 0; min-height: 28px; padding: 3px 10px; }
  .reader-instruction kbd { padding: 1px 4px; border: 1px solid #d8cdd2; border-radius: 4px; background: #fff; color: #4c3a42; font: 600 11px ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; }
  .reader-shell[data-theme="dark"] .reader-instruction { color: #c5bac1; }
  .reader-shell[data-theme="dark"] .reader-instruction strong { color: #f3e9ee; }
  .reader-shell[data-theme="dark"] .reader-instruction kbd { border-color: #514950; background: #2b272c; color: #f5f0f2; }

  .reader-thread:empty { display: none; }
  .reader-thread:empty + .reader-learning { padding-top: 10px; }
  .reader-thread { display: flex; flex-direction: column; gap: 13px; padding: 15px 16px 18px; }
  .reader-turn { min-width: 0; max-width: 100%; }
  .reader-turn-user { align-self: flex-end; max-width: 88%; }
  .reader-turn-assistant { align-self: stretch; }
  .reader-turn-label { margin: 0 0 4px; color: #6f6469; font-size: 10px; font-weight: 700; letter-spacing: .06em; text-transform: uppercase; }
  .reader-turn-user .reader-turn-label { text-align: right; }
  .reader-shell[data-theme="dark"] .reader-turn-label,
  .reader-shell[data-theme="dark"] .reader-source-label { color: #c0b6bd; }
  .reader-user-text { margin: 0; padding: 9px 12px; border: 1px solid var(--reader-accent-border); border-radius: 13px 13px 4px 13px; background: var(--reader-accent-soft); color: #272329; white-space: pre-wrap; overflow-wrap: anywhere; }
  .reader-shell[data-theme="dark"] .reader-user-text { border-color: var(--reader-accent-dark-border); background: var(--reader-accent-dark-soft); color: #f5e8ed; }
  .reader-answer { color: inherit; overflow-wrap: anywhere; }
  .reader-answer > :first-child { margin-top: 0; }
  .reader-answer > :last-child { margin-bottom: 0; }
  .reader-answer p { margin: 0 0 10px; }
  .reader-answer h1, .reader-answer h2, .reader-answer h3, .reader-answer h4 { margin: 13px 0 6px; color: #3d3339; font-size: 1em; font-weight: 700; }
  .reader-shell[data-theme="dark"] .reader-answer h1,
  .reader-shell[data-theme="dark"] .reader-answer h2,
  .reader-shell[data-theme="dark"] .reader-answer h3,
  .reader-shell[data-theme="dark"] .reader-answer h4 { color: #f4e9ee; }
  .reader-answer ul, .reader-answer ol { margin: 6px 0 11px; padding-left: 21px; }
  .reader-answer li { margin: 3px 0; }
  .reader-answer a { color: var(--reader-accent-text); text-decoration: underline; text-underline-offset: 2px; }
  .reader-shell[data-theme="dark"] .reader-answer a { color: var(--reader-accent-dark); }
  .reader-answer blockquote { margin: 9px 0; padding: 2px 0 2px 11px; border-left: 3px solid var(--reader-accent); color: #675b62; }
  .reader-shell[data-theme="dark"] .reader-answer blockquote { border-left-color: var(--reader-accent-dark); color: #c6bbc2; }
  .reader-answer pre { max-width: 100%; margin: 9px 0; padding: 10px; overflow: auto; border: 1px solid #e7dfe2; border-radius: 8px; background: #f8f5f6; font-size: 11px; }
  .reader-shell[data-theme="dark"] .reader-answer pre { border-color: #403a40; background: #19171a; }
  .reader-answer code { font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; font-size: .92em; }
  .reader-answer :not(pre) > code { padding: 1px 4px; border-radius: 4px; background: #f1ecee; }
  .reader-shell[data-theme="dark"] .reader-answer :not(pre) > code { background: #39333a; }
  .reader-answer .katex-display { max-width: 100%; overflow-x: auto; overflow-y: hidden; padding: 3px 0; }
  .reader-answer .reader-math-error { color: var(--reader-accent); }

  .reader-status { margin: 0; padding: 6px 16px 10px; color: #766970; font-size: 12px; }
  .reader-shell[data-theme="dark"] .reader-status { color: #c6bbc2; }
  .reader-error { display: flex; align-items: center; justify-content: space-between; gap: 10px; margin: 0 14px 12px; padding: 9px 10px; border: 1px solid #edc6ce; border-radius: 9px; background: #fff5f6; color: #74243a; font-size: 12px; }
  .reader-shell[data-theme="dark"] .reader-error { border-color: #74414e; background: #39272d; color: #ffdce4; }
  .reader-retry-countdown { flex: none; font-variant-numeric: tabular-nums; font-weight: 600; }
  .reader-retry-countdown:empty { display: none; }
  .reader-retry { flex: 0 0 auto; border: 0; background: none; color: inherit; cursor: pointer; font-weight: 700; text-decoration: underline; }

  .reader-composer { display: flex; align-items: flex-end; gap: 8px; padding: 10px 13px 5px; border-top: 1px solid #eee7e9; background: #fffdfd; }
  .reader-shell[data-theme="dark"] .reader-composer { border-color: #3d373d; background: #211e22; }
  .reader-footnote { margin: 0; padding: 0 13px 2px; background: #fffdfd; color: #665b61; font-size: 10.5px; line-height: 1.3; text-align: center; }
  .reader-shell[data-theme="dark"] .reader-footnote { background: #211e22; color: #c9bec5; }
  .reader-model-bar { margin: 0; padding: 0 13px 7px; background: #fffdfd; color: #665b61; font-size: 10.5px; line-height: 1.3; text-align: center; }
  .reader-shell[data-theme="dark"] .reader-model-bar { background: #211e22; color: #c9bec5; }
  .reader-footnote-link { border: 0; padding: 0 2px; background: none; color: var(--reader-accent-text); cursor: pointer; font: inherit; font-weight: 650; text-decoration: underline; text-underline-offset: 2px; }
  .reader-shell[data-theme="dark"] .reader-footnote-link { color: var(--reader-accent-dark); }
  .reader-composer textarea { min-width: 0; min-height: 42px; max-height: 110px; flex: 1 1 auto; resize: vertical; padding: 10px 11px; border: 1px solid #dcd2d7; border-radius: 10px; background: #fff; color: #272329; font-size: 13px; line-height: 1.35; }
  .reader-composer textarea::placeholder { color: #8a7f85; }
  .reader-shell[data-theme="dark"] .reader-composer textarea { border-color: #514950; background: #2b272c; color: #f5f0f2; }
  .reader-send, .reader-stop { display: grid; width: 42px; height: 42px; flex: 0 0 auto; place-items: center; border: 0; border-radius: 11px; background: var(--reader-accent); color: #fff; cursor: pointer; font-size: 16px; font-weight: 700; }
  .reader-send:hover { background: var(--reader-accent-strong); }
  .reader-stop { background: #ece5e8; color: #5e4d55; font-size: 12px; }
  .reader-stop:hover { background: #e1d3d9; }
  .reader-shell[data-theme="dark"] .reader-stop { background: #40383e; color: #f3e9ee; }
  .reader-composer[aria-disabled="true"] textarea { opacity: .68; }

  .selection-clip {
    position: fixed;
    z-index: 10001;
    display: flex;
    flex-direction: column;
    max-width: calc(var(--reader-visible-width, 100vw) - 16px);
  }
  .selection-clip-bar {
    display: inline-flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 2px;
    padding: 3px;
    border: 1px solid rgb(255 255 255 / 16%);
    border-radius: 12px;
    background: #231e22;
    color: #fff;
    box-shadow: 0 8px 26px rgb(20 12 16 / 34%), 0 2px 6px rgb(0 0 0 / 18%);
  }
  .reader-shell[data-theme="dark"] .selection-clip-bar {
    border-color: rgb(255 255 255 / 22%);
    background: #181518;
  }
  .selection-action {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    min-height: 34px;
    padding: 0 11px;
    border: 1px solid var(--reader-accent-strong);
    border-radius: 9px;
    background: var(--reader-accent);
    color: #fff;
    cursor: pointer;
    font-size: 12px;
    font-weight: 700;
    white-space: nowrap;
  }
  .selection-action:hover { background: var(--reader-accent-strong); }
  .selection-action .reader-mark { width: 18px; height: 18px; font-size: 12px; }
  .selection-clip-btn,
  .selection-clip-config-btn {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    min-height: 34px;
    padding: 0 9px;
    border: 0;
    border-radius: 8px;
    background: transparent;
    color: #f4eef1;
    cursor: pointer;
    font-size: 11.5px;
    font-weight: 600;
    white-space: nowrap;
  }
  .selection-clip-config-btn {
    padding: 0 8px;
    color: #d6cbd0;
    font-size: 13px;
  }
  .selection-clip-btn:hover,
  .selection-clip-config-btn:hover,
  .selection-clip-config-btn[aria-expanded="true"] {
    background: rgb(255 255 255 / 14%);
    color: #fff;
  }
  .selection-clip-menu {
    position: absolute;
    top: calc(100% + 6px);
    right: 0;
    z-index: 2;
    padding: 9px 11px;
    border: 1px solid #dfd2d8;
    border-radius: 11px;
    background: #fffdfd;
    color: #272329;
    box-shadow: 0 12px 32px rgb(20 12 16 / 26%);
    min-width: 210px;
  }
  .selection-clip[data-menu-placement="above"] .selection-clip-menu {
    top: auto;
    bottom: calc(100% + 6px);
  }
  @media (max-width: 480px) {
    .selection-clip-bar { gap: 2px; padding: 2px; }
    .selection-action, .selection-clip-btn { padding: 4px 7px; font-size: 11px; min-height: 32px; }
    .selection-clip-config-btn { padding: 4px 6px; min-height: 32px; }
  }
  .reader-shell[data-theme="dark"] .selection-clip-menu {
    border-color: #484047;
    background: #211e22;
    color: #f5f0f2;
  }
  .selection-clip-menu-title {
    margin: 0 0 6px;
    color: var(--reader-accent-text);
    font-size: 10.5px;
    font-weight: 700;
    letter-spacing: .06em;
    text-transform: uppercase;
  }
  .reader-shell[data-theme="dark"] .selection-clip-menu-title {
    color: var(--reader-accent-dark);
  }
  .selection-clip-options,
  .reader-clip-prefs-options {
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 3px 8px;
  }
  .selection-clip-option {
    display: inline-flex !important;
    align-items: center;
    gap: 5px;
    margin: 0;
    cursor: pointer;
    font-size: 11px !important;
    font-weight: 500 !important;
    line-height: 1.25;
  }
  .selection-clip-option input[type="checkbox"] {
    width: 13px;
    height: 13px;
    margin: 0;
    accent-color: var(--reader-accent);
    cursor: pointer;
  }
  .reader-clip-prefs {
    margin: 1px 0 0;
    padding: 4px 7px;
    border: 1px solid var(--reader-accent-border);
    border-radius: 7px;
    background: #fffdfd;
  }
  .reader-shell[data-theme="dark"] .reader-clip-prefs {
    border-color: var(--reader-accent-dark-border);
    background: #211e22;
  }
  .reader-clip-prefs legend {
    padding: 0 4px;
    font-size: 11px;
    font-weight: 650;
  }

  @media (max-width: 800px) {
    .reader-shell { --reader-edge: max(12px, env(safe-area-inset-left), env(safe-area-inset-right)); }
    .reader-launcher { bottom: calc(var(--reader-bottom-clearance) + max(12px, env(safe-area-inset-bottom))); min-height: 42px; padding-inline: 13px; }
    .reader-panel { bottom: calc(var(--reader-bottom-clearance) + max(12px, env(safe-area-inset-bottom))); width: calc(var(--reader-visible-width) - var(--reader-edge) - var(--reader-edge)); max-height: min(560px, calc(var(--reader-visible-height) - 24px)); border-radius: 15px; }
    .reader-panel[data-launch-origin="launcher"] { bottom: calc(var(--reader-bottom-clearance) + max(12px, env(safe-area-inset-bottom))); max-height: min(560px, calc(var(--reader-visible-height) - 24px)); }
    .reader-keyboard-tip { display:none; }
    .reader-header { padding: 12px 14px 10px; }
    .reader-privacy { padding-inline: 14px; }
    .reader-source { position: static; padding-inline: 14px; }
    .reader-thread { padding-inline: 14px; }
  }

  .reader-shell[data-mobile="true"] .reader-source {
    position: static;
  }

  /* Short windows and the mobile keyboard must leave the answer scrollable. */
  .reader-shell[data-compact="true"] .reader-panel {
    bottom: calc(var(--reader-bottom-clearance) + max(12px, env(safe-area-inset-bottom)));
    max-height: calc(var(--reader-visible-height) - 24px);
  }
  .reader-shell[data-compact="true"] .reader-header { padding-block: 6px; }
  .reader-shell[data-compact="true"] .reader-header-note { display: none; }
  .reader-shell[data-compact="true"] .reader-sessions { padding-block: 4px; }
  .reader-shell[data-compact="true"] .reader-privacy { display: none; }
  .reader-shell[data-compact="true"] .reader-panel[data-launch-origin="picker"]:has(.reader-thread:empty) .reader-privacy { display: block; padding-block: 4px; }
  .reader-shell[data-compact="true"] .reader-source { position: static; padding-block: 8px; }
  .reader-shell[data-compact="true"] .reader-composer,
  .reader-shell[data-compact="true"] .reader-form { padding-block: 5px 3px; }
  .reader-shell[data-compact="true"] .reader-footnote { display: none; }
  .reader-shell[data-compact="true"] .reader-model-bar { display: block; padding: 2px 10px 4px; font-size: 10px; }

  @media (pointer: coarse) {
    .reader-panel button:not(.reader-footnote-link), .reader-launcher, .selection-action, .selection-clip-btn, .selection-clip-config-btn { min-height: 44px; min-width: 44px; }
    .reader-panel textarea { font-size: 16px; }
    .reader-session-select { font-size: 16px; }
  }

  @media (prefers-reduced-motion: reduce) {
    .reader-launcher { transition: none; }
  }
`;


const learnerStyles = `
  .reader-tools { flex-wrap: wrap; padding: 2px 14px; }
  .reader-preferences { margin: 4px 12px; padding: 5px 9px; border: 1px solid var(--reader-accent-border); border-radius: 10px; background: var(--reader-accent-soft); }
  .reader-preferences summary { cursor: pointer; font-weight: 650; min-height: 18px; font-size: 12.5px; }
  .reader-preferences summary:focus-visible, .reader-preferences select:focus-visible { outline: 3px solid var(--reader-accent-focus); outline-offset: 3px; }
  .reader-preferences-fields { display: grid; gap: 3px; padding-top: 4px; }
  .reader-preferences label { display: block; font-weight: 600; font-size: 11.5px; }
  .reader-preferences label span { font-weight: 400; }
  .reader-preferences select, .reader-preferences textarea, .reader-preferences input[type="text"], .reader-preferences input[type="password"] { display: block; margin-top: 2px; width: 100%; padding: 3px 7px; border: 1px solid #b8a7af; border-radius: 7px; background: #fffdfd; color: inherit; font: inherit; font-size: 11.5px; }
  .reader-preferences textarea { resize: vertical; min-height: 26px; max-height: 110px; }
  .reader-byok-box { display: grid; gap: 5px; margin: 4px 0 0; padding: 7px 8px; border: 1px solid var(--reader-accent-border); border-radius: 7px; background: #fffdfd; }
  .reader-shell[data-theme="dark"] .reader-byok-box { border-color: var(--reader-accent-dark-border); background: #211e22; }
  .reader-byok-box legend { display: flex; align-items: center; justify-content: space-between; width: 100%; padding: 0 4px; font-size: 11px; font-weight: 650; }
  .reader-byok-open-inline { min-height: 0 !important; padding: 2px 4px !important; border: 0 !important; background: none !important; color: var(--reader-accent-text) !important; font-size: 10.5px !important; font-weight: 600; text-decoration: underline; cursor: pointer; }
  .reader-shell[data-theme="dark"] .reader-byok-open-inline { color: var(--reader-accent-dark) !important; }
  .reader-byok-back-inline { display: none; min-height: 0 !important; margin-left: 8px; padding: 1px 4px !important; border: 0 !important; background: none !important; color: var(--reader-accent-text) !important; font-size: 10.5px !important; font-weight: 600; text-decoration: underline; cursor: pointer; }
  .reader-shell[data-theme="dark"] .reader-byok-back-inline { color: var(--reader-accent-dark) !important; }
  .reader-preferences[data-byok-focus="true"] .reader-byok-back-inline { display: inline-flex; }
  .reader-byok-sso { width: 100%; min-height: 30px; padding: 5px 10px; border: 1px solid var(--reader-accent); border-radius: 7px; background: var(--reader-accent); color: #fff; cursor: pointer; font: inherit; font-size: 11.5px; font-weight: 650; }
  .reader-byok-sso:hover { background: var(--reader-accent-strong); }
  .reader-byok-portal { margin-left: 6px; color: var(--reader-accent-text); font-size: 11px; font-weight: 600; text-decoration: underline; }
  .reader-shell[data-theme="dark"] .reader-byok-portal { color: var(--reader-accent-dark); }
  .reader-preferences:not([data-byok-focus="true"]) .reader-byok-box { display: none; }
  .reader-preferences[data-byok-focus="true"] { margin: 4px 12px; padding: 4px 8px; }
  .reader-preferences[data-byok-focus="true"] .reader-preferences-fields { gap: 3px; padding-top: 3px; }
  .reader-preferences[data-byok-focus="true"] .reader-preferences-fields > :not(.reader-byok-box) { display: none !important; }
  .reader-preferences[data-byok-focus="true"] .reader-byok-box { margin: 0; padding: 5px 7px; gap: 3px; }
  .reader-preferences[data-byok-focus="true"] .reader-byok-box label { font-size: 11px; }
  .reader-preferences[data-byok-focus="true"] .reader-byok-box select,
  .reader-preferences[data-byok-focus="true"] .reader-byok-box input[type="text"],
  .reader-preferences[data-byok-focus="true"] .reader-byok-box input[type="password"] { margin-top: 1px; padding: 3px 6px; font-size: 11.5px; }
  .reader-preferences[data-byok-focus="true"] .reader-byok-sso,
  .reader-preferences[data-byok-focus="true"] .reader-preference-actions button { min-height: 26px !important; padding: 3px 8px; font-size: 11px; }
  .reader-preferences[data-byok-focus="true"] summary { min-height: 20px !important; font-size: 12px; }
  .reader-preferences-fields p { margin: 0; font-size: 10.5px; line-height: 1.35; }
  .reader-preference-actions { display: flex; flex-wrap: wrap; align-items: center; gap: 6px; }
  .reader-preference-actions button, .reader-tour button, .reader-tour-replay { min-height: 28px; padding: 3px 9px; border: 1px solid #b8a7af; border-radius: 7px; background: #fffdfd; color: inherit; cursor: pointer; font: inherit; font-size: 11px; }
  .reader-tour-spotlight { position: fixed; z-index: 5; border: 2px solid var(--reader-accent-focus); border-radius: 8px; box-shadow: 0 0 0 9999px rgb(20 12 16 / 45%); pointer-events: none; }
  .reader-tour { display: flex; flex-direction: column; box-sizing: border-box; position: fixed; z-index: 6; pointer-events: auto; padding: 16px; border: 1px solid var(--reader-accent-border); border-radius: 12px; background: #fffdfd; color: #272329; box-shadow: 0 8px 30px rgb(0 0 0 / 24%); overflow: auto; }
  .reader-tour p { margin: 0 0 12px; line-height: 1.5; }
  .reader-tour h3 { margin: 0 0 8px; font-size: 16px; line-height: 1.3; }
  .reader-tour h3:focus { outline: none; }
  .reader-tour-count { font-size: 12px; font-weight: 600; }
  .reader-tour-copy { overflow-y: auto; overscroll-behavior: contain; }
  .reader-tour-copy:focus-visible { outline: 2px solid currentColor; outline-offset: 2px; }
  .reader-tour-actions { flex: none; display: flex; flex-wrap: wrap; justify-content: flex-end; gap: 8px; }
  .reader-tour button:focus-visible { outline: 3px solid var(--reader-accent-focus); outline-offset: 2px; }
  .reader-tour button:disabled { opacity: .5; cursor: default; }
  .reader-tour button[data-tour="next"] { background: var(--reader-accent); border-color: var(--reader-accent); color: #fff; }
  .reader-shell[data-theme="dark"] .reader-preferences { background: var(--reader-accent-dark-soft); border-color: var(--reader-accent-dark-border); }
  .reader-shell[data-theme="dark"] .reader-preferences select,
  .reader-shell[data-theme="dark"] .reader-preferences textarea,
  .reader-shell[data-theme="dark"] .reader-preferences input[type="text"],
  .reader-shell[data-theme="dark"] .reader-preferences input[type="password"],
  .reader-shell[data-theme="dark"] .reader-preference-actions button,
  .reader-shell[data-theme="dark"] .reader-tour-replay,
  .reader-shell[data-theme="dark"] .reader-tour { background: #211e22; color: #f5f0f2; border-color: var(--reader-accent-dark-border); }
  .reader-shell[data-theme="dark"] .reader-tour button { background: #3b3038; color: #f5f0f2; }
  .reader-shell[data-theme="dark"] .reader-tour button[data-tour="next"] { background: var(--reader-accent); color: #fff; }
  @media (pointer: coarse) {
    .reader-preferences summary, .reader-tour button, .reader-preference-actions button { min-height: 44px; }
    .reader-preferences select, .reader-preferences textarea { font-size: 16px; }
  }
`;

export const completeReaderStyles = `${katexCss}\n${readerStyles}\n${learnerStyles}`;
