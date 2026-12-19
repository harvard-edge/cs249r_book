export const progressStyles = `
.sq-track,.sq-panel {font:normal 15px/1.5 system-ui,sans-serif;overflow-wrap:anywhere}
.sq-track {display:flex;align-items:center;flex-wrap:wrap;gap:8px 14px;margin:16px 0 24px;padding:12px 0;border-block:1px solid color-mix(in srgb,currentColor 22%,transparent)}
.sq-track.sq-end {border-top:0;margin:8px 0 18px}
.sq-count {font-weight:600}
.sq-meter {flex:1 1 90px;min-width:60px;height:9px;accent-color:#087369}
.sq-action {font:inherit;font-weight:600;cursor:pointer;border-radius:8px;background:transparent;color:inherit;border:1px solid currentColor;padding:8px 13px;min-height:40px}
.sq-action:hover {background:color-mix(in srgb,currentColor 8%,transparent)}
.sq-note {font-size:13px}
.sq-next {margin-left:auto}
.sq-jumps:empty,.sq-next:empty,.sq-count:empty {display:none}
.sq-jumps {display:flex;flex-wrap:wrap;gap:8px 16px}
.sq-jump {font-weight:600;text-decoration:underline;text-underline-offset:3px}
.sq-tick {font-weight:800}
.sq-panel {color-scheme:light;color:#172936;background:#fff;width:min(480px,94vw);max-height:88dvh;box-sizing:border-box;padding:0 22px 22px;border:0;border-radius:16px;box-shadow:0 18px 70px #0003;margin:auto}
.sq-panel::backdrop {background:#10283885}
.sq-panel p {margin:10px 0 14px;font:inherit;color:inherit}
.sq-panel .sq-jump {display:block;color:#075d59}
.sq-heading,.sq-award {display:flex;align-items:center;gap:12px;justify-content:space-between}
.sq-heading {position:sticky;top:0;background:#fff;z-index:1;padding:16px 0;font-size:17px}
.sq-heading button {font-size:14px}
.sq-score {background:#e2f5ee;color:#08544b;padding:15px 16px;font-size:20px;font-weight:700;border-radius:10px}
.sq-award {padding:12px 0;border-bottom:1px solid #d8dfe3}
.sq-board {margin:16px 0}
.sq-board summary {font-weight:bold;cursor:pointer;padding:8px 0}
.sq-track :focus-visible,.sq-panel :focus-visible {outline:2px solid currentColor;outline-offset:2px}
.sq-recall {font:normal 15px/1.5 system-ui,sans-serif;margin-top:18px}
.sq-recall summary {font-weight:600;cursor:pointer}
.sq-recall button {margin:6px 8px 6px 0}
.sq-recall span {display:block}
@media print {.sq-recall,.sq-track,.sq-panel,.sq-tick {display:none!important}}
`;
