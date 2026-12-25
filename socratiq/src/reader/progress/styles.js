export const progressStyles = `
.quiz-item[tabindex="-1"],.sq-recall summary {scroll-margin-top:clamp(90px,25vh,200px)}
.quiz-item[tabindex="-1"]:focus-visible {outline:2px solid currentColor;outline-offset:4px}
.sq-track,.sq-recall {
  font:normal 15px/1.45 system-ui,sans-serif;overflow-wrap:anywhere;
  --sq-rule:color-mix(in srgb,currentColor 17%,transparent);
  --sq-tint:color-mix(in srgb,currentColor 4%,transparent);
  --sq-link:var(--sq-accent);
}
:is(.quarto-dark,.dark-mode,[data-bs-theme=dark]) :is(.sq-track,.sq-recall) {
  --sq-link:color-mix(in srgb,white 80%,var(--sq-accent));
}
.sq-overview {
  margin:16px 0 22px;padding:14px 16px 11px;display:grid;grid-template-columns:minmax(0,1fr) auto;
  border:1px solid var(--sq-rule);border-radius:13px;align-items:baseline;gap:8px 12px;
  background:linear-gradient(105deg,color-mix(in srgb,var(--sq-link) 5%,transparent),transparent)
}
.sq-headline,.sq-meter,.sq-jumps,.sq-warning {grid-column:1/-1}
.sq-headline,.sq-summary,.sq-actions,.sq-jumps,.sq-end {display:flex;align-items:center;gap:8px 14px;flex-wrap:wrap}
.sq-actions {justify-content:flex-end}
.sq-headline {justify-content:space-between}
.sq-summary {gap:4px 12px}
.sq-summary .sq-count {font-weight:680;font-size:16px}
.sq-activity,.sq-streak {font-size:14px;white-space:nowrap;font-weight:600}
.sq-streak {color:var(--sq-link)}
.sq-meter {display:flex;gap:3px;height:7px;margin:3px 0 1px}
.sq-meter>span {flex:1 1 0;border-radius:3px;background:var(--sq-rule)}
.sq-meter>span[data-read=true] {background:var(--sq-link)}
.sq-note {font-size:13px;justify-self:end}
.sq-warning {justify-self:start}
.sq-jumps:empty,.sq-next:empty,.sq-count:empty,.sq-reward:empty,.sq-activity:empty,.sq-streak:empty {display:none}
.sq-track .sq-jump,.sq-view,.sq-map summary {
  color:var(--sq-link);font:inherit;font-weight:600;cursor:pointer;text-underline-offset:3px
}
.sq-track .sq-jump {text-decoration:underline;padding:4px 0}
.sq-overview .sq-map {grid-column:1/2;font-size:14px;margin:0}
.sq-overview .sq-map[open] {grid-column:1/-1}
.sq-map summary {padding:4px 0}
.sq-map ol {list-style:none;margin:6px 0 0;padding:0}
.sq-map li {padding:0;margin:0;border-top:1px solid var(--sq-rule)}
.sq-map .sq-jump {display:flex;justify-content:space-between;gap:10px;align-items:center;padding:10px 0;text-decoration:none}
.sq-map .sq-jump:hover {text-decoration:underline}
.sq-map .sq-state {font:normal 13px/1.4 system-ui,sans-serif;color:inherit;text-align:end;min-width:60px}
.sq-state[data-read=true],.sq-tick {font-weight:750}
.sq-action,.sq-view {
  background:transparent;color:inherit;border:1px solid var(--sq-rule);font:inherit;font-weight:600;
  padding:9px 13px;min-height:42px;border-radius:9px;cursor:pointer
}
.sq-view,.sq-action.sq-undo {font-size:14px;min-height:36px;border:0;text-decoration:underline;text-underline-offset:3px;padding:6px 0}
.sq-view {color:var(--sq-link)}
.sq-action:hover {background:var(--sq-tint)}
.sq-primary,.sq-track .sq-next .sq-jump {
  background:var(--sq-accent);color:white!important;border:0;font-size:14px;padding:10px 15px;text-decoration:none;
  display:inline-block;border-radius:9px;box-sizing:border-box
}
.sq-primary:hover,.sq-track .sq-next .sq-jump:hover {background:color-mix(in srgb,var(--sq-accent) 84%,black);color:white}
.sq-slim {grid-template-columns:minmax(0,1fr) auto;align-items:center;gap:2px 16px;padding:8px 14px}
.sq-slim .sq-actions {justify-self:end;margin-inline-start:auto;gap:8px}
.sq-slim .sq-primary {background:none;color:var(--sq-link)!important;justify-self:end;padding:6px 0;min-height:36px}
.sq-slim .sq-primary:hover {text-decoration:underline;text-underline-offset:3px}
.sq-slim .sq-meter,.sq-slim .sq-map {grid-column:1/-1;margin:0}
.sq-slim :is(.sq-primary,.sq-map summary) {white-space:nowrap}
.sq-slim .sq-note {display:block;margin-top:8px}
@media(min-width:700px) {
  .sq-slim {grid-template-columns:auto minmax(60px,1fr) auto auto}
  .sq-slim .sq-headline {display:contents}
  .sq-slim .sq-actions {margin-inline-start:0}
  .sq-slim .sq-summary {grid-area:1/1}
  .sq-slim .sq-meter {grid-area:1/2}
  .sq-slim .sq-map {grid-area:1/3}
  .sq-slim .sq-actions {grid-area:1/4}
  .sq-slim .sq-jumps {grid-column:1/-1;grid-row:2}
  .sq-slim .sq-map[open] {grid-area:3/1/auto/-1}
}
.sq-end {font-size:14px;margin:12px 0 20px;padding:10px 0 15px;border-bottom:1px solid var(--sq-rule)}
.sq-end .sq-count {font-variant-numeric:tabular-nums}
.sq-next {margin-inline-start:auto;max-width:100%;font-weight:600}
.sq-reward {flex:1 0 100%;display:grid;gap:6px}
.sq-unlocked {
  display:grid;gap:8px;background:#fff6df;border:1px solid #edd497;
  padding:9px 14px;border-radius:10px;color:#55390f
}
.sq-new-award {display:flex;align-items:center;gap:10px;flex-wrap:wrap}
.sq-new-award>div {flex:1 1 100px;overflow-wrap:anywhere}
.sq-new-award strong {display:block}
.sq-unlocked span {font-size:12px;font-weight:700;text-transform:uppercase;letter-spacing:.6px}
.sq-unlocked strong {font-size:16px}
.sq-unlocked button {margin-inline-start:auto;border-color:#ae8b50}
.sq-recall {margin-top:18px;background:var(--sq-tint);padding:10px 14px;border-radius:10px}
.sq-recall summary {font-weight:600;cursor:pointer;color:var(--sq-link)!important}
.sq-recall p {font:inherit;margin:10px 0}
.sq-recall button {margin:6px 8px 6px 0}
.sq-recall span {display:block}
:is(.sq-recall,.sq-track) :is(a,button,summary) {scroll-margin-block:8rem 5rem}
:is(.sq-recall,.sq-track) :focus-visible {outline:2px solid var(--sq-link);outline-offset:3px}
@media(max-width:600px) {
  .sq-overview:not(.sq-slim) {padding:12px;grid-template-columns:minmax(0,1fr);gap:6px}
  .sq-note {justify-self:start}
  .sq-headline {gap:8px}
  .sq-summary {flex:1 1 116px;gap:3px 8px}
  .sq-summary .sq-count {font-size:14px}
  .sq-activity,.sq-streak {font-size:13px}
  .sq-overview:not(.sq-slim) .sq-primary {padding:9px 11px}
  .sq-end {gap:4px 12px}
  .sq-end .sq-undo {order:1}
  .sq-end .sq-next {order:2}
  .sq-end .sq-reward {order:3}
  .sq-end .sq-undo + .sq-count {flex:1 0 100%}
  .sq-end .sq-undo ~ .sq-view {order:1;margin-inline-start:auto}
  .sq-end .sq-unlocked {padding:10px}
  .sq-end .sq-unlocked button {flex:auto}
  .sq-end .sq-unlocked span {font-size:10px}
  .sq-next {width:100%}
  .sq-next .sq-jump {width:100%;text-align:center}
  .sq-unlocked button {margin:0}
}
@media(prefers-reduced-motion:no-preference) {
  .sq-meter>span {transition:background-color .2s ease}
}
@media print {.sq-recall,.sq-track,.sq-panel,.sq-tick {display:none!important}}
`;
