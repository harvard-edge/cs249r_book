import {drawAward, accentFor} from './enamel.js';
import {catalog, parts, volumes} from './catalog.mjs';

const milestones = {
  'First page': 'Marked my first section as read',
  'Curious': 'Tried my first practice prompt',
  'On a roll': 'Kept a three-day study streak',
  'In practice': 'Tried ten different practice prompts',
  'Second look': 'Practiced again on a later day',
  'Spaced out': 'Practiced on four different days',
  'Connections': 'Practiced across three chapters',
  'Comeback': 'Completed rechecks on three different days',
  'Welcome back': 'Returned to study after a week or more',
  'Debugged it': 'Corrected a missed check on a later day',
  'Beyond the chapter': 'Practiced in two volumes',
  'Deep practice': 'Tried 25 different practice prompts',
};

const bookTitle = 'Machine Learning Systems';
const volumeNumber = volume => volumes.get(volume)?.numeral ?? volume.slice(3);

// Rebuild the public record from trusted IDs. Never share a title, a URL or a
// passage from the browser location, a backup, or the learner's private notes.
function publicAward(input, volume) {
  if (input?.earned !== true || typeof volume !== 'string' || !/^vol[1-9]\d{0,2}$/.test(volume)) return;
  const {kind = 'habit', id, name} = input;
  const base = {kind, earned: true, path: '/' + volume + '/'};
  if (kind === 'habit' && typeof name === 'string' && Object.hasOwn(milestones, name)) {
    return {...base, name, action: milestones[name], path: name === 'Beyond the chapter' ? '/' : base.path};
  }
  if (kind === 'volume' && id === volume && volumes.has(volume)) {
    return {...base, id, name: 'Volume ' + volumeNumber(volume) + ' complete',
      action: 'Read every required chapter in this volume'};
  }
  if (kind === 'series' && id === 'series') {
    return {...base, id, path: '/', name: 'Systems Scholar', action: 'Read every volume in the series'};
  }
  if (kind !== 'chapter' && kind !== 'part') return;
  const source = kind === 'chapter' ? catalog(volume) : parts(volume);
  const entry = source.find(item => item.id === id);
  if (!entry) return;
  if (kind === 'part') return {...base, ...entry, action: 'Read every required chapter in this part'};
  const practiced = input.practiced === true;
  const revisited = input.revisited === true;
  const action = practiced && revisited ? 'Read, practiced and revisited this chapter'
    : practiced ? 'Read and practiced this chapter'
    : revisited ? 'Read and revisited this chapter' : 'Read this chapter';
  return {...base, ...entry, practiced, revisited, action};
}

function drawCard(canvas, badge, volume, accent) {
  const ctx = canvas.getContext('2d');
  const series = badge.path === '/';
  ctx.fillStyle = '#fcfaf4';
  ctx.fillRect(0, 0, 1200, 630);
  ctx.fillStyle = accent;
  ctx.fillRect(0, 0, 24, 630);
  ctx.fillStyle = '#d1cec7';
  ctx.fillRect(92, 138, 1018, 2);
  ctx.fillRect(92, 492, 1018, 2);

  function line(text, font, y, color = '#182536', width = 650, x = 92) {
    ctx.fillStyle = color;
    ctx.font = font;
    // Scale type uniformly so a longer title never distorts the letterforms.
    const scale = Math.min(1, width / ctx.measureText(text).width);
    ctx.save();
    ctx.translate(x, y);
    ctx.scale(scale, scale);
    ctx.fillText(text, 0, 0);
    ctx.restore();
  }
  line(bookTitle, 'bold 46px Georgia, serif', 102, '#182536', 1018);
  const scope = series ? 'BOOK SERIES' : 'VOLUME ' + volumeNumber(volume);
  line(scope + '     /     BADGE EARNED', 'bold 24px system-ui', 232, accent);
  line(badge.name, 'bold 102px Georgia, serif', 351);
  line(badge.action, '33px system-ui', 426, '#354555');
  const subject = badge.title || (series ? 'Machine Learning Systems series' : volumes.get(volume)?.title || scope);
  line(subject, '500 28px system-ui', 565, '#26374a', 710);
  line('mlsysbook.ai/' + (series ? '' : volume + '/'), 'bold 25px system-ui', 565, accent, 260, 850);
  ctx.translate(770, 152);
  drawAward(ctx, 326, badge, volume);
}

export function showBadge(input, volume) {
  const badge = publicAward(input, volume);
  if (!badge) return;
  const dialog = document.createElement('dialog');
  dialog.className = 'sq-badge';
  dialog.setAttribute('data-sq-ui', '');
  dialog.setAttribute('data-socratiq-ignore', '');
  dialog.setAttribute('aria-label', 'Share badge');
  dialog.style.setProperty('--badge-accent', accentFor(volume));
  dialog.innerHTML = `
    <style>
      dialog.sq-badge {color-scheme:light;color:#19243a;background:white;font:15px/1.5 system-ui;
        width:min(650px,94vw);max-height:90dvh;margin:auto;padding:clamp(14px,4vw,24px);box-sizing:border-box;
        border:0;border-radius:16px;box-shadow:0 10px 44px #14122038;overflow:auto}
      .sq-badge::backdrop {background:#14122088}
      .sq-badge canvas {display:block;width:100%;height:auto;border-radius:8px;margin:12px 0}
      .sq-badge div {display:flex;align-items:center;flex-wrap:wrap;gap:8px}
      .sq-badge .sq-badge-actions {display:grid;grid-template-columns:repeat(2,minmax(0,1fr));align-items:stretch}
      .sq-badge .sq-badge-actions button:last-child {grid-column:1/-1}
      .sq-badge .sq-destinations {justify-content:center;gap:clamp(6px,4vw,32px);margin:18px 0 10px}
      .sq-badge .sq-destinations :is(a,button) {display:flex;flex-direction:column;gap:5px;align-items:center;
        min-width:74px;padding:2px;border:none;border-radius:8px;background:white;color:#19243a!important;
        font:600 13px system-ui;text-decoration:none!important}
      .sq-badge .sq-destinations svg {display:block;width:44px;height:44px}
      .sq-badge .sq-destinations :is(a,button):hover {text-decoration:underline!important;background:white}
      .sq-badge details {margin:0;padding:0;border:0;background:white}
      .sq-badge summary {width:fit-content;cursor:pointer;padding:12px 0 6px;color:var(--badge-accent);font:600 14px/1.5 system-ui}
      .sq-badge .sq-link-field {width:100%;padding:8px;box-sizing:border-box;margin-bottom:10px}
      .sq-badge button[hidden] {display:none}
      .sq-badge .sq-badge-note {display:block;color:#4e5a6d;font:14px/1.45 system-ui;margin:0 auto 14px;text-align:center}
      .sq-badge strong {font-size:20px;margin-right:auto}
      .sq-badge label {display:block;font:600 14px system-ui}
      .sq-badge textarea {display:block;box-sizing:border-box;width:100%;margin:6px 0 16px;padding:10px;
        color:#19243a;background:#f8f8fa;border:1px solid #bebcc6;border-radius:8px;font:16px/1.45 system-ui}
      .sq-badge button {cursor:pointer;border:1px solid #b4b2bb;background:white;color:#19243a;
        padding:8px 14px;border-radius:8px;min-height:44px;font:600 15px system-ui}
      .sq-badge summary:focus-visible,.sq-badge a:focus-visible,.sq-badge button:focus-visible,.sq-badge textarea:focus-visible {outline:3px solid var(--badge-accent);outline-offset:2px}
      .sq-badge button:enabled:hover {background:#f4f4fa}
      .sq-badge button[data-primary]:enabled {background:var(--badge-accent);color:white;border-color:transparent}
      .sq-badge button:disabled {opacity:.6;cursor:default}
      .sq-badge [role=status]:not(:empty) {display:block;margin-top:12px}
      @media(max-width:420px) {
        .sq-badge .sq-badge-actions button {padding:8px 5px;font-size:14px}
        .sq-badge textarea {font-size:15px;line-height:1.35;padding:8px 5px;margin-bottom:10px}
        .sq-badge .sq-badge-note {font-size:13px;margin-bottom:10px}
      }
    </style>
    <div><strong>Share badge</strong><button type="button" autofocus>Close</button></div>
    <canvas width="1200" height="630" role="img"></canvas>
    <div class="sq-destinations">
      <a target="_blank" rel="noopener noreferrer" aria-label="Share on X (Twitter), opens in a new tab">
        <svg aria-hidden="true" viewBox="0 0 44 44"><circle cx="22" cy="22" r="22" fill="#111"/>
          <path fill="white" fill-rule="evenodd" d="M11 11h7.4L24 18.6 30.5 11h2.6L25.2 20.3 33.9 33h-7.3l-6.1-8.5-7.3 8.5h-2.6l8.7-10.2zM14.5 12.9l13.1 18.2h2.8L17.5 12.9z"/>
        </svg>X (Twitter)</a>
      <a target="_blank" rel="noopener noreferrer" aria-label="Share on LinkedIn, opens in a new tab">
        <svg aria-hidden="true" viewBox="0 0 44 44"><circle cx="22" cy="22" r="22" fill="#0a66c2"/>
          <circle cx="13.8" cy="13.6" r="2.7" fill="white"/>
          <path fill="white" d="M11.5 18h4.6v14h-4.6zm7.6 0h4.4v1.9c1-1.6 2.5-2.3 4.6-2.3 4 0 5.4 2.6 5.4 6.7V32H29v-7.3c0-2.1-.6-3.3-2.5-3.3-2 0-2.8 1.5-2.8 3.5V32h-4.6z"/>
        </svg>LinkedIn</a>
      <button type="button">
        <svg aria-hidden="true" viewBox="0 0 44 44"><circle cx="22" cy="22" r="22" fill="#edf0f5"/>
          <path fill="none" stroke="currentColor" stroke-width="2.4" stroke-linecap="round" d="M18 26l8-8m-5 10-3 3a5.7 5.7 0 0 1-8-8l5-5a5.7 5.7 0 0 1 6-1.3M23 16l3-3a5.7 5.7 0 0 1 8 8l-5 5a5.7 5.7 0 0 1-6 1.3"/>
        </svg>Copy link</button>
    </div>
    <input class="sq-link-field" readonly aria-label="Public link" hidden>
    <span class="sq-badge-note">X includes your caption. LinkedIn shares the link only. Attach the PNG to show your badge.</span>
    <div class="sq-badge-actions"><button type="button" data-primary disabled>Download PNG</button>
    <button type="button">Copy caption</button>
    <button type="button" hidden>Share image…</button></div>
    <details><summary>Preview caption</summary><textarea aria-label="Caption" readonly rows="3"></textarea></details>
    <span role="status"></span>`;
  const [close, copyLink, download, copy, share] = dialog.querySelectorAll('button');
  const caption = dialog.querySelector('textarea');
  const status = dialog.querySelector('[role=status]');
  const canvas = dialog.querySelector('canvas');
  const book = badge.path === '/' ? bookTitle : bookTitle + ', Volume ' + volumeNumber(volume);
  const title = badge.name + ' · ' + book;
  const subject = badge.title ? badge.title + ' · ' + book : book;
  canvas.setAttribute('aria-label', [badge.name, subject, badge.action].join('. '));
  const action = badge.action;
  const detail = action[0].toLowerCase() + action.slice(1);
  const message = badge.kind === 'chapter'
    ? `I earned the “${badge.name}” badge! I ${detail}.`
    : `I ${detail} and earned the “${badge.name}” badge!`;
  // No social SDKs or page URLs. Handoff only the canonical public award.
  const url = 'https://mlsysbook.ai' + badge.path;
  const text = `${message}\n${subject}`;
  caption.value = `${text}\n${url}`;
  const [x, linkedIn] = dialog.querySelectorAll('a');
  x.href = 'https://x.com/intent/tweet?' + new URLSearchParams({text, url});
  linkedIn.href = 'https://www.linkedin.com/sharing/share-offsite/?' + new URLSearchParams({url});
  const preview = dialog.querySelector('details');
  preview.ontoggle = () => {
    if (!preview.open) return;
    caption.style.height = 'auto';
    caption.style.height = (caption.scrollHeight + caption.offsetHeight - caption.clientHeight) + 'px';
  };
  copyLink.onclick = async () => {
    try {
      await navigator.clipboard.writeText(url);
      status.textContent = 'Link copied.';
    } catch {
      const field = dialog.querySelector('.sq-link-field');
      field.value = url;
      field.hidden = false;
      field.focus();
      field.select();
      status.textContent = 'Copy the selected link manually.';
    }
  };
  copy.onclick = async () => {
    try {
      await navigator.clipboard.writeText(caption.value);
      status.textContent = 'Caption copied.';
    } catch {
      preview.open = true;
      caption.focus();
      caption.select();
      status.textContent = 'Copy the selected caption manually.';
    }
  };
  close.onclick = () => dialog.close();
  const trigger = document.activeElement;
  dialog.onclose = () => {
    dialog.remove();
    if (trigger?.isConnected) trigger.focus({preventScroll: true});
  };
  document.body.append(dialog);
  dialog.showModal();

  function unavailable() {
    canvas.hidden = true;
    canvas.style.display = 'none';
    dialog.querySelector('.sq-badge-note').textContent = 'X opens with your caption and link. LinkedIn opens with the link only.';
    status.textContent = 'Image unavailable. You can still copy the caption.';
  }
  try {
    drawCard(canvas, badge, volume, dialog.style.getPropertyValue('--badge-accent'));
    canvas.toBlob(blob => {
      if (!dialog.open) return;
      if (!blob) return unavailable();
      const filename = 'mlsysbook-' + volume + '-' + badge.name.toLowerCase().replace(/[^a-z0-9]+/g, '-') + '.png';
      download.disabled = false;
      download.onclick = () => {
        const a = document.createElement('a');
        a.download = filename;
        a.href = URL.createObjectURL(blob);
        a.click();
        setTimeout(() => URL.revokeObjectURL(a.href), 60000);
        status.textContent = 'Download requested. Copy the caption to go with your card.';
      };
      if (!navigator.share || !navigator.canShare) return;
      const data = {title, text: caption.value, files: [new File([blob], filename, {type: 'image/png'})]};
      try { if (!navigator.canShare(data)) return; }
      catch { return; }
      share.hidden = false;
      share.onclick = async () => {
        try { await navigator.share(data); }
        catch (error) {
          if (error.name !== 'AbortError') status.textContent = 'Could not share. Download the PNG and copy the caption instead.';
        }
      };
    });
  } catch { unavailable(); }
}
