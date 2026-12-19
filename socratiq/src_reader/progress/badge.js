import {drawMedal} from './medals.js';

// Only the public volume and earned badge leave the page. Never use location.href,
// a stored profile, quiz answers, or an external image service to draw the card.
const accents = {vol1: '#8e1537', vol2: '#1f407a', vol3: '#581c87', vol4: '#065f46'};

const milestones = {
  'First page': 'Marked my first section as read',
  'Curious': 'Tried my first self-check',
  'On a roll': 'Kept a three-day study streak',
  'In practice': 'Practiced ten different questions',
  'Second look': 'Came back for a successful recheck',
  'Spaced out': 'Practiced on four different days',
  'Connections': 'Practiced across three chapters',
  'Comeback': 'Completed rechecks on three different days',
  'Deep practice': 'Practiced 25 different questions',
};

const bookTitle = 'Machine Learning Systems';
const volumeNumber = volume => ({vol1: 'I', vol2: 'II', vol3: 'III', vol4: 'IV'}[volume] || volume.slice(3));

function drawCard(canvas, badge, volume, accent) {
  const ctx = canvas.getContext('2d');
  const gold = '#ffdb89', ivory = '#fff9eb';
  const wash = ctx.createLinearGradient(0, 0, 1200, 630);
  wash.addColorStop(0, '#151723');
  wash.addColorStop(1, accent);
  ctx.fillStyle = wash;
  ctx.fillRect(0, 0, 1200, 630);
  ctx.strokeStyle = '#ffffff55';
  ctx.lineWidth = 2;
  ctx.strokeRect(36, 36, 1128, 558);
  ctx.fillStyle = gold;
  ctx.fillRect(90, 153, 74, 4);

  ctx.save();
  ctx.translate(902, 315);
  function disc(radius, color) {
    ctx.fillStyle = color;
    ctx.beginPath();
    ctx.arc(0, 0, radius, 0, 2 * Math.PI);
    ctx.fill();
  }
  for (let i = 0; i < 72; i++) {
    ctx.rotate(Math.PI / 36);
    ctx.fillStyle = i % 3 ? '#ffdb8977' : gold;
    ctx.fillRect(-1, 180, 2, i % 3 ? 15 : 39);
  }
  disc(166, gold);
  disc(161, accent);
  disc(151, gold);
  disc(148, '#191924');
  drawMedal(ctx, badge.name, gold, ivory);
  ctx.restore();

  function line(text, font, y, color = ivory) {
    ctx.fillStyle = color;
    ctx.font = font;
    // Scale type uniformly so a longer title never distorts the letterforms.
    const scale = Math.min(1, 565 / ctx.measureText(text).width);
    ctx.save();
    ctx.translate(90, y);
    ctx.scale(scale, scale);
    ctx.fillText(text, 0, 0);
    ctx.restore();
  }
  line(bookTitle, 'bold 30px system-ui', 117);
  line('BADGE EARNED     ·     VOLUME ' + volumeNumber(volume), 'bold 22px system-ui', 235, gold);
  line(badge.name, 'bold 92px Georgia, serif', 340);
  line(milestones[badge.name], '31px system-ui', 413);
  line('mlsysbook.ai/' + volume + '/', '25px system-ui', 538, gold);
}

export function showBadge(badge, volume) {
  if (badge?.earned !== true || !Object.hasOwn(milestones, badge.name) || !/^vol[1-9]\d*$/.test(volume)) return;
  const dialog = document.createElement('dialog');
  dialog.className = 'sq-badge';
  dialog.setAttribute('data-sq-ui', '');
  dialog.setAttribute('data-socratiq-ignore', '');
  dialog.setAttribute('aria-label', 'Share badge');
  dialog.style.setProperty('--badge-accent', accents[volume] || '#343551');
  dialog.innerHTML = `
    <style>
      dialog.sq-badge {color-scheme:light;color:#19243a;background:white;font:15px/1.5 system-ui;
        width:min(650px,94vw);max-height:90dvh;margin:auto;padding:clamp(14px,4vw,24px);box-sizing:border-box;
        border:0;border-radius:16px;box-shadow:0 10px 44px #14122038;overflow:auto}
      .sq-badge::backdrop {background:#14122088}
      .sq-badge canvas {display:block;width:100%;height:auto;border-radius:8px;margin:12px 0}
      .sq-badge div {display:flex;align-items:center;flex-wrap:wrap;gap:8px}
      .sq-badge .sq-badge-actions button {flex:1 1 auto}
      .sq-badge button[hidden] {display:none}
      .sq-badge .sq-badge-note {display:block;color:#4e5a6d;font:14px/1.45 system-ui;margin-bottom:14px}
      .sq-badge strong {font-size:20px;margin-right:auto}
      .sq-badge label {display:block;font:600 14px system-ui}
      .sq-badge textarea {display:block;box-sizing:border-box;width:100%;margin:6px 0 16px;padding:10px;
        color:#19243a;background:#f8f8fa;border:1px solid #bebcc6;border-radius:8px;font:16px/1.45 system-ui}
      .sq-badge button {cursor:pointer;border:1px solid #b4b2bb;background:white;color:#19243a;
        padding:8px 14px;border-radius:8px;min-height:44px;font:600 15px system-ui}
      .sq-badge button:focus-visible,.sq-badge textarea:focus-visible {outline:3px solid var(--badge-accent);outline-offset:2px}
      .sq-badge button:enabled:hover {background:#f4f4fa}
      .sq-badge button[data-primary]:enabled {background:var(--badge-accent);color:white;border-color:transparent}
      .sq-badge button:disabled {opacity:.6;cursor:default}
      .sq-badge [role=status]:not(:empty) {display:block;margin-top:12px}
    </style>
    <div><strong>Share badge</strong><button type="button" autofocus>Close</button></div>
    <canvas width="1200" height="630" role="img"></canvas>
    <span class="sq-badge-note">Only your badge and book volume appear on the card. You choose where to share it.</span>
    <label>Caption<textarea readonly rows="3"></textarea></label>
    <div class="sq-badge-actions"><button type="button" data-primary disabled>Download PNG</button>
    <button type="button">Copy caption</button>
    <button type="button" hidden>Share</button></div>
    <span role="status"></span>`;
  const [close, download, copy, share] = dialog.querySelectorAll('button');
  const caption = dialog.querySelector('textarea');
  const status = dialog.querySelector('[role=status]');
  const canvas = dialog.querySelector('canvas');
  const book = bookTitle + ', Volume ' + volumeNumber(volume);
  const title = badge.name + ' · ' + book;
  canvas.setAttribute('aria-label', title + '. ' + (milestones[badge.name]));
  // A badge can be shared from a different chapter days after it was earned.
  // The public volume is the stable destination for these milestones.
  const action = milestones[badge.name];
  caption.value = `I ${action[0].toLowerCase()}${action.slice(1)} and earned the “${badge.name}” badge!\n${book}\nhttps://mlsysbook.ai/${volume}/`;
  copy.onclick = async () => {
    try {
      await navigator.clipboard.writeText(caption.value);
      status.textContent = 'Caption copied.';
    } catch {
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
  // Size to the actual wrapped caption, including the public link on phones.
  caption.style.height = 'auto';
  caption.style.height = (caption.scrollHeight + caption.offsetHeight - caption.clientHeight) + 'px';

  function unavailable() {
    canvas.hidden = true;
    canvas.style.display = 'none';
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
