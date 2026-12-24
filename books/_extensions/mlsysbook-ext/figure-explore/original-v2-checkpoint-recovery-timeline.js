/* Original recovery timeline: progress, durable saves, failure rollback. */
(()=>{'use strict';window.MLSysFigureLessons=window.MLSysFigureLessons||{};window.MLSysFigureLessons['original-v2-checkpoint-recovery-timeline']=async(root,context)=>{
if(!context.verifiedArtwork||!window.MLSysOriginalPlayer)throw Error('Verified original timeline required');root.classList.add('original-v2-checkpoint-recovery-timeline');const NS='http://www.w3.org/2000/svg',art=context.verifiedArtwork.cloneNode(true),make=(tag,attrs={},text)=>{const e=document.createElementNS(NS,tag);Object.entries(attrs).forEach(([k,v])=>e.setAttribute(k,v));if(text!=null)e.textContent=text;return e;};
const steps=[{"label": "Compute before save", "description": "Live progress rises during the first blue compute interval (T_ckpt) as the orange marker climbs the progress curve. Because no save has completed yet, durable progress remains at the previous committed state."}, {"label": "Complete first save", "description": "Training pauses across the first green save barrier (T_write), keeping the progress curve flat while state flushes to storage. Completing the write publishes the first green durable restore point."}, {"label": "Compute the next interval", "description": "Productive compute resumes across the second blue interval (T_ckpt), lifting live progress above the first green dot while the durable restore point stays anchored at the first completed save."}, {"label": "Complete second save", "description": "The second save completes while training is paused. Its green dot marks the latest progress the job can restore if it fails during the next compute interval."}, {"label": "Accumulate unsaved progress", "description": "Below the hatched block, live progress rises above the second green dot. The checkpoint still holds only the progress at that dot."}, {"label": "Failure rolls back progress", "description": "At failure, the orange marker drops to the height of the second green dot. The job must repeat the compute between that save and the failure."}, {"label": "Recover without progress", "description": "During the red recover block (T_recovery), scheduling, checkpoint loading, and warmup hold the progress line flat at the second durable level before training can restart."}, {"label": "Resume productive compute", "description": "Compute resumes from the restored level. The job first repeats the lost work. Only after the curve passes its pre-failure height has training made new progress. The failure therefore costs the rework since the last save plus the recovery time."}];const points=[[170,182],[200,182],[330,156],[360,156],[450,138],[450,156],[522,156],[644,131.6]];const start=[40,208];const trace = make('g', {'data-progress-line': 'true'});
const segments = points.map((end, index) => {
  const [x, y] = index === 0 ? start : points[index - 1];
  const segment = make('line', {x1: x, y1: y, x2: end[0], y2: end[1],
    stroke: index === 4 || index === 5 ? '#dc2626' : '#1F407A', 'stroke-width': 3});
  if (index === 5) segment.setAttribute('stroke-dasharray', '3,2');
  trace.append(segment);
  return segment;
});
const dot = make('circle', {r: 5, fill: '#d97706', stroke: '#7c2d12', 'data-motion-object': 'true'});
const overlay = make('g');
function styleLiveMarker(atSave) {
  dot.setAttribute('r', atSave ? '6' : '5');
  dot.setAttribute('fill', atSave ? 'none' : '#d97706');
  dot.setAttribute('stroke', atSave ? '#d97706' : '#7c2d12');
  dot.setAttribute('stroke-width', atSave ? '2' : '1');
}
const durableDots = [...art.querySelectorAll('circle')];
const durableLabel = art.querySelector('text[x="208"]');
const durableLevel = art.querySelector('line[x1="360"][x2="450"][stroke-dasharray]');
const failureMarks = art.querySelectorAll('polygon[points^="445,"],line[x1="451"],text[x="458"]');
art.insertBefore(trace, durableDots[0]);
art.append(dot, overlay);
// Preserve the complete drawing as pale reference; the strong trace is the
// current execution, with geometry taken directly from the original graph.
for(const node of art.querySelectorAll('polyline,line,polygon')){if(node.closest('[data-progress-line],defs'))continue;const y=+(node.getAttribute('y1')||0);if(node.tagName==='polyline'||y>=130&&y<210)node.style.opacity='.18';}
const source=document.createElement('div');source.className='v2b-source';source.tabIndex=0;source.setAttribute('aria-label','Original recovery timeline with live progress trace; scroll horizontally to inspect');source.append(art);const readout=document.createElement('p');readout.className='v2b-invariant';let mounted=false;
function traceTo(index, point = points[index]) {
  for (let i = 0; i < segments.length; i++) {
    const segment = segments[i];
    segment.setAttribute('visibility', i <= index ? 'visible' : 'hidden');
    const end = i === index ? point : points[i];
    segment.setAttribute('x2', end[0]);
    segment.setAttribute('y2', end[1]);
  }
}
const phases = [
  'T_ckpt (compute 1)', 'T_write (save 1)', 'T_ckpt (compute 2)', 'T_write (save 2)',
  'rework (unsaved compute)', 'failure rollback', 'T_recovery (restart + load + warmup)', 'resumed compute'
];
const liveProgress = [
  'computed, unsaved', 'first save completed', 'advancing beyond first save', 'second save completed',
  'beyond last save, unsaved', 'rolled back to second save', 'recovering at second-save level', 'advancing beyond second save'
];
// The shared player writes plain text after render, including the live announcement.
function formatTimes() {
  for (const node of root.querySelectorAll('.mlsys-original-narration p, .mlsys-original-sr[aria-live], .mlsys-original-scope, .v2b-invariant')) {
    const parts = node.textContent.split(/\bT_(ckpt|write|recovery)\b/);
    if (parts.length === 1) continue;
    node.replaceChildren(parts[0]);
    for (let i = 1; i < parts.length; i += 2) {
      const sub = document.createElement('sub');
      sub.textContent = parts[i];
      node.append('T', sub, parts[i + 1]);
    }
  }
}
function state(index) {
  overlay.replaceChildren();
  const durable = index >= 3 ? 'second' : index >= 1 ? 'first' : 'previous';
  art.dataset.liveState = String(index);
  art.dataset.durableCheckpoint = durable;
  art.dataset.failed = String(index >= 5);
  traceTo(index);
  const [x, y] = points[index];
  styleLiveMarker(index === 1 || index === 3);
  dot.setAttribute('cx', x);
  dot.setAttribute('cy', y);
  dot.dataset.progressLevel = ['pre-save', 'first-durable-level', 'unsaved', 'second-durable-level',
    'unsaved', 'second-durable-level', 'second-durable-level', 'unsaved'][index];
  for (const mark of failureMarks) mark.style.opacity = index >= 5 ? '1' : '.18';
  for (const rect of art.querySelectorAll('rect[y="40"],rect[y="48"]')) {
    rect.style.opacity = Number(rect.getAttribute('x')) < x ? '1' : '.15';
  }
  for (const label of art.querySelectorAll('text')) {
    const labelY = Number(label.getAttribute('y')), labelX = Number(label.getAttribute('x'));
    if (labelY >= 30 && labelY <= 65 && labelX > 0) label.style.opacity = labelX <= x ? '1' : '.15';
  }
  const dropLine = art.querySelector('line[x1="450"][y1="138.0"]');
  dropLine.style.opacity = index >= 5 ? '1' : '.18';
  if (index === 5) overlay.append(make('circle', {cx: x, cy: y, r: 9, fill: 'none', stroke: '#dc2626', 'stroke-width': 2}));
  durableDots.forEach((circle, i) => { circle.style.opacity = index >= (i === 0 ? 1 : 3) ? '1' : '.12'; });
  durableLabel.style.opacity = durableDots[0].style.opacity;
  durableLevel.style.opacity = index >= 4 ? '1' : '.18';
  const checkpoint = durable === 'previous' ? 'previous committed state' : durable + ' completed save';
  readout.textContent = `Phase: ${phases[index]} · Live: ${liveProgress[index]} · Durable: ${checkpoint}. Each save costs T_write. A failure costs rework + T_recovery.`;
  queueMicrotask(formatTimes);
  root.dataset.state = String(index);
  root.dataset.animationProgress = '1';
}
(function(){const vb=art.getAttribute('viewBox').trim().split(/[\s,]+/).map(Number),fg=document.createElementNS('http://www.w3.org/2000/svg','path');fg.setAttribute('d',`M${vb[0]+vb[2]*0.08},${vb[1]+vb[3]*0.08}h${vb[2]*0.84}v${vb[3]*0.84}h${-vb[2]*0.84}z`);fg.setAttribute('fill','none');fg.setAttribute('stroke','none');fg.setAttribute('data-mlsys-focus','');art.append(fg);})();const player=window.MLSysOriginalPlayer.create({root,outer:context.outer,layout:'compact',title:'Why does failure cost both rework and recovery?',intro:'Trace how two completed saves advance durable progress before a failure discards unsaved progress and pauses training through recovery.',scope:'Schematic checkpoint-recovery timeline with two completed saves (T_write) across compute intervals (T_ckpt), followed by a mid-interval failure that charges both lost unsaved progress (rework) and restart latency (T_recovery). Progress is schematic; pale trace segments show reference history and future.',steps,render(index,{stage,details}){if(!mounted){stage.append(source);details.append(readout);mounted=true;}state(index);const scale=art.getBoundingClientRect().width/680;source.scrollLeft=index===7?source.scrollWidth:Math.max(0,points[index][0]*scale-source.clientWidth/2);},transition({from,to,onFrame}){if(to!==from+1)return;const a=points[from],b=points[to];styleLiveMarker(false);onFrame(p=>{root.dataset.animationProgress=String(p);const q=[a[0]+(b[0]-a[0])*p,a[1]+(b[1]-a[1])*p];traceTo(to, q);dot.setAttribute('cx',q[0]);dot.setAttribute('cy',q[1]);source.scrollLeft=Math.max(0,q[0]*art.getBoundingClientRect().width/680-source.clientWidth/2);dot.dataset.progressLevel=to===5?'rollback-pending':'operation-pending';});}});return{pause:()=>player.pause(),destroy:()=>player.destroy()};};})();
