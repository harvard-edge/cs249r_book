(()=>{'use strict';const NAME="original-v3-intent-before-dispatch",NS='http://www.w3.org/2000/svg';const el=(tag,a={},text)=>{const n=document.createElementNS(NS,tag);for(const[k,v]of Object.entries(a))n.setAttribute(k,v);if(text!=null)n.textContent=text;return n};window.MLSysFigureLessons=window.MLSysFigureLessons||{};window.MLSysFigureLessons[NAME]=async(root,context)=>{if(!context.verifiedArtwork||!window.MLSysOriginalPlayer)throw Error('Verified artwork and original player required');const art=context.verifiedArtwork.cloneNode(true);art.classList.add(NAME+'-art');const all=[...art.querySelectorAll('*')],rects=[...art.querySelectorAll('rect')];const layer=el('g');art.append(layer);let attached=false;const proof=document.createElement('p');proof.className=NAME+'-proof';function attach(stage,details){if(!attached){stage.classList.add(NAME+'-stage');stage.tabIndex=0;stage.append(art);details.append(proof);
details.parentElement.querySelector('summary').textContent='Inspect the ordering';
formatEvents(root.querySelector('.mlsys-original-scope'));
attached=true}layer.replaceChildren();root.dataset.animationProgress='0'}function state(value){root.dataset.originalState=JSON.stringify(value)}function marker(x,y,label){const g=el('g',{'data-motion-object':'true'});g.append(el('rect',{x:-25,y:-10,width:50,height:20,rx:3,fill:'#fff7ed',stroke:'#c2410c'}),el('text',{'text-anchor':'middle',y:4,'font-size':11,fill:'#7c2d12'},label));g.setAttribute('transform',`translate(${x},${y})`);layer.append(g);return g}const TITLE="What does a durable intent establish after a crash?",INTRO="Follow one tool operation across the write-ahead log and durability barrier to see what crash recovery can conclude from surviving log evidence.",SCOPE="Write-ahead admission ordering (e_prop < e_auth < e_flush < a_ext < e_obs) and the worker and recovery bands below the timeline for operation test_r18. The intent becomes durable before the worker receives the acknowledgment. The dashed purple durability barrier separates local preparation (where the runtime can still withhold dispatch) from network release a_ext. Marker position indicates causal ordering, not wall-clock duration.",steps=[
{"label": "Proposal admitted", "description": "The worker validates the proposal and admits it with a budget reservation. If it crashes before the intent becomes durable, the complete log contains no intent for this attempt. The worker could not have dispatched the request."},
{"label": "Intent durable", "description": "The store makes ToolIntent durable before the acknowledgment reaches the worker. The worker has withheld dispatch. If it crashes now, the replacement sees the intent but cannot tell whether the worker sent the request. The test is in doubt."},
{"label": "Intent acknowledged", "description": "At e_flush, the worker receives acknowledgment that the ToolIntent record is durable under the declared failure domain, before the request crosses the dashed purple durability barrier. Neither receipt of the acknowledgment nor network release a_ext adds a separate log entry. The operation remains in doubt until the log contains adequate outcome evidence. Recovery withholds dependent work."},
{"label": "Request may have left", "description": "After a final check of the dispatch guards, the worker releases the request to the endpoint at a_ext. The intent alone leaves the external effect uncertain. A receipt can establish that the endpoint accepted the job. A pending status or a timeout leaves the outcome in doubt. The runtime withholds dependent work while it reconciles the outcome."},
{"label": "Outcome evidence recorded", "description": "At e_obs the runtime durably records evidence tied to this operation that establishes the required outcome under the endpoint contract. That evidence moves the operation into the green Established band. Settlement and continuation still require their own checks. This ordering costs every dispatch an acknowledgment wait, with a floor set by the failure domain and placement policy."}];

function formatEvents(paragraph) {
  if (!paragraph) return;
  const parts = paragraph.textContent.split(/\b(e_flush|a_ext|e_obs)\b/);
  if (parts.length === 1) return;
  for (let i = 1; i < parts.length; i += 2) {
    const [base, suffix] = parts[i].split('_');
    const symbol = document.createElement('span');
    const letter = document.createElement('i');
    const sub = document.createElement('sub');
    letter.textContent = base;
    sub.textContent = suffix;
    symbol.style.whiteSpace = 'nowrap';
    symbol.append(letter, sub);
    parts[i] = symbol;
  }
  paragraph.replaceChildren(...parts);
}

const events=rects.filter(n=>+n.getAttribute('y')===50);
const worker=rects.filter(n=>+n.getAttribute('y')===160);
const recovery=rects.filter(n=>+n.getAttribute('y')===216);
const xs=[201,259,317,433,549];
const eventIndex=[1,1,2,3,4];
let cursor;
function render(i,{stage,details}){attach(stage,details);(function(s){const vb=s.getAttribute('viewBox').trim().split(/[\s,]+/).map(Number),bg=[...s.children].find(n=>n.localName==='rect'&&n.getAttribute('fill')==='#ffffff'&&(+n.getAttribute('x')||0)===0&&(+n.getAttribute('y')||0)===0);if(bg){bg.setAttribute('y',String(vb[1]));bg.setAttribute('width',String(vb[2]));bg.setAttribute('height',String(vb[3]));}if(!s.querySelector('[data-mlsys-focus]')){const fg=document.createElementNS('http://www.w3.org/2000/svg','path');fg.setAttribute('d',`M${vb[0]+vb[2]*0.08},${vb[1]+vb[3]*0.08}h${vb[2]*0.84}v${vb[3]*0.84}h${-vb[2]*0.84}z`);fg.setAttribute('fill','none');fg.setAttribute('stroke','none');fg.setAttribute('data-mlsys-focus','');s.insertBefore(fg,s.lastElementChild||null);}})(art);events.forEach((n,j)=>{n.style.opacity=j<=eventIndex[i]?'1':'.25';n.setAttribute('stroke-width',j===eventIndex[i]&&i!==1?'3':'1.2')});
worker.forEach((n,j)=>n.style.opacity=j===(i<3?0:1)?'1':'.25');
recovery.forEach((n,j)=>n.style.opacity=j===(i===0?0:i===4?2:1)?'1':'.25');
cursor=marker(xs[i],145,'op');
proof.textContent=[
'Worker: dispatch withheld. Recovery: the complete authoritative log contains no intent for this attempt, so no request left. Fresh admission requires the current checks.',
'Worker: dispatch withheld while acknowledgment is pending. Recovery: the durable intent alone leaves dispatch unknown. Keep the reservation and withhold dependent work.',
'Position: e_flush (intent ack, left of durability barrier) | Crash recovery band: In doubt (red) | Log state: ToolIntent durable in failure domain | Continuation rule: durable intent != established external effect; withhold dependent work and keep reservation locked.',
'Position: a_ext (dispatch, right of durability barrier) | Crash recovery band: In doubt (red) | Log state: ToolIntent durable, e_obs absent | Continuation rule: request may have left over the network; forbid blind retry and reconcile using operation_id under the endpoint repeat contract.',
'Position: e_obs (evidence recorded) | Crash recovery band: Established (green) | Log state: durable, correlated evidence establishes the required outcome under the endpoint contract | Continuation rule: check settlement and dependent-work conditions.'
][i];
formatEvents(proof);
// The shared player writes the narration as plain text just after render returns.
queueMicrotask(() => formatEvents(root.querySelector('.mlsys-original-narration p')));
state({durable:i>=1,mayHaveDispatched:i>=3,established:i===4,dependentWork:i===4?'requires checks':'withheld'});stage.scrollLeft=stage.clientWidth>=540?0:Math.max(0,xs[i]*art.getBoundingClientRect().width/740-stage.clientWidth/2)}
function transition({from,to,onFrame}){proof.textContent='Operation advances toward '+steps[to].label.toLowerCase()+'. The destination condition applies only after that event completes.';onFrame(p=>{root.dataset.animationProgress=String(p);cursor.setAttribute('transform',`translate(${xs[from]+(xs[to]-xs[from])*p},145)`);})}

const player=window.MLSysOriginalPlayer.create({root,outer:context.outer,title:TITLE,intro:INTRO,layout:'compact',scope:SCOPE,steps,render,transition});return{pause:()=>player.pause(),destroy:()=>player.destroy()};};})();
