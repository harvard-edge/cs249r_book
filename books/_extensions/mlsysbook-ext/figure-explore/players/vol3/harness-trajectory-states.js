/* Original-artwork Explore mechanism. Shared player owns the pausable clock. */
(()=>{'use strict';
window.MLSysFigureLessons=window.MLSysFigureLessons||{};
window.MLSysFigureLessons["original-v3-harness-trajectory-states"]=async(root,context)=>{
 if(!context.verifiedArtwork||!window.MLSysOriginalPlayer)throw Error('Verified original artwork and shared player required');
 const svg=context.verifiedArtwork.cloneNode(true),NS='http://www.w3.org/2000/svg';
 const vb=svg.viewBox.baseVal,W=vb.width,H=vb.height;
 if(!W||!H)throw Error('Original artwork viewBox required');
 root.classList.add("original-v3-harness-trajectory-states");
 svg.setAttribute('role','img');svg.setAttribute('aria-label',"Why must approvals re-check dispatch guards and all exits traverse FINALIZING?");
 svg.querySelectorAll('text').forEach(n=>{const f=n.getAttribute('fill');if(f)n.style.setProperty('fill',f,'important');});
 const overlay=document.createElementNS(NS,'g');overlay.setAttribute('data-explore-overlay','');svg.append(overlay);
 const mk=(tag,attrs={},text)=>{const el=document.createElementNS(NS,tag);for(const[k,v]of Object.entries(attrs))el.setAttribute(k,String(v));if(text!=null)el.textContent=text;if(tag==='text'&&attrs.fill)el.style.setProperty('fill',String(attrs.fill),'important');return el;};
 const add=(tag,attrs={},text)=>{const el=mk(tag,attrs,text);overlay.append(el);return el;};
 add('path',{d:`M${(vb.x+W*.08).toFixed(1)},${(vb.y+H*.08).toFixed(1)}h${(W*.84).toFixed(1)}v${(H*.84).toFixed(1)}h-${(W*.84).toFixed(1)}z`,fill:'none',stroke:'none','data-mlsys-focus':''});
 const lerp=(a,b,t)=>a+(b-a)*t;
 const routePt=(pts,p)=>{if(pts.length===1)return pts[0];const lens=pts.slice(1).map((b,i)=>Math.hypot(b[0]-pts[i][0],b[1]-pts[i][1]));const tot=lens.reduce((s,x)=>s+x,0)||1;let rem=Math.max(0,Math.min(1,p))*tot,j=0;while(j<lens.length-1&&rem>lens[j]){rem-=lens[j];j++;}const q=lens[j]?rem/lens[j]:1;return[lerp(pts[j][0],pts[j+1][0],q),lerp(pts[j][1],pts[j+1][1],q)];};
 const canvas=document.createElement('div');canvas.className='mlsys-exp-canvas';canvas.tabIndex=0;canvas.setAttribute('aria-label','Original chapter diagram with synchronized state overlay.');canvas.append(svg);
 const readout=document.createElement('p');readout.className='mlsys-exp-readout';
 const invariant=document.createElement('p');invariant.className='mlsys-exp-invariant';
 const steps=[{"label": "Cycle READY → CALLING_MODEL → WAITING_TOOL → READY", "description": "The harness reserves a model call. CALLING_MODEL can return directly to READY if the reply contains no action or is not completed. After the harness admits a tool call, the trajectory stays in WAITING_TOOL until the wait policy is met, then returns to READY."}, {"label": "Hold proposals for review in AWAITING_APPROVAL", "description": "When policy requires human review, the harness holds the proposal in AWAITING_APPROVAL. After approval, the trajectory enters WAITING_TOOL only if the dispatch guards still pass. The guards are checked again because credentials, budget, or control holds can change while the proposal waits."}, {"label": "Return denied or stale approvals to READY", "description": "If approval is denied, expires, or becomes stale, the harness withholds the call. If the trajectory may continue, it returns to READY with a refusal observation."}, {"label": "Pause while a remote test runs", "description": "A pause request arrives in WAITING_TOOL while test_r18 is running. The harness holds new admissions and withdraws the local wait, then passes through READY into PAUSED. The operation table continues to track the remote test and its reservation. A late result or usage report can update that table while the trajectory stays PAUSED."}, {"label": "Drain obligations in FINALIZING", "description": "A cancellation can arrive while the trajectory is paused. The dashed purple edge from the live states leads to FINALIZING. The harness stops new admissions and settles or transfers outstanding work before recording a terminal outcome."}, {"label": "Settle in 1 of 3 absorbing outcomes", "description": "Only after FINALIZING resolves or transfers remaining duties does the trajectory enter 1 of the 3 double-bordered absorbing states: COMPLETED, FAILED, or CANCELED. A canceled run therefore reaches CANCELED only after test_r18 and its reservation are settled or transferred, so a stop request may not end the trajectory at once."}];

 // Style the cloned outer rectangles so only terminal states retain an inner border.
 const stBoxes=[
  [70,180,'#caccd0','#0f172a'],[330,180,'#afdaf2','#0284C7'],[70,310,'#f6d89d','#D97706'],
  [330,310,'#f7deb9','#D97706'],[70,60,'#d7dde3','#64748b'],[580,180,'#d9c2fb','#7C3AED'],
  [620,270,'#ddf0e7','#16A34A'],[620,330,'#facbcb','#DC2626'],[620,390,'#e6eaee','#64748b']
 ];
 const hi=stBoxes.map(([x,y,fill,stroke],k)=>{
  const box=svg.querySelector(`rect[x="${x}"][y="${y}"]`);
  return on=>Object.assign(box.style,{fill:on?fill:'',stroke:on?stroke:'',strokeWidth:on?(k<6?'3.5':'2.3'):''});
 });
 const cursor=add('circle',{r:7,fill:'#7C3AED',stroke:'#fff','stroke-width':2,'data-motion-object':'true'});
 const note=add('text',{x:270,y:462,'text-anchor':'middle','font-size':11,'font-weight':'700',fill:'#7C3AED',stroke:'#fff','stroke-width':3.5,'paint-order':'stroke'},'');
 const active=[[0,1,2],[1,3,2],[3,0],[2,0,4],[5],[5,6,7,8]];
 const paths=[
  [[150,205],[410,205],...Array.from(svg.querySelector('polyline[stroke="#0f172a"]').points,({x,y})=>[x,y]),[150,335],[150,205]],
  [[450,230],[450,310],[450,350],[232,350]],
  [[410,360],[410,390],[40,390],[40,207],[68,207]],
  [[150,335],[110,310],[110,230],[150,205],[130,180],[130,112],[150,85]],
  [[520,60],[660,60],[660,178]],
  [[600,230],[600,295],[618,295]]
 ];
 const cols=['#0284C7','#D97706','#DC2626','#64748b','#7C3AED','#16A34A'];
 const readouts=[
  'Ordinary turn loop: READY (guards pass) → CALLING_MODEL → WAITING_TOOL → READY',
  'Approval detour: CALLING_MODEL → AWAITING_APPROVAL → approved + fresh guards pass → WAITING_TOOL',
  'Refusal loopback: denied, expired, or stale approval → refused observation → READY (0 tool calls)',
  'WAITING_TOOL → READY → PAUSED under one admission hold. The existing test remains owned and can settle while continuation is paused.',
  'Any live exit → FINALIZING · admission stops while the harness settles or transfers outstanding duties',
  'Absorbing terminal states (3): COMPLETED, FAILED, or CANCELED entered only from FINALIZING'
 ];
 function paint(from,to,p){
  const idx=p<1?from:to,moving=from!==to&&p<1;
  hi.forEach((highlight,k)=>highlight(active[idx].includes(k)));
  note.toggleAttribute('data-mlsys-keep',idx===0);
  const r=from!==to?paths[to]:paths[idx],q=from!==to?p:1,[x,y]=routePt(r,q);
  cursor.setAttribute('visibility',moving?'visible':'hidden');
  cursor.setAttribute('cx',x);cursor.setAttribute('cy',y);cursor.setAttribute('fill',cols[moving?to:idx]);
  note.setAttribute('fill',cols[idx]);
  note.textContent=moving&&to===3?'Admission held · test_r18 tracked':['Ordinary cycle','Approval + re-verified guards','Refused observation returns to READY','Continuation paused · test_r18 tracked','FINALIZING drains open duties','3 absorbing terminal outcomes'][idx];
  readout.textContent=moving&&to===3?'Pause requested during WAITING_TOOL. New admissions are held while the continuation leaves its local wait.':readouts[idx];
  invariant.textContent='Harness invariant: approval alone never bypasses dispatch guards, and no trajectory reaches a terminal state without FINALIZING.';
  root.dataset.values=JSON.stringify({step:idx,live_states:5,terminal_states:3});
 }

 return window.MLSysOriginalPlayer.create({
  root,outer:context.outer,layout:'compact',
  title:"Why must approvals re-check dispatch guards and all exits traverse FINALIZING?",
  intro:"Step through the five live harness states, approval guard detour, and FINALIZING drain into the 3 absorbing terminal outcomes.",
  scope:"Agent harness trajectory state machine: 5 live states (READY, PAUSED, CALLING_MODEL, WAITING_TOOL, AWAITING_APPROVAL), mandatory drain state FINALIZING, and 3 double-bordered absorbing states (COMPLETED, FAILED, CANCELED).",
  steps,
  render(i,{stage,details}){if(!canvas.isConnected)stage.append(canvas);if(details&&!readout.isConnected)details.append(readout,invariant);root.dataset.sceneStep=String(i);paint(i,i,1);
   const centerX=[270, 405, 150, 150, 660, 700][i];
   canvas.scrollLeft=i===0?0:centerX*svg.getBoundingClientRect().width/W-canvas.clientWidth/2;
  },
  transition({from,to,onFrame}){if(to!==from+1)return;onFrame(p=>{root.dataset.animationProgress=String(p);paint(from,to,p);});}
 });
};})();
