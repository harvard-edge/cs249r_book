/* Original-artwork Explore mechanism. Shared player owns the pausable clock. */
(()=>{'use strict';
window.MLSysFigureLessons=window.MLSysFigureLessons||{};
window.MLSysFigureLessons["original-v3-ch01-execution-lifecycle"]=async(root,context)=>{
 if(!context.verifiedArtwork||!window.MLSysOriginalPlayer)throw Error('Verified original artwork and shared player required');
 const svg=context.verifiedArtwork.cloneNode(true),NS='http://www.w3.org/2000/svg';
 const vb=svg.viewBox.baseVal,W=vb.width,H=vb.height;
 if(!W||!H)throw Error('Original artwork viewBox required');
 root.classList.add("original-v3-ch01-execution-lifecycle");
 svg.setAttribute('role','img');svg.setAttribute('aria-label',"Why can a model proposal never execute or self-certify without runtime gates?");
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
 const steps=[
  {
    "label": "Assemble bounded context and invoke model",
    "description": "In phases 1 and 2, the runtime compiles state and budgets into a prompt and invokes the model, which emits an untrusted action proposal carrying zero execution authority."
  },
  {
    "label": "Authorize and execute the tool",
    "description": "The runtime checks the proposed call against the schema, policy, and grants. Only an authorized call reaches the tool. Phase 5 records what the runtime observes. A timeout leaves the external outcome unknown."
  },
  {
    "label": "Bypass phase 4 on rejected proposals",
    "description": "Consider a different proposal that names an out-of-scope file. Phase 3 rejects it. The red dashed arrow carries the error directly to phase 5, and the file stays untouched."
  },
  {
    "label": "Use the error on the next turn",
    "description": "The repair is incomplete and budget remains. Phase 6 takes the next-turn arrow back to phase 1. The runtime includes the rejection in the new context so the model can propose an in-scope edit."
  },
  {
    "label": "Pause in Wait without exiting",
    "description": "If the revised edit needs human approval, phase 3 pauses before dispatch. Phase 6 can also wait for a background job. In either case the runtime resumes when the decision or result arrives."
  },
  {
    "label": "Case A: Accept a verified repair",
    "description": "In this case the required regression test passes. Phase 5 records the result, and phase 6 accepts the repair because that evidence meets the completion contract."
  },
  {
    "label": "Case B: Stop with the repair unresolved",
    "description": "Consider the same repair with a different test outcome. The test runner times out and the remaining budget expires before the runtime can obtain a result. Phase 6 stops with the repair unresolved."
  }
];

 const phases=[[30,30,220,64,'#7C3AED'],[320,30,220,64,'#0284C7'],[610,30,220,64,'#7C3AED'],[610,250,220,64,'#D97706'],[320,250,220,64,'#7C3AED'],[30,250,220,64,'#7C3AED'],[170,126,220,48,'#64748b'],[30,370,190,54,'#16A34A'],[270,370,250,54,'#DC2626']];
 const hi=phases.map(([x,y,w,h,c])=>add('rect',{x:x-2.5,y:y-2.5,width:w+5,height:h+5,rx:6,fill:c,'fill-opacity':'.11',stroke:c,'stroke-width':2.2,visibility:'hidden'}));
 const tok=add('circle',{r:7,fill:'#7C3AED',stroke:'#fff','stroke-width':2,'data-motion-object':'true'});
 const tag=add('text',{x:700,y:402,'text-anchor':'middle','font-size':11,'font-weight':'700',fill:'#7C3AED',stroke:'#fff','stroke-width':3.5,'paint-order':'stroke'},'');
 const activeSet=[[0,1],[2,3,4],[2,4],[4,5,0],[2,6,5],[4,5,7],[5,8]];
 const segs=[
  [[140,62],[430,62]],
  [[540,62],[610,62],[740,62],[740,282],[540,282]],
  [[660,94],[660,200],[500,200],[500,250]],
  [[320,282],[250,282],[60,282],[60,94]],
  [[630,94],[630,150],[390,150]],
  [[320,282],[250,282],[125,282],[125,370]],
  [[235,314],[235,397],[270,397]]
 ];
 const cols=['#0284C7','#D97706','#DC2626','#7C3AED','#64748b','#16A34A','#DC2626'];
 const readouts=[
  'Phases 1 → 2: Runtime builds context → Model emits untrusted proposal (0 side effects)',
  'Phases 3 → 4 → 5: Runtime authorizes → Tool executes → Runtime logs outcome (timeout = unknown)',
  'Phase 3 → 5 exception: Rejected proposal skips Phase 4 completely; error recorded as observation',
  'Phases 5 → 6 → 1: Rejection recorded → repair still open → feedback included in next context',
  'Wait detour: Needs approval / async job pauses turn in Wait (resumes; not a terminal exit)',
  'Case A · Required test passed → completion contract met → accept repair',
  'Case B · Test result unknown + budget exhausted → stop with repair unresolved'
 ];
 function paint(from,to,p){
  const idx=p<1?from:to,moving=from!==to&&p<1;
  hi.forEach((el,k)=>el.setAttribute('visibility',activeSet[idx].includes(k)?'visible':'hidden'));
  const s=from!==to?segs[to]:segs[idx],q=from!==to?p:1,[x,y]=routePt(s,q);
  tok.setAttribute('visibility',moving?'visible':'hidden');
  tok.setAttribute('cx',x);tok.setAttribute('cy',y);tok.setAttribute('fill',cols[moving?to:idx]);
  tag.setAttribute('fill',cols[idx]);
  tag.textContent=['Proposal ≠ execution','Authorized → Phase 4 → Phase 5','Rejected: Phase 4 untouched','Next turn · Rejection in context','Paused in Wait (resumable)','Case A · Repair accepted','Case B · Repair unresolved'][idx];
  readout.textContent=readouts[idx];
  invariant.textContent='Tool execution in phase 4 requires runtime authorization in phase 3. The runtime records evidence in phase 5. In phase 6, it can accept the repair only if evidence independent of the model’s report meets the contract.';
  root.dataset.values=JSON.stringify({step:idx,phase_count:6,tool_touched:idx===1});
 }

 return window.MLSysOriginalPlayer.create({
  root,outer:context.outer,layout:'compact',
  title:"Why can a model proposal never execute or self-certify without runtime gates?",
  intro:"Follow the runtime from proposal to authorization, then compare how the same repair can end with a passing test or an unresolved timeout.",
  scope:"Each numbered box names a phase and the component responsible for it. The order shows dependencies between decisions without prescribing a schedule. The runtime handles phases 1, 3, 5, and 6. The model proposes a call in phase 2, and the tool executes it in phase 4 only with authorization.",
  steps,
  render(i,{stage,details}){if(!canvas.isConnected)stage.append(canvas);if(details&&!readout.isConnected)details.append(readout,invariant);root.dataset.sceneStep=String(i);paint(i,i,1);},
  transition({from,to,onFrame}){if(to!==from+1)return;onFrame(p=>{root.dataset.animationProgress=String(p);paint(from,to,p);});}
 });
};})();
