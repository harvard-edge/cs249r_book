/* Original-artwork mechanism. Shared player owns the pausable clock. */
(() => {'use strict';
window.MLSysFigureLessons=window.MLSysFigureLessons||{};
window.MLSysFigureLessons["original-v4-14-authority-handshake-fsm"]=async(root,context)=>{
 if(!context.verifiedArtwork||!window.MLSysOriginalPlayer)throw Error('Verified original artwork and shared player required');
 const svg=context.verifiedArtwork.cloneNode(true),ns='http://www.w3.org/2000/svg';
 const originalView=svg.getAttribute('viewBox');if(originalView!=="0 0 680 392")throw Error('Original geometry changed; retain Diagram for review');
 root.classList.add("mlsys-original-v4-14-authority-handshake-fsm");
 const canvas=document.createElement('div');canvas.className='v4b-canvas';canvas.tabIndex=0;canvas.setAttribute('aria-label','Original artwork. Scroll to inspect; Expand opens a larger view.');canvas.append(svg);
 svg.setAttribute('role','img');svg.setAttribute('aria-label',"When does the proposal token change owner?");
 const overlay=document.createElementNS(ns,'g');svg.append(overlay);{const vb=svg.viewBox.baseVal,_fg=document.createElementNS(ns,'path');_fg.setAttribute('d',`M${(vb.x+vb.width*.08).toFixed(1)},${(vb.y+vb.height*.08).toFixed(1)}h${(vb.width*.84).toFixed(1)}v${(vb.height*.84).toFixed(1)}h-${(vb.width*.84).toFixed(1)}z`);_fg.setAttribute('fill','none');_fg.setAttribute('stroke','none');_fg.setAttribute('data-mlsys-focus','');overlay.append(_fg);}
 const add=(tag,attrs={},text)=>{const el=document.createElementNS(ns,tag);for(const[k,v]of Object.entries(attrs))el.setAttribute(k,String(v));if(text!=null)el.textContent=text;overlay.append(el);return el;};
 const readout=document.createElement('p');readout.className='v4b-readout';readout.setAttribute('aria-live','off');
 const equation=document.createElement('p');equation.className='v4b-equation';
 const note=document.createElement('p');note.className='v4b-note';note.textContent='Scroll the original artwork to inspect labels, or use Expand. Playback duration is illustrative.';
 const width=+originalView.split(' ')[2],height=+originalView.split(' ')[3];
 // Keep the endpoint in view when Expand or rotation changes the artwork scale.
 // Scrolling alone does not trigger this observer, so manual inspection persists.
 let focus=null,resizeFrame=0,disposed=false;
 function recenter(){if(!focus||disposed)return;const scale=svg.getBoundingClientRect().width/width;canvas.scrollLeft=canvas.scrollWidth>canvas.clientWidth+2?Math.max(0,focus[0]*scale-canvas.clientWidth/2):0;canvas.scrollTop=canvas.scrollHeight>canvas.clientHeight+2?Math.max(0,focus[1]*scale-canvas.clientHeight/2):0;}
 function follow(x,y){focus=[x,y];recenter();}
 const cameraResize=typeof ResizeObserver==='function'?new ResizeObserver(()=>{if(!disposed&&!resizeFrame)resizeFrame=requestAnimationFrame(()=>{resizeFrame=0;recenter();});}):null;
 cameraResize?.observe(canvas);cameraResize?.observe(svg);
 function mount(stage,details){if(!canvas.isConnected)stage.append(canvas,note);if(!readout.isConnected)details.append(readout,equation);}
 function dot(x,y,color='#007A87',r=5){return add('circle',{cx:x,cy:y,r,fill:color,stroke:'#fff','stroke-width':r/3,'data-motion-object':'true'});}
 function route(token,points,p){const lens=points.slice(1).map((b,i)=>Math.hypot(b[0]-points[i][0],b[1]-points[i][1]));let rem=p*lens.reduce((a,b)=>a+b,0),j=0;while(j<lens.length-1&&rem>lens[j]){rem-=lens[j];j++;}const q=lens[j]?rem/lens[j]:1,a=points[j],b=points[j+1];token.setAttribute('cx',a[0]+(b[0]-a[0])*q);token.setAttribute('cy',a[1]+(b[1]-a[1])*q);}
 
 const rects=[...svg.querySelectorAll('rect')];const box=(x,y)=>rects.find(e=>+e.getAttribute('x')===x&&+e.getAttribute('y')===y);
 const stateBoxes={AUTO:box(40,70),PEND:box(265,70),BLEND:box(490,70),MAN:box(490,190),FALLBACK:box(265,190),PROTECTIVE:box(265,318)};
 if(Object.values(stateBoxes).some(x=>!x))throw Error('Authority-state objects changed');
 const token=dot(115,99,'#1A4D3E',5);
 const coords={AUTO:[52,82],PEND:[277,82],BLEND:[502,82],MAN:[502,202],FALLBACK:[277,202],PROTECTIVE:[277,330]};
 const states=['AUTO','PEND','PEND','BLEND','BLEND','MAN','FALLBACK','FALLBACK','AUTO','PROTECTIVE'];
 const authority={
  AUTO:{proposer:'policy',controller:'local enforcer'},
  PEND:{proposer:'policy',controller:'local enforcer'},
  BLEND:{proposer:'none',controller:'enforcer blend profile'},
  MAN:{proposer:'operator',controller:'local enforcer'},
  FALLBACK:{proposer:'none',controller:'validated local hold or stop'},
  PROTECTIVE:{proposer:'none',controller:'independent protective circuit'}
 };
 const steps=[
 ['Autonomous proposal token','In the AUTO state (the 1st of the 6 authority states), the learned policy holds the active proposal token on this channel while the permission gate still screens every candidate command before actuation.'],
 ['Request handover; start the timer','When a handover request arrives, the channel enters Handover-Pending and starts the confirmation timer, yet the policy retains the active proposal token because a request alone never transfers control.'],
 ['Acknowledge; await local commit','Inside PEND, receiving operator ACK verifies fresh state, a feasible target, and stopping reserve, but before the local commit tick fires the policy proposal token remains active so the channel never enters an unowned gap.'],
 ['Commit on one control tick','On the synchronous commit tick, the channel transitions from PEND to BLEND (normalized progress 0.00), revoking the policy proposal token and transferring sole profile ownership to the local enforcer between latched endpoints.'],
 ['Evolve the enforcer-owned profile','At normalized blend progress 0.50 inside BLEND, the enforcer drives the green progress bar between fixed checked endpoints; neither the revoked policy nor unscreened live manual inputs can write this transition profile directly.'],
 ['Complete with a live manual lease','When the blend reaches normalized progress 1.00 with a valid manual lease, the channel enters MAN (Human-Manual), where the operator holds the proposal token and pass through the permission gate while the policy token stays revoked.'],
 ['Manual lease lapses; fallback owns the channel','If the operator lease or heartbeat lapses, the channel enters Fallback, revokes the manual token, and executes its validated local hold or stop without waiting for network consensus.'],
 ['Remain in fallback while moving','While the machine is still moving or a fault remains active in FALLBACK, any reset request is rejected by the transition guard; no edge permits jumping from FALLBACK directly back to MAN.'],
 ['Reset from rest and re-admit','Once standstill is verified, faults are cleared, and a fresh authenticated re-admission handshake completes, the channel follows the dashed FALLBACK → AUTO reset edge and the policy regains its proposal token.'],
 ['Hardwired input preempts every protocol state','At any instant across all 6 states, a hardwired E-stop or protective interlock preempts the software protocol and places the channel in PROTECTIVE. The independent safety circuit commands the validated protective response. No proposer holds a token.']
 ].map(([label,description])=>({label,description}));
 const paths={1:[[190,90],[263,90]],3:[[415,90],[488,90]],5:[[610,128],[610,188]],6:[[490,222],[417,222]],8:[[265,238],[80,238],[80,130]],9:[[340,282],[340,316]]};
 const bar=add('rect',{x:500,y:122,width:0,height:3,fill:'#1A4D3E','data-motion-object':'true'});
 const badgeGroup=add('g',{'data-step-callout':'true'});
 function frame(i){const state=states[i];for(const[k,b]of Object.entries(stateBoxes)){b.classList.toggle('v4b-active',k===state);b.style.opacity=k===state?'1':'.65';}
  token.setAttribute('cx',coords[state][0]);token.setAttribute('cy',coords[state][1]);bar.setAttribute('width',i>=5&&i<9?130:i===4?65:0);
  badgeGroup.replaceChildren();
  if(i===2){
   const r=document.createElementNS(ns,'rect');for(const[k,v]of Object.entries({x:382,y:42,width:135,height:24,rx:4,fill:'#e6f6f8',stroke:'#007A87','stroke-width':1.8}))r.setAttribute(k,String(v));
   const t=document.createElementNS(ns,'text');for(const[k,v]of Object.entries({x:449.5,y:58,'text-anchor':'middle','font-size':9.5,'font-weight':700,fill:'#007A87'}))t.setAttribute(k,String(v));t.textContent='ACK verified · awaiting tick';
   badgeGroup.append(r,t);
  } else if(i===7){
   const r=document.createElementNS(ns,'rect');for(const[k,v]of Object.entries({x:92,y:218,width:176,height:24,rx:4,fill:'#fff5f5',stroke:'#A51C30','stroke-width':1.8}))r.setAttribute(k,String(v));
   const t=document.createElementNS(ns,'text');for(const[k,v]of Object.entries({x:180,y:234,'text-anchor':'middle','font-size':9.5,'font-weight':700,fill:'#A51C30'}))t.setAttribute(k,String(v));t.textContent='✕ Reset blocked while moving';
   badgeGroup.append(r,t);
  }
  root.dataset.authority=state;root.dataset.proposalOwner=authority[state].proposer;root.dataset.actuatorController=authority[state].controller;root.dataset.acknowledged=String(i>=2&&i<=7);root.dataset.committed=String(i>=3&&i<=7);root.dataset.policyToken=String(i<=2||i===8);root.dataset.blend=i<3?'pending':i===3?'0':i===4?'0.5':'1';
  readout.textContent=`${state} · Proposal token: ${authority[state].proposer} · Actuator controller: ${authority[state].controller}`;
  equation.textContent=i===2?'ACK received ≠ commit. Before the commit tick: policy token active.':i===3||i===4?'Commit → enforcer owns fixed-endpoint profile; normalized progress '+(i===3?'0.00':'0.50')+'.':i===7?'Reset guard false while moving: remain in FALLBACK.':i===8?'Reset guard: standstill ∧ faults cleared ∧ authenticated re-admission.':'One per-channel authority state; all proposals remain subject to permission checks.';
 }
 function render(i,{stage,details}){root.dataset.lessonCommittedIndex=String(i);mount(stage,details);frame(i);follow(...coords[states[i]]);}
 function transition({from,to,onFrame}){if(to!==from+1)return;const path=paths[to];onFrame(p=>{if(path)route(token,path,p);if(to===4){bar.setAttribute('width',65*p);readout.textContent=`BLEND · Proposal token: none · Actuator controller: enforcer blend profile · progress ${(p*.5).toFixed(2)}`;equation.textContent='Fixed checked endpoints; live manual proposals do not write the blend.';}root.dataset.animationProgress=String(p);});}

 const player=window.MLSysOriginalPlayer.create({root,outer:context.outer,layout:'compact',title:"When does the proposal token change owner?",intro:"The dot marks the channel state. Follow who may propose and who controls the actuator through handover, fallback, and hardwired protection.",scope:"Per-channel authority finite-state machine across 6 states (Autonomous, Handover-Pending, Blend, Human-Manual, Fallback, and Protective Hold/Stop) over 10 ordered protocol steps. The policy or operator can hold a proposal token. During Blend, Fallback, and Protective, no proposer holds one. The local enforcer or independent safety circuit controls the actuator according to the state; normalized blend progress (0.00 → 0.50 → 1.00) is illustrative.",steps,render,transition});
 const destroy=player.destroy;player.destroy=()=>{disposed=true;cameraResize?.disconnect();cancelAnimationFrame(resizeFrame);destroy();};return player;
};})();
