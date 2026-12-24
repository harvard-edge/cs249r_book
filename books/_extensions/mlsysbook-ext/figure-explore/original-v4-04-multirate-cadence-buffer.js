/* Original chapter artwork with synchronized physical and systems state. */
(()=>{'use strict';window.MLSysFigureLessons=window.MLSysFigureLessons||{};
let clipSerial=0;
window.MLSysFigureLessons["original-v4-04-multirate-cadence-buffer"]=async(root,context)=>{
 if(!context.verifiedArtwork||!window.MLSysOriginalPlayer)throw Error('Verified original artwork and shared player required');
 root.classList.add("original-v4-04-multirate-cadence-buffer");
 const svg=context.verifiedArtwork.cloneNode(true),NS='http://www.w3.org/2000/svg',box=svg.viewBox.baseVal,W=box.width,H=box.height;
 const D={"renewal_ms": 50.0, "inference_ms": 40.0, "lease_ms": 60.0, "last_admission_ms": 90.0, "expiry_ms": 150.0, "brake_onset_ms": 172.0};
 const node=(tag,attrs={},text)=>{const n=document.createElementNS(NS,tag);for(const[k,v]of Object.entries(attrs))n.setAttribute(k,v);if(text!==undefined)n.textContent=text;if(tag==='text'&&attrs.fill)n.style.setProperty('fill',attrs.fill,'important');return n;};
 svg.querySelectorAll('text').forEach(n=>{const f=n.getAttribute('fill');if(f)n.style.setProperty('fill',f,'important');});
 const overlay=node('g',{'data-original-state-overlay':''});svg.append(overlay);
 // Intrinsic PNG coordinates of the printed tick labels and time-axis title in panel (a).
 overlay.append(node('rect',{x:616,y:2248,width:2884,height:259,fill:'none',stroke:'none',
  'pointer-events':'none','aria-hidden':'true','data-mlsys-keep':'renewal-time-axis'}));
 const canvas=document.createElement('div');canvas.className='v4life-canvas';canvas.tabIndex=0;canvas.setAttribute('aria-label','Original chapter diagram. Swipe to inspect; Expand provides more room.');canvas.append(svg);
 const live=document.createElement('p');live.className='v4life-live';const explanation=document.createElement('p');explanation.className='v4life-explanation';const cue=document.createElement('p');cue.className='v4life-cue';cue.textContent='Swipe the diagram to inspect it, or choose Expand.';
 const f=v=>String(Number(v.toFixed(4))),set=(n,a)=>{for(const[k,v]of Object.entries(a))n.setAttribute(k,v);};
 let focusPoint=null,followFrame=0,followGeometry='';
 function recenter(){
  if(!focusPoint||!canvas.isConnected)return;
  const fitTimeline=canvas.classList.contains('v4life-timeline')&&matchMedia('(max-width:700px)').matches;
  canvas.toggleAttribute('data-mlsys-keep',fitTimeline);
  if(fitTimeline){canvas.scrollTo(0,0);return;}
  const scale=svg.getBoundingClientRect().width/box.width;
  canvas.scrollLeft=(focusPoint.x-box.x)*scale-canvas.clientWidth/2;
  canvas.scrollTop=(focusPoint.y-box.y)*scale-canvas.clientHeight/2;
 }
 function follow(x,y){focusPoint={x,y};recenter();}
 // Preserve manual inspection until the frame width or expanded context changes.
 const followObserver=new ResizeObserver(()=>{cancelAnimationFrame(followFrame);followFrame=requestAnimationFrame(()=>{const geometry=[canvas.clientWidth,canvas.clientHeight,svg.getBoundingClientRect().width,!!root.closest('dialog')].join(':');if(geometry===followGeometry)return;followGeometry=geometry;recenter();});});followObserver.observe(canvas);
 const state=(values,text,detail)=>{root.dataset.values=JSON.stringify(values);live.textContent=text;explanation.textContent=detail;};
 if(svg.dataset.mlsysArtworkKind!=='png')throw Error('Reviewed multirate PNG required');
const scene=node('svg',{viewBox:'0 0 400 180',width:'100%',height:180,'data-responsive-physical-scene':''});scene.style.background='#fff';
scene.append(node('text',{x:15,y:20,'font-size':12,fill:'#475569'},'Mailbox slot (orange) and last validated payload (green)'));
const writer=[0,1].map(i=>{const r=node('rect',{x:15+i*65,y:40,width:55,height:36,fill:'#F7EDE3',stroke:'#B87333'}),t=node('text',{x:42+i*65,y:64,'text-anchor':'middle','font-size':16,fill:'#1A202C'});scene.append(r,t);return t;});const reader=[0,1].map(i=>{const r=node('rect',{x:240+i*65,y:40,width:55,height:36,fill:'#EAF2EE',stroke:'#1A4D3E'}),t=node('text',{x:267+i*65,y:64,'text-anchor':'middle','font-size':16,fill:'#1A202C'});scene.append(r,t);return t;});const seq=node('text',{x:165,y:61,'font-size':13,fill:'#1A202C'}),gate=node('text',{x:15,y:103,'font-size':12,fill:'#1A202C'}),remaining=node('rect',{x:15,y:123,width:0,height:16,fill:'#1A4D3E'}),timer=node('text',{x:15,y:161,'font-size':12,fill:'#1A202C'});scene.append(node('path',{d:'M32,18h336v144h-336z',fill:'none',stroke:'none','data-mlsys-focus':''}),seq,gate,remaining,timer);
const timeline=node('line',{y1:H*.1084,y2:H*.4495,stroke:'#007A87','stroke-width':W*.006}),lease=node('rect',{y:H*.2451,height:H*.068,fill:'#1A4D3E','fill-opacity':.28,stroke:'#1A4D3E','stroke-width':W*.002});
 // Leave the printed lease label clear of both the cursor and the bar's leading edge.
 const clipId='multirate-lease-'+(++clipSerial),clip=node('clipPath',{id:clipId});
 clip.append(node('path',{d:`M0 0H${W}V${H}H0Z M1920 1161V1309H2708V1161Z`,'clip-rule':'evenodd'}));
 const clock=node('g');
 clock.append(timeline,lease);
 // In the reviewed PNG the reader labels end at y=4175 and the axis starts at y=4239.
 const readerBottom=(4175+4239)/2;
 const highlight=(color,attrs)=>node('rect',{rx:W*.008,fill:color,'fill-opacity':.12,stroke:color,'stroke-width':W*.004,'stroke-dasharray':`${W*.008} ${W*.005}`,...attrs});
 const eventBox=highlight('#007A87',{y:H*.646,height:readerBottom-H*.646,'data-motion-object':'seqlock-event'});
 const rejection=node('g');
 rejection.append(highlight('#A51C30',{x:1540,y:3454,width:157,height:190}),
                  highlight('#A51C30',{x:1611,y:3773,width:453,height:readerBottom-3773}));
 overlay.append(clip,clock,eventBox,rejection);
 const states=[{"event": 0, "timing": false, "time": 0}, {"event": 1, "timing": false, "time": 0}, {"event": 2, "timing": false, "time": 0}, {"event": 3, "timing": false, "time": 0}, {"event": 4, "timing": false, "time": 0}, {"event": 5, "timing": false, "time": 0}, {"event": 6, "timing": false, "time": 0}, {"event": 6, "timing": true, "time": 90.0}, {"event": 6, "timing": true, "time": 100}, {"event": 6, "timing": true, "time": 150.0}, {"event": 6, "timing": true, "time": 172.0}],steps=[{"label": "Keep the accepted payload", "description": "In panel (b), the clean exchange leaves the sequence counter at even 8 and the 1 kHz permission tick holds validated chunk A/A after matching before-and-after counter reads."}, {"label": "Begin an odd publication", "description": "At completion: When a new checked frame arrives, the MCU receive ISR increments the sequence counter from 8 to odd 9 before modifying the mailbox slot, marking a write in progress."}, {"label": "Copy one payload cell", "description": "At completion: With sequence counter 9 still odd, the receive ISR writes the first half of proposal B into the mailbox (B/A) before the higher-priority 1 kHz timer tick preempts it."}, {"label": "Reject the preempting read", "description": "At completion: The preempting permission tick samples odd sequence 9 in panel (b), aborts its single read attempt in O(1) time without blocking, and keeps executing validated payload A/A."}, {"label": "Finish copying the payload", "description": "At completion: After the tick finishes, the receive ISR resumes and writes the second cell so the mailbox holds B/B, while sequence 9 remains odd until store-release completion."}, {"label": "Publish the matching even sequence", "description": "At completion: The receive ISR increments the counter from 9 to even 10 with store-release ordering, publishing complete candidate B/B in MCU memory."}, {"label": "Accept a matching even read", "description": "At completion: On the next 1 kHz tick in panel (b), the reader observes even sequence 10 before and after copying B/B and admits the chunk once its integrity, freshness, and physical-admissibility checks pass."}, {"label": "Start the lease at the last admission", "description": "At completion: In panel (a), the dotted line marks the first displayed admission. The dashed outline shows the lease it starts. At 90 ms, the MCU admits the second chunk. Its 60 ms lease replaces the first and appears as a filled bar ending at 150 ms."}, {"label": "Let the proposer stall", "description": "At completion: At t = 100 ms in panel (a), the third chunk renewal stalls on the application processor. The MCU tick still reads even sequence 10, but rereading an admitted chunk is not a new admission, so the lease is not renewed and its remaining time drops to 50 ms."}, {"label": "Expire the lease independently", "description": "At completion: At t = 150 ms (60 ms after the 90 ms last admission), the command lease expires on the MCU clock and the permission path initiates the fallback stop without waiting for the host."}, {"label": "Reach brake onset", "description": "At completion: At t = 172 ms (82 ms after the 90 ms admission, following 22 ms of tick, fieldbus, and actuator onset delay after 150 ms expiry), the brakes begin to act. The base still needs distance to stop."}];
 steps.forEach(step=>{step.description=step.description.replace(/^At completion: /,'');});
 function draw(s){if(!scene.isConnected)canvas.before(scene);const e=Math.floor(s.event+1e-8),sequence=e===0?8:e<5?9:10,payload=e<2?['A','A']:e<4?['B','A']:['B','B'],accepted=e>=6,last=accepted?['B','B']:['A','A'];writer.forEach((n,i)=>{n.textContent=payload[i];set(n.previousSibling,{'stroke-width':(e===2&&i===0)||(e===4&&i===1)?3:1});});reader.forEach((n,i)=>{n.textContent=last[i];});
 seq.textContent='seq '+sequence;
 seq.style.setProperty('fill',e===3?'#A51C30':'#1A202C','important');
 seq.setAttribute('font-weight',e===3?'700':'400');
 gate.textContent=s.timing?'last accepted: B/B (sequence 10)':e===2?'ODD (seq 9): writer copying cell 0 (B/A) before tick preempts':e===3?'Mailbox read rejected (odd seq 9). Tick keeps A/A.':sequence%2?'ODD: keep previous validated payload':accepted?'matching even reads: B accepted':'A remains last validated payload';
const timed=!!s.timing,remainingMs=timed?Math.max(0,D.expiry_ms-s.time):0,expired=timed&&s.time>=D.expiry_ms,onset=timed&&s.time>=D.brake_onset_ms;set(remaining,{width:timed?350*remainingMs/D.lease_ms:0});timer.textContent=timed?`Lease ${f(remainingMs)} ms left · ${onset?'brake onset (not stopped)':expired?'fallback initiated':s.time===D.last_admission_ms?'second admission replaces the first lease':'last admission unchanged'}`:'Event order only; the lease clock starts at step 8';const col=e===0?[.1554,.2341]:[.3895,.3015];
 const cursorX=W*(.1708+.7363*s.time/200);
 set(timeline,{x1:cursorX,x2:cursorX,visibility:timed?'visible':'hidden'});set(lease,{x:W*(.1708+.7363*Math.min(s.time,D.expiry_ms)/200),width:timed?W*.7363*remainingMs/200:0});set(eventBox,{x:W*col[0],width:W*col[1],visibility:timed||e===3?'hidden':'visible'});
 // The lettering spans x=2030 through 2597. Allow for the cursor stroke.
 set(clock,{'clip-path':cursorX>=2030-W*.003&&cursorX<=2597+W*.003?`url(#${clipId})`:'none'});
 set(rejection,{visibility:e===3?'visible':'hidden'});
 canvas.classList.toggle('v4life-timeline',timed);
state({event:e,sequence,payload:payload.join(''),reader:last.join(''),timed,time_ms:s.time,remaining_ms:remainingMs,expired,brake_onset:onset,standstill:false},timed?`Timeline t = ${f(s.time)} ms · seqlock seq ${sequence} (${sequence%2?'odd':'even'}) · lease remaining ${f(remainingMs)} / 60 ms · ${onset?'brake onset at 172 ms (82 ms after admission)':expired?'lease expired at 150 ms; fallback initiated':'drives tracking · chunk B/B admitted'}`:`MCU event order · seqlock seq ${sequence} (${sequence%2?'ODD, write active':'EVEN, quiescent'}) · mailbox slot [${payload.join('/')}] · tick reader holds [${last.join('/')}]`,timed?`Last admission at ${D.last_admission_ms} ms + 60 ms lease → expiry at ${D.expiry_ms} ms + 22 ms (tick + bus + onset) → brake onset at ${D.brake_onset_ms} ms. Reading unchanged even sequence 10 never renews the lease.`:'The MCU receive ISR increments seq to odd before writing and to even on completion; the 1 kHz tick checks seq_start === seq_end && even in O(1) time without blocking.');follow(timed?cursorX:W*(col[0]+col[1]/2),timed?H*.24:H*.8);}
 function render(i,{stage,details}){root.dataset.lessonCommittedIndex=String(i);if(!canvas.isConnected)stage.append(canvas,cue);if(details&&!live.isConnected)details.append(live,explanation);draw(states[i]);root.dataset.sceneStep=String(i);}
 function transition({from,to,onFrame}){if(to!==from+1)return;const a=states[from],b=states[to];onFrame(p=>{const s={...a};for(const k of Object.keys(b))s[k]=typeof b[k]==='number'&&typeof a[k]==='number'?a[k]+(b[k]-a[k])*p:(p===1?b[k]:a[k]);draw(s);});}
 const controller=window.MLSysOriginalPlayer.create({root,outer:context.outer,layout:'compact',intro:'Step through the seqlock mailbox exchange and trace how a 60 ms lease triggers brake onset 82 ms after the last admission at t = 90 ms.',title:"Why can an unchanged mailbox never renew a command lease?",scope:"Panel (b) shows the order of mailbox events. The receive ISR writes the slot and the 1 kHz permission tick reads it. Panel (a) measures time from the first displayed capture. A previously admitted chunk supplies tracking commands until the first displayed chunk takes over. Inference takes 40 ms of each 50 ms renewal period. Setpoints stay on the 25 ms capture grid. The first usable setpoint falls on the next grid line after inference. The second admission at 90 ms replaces the first displayed lease with a new 60 ms lease. It expires at 150 ms, and braking begins 22 ms later at 172 ms.",steps,render,transition});
 const destroy=controller.destroy;controller.destroy=()=>{followObserver.disconnect();cancelAnimationFrame(followFrame);destroy();};return controller;
};})();
