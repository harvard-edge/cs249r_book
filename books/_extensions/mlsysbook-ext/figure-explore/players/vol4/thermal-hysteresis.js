/* Original chapter artwork with synchronized physical and systems state. */
(()=>{'use strict';window.MLSysFigureLessons=window.MLSysFigureLessons||{};
window.MLSysFigureLessons["original-v4-13-thermal-hysteresis"]=async(root,context)=>{
 if(!context.verifiedArtwork||!window.MLSysOriginalPlayer)throw Error('Verified original artwork and shared player required');
 root.classList.add("original-v4-13-thermal-hysteresis");
 const svg=context.verifiedArtwork.cloneNode(true),NS='http://www.w3.org/2000/svg',box=svg.viewBox.baseVal,W=box.width,H=box.height;
 const D={"tau_s": 8.0, "trip_c": 95.0, "clear_c": 85.0, "baseline_c": 53.0, "recovery_s": 2.175469723869134, "clock_nom_mhz": 1200.0, "clock_throttled_mhz": 600, "exec_nom_us": 250.0, "exec_throttled_us": 500.0, "blocking_us": 90.0, "deadline_us": 400.0, "tick_us": 1000.0, "cycles": 300000.0, "base_power_w": 4.0};
 const node=(tag,attrs={},text)=>{const n=document.createElementNS(NS,tag);for(const[k,v]of Object.entries(attrs))n.setAttribute(k,v);if(text!==undefined)n.textContent=text;if(tag==='text'&&attrs.fill)n.style.setProperty('fill',attrs.fill,'important');return n;};
 svg.querySelectorAll('text').forEach(n=>{const f=n.getAttribute('fill');if(f)n.style.setProperty('fill',f,'important');});
 const overlay=node('g',{'data-original-state-overlay':''});svg.append(overlay);
 const canvas=document.createElement('div');canvas.className='v4life-canvas';canvas.tabIndex=0;canvas.setAttribute('aria-label','Original chapter diagram. Swipe to inspect; Expand provides more room.');canvas.append(svg);
 const live=document.createElement('p');live.className='v4life-live';const explanation=document.createElement('p');explanation.className='v4life-explanation';const cue=document.createElement('p');cue.className='v4life-cue';cue.textContent='Swipe the diagram to inspect it, or choose Expand.';
 const f=v=>String(Number(v.toFixed(4))),set=(n,a)=>{for(const[k,v]of Object.entries(a))n.setAttribute(k,v);};
 let followX=null,followFrame=0,followGeometry='';
 const recenter=()=>{if(followX===null||!canvas.isConnected)return;const scale=svg.getBoundingClientRect().width/box.width;canvas.scrollLeft=Math.max(0,(followX-box.x)*scale-canvas.clientWidth/2);};
 const follow=(x,y=H/2)=>{followX=x;recenter();};
 // Preserve manual inspection until the frame width or expanded context changes.
 const followObserver=new ResizeObserver(()=>{cancelAnimationFrame(followFrame);followFrame=requestAnimationFrame(()=>{const geometry=[canvas.clientWidth,svg.getBoundingClientRect().width,!!root.closest('dialog')].join(':');if(geometry===followGeometry)return;followGeometry=geometry;recenter();});});followObserver.observe(canvas);
 const state=(values,text,detail)=>{root.dataset.values=JSON.stringify(values);live.textContent=text;explanation.textContent=detail;};
 if(svg.dataset.mlsysArtworkKind!=='png')throw Error('Reviewed thermal PNG required');
 // The cooling and tick plots both carry time labels below the curves.
 svg.setAttribute('data-mlsys-keep', 'thermal-time-axes');
const scene=node('svg',{viewBox:'0 0 400 160',width:'100%',height:160,'data-responsive-physical-scene':'','data-mlsys-keep':'thermal-readouts'});scene.style.display='block';scene.style.background='#fff';
const chip=node('rect',{x:14,y:14,width:108,height:112,rx:4,fill:'#FBE5E5',stroke:'#475569','stroke-width':2});const heat=node('rect',{x:25,y:100,width:86,height:15,fill:'#A51C30'}),pill=node('rect',{x:23,y:31,width:90,height:48,rx:3,fill:'#ffffff','fill-opacity':.93}),temp=node('text',{x:68,y:48,'text-anchor':'middle','font-size':15,fill:'#1A202C',stroke:'#fff','stroke-width':3,'paint-order':'stroke'}),clock=node('text',{x:68,y:72,'text-anchor':'middle','font-size':12,fill:'#1A202C',stroke:'#fff','stroke-width':3,'paint-order':'stroke'});scene.append(node('path',{d:'M32,16h336v128h-336z',fill:'none',stroke:'none','data-mlsys-focus':''}),chip,heat,pill,temp,clock,node('text',{x:68,y:141,'text-anchor':'middle','font-size':11,fill:'#475569'},'stored heat remains'));
const work=node('rect',{x:145,y:42,width:0,height:22,fill:'#007A87'}),deadline=node('line',{x1:145+230*D.deadline_us/D.tick_us,x2:145+230*D.deadline_us/D.tick_us,y1:28,y2:74,stroke:'#A51C30','stroke-width':2}),workLabel=node('text',{x:145,y:90,'font-size':12,fill:'#1A202C'});scene.append(node('text',{x:145,y:19,'font-size':12,fill:'#1A202C'},'one inspected permission response'),work,deadline,workLabel,node('text',{x:145,y:118,'font-size':11,fill:'#475569'},'Deadline 400 µs · period 1,000 µs'));
const dot=node('circle',{r:W*.006,fill:'#A51C30'});overlay.append(dot);
 const tickSeconds = D.tick_us / 1e6;
 const throttledResponse = D.exec_throttled_us + D.blocking_us;
 const nominalResponse = D.exec_nom_us + D.blocking_us;
 const firstNominalRelease = Math.ceil(D.recovery_s / tickSeconds) * tickSeconds;
 const lastCompleteRelease = Math.floor((D.recovery_s - throttledResponse / 1e6) / tickSeconds) * tickSeconds;
 const temperatureAt = seconds => D.baseline_c + (D.trip_c - D.baseline_c) * Math.exp(-seconds / D.tau_s);
 const states = [
  {cool: 0, job: 0},
  {cool: D.exec_nom_us / 1e6, job: D.exec_nom_us},
  {cool: throttledResponse / 1e6, job: throttledResponse},
  {cool: 1 + throttledResponse / 1e6, job: throttledResponse},
  {cool: lastCompleteRelease + throttledResponse / 1e6, job: throttledResponse},
  {cool: D.recovery_s, job: 0},
  {cool: firstNominalRelease + nominalResponse / 1e6, job: nominalResponse}
 ];
 const temperatureLabel = seconds => {
  const temperature = temperatureAt(seconds);
  if (seconds === states[3].cool) return temperature.toFixed(1);
  if (seconds === states[4].cool) return temperature.toFixed(3);
  return f(temperature);
 };
 const steps = [
  ['Stop the proposal load at the trip threshold', 'The proposal load stops as the junction reaches 95 °C. Stored heat keeps the governor at 600 MHz until the junction cools to 85 °C.'],
  ['Execute the same work at half clock', 'After 250 µs of execution, the nominal core would have finished the 300,000 cycles. The throttled core has completed half of them.'],
  ['Finish a throttled response', 'The work takes 500 µs at 600 MHz, already 100 µs past the deadline. Even with blocking and interference held at their nominal 90 µs, the response finishes 190 µs past the 400 µs deadline.'],
  ['Keep cooling between repeated ticks', `The tick released at 1 s finishes at ${temperatureLabel(states[3].cool)} °C. The junction has cooled, but the governor still holds the clock at 600 MHz.`],
  ['Inspect the last complete tick before recovery', `The tick released at ${lastCompleteRelease.toFixed(3)} s finishes in ${throttledResponse} µs. The junction is still above the clear threshold, at ${temperatureLabel(states[4].cool)} °C.`],
  ['Clear the hysteresis threshold', `At ${D.recovery_s.toFixed(4)} s the cooling curve reaches 85 °C and the governor restores 1,200 MHz. The tick released one period after ${lastCompleteRelease.toFixed(3)} s has already missed its deadline. The next periodic tick starts at ${firstNominalRelease.toFixed(3)} s.`],
  ['Execute the nominal response', `The tick released at ${firstNominalRelease.toFixed(3)} s takes ${D.exec_nom_us} µs to execute the same work. With ${D.blocking_us} µs of blocking and interference, it finishes in ${nominalResponse} µs, ${D.deadline_us - nominalResponse} µs before its deadline. The cooldown spanned ${Math.floor(D.recovery_s / tickSeconds).toLocaleString('en-US')} whole tick periods, and at the assumed worst-case cycle count every tick released during them missed its deadline.`]
 ].map(([label,description]) => ({label,description}));
 function draw(s){if(!scene.isConnected)canvas.before(scene);const temperature=temperatureAt(s.cool),restored=s.cool>=D.recovery_s,frequency=restored?D.clock_nom_mhz:D.clock_throttled_mhz,execution=restored?D.exec_nom_us:D.exec_throttled_us,response=execution+D.blocking_us;
 const job = restored ? Math.min(nominalResponse, Math.max(0, (s.cool - firstNominalRelease) * 1e6)) : s.job;
 const waiting = restored && s.cool < firstNominalRelease;
 const elapsed = Math.min(job, response);
set(heat,{y:115-80*(temperature-D.baseline_c)/(D.trip_c-D.baseline_c),height:80*(temperature-D.baseline_c)/(D.trip_c-D.baseline_c)});temp.textContent=temperatureLabel(s.cool)+' °C';clock.textContent=f(frequency)+' MHz';set(work,{width:230*elapsed/D.tick_us});workLabel.textContent=waiting ? `Next tick at ${firstNominalRelease.toFixed(3)} s` : `${f(elapsed)} / ${f(response)} µs response`;
const dotX=W*(.095+.871*s.cool/(2*D.tau_s));
set(dot,{cx:dotX,cy:H*(.400-(temperature-(D.baseline_c-4))/(D.trip_c+6-(D.baseline_c-4))*.384)});
state({cooling_s:s.cool,temperature_c:temperature,clock_mhz:frequency,cycles:D.cycles,execution_us:execution,response_us:response,deadline_us:D.deadline_us,job_us:elapsed,response_id:waiting ? 'waiting for next periodic tick' : (restored?'new nominal response':'throttled response')+(elapsed>=response-1e-6?' complete':' in progress'),clock_restored:restored},`Cooling ${f(s.cool)} s · ${temperatureLabel(s.cool)} °C · ${f(frequency)} MHz · elapsed ${f(elapsed)} µs · modeled response ${f(response)} µs ${response>D.deadline_us?'exceeds':'fits'} ${D.deadline_us} µs deadline`,`Proposal load is off, but stored heat controls the governor until ${f(D.clear_c)} °C. Same ${f(D.cycles)} cycles; execution ${f(execution)} + B/I ${D.blocking_us} = ${f(response)} µs. The ${D.tick_us} µs period is not the deadline. ${restored ? `First periodic release after recovery: ${firstNominalRelease.toFixed(3)} s.` : 'Holding blocking and interference at their nominal cost gives an optimistic throttled response.'}`);follow(dotX);}
 function render(i,{stage,details}){root.dataset.lessonCommittedIndex=String(i);if(!canvas.isConnected)stage.append(scene,canvas,cue);if(details&&!live.isConnected)details.append(live,explanation);draw(states[i]);root.dataset.sceneStep=String(i);}
 function transition({from,to,onFrame}){if(to!==from+1)return;const a=states[from],b=states[to];onFrame(p=>{const s={...a};for(const k of Object.keys(b))s[k]=k==='job'&&b[k]<a[k]?(p===1?b[k]:a[k]):typeof b[k]==='number'&&typeof a[k]==='number'?a[k]+(b[k]-a[k])*p:(p===1?b[k]:a[k]);draw(s);});}
 const controller=window.MLSysOriginalPlayer.create({root,outer:context.outer,layout:'compact',title:"Why do ticks keep missing the deadline after the proposal load stops?",intro:"Track cooling from 95 °C to 85 °C and check why a tick at the throttled 600 MHz clock misses the 400 µs deadline.",scope:"First-order package cooldown T(t) = 53 °C + (95 °C - 53 °C) exp(-t / 8.0 s) after host proposal load stops at t = 0 s (base power 4.0 W, baseline 53.0 °C, thermal time constant τ_th = 8.0 s, governor trip 95.0 °C, hysteresis clear threshold 85.0 °C at 2.1755 s). The first tick starts at the trip. The cooldown spans 2,175 complete 1 ms periods and part of the next period. The number of releases depends on when cooling starts within a period. Fixed permission work C_perm = 300,000 cycles plus blocking/interference B + I = 90 µs inside a 1,000 µs tick with a 400 µs deadline: nominal 1,200 MHz clock takes 250 + 90 = 340 µs (fits 400 µs); throttled 600 MHz clock takes 500 + 90 = 590 µs (misses 400 µs).",steps,render,transition});
 const destroy=controller.destroy;controller.destroy=()=>{followObserver.disconnect();cancelAnimationFrame(followFrame);destroy();};return controller;
};})();
