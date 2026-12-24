/* Original chapter artwork with synchronized physical and systems state. */
(()=>{'use strict';window.MLSysFigureLessons=window.MLSysFigureLessons||{};
window.MLSysFigureLessons["original-v4-02-motor-torque-speed-envelope"]=async(root,context)=>{
 if(!context.verifiedArtwork||!window.MLSysOriginalPlayer)throw Error('Verified original artwork and shared player required');
 root.classList.add("original-v4-02-motor-torque-speed-envelope");
 const svg=context.verifiedArtwork.cloneNode(true),NS='http://www.w3.org/2000/svg',box=svg.viewBox.baseVal,W=box.width,H=box.height;
 const D={"tau_rated": 1.25, "tau_peak": 4.05, "kt": 0.187, "rtt": 0.66, "vbus": 48.0, "n0": 2110.0, "i_cont": 6.7, "i_burst": 20.1, "p_burst": 199.98495000000003, "tau_s": 300.0, "ambient_c": 40.0, "equilibrium_c": 95.55137500000001, "asymptote_c": 539.9623750000001, "insulation_c": 155.0, "cold_limit_s": 78.41617300539976, "hot_limit_s": 43.08126230848473};
 const node=(tag,attrs={},text)=>{const n=document.createElementNS(NS,tag);for(const[k,v]of Object.entries(attrs))n.setAttribute(k,v);if(text!==undefined)n.textContent=text;if(tag==='text'&&attrs.fill)n.style.setProperty('fill',attrs.fill,'important');return n;};
 svg.querySelectorAll('text').forEach(n=>{const f=n.getAttribute('fill');if(f)n.style.setProperty('fill',f,'important');});
 const overlay=node('g',{'data-original-state-overlay':''});svg.append(overlay);
 // Intrinsic PNG coordinates of the hot-start annotation and upper dashed curve in panel (b).
 overlay.append(node('rect',{x:1640,y:2350,width:1661,height:512,fill:'none',stroke:'none',
  'pointer-events':'none','aria-hidden':'true','data-mlsys-keep':'hot-start-annotation'}));
 overlay.append(node('rect',{x:78,y:2525,width:107,height:1050,fill:'none',stroke:'none',
  'pointer-events':'none','aria-hidden':'true','data-mlsys-keep':'winding-temperature-axis'}));
 const canvas=document.createElement('div');canvas.className='v4life-canvas';canvas.style.setProperty('--motor-panel-ratio',W+' / '+(H/2));canvas.tabIndex=0;canvas.setAttribute('aria-label','Original chapter diagram. Swipe to inspect; Expand provides more room.');canvas.append(svg);
 const live=document.createElement('p');live.className='v4life-live';const explanation=document.createElement('p');explanation.className='v4life-explanation';const cue=document.createElement('p');cue.className='v4life-cue';cue.textContent='Swipe the diagram to inspect it, or choose Expand.';
 const f=v=>String(Number(v.toFixed(4))),set=(n,a)=>{for(const[k,v]of Object.entries(a))n.setAttribute(k,v);};
 let focusPoint=null,followFrame=0,followGeometry='';
 function recenter(){
  if(!focusPoint||!canvas.isConnected)return;
  const scale=svg.getBoundingClientRect().width/box.width;
  canvas.scrollLeft=(focusPoint.x-box.x)*scale-canvas.clientWidth/2;
  const panel=canvas.dataset.panel;
  const fit=!!panel&&window.matchMedia('(max-width:700px)').matches;
  canvas.toggleAttribute('data-mlsys-keep',fit);
  canvas.scrollTop=fit?(panel==='a'?0:canvas.scrollHeight):(focusPoint.y-box.y)*scale-canvas.clientHeight/2;
 }
 function follow(x,y){focusPoint={x,y};recenter();}
 // Preserve manual inspection until the frame width or expanded context changes.
 const followObserver=new ResizeObserver(()=>{cancelAnimationFrame(followFrame);followFrame=requestAnimationFrame(()=>{const geometry=[canvas.clientWidth,canvas.clientHeight,svg.getBoundingClientRect().width,!!root.closest('dialog')].join(':');if(geometry===followGeometry)return;followGeometry=geometry;recenter();});});followObserver.observe(canvas);
 const state=(values,text,detail)=>{root.dataset.values=JSON.stringify(values);live.textContent=text;explanation.textContent=detail;};
 if(svg.dataset.mlsysArtworkKind!=='png')throw Error('Reviewed motor PNG required');
 // Replace only the three raster label boxes on the Explore copy, in PNG pixels.
 for(const [text,x,y,width,height,baseline,size,bg,fill] of [
  ['S3 intermittent',958,790,516,85,855,79,'#F6E1C8','#9A4F06'],
  ['S1 continuous',1091,1458,505,83,1522,79,'#E2E8F0','#4A5568'],
  ['from S1 equilibrium',1897,2447,647,82,2510,75,'#fff','#007A87']
 ]){
  overlay.append(node('rect',{x,y,width,height,fill:bg}),
   node('text',{x:x+width/2,y:baseline,'text-anchor':'middle','font-family':'Arial, sans-serif','font-size':size,fill},text));
 }
const scene=node('svg',{viewBox:'0 0 400 150',width:'100%',height:150,'data-responsive-physical-scene':''});scene.style.background='#fff';const winding=node('circle',{cx:70,cy:70,r:43,fill:'#F7EDE3',stroke:'#475569','stroke-width':2}),heat=node('circle',{cx:70,cy:70,r:10,fill:'#A51C30','fill-opacity':.6}),readout=node('text',{x:16,y:134,'font-size':11,fill:'#475569','data-mlsys-keep':'winding-temperature'},'winding temperature '),
 temperature=node('tspan',{dx:4,'font-size':15,fill:'#1A202C'}),current=node('text',{x:145,y:44,'font-size':13,fill:'#1A202C'}),voltage=node('text',{x:145,y:72,'font-size':12,fill:'#1A202C'}),label=node('text',{x:145,y:102,'font-size':12,fill:'#1A202C'});
 temperature.style.setProperty('fill','#1A202C','important');
 readout.append(temperature);
 scene.append(node('path',{d:'M32,16h336v118h-336z',fill:'none',stroke:'none','data-mlsys-focus':''}),winding,heat,readout,current,voltage,label);
const point=node('circle',{r:W*.014,stroke:'#fff','stroke-width':W*.0035,fill:'#007A87'}),thermal=node('circle',{r:W*.014,stroke:'#fff','stroke-width':W*.0035,fill:'#A51C30'});overlay.append(point,thermal);
 const resistiveDrop=amps=>Math.sqrt(3)/2*D.rtt*amps;
 const voltageCeiling=amps=>D.n0*(1-resistiveDrop(amps)/D.vbus);
 const ceilingLabel=amps=>Math.round(voltageCeiling(amps)).toLocaleString('en-US');
 const states=[{"rpm": 1000, "burst": false, "time": 0, "hot": false, "thermal": false}, {"rpm": 1000, "burst": true, "time": 0, "hot": false, "thermal": false}, {"rpm": 2000, "burst": true, "time": 0, "hot": false, "thermal": false}, {"rpm": 1000, "burst": true, "time": 0, "hot": false, "thermal": true}, {"rpm": 1000, "burst": true, "time": 39.20808650269988, "hot": false, "thermal": true}, {"rpm": 1000, "burst": true, "time": 78.41617300539976, "hot": false, "thermal": true}, {"rpm": 1000, "burst": true, "time": 0, "hot": true, "thermal": true}, {"rpm": 1000, "burst": true, "time": 43.08126230848473, "hot": true, "thermal": true}],steps=[{"label": "Begin below the voltage boundary", "description": `In panel (a), the teal operating point sits at 1,000 rpm and 1.25 N·m rated torque (6.7 A) at the upper limit of the S1 continuous region, well below the ${ceilingLabel(D.tau_rated/D.kt)} rpm voltage ceiling on the 48 V bus.`}, {"label": "Request the threefold-current burst", "description": `At completion: At 1,000 rpm, tripling the current to 20.1 A moves the operating point to 3.76 N·m in the amber S3 band. The larger resistive drop lowers the voltage ceiling to ${ceilingLabel(D.i_burst)} rpm. S3 duty requires enough rest between bursts to keep the winding at or below 140 °C.`}, {"label": "Raise the speed request", "description": `At completion: Sweeping the requested speed to 2,000 rpm pushes the panel (a) marker past the ${ceilingLabel(D.i_burst)} rpm voltage limit and turns it red, because back-EMF leaves too little of the 48 V supply to drive 20.1 A.`}, {"label": "Return to a feasible speed and begin cold", "description": "At completion: Returning to 1,000 rpm restores voltage feasibility for the 20.1 A burst and places the red thermal marker in panel (b) at 0 s and 40.0 °C ambient winding temperature."}, {"label": "Store heat during the cold burst", "description": "At completion: The burst dissipates 200.0 W in the winding. At 39.2 s the red marker on the solid curve reaches 101.3 °C, leaving less headroom below the 140 °C ceiling for repeated bursts."}, {"label": "Reach the insulation rating from ambient", "description": "At completion: At 78.4 s, the red marker reaches the 155 °C insulation rating. For repeated bursts, the dashed gray line marks the 140 °C engineering ceiling. The solid curve reaches it earlier."}, {"label": "Compare a heat-soaked start", "description": "At completion: At 0 s, the dashed curve in panel (b) starts at the S1 equilibrium temperature of 95.6 °C. This start leaves less room for heating before the winding reaches the 140 °C ceiling for repeated bursts."}, {"label": "Reach the insulation rating sooner", "description": "At completion: With the same 200.0 W copper loss starting from 95.6 °C, the dashed trajectory in panel (b) reaches the 155 °C insulation rating in 43.1 s instead of 78.4 s. Each curve crosses the 140 °C ceiling before it reaches 155 °C, so the warm start permits a shorter burst at the same torque."}];
 steps.forEach(step=>{step.description=step.description.replace(/^At completion: /,'');});
 function draw(s){if(!scene.isConnected)canvas.before(scene);const torque=s.burst?D.i_burst*D.kt:D.tau_rated,amps=s.burst?D.i_burst:torque/D.kt,drop=resistiveDrop(amps),nLimit=voltageCeiling(amps),feasible=s.rpm<=nLimit,initial=s.hot?D.equilibrium_c:D.ambient_c,temp=D.asymptote_c-(D.asymptote_c-initial)*Math.exp(-s.time/D.tau_s);
const speed=s.rpm.toLocaleString('en-US',{maximumFractionDigits:4});
set(point,{cx:W*(.1178+.8383*s.rpm/2500),cy:H*(.4078-.3612*torque/4.65),fill:feasible?'#007A87':'#A51C30'});set(thermal,{cx:W*(.1178+.8383*s.time/100),cy:H*(.9207-.3612*(temp-20)/212),visibility:s.thermal?'visible':'hidden'});set(heat,{r:10+30*Math.max(0,Math.min(1,(temp-D.ambient_c)/(D.insulation_c-D.ambient_c)))});temperature.textContent=temp.toFixed(1)+' °C';current.textContent=`${amps.toFixed(1)} A requested · ${torque.toFixed(2)} N·m`;voltage.textContent=`${speed} rpm / ${ceilingLabel(amps)} rpm voltage ceiling`;label.textContent=feasible?(s.hot?'hot-start comparison':'cold-start comparison'):'48 V supply cannot drive burst current';
state({time_s:s.time,hot_start:!!s.hot,requested_rpm:s.rpm,requested_current_a:amps,requested_torque_nm:torque,voltage_feasible:feasible,voltage_limit_rpm:nLimit,temperature_c:temp,thermal_case:!!s.thermal,heating_w:s.thermal?D.p_burst:0},`Requested ${torque.toFixed(2)} N·m (${amps.toFixed(1)} A) at ${speed} rpm · voltage ceiling ${ceilingLabel(amps)} rpm (${feasible?'inside':'OUTSIDE'} 48 V envelope) · ${s.thermal?`burst t = ${f(s.time)} s, T = ${f(temp)} °C · repeated-burst ceiling 140 °C · insulation rating 155 °C`:'thermal clock idle (T = 40.0 °C)'}`,`${s.thermal?`${s.hot?'Hot-start (T₀ = 95.6 °C)':'Cold-start (T₀ = 40.0 °C)'} first-order rise: P_loss = ${f(D.p_burst)} W toward T_∞ = ${f(D.asymptote_c)} °C with τ_th = 300 s. `:''}Resistive drop ΔV = (√3/2) R_tt I = ${f(drop)} V leaves ${f(D.vbus-drop)} V for back-EMF. Above the voltage ceiling, the 48 V supply cannot drive burst current.`);
 const marker=s.thermal?thermal:point;
 follow(+marker.getAttribute('cx'),+marker.getAttribute('cy'));}
 function render(i,{stage,details}){root.dataset.lessonCommittedIndex=String(i);if(!canvas.isConnected)stage.append(canvas,cue);if(details&&!live.isConnected)details.append(live,explanation);canvas.dataset.panel=i===0?'a':i===7?'b':'';
  draw(states[i]);root.dataset.sceneStep=String(i);}
 function transition({from,to,onFrame}){if(to!==from+1)return;const a=states[from],b=states[to];if(a.hot!==b.hot){return;}onFrame(p=>{const s={...a};for(const k of Object.keys(b))s[k]=typeof b[k]==='number'&&typeof a[k]==='number'?a[k]+(b[k]-a[k])*p:(p===1?b[k]:a[k]);draw(s);});}
 const controller=window.MLSysOriginalPlayer.create({root,outer:context.outer,layout:'compact',intro:'Trace how the 48 V supply limits torque at speed and how the 140 °C winding temperature ceiling limits repeated bursts.',title:"Why is available torque limited by both speed and heat history?",scope:"TQ-RoboDrive ILM 70x18 stand-in joint motor on a 48 V bus (K_t = 0.187 N·m/A, R_tt = 0.66 Ω, n₀ = 2,110 rpm) with an illustrative first-order thermal model (τ_th = 300 s, T_amb = 40.0 °C, T_eq = 95.6 °C, insulation rating = 155 °C). The 20.1 A threefold-current burst (3.76 N·m) stays below the 4.05 N·m peak rating. The peak rating is an upper bound. S3 intermittent duty requires load-and-rest cycles that keep the winding at or below the 140 °C engineering ceiling. The curves show how the starting temperature affects the time to reach the 155 °C insulation rating during a single burst.",steps,render,transition});
 const destroy=controller.destroy;controller.destroy=()=>{followObserver.disconnect();cancelAnimationFrame(followFrame);destroy();};return controller;
};})();
