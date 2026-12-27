/* Original chapter artwork with synchronized physical and systems state. */
(()=>{'use strict';window.MLSysFigureLessons=window.MLSysFigureLessons||{};
window.MLSysFigureLessons["original-v4-frame-staleness-error"]=async(root,context)=>{
 if(!context.verifiedArtwork||!window.MLSysOriginalPlayer)throw Error('Verified original artwork and shared player required');
 root.classList.add("original-v4-frame-staleness-error");
 const svg=context.verifiedArtwork.cloneNode(true),NS='http://www.w3.org/2000/svg',box=svg.viewBox.baseVal,W=box.width,H=box.height;
 const D={"frame_ms": 16.666666666666668, "initial_mm": 0.1, "drift_mm_s": 12.0, "lever_mm": 150.0, "omega_rad_s": 0.3, "tolerance_mm": 1.0};
 const node=(tag,attrs={},text)=>{const n=document.createElementNS(NS,tag);for(const[k,v]of Object.entries(attrs))n.setAttribute(k,v);if(text!==undefined)n.textContent=text;if(tag==='text'&&attrs.fill)n.style.setProperty('fill',attrs.fill,'important');return n;};
 svg.querySelectorAll('text').forEach(n=>{const f=n.getAttribute('fill');if(f)n.style.setProperty('fill',f,'important');});
 const overlay=node('g',{'data-original-state-overlay':''});svg.append(overlay);
 const canvas=document.createElement('div');canvas.className='v4life-canvas';canvas.tabIndex=0;canvas.setAttribute('aria-label','Original chapter diagram. Swipe to inspect; Expand provides more room.');canvas.append(svg);
 const live=document.createElement('p');live.className='v4life-live';const explanation=document.createElement('p');explanation.className='v4life-explanation';const cue=document.createElement('p');cue.className='v4life-cue';cue.textContent='Swipe the diagram to inspect it, or choose Expand.';
 const f=v=>String(Number(v.toFixed(4))),set=(n,a)=>{for(const[k,v]of Object.entries(a))n.setAttribute(k,v);};
 const follow=(x,y=H/2)=>{const scale=svg.getBoundingClientRect().width/W;canvas.scrollLeft=Math.max(0,(x-box.x)*scale-canvas.clientWidth/2);};
 const state=(values,text,detail)=>{root.dataset.values=JSON.stringify(values);live.textContent=text;explanation.textContent=detail;};
 const physical=[...svg.querySelectorAll('g')].find(n=>n.id.endsWith('physical-state')||n.querySelector('line[x1="243"][x2="328"]'));if(!physical)throw Error('Source physical wrist geometry changed');
const link=physical.querySelector('line'),circles=physical.querySelectorAll('circle'),finger=circles[1],wrist=circles[0];
const error=[...svg.querySelectorAll('line')].find(n=>n.getAttribute('x1')==='224'&&n.getAttribute('y1')==='90');
const drift=svg.querySelector('line[x1="220"][y1="377"]'),ticks=svg.querySelector('path[d^="M 220 372 V"]');
const guide=svg.querySelector('line[x1="243"][x2="243"]'),arcY=Number(guide.getAttribute('y2'));
const invalid=node('text',{x:375,y:215,'text-anchor':'middle','font-size':12,'font-weight':'700',fill:'#A51C30',stroke:'#fff','stroke-width':4.5,'paint-order':'stroke'},'STALE EDGE: INVALID');const focusGuard=node('path',{fill:'none',stroke:'none','data-mlsys-focus':''});overlay.append(focusGuard,invalid);
const centerX=220,centerY=90,radius=270,toleranceRadius=72;
// The ring marks the motion remaining after the initial error consumes part of the tolerance.
const unitsPerMm=toleranceRadius/(D.tolerance_mm-D.initial_mm);
const limitAgeMs=1000*(D.tolerance_mm-D.initial_mm)/(D.drift_mm_s+D.lever_mm*D.omega_rad_s);
const tolerance=svg.querySelector('circle[cx="220"][cy="90"][r="18"]');
const guidePoint=svg.querySelector('circle[cx="243"][cy="90"]');
set(tolerance,{r:toleranceRadius,'data-tolerance-ring':''});
set(finger,{r:3,'data-error-tip':''});
const fingerLabel=[...physical.querySelectorAll('text')].find(n=>n.textContent==='finger'),wristLabel=[...physical.querySelectorAll('text')].find(n=>n.textContent==='wrist'),leverLabel=[...physical.querySelectorAll('text')].find(n=>n.textContent.startsWith('r'));
const sub=text=>node('tspan',{'baseline-shift':'sub','font-size':'78%'},text);
const wide={'data-wide-label':''};
let transLabel,toolLabel,rotLabel,jointLabel;
for(const t of svg.querySelectorAll('text')){
 const txt=t.textContent||'';
 set(t,{'data-mlsys-keep':'',stroke:'#fff','stroke-width':3.5,'paint-order':'stroke'});
 if(txt.includes('Slot tolerance')){
  t.replaceChildren(node('tspan',wide,'Remaining tolerance '),'r',sub('tol'),' − e',sub('0'));
  set(t,{x:centerX,y:10,'text-anchor':'middle'});
 }else if(txt.includes('erot')||txt.includes('e_rot'))rotLabel=t;
 else if(txt.includes('vdrift')||txt.includes('v_drift'))transLabel=t;
 else if(txt.includes('etool')||txt.includes('e_tool'))toolLabel=t;
 else if(txt.includes('Stale-edge pose')){
  set(t,{...wide,x:201,'text-anchor':'end'});
  set(t.querySelector('tspan[baseline-shift="baseline"]'),{dx:3});
 }
 else if(txt.includes('Current pose'))set(t,wide);
 else if(txt.includes('Δθ')){jointLabel=t;set(t,wide);}
}
// On phones keep each symbol and its subscript beside its arrow.
for(const label of [transLabel,rotLabel,toolLabel]){
 const equation=node('tspan',wide);
 equation.append(...Array.from(label.childNodes).slice(2));
 label.append(equation);
}
set(invalid,{'data-mlsys-keep':''});
set(ticks,{'data-mlsys-keep':''});
const jointArc=[...svg.querySelectorAll('path')].find(n=>n.getAttribute('d')?.startsWith('M 243 280 A')),tipArc=[...svg.querySelectorAll('path')].find(n=>n.getAttribute('d')?.startsWith('M 243 78 A'));
 const key=document.createElement('p');key.className='v4life-key';key.textContent=`The dashed arm marks capture. The calculation includes the initial error. The diagram shows only the drift and sweep since capture, so the green ring marks the tolerance that remains after the 0.10 mm initial error. The fingertip reaches the ring at ${limitAgeMs.toFixed(2)} ms.`;
 let lastState=null;
 function camera(){
  const compact=matchMedia('(max-width:700px)').matches&&!root.closest('dialog');
  // Leave room below the drift equation (baseline 392) for the step strip.
  // The phone warning sits above the ring, clear of the moving arm.
  svg.setAttribute('viewBox',compact?'130 -28 216 440':'88 -4 412 428');
  root.classList.toggle('v4-compact-pose',compact);
  set(invalid,compact?{x:238,y:-11}:{x:375,y:215});
  set(rotLabel,compact?{x:250,y:64}:{x:357,y:65});
  set(toolLabel,compact?{x:207,y:93,'text-anchor':'end'}:{x:318,y:143,'text-anchor':'start'});
  syncRatio();
 }
 function syncRatio(){const v=svg.getAttribute('viewBox').split(/\s+/).map(Number);if(svg.getAttribute('width')!==String(v[2]))svg.setAttribute('width',String(v[2]));if(svg.getAttribute('height')!==String(v[3]))svg.setAttribute('height',String(v[3]));focusGuard.setAttribute('d',`M${(v[0]+v[2]*.08).toFixed(1)},${(v[1]+v[3]*.08).toFixed(1)}h${(v[2]*.84).toFixed(1)}v${(v[3]*.84).toFixed(1)}h-${(v[2]*.84).toFixed(1)}z`);}
 let cameraFrame=0;const cameraObserver=new ResizeObserver(()=>{cancelAnimationFrame(cameraFrame);cameraFrame=requestAnimationFrame(camera);});cameraObserver.observe(root);
 const states=[{"f": 0, "expired": false}, {"f": 0.25, "expired": false}, {"f": 0.5, "expired": false}, {"f": 0.75, "expired": false}, {f:limitAgeMs/D.frame_ms,expired:false}, {"f": 1, "expired": false}, {"f": 1, "expired": true}],steps=[{"label": "Keep the capture pose fixed", "description": "At capture (Δt = 0.0 ms), the wrist camera observes the latch slot with initial calibration error e₀ = 0.10 mm, well inside the 1.0 mm slot tolerance. The green dashed ring marks the tolerance that remains after this error."}, {"label": "Advance a quarter frame", "description": "At completion: At Δt = 4.2 ms (0.25 frame), the wrist shifts laterally by 0.05 mm at 12 mm/s and rotates at 0.30 rad/s across the 150 mm lever arm for 0.19 mm of tip arc, raising eₜₒₒₗ to 0.34 mm."}, {"label": "Advance half a frame", "description": "At completion: At Δt = 8.3 ms (0.50 frame), the slot stays fixed, but chaining the stale t₀ camera-to-slot edge with the current wrist pose carries the inferred slot along with the wrist. Drift of 0.10 mm and sweep of 0.38 mm add to e₀ = 0.10 mm, for 0.58 mm total error."}, {"label": "Advance three quarters", "description": "At completion: At Δt = 12.5 ms (0.75 frame), rotation sweeps the fingertip 0.56 mm along its arc, and the wrist drifts 0.15 mm laterally. Together with the initial error, these contributions raise the modeled bound to 0.81 mm."}, {label:"Reach the slot tolerance",description:`At ${limitAgeMs.toFixed(2)} ms the modeled error bound reaches the ${D.tolerance_mm.toFixed(1)} mm tolerance. The controller must reject the placement at this point.`}, {"label": "Reach one missed frame", "description": "At completion: At Δt = 16.7 ms (1 full frame), translational drift reaches 0.20 mm and lever-arm sweep reaches 0.75 mm, bringing the aligned error bound to eₜₒₒₗ ≈ 1.05 mm, outside the 1.0 mm slot tolerance."}, {"label": "Expire the stale edge", "description": "At completion: Marking the 16.7 ms mixed-epoch transform chain invalid prevents the controller from aligning the finger to a target with a potential error of 1.05 mm. The loop must query a common epoch or wait for a fresh frame. Even at a common epoch, the initial error and the motion since capture still count against the tolerance."}];
 steps.forEach(step=>{step.description=step.description.replace(/^At completion: /,'');});
 function draw(s){lastState=s;camera();if(!key.isConnected)canvas.before(key);const fraction=s.f,age=D.frame_ms*fraction;
 const trans=D.drift_mm_s*age/1000,rot=D.lever_mm*D.omega_rad_s*age/1000;
 const bound=D.initial_mm+trans+rot;
 // Keep the arm length fixed and show only drift and sweep from the capture pose.
 const theta=Math.asin(unitsPerMm*rot/radius);
 const rise=radius*(1-Math.cos(theta));
 const tipDistance=unitsPerMm*(trans+rot);
 const tx=centerX+Math.sqrt(tipDistance**2-rise**2),ty=centerY+rise;
 const wx=tx-radius*Math.sin(theta);
 const atLimit=Math.abs(bound-D.tolerance_mm)<1e-10;
 const status=atLimit?'at tolerance limit':bound>D.tolerance_mm?'exceeds tolerance':'within tolerance';
 const visibility=fraction>0?'visible':'hidden';
 set(guidePoint,{cx:wx});
 cue.textContent=`Error bound ${bound.toFixed(3)} mm of ${D.tolerance_mm.toFixed(1)} mm · ${status}${s.expired?' · stale edge rejected':''}`;
set(link,{x1:wx,x2:tx,y2:ty});set(fingerLabel,{x:Math.max(tx,centerX+toleranceRadius)+12,y:ty+9,'text-anchor':'start'});set(wristLabel,{x:wx+16});set(leverLabel,{x:(wx+tx)/2+18,y:(360+ty)/2+12});set(transLabel,{x:(centerX+wx)/2,visibility});
for(const label of [toolLabel,rotLabel,jointLabel])set(label,{visibility});
set(jointArc,{d:`M ${wx} 280 A 80 80 0 0 1 ${wx+80*Math.sin(theta)} ${360-80*Math.cos(theta)}`,visibility});set(tipArc,{d:`M ${wx} ${arcY} A ${radius} ${radius} 0 0 1 ${tx} ${arcY+rise}`,visibility});set(wrist,{cx:wx});set(finger,{cx:tx,cy:ty});
set(error,{x1:centerX,y1:centerY,x2:tx,y2:ty,visibility});
set(ticks,{d:`M ${centerX} 372 V 382 M ${wx} 372 V 382`,visibility});
set(drift,{x2:wx,'stroke-width':Math.min(2,(wx-centerX)/6),visibility});set(guide,{x1:wx,x2:wx});set(invalid,{visibility:s.expired?'visible':'hidden'});

state({age_ms:age,translation_mm:trans,rotation_bound_mm:rot,error_bound_mm:bound,tolerance_mm:D.tolerance_mm,expired:!!s.expired},`Transform age Δt = ${f(age)} ms · e_trans = ${f(trans)} mm · e_rot = ${f(rot)} mm · modeled bound = ${f(bound)} / ${D.tolerance_mm.toFixed(1)} mm (${s.expired?'STALE EDGE EXPIRED':status})`,`eₜₒₒₗ ≈ e₀ + v_drift Δt + r_arm ω Δt = 0.10 + ${f(trans)} + ${f(rot)} = ${f(bound)} mm. Lever-arm sweep (150 mm × 0.30 rad/s) contributes 3.75× the lateral drift (12 mm/s). ${s.expired?'Rejecting the mixed-epoch chain stops control alignment to the stale hybrid pose.':''}`);follow((220+tx)/2);}
 function render(i,{stage,details}){root.dataset.lessonCommittedIndex=String(i);if(!canvas.isConnected)stage.append(canvas,cue);if(details&&!live.isConnected)details.append(live,explanation);draw(states[i]);root.dataset.sceneStep=String(i);}
 function transition({from,to,onFrame}){if(to!==from+1)return;const a=states[from],b=states[to];onFrame(p=>{const s={...a};for(const k of Object.keys(b))s[k]=typeof b[k]==='number'&&typeof a[k]==='number'?a[k]+(b[k]-a[k])*p:(p===1?b[k]:a[k]);draw(s);});}
 const controller=window.MLSysOriginalPlayer.create({root,outer:context.outer,layout:'compact',intro:'Advance one 16.7 ms missed frame to see how 0.10 mm initial error, 0.20 mm drift, and 0.75 mm lever-arm sweep reach 1.05 mm against the 1.0 mm tolerance.',title:"Why does a stale transform move the inferred target?",scope:"One missed 60 Hz wrist-camera frame (Δt = 16.7 ms) at the latch-release slot with zero ingestion delay assumed to isolate transform staleness. Parameters: initial error e₀ = 0.10 mm, lateral drift bound v_drift = 12 mm/s, wrist-to-fingertip lever arm r_arm = 150 mm, wrist angular rate ω = 0.30 rad/s, and slot tolerance rₜₒₗ = 1.0 mm. The arm angle is exaggerated. The bound assumes that the initial offset, drift, and sweep all point in the same direction. The fingertip reaches the green ring when the initial error, drift, and sweep together reach the slot tolerance. Deployed systems must use the full capture-to-use age.",steps,render,transition});const destroy=controller.destroy;controller.destroy=()=>{cameraObserver.disconnect();cancelAnimationFrame(cameraFrame);destroy();};return controller;
};})();
