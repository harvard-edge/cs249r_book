/* Original chapter artwork with synchronized physical and systems state. */
(()=>{'use strict';window.MLSysFigureLessons=window.MLSysFigureLessons||{};
window.MLSysFigureLessons["original-v4-frame-staleness-error"]=async(root,context)=>{
 if(!context.verifiedArtwork||!window.MLSysOriginalPlayer)throw Error('Verified original artwork and shared player required');
 root.classList.add("original-v4-frame-staleness-error");
 const svg=context.verifiedArtwork.cloneNode(true),NS='http://www.w3.org/2000/svg',box=svg.viewBox.baseVal,W=box.width;
 const D={"frame_ms": 16.666666666666668, "initial_mm": 0.1, "drift_mm_s": 12.0, "lever_mm": 150.0, "omega_rad_s": 0.3, "tolerance_mm": 1.0};
 const node=(tag,attrs={},text)=>{const n=document.createElementNS(NS,tag);for(const[k,v]of Object.entries(attrs))n.setAttribute(k,v);if(text!==undefined)n.textContent=text;if(tag==='text'&&attrs.fill)n.style.setProperty('fill',attrs.fill,'important');return n;};
 svg.querySelectorAll('text').forEach(n=>{const f=n.getAttribute('fill');if(f)n.style.setProperty('fill',f,'important');});
 const overlay=node('g',{'data-original-state-overlay':''});svg.append(overlay);
 const canvas=document.createElement('div');canvas.className='v4life-canvas';canvas.tabIndex=0;canvas.setAttribute('aria-label','Original chapter diagram. Swipe to inspect; Expand provides more room.');canvas.append(svg);
 const live=document.createElement('p');live.className='v4life-live';const explanation=document.createElement('p');explanation.className='v4life-explanation';const cue=document.createElement('p');cue.className='v4life-cue';cue.textContent='Swipe the diagram to inspect it, or choose Expand.';
 const f=v=>String(Number(v.toFixed(4))),set=(n,a)=>{for(const[k,v]of Object.entries(a))n.setAttribute(k,v);};
 const follow=x=>{const scale=svg.getBoundingClientRect().width/W;canvas.scrollLeft=Math.max(0,(x-box.x)*scale-canvas.clientWidth/2);};
 const state=(values,text,detail)=>{root.dataset.values=JSON.stringify(values);live.textContent=text;explanation.textContent=detail;};
 const physical=svg.querySelector('g[id$="physical-state"]');
 const link=physical.querySelector('line'), [wrist,finger]=physical.querySelectorAll('circle');
 const fingerLabel=[...physical.querySelectorAll('text')].find(n=>n.textContent==='finger');
 const drift=svg.querySelector('line[x1="220"][y1="377"]'), ticks=svg.querySelector('path[d^="M 220 372 V"]');
 const guide=svg.querySelector('line[x1="243"][x2="243"]'), guidePoint=svg.querySelector('circle[cx="243"][cy="90"]');
 const jointArc=svg.querySelector('path[d^="M 243 280 A"]'), tipArc=svg.querySelector('path[d^="M 243 78 A"]');
 const inset=svg.querySelector('g[id$="fingertip-inset"]');
 const tolerance=inset.querySelector('circle'), error=inset.querySelector('line');
 const [divisions,leaders]=inset.querySelectorAll('path');
 const motionLabels=[...svg.querySelectorAll('text')].filter(label=>label.textContent.includes('ω') || label.textContent.includes('vdrift') || label.textContent.includes('erot≈'));
 const centerX=Number(tolerance.getAttribute('cx')), toleranceRadius=Number(tolerance.getAttribute('r'));
 const unitsPerMm=toleranceRadius/D.tolerance_mm;
 const limitAgeMs=1000*(D.tolerance_mm-D.initial_mm)/(D.drift_mm_s+D.lever_mm*D.omega_rad_s);
 // The arm exaggerates motion. Only the inset uses the physical error scale.
 const wristX=220, wristY=360, armLength=270;
 const fullShift=Number(wrist.getAttribute('cx'))-wristX;
 const fullAngle=Math.atan2(Number(finger.getAttribute('cx'))-Number(wrist.getAttribute('cx')),wristY-Number(finger.getAttribute('cy')));
 const invalid=node('text',{x:centerX,y:317,'text-anchor':'middle','font-size':12,'font-weight':'700',fill:'#A51C30'},'STALE EDGE: INVALID');
 const focusGuard=node('path',{fill:'none',stroke:'none','data-mlsys-focus':'',d:'M 120 65 H 485 V 400 H 120 Z'});
 overlay.append(focusGuard,invalid);
 set(tolerance,{'data-tolerance-ring':''});
 set(error,{'data-error-tip':''});
 svg.querySelectorAll('text').forEach(n=>set(n,{'data-mlsys-keep':''}));
 const key=document.createElement('p');
 key.className='v4life-key';
 key.textContent=`The dashed arm marks capture. The inset shows the initial error, drift, and sweep on the same scale as the slot tolerance. The red arrow reaches the ring at ${limitAgeMs.toFixed(2)} ms.`;
 const states=[{"f": 0, "expired": false}, {"f": 0.25, "expired": false}, {"f": 0.5, "expired": false}, {"f": 0.75, "expired": false}, {f:limitAgeMs/D.frame_ms,expired:false}, {"f": 1, "expired": false}, {"f": 1, "expired": true}],steps=[{"label": "Keep the capture pose fixed", "description": "At capture (Δt = 0.0 ms), the wrist camera observes the latch slot with initial calibration error e₀ = 0.10 mm, well inside the 1.0 mm slot tolerance. The green dashed ring marks the full slot tolerance. The red arrow starts with the initial error."}, {"label": "Advance a quarter frame", "description": "At completion: At Δt = 4.2 ms (0.25 frame), the wrist shifts laterally by 0.05 mm at 12 mm/s and rotates at 0.30 rad/s across the 150 mm lever arm for 0.19 mm of tip arc, raising eₜₒₒₗ to 0.34 mm."}, {"label": "Advance half a frame", "description": "At completion: At Δt = 8.3 ms (0.50 frame), the slot stays fixed, but chaining the stale t₀ camera-to-slot edge with the current wrist pose carries the inferred slot along with the wrist. Drift of 0.10 mm and sweep of 0.38 mm add to e₀ = 0.10 mm, for 0.58 mm total error."}, {"label": "Advance three quarters", "description": "At completion: At Δt = 12.5 ms (0.75 frame), rotation sweeps the fingertip 0.56 mm along its arc, and the wrist drifts 0.15 mm laterally. Together with the initial error, these contributions raise the modeled bound to 0.81 mm."}, {label:"Reach the slot tolerance",description:`At ${limitAgeMs.toFixed(2)} ms the modeled error bound reaches the ${D.tolerance_mm.toFixed(1)} mm tolerance. The controller must reject the placement at this point.`}, {"label": "Reach one missed frame", "description": "At completion: At Δt = 16.7 ms (1 full frame), translational drift reaches 0.20 mm and lever-arm sweep reaches 0.75 mm, bringing the aligned error bound to eₜₒₒₗ ≈ 1.05 mm, outside the 1.0 mm slot tolerance."}, {"label": "Expire the stale edge", "description": "At completion: Marking the 16.7 ms mixed-epoch transform chain invalid prevents the controller from aligning the finger to a target with a potential error of 1.05 mm. The loop must query a common epoch or wait for a fresh frame. Even at a common epoch, the initial error and the motion since capture still count against the tolerance."}];
 steps.forEach(step=>{step.description=step.description.replace(/^At completion: /,'');});
 function draw(s){
 if(!key.isConnected)canvas.before(key);
 const fraction=s.f,age=D.frame_ms*fraction;
 const trans=D.drift_mm_s*age/1000,rot=D.lever_mm*D.omega_rad_s*age/1000;
 const bound=D.initial_mm+trans+rot;
 const theta=fullAngle*fraction,wx=wristX+fullShift*fraction;
 const tx=wx+armLength*Math.sin(theta),ty=wristY-armLength*Math.cos(theta);
 const atLimit=Math.abs(bound-D.tolerance_mm)<1e-10;
 const status=atLimit?'at tolerance limit':bound>D.tolerance_mm?'exceeds tolerance':'within tolerance';
 const visibility=fraction>0?'visible':'hidden';
 set(guidePoint,{cx:wx,visibility});
 for(const label of motionLabels)set(label,{visibility});
 cue.textContent=`Error bound ${bound.toFixed(3)} mm of ${D.tolerance_mm.toFixed(1)} mm · ${status}${s.expired?' · stale edge rejected':''}`;
 set(link,{x1:wx,x2:tx,y2:ty});
 set(fingerLabel,{x:tx+12,y:ty+9});
 set(jointArc,{d:`M ${wx} 280 A 80 80 0 0 1 ${wx+80*Math.sin(theta)} ${wristY-80*Math.cos(theta)}`,visibility});
 set(tipArc,{d:`M ${wx} 78 A ${armLength} ${armLength} 0 0 1 ${tx} ${ty-12}`,visibility});
 set(wrist,{cx:wx});
 set(finger,{cx:tx,cy:ty});
 set(ticks,{d:`M ${wristX} 372 V 382 M ${wx} 372 V 382`,visibility});
 set(drift,{x2:wx,'stroke-width':Math.min(2,(wx-wristX)/6),visibility});
 set(guide,{x1:wx,x2:wx,visibility});
 set(invalid,{visibility:s.expired?'visible':'hidden'});

 // Position each tick at the cumulative error, including the initial offset.
 const initialEnd=centerX+unitsPerMm*D.initial_mm;
 const driftEnd=initialEnd+unitsPerMm*trans;
 const tip=centerX+unitsPerMm*bound;
 set(error,{x2:tip,'stroke-width':Math.min(1.8,(tip-centerX)/7)});
 set(divisions,{d:`M ${initialEnd} 210 V 218 M ${driftEnd} 210 V 218`,visibility});
 set(leaders,{d:`M ${(centerX+initialEnd)/2} 210 V 197 H 398`+
  (fraction>0?` M ${(initialEnd+driftEnd)/2} 218 V 232 H 408 M ${(driftEnd+tip)/2} 210 V 197`:'')});
 const labels=inset.querySelectorAll('text');
 set(labels[2],{visibility});
 set(labels[3],{visibility,x:Math.max(445,(driftEnd+tip)/2)});
state({age_ms:age,translation_mm:trans,rotation_bound_mm:rot,error_bound_mm:bound,tolerance_mm:D.tolerance_mm,expired:!!s.expired},`Transform age Δt = ${f(age)} ms · e_trans = ${f(trans)} mm · e_rot = ${f(rot)} mm · modeled bound = ${f(bound)} / ${D.tolerance_mm.toFixed(1)} mm (${s.expired?'STALE EDGE EXPIRED':status})`,`eₜₒₒₗ ≈ e₀ + v_drift Δt + r_arm ω Δt = 0.10 + ${f(trans)} + ${f(rot)} = ${f(bound)} mm. Lever-arm sweep (150 mm × 0.30 rad/s) contributes 3.75× the lateral drift (12 mm/s). ${s.expired?'Rejecting the mixed-epoch chain stops control alignment to the stale hybrid pose.':''}`);follow(centerX);}
 function render(i,{stage,details}){root.dataset.lessonCommittedIndex=String(i);if(!canvas.isConnected)stage.append(canvas,cue);if(details&&!live.isConnected)details.append(live,explanation);draw(states[i]);root.dataset.sceneStep=String(i);}
 function transition({from,to,onFrame}){if(to!==from+1)return;const a=states[from],b=states[to];onFrame(p=>{const s={...a};for(const k of Object.keys(b))s[k]=typeof b[k]==='number'&&typeof a[k]==='number'?a[k]+(b[k]-a[k])*p:(p===1?b[k]:a[k]);draw(s);});}
 const controller=window.MLSysOriginalPlayer.create({root,outer:context.outer,layout:'compact',intro:'Advance one 16.7 ms missed frame to see how 0.10 mm initial error, 0.20 mm drift, and 0.75 mm lever-arm sweep reach 1.05 mm against the 1.0 mm tolerance.',title:"Why does a stale transform move the inferred target?",scope:"One missed 60 Hz wrist-camera frame (Δt = 16.7 ms) at the latch-release slot with zero ingestion delay assumed to isolate transform staleness. Parameters: initial error e₀ = 0.10 mm, lateral drift bound v_drift = 12 mm/s, wrist-to-fingertip lever arm r_arm = 150 mm, wrist angular rate ω = 0.30 rad/s, and slot tolerance rₜₒₗ = 1.0 mm. The arm angle is exaggerated. The bound assumes that the initial offset, drift, and sweep all point in the same direction. The red vector in the inset reaches the green ring when the initial error, drift, and sweep together reach the slot tolerance. Deployed systems must use the full capture-to-use age.",steps,render,transition});return controller;
};})();
