/* Original chapter artwork with synchronized physical and systems state. */
(()=>{'use strict';window.MLSysFigureLessons=window.MLSysFigureLessons||{};
window.MLSysFigureLessons["original-v4-11-nonholonomic-base"]=async(root,context)=>{
 if(!context.verifiedArtwork||!window.MLSysOriginalPlayer)throw Error('Verified original artwork and shared player required');
 root.classList.add("original-v4-11-nonholonomic-base");
 const svg=context.verifiedArtwork.cloneNode(true),NS='http://www.w3.org/2000/svg',box=svg.viewBox.baseVal,W=box.width,H=box.height;
 const D={};
 const node=(tag,attrs={},text)=>{const n=document.createElementNS(NS,tag);for(const[k,v]of Object.entries(attrs))n.setAttribute(k,v);if(text!==undefined)n.textContent=text;if(tag==='text'&&attrs.fill)n.style.setProperty('fill',attrs.fill,'important');return n;};
 svg.querySelectorAll('text').forEach(n=>{const f=n.getAttribute('fill');if(f)n.style.setProperty('fill',f,'important');});
 const overlay=node('g',{'data-original-state-overlay':''});svg.append(overlay);
 const canvas=document.createElement('div');canvas.className='v4life-canvas';canvas.tabIndex=0;canvas.setAttribute('aria-label','Original chapter diagram. Swipe to inspect; Expand provides more room.');canvas.append(svg);
 const live=document.createElement('p');live.className='v4life-live';const explanation=document.createElement('p');explanation.className='v4life-explanation';const cue=document.createElement('p');cue.className='v4life-cue';cue.textContent='Swipe the diagram to inspect it, or choose Expand.';
 const f=v=>String(Number(v.toFixed(4))),set=(n,a)=>{for(const[k,v]of Object.entries(a))n.setAttribute(k,v);};
 const follow=(x,y=H/2)=>{const scale=svg.getBoundingClientRect().width/W;canvas.scrollLeft=Math.max(0,(x-box.x)*scale-canvas.clientWidth/2);};
 // The shared player writes descriptions as plain text after render().
 function typeset(el,text){
  const fragments=text.split(/(ω_z|v_[xy])/g).map((part,i)=>{
   if(i%2===0)return part;
   const sub=document.createElement('sub');
   sub.textContent=part[2];
   return [part[0],sub];
  });
  el.replaceChildren(...fragments.flat());
 }
 function formatNarration(){
  const paragraph=root.querySelector('.mlsys-original-narration p');
  if(paragraph?.textContent.includes('_'))typeset(paragraph,paragraph.textContent);
  const spoken=root.querySelector('.mlsys-original-sr[aria-live]');
  if(spoken?.textContent.includes('_'))spoken.textContent=spoken.textContent.replace(/(ω|v)_([xyz])/g,'$1 sub $2');
 }
 const state=(values,text,detail)=>{root.dataset.values=JSON.stringify(values);typeset(live,text);typeset(explanation,detail);};
 if(svg.dataset.mlsysArtworkKind!=='png')throw Error('Reviewed nonholonomic PNG required');overlay.setAttribute('data-motion-object','current-base');
 // Coordinates in the reviewed PNG. Cover only the old arc, below the wheel and above ω.
 const green='#1A4D3E',gray='#4A5568';
 overlay.append(
  node('rect',{x:440,y:1880,width:360,height:110,fill:'#fff'}),
  node('path',{d:'M454 1900 Q614 2037 765 1907',fill:'none',stroke:green,'stroke-width':9,'stroke-linecap':'round'}),
  node('path',{d:'M766 1907 L729 1916 L751 1941 Z',fill:green,stroke:green,'stroke-width':9,'stroke-linejoin':'round'})
 );
 const cx=2524,y0=1569,yg=522,scale=(y0-yg)/1.7;
 const bw=.9*scale,bh=.6*scale,wheel=.09*scale;
 // Leave room for the corner sweeping past the headings on the final turn.
 // The title strip ends at y=214 and the first dashed edge starts at y=240.
 const radius=Math.hypot(bw/2+W*.0015,bh/2+W*.0015);
 const lift=Math.ceil(214+26+radius-yg);
 // Reuse only the title strip in the artwork's coordinates. A nested SVG
 // would inherit the canvas sizing and scale the entire plot a second time.
 const artwork=svg.querySelector('image');
 artwork.id=context.outer.id+'-base-art';
 const strip=node('clipPath',{id:artwork.id+'-titles'});
 strip.append(node('rect',{width:W,height:230}));
 const defs=node('defs');
 defs.append(strip);
 svg.prepend(defs);
 const titles=node('use',{href:'#'+artwork.id,'clip-path':`url(#${strip.id})`,transform:`translate(0 ${-lift})`});
 const titleStrip=node('rect',{width:W,height:230,fill:'#fff'});
 overlay.append(titleStrip,titles);
 const endpoints=[y0,yg].map(y=>{
  const group=node('g',{transform:`translate(${cx} ${y})`});
  // Restore the wheel under the old tip and use the printed ghost's inset.
  const tip=.18*scale,base=tip-.14*scale;
  group.append(
   node('rect',{x:-74,y:-270,width:148,height:86,fill:'#fff'}),
   node('rect',{x:-.13*scale,y:-(bh+wheel)/2,width:.26*scale,height:wheel,fill:green}),
   node('path',{d:`M0 ${-tip} L${-.1*scale} ${-base} H${.1*scale} Z`,fill:gray})
  );
  const occupied=node('rect',{x:-290,y:-290,width:580,height:580,fill:'#fff'});
  group.append(occupied);
  overlay.append(group);
  return {y,occupied};
 });
 const body=node('g');
 body.append(node('rect',{x:-bw/2,y:-bh/2,width:bw,height:bh,fill:'#EEF3F1',stroke:green,'stroke-width':W*.003}));
 for(const s of[-1,1])body.append(node('rect',{x:-bw*.15,y:s*bh/2-bh*.07,width:bw*.3,height:bh*.14,fill:green}));
 body.append(node('path',{d:`M ${bw*.3} ${-bh*.13} L ${bw*.46} 0 L ${bw*.3} ${bh*.13} Z`,fill:green}));
 const active=node('text',{x:cx,'text-anchor':'middle','font-size':76,'font-weight':'700',textLength:248,lengthAdjust:'spacingAndGlyphs',fill:green},'current');
 overlay.append(body,active);
 const focusGuard=node('path',{fill:'none',stroke:'none','data-mlsys-focus':''});
 // The direct step is one plot unit left of the bases, halfway up the drive.
 const arm=.09*scale;
 const cross=node('g',{transform:`translate(${cx-scale} ${(y0+yg)/2})`,'stroke-linecap':'square'});
 const diagonals=`M${-arm} ${-arm} L${arm} ${arm} M${-arm} ${arm} L${arm} ${-arm}`;
 cross.append(node('path',{d:diagonals,stroke:'#fff','stroke-width':W*.008}),
              node('path',{d:diagonals,stroke:'#A51C30','stroke-width':W*.006}));
 overlay.append(focusGuard,cross);
 const key=document.createElement('p');key.className='v4life-key';key.textContent="Expand shows both panels.";
 function camera(){
  const compact=matchMedia('(max-width:700px)').matches&&!root.closest('dialog');
  // Reserve the jump button's touch height between the hint and the title strip.
  key.toggleAttribute('data-mlsys-keep',compact);
  titleStrip.toggleAttribute('data-mlsys-keep',compact);
  // The gap between v and the crossed-out step spans x = 1453 to 1517.
  const panel=root.dataset.lessonCommittedIndex==='0'?'100 0 1385 2214':'1485 0 1960 2214';
  svg.setAttribute('viewBox',compact?panel:`0 0 ${W} ${H}`);
  syncRatio();
 }
 function syncRatio(){const v=svg.getAttribute('viewBox').split(/\s+/).map(Number);if(svg.getAttribute('width')!==String(v[2]))svg.setAttribute('width',String(v[2]));if(svg.getAttribute('height')!==String(v[3]))svg.setAttribute('height',String(v[3]));focusGuard.setAttribute('d',`M${(v[0]+v[2]*.08).toFixed(1)},${(v[1]+v[3]*.08).toFixed(1)}h${(v[2]*.84).toFixed(1)}v${(v[3]*.84).toFixed(1)}h-${(v[2]*.84).toFixed(1)}z`);}
 let cameraFrame=0;const cameraObserver=new ResizeObserver(()=>{cancelAnimationFrame(cameraFrame);cameraFrame=requestAnimationFrame(camera);});cameraObserver.observe(root);
 const states=[{"offset": 0, "theta": 0, "blocked": false}, {"offset": 0, "theta": 0, "blocked": true}, {"offset": 0, "theta": 90, "blocked": false}, {"offset": 0.85, "theta": 90, "blocked": false}, {"offset": 1.7, "theta": 90, "blocked": false}, {"offset": 1.7, "theta": 0, "blocked": false}],steps=[
  {label:"Start at the reference pose",description:"At the initial pose (zero offset, heading θ = 0°), the differential-drive wheels in panel (a), separated by track width b, permit only forward speed v and yaw rate ω_z about the center of the axle, so the instantaneous sideways velocity is v_y = 0."},
  {label:"Reject the direct sideways step",description:"A direct sideways step toward the offset is rejected (red cross) because it would require v_y ≠ 0 along the wheel axle, violating the nonholonomic rolling constraint."},
  {label:"Turn in place",description:"Stage 1 of the 3-stage maneuver commands opposite wheel speeds around the fixed axle center (v = 0, ω_z > 0) to turn the base counterclockwise to θ = 90° with 0 sideways wheel slip."},
  {label:"Drive along the new heading",description:"Stage 2 rolls forward in the body frame (v > 0, v_y = 0, ω_z = 0) along heading θ = 90°. The base is halfway to the lateral offset."},
  {label:"Reach the offset",description:"Continuing pure forward rolling along θ = 90° brings the axle center to the full lateral offset while body-frame sideways wheel velocity remains 0 throughout the drive."},
  {label:"Turn back",description:"Stage 3 turns the base in place by 90° clockwise, back to heading θ = 0°, at the full sideways offset and without wheel slip. The cost is two quarter turns in addition to the drive, instead of one direct step."}
 ];
 function draw(s){
  camera();
  if(!key.isConnected)canvas.before(key);
  const y=y0-scale*s.offset;
  const occupied=endpoints.find(e=>s.theta>0&&Math.abs(y-e.y)<(bw+bh+wheel)/2+W*.0015);
  for(const endpoint of endpoints)set(endpoint.occupied,{visibility:endpoint===occupied?'visible':'hidden'});
  set(body,{visibility:s.theta===0?'hidden':'visible',transform:`translate(${cx} ${y}) rotate(${-s.theta})`});
  set(active,{y:y+(s.theta===0?84:26),stroke:'#fff','stroke-width':W*.006,'paint-order':'stroke'});
  set(cross,{visibility:s.blocked?'visible':'hidden'});
  const motion=s.theta>0&&s.theta<90?(s.offset>0?'turning back in place':'turning in place'):s.theta===90?(s.offset===1.7?'at offset, before final turn':'heading aligned for forward rolling'):'original heading';
  const offset=s.offset===0?'Zero offset':s.offset===1.7?'Full lateral offset':s.offset===.85?'Halfway to the lateral offset':'Moving toward the lateral offset';
  state({offset_units:s.offset,heading_deg:s.theta,body_lateral_velocity:0,blocked:!!s.blocked},
   `${offset} · heading θ = ${f(s.theta)}° · body lateral velocity v_y = 0 · ${motion}`,
   `Nonholonomic constraint: [v_x, v_y, ω_z] = [v, 0, ω_z]. ${s.blocked?'A direct sideways step would require v_y ≠ 0 along the wheel axle. The axle center remains at zero offset.':'World-sideways displacement is accumulated only while rolling forward (v_x = v, v_y = 0) along the turned 90° heading.'} ${occupied?'The dashed outline at the other endpoint shows the base at its driving heading.':'The dashed outlines in panel (b) show the base at its driving heading.'}`);
  follow(cx);
 }
 function render(i,{stage,details}){
  root.dataset.lessonCommittedIndex=String(i);
  if(!canvas.isConnected)stage.append(key,canvas,cue);
  if(details&&!live.isConnected)details.append(live,explanation);
  draw(states[i]);
  root.dataset.sceneStep=String(i);
  queueMicrotask(formatNarration);
 }
 function transition({from,to,onFrame}){if(to!==from+1)return;const a=states[from],b=states[to];onFrame(p=>{const s={...a};for(const k of Object.keys(b))s[k]=typeof b[k]==='number'&&typeof a[k]==='number'?a[k]+(b[k]-a[k])*p:(p===1?b[k]:a[k]);draw(s);});}
 const controller=window.MLSysOriginalPlayer.create({root,outer:context.outer,layout:'compact',title:"How can the base reach a sideways offset without rolling sideways?",intro:"Step through the 3-stage turn-drive-turn maneuver to see how a differential-drive base reaches a sideways offset with no sideways wheel slip.",scope:"Kinematic differential-drive model (not a timed trajectory or collision certificate): body-frame velocity twist [v_x, v_y, ω_z] = [v, 0, ω_z] from wheel track width b with sideways wheel velocity v_y = 0 at every instant, initial reference pose (zero offset, heading θ = 0°), and target lateral pose (full sideways offset, heading θ = 0°) reached via a 3-stage 90° turn, forward roll, and -90° turn back.",steps,render,transition});
 const scope=root.querySelector('.mlsys-original-scope');
 if(scope)typeset(scope,scope.textContent);
 const destroy=controller.destroy;controller.destroy=()=>{cameraObserver.disconnect();cancelAnimationFrame(cameraFrame);destroy();};return controller;
};})();
