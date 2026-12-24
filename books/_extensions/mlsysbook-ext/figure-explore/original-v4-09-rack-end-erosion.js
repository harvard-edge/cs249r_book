/* Original chapter artwork with synchronized physical and systems state. */
(()=>{'use strict';window.MLSysFigureLessons=window.MLSysFigureLessons||{};
window.MLSysFigureLessons["original-v4-09-rack-end-erosion"]=async(root,context)=>{
 if(!context.verifiedArtwork||!window.MLSysOriginalPlayer)throw Error('Verified original artwork and shared player required');
 root.classList.add("original-v4-09-rack-end-erosion");
 const svg=context.verifiedArtwork.cloneNode(true),NS='http://www.w3.org/2000/svg',box=svg.viewBox.baseVal,W=box.width,H=box.height;
 const D={"clear_mm": 1100.0, "localization_mm": 50.0, "margin_mm": 100.0, "speed_mm_s": 1600.0, "dispatch_ms": 51.6, "expiry_ms": 593.7499999999999};
 const node=(tag,attrs={},text)=>{const n=document.createElementNS(NS,tag);for(const[k,v]of Object.entries(attrs))n.setAttribute(k,v);if(text!==undefined)n.textContent=text;if(tag==='text'&&attrs.fill)n.style.setProperty('fill',attrs.fill,'important');return n;};
 svg.querySelectorAll('text').forEach(n=>{const f=n.getAttribute('fill');if(f)n.style.setProperty('fill',f,'important');});
 const overlay=node('g',{'data-original-state-overlay':''});svg.append(overlay);
 const canvas=document.createElement('div');canvas.className='v4life-canvas';canvas.tabIndex=0;canvas.setAttribute('aria-label','Original chapter diagram. Swipe to inspect; Expand provides more room.');canvas.append(svg);
 const live=document.createElement('p');live.className='v4life-live';const explanation=document.createElement('p');explanation.className='v4life-explanation';const cue=document.createElement('p');cue.className='v4life-cue';cue.textContent='Swipe the diagram to inspect it, or choose Expand.';
 const f=v=>String(Number(v.toFixed(4))),set=(n,a)=>{for(const[k,v]of Object.entries(a))n.setAttribute(k,v);};
 const follow=(x,y=H/2)=>{const scale=svg.getBoundingClientRect().width/W;canvas.scrollLeft=Math.max(0,(x-box.x)*scale-canvas.clientWidth/2);};
 const state=(values,text,detail)=>{root.dataset.values=JSON.stringify(values);live.textContent=text;explanation.textContent=detail;};
 if(svg.dataset.mlsysArtworkKind!=='png')throw Error('Reviewed rack PNG required');const cx=W*.6305,cy=H*.2353,pxPerMm=W*(.6305-.4315)/D.clear_mm;
 // Restore the printed gap dimension on the player copy of the 3400 × 3981 raster.
 // The old pointer crosses the rack edge at y=937 and ends on the hull at y=1029.
 const ink='#1A202C', red='#CB202D';
 const annotation=(x,y,anchor,fill,first,second)=>{
  const label=node('text',{x,y,'text-anchor':anchor,'font-family':'Arial, sans-serif','font-size':75,fill,'aria-label':first+' '+second});
  label.append(node('tspan',{x},first),node('tspan',{x,dy:90},second));
  return label;
 };
 overlay.append(
  node('rect',{x:1300,y:920,width:28,height:114,fill:'#fff'}),
  node('rect',{x:840,y:760,width:490,height:175,fill:'#E2E8F0'}),
  node('rect',{x:1300,y:934,width:28,height:7,fill:'#A0AEC0'}),
  node('rect',{x:1300,y:1024,width:28,height:10,fill:'#1A4D3E'}),
  node('path',{d:'M1024 937V1029 M1012 962L1024 937L1036 962 M1012 1004L1024 1029L1036 1004',fill:'none',stroke:ink,'stroke-width':6}),
  node('path',{d:'M717 1091L790 983H1024',fill:'none',stroke:ink,'stroke-width':4.5}),
  annotation(717,1170,'middle',ink,'side gap','150 mm')
 );
 // Restore the disc color under the raster lettering before drawing the moving arc.
 // The new label starts beyond the expiry radius, with a leader back to the small ring.
 overlay.append(
  node('rect',{x:2190,y:985,width:390,height:170,fill:'#F3DBD9'}),
  node('path',{d:'M2193 950L2745 1025',fill:'none',stroke:red,'stroke-width':4.5}),
  annotation(2765,1050,'start',red,'at dispatch','83 mm')
 );
 // The disc ends at y=1526 and the dimension arrow starts at y=1575.
 const barY=1532;
 // The lower rack ends at row 1986 and panel (b) starts at row 2258.
 // Protect all of panel (a), including the cross-aisle hatching above the focus.
 const rackBottom=1986, plotTop=2258;
 overlay.append(node('rect',{x:0,y:0,width:W,height:rackBottom,fill:'none','data-mlsys-keep':'rack-and-hidden-cross-aisle'}));
 const axisGuard=node('rect',{x:0,y:plotTop,width:W,height:H-plotTop,fill:'none','data-mlsys-keep':'time-axis'});
 const reach=node('circle',{cx,cy,r:0,fill:'#A51C30','fill-opacity':.15,stroke:'#A51C30','stroke-width':W*.003,'data-motion-object':'possible-reach'}),erodedBar=node('rect',{x:W*.4315,y:barY,width:0,height:H*.009,fill:'#A51C30','fill-opacity':.25}),certificate=node('rect',{x:W*.4315,y:barY,width:0,height:H*.009,fill:'#007A87','data-motion-object':'certified-depth'}),point=node('circle',{r:W*.009,stroke:'#fff','stroke-width':W*.0025,fill:'#007A87'});const defs=node('defs'),clip=node('clipPath',{id:'v4-rack-floor',clipPathUnits:'userSpaceOnUse'});clip.append(node('path',{d:`M ${cx} 0 H ${W} V ${H} H 0 V ${cy} H ${cx} Z`}));defs.append(clip);svg.append(defs);reach.setAttribute('clip-path','url(#v4-rack-floor)');const focusGuard=node('path',{fill:'none',stroke:'none','data-mlsys-focus':''});overlay.append(focusGuard,axisGuard,erodedBar,reach,certificate,point);
 // The active disc passes behind these printed labels in the verified chapter PNG.
 const reachMask = node('mask', {id:'v4-rack-print-labels', maskUnits:'userSpaceOnUse', x:0, y:0, width:W, height:H});
 reachMask.append(node('rect', {width:W, height:H, fill:'white'}),
  node('rect', {x:W*.671, y:H*.059, width:W*.19, height:H*.053, fill:'black'}),
  node('path', {d:`M ${W*.78} ${H*.162} l ${W*.08} ${-H*.04} l ${W*.014} ${H*.022} l ${-W*.08} ${H*.04} Z`, fill:'black'}));
 defs.append(reachMask);
 reach.setAttribute('mask', 'url(#v4-rack-print-labels)');
 const currentColor = '#8B2338';
 const labelX = cx - W*.038, labelY = H*.085;
 const reachLabel = node('text', {x:labelX, y:labelY, 'text-anchor':'end', 'font-size':W*.022,
  'font-weight':600, fill:currentColor, 'data-mlsys-keep':'current-reach-label'});
 const reachLeader = node('path', {fill:'none', stroke:currentColor, 'stroke-width':W*.002});
 const reachTip = node('circle', {cx, r:W*.005, fill:currentColor, stroke:'white', 'stroke-width':W*.0015});
 overlay.append(reachLeader, reachTip, reachLabel);
 const key=document.createElement('p');key.className='v4life-key';key.textContent="The mobile view shows the stationary hull and the maximum advance from the rack end. Expand includes the original erosion plot.";
 key.setAttribute('data-mlsys-keep','mobile-key');
 let lastState=null;
 function camera(){const compact=matchMedia('(max-width:700px)').matches&&!root.closest('dialog')&&(!lastState||lastState.age<350);svg.setAttribute('viewBox',compact?`${W*.15} 0 ${W*.8} ${H*.53}`:`0 0 ${W} ${H}`);syncRatio();
  key.hidden=!compact;
  canvas.classList.toggle('v4life-both-panels',!compact);
  axisGuard.setAttribute('display',compact?'none':'inline');
  const viewportWidth = svg.viewBox.baseVal.width;
  if (canvas.clientWidth) {
   const fontSize = Math.min(W*.037, Math.max(W*.022, 11*viewportWidth/canvas.clientWidth));
   reachLabel.setAttribute('font-size', fontSize);
  }
 }
 function syncRatio(){const v=svg.getAttribute('viewBox').split(/\s+/).map(Number);if(svg.getAttribute('width')!==String(v[2]))svg.setAttribute('width',String(v[2]));if(svg.getAttribute('height')!==String(v[3]))svg.setAttribute('height',String(v[3]));
  // Leave the blank band between panels available to the shared step chip.
  const top=v[1]+v[3]*.08, height=Math.min(v[3]*.84,rackBottom-top);
  focusGuard.setAttribute('d',`M${(v[0]+v[2]*.08).toFixed(1)},${top.toFixed(1)}h${(v[2]*.84).toFixed(1)}v${height.toFixed(1)}h-${(v[2]*.84).toFixed(1)}z`);
 }
 let cameraFrame=0;const cameraObserver=new ResizeObserver(()=>{cancelAnimationFrame(cameraFrame);cameraFrame=requestAnimationFrame(camera);});cameraObserver.observe(root);
 const states=[{"age": 0}, {"age": 51.6}, {"age": 200}, {"age": 400}, {"age": 593.7499999999999}],steps=[{"label": "Capture the scene", "description": "At capture (t = 0.0 ms), subtracting 50 mm localization error and 100 mm protective clearance from the 1,100 mm rack-end distance leaves 950 mm of certified depth ahead (teal bar), while the 150 mm side gap abreast already certifies 0 mm. The dashed outer arc shows how far a person starting at the rack end could advance by expiry."}, {"label": "Account for the dispatch age", "description": "At completion: At dispatch (t = 51.6 ms), the small ring marks the maximum advance from the rack end at 1.6 m/s. That advance of 82.6 mm reduces certified depth ahead to 867.4 mm before memory receives the frame."}, {"label": "Track the maximum advance", "description": "At completion: At t = 200.0 ms without a fresh cross-aisle view, the solid red arc in panel (a) marks a maximum advance of 320.0 mm from the rack end. The teal bar shows 630.0 mm of certified depth ahead."}, {"label": "Lose most of the depth ahead", "description": "At completion: At t = 400.0 ms, a person starting at the rack end could have advanced 640.0 mm. Panel (b) shows 310.0 mm of certified free depth remaining ahead of the hull."}, {"label": "Expire the claim ahead", "description": "At completion: At 593.75 ms the solid reach boundary meets the dashed expiry arc, 150 mm short of the hull. That gap covers only localization error and protective clearance, so certified depth ahead falls to zero."}];
 steps.forEach(step=>{step.description=step.description.replace(/^At completion: /,'');});
 function draw(s){lastState=s;camera();if(!key.isConnected)canvas.before(key);const initial=D.clear_mm-D.localization_mm-D.margin_mm,reachMm=s.age===D.expiry_ms?initial:D.speed_mm_s*s.age/1000,depth=Math.max(0,initial-reachMm),radius=reachMm*pxPerMm;set(reach,{r:radius});
 const tipY = cy - radius;
 reachLabel.textContent = `Max. advance ${Number(reachMm.toFixed(1))} mm`;
 reachTip.setAttribute('cy',tipY);
 reachLeader.setAttribute('d',`M ${labelX+W*.006} ${labelY-W*.006} H ${cx-W*.012} L ${cx} ${tipY}`);
 set(certificate,{width:depth*pxPerMm});set(erodedBar,{x:W*.4315+depth*pxPerMm,width:Math.max(0,(initial-depth)*pxPerMm)});// Verified 3400 × 3981 PNG: 0 mm blue-tail center y=3630.5; 1000 mm grid center y=2425.
set(point,{cx:W*(.116+.847*s.age/700),cy:3630.5+(2425-3630.5)*depth/1000});
state({age_ms:s.age,reach_mm:reachMm,certified_ahead_mm:depth,certified_abreast_mm:0,hull_moved:false,expired:depth<=1e-9},`Capture age t = ${f(s.age)} ms · maximum advance from the rack end v_h t = ${f(reachMm)} mm · certified ahead depth = ${f(depth)} mm · abreast = 0 mm`,`d_cert(t) = max(0, D_clear − δ_loc − δ_margin − v_h t) = max(0, 1100 − 50 − 100 − 1.6 × ${f(s.age)}) = ${f(depth)} mm. Abreast of the rack end, d_free = 150 mm leaves 150 − 50 − 100 = 0 mm even at t = 0 ms.`);follow(cx);}
 function render(i,{stage,details}){root.dataset.lessonCommittedIndex=String(i);if(!canvas.isConnected)stage.append(canvas,cue);if(details&&!live.isConnected)details.append(live,explanation);draw(states[i]);root.dataset.sceneStep=String(i);}
 function transition({from,to,onFrame}){if(to!==from+1)return;const a=states[from],b=states[to];onFrame(p=>{const s={...a};for(const k of Object.keys(b))s[k]=typeof b[k]==='number'&&typeof a[k]==='number'?a[k]+(b[k]-a[k])*p:(p===1?b[k]:a[k]);draw(s);});}
 const controller=window.MLSysOriginalPlayer.create({root,outer:context.outer,layout:'compact',intro:'Track how a 1.6 m/s walking-speed bound erodes the 950 mm of certified free depth ahead of the hull as the observation ages.',title:"What does an aging free-space claim still certify?",scope:"Stationary hull 1,100 mm (1.10 m) short of an occluded rack corner with δ_loc = 50 mm localization bound, δ_margin = 100 mm protective clearance, and ISO 13855 walking-speed bound v_h = 1.6 m/s (1.6 mm/ms). Panel (a) shows the maximum advance of a person starting at the rack end. The small ring marks that advance at dispatch and the dashed arc marks it at expiry. Panel (b) plots certified free depth max(0, d_free − δ_loc − δ_margin − v_h t).",steps,render,transition});const destroy=controller.destroy;controller.destroy=()=>{cameraObserver.disconnect();cancelAnimationFrame(cameraFrame);destroy();};return controller;
};})();
