/* Original-artwork Explore mechanism. Shared player owns the pausable clock. */
(()=>{'use strict';
window.MLSysFigureLessons=window.MLSysFigureLessons||{};
window.MLSysFigureLessons["original-v1-preprocessing-fitted-state"]=async(root,context)=>{
 if(!context.verifiedArtwork||!window.MLSysOriginalPlayer)throw Error('Verified original artwork and shared player required');
 const svg=context.verifiedArtwork.cloneNode(true),NS='http://www.w3.org/2000/svg';
 const vb=svg.viewBox.baseVal,W=vb.width,H=vb.height;
 if(!W||!H)throw Error('Original artwork viewBox required');
 root.classList.add("original-v1-preprocessing-fitted-state");
 svg.setAttribute('role','img');svg.setAttribute('aria-label',"Why must validation and serving reuse training-fitted preprocessing state?");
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
 const steps=[{"label": "Isolate the training split", "description": "Only training records x = [10, 20, 30] enter the fitting boundary; held-out validation, test, and live serving inputs stay excluded so their statistics never leak into the fitted preprocessing state."}, {"label": "Fit statistics once", "description": "The Fit operation computes μ = 20.0 and σ = 8.165 once on the training split and writes those frozen parameters alongside the vocabulary."}, {"label": "Seal the shared artifact", "description": "Versioned transformation code and frozen state (μ = 20.0, σ = 8.165) are packaged into a single immutable release artifact carried with the model weights."}, {"label": "Apply the artifact on all three paths", "description": "Training records, validation and test records, and live serving requests all load the same frozen artifact without re-estimating statistics."}, {"label": "Verify raw-record parity", "description": "Feeding raw query x = 50.0 through the shared artifact produces z = (50.0 − 20.0) / 8.165 = +3.67 on every path, so the transformed features agree."}, {"label": "Refit the statistics at serving time", "description": "Refitting on a shifted batch [50, 70, 90] (μ = 70.0, σ = 16.33) maps the exact same x = 50.0 to z = −1.22 instead of +3.67. The standardized feature changes by about 4.90. Feeding the model this different input can change its prediction."}];

 // Box positions in the drawing; the wider view leaves room for the outlines at its edges.
 svg.setAttribute('viewBox',`${vb.x-12} ${vb.y-12} ${W+24} ${H+24}`);
 const boxes=[[0.6,0.4,107.5,36.8,'#008f45'],[164.7,0.4,107.5,36.8,'#e67817'],[328.8,0.4,107.5,36.8,'#006395'],[0.6,60.9,435.7,36.8,'#006395'],[0.6,122,107.5,36.8,'#e67817'],[164.7,122,107.5,36.8,'#e67817'],[328.8,122,107.5,36.8,'#e67817']];
 const dimServing=add('rect',{x:379,y:99,width:7,height:21,fill:'#fff',opacity:.8,visibility:'hidden'});
 const hi=boxes.map(([x,y,w,h,c])=>add('rect',{x:x-1.5,y:y-1.5,width:w+3,height:h+3,rx:3,fill:c,'fill-opacity':'.10',stroke:c,'stroke-width':1.8,visibility:'hidden'}));
 // The two parity lines have baselines at 200.235 and 211.671 in the chapter SVG.
 const parity=add('rect',{x:-1.6,height:10,rx:1.5,'fill-opacity':'.10','stroke-width':1,visibility:'hidden'});
 const tokA=add('circle',{r:4.2,fill:'#006395',stroke:'#fff','stroke-width':1.3,'data-motion-object':'true'});
 const tokB=add('circle',{r:4.2,fill:'#006395',stroke:'#fff','stroke-width':1.3,'data-motion-object':'true',visibility:'hidden'});
 const tokC=add('circle',{r:4.2,fill:'#006395',stroke:'#fff','stroke-width':1.3,'data-motion-object':'true',visibility:'hidden'});
 const badge=add('text',{x:218.5,y:52.5,'text-anchor':'middle','font-size':10,'font-weight':'700',fill:'#006395',stroke:'#fff','stroke-width':3.2,'paint-order':'stroke'},'');

 // Phone frames reference the live artwork, including its overlays. Expand uses the full SVG.
 const scene=mk('g',{id:context.outer.id+'-preprocessing-scene'});
 scene.append(...Array.from(svg.children).filter(el=>el.localName!=='defs'));
 svg.append(scene);
 const phone=mk('svg',{class:'preprocessing-phone',role:'img','aria-label':svg.getAttribute('aria-label')});
 canvas.append(phone);
 // Each crop is [source x, source y, width, height, destination x, destination y].
 const note=[110,40,217,18], lines=[-3,172,217,44];
 const frames=[
  [[-3,-3,277,42,0,0],[...note,30,42]],
  [[162,-3,277,42,0,0],[...note,30,42]],
  [[110,40,217,60,0,0]],
  // Close the blank gaps between the three branches below the shared artifact.
  [[...note,67,0],[43,58.5,351,41.5,0,18.5],...[54.4,218.5,382.6].map((x,i)=>[x-58.5,100,117,63,i*117,60])],
  [[...note,0,0],[...lines,0,20]],
  [[110,40,217,59,0,0],[324,99,117,64,50,59],[...lines,0,126]]
 ];
 function framePhone(i){
  const crops=frames[i],w=Math.max(...crops.map(c=>c[4]+c[2])),h=Math.max(...crops.map(c=>c[5]+c[3]));
  const pad=Math.max(16,Math.ceil(Math.max(w,h)*.06));
  phone.setAttribute('viewBox',[-pad,-pad,w+2*pad,h+2*pad].join(' '));
  phone.replaceChildren(mk('rect',{width:w,height:h,fill:'none','data-mlsys-focus':''}));
  for(const [sx,sy,width,height,x,y] of crops){
   const part=mk('svg',{x,y,width,height,viewBox:[sx,sy,width,height].join(' '),overflow:'hidden'});
   part.append(mk('use',{href:'#'+scene.id}));
   phone.append(part);
  }
 }
 const readouts=[
  'Split boundary: train [10, 20, 30] admitted to Fit · validation/test/serving excluded from Fit',
  'Fitted once on train: μ_train = 20.0, σ_train = 8.165 → frozen state locked',
  'Shared artifact v1: code + frozen (μ = 20.0, σ = 8.165) bundled with model weights',
  'All three paths loaded: train, validation/test, and serving execute identical frozen transform',
  'Parity PASS on raw x = 50.0: z_train = +3.67 · z_val = +3.67 · z_serv = +3.67 (absolute z-score difference = 0.00)',
  'Refit anti-pattern on [50, 70, 90]: μ_refit = 70.0, σ_refit = 16.33 → z_refit = −1.22 vs. +3.67 (absolute z-score difference ≈ 4.90)'
 ];
 function paint(from,to,p){
  const idx=p<1?from:to,moving=from!==to&&p<1;
  const active=[[0],[1,2],[2,3],[3,4,5,6],[4,5,6],[6]][idx];
  hi.forEach((el,k)=>{const color=idx===5&&k===6?'#b91c1c':boxes[k][4],on=active.includes(k);el.setAttribute('visibility',on?'visible':'hidden');el.toggleAttribute('data-mlsys-focus',on);el.setAttribute('stroke',color);el.setAttribute('fill',color);});
  dimServing.setAttribute('visibility',idx===5?'visible':'hidden');
  parity.setAttribute('visibility',idx>=4?'visible':'hidden');
  parity.setAttribute('y',idx===5?204.5:193);
  parity.setAttribute('width',idx===5?168:214);
  parity.setAttribute('stroke',idx===5?'#b91c1c':'#008f45');
  parity.setAttribute('fill',idx===5?'#b91c1c':'#008f45');
  tokA.setAttribute('visibility',moving?'visible':'hidden');
  tokB.setAttribute('visibility','hidden');tokC.setAttribute('visibility','hidden');
  tokA.setAttribute('fill',idx===5?'#b91c1c':idx===0?'#008f45':'#006395');
  if(from===0&&to===1){const [x,y]=routePt([[54.4,18.8],[218.5,18.8],[382.6,18.8]],p);tokA.setAttribute('cx',x);tokA.setAttribute('cy',y);}
  else if(from===1&&to===2){const [x,y]=routePt([[382.6,18.8],[382.6,79.3],[218.5,79.3]],p);tokA.setAttribute('cx',x);tokA.setAttribute('cy',y);}
  else if(from===2&&to===3){
   tokB.setAttribute('visibility',moving?'visible':'hidden');tokC.setAttribute('visibility',moving?'visible':'hidden');
   const p1=routePt([[54.4,97.7],[54.4,140.4]],p),p2=routePt([[218.5,97.7],[218.5,140.4]],p),p3=routePt([[382.6,97.7],[382.6,140.4]],p);
   tokA.setAttribute('cx',p1[0]);tokA.setAttribute('cy',p1[1]);tokB.setAttribute('cx',p2[0]);tokB.setAttribute('cy',p2[1]);tokC.setAttribute('cx',p3[0]);tokC.setAttribute('cy',p3[1]);
  }else{
   const anchors=[[54.4,18.8],[382.6,18.8],[218.5,79.3],[218.5,140.4],[218.5,194],[382.6,194]];
   const [x,y]=routePt([anchors[from],anchors[to]],p);tokA.setAttribute('cx',x);tokA.setAttribute('cy',y);
  }
  badge.style.setProperty('fill',idx===5?'#b91c1c':idx>=4?'#008f45':'#006395','important');
  badge.textContent=['fit input: train only','frozen: μ=20.0, σ=8.165','artifact sealed with weights','identical state → 3 paths','x=50 → z=+3.67 (parity OK)','serving refit: z=−1.22 (|Δz|=4.90)'][idx];
  readout.textContent=readouts[idx];
  invariant.textContent='Rule: fit(D_train) → θ_prep once; apply transform(x; θ_prep) unchanged across train, val/test, and serving.';
  root.dataset.values=JSON.stringify({step:idx,z_shared:3.67,z_refit:-1.22,absolute_z_difference:idx===5?4.9:0});
 }

 return window.MLSysOriginalPlayer.create({
  root,outer:context.outer,layout:'compact',
  title:"Why must validation and serving reuse training-fitted preprocessing state?",
  intro:"Compare the feature produced for the same raw record when serving uses the training parameters and when it refits them.",
  scope:"Illustrative z-score normalization example: training split [10, 20, 30] yields \u03bc = 20.0 and \u03c3 = 8.165, whereas an independently refitted serving batch [50, 70, 90] yields \u03bc = 70.0 and \u03c3 = 16.330, turning raw input x = 50.0 from z = +3.67 into z = −1.22 (absolute difference between the unrounded z-scores: 4.90).",
  steps,
  render(i,{stage,details}){if(!canvas.isConnected)stage.append(canvas);if(details&&!readout.isConnected)details.append(readout,invariant);root.dataset.sceneStep=String(i);paint(i,i,1);framePhone(i);},
  transition({from,to,onFrame}){if(to!==from+1)return;onFrame(p=>{root.dataset.animationProgress=String(p);paint(from,to,p);});}
 });
};})();
