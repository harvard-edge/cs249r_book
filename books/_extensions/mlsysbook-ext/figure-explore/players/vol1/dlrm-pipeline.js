/* Original-artwork Explore mechanism. Shared player owns the pausable clock. */
(()=>{'use strict';
window.MLSysFigureLessons=window.MLSysFigureLessons||{};
window.MLSysFigureLessons["original-v1-dlrm-pipeline"]=async(root,context)=>{
 if(!context.verifiedArtwork||!window.MLSysOriginalPlayer)throw Error('Verified original artwork and shared player required');
 const svg=context.verifiedArtwork.cloneNode(true),NS='http://www.w3.org/2000/svg';
 const vb=svg.viewBox.baseVal,W=vb.width,H=vb.height;
 if(!W||!H)throw Error('Original artwork viewBox required');
 svg.removeAttribute('width');svg.removeAttribute('height');
 root.classList.add("original-v1-dlrm-pipeline");
 svg.setAttribute('role','img');svg.setAttribute('aria-label',"Why do dense MLPs and sparse embedding gathers stress opposite hardware limits?");
 svg.querySelectorAll('text').forEach(n=>{const f=n.getAttribute('fill');if(f)n.style.setProperty('fill',f,'important');});
 const overlay=document.createElementNS(NS,'g');overlay.setAttribute('data-explore-overlay','');svg.append(overlay);
 const mk=(tag,attrs={},text)=>{const el=document.createElementNS(NS,tag);for(const[k,v]of Object.entries(attrs))el.setAttribute(k,String(v));if(text!=null)el.textContent=text;if(tag==='text'&&attrs.fill)el.style.setProperty('fill',String(attrs.fill),'important');return el;};
 const add=(tag,attrs={},text)=>{const el=mk(tag,attrs,text);overlay.append(el);return el;};
 const focus=add('rect',{fill:'none',stroke:'none','data-mlsys-focus':''});
 const lerp=(a,b,t)=>a+(b-a)*t;
 const routePt=(pts,p)=>{if(pts.length===1)return pts[0];const lens=pts.slice(1).map((b,i)=>Math.hypot(b[0]-pts[i][0],b[1]-pts[i][1]));const tot=lens.reduce((s,x)=>s+x,0)||1;let rem=Math.max(0,Math.min(1,p))*tot,j=0;while(j<lens.length-1&&rem>lens[j]){rem-=lens[j];j++;}const q=lens[j]?rem/lens[j]:1;return[lerp(pts[j][0],pts[j+1][0],q),lerp(pts[j][1],pts[j+1][1],q)];};
 const canvas=document.createElement('div');canvas.className='mlsys-exp-canvas';canvas.tabIndex=0;canvas.setAttribute('aria-label','Original chapter diagram with synchronized state overlay.');canvas.append(svg);
 const readout=document.createElement('p');readout.className='mlsys-exp-readout';
 const invariant=document.createElement('p');invariant.className='mlsys-exp-invariant';
 const steps=[{"label": "Split dense and categorical inputs", "description": "Age and time of day enter the bottom MLP on the left. The user ID and candidate item ID select one row each. Two recent views select two rows from the same table."}, {"label": "Transform dense features in the bottom MLP", "description": "The blue bottom MLP multiplies the dense inputs by learned weights to produce a 128-value vector. The same weight matrices serve many examples."}, {"label": "Gather 512-byte embedding rows", "description": "Each ID selects one row. The user ID selects one row from a 512 GB table, and the two recent views select two rows from their table. Each gather copies 128 FP32 values without multiplying them."}, {"label": "Align 4 shared-width vectors", "description": "The user, item, and recent-view features each supply one 128-value vector, and the bottom MLP output is the fourth. Pooling combines the two recent-view rows into one vector."}, {"label": "Compute 6 pairwise dot products", "description": "The user and item vectors meet at the interaction stage, where their dot product produces one scalar. Pairing all four distinct vectors yields six such scalars."}, {"label": "Predict click probability in the top MLP", "description": "The bottom MLP output also follows the blue bypass to the concatenation. The top MLP uses that vector and the six dot products to predict a click probability. The two MLPs stress arithmetic throughput, whereas the embedding tables stress memory capacity and irregular reads."}];

 const regions=[
  [[9.5,191.7,60.2,18.4,'#006395'],[111.3,213.7,115.8,16.2,'#e67817']],
  [[9.5,143.1,60.2,23.2,'#006395']],
  [[121.8,148.8,20.8,4.7,'#9a4300'],[158.8,169.64,20.8,4.7,'#9a4300'],
   [195.8,158.06,20.8,4.7,'#9a4300'],[195.8,173.13,20.8,4.7,'#9a4300']],
  [[37,90.5,5.2,49.2,'#006395'],[121.8,112.9,20.8,9.3,'#9a4300'],[158.8,112.9,20.8,9.3,'#9a4300'],[195.8,112.9,20.8,9.3,'#9a4300']],
  [[23.4,64.3,199.1,23.2,'#7e317b'],[121.8,112.9,20.8,9.3,'#9a4300'],[158.8,112.9,20.8,9.3,'#9a4300']],
  [[92.8,20.3,60.2,23.2,'#006395'],[92.8,49.3,60.2,9.3,'#7e317b']]
 ];
 const hiLayer=add('g');
 const tokDense=add('circle',{r:4,fill:'#006395',stroke:'#fff','stroke-width':1.2,'data-motion-object':'true'});
 const tableX=[132.2,169.2,206.2,206.2];
 const tokSparse=tableX.map(x=>add('circle',{cx:x,cy:221.8,r:3.8,fill:'#e67817',stroke:'#fff','stroke-width':1.2,'data-motion-object':'true'}));
 const tag=add('text',{x:228,y:28,'text-anchor':'middle','font-size':7.8,'font-weight':'700',fill:'#7e317b',stroke:'#fff','stroke-width':3.0,'paint-order':'stroke'},'');
 const phone=window.matchMedia('(max-width: 540px)');
 const whole=[vb.x,vb.y,W,H,228,28];
 // Explore viewBox and annotation coordinates in the original drawing's units.
 const phoneFrames=[
  whole,
  [-11,121,111,140,44.5,252],
  [104,93,214,160,194,245],
  whole,
  [11,36,307,97,210,55],
  [-6,-18,258,195,123,-5]
 ];
 let frameIndex=0;
 function frameDrawing(){
  const [x,y,w,h,tx,ty]=phone.matches?phoneFrames[frameIndex]:whole;
  svg.setAttribute('viewBox',[x,y,w,h].join(' '));
  tag.setAttribute('x',tx);tag.setAttribute('y',ty);
  focus.setAttribute('x',x+w*.08);focus.setAttribute('y',y+h*.08);
  focus.setAttribute('width',w*.84);focus.setAttribute('height',h*.84);
 }
 const densePts=[[39.6,200.9],[39.6,154.7],[39.6,154.7],[39.6,120],[39.6,75.9],[122.9,31.9]];
 const gatherY=[151.15,171.99,160.41,175.48];
 const sparseRoute=(from,k)=>{
  const x=tableX[k],y=gatherY[k];
  if(from===1)return [[x,221.8],[x,y]];
  if(from===2){
   const side=x+(k===3?-10.4:10.4);
   return [[x,y],[side,y],[side,122.2],[x,117.5]];
  }
  if(from===3)return [[x,117.5],[x,75.9]];
  // The six interaction products travel together along the central arrow.
  return [[122.9,75.9],[122.9,53.9],densePts[5]];
 };
 const readouts=[
  'Inputs split: continuous vector → Bottom MLP · user, item and recent views → sparse embedding tables',
  'Bottom MLP: dense matrix products produce one 128-value FP32 vector (512 B)',
  'Gather: One 512-byte row per ID. The two recent views select separate rows. The example user table stores 10⁹ × 128 × 4 B = 512 GB.',
  'After pooling the recent views, D = 128: 1 dense vector + 3 categorical feature vectors = 4 vectors (2,048 B)',
  'Feature interaction: C(4, 2) = 6 pairwise dot products capture cross-feature correlations',
  'Top MLP: 6 dot products concatenated with the bottom MLP output → p(click)'
 ];
 function paint(from,to,p){
  const idx=p<1?from:to,moving=from!==to&&p<1;
  // Keep both paths visible while tokens move between regions.
  const nextFrame=moving?0:idx;
  if(frameIndex!==nextFrame){frameIndex=nextFrame;frameDrawing();}
  hiLayer.replaceChildren();
  regions[idx].forEach(([x,y,w,h,c])=>hiLayer.append(mk('rect',{x:x-1.5,y:y-1.5,width:w+3,height:h+3,rx:2.5,fill:c,'fill-opacity':'.12',stroke:c,'stroke-width':1.8})));
  // The bottom MLP output reaches concatenation along the blue bypass.
  const denseRoute=from===4&&to===5
    ? [densePts[1],[4.4,154.7],[4.4,53.9],[122.9,53.9],densePts[5]]
    : [densePts[from],densePts[to]];
  const [dx,dy]=routePt(denseRoute,p);
  tokDense.setAttribute('visibility',moving&&from!==1?'visible':'hidden');
  tokDense.setAttribute('cx',dx);tokDense.setAttribute('cy',dy);
  tokSparse.forEach((t,k)=>{
   // The two recent-view rows become one vector at the pooling stage.
   const visible=moving&&from!==0&&k<[0,4,4,3,1][from];
   t.setAttribute('visibility',visible?'visible':'hidden');
   if(!visible)return;
   const [x,y]=routePt(sparseRoute(from,k),p);
   t.setAttribute('cx',x);t.setAttribute('cy',y);
  });
  tag.textContent=['','dense GEMM (D=128)','512 B per row','4 vectors, 128 values each','user · item (1 of 6 pairs)','p(click) emitted'][idx];
  readout.textContent=readouts[idx];
  invariant.textContent='The MLPs reuse weights. The embedding tables need storage capacity, and each lookup reads only the selected row.';
  root.dataset.values=JSON.stringify({step:idx,table_gb:512.0,row_bytes:512,pairwise_dots:6});
 }

 frameDrawing();
 const player=window.MLSysOriginalPlayer.create({
  root,outer:context.outer,layout:'compact',
  title:"Why do dense MLPs and sparse embedding gathers stress opposite hardware limits?",
  intro:"Follow one 512-byte user row from its embedding table into a pairwise interaction with the item vector.",
  scope:"mlsysim Scenarios.BillionUserTable: 1,000,000,000 rows \u00d7 128 FP32 values (4 bytes) = 512.0 GB for the illustrative user table (512 bytes per gathered row). Two recent-view IDs select rows that the model pools into one vector. The bottom MLP output and 3 categorical feature vectors yield C(4, 2) = 6 pairwise dot products.",
  steps,
  render(i,{stage,details}){if(!canvas.isConnected)stage.append(canvas);if(details&&!readout.isConnected)details.append(readout,invariant);root.dataset.sceneStep=String(i);paint(i,i,1);},
  transition({from,to,onFrame}){if(to!==from+1)return;onFrame(p=>{root.dataset.animationProgress=String(p);paint(from,to,p);});}
 });
 phone.addEventListener('change',frameDrawing);
 const destroy=player.destroy;
 player.destroy=()=>{phone.removeEventListener('change',frameDrawing);destroy();};
 return player;
};})();
