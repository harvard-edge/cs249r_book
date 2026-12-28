/* Original-artwork Explore mechanism. Shared player owns the pausable clock. */
(()=>{'use strict';
window.MLSysFigureLessons=window.MLSysFigureLessons||{};
window.MLSysFigureLessons["original-v1-attention-qkv"]=async(root,context)=>{
 if(!context.verifiedArtwork||!window.MLSysOriginalPlayer)throw Error('Verified original artwork and shared player required');
 const svg=context.verifiedArtwork.cloneNode(true),NS='http://www.w3.org/2000/svg';
 const vb=svg.viewBox.baseVal,W=vb.width,H=vb.height;
 if(!W||!H)throw Error('Original artwork viewBox required');
 root.classList.add("original-v1-attention-qkv");
 svg.setAttribute('role','img');svg.setAttribute('aria-label',"How do queries, keys, and values form the 6\u00d76 attention matrix and outputs?");
 svg.querySelectorAll('text').forEach(n=>{const f=n.getAttribute('fill');if(f)n.style.setProperty('fill',f,'important');});
 // The overlay below is written for a drawing 340.007 wide. The same grid, wires, and bands are drawn larger now.
 const S=1.1284,overlay=document.createElementNS(NS,'g');overlay.setAttribute('data-explore-overlay','');overlay.setAttribute('transform',`translate(-.13 .03) scale(${S})`);svg.append(overlay);
 const mk=(tag,attrs={},text)=>{const el=document.createElementNS(NS,tag);for(const[k,v]of Object.entries(attrs))el.setAttribute(k,String(v));if(text!=null)el.textContent=text;if(tag==='text'&&attrs.fill)el.style.setProperty('fill',String(attrs.fill),'important');return el;};
 const add=(tag,attrs={},text)=>{const el=mk(tag,attrs,text);overlay.append(el);return el;};
 svg.append(mk('path',{d:`M${(vb.x+W*.08).toFixed(1)},${(vb.y+H*.08).toFixed(1)}h${(W*.84).toFixed(1)}v${(H*.84).toFixed(1)}h-${(W*.84).toFixed(1)}z`,fill:'none',stroke:'none','data-mlsys-focus':''}));
 const lerp=(a,b,t)=>a+(b-a)*t;
 const routePt=(pts,p)=>{if(pts.length===1)return pts[0];const lens=pts.slice(1).map((b,i)=>Math.hypot(b[0]-pts[i][0],b[1]-pts[i][1]));const tot=lens.reduce((s,x)=>s+x,0)||1;let rem=Math.max(0,Math.min(1,p))*tot,j=0;while(j<lens.length-1&&rem>lens[j]){rem-=lens[j];j++;}const q=lens[j]?rem/lens[j]:1;return[lerp(pts[j][0],pts[j+1][0],q),lerp(pts[j][1],pts[j+1][1],q)];};
 const canvas=document.createElement('div');canvas.className='mlsys-exp-canvas';canvas.tabIndex=0;canvas.setAttribute('aria-label','Original chapter diagram with synchronized state overlay.');canvas.append(svg);
 const readout=document.createElement('p');readout.className='mlsys-exp-readout';
 const invariant=document.createElement('p');invariant.className='mlsys-exp-invariant';
 const steps=[{"label": "Project 6 tokens into Q, K, and V", "description": "Three learned projection matrices map the 6 input tokens (“Data,” “visualization,” “em,” “powers,” “users,” “to”) into cyan Query rows on the left, red Key columns above, and green Value vectors below."}, {"label": "Match one query row against 6 keys", "description": "Follow the query for token 4 (“powers”) across the red key columns in sequence order. The first key (“Data”) connects to the rightmost column and the last (“to”) connects to the leftmost. The pale rows mark queries still to be evaluated."}, {"label": "Populate all 36 pairwise cells", "description": "Repeating query-key matching across all 6 rows fills the 6 × 6 matrix with 36 similarity scores. Naive attention stores a weight for every pair, so memory grows as O(S²)."}, {"label": "Normalize row affinities", "description": "Each score is divided by the square root of the head dimension, and softmax then turns the scaled scores for “powers” into weights that sum to one. The white labels show illustrative percentages. Trace 34% along the red wire to “em.” The background colors belong to the printed diagram."}, {"label": "Aggregate weighted green values", "description": "The 34% weight multiplies the green value vector for “em.” Adding that contribution to the other five weighted values produces the outlined fourth output on the right."}, {"label": "Emit all 6 contextualized outputs", "description": "All six queries share the same keys and values. Each row of attention weights combines the green value vectors into one output vector. The six outputs require 36 similarity computations, and naive attention stores all 36 weights, a cost that grows as S²."}];

 const xs=[154.2,164.8,175.4,186.1,196.7,207.3],ys=[78.9,89.5,100.1,110.8,121.4,132.0];
 const pendingRows=ys.map(y=>add('rect',{x:148,y:y-5.3,width:65.5,height:10.6,fill:'#fff','fill-opacity':.8,'aria-hidden':'true'}));
 const qBox=add('rect',{x:68,width:74,rx:3,fill:'#006395','fill-opacity':'.08',stroke:'#006395','stroke-width':1.5,visibility:'hidden'});
 const kBox=add('rect',{x:147,y:10,width:66,height:61,rx:3,fill:'#b91c1c','fill-opacity':'.08',stroke:'#b91c1c','stroke-width':1.5,visibility:'hidden'});
 const vBox=add('rect',{x:40,y:151,width:17,height:52,rx:3,fill:'#008f45','fill-opacity':'.08',stroke:'#008f45','stroke-width':1.5,visibility:'hidden'});
 const oBox=add('rect',{x:323,y:86,width:16,height:43,rx:3,fill:'#7e317b','fill-opacity':'.08',stroke:'#7e317b','stroke-width':1.5,visibility:'hidden'});
 const gridBox=add('rect',{x:148,y:73,width:65.5,height:65.5,rx:3,fill:'none',stroke:'#006395','stroke-width':1.8,visibility:'hidden'});
 const rowHi=add('rect',{x:148.5,y:ys[3]-5.6,width:64.5,height:11.2,rx:2.5,fill:'#006395','fill-opacity':'.16',stroke:'#006395','stroke-width':1.6,visibility:'hidden'});
 const outRowHi=add('rect',{x:323,y:108,width:16,height:6,rx:2.5,fill:'#008f45','fill-opacity':'.18',stroke:'#008f45','stroke-width':1.6,visibility:'hidden'});
 const probe=add('circle',{r:5.2,fill:'none',stroke:'#e67817','stroke-width':2,'data-motion-object':'true',visibility:'hidden'});
 const callout=add('text',{x:273,y:48,'text-anchor':'middle','font-size':7.8,'font-weight':'700',fill:'#006395',stroke:'#fff','stroke-width':2.8,'paint-order':'stroke'},'');
 const tokens=['Data','visualization','em','powers','users','to'];
 const weights=[0.06,0.11,0.34,0.25,0.16,0.08];
 // Key wires follow token order from the right edge of the printed matrix.
 const keyXs=[...xs].reverse();
 // The third key wire ends at the fourth column from the left.
 const keyWires=[...svg.querySelectorAll('path')].filter(path=>
  path.getAttribute('stroke')==='rgb(98.999023%, 0%, 0%)' && path.getAttribute('d').includes(' C '));
 if(keyWires.length!==tokens.length)throw Error('Review the key wire mapping.');
 const emKey=keyWires[3];
 const keyWidth=emKey.getAttribute('stroke-width');
 const emValue=add('rect',{x:39,y:168,width:18,height:10,rx:2,fill:'none',stroke:'#008f45','stroke-width':1.6});
 const weightRow=add('g',{'aria-label':'Row four weights in percent',visibility:'hidden'});
 weights.forEach((weight,j)=>{
  const x=keyXs[j];
  weightRow.append(mk('rect',{x:x-5,y:ys[3]-4.5,width:10,height:9,rx:2,fill:'#ffffff',stroke:'#006395','stroke-width':0.5}),
   mk('text',{x,y:ys[3]+2,'text-anchor':'middle','font-size':6,'font-weight':700,fill:'#173952'},String(Math.round(weight*100))));
 });
 const readouts=[
  'Sequence S = 6 tokens · 3 projections (W_Q, W_K, W_V) cost 3 d² parameters per layer',
  'Row 4 (“powers”) dot-product scan: q₄ · [k₁..k₆] → 6 similarity evaluations',
  'Full score matrix QKᵀ: 6 × 6 = 36 cells materialized (O(S²) intermediate state)',
  'Softmax(row 4): α₄ = [0.06, 0.11, 0.34, 0.25, 0.16, 0.08] · Σ_j α_{4,j} = 1.00',
  'Value aggregation: o₄ = Σ_{j=1..6} α_{4,j} v_j → contextualized vector for “powers”',
  'Each of the 6 weight rows combines the same 6 values into one output vector.'
 ];
 function paint(from,to,p){
  const idx=p<1?from:to;
  pendingRows.forEach((row,i)=>row.setAttribute('visibility',idx===0||(idx===1&&i!==3)?'visible':'hidden'));
  qBox.setAttribute('y',idx===1?ys[3]-5.6:77.4);
  qBox.setAttribute('height',idx===1?11.2:59.6);
  qBox.setAttribute('visibility',idx<=1?'visible':'hidden');
  kBox.setAttribute('visibility',idx<=1?'visible':'hidden');
  vBox.setAttribute('visibility',(idx===0||idx>=4)?'visible':'hidden');
  oBox.setAttribute('visibility',idx===5?'visible':'hidden');
  gridBox.setAttribute('visibility',(idx===2||idx===5)?'visible':'hidden');
  rowHi.setAttribute('visibility',(idx===1||idx===3||idx===4)?'visible':'hidden');
  outRowHi.setAttribute('visibility',idx===4?'visible':'hidden');
  weightRow.setAttribute('visibility',idx===3||idx===4?'visible':'hidden');
  emKey.setAttribute('stroke-width',idx===3?'3':keyWidth);
  emValue.setAttribute('visibility',idx===4?'visible':'hidden');
  probe.setAttribute('visibility','hidden');
  if((from===0&&to===1)||idx===1){
   probe.setAttribute('visibility','visible');
   const q=from===0&&to===1?p:1,col=Math.round(q*(tokens.length-1));
   probe.setAttribute('cx',lerp(keyXs[0],keyXs.at(-1),q));probe.setAttribute('cy',ys[3]);
   callout.textContent=`q₄ · k${'₁₂₃₄₅₆'[col]} (${tokens[col]})`;
  }else if(from===3&&to===4||idx===4){
   probe.setAttribute('visibility',from===3&&to===4&&p<1?'visible':'hidden');
   const [x,y]=routePt([[keyXs[2],ys[3]],[48,173],[331,111]],from===3&&to===4?p:1);
   probe.setAttribute('cx',x);probe.setAttribute('cy',y);
   callout.textContent='o₄ = Σ α₄ⱼ vⱼ';
  }else{
   callout.textContent=['Q, K, V ready (S = 6)','','6 × 6 = 36 score cells','Row weights (%)','','6 outputs complete'][idx];
  }
  readout.textContent=readouts[idx];
  invariant.textContent='Attention(Q, K, V) = softmax(Q Kᵀ / √d_k) V · S = 6 tokens → S² = 36 pairwise weights.';
  root.dataset.values=JSON.stringify({step:idx,seq_len:6,cells:36,row4_weights:weights});
 }

 return window.MLSysOriginalPlayer.create({
  root,outer:context.outer,layout:'compact',
  title:"How do queries, keys, and values form the 6\u00d76 attention matrix and outputs?",
  intro:"Follow a 6-token sequence through query-key matching across all 36 score cells and value aggregation into contextualized outputs.",
  scope:"6-token sequence (“Data,” “visualization,” “em,” “powers,” “users,” “to”) with 3 projection matrices (W_Q, W_K, W_V costing 3 d\u00b2 parameters) and S\u00b2 = 36 pairwise attention cells. Row weights are illustrative normalized affinities.",
  steps,
  render(i,{stage,details}){if(!canvas.isConnected)stage.append(canvas);if(details&&!readout.isConnected)details.append(readout,invariant);root.dataset.sceneStep=String(i);paint(i,i,1);},
  transition({from,to,onFrame}){if(to!==from+1)return;onFrame(p=>{root.dataset.animationProgress=String(p);paint(from,to,p);});}
 });
};})();
