/* Original-art mechanism; native SVG and endpoint-driven shared playback. */
(()=>{'use strict';

const A=[[1,2,3,4,5,6],[2,1,0,1,2,3]],B=[[1,2],[0,1],[2,1],[1,0],[1,1],[2,1]],shape={m:2,n:2,k:6,kt:2},states=[];let partial=[[0,0],[0,0]],staged=0,macs=0;
function add(label,description,slab,phase,term=0){states.push({label,description,slab,phase,term,partial:partial.map(r=>[...r]),ledger:{partial:partial.map(r=>[...r]),output:phase==='write'||phase==='released'?partial.map(r=>[...r]):[[null,null],[null,null]],written:phase==='write'||phase==='released',residentAccumulator:phase!=='released',aResident:['A','B','mac'].includes(phase),bResident:['B','mac'].includes(phase),stagedOperandValues:staged,macs},readout:`K tile ${slab+1} of ${shape.k/shape.kt}. ${phase==='released'?`Global C holds ${JSON.stringify(partial)}. The on-chip accumulator is free.`:`Resident C accumulators hold ${JSON.stringify(partial)}. ${phase==='write'?'Global C now holds the completed tile.':'The global C tile is unwritten.'}`} Global A/B source values stay in place. Staged operand values: ${staged}; logical MACs: ${macs}.`});}
add('Allocate a resident C accumulator tile','The blue inset represents fast on-chip accumulators for the highlighted 2 × 2 C output tile, initialized to [[0,0],[0,0]] while global matrix C remains unwritten.',0,'start');
for(let slab=0;slab<shape.k/shape.kt;slab++){
 const aTile=A.map(r=>[r[slab*2],r[slab*2+1]]),bTile=[B[slab*2],B[slab*2+1]];
 staged+=shape.m*shape.kt;add(`Stage A tile ${slab+1}`,`Stage columns ${slab*2}–${slab*2+1} of the selected A rows (${JSON.stringify(aTile)}) into fast on-chip storage; the resident C partial sum ${JSON.stringify(partial)} stays intact.`,slab,'A');
 staged+=shape.kt*shape.n;add(`Stage B tile ${slab+1}`,`Stage rows ${slab*2}–${slab*2+1} of the selected B columns (${JSON.stringify(bTile)}) into fast on-chip storage alongside Staged A${slab+1}.`,slab,'B');
 for(let t=0;t<shape.kt;t++){const ordinal=t===0?'first':'second',k=slab*shape.kt+t,prev=JSON.stringify(partial),aCol=[A[0][k],A[1][k]],bRow=B[k];partial=partial.map((r,i)=>r.map((v,j)=>v+A[i][k]*B[k][j]));macs+=shape.m*shape.n;add(`K tile ${slab+1}: add reduction term ${t+1}`,`Multiply the ${ordinal} column of Staged A${slab+1} (${JSON.stringify(aCol)}) by the ${ordinal} row of Staged B${slab+1} (${JSON.stringify(bRow)}) at reduction index k = ${k}, updating the resident C accumulators from ${prev} to ${JSON.stringify(partial)}.`,slab,'mac',t+1);}
 add(`Retire operand tile ${slab+1}`,`Staged A${slab+1} and Staged B${slab+1} have completed all 8 multiply-accumulates for K tile ${slab+1}; release their fast-storage slots for reuse while keeping ${slab+1===shape.k/shape.kt?'the completed resident C sum':'resident C partial sum'} ${JSON.stringify(partial)}.`,slab,'retire');
}
add('Write the completed C tile',`All 3 K tiles (24 multiply-accumulates) are complete; write the final accumulated 2 × 2 tile ${JSON.stringify(partial)} from fast storage to the global C matrix.`,2,'write');
add('Release the accumulator after its write',`Once the final tile ${JSON.stringify(partial)} is stored in global matrix C, the on-chip C accumulator registers are released for the next output tile. Because the partial sums stayed on chip across all three K tiles (${macs} multiply-accumulates), this output tile was written to global memory only once.`,2,'released');
const ar=[.07,.82,.407,.108],br=[.669,.072,.122,.433],cr=[.669,.82,.122,.108],resident=[.10,.13,.30,.20],aw=[.075,.40,.15,.09],bw=[.275,.40,.15,.09];
// The step's highlighted regions (outlined, data-mlsys-focus): what the narration names at this endpoint.
// A reduction term reads one column of staged A and one row of staged B into the resident accumulators.
function focusOf(s){const ax=ar[0]+s.slab*ar[2]/3,by=br[1]+s.slab*br[3]/3;
 if(s.phase==='start'||s.phase==='released')return[resident];if(s.phase==='A')return[[ax,ar[1],ar[2]/3,ar[3]],aw];if(s.phase==='B')return[[br[0],by,br[2],br[3]/3],bw];
 if(s.phase==='mac')return[[aw[0]+(s.term-1)*aw[2]/2,aw[1],aw[2]/2,aw[3]],[bw[0],bw[1]+(s.term-1)*bw[3]/2,bw[2],bw[3]/2],resident];
 if(s.phase==='retire')return[aw,bw];return[resident,cr];}
// Follow view: the focus regions plus a margin, widened to one fixed aspect so the stage height holds.
const FOLLOW_PAD=.045,FOLLOW_MIN=.42;
function cropOf(s){
 // The write connects opposite corners. Keep the entire C matrix and its source in view.
 if(s.phase==='write'){const h=271.164/254.325;return[0,(1-h)/2,1,h];}
 const f=focusOf(s);
 // Frame the inset through the staged grids, stopping just above A's K label.
 if(f.includes(resident))return[.03,.042,.44,.44*271.164/254.325];
 // A's moving dimension label sits below its highlighted tile at the bottom edge.
 if(s.phase==='A')return[0,.335,.665*254.325/271.164,.665];
 const x0=Math.min(...f.map(r=>r[0]))-FOLLOW_PAD,y0=Math.min(...f.map(r=>r[1]))-FOLLOW_PAD,x1=Math.max(...f.map(r=>r[0]+r[2]))+FOLLOW_PAD,y1=Math.max(...f.map(r=>r[1]+r[3]))+FOLLOW_PAD;
 const side=Math.min(Math.max((x1-x0)*271.164,(y1-y0)*254.325,FOLLOW_MIN*271.164),254.325),w=side/271.164,h=side/254.325;
 const clamp=(lo,len)=>Math.max(0,Math.min(1-len,lo));return[clamp((x0+x1-w)/2,w),clamp((y0+y1-h)/2,h),w,h];}
// Compact layout pilot (tall figure). Intro facts: K = 6 in tiles of width 2 gives three K tiles; the
// inset is labeled Resident C accumulators, the working tiles Staged A/B; the write phase fills C.
const spec={packetSize:.0175,packetWidth:.055,packetHeight:.026,title:'What stays resident while the K tiles change?',layout:'compact',intro:'Step through three K tiles and watch the Resident C accumulators keep their partial sums while the Staged A and B tiles change, until the completed C tile is written.',scope:'Original A/B/C layout, extended with a resident C-accumulator inset in the unused upper-left space. Toy selected output tile: 2 rows × 2 columns, K=6 split into three K tiles of width 2. Highlight widths are adapted to this declared subproblem; drawing distances are not timing.',guard:'The inset is fast-storage state, not an early write to the original C matrix. Partial sums survive all K tiles and write only after the full reduction. Operand-value and logical-MAC counts describe this toy schedule, not physical HBM traffic, total memory, or achieved speed.',crop:s=>cropOf(s),paint:(s,a)=>{
 a.box(ar,'#f0fbdc','#17242b');a.box(br,'#f4d9d6','#17242b');a.box([.795,.18,.11,.16],'white');a.box([.18,.935,.16,.065],'white');
 const ax=ar[0]+s.slab*ar[2]/3,by=br[1]+s.slab*br[3]/3;
 for(let i=0;i<2;i++)a.cells([ax,ar[1]+i*ar[3]/2,ar[2]/3,ar[3]/2],Array.from({length:2},(_,j)=>A[i][s.slab*2+j]),'#dfffaa',.017);
 for(let k=0;k<2;k++)a.cells([br[0],by+k*br[3]/6,br[2],br[3]/6],Array.from({length:2},(_,j)=>B[s.slab*2+k][j]),'#ebafad',.017);
 a.line([[ax,.95],[ax,.96],[ax+ar[2]/3,.96],[ax+ar[2]/3,.95]],'#17242b',.001);const kLabel=a.tileLabel(ax+ar[2]/6,'K');if(s.phase==='A')a.keep(kLabel);
 a.line([[.669,.519],[.669,.529],[.791,.529],[.791,.519]],'#17242b',.001);a.tileLabel(.73,'N');
 a.text(.25,.075,'Resident C accumulators',.020,'#005f8e');for(let i=0;i<2;i++)a.cells([resident[0],resident[1]+i*resident[3]/2,resident[2],resident[3]/2],s.partial[i].map(v=>s.ledger.residentAccumulator?v:'·'),'#d1f2ff',.022);
 a.text(.25,.35,s.ledger.residentAccumulator?'retained in fast storage':'released after write',.016,'#005f8e');
 a.text(.15,.375,'Staged A'+(s.slab+1),.016);a.text(.35,.375,'Staged B'+(s.slab+1),.016);
 for(let i=0;i<2;i++){a.cells([aw[0],aw[1]+i*aw[3]/2,aw[2],aw[3]/2],Array.from({length:2},(_,j)=>s.ledger.aResident?A[i][s.slab*2+j]:'·'),'#dfffaa',.017);a.cells([bw[0],bw[1]+i*bw[3]/2,bw[2],bw[3]/2],Array.from({length:2},(_,j)=>s.ledger.bResident?B[s.slab*2+i][j]:'·'),'#ebafad',.017);}

 a.box(cr,'#d1f2ff','#17242b');for(let i=0;i<2;i++)a.cells([cr[0],cr[1]+i*cr[3]/2,cr[2],cr[3]/2],s.partial[i].map(v=>s.ledger.written?v:'·'),'#d1f2ff',.017);
 focusOf(s).forEach(r=>a.focus(r));
 },camera:(from,s,t)=>{const a=cropOf(from),b=cropOf(s),e=t*t*(3-2*t);return a.map((v,i)=>v+(b[i]-v)*e);},tracks:s=>{const ax=ar[0]+s.slab*ar[2]/3,by=br[1]+s.slab*br[3]/3;if(s.phase==='A')return [0,1].flatMap(i=>[0,1].map(j=>({from:[ax+(j+.5)*ar[2]/6,ar[1]+(i+.5)*ar[3]/2],to:[aw[0]+(j+.5)*aw[2]/2,aw[1]+(i+.5)*aw[3]/2],value:A[i][s.slab*2+j]})));if(s.phase==='B')return [0,1].flatMap(i=>[0,1].map(j=>({from:[br[0]+(j+.5)*br[2]/2,by+(i+.5)*br[3]/6],to:[bw[0]+(j+.5)*bw[2]/2,bw[1]+(i+.5)*bw[3]/2],value:B[s.slab*2+i][j]})));if(s.phase==='mac'){const k=s.slab*2+s.term-1;return s.partial.flatMap((row,i)=>row.map((_,j)=>({from:[aw[0]+(s.term-.5)*aw[2]/2,aw[1]+(i+.5)*aw[3]/2],via:[[bw[0]+(j+.5)*bw[2]/2,bw[1]+(s.term-.5)*bw[3]/2]],to:[resident[0]+(j+.5)*resident[2]/2,resident[1]+(i+.5)*resident[3]/2],delay:j*.28,value:A[i][k]*B[k][j]})));}if(s.phase==='write')return s.partial.flatMap((row,i)=>row.map((v,j)=>({from:[resident[0]+(j+.5)*resident[2]/2,resident[1]+(i+.5)*resident[3]/2],to:[cr[0]+(j+.5)*cr[2]/2,cr[1]+(i+.5)*cr[3]/2],value:v})));return[];}};

const name="original-v1-tiling-diagram",NS='http://www.w3.org/2000/svg';
const node=(tag,attrs={},text)=>{const n=document.createElementNS(NS,tag);for(const[k,v]of Object.entries(attrs))n.setAttribute(k,v);if(text!==undefined)n.textContent=text;return n;};
window.MLSysFigureLessons=window.MLSysFigureLessons||{};
window.MLSysFigureLessons[name]=async(root,{outer,verifiedArtwork})=>{
if(!verifiedArtwork||!window.MLSysOriginalPlayer)throw new Error('Verified source artwork and shared player required.');
root.classList.add(name);const svg=verifiedArtwork.cloneNode(true);svg.removeAttribute('width');svg.removeAttribute('height');const originalBox=svg.getAttribute('viewBox');if(originalBox!=="0 0 271.164 254.325")throw new Error('Source geometry changed; review mapping.');const [vx,vy,W,H]=originalBox.split(/\s+/).map(Number);svg.setAttribute('role','img');svg.setAttribute('aria-label',spec.title+' Original diagram with stateful values.');const paint=node('g',{'data-mechanism-values':''}),motion=node('g',{'aria-hidden':'true'});svg.append(paint,motion);
let stacked=null;if(spec.stack){const composed=node('g',{id:outer.id+'-'+name+'-composition'});for(const child of [...svg.children])if(child.tagName.toLowerCase()!=='defs')composed.append(child);const defs=node('defs');defs.append(composed);svg.append(defs);const href='#'+composed.id,single=node('use',{href});svg.append(single);const panels=[0,1].map(i=>{const panel=node('svg',{x:0,y:i*(H+H*.08),width:W/2,height:H,viewBox:`${i*W/2} 0 ${W/2} ${H}`,overflow:'hidden'});panel.append(node('use',{href}));svg.append(panel);return panel;});stacked={single,panels};}
const target=(tag,attrs,text)=>{const n=node(tag,attrs,text);paint.append(n);return n;};
// Reuse the printed dimension glyphs, including their subscript spacing, under the new brackets.
const glyphs=[...svg.querySelectorAll('use')];
function tileLabel(x,dimension){
 const isK=dimension==='K';
 const [left,baseline]=isK?[60.170245,250.572825]:[192.460543,88.12256];
 const label=target('g',{fill:'black','aria-label':isK?`K_tile = ${shape.kt}`:'N_tile',
  transform:`translate(${x*W-(isK?10.5:5.1)} ${isK?baseline:141.5})`});
 for(const glyph of glyphs){
  const dx=Number(glyph.getAttribute('x'))-left,dy=Number(glyph.getAttribute('y'))-baseline;
  if(dx<0||dx>10||dy<0||dy>1)continue;
  const copy=glyph.cloneNode(true);copy.setAttribute('x',dx);copy.setAttribute('y',dy);label.append(copy);
 }
 if(isK)label.append(node('text',{x:12,y:0,'font-size':6.46,'font-family':'serif'},`= ${shape.kt}`));
 return label;
}
const api={tileLabel,box:(r,fill='#fff',stroke='none',opacity=1)=>target('rect',{x:r[0]*W,y:r[1]*H,width:r[2]*W,height:r[3]*H,fill,stroke,'stroke-width':W*.0008,opacity}),text:(x,y,text,size=.012,color='#17242b',anchor='middle')=>target('text',{x:x*W,y:y*H,'text-anchor':anchor,'dominant-baseline':'middle','font-size':W*size,'font-family':'sans-serif',fill:color},text),line:(points,color='#b45100',width=.002,dash='')=>target('polyline',{points:points.map(([x,y])=>`${x*W},${y*H}`).join(' '),fill:'none',stroke:color,'stroke-width':W*width,'stroke-dasharray':dash}),cells:(r,values,fill='#e4f3fa',size=.011)=>{values.forEach((value,i)=>{const width=r[2]/values.length,x=r[0]+i*width;api.box([x+.0008,r[1]+.002,width-.0016,r[3]-.004],fill,'#59656d');api.text(x+width/2,r[1]+r[3]/2,String(value??'·'),size);});},
 focus:r=>{const n=api.box([r[0]-.006,r[1]-.006,r[2]+.012,r[3]+.012],'none','#cc5500');n.setAttribute('stroke-width',W*.003);n.setAttribute('data-mlsys-focus','');return n;},keep:n=>{n.setAttribute('data-mlsys-keep','');return n;}};
const viewport=document.createElement('div');viewport.className='original-mechanism-viewport';viewport.append(svg);const viewLabel=document.createElement('label');viewLabel.className='original-mechanism-view';viewLabel.textContent='Diagram view ';const view=document.createElement('select');view.setAttribute('aria-label','Diagram view');for(const[value,label]of [['follow','Follow'],['whole','Whole']]){const o=document.createElement('option');o.value=value;o.textContent=label;view.append(o);}view.value=matchMedia('(max-width:600px)').matches?'follow':'whole';viewLabel.append(view);const readout=document.createElement('p');readout.className='original-mechanism-readout';readout.setAttribute('aria-live','off');const details=document.createElement('details'),summary=document.createElement('summary'),guard=document.createElement('p');summary.textContent='Assumptions and interpretation';guard.textContent=spec.guard;details.append(summary,guard);let current=0;
function follow(index){if(stacked){const active=view.value==='follow'&&matchMedia('(max-width:600px)').matches;stacked.single.style.display=active?'none':'';stacked.panels.forEach(n=>n.style.display=active?'':'none');svg.setAttribute('viewBox',active?`0 0 ${W/2} ${H*2.08}`:originalBox);return;}const r=view.value==='follow'&&spec.crop?spec.crop(states[index],index):[0,0,1,1];svg.setAttribute('viewBox',`${vx+r[0]*W} ${vy+r[1]*H} ${r[2]*W} ${r[3]*H}`);}
view.addEventListener('change',()=>follow(current));
function render(index,{stage,details:detailStage,assumptions}){current=index;if(!stage.contains(viewport)){if(assumptions){stage.append(viewport);detailStage.append(readout);assumptions.append(guard);}else{stage.append(viewLabel,viewport,readout);detailStage.append(details);}}paint.replaceChildren();motion.replaceChildren();spec.paint(states[index],api,index);root.dataset.ledger=JSON.stringify(states[index].ledger||{});root.dataset.mechanismIndex=String(index);readout.textContent=states[index].readout||states[index].description;follow(index);}
return window.MLSysOriginalPlayer.create({root,outer,title:spec.title,scope:spec.scope,layout:spec.layout,intro:spec.intro,viewControls:spec.layout?viewLabel:null,steps:states,render,transition:({from,to,onFrame})=>{follow(to);const tracks=spec.tracks?spec.tracks(states[to],to):[];const packets=tracks.map(track=>{const g=node('g');g.append(node('rect',{x:-W*(spec.packetWidth||.046)/2,y:-W*(spec.packetHeight||.016)/2,width:W*(spec.packetWidth||.046),height:W*(spec.packetHeight||.016),rx:W*.002,fill:track.color||'#ffe5cc',stroke:'#8f3b00','stroke-width':W*.0008}),node('text',{'text-anchor':'middle','dominant-baseline':'middle','font-size':W*(spec.packetSize||.0105),'font-family':'sans-serif',fill:'#17242b'},String(track.value)));motion.append(g);return{g,delay:track.delay||0,points:[track.from,...(track.via||[]),track.to]};});onFrame(t=>{if(spec.frame){paint.replaceChildren();spec.frame(states[from],states[to],t,api);}if(spec.camera&&view.value==='follow'){const r=spec.camera(states[from],states[to],t);if(r)svg.setAttribute('viewBox',`${r[0]*W} ${r[1]*H} ${r[2]*W} ${r[3]*H}`);}packets.forEach(({g,points,delay})=>{g.style.visibility=t<delay?'hidden':'visible';const progress=Math.max(0,Math.min(1,(t-delay)/(1-delay)));const lengths=points.slice(1).map((b,i)=>Math.hypot((b[0]-points[i][0])*W,(b[1]-points[i][1])*H)),total=lengths.reduce((a,b)=>a+b,0);let d=progress*total,j=0;while(j<lengths.length-1&&d>lengths[j])d-=lengths[j++];const q=lengths[j]?d/lengths[j]:0,a=points[j],b=points[j+1];g.setAttribute('transform',`translate(${(a[0]+(b[0]-a[0])*q)*W} ${(a[1]+(b[1]-a[1])*q)*H})`);});});}});
};})();
